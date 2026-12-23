// SPDX-License-Identifier: MPL-2.0
//! Crinoline: a hopeful four-door of 1958 in two colours, no post between its side windows. An
//! upright oval grille in the middle of its face, a long scallop pressed into each rear wing, and
//! tail lamps like a gull's wings.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::outfit::{Dials, Live, Sprung, arms, battery, casing, corners, cross_rib, exhaust, floor, helm, hoop, pedals, post, radiator, round_lamp, servo, settle, skin_of, smooth_min, steering_gear, wall, wheel_box, wheels};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, blade, glide, rim_of, smooth_max, steel_wheel, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "crinoline",
    trim: Trim { paint: [0.055, 0.47, 0.50], second: [0.84, 0.82, 0.76], metal: 0.0, seats: [0.13, 0.36, 0.38], carpet: [0.05, 0.13, 0.14] },
    weighs: 1921.0,
    drives: Drives { low: false, top_speed: 50.0, to_sixty: 10.2, grip: 0.84, front_drive: 0.0, redline_rpm: 4700.0, drag_area: 1.15, spring: 29_000.0 },
    make,
};

pub const WHEELBASE: f32 = 3.152;
const TRACK: f32 = 1.510;
const TYRE: Tyre = Tyre { r: 0.360, wide: 0.216, bead: 0.196, hub: 0.346, blocks: false };

const GAP: f32 = 0.0028;
/// Where the doors begin, meet and end.
const DOORS: [f32; 3] = [0.845, 1.858, 2.900];

fn middle(u: f32) -> f32 {
    glide(&[[-0.90, 0.955], [-0.74, 0.975], [-0.60, 0.995], [-0.30, 1.022], [0.10, 1.042], [0.70, 1.056], [1.50, 1.056], [2.80, 1.066], [3.40, 1.066], [3.80, 1.050], [4.20, 1.014], [4.45, 0.978], [4.60, 0.945]], u)
}

fn crest(u: f32) -> f32 {
    glide(&[[-0.90, 0.955], [-0.74, 0.972], [-0.55, 0.986], [-0.20, 0.996], [0.51, 1.006], [1.20, 1.006], [1.886, 1.010], [2.216, 1.030], [2.71, 1.043], [3.20, 1.049], [3.80, 1.046], [4.20, 1.038], [4.60, 1.022]], u)
}

fn top(u: f32, y: f32) -> f32 {
    let y = y.abs();
    let (m, c) = (middle(u), crest(u));
    let t = ease(0.35, 0.86, y);
    // a ridge down the middle of the hood that ends in the grille, and a dish either side of it
    let nose = ease(0.75, -0.35, u);
    let ridge = 0.022 * nose * ease(0.27, 0.09, y);
    let dish = 0.020 * nose * ease(0.20, 0.42, y) * ease(0.80, 0.55, y);
    let tail = 0.016 * ease(3.3, 4.2, u) * ease(0.40, 0.62, y) * ease(0.86, 0.72, y);
    m + (c - m) * t - 0.014 * (y / 0.8).powi(2) * (1.0 - t) + ridge - dish - tail
}

/// Seen from the side, the long scallop in the rear wing: a blunt spear that opens to the tail.
fn scallop(u: f32, h: f32) -> f32 {
    let hi = glide(&[[2.19, 0.822], [2.215, 0.858], [2.30, 0.893], [2.50, 0.922], [2.90, 0.946], [3.50, 0.964], [4.45, 0.982], [5.0, 0.990]], u);
    let lo = glide(&[[2.19, 0.822], [2.215, 0.782], [2.30, 0.742], [2.45, 0.712], [2.80, 0.694], [3.50, 0.684], [4.45, 0.684], [5.0, 0.684]], u);
    (h - hi).max(lo - h).max(2.19 - u)
}

fn side(u: f32, h: f32) -> f32 {
    let wide = glide(&[[-0.90, 0.960], [-0.50, 0.978], [0.0, 0.988], [0.9, 0.992], [2.2, 0.992], [3.2, 0.990], [4.0, 0.984], [4.6, 0.970]], u);
    let tuck = glide(&[[0.24, 0.072], [0.34, 0.046], [0.50, 0.020], [0.66, 0.005], [0.80, 0.0], [0.90, 0.012], [0.98, 0.040], [1.06, 0.075]], h);
    // pressed in, with a soft edge
    let press = 0.030 * ease(0.004, -0.030, scallop(u, h)) * ease(2.20, 2.55, u);
    // below the scallop the wing is drawn in toward the tail
    let waist = 0.022 * ease(3.6, 4.4, u) * ease(0.68, 0.50, h);
    wide - tuck - press - waist
}

/// How far a place lies outside the painted shroud round the upright grille, seen from ahead.
fn shield(y: f32, h: f32, grow: f32) -> f32 {
    let (b, up) = (0.272 + grow, h - 0.698);
    let a = (0.122 + grow) * (1.0 + 0.16 * (up / b).clamp(-1.0, 1.0));
    let near = Vec2::new(y / a, up / b).length();
    near * (near - 1.0) / Vec2::new(y / (a * a), up / (b * b)).length().max(1e-3)
}

fn nose(y: f32, h: f32) -> f32 {
    let face = glide(&[[0.0, -0.735], [0.30, -0.742], [0.60, -0.752], [0.82, -0.750], [0.95, -0.722], [1.02, -0.680]], y.abs());
    // under the lamps the face falls back to the bumper
    face + 0.022 * ease(0.80, 0.74, h) + 0.075 * ease(0.60, 0.42, h)
}

fn tail(y: f32, h: f32) -> f32 {
    glide(&[[0.30, 4.36], [0.45, 4.400], [0.62, 4.440], [0.78, 4.455], [0.90, 4.500], [1.00, 4.548], [1.10, 4.580]], h) - 0.055 * (y / 0.9).powi(2)
}

/// Everything below the glass, as one signed distance.
fn body(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let e = 0.004;
    let slope = Vec2::new(top(u, y + e) - top(u, y - e), top(u + e, y) - top(u - e, y)).length() / (2.0 * e);
    let over = (h - top(u, y)) / (1.0 + slope * slope).sqrt();
    let shell = smooth_max(over, (y - side(u, h)) * 0.97, 0.060 - 0.030 * ease(2.6, 3.8, u));
    let front = smooth_max(shell, nose(y, h) - u, 0.085);
    let all = smooth_max(front, (u - tail(y, h)) * 0.95, 0.030);
    if u > -0.2 {
        return all;
    }
    // the shroud stands ahead of the face and runs back into the hood
    let prow = smooth_max(shield(y, h, 0.030), -0.865 + 0.14 * (0.95 - h).max(0.0) * 0.35 - u, 0.035);
    smooth_min(all, prow.max(u + 0.30), 0.075)
}

// the glasshouse
fn screen(y: f32, h: f32) -> f32 {
    let k = (h - 1.0) / 0.36;
    let a = y.abs() / (0.800 - 0.140 * k);
    0.655 + 0.335 * k - 0.030 * (k * PI).sin().max(0.0) + (0.480 - 0.370 * k) * a.powf(3.4)
}

fn back(y: f32, h: f32) -> f32 {
    let k = (h - 1.05) / 0.29;
    let a = y.abs() / (0.785 - 0.110 * k);
    3.385 - 0.350 * k + 0.020 * (k * PI).sin().max(0.0) - (0.480 - 0.100 * k) * a.powf(3.4)
}

fn flank(h: f32) -> f32 {
    0.812 - 0.300 * (h - 1.0) - 0.25 * (h - 1.0).max(0.0).powi(2)
}

fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let steep = |f: fn(f32, f32) -> f32| {
        let e = 0.004;
        let s = Vec2::new(f(y + e, h) - f(y - e, h), f(y, h + e) - f(y, h - e)).length() / (2.0 * e);
        1.0 / (1.0 + s * s).sqrt()
    };
    let y1 = y.min(0.95);
    let roof = 1.443 - 0.045 * ((u - 1.95) / 0.95).abs().powf(2.4) - 0.034 * (y / 0.62).powi(2);
    let lid = smooth_max(h - roof, (y - flank(h)) * 0.95, 0.060);
    let a = smooth_max(lid, (screen(y1, h) - u) * steep(screen), 0.030);
    smooth_max(a, (u - back(y1, h)) * steep(back), 0.030)
}

fn band(a: f32, b: f32, x: f32) -> f32 {
    (a - x).max(x - b)
}

fn front_arch(p: Vec3) -> f32 {
    let (u, h) = (-p.z, p.y);
    let q = Vec2::new((u - 0.01) / if u < 0.0 { 0.385 } else { 0.415 + 0.26 * ease(0.50, 0.24, h) }, (h - 0.300) / 0.412);
    ((q.x.abs().powf(2.2) + q.y.max(0.0).powf(2.2)).powf(1.0 / 2.2) - 1.0) * 0.36
}

fn rear_arch(p: Vec3) -> f32 {
    let (u, h) = (-p.z, p.y);
    let q = Vec2::new((u - 3.200) / if u < 3.2 { 0.455 } else { 0.42 + 0.15 * ease(0.52, 0.36, h) }, (h - 0.280) / 0.288);
    ((q.x.abs().powf(2.5) + q.y.max(0.0).powf(2.5)).powf(1.0 / 2.5) - 1.0) * 0.29
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.90, 0.46], [-0.40, 0.40], [0.50, 0.268], [2.74, 0.268], [3.74, 0.350], [4.14, 0.400], [4.60, 0.470]], u)
}

/// The hole for the people, seen from above; it follows the foot of the glass.
fn hole(p: Vec3) -> f32 {
    corners(Vec2::new(-p.z, p.x.abs()), &[[0.735, -0.5], [0.760, 0.36], [0.900, 0.64], [1.150, 0.765], [2.80, 0.765], [2.96, 0.690], [3.15, 0.50], [3.24, -0.5]], 0.02).max(0.93 - p.y)
}

fn lid(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    (y - 0.560 - 0.16 * ease(-0.6, 0.5, u)).max(u - 0.520 - 0.20 * (y / 0.76).powi(2)).max(0.868 - p.y).max(-shield(y, p.y, 0.052).min(0.4) * f32::from(u8::from(u < -0.30)) - if u < -0.30 { 0.0 } else { 9.0 })
}

/// The lid of the boot, over the edge and down the tail to the bumper.
fn deck(p: Vec3) -> f32 {
    (p.x.abs() - 0.700).max(3.440 - (-p.z)).max(0.768 - p.y)
}

/// The tail lamps, seen from behind.
fn gull(y: f32, h: f32) -> f32 {
    let mid = glide(&[[0.34, 0.862], [0.42, 0.912], [0.52, 0.944], [0.66, 0.964], [0.80, 0.967], [0.99, 0.955]], y.abs());
    let half = glide(&[[0.34, 0.010], [0.42, 0.024], [0.55, 0.030], [0.75, 0.029], [0.99, 0.012]], y.abs());
    (h - mid).abs() - half
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&body, at(u, y, h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.95e8, 3.3e8, 0.75)
}

/// The rear edge of the back doors steps forward round the wheel.
fn door_end(h: f32) -> f32 {
    glide(&[[0.36, 2.670], [0.50, 2.690], [0.60, 2.780], [0.66, 2.880], [0.70, DOORS[2]], [1.1, DOORS[2]]], h)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(body, at(4.66, 0.0, 0.22), at(-0.93, 1.03, 1.10), 0.017, 0.0006);
    let eye = |p: Vec3| lamp_plate(p.x.abs(), p.y, 0.0).max(-p.z - nose(p.x, p.y) - 0.045);
    let slot = |p: Vec3| grille_slot(p.x.abs(), p.y).max(0.60 - p.z);
    let throat = |p: Vec3| shield(p.x, p.y, 0.0).max(0.72 - p.z);
    let glow = |p: Vec3| gull(p.x, p.y).max(0.355 - p.x.abs()).max(tail(p.x, p.y) - 0.035 + p.z);
    let s = skin.drop(eye).drop(slot).drop(throat).drop(glow).drop(|p| p.y - hem_line(-p.z)).drop(front_arch).drop(rear_arch).drop(hole);
    let (hood, s) = (s.keep(|p| lid(p) + GAP), s.drop(|p| lid(p) - GAP));
    let (boot, s) = (s.keep(|p| deck(p) + GAP), s.drop(|p| deck(p) - GAP));
    let across = |p: Vec3, a: f32, z: f32| band(a + GAP, z - GAP, -p.z);
    // nose panel between the wings, below and round the hood
    let wing_in = |p: Vec3| p.x.abs() - if -p.z < -0.45 { 0.255 } else if -p.z < DOORS[0] { 0.560 + 0.16 * ease(-0.6, 0.5, -p.z) } else { 0.865 };
    b.stage = 7;
    let wing = s.keep(|p| across(p, -3.0, DOORS[0]).max(GAP - wing_in(p)));
    b.sheet("front wing ~", fold(wing, 0.0022, 0.016), Finish::Paint, 1.0, 16.0, &mild);
    b.sheet("nose panel", fold(s.keep(|p| (wing_in(p) + GAP).max(0.30 - p.z)), 0.002, 0.014).both(), Finish::Paint, 1.1, 7.0, &mild);
    b.stage = 2;
    b.sheet("scuttle panel", fold(s.keep(|p| across(p, 0.2, 1.150).max(wing_in(p) + GAP)), 0.002, 0.012).both(), Finish::Paint, 1.0, 6.0, &mild);
    let rear = |p: Vec3| door_end(p.y) + GAP + p.z;
    let half = |p: Vec3| 0.700 - p.x.abs();
    let quarter = s.keep(|p| rear(p).max(if p.y > 0.60 && -p.z > 3.05 { half(p) } else { 0.5 - p.x.abs() }));
    b.sheet("quarter panel ~", fold(quarter.clone(), 0.0022, 0.016), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("tail panel", fold(s.keep(|p| (3.05 + p.z).max(-half(p)).max(p.y - 0.9 + if -p.z < 4.0 { -9.0 } else { 0.0 })), 0.002, 0.012).both(), Finish::Paint, 1.0, 7.0, &mild);
    b.stage = 6;
    let front_door = s.keep(|p| across(p, DOORS[0], DOORS[1]).max(if -p.z < 1.150 + GAP { GAP - wing_in(p) } else { 0.5 - p.x.abs() }));
    let rear_door = s.keep(|p| (DOORS[1] + GAP + p.z).max(-p.z - door_end(p.y) + GAP).max(0.5 - p.x.abs()));
    b.sheet("front door ~", fold(front_door, 0.0022, 0.022), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("rear door ~", fold(rear_door.clone(), 0.0022, 0.022), Finish::Paint, 1.0, 16.0, &mild);
    // the scallop and the lower tail wear the second colour
    let white = |p: Vec3| (scallop(-p.z, p.y) + 0.012).max(-p.z - tail(p.x, p.y) + 0.050);
    b.rides("scallop rear ~", quarter.keep(white).offset(0.0010), Finish::Second, 0.3, "quarter panel ~");
    b.rides("scallop front ~", rear_door.keep(white).offset(0.0010), Finish::Second, 0.2, "rear door ~");
    let edge: Vec<Vec3> = {
        let top: Vec<[f32; 2]> = (0..=60).map(|i| { let u = 4.47 - 2.27 * (1.0 - (1.0 - i as f32 / 60.0).powi(2)).sqrt().min(1.0); [u, glide(&[[2.19, 0.822], [2.215, 0.858], [2.30, 0.893], [2.50, 0.922], [2.90, 0.946], [3.50, 0.964], [4.45, 0.982]], u)] }).collect();
        let low: Vec<[f32; 2]> = (0..=60).map(|i| { let u = 2.20 + 2.27 * (1.0 - (i as f32 / 60.0 * PI * 0.5).cos()); [u, glide(&[[2.19, 0.822], [2.215, 0.782], [2.30, 0.742], [2.45, 0.712], [2.80, 0.694], [3.50, 0.684], [4.45, 0.684]], u)] }).collect();
        top.into_iter().chain(low).map(|q| lay(q[0], side(q[0], q[1]), q[1], 0.0015)).collect()
    };
    let part = |keep: &dyn Fn(f32) -> bool| {
        let mut m = Mesh::default();
        let mut run: Vec<Vec3> = vec![];
        for p in &edge {
            if keep(-p.z) {
                run.push(*p);
            } else if run.len() > 1 {
                m.add(&bead(&crate::shape::path(&std::mem::take(&mut run), 0.02), 0.0065, 0.0080, false));
            } else {
                run.clear();
            }
        }
        if run.len() > 1 {
            m.add(&bead(&path(&run, 0.02), 0.0065, 0.0080, false));
        }
        m
    };
    b.rides("scallop edge rear ~", part(&|u| u > DOORS[2]), Finish::Chrome, 0.7, "quarter panel ~");
    b.rides("scallop edge front ~", part(&|u| u < DOORS[2]), Finish::Chrome, 0.5, "rear door ~");
    b.stage = 9;
    b.sheet("hood", fold(hood.clone(), 0.0022, 0.014).both(), Finish::Paint, 1.0, 24.0, &mild);
    let brace = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        (-(lid(p) + 0.075)).min((y - (0.10 + 0.40 * ((u + 0.05) / 0.55).abs())).abs() - 0.045).max(lid(p) + 0.014).max(-0.52 - u)
    };
    b.sheet("hood frame", hood.offset(-0.017).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 9.0, &mild);
    b.stage = 6;
    b.sheet("boot lid", fold(boot.clone(), 0.0022, 0.014).both(), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("boot lid frame", boot.offset(-0.017).keep(|p| (-(deck(p) + 0.085)).min(p.x.abs() - 0.035).max(deck(p) + 0.014)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 7.0, &mild);
}

/// Seen from ahead: the oval that holds a pair of headlamps.
fn lamp_plate(y: f32, h: f32, grow: f32) -> f32 {
    corners(Vec2::new(y, h), &[[0.665, 0.870], [0.815, 0.870], [0.815, 0.874], [0.665, 0.874]], 0.093 + grow)
}

/// Seen from ahead: the slot beside the oval that holds the flat bars and the turning lamp.
fn grille_slot(y: f32, h: f32) -> f32 {
    corners(Vec2::new(y, h), &[[0.240, 0.625], [0.860, 0.635], [0.900, 0.665], [0.900, 0.700], [0.240, 0.735]], 0.014)
}

fn glasshouse(b: &mut Bench) {
    let mild = mild();
    let shell = skin_of(cabin, at(3.48, 0.0, 0.95), at(0.55, 0.90, 1.50), 0.015, 0.0005).keep(|p| 1.000 + 0.022 * ease(2.0, 2.7, -p.z) - p.y);
    let pillar = |h: f32| 1.150 - 0.27 * (h - 1.0);
    let front = |p: Vec3| (-p.z - pillar(p.y)).max(p.y - 1.352 - 0.018 * ease(0.60, 0.2, p.x.abs())).max(-p.z - 1.6);
    let rear = |p: Vec3| {
        let q = Vec2::new(-p.z, p.y);
        corners(q, &[[2.850, 0.90], [2.830, 1.03], [2.755, 1.185], [2.80, 1.225], [2.960, 1.302], [3.02, 1.318], [9.0, 1.318], [9.0, 0.90]], 0.012)
    };
    let open = [[1.200f32, 0.90f32], [1.196, 1.010], [1.108, 1.330], [2.330, 1.335], [2.440, 1.292], [2.545, 1.180], [2.590, 1.060], [2.600, 0.90]];
    let window = |p: Vec3| corners(Vec2::new(-p.z, p.y), &open, 0.012).max(0.45 - p.x.abs());
    b.stage = 2;
    let roof = shell.clone().drop(front).drop(rear).drop(window);
    b.sheet("roof", roof.hem(0.003, 0.014, |p| p.x.abs() > 1e-4).both(), Finish::Second, 1.0, 24.0, &mild);
    b.stage = 5;
    let (screen_glass, rear_glass) = (shell.keep(|p| front(p) + 0.004), shell.keep(|p| rear(p) + 0.004));
    b.sheet("windscreen", screen_glass.clone().offset(-0.003).both(), Finish::Glass, 6.0, 17.0, &laminated());
    b.sheet("rear window", rear_glass.clone().offset(-0.003).both(), Finish::Pane, 6.0, 13.0, &toughened());
    for (name, g) in [("windscreen moulding", &screen_glass), ("rear window moulding", &rear_glass)] {
        b.rides(name, Mesh::sweep(&rim_of(&g.both(), 460), &ellipse(0.010, 0.007, 14), true, true, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.2, "roof");
    }
    b.stage = 6;
    let tube = metal(2.2e8, 3.6e8, 0.6);
    let square = [Vec2::new(-0.012, -0.012), Vec2::new(0.012, -0.012), Vec2::new(0.012, 0.012), Vec2::new(-0.012, 0.012)];
    for (n, a, z, kg) in [("front door", 0.0f32, DOORS[1] - 0.010, 4.4f32), ("rear door", DOORS[1] + 0.010, 9.0, 4.0)] {
        let pane = shell.keep(|p| (window(p) + 0.006).max(band(a, z, -p.z)));
        b.sheet(&format!("{n} glass ~"), pane.clone().offset(-0.006), Finish::Pane, 6.0, kg, &toughened());
        let mut f = Mesh::sweep(&rim_of(&pane, 260), &ellipse(0.0085, 0.0070, 12), true, true, |_| Vec3::X, |_| 1.0);
        if a == 0.0 {
            f.add(&Mesh::tube(&[1.012f32, 1.10, 1.20, 1.328].map(|h| settle(&cabin, at(1.440 - 0.25 * (h - 1.0), 0.8, h), -0.002)), 0.0075, 12));
        }
        b.caged(&format!("{n} window frame ~"), f, Mesh::sweep(&rim_of(&pane, 60), &square, true, true, |_| Vec3::X, |_| 1.0), Finish::Chrome, 1.0, 1.6, &tube);
        b.weld(&format!("{n} glass ~"), &format!("{n} window frame ~"), 0.03, 0.06, 1.6);
        b.weld(&format!("{n} window frame ~"), &format!("{n} ~"), 0.10, 0.05, 5.0);
    }
    b.stage = 2;
    // a bright gutter over the windows, falling down the post behind them
    let l: Vec<Vec3> = path(&[at(1.150, 0.80, 1.015), at(1.070, 0.72, 1.300), at(1.100, 0.70, 1.356), at(1.80, 0.70, 1.366), at(2.34, 0.70, 1.360), at(2.50, 0.71, 1.290), at(2.62, 0.75, 1.170), at(2.655, 0.79, 1.050)], 0.02).into_iter().map(|p| settle(&cabin, p, 0.004)).collect();
    b.rides("drip rail ~", bead(&l, 0.0065, 0.0065, false), Finish::Chrome, 0.6, "roof");
}

/// Grille, lamps and bumpers in front.
fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    let cast = metal(2.4e8, 2.8e8, 0.06);
    b.stage = 8;
    let prow = |h: f32| -0.865 + 0.049 * (0.95 - h).max(0.0);
    let outline = |grow: f32, d: f32| -> Vec<Vec3> {
        // walk round the shield at an even distance
        (0..160).map(|i| {
            let (s, c) = (i as f32 / 160.0 * TAU).sin_cos();
            let (mut a, mut z) = (0.0f32, 0.6);
            for _ in 0..30 {
                let m = 0.5 * (a + z);
                if shield(m * s, 0.735 + m * c, grow) < 0.0 { a = m } else { z = m }
            }
            let h = 0.735 + a * c;
            at(prow(h) + d, a * s, h)
        }).collect()
    };
    let ring = |g: f32, d: f32, w: f32, t: f32| Mesh::sweep(&resample(&outline(g, d), 240), &ellipse(w, t, 14), true, true, |_| Vec3::Z, |_| 1.0);
    // a bright collar, a dark throat, and a second oval standing in it
    let mut collar = ring(-0.004, -0.004, 0.014, 0.012);
    collar.add(&ring(-0.056, 0.004, 0.012, 0.013));
    let mut cage = Mesh::default();
    let inside = |y: f32, h: f32| shield(y, h, -0.060) < 0.0;
    for i in 0..38 {
        let h = 0.485 + 0.0125 * i as f32;
        let half = (0..60).map(|k| k as f32 * 0.003).take_while(|y| inside(*y, h)).last().unwrap_or(0.0);
        if half > 0.01 {
            cage.add(&boxed(at(prow(h) + 0.026, 0.0, h), [half, 0.0026, 0.010], 0.002));
        }
    }
    collar.add(&cage);
    let plate = |g: f32, d: f32| Mesh::grid(60, 24, move |s, t| { let (y, h) = (0.15 * (2.0 * t - 1.0), 0.42 + 0.56 * s); at(prow(h) + d, y, h) }).keep(move |p| shield(p.x, p.y, g));
    b.caged("grille", collar, plate(0.0, 0.010), Finish::Chrome, 1.4, 8.0, &cast);
    b.sheet("grille backing", plate(0.022, 0.062), Finish::Black, 0.9, 1.5, &bar);
    // flat bars in the slots beside it, and the turning lamps at their ends
    let face_at = |y: f32, h: f32| nose(y, h) + 0.006;
    let mut bars = Mesh::default();
    for i in 0..8 {
        let h = 0.632 + 0.0135 * i as f32;
        let l: Vec<Vec3> = (0..=30).map(|k| { let y = 0.235 + 0.52 * k as f32 / 30.0; at(face_at(y, h), y, h) }).collect();
        bars.add(&Mesh::sweep(&l, &ellipse(0.0032, 0.0085, 8), true, false, |_| Vec3::Z, |_| 1.0));
    }
    let rim: Vec<Vec3> = [[0.232f32, 0.618f32], [0.850, 0.621], [0.880, 0.627], [0.900, 0.642], [0.911, 0.668], [0.911, 0.694], [0.902, 0.714], [0.880, 0.724], [0.232, 0.748]].iter().map(|q| at(face_at(q[0], q[1]) - 0.004, q[0], q[1])).collect();
    bars.add(&Mesh::sweep(&resample(&rim, 220), &ellipse(0.0065, 0.0085, 10), true, true, |_| Vec3::Z, |_| 1.0));
    b.caged("side grille ~", bars, Mesh::grid(40, 8, |s, t| { let (y, h) = (0.235 + 0.66 * s, 0.625 + 0.11 * t); at(face_at(y, h), y, h) }), Finish::Chrome, 1.0, 2.0, &cast);
    b.sheet("side grille backing ~", Mesh::grid(40, 10, |s, t| { let (y, h) = (0.225 + 0.70 * s, 0.600 + 0.16 * t); at(face_at(y, h) + 0.040, y, h) }), Finish::Black, 0.9, 1.2, &bar);
    b.rides("turning lamp ~", Mesh::grid(20, 44, |s, t| {
        let y = 0.768 + 0.122 * t;
        let h = 0.630 + (0.092 - 0.05 * t * t) * s + 0.020 * t * t;
        at(face_at(y, h) - 0.010 * (1.0 - (2.0 * s - 1.0).powi(4)) - 0.0012 * (t * 90.0).sin(), y, h)
    }), Finish::LampGlass, 0.3, "side grille ~");
    b.rides("turning lamp reflector ~", Mesh::grid(8, 12, |s, t| { let y = 0.768 + 0.122 * t; let h = 0.630 + (0.092 - 0.05 * t * t) * s + 0.020 * t * t; at(face_at(y, h) + 0.022, y, h) }), Finish::Mirror, 0.2, "side grille ~");
    // four lamps in two ovals of brushed metal
    let ribs = |p: Vec3| [0.662f32, 0.818].iter().map(|c| Vec2::new(p.x - c, p.y - 0.872).length() - 0.079).fold(9.0, f32::min);
    let oval = |g: f32, d: f32| Mesh::grid(26, 44, move |s, t| { let (y, h) = (0.560 + 0.360 * t, 0.772 + 0.200 * s); at(nose(y, h) + d, y, h) }).keep(move |p| lamp_plate(p.x, p.y, g));
    b.sheet("lamp plate ~", oval(0.004, 0.018).drop(ribs), Finish::Alloy, 1.0, 1.0, &mild());
    let edge = rim_of(&oval(-0.001, -0.004), 200);
    b.rides("lamp plate ring ~", Mesh::sweep(&edge, &ellipse(0.0075, 0.0100, 12), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.5, "lamp plate ~");
    for (n, y) in [("outer", 0.818f32), ("inner", 0.662)] {
        round_lamp(b, &format!("{n} headlamp"), at(nose(y, 0.87) + 0.008, y, 0.872), Vec3::Z, 0.0715, "lamp plate ~");
    }
    // the bumper is in two halves, each turned up round the grille
    let plan = [[-0.808, 0.150], [-0.838, 0.200], [-0.850, 0.300], [-0.848, 0.55], [-0.838, 0.78], [-0.812, 0.92], [-0.762, 0.995], [-0.660, 1.012], [-0.480, 1.013], [-0.330, 1.012]];
    let prof = [[-0.055, 0.572], [-0.030, 0.580], [-0.004, 0.572], [0.006, 0.552], [0.002, 0.520], [-0.008, 0.496], [-0.008, 0.484], [0.002, 0.468], [0.006, 0.430], [-0.006, 0.396], [-0.035, 0.378], [-0.060, 0.376]];
    let m = blade(&plan, &prof, 1.0).map(|p| {
        let k = ease(0.40, 0.16, p.x);
        Vec3::new(if p.x < 0.01 { 0.150 } else { p.x }, 0.478 + (p.y - 0.478) * (1.0 - 0.42 * k * k), p.z)
    });
    b.sheet("front bumper ~", m.hem(0.003, 0.006, |_| true), Finish::Chrome, 2.6, 11.0, &bar);
    b.rides("front overrider ~", Mesh::sweep(&path(&[at(-0.840, 0.325, 0.385), at(-0.864, 0.325, 0.42), at(-0.870, 0.325, 0.52), at(-0.865, 0.325, 0.620), at(-0.840, 0.325, 0.662)], 0.01), &ellipse(0.026, 0.020, 20), true, false, |_| Vec3::X, |t| 0.55 + 0.45 * (t * PI).sin().max(0.0).sqrt()), Finish::Chrome, 1.4, "front bumper ~");
    b.sheet("front valance", Mesh::grid(10, 80, |s, t| { let y = 0.90 * (2.0 * t - 1.0); at(nose(y, 0.44) + 0.030 + 0.06 * s, y, 0.47 - 0.12 * s) }).drop(|p| shield(p.x, p.y, 0.060)), Finish::Paint, 1.0, 3.0, &mild());
    b.rides("front plate", boxed(at(-0.862, 0.560, 0.482), [0.152, 0.076, 0.001], 0.001).with(&boxed(at(-0.858, 0.560, 0.482), [0.158, 0.082, 0.002], 0.001)), Finish::Black, 0.4, "front bumper left");
    b.stage = 9;
    let o = lay(-0.62, 0.0, 1.03, 0.0);
    b.rides("hood ornament", hoop(o + Vec3::Y * 0.048, Vec3::Z, 0.022, 0.0032, 0.0045).with(&turned(o, Vec3::Y, &[[0.0, 0.017], [0.006, 0.014], [0.014, 0.006], [0.026, 0.004], [0.027, 0.0]], 24)).with(&boxed(o + Vec3::Y * 0.048, [0.0035, 0.018, 0.003], 0.002)), Finish::Chrome, 0.25, "hood");
}

/// Tail lamps and the bumper behind.
fn stern(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 6;
    let on = |y: f32, h: f32, d: f32| at(tail(y, h) + d, y, h);
    let arc = |t: f32| 0.345 + 0.625 * t;
    let mid = |y: f32| glide(&[[0.34, 0.862], [0.42, 0.912], [0.52, 0.944], [0.66, 0.964], [0.80, 0.967], [0.99, 0.955]], y);
    let half = |y: f32| glide(&[[0.34, 0.010], [0.42, 0.024], [0.55, 0.030], [0.75, 0.029], [0.99, 0.012]], y);
    // half on the lid, half on the wing
    for (n, a, z, on_part) in [("inner", 0.0f32, 0.562f32, "boot lid"), ("outer", 0.574, 1.0, "quarter panel ~")] {
        let lens = |d: f32, bulge: f32| Mesh::grid(70, 16, |s, t| {
            let y = arc(a + (z - a) * s);
            let v = 2.0 * t - 1.0;
            on(y, mid(y) + (half(y) - 0.003) * v, d + bulge * (1.0 - v * v))
        });
        b.rides(&format!("{n} tail lamp ~"), lens(-0.006, 0.016), Finish::RedLens, 0.35, on_part);
        b.rides(&format!("{n} tail lamp reflector ~"), lens(-0.030, -0.004), Finish::Mirror, 0.2, on_part);
        let rim: Vec<Vec3> = (0..=40).map(|i| (arc(a + (z - a) * i as f32 / 40.0), 1.0)).chain((0..=40).map(|i| (arc(z - (z - a) * i as f32 / 40.0), -1.0))).map(|(y, v)| on(y, mid(y) + half(y) * v, 0.003)).collect();
        b.rides(&format!("{n} tail lamp rim ~"), Mesh::sweep(&resample(&rim, 220), &ellipse(0.0055, 0.0075, 10), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.4, on_part);
        let mut fins = Mesh::default();
        for i in 0..7 {
            let y = arc(a + (z - a) * (i as f32 + 0.5) / 7.0);
            fins.add(&boxed(on(y, mid(y) + half(y) + 0.004, 0.004), [0.0045, 0.0045, 0.006], 0.002));
        }
        b.rides(&format!("{n} tail lamp studs ~"), fins, Finish::Chrome, 0.05, on_part);
    }
    let l: Vec<Vec3> = (0..=40).map(|i| { let y = 0.270 * (i as f32 / 20.0 - 1.0); lay(tail(y, 0.865), y, 0.865 + 0.012 * (y / 0.27).powi(2), 0.005) }).collect();
    b.rides("boot strip", Mesh::sweep(&l, &ellipse(0.0060, 0.0085, 12), true, false, |_| Vec3::Y, |t| (1.0 - (2.0 * t - 1.0).abs().powi(3)).max(0.1)).with(&turned(on(0.0, 0.852, -0.002), Vec3::NEG_Z, &[[0.0, 0.021], [0.010, 0.020], [0.016, 0.012], [0.018, 0.0]], 28)), Finish::Chrome, 0.4, "boot lid");
    // reversing lamps
    let c = on(0.690, 0.700, 0.004);
    b.rides("reversing lamp ~", Mesh::grid(16, 30, |s, t| c + Vec3::new(0.074 * (2.0 * t - 1.0) * (0.86 + 0.14 * s), 0.031 * (2.0 * s - 1.0), -0.012 * (1.0 - (2.0 * s - 1.0).powi(4)) - 0.0012 * (t * 80.0).sin())), Finish::LampGlass, 0.3, "quarter panel ~");
    let k = [[-0.078f32, -0.036f32], [0.078, -0.036], [0.092, 0.036], [-0.092, 0.036]].map(|q| c + Vec3::new(q[0], q[1], 0.0));
    b.rides("reversing lamp rim ~", Mesh::sweep(&resample(&k, 120), &ellipse(0.0085, 0.0085, 10), true, true, |_| Vec3::Z, |_| 1.0).with(&boxed(c + Vec3::Z * 0.006, [0.082, 0.034, 0.002], 0.001)), Finish::Chrome, 0.4, "quarter panel ~");
    // the bumper dips under the number plate
    let plan = [[4.640, 0.0], [4.638, 0.25], [4.632, 0.55], [4.610, 0.80], [4.575, 0.93], [4.510, 0.995], [4.400, 1.012], [4.260, 1.013], [4.140, 1.012]];
    let prof = [[-0.060, 0.680], [-0.026, 0.682], [0.000, 0.670], [0.006, 0.640], [0.000, 0.612], [-0.014, 0.592], [-0.014, 0.576], [0.002, 0.556], [0.006, 0.520], [-0.004, 0.482], [-0.030, 0.460], [-0.060, 0.456]];
    let m = blade(&plan, &prof, -1.0).flipped().map(|p| {
        let k = ease(0.46, 0.27, p.x);
        Vec3::new(p.x, 0.456 + (p.y - 0.456) * (1.0 - 0.52 * k), p.z)
    });
    b.sheet("rear bumper", m.both().hem(0.003, 0.006, |_| true), Finish::Chrome, 2.6, 20.0, &bar);
    b.rides("rear overrider ~", Mesh::sweep(&path(&[at(4.625, 0.560, 0.50), at(4.655, 0.560, 0.54), at(4.665, 0.560, 0.62), at(4.655, 0.560, 0.71), at(4.625, 0.560, 0.745)], 0.01), &ellipse(0.024, 0.028, 20), true, false, |_| Vec3::X, |t| 0.55 + 0.45 * (t * PI).sin().max(0.0).sqrt()), Finish::Chrome, 1.3, "rear bumper");
    b.rides("rear plate", boxed(on(0.0, 0.665, 0.012), [0.152, 0.076, 0.001], 0.001).with(&boxed(on(0.0, 0.665, 0.008), [0.162, 0.086, 0.002], 0.001)), Finish::Black, 0.4, "tail panel");
}

fn trim(b: &mut Bench) {
    let line = |a: f32, z: f32, lo: f32, hi: f32| {
        let n = ((z - a) / 0.02) as usize;
        let l: Vec<Vec3> = (0..=n).map(|i| { let u = a + (z - a) * i as f32 / n as f32; at(u, side(u, 0.812) + 0.002, 0.812) }).collect();
        // a spear that widens to the back
        Mesh::sweep(&l, &ellipse(0.0055, 0.0135, 14), true, false, |_| Vec3::Y, move |t| lo + (hi - lo) * t)
    };
    for (n, a, z, s, on, stage) in [("wing", -0.50f32, DOORS[0] - GAP, [0.35f32, 0.80f32], "front wing ~", 7), ("front door", DOORS[0] + GAP, DOORS[1] - GAP, [0.80, 1.25], "front door ~", 6), ("rear door", DOORS[1] + GAP, 2.130, [1.25, 1.55], "rear door ~", 6)] {
        b.stage = stage;
        b.rides(&format!("{n} spear ~"), line(a, z, s[0], s[1]), Finish::Chrome, 0.5, on);
    }
    b.stage = 6;
    let low: Vec<Vec3> = (0..=80).map(|i| { let u = 0.70 + 2.02 * i as f32 / 80.0; at(u, side(u, 0.300) + 0.004, 0.306) }).collect();
    b.rides("sill strip ~", Mesh::sweep(&low, &ellipse(0.006, 0.034, 14), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.4, "sill ~");
    for (n, u) in [("front door", 1.700f32), ("rear door", 2.690)] {
        let h = 0.945;
        let p = |d: f32, o: f32| at(u + d, side(u, h) + o, h);
        let l = path(&[p(-0.095, 0.0), p(-0.085, 0.020), p(-0.05, 0.028), p(0.04, 0.029), p(0.085, 0.020), p(0.095, 0.0)], 0.004);
        b.rides(&format!("{n} handle ~"), Mesh::sweep(&l, &ellipse(0.0065, 0.0110, 16), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(p(0.062, 0.014), Vec3::X, &[[0.0, 0.016], [0.016, 0.015], [0.019, 0.0]], 24)), Finish::Chrome, 0.5, &format!("{n} ~"));
    }
    let c = at(0.86, 0.930, 1.120);
    b.rides("door mirror", turned(c, Vec3::new(0.10, 0.05, -1.0), &[[-0.045, 0.0], [-0.036, 0.030], [-0.010, 0.052], [0.004, 0.056], [0.008, 0.053], [0.004, 0.047], [0.003, 0.0]], 48).with(&Mesh::tube(&path(&[at(0.87, 0.900, 0.985), at(0.865, 0.912, 1.04), c - Vec3::Y * 0.045], 0.006), 0.007, 12)).with(&blob(Vec3::new(0.018, 0.009, 0.034)).moved(at(0.87, 0.900, 0.992))), Finish::Chrome, 0.7, "front door left");
    b.stage = 7;
    let mut w = Mesh::default();
    for s in [1.0f32, -1.0] {
        let foot = lay(0.60, 0.42 * s, 1.06, 0.0);
        w.add(&turned(foot, Vec3::Y, &[[0.0, 0.014], [0.018, 0.012], [0.024, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let k = i as f32 / 20.0; let (y, h) = (0.42 - 0.38 * k, 1.075 + 0.020 * k); at(screen(y, h) - 0.012, y * s, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0040, 6)).add(&Mesh::tube(&path(&[foot + Vec3::Y * 0.018, l[10] + Vec3::new(0.0, 0.008, 0.010)], 0.02), 0.0032, 8));
    }
    b.rides("wipers", w, Finish::Steel, 0.9, "scuttle panel");
}

/// Frame, floor and the posts.
fn shell(b: &mut Bench) {
    let mild = mild();
    let hot = metal(2.45e8, 3.9e8, 0.60);
    b.stage = 0;
    b.sheet("frame rail ~", beam(&[at(-0.70, 0.42, 0.440), at(-0.30, 0.42, 0.430), at(0.10, 0.42, 0.400), at(0.42, 0.44, 0.330), at(0.75, 0.56, 0.250), at(1.10, 0.62, 0.225), at(2.30, 0.62, 0.225), at(2.58, 0.58, 0.290), at(2.86, 0.50, 0.430), at(3.15, 0.485, 0.475), at(3.50, 0.485, 0.450), at(3.90, 0.485, 0.405), at(4.40, 0.485, 0.415)], 0.034, 0.055), Finish::Under, 2.8, 47.0, &hot);
    let cross = |u: f32, h: f32, y: f32| beam(&[at(u, -y, h), at(u, 0.0, h - 0.015), at(u, y, h)], 0.045, 0.036);
    b.sheet("front crossmember", beam(&[at(0.02, -0.42, 0.340), at(0.02, -0.25, 0.255), at(0.02, 0.0, 0.245), at(0.02, 0.25, 0.255), at(0.02, 0.42, 0.340)], 0.10, 0.045), Finish::Under, 3.0, 20.0, &hot);
    b.sheet("nose crossmember", cross(-0.62, 0.430, 0.42), Finish::Under, 2.0, 6.0, &hot);
    b.sheet("gearbox crossmember", beam(&[at(1.02, -0.60, 0.225), at(1.02, 0.0, 0.215), at(1.02, 0.60, 0.225)], 0.05, 0.024), Finish::Under, 2.5, 8.0, &hot);
    b.sheet("axle crossmember", cross(2.88, 0.440, 0.50), Finish::Under, 2.2, 7.5, &hot);
    b.sheet("tail crossmember", cross(4.28, 0.410, 0.48), Finish::Under, 2.0, 6.5, &hot);
    b.sheet("sill ~", beam(&[at(0.66, 0.866, 0.335), at(1.7, 0.870, 0.330), at(2.72, 0.866, 0.337)], 0.042, 0.050), Finish::Under, 1.4, 14.0, &hot);
    let hump = |u: f32| 0.17 - 0.05 * ease(0.8, 2.0, u);
    b.sheet("front floor", floor(0.62, 1.80, 0.830, 0.310, hump), Finish::Under, 0.9, 19.0, &mild);
    b.sheet("rear floor", floor(1.79, 2.62, 0.830, 0.310, hump).with(&Mesh::grid(10, 74, |s, t| at(2.62 + 0.05 * s, 0.75 * (2.0 * t - 1.0), 0.310 + 0.225 * s))).weld(6e-3), Finish::Under, 0.9, 16.0, &mild);
    b.sheet("boot floor", Mesh::grid(74, 62, |s, t| {
        let (u, y) = (2.66 + 1.76 * s, 0.70 * (2.0 * t - 1.0));
        let axle = 0.100 * ease(2.68, 2.86, u) * ease(3.62, 3.38, u);
        at(u, y, 0.515 + axle + 0.006 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s))
    }), Finish::Under, 0.9, 16.0, &mild);
    for (i, u) in [1.05f32, 1.55, 2.15].into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), cross_rib(u, 0.82, 0.05, 0.045, |y| 0.308 + hump(u) * ease(0.22, 0.12, y.abs())), Finish::Under, 1.3, 4.5, &hot);
    }
    b.stage = 1;
    b.sheet("bulkhead", wall(0.625, 0.820, 0.310, 0.975), Finish::Paint, 1.0, 15.0, &mild);
    b.sheet("scuttle box", beam(&[at(0.79, -0.77, 0.900), at(0.70, -0.4, 0.955), at(0.68, 0.0, 0.965), at(0.70, 0.4, 0.955), at(0.79, 0.77, 0.900)], 0.060, 0.038), Finish::Under, 1.0, 9.0, &mild);
    b.sheet("hinge post ~", post(&[at(0.780, 0.848, 0.345), at(0.780, 0.855, 0.65), at(0.800, 0.835, 0.925)], 0.044, 0.050), Finish::Under, 1.5, 8.0, &hot);
    b.sheet("screen post ~", post(&[at(0.80, 0.822, 0.915), at(0.98, 0.812, 0.945), at(1.115, 0.790, 0.985), at(1.130, 0.752, 1.05), at(1.085, 0.690, 1.20), at(1.055, 0.645, 1.335)], 0.016, 0.016), Finish::Paint, 2.4, 4.0, &hot);
    // the middle post stops at the windows
    b.sheet("centre post ~", post(&[at(1.860, 0.862, 0.345), at(1.860, 0.862, 0.65), at(1.860, 0.830, 0.965)], 0.022, 0.034), Finish::Under, 1.6, 6.5, &hot);
    b.sheet("rear post ~", post(&[at(2.78, 0.820, 0.640), at(2.735, 0.795, 0.88), at(2.700, 0.730, 1.02), at(2.655, 0.690, 1.15), at(2.52, 0.625, 1.300)], 0.024, 0.034), Finish::Under, 1.6, 7.5, &hot);
    b.sheet("roof rail ~", post(&[at(1.050, 0.630, 1.328), at(1.75, 0.640, 1.345), at(2.54, 0.615, 1.318)], 0.024, 0.016), Finish::Under, 1.2, 4.5, &hot);
    let bow = |u: f32, h: f32, w: f32| Mesh::grid(8, 50, move |s, t| { let y = if u > 2.5 { 0.47 } else { 0.62 } * (2.0 * t - 1.0); at(u + w * (2.0 * s - 1.0), y, h - 0.036 * (y / 0.62).powi(2) - 0.020 * (s * PI).sin()) });
    b.sheet("screen header", bow(1.080, 1.374, 0.035), Finish::Under, 1.1, 2.6, &mild);
    b.sheet("roof bow", bow(1.85, 1.418, 0.028), Finish::Under, 0.8, 1.2, &mild);
    b.sheet("rear header", bow(2.84, 1.356, 0.036), Finish::Under, 1.0, 2.2, &mild);
    b.sheet("rear seat wall", wall(2.900, 0.690, 0.53, 0.990), Finish::Under, 0.8, 7.5, &mild);
    b.sheet("parcel shelf", Mesh::grid(20, 60, |s, t| { let q = 2.0 * t - 1.0; at(2.89 + (0.42 - 0.26 * q.abs().powi(3)) * s, 0.690 * q, 0.985 + 0.018 * s) }), Finish::Carpet, 0.8, 5.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(3.180, [0.670, 0.945], 0.440, [0.320, 0.730], 0.74), Finish::Under, 0.9, 8.0, &mild);
    b.sheet("apron ~", Mesh::grid(54, 26, |s, t| {
        let u = -0.62 + 1.24 * s;
        let (y, h) = if t < 0.7 { (0.555 + 0.05 * (t / 0.7), 0.43 + 0.47 * t / 0.7) } else { (0.605 + 0.170 * (t - 0.7) / 0.3, 0.900 + 0.030 * (t - 0.7) / 0.3) };
        at(u, y, h)
    }), Finish::Paint, 1.0, 9.0, &mild);
    let support = Mesh::grid(28, 80, |s, t| at(-0.640, -0.78 + 1.56 * t, 0.395 + 0.525 * s)).drop(|p| (p.x.abs() - 0.36).max(band(0.440, 0.86, p.y)));
    b.sheet("radiator support", support.hem(0.004, 0.030, |p| p.x.abs() < 0.77), Finish::Paint, 1.3, 9.5, &mild);
    b.sheet("lower back", Mesh::grid(14, 66, |s, t| { let y = 0.68 * (2.0 * t - 1.0); let h = 0.750 - 0.235 * s; at(tail(y, h) - 0.022, y, h) }), Finish::Under, 1.0, 4.0, &mild);
    b.stage = 8;
    b.sheet("front bumper bracket ~", beam(&[at(-0.805, 0.42, 0.470), at(-0.74, 0.42, 0.460), at(-0.60, 0.42, 0.440)], 0.010, 0.040), Finish::Under, 5.0, 3.5, &hot);
    b.stage = 6;
    b.sheet("rear bumper bracket ~", beam(&[at(4.30, 0.485, 0.420), at(4.44, 0.485, 0.480), at(4.590, 0.485, 0.540)], 0.010, 0.034), Finish::Under, 5.0, 3.5, &hot);
}

fn works(b: &mut Bench) {
    b.stage = 4;
    vee_eight(b, at(0.02, 0.0, -0.010));
    b.lump("gearbox", turned(at(0.35, 0.0, 0.43), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.195], [0.10, 0.185], [0.20, 0.135], [0.50, 0.110], [0.55, 0.075], [0.80, 0.055], [0.80, 0.0]], 36).with(&boxed(at(0.70, 0.0, 0.315), [0.130, 0.035, 0.17], 0.015)), Finish::Alloy, 82.0, "engine");
    radiator(b, at(-0.590, 0.0, 0.640), [0.385, 0.215], 21.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.56, 0.24, 0.84), at(-0.44, 0.20, 0.81), at(-0.28, 0.08, 0.70)], 0.01), 0.022, 16).with(&Mesh::tube(&path(&[at(-0.56, -0.30, 0.46), at(-0.44, -0.24, 0.43), at(-0.32, -0.10, 0.46)], 0.01), 0.024, 16)), Finish::Rubber, 2.5, "radiator");
    battery(b, at(-0.42, -0.46, 0.700), 22.0);
    servo(b, at(0.620, 0.42, 0.730), 0.115);
    b.lump("heater box", boxed(at(0.570, -0.36, 0.70), [0.22, 0.120, 0.050], 0.02).with(&turned(at(0.54, -0.44, 0.66), Vec3::Z, &[[0.0, 0.0], [0.0, 0.090], [0.10, 0.085], [0.11, 0.0]], 32)), Finish::Black, 14.0, "heater box");
    b.stage = 3;
    arms(b, TYRE.hub, TRACK, [0.48, 0.33], [0.510, 0.275], false);
    b.rides("anti-roll bar", Mesh::tube(&path(&[at(-0.04, -0.58, 0.240), at(-0.26, -0.48, 0.320), at(-0.30, -0.35, 0.330), at(-0.30, 0.35, 0.330), at(-0.26, 0.48, 0.320), at(-0.04, 0.58, 0.240)], 0.015), 0.010, 12), Finish::Black, 5.0, "nose crossmember");
    steering_gear(b, 0.16, 0.335, 0.430, TYRE.hub, TRACK);
    Live { name: "rear", u: WHEELBASE, hub: TYRE.hub, track: TRACK, gear: 0.0, drives: true, steers: false, discs: false, sprung: Sprung::Leaves { y: 0.555, half: 0.70, n: 6, up: -0.045 }, kg: 84.0, portal: 0.0 }.fit(b);
    b.inner("propeller shaft", rod(at(1.16, 0.0, 0.415), at(2.92, 0.0, 0.350), 0.038), Finish::Under, 14.0, "rear axle");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        exhaust(b, n, &[at(0.42, 0.17 * s, 0.41), at(0.60, 0.21 * s, 0.27), at(0.95, 0.32 * s, 0.180), at(1.40, 0.36 * s, 0.180), at(2.10, 0.36 * s, 0.180), at(2.50, 0.36 * s, 0.260), at(2.86, 0.36 * s, 0.510), at(3.20, 0.36 * s, 0.530), at(3.52, 0.40 * s, 0.440), at(3.90, 0.62 * s, 0.340), at(4.52, 0.64 * s, 0.350)], [1.36, 2.08], [0.088, 0.044]);
    }
    b.stage = 4;
    b.lump("fuel tank", boxed(at(3.88, 0.0, 0.435), [0.40, 0.055, 0.28], 0.03).with(&Mesh::tube(&path(&[at(4.12, 0.05, 0.46), at(4.32, 0.03, 0.52), at(4.42, 0.0, 0.60)], 0.015), 0.024, 16)), Finish::Black, 62.0, "fuel tank");
    let (rim, dome) = steel_wheel(0.196, 0.082, 12, [0.012, 0.009], 5);
    // a full bright cover, dished, with a coloured middle
    let line = crate::shape::Curve::new(&[[0.086, 0.2060], [0.090, 0.2020], [0.085, 0.1950], [0.076, 0.1850], [0.074, 0.1700], [0.070, 0.1300], [0.066, 0.1000], [0.070, 0.0920], [0.086, 0.0860], [0.096, 0.0700], [0.101, 0.0400], [0.1025, 0.0002]]);
    let cover = Mesh::grid(80, 400, |a, t| {
        let [x, r] = line.at(line.len() * a);
        let k = ((t * 16.0).fract() - 0.5).abs() * 2.0;
        let x = x + 0.0050 * ease(0.25, 0.55, k) * ease(0.104, 0.116, r) * ease(0.176, 0.160, r);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, r * c, r * s)
    });
    let _ = dome;
    b.stage = 9;
    wheels(b, TYRE, WHEELBASE, [TRACK, TRACK], ["front ~ corner", "rear axle"], (&rim, Finish::Paint, 11.0), (&cover, Finish::Chrome, 1.3), Some([0.230, 0.280]), 14.0);
    b.stage = 5;
    b.lump("spare wheel", TYRE.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).moved(at(3.72, -0.24, 0.650)), Finish::Tyre, 24.0, "spare wheel");
}

fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 5;
    for (n, u, h, tall, wide, kg) in [("front seat", 1.500f32, 0.590f32, 0.47f32, 0.725f32, 20.0f32), ("rear seat", 2.470, 0.600, 0.45, 0.700, 13.0)] {
        let (c, k) = bench_seat(u, h, 0.52, tall, wide);
        b.lump(&format!("{n} cushion"), c, Finish::Leather, kg, n);
        b.lump(&format!("{n} back"), k, Finish::Leather, kg, n);
    }
    let hump = |u: f32| 0.17 - 0.05 * ease(0.8, 2.0, u);
    let lie = |a: f32, z: f32| Mesh::grid(60, 66, move |s, t| {
        let (u, y) = (a + (z - a) * s, 0.82 * (2.0 * t - 1.0));
        at(u, y, 0.326 + hump(u) * ease(0.235, 0.125, y.abs()))
    });
    b.rides("front carpet", lie(0.66, 1.79), Finish::Carpet, 13.0, "front floor");
    b.rides("rear carpet", lie(1.80, 2.60), Finish::Carpet, 10.0, "rear floor");
    b.rides("boot mat", Mesh::grid(40, 40, |s, t| at(3.64 + 0.74 * s, 0.66 * (2.0 * t - 1.0), 0.527)), Finish::Carpet, 4.0, "boot floor");
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.830, [0.88, 1.82], [0.36, 0.985], 5.5);
    casing(b, "rear door casing", "rear door ~", 0.830, [1.90, 2.62], [0.36, 0.985], 5.0);
    b.stage = 5;
    b.rides("kick panel ~", Mesh::grid(20, 30, |s, t| at(0.632 + 0.165 * s, 0.822 - 0.012 * (s * PI).sin(), 0.325 + 0.60 * t)), Finish::Leather, 0.7, "hinge post ~");
    // one deep hood over the driver's dials, a plain pale panel for the other side
    let dash = crate::shape::Curve::new(&[[0.715, 1.010], [0.800, 1.022], [0.900, 1.015], [0.960, 0.992], [0.970, 0.965], [0.950, 0.950], [0.925, 0.940], [0.918, 0.850], [0.925, 0.805], [0.940, 0.780], [0.900, 0.740], [0.82, 0.725]]);
    let sweep = |y: f32| 0.120 * (y / 0.77f32).abs().powf(3.0);
    b.sheet("dash", Mesh::grid(60, 110, |s, t| {
        let [u, h] = dash.at(dash.len() * s);
        let y = 0.765 * (2.0 * t - 1.0);
        let k = ease(0.98, 0.955, h) * ease(0.76, 0.80, h);
        at(u + sweep(y) - 0.030 * k * ease(0.0, 0.03, 0.31 - (y - 0.40).abs()), y, h - 0.016 * (y / 0.77).powi(2))
    }), Finish::Leather, 1.0, 17.0, &mild);
    let on = |y: f32, h: f32, d: f32| at(0.920 + sweep(y) + d, y, h - 0.016 * (y / 0.77).powi(2));
    b.rides("dash panel", Mesh::grid(8, 70, |s, t| on(0.06 - 0.76 * t, 0.805 + 0.125 * s, 0.006)), Finish::Second, 0.9, "dash");
    b.rides("dial panel", Mesh::grid(8, 60, |s, t| on(0.135 + 0.53 * t, 0.798 + 0.085 * s, -0.024)), Finish::Alloy, 0.7, "dash");
    let mut d = Dials::new();
    let back = Vec3::new(0.0, 0.12, -1.0).normalize();
    for (y, turn) in [(0.625f32, 0.0f32), (0.525, -0.8), (0.275, 0.6), (0.185, 1.4)] {
        d.add(on(y, 0.885, -0.016), back, 0.041, turn);
    }
    // the drum that turns under its own lens for the speed
    let drum = on(0.400, 0.935, -0.020);
    d.faces.add(&Mesh::grid(10, 30, |s, t| drum + Vec3::new(0.062 * (2.0 * t - 1.0), 0.020 * (s - 0.5) * 2.0, -0.012 * (1.0 - (2.0 * s - 1.0).powi(2)))));
    for i in 0..=12 {
        d.marks.add(&boxed(drum + Vec3::new(0.054 - 0.009 * i as f32, 0.004, -0.0135), [0.0007, if i % 3 == 0 { 0.008 } else { 0.004 }, 0.0006], 0.0004));
    }
    d.rims.add(&hoop(on(-0.045, 0.835, 0.008), Vec3::NEG_Z, 0.021, 0.003, 0.004)).add(&hoop(on(-0.215, 0.835, 0.008), Vec3::NEG_Z, 0.021, 0.003, 0.004));
    d.faces.add(&Mesh::grid(4, 12, |s, t| on(-0.075 - 0.110 * t, 0.820 + 0.030 * s, 0.009)));
    d.fit(b, "dash");
    let mut keys = Mesh::default();
    for i in 0..6 {
        let y = 0.610 - 0.036 * i as f32 - if i > 2 { 0.22 } else { 0.0 };
        keys.add(&boxed(on(y, 0.822, -0.010), [0.015, 0.0075, 0.014], 0.003));
    }
    for h in [0.800f32, 0.932] {
        let l: Vec<Vec3> = (0..=50).map(|i| on(0.06 - 0.76 * i as f32 / 50.0, h, 0.007)).collect();
        keys.add(&bead(&l, 0.003, 0.003, false));
    }
    b.rides("dash bright work", keys, Finish::Chrome, 1.0, "dash");
    b.rides("loudspeaker grille", Mesh::grid(24, 50, |s, t| at(0.78 + 0.11 * s, -0.05 - 0.22 * t, 1.026 + 0.0020 * (s * 24.0 * PI).cos() * (t * 50.0 * PI).cos())), Finish::Black, 0.2, "dash");
    let axis = Vec3::new(0.0, 0.42, -0.90);
    let wheel = at(1.180, 0.400, 0.955);
    helm(b, wheel, axis, 0.208, 0.0110, &[-1.05, 1.05, PI], at(0.64, 0.400, 0.640), at(0.22, 0.340, 0.470), Finish::Leather);
    let n = axis.normalize();
    // the gear buttons sit in the middle of the wheel
    let mut buttons = turned(wheel - n * 0.012, n, &[[0.0, 0.040], [0.010, 0.040], [0.013, 0.036], [0.011, 0.0]], 40);
    let (up, side_) = ((Vec3::Y - n * n.y).normalize(), Vec3::X);
    for i in 0..5 {
        let a = i as f32 / 5.0 * TAU;
        buttons.add(&turned(wheel - n * 0.001 + (up * a.cos() + side_ * a.sin()) * 0.026, n, &[[0.0, 0.0085], [0.005, 0.0080], [0.006, 0.0]], 18));
    }
    buttons.add(&hoop(wheel - n * 0.016, axis, 0.135, 0.0032, 0.0032));
    b.rides("wheel buttons", buttons, Finish::Chrome, 0.5, "steering column");
    pedals(b, 0.780, 0.450, &[[0.36, 0.085], [0.17, 0.030]], "bulkhead");
    b.stage = 6;
    b.rides("mirror", boxed(at(1.10, 0.0, 1.295), [0.115, 0.028, 0.009], 0.008).with(&rod(at(1.09, 0.0, 1.31), at(1.075, 0.0, 1.372), 0.005)), Finish::Chrome, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.155, 0.065, 0.008], 0.007).turned(Quat::from_rotation_x(-1.25)).moved(at(1.165, 0.320 * s, 1.352)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.7, "roof");
    b.rides("headlining", Mesh::grid(56, 50, |s, t| {
        let (u, y) = (1.13 + 1.68 * s, 0.60 * (2.0 * t - 1.0));
        at(u, y, 1.384 - 0.036 * (y / 0.62).powi(2) - 0.040 * ((u - 1.95) / 0.85).abs().powf(2.4) + 0.004 * (s * 5.0 * PI).sin().abs())
    }), Finish::Lining, 2.0, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front crossmember", "frame rail ~", 0.09, 16.0), ("nose crossmember", "frame rail ~", 0.08, 12.0), ("gearbox crossmember", "frame rail ~", 0.09, 14.0), ("axle crossmember", "frame rail ~", 0.09, 14.0), ("tail crossmember", "frame rail ~", 0.08, 12.0),
        ("sill ~", "front floor", 0.07, 9.0), ("sill ~", "rear floor", 0.07, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("front floor", "bulkhead", 0.04, 8.0), ("boot floor", "rear floor", 0.06, 7.0),
        ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 3", "rear floor", 0.02, 7.0),
        ("rear seat wall", "boot floor", 0.10, 7.0), ("rear seat wall", "parcel shelf", 0.03, 6.0), ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "scuttle panel", 0.10, 7.0),
        ("hinge post ~", "sill ~", 0.07, 11.0), ("hinge post ~", "bulkhead", 0.13, 9.0), ("hinge post ~", "scuttle box", 0.08, 10.0), ("screen post ~", "hinge post ~", 0.06, 11.0), ("screen post ~", "scuttle panel", 0.09, 8.0), ("screen post ~", "roof rail ~", 0.05, 9.0), ("screen post ~", "roof", 0.07, 7.0), ("screen post ~", "screen header", 0.08, 8.0),
        ("centre post ~", "sill ~", 0.06, 11.0), ("rear post ~", "roof rail ~", 0.06, 9.0), ("rear post ~", "roof", 0.08, 7.0), ("rear post ~", "quarter panel ~", 0.16, 7.0), ("rear post ~", "rear wheelhouse ~", 0.13, 8.0), ("rear post ~", "rear seat wall", 0.19, 7.0),
        ("roof rail ~", "roof", 0.07, 7.0), ("roof rail ~", "screen header", 0.07, 7.0), ("roof bow", "roof", 0.05, 3.0), ("roof bow", "roof rail ~", 0.08, 5.0), ("screen header", "roof", 0.06, 6.0), ("rear header", "roof", 0.06, 6.0),
        ("roof", "quarter panel ~", 0.10, 7.0), ("quarter panel ~", "tail panel", 0.035, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.07, 7.0), ("tail panel", "parcel shelf", 0.13, 6.0), ("tail panel", "lower back", 0.05, 7.0), ("lower back", "boot floor", 0.07, 7.0), ("rear wheelhouse ~", "boot floor", 0.08, 7.0), ("sill ~", "quarter panel ~", 0.13, 8.0),
        ("apron ~", "bulkhead", 0.05, 7.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.03, 4.0), ("boot lid frame", "boot lid", 0.03, 4.0),
        ("nose panel", "front wing ~", 0.03, 5.0), ("nose panel", "grille", 0.05, 3.0), ("grille", "grille backing", 0.07, 3.0), ("side grille ~", "side grille backing ~", 0.06, 3.0), ("side grille ~", "front wing ~", 0.05, 3.0), ("lamp plate ~", "front wing ~", 0.05, 3.0), ("front valance", "front wing ~", 0.10, 4.0),
        ("windscreen", "roof", 0.05, 2.0), ("windscreen", "scuttle panel", 0.09, 2.0), ("rear window", "roof", 0.05, 2.0), ("rear window", "tail panel", 0.09, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach, pitch, kn) in [("front wing ~", "apron ~", 0.13, 0.15, 8.0), ("front wing ~", "scuttle panel", 0.05, 0.12, 7.0)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", at(0.80, 0.92, 0.80), 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.80, 0.92, 0.45), 9.0);
    b.bolt("radiator support", "nose panel", at(-0.68, 0.20, 0.80), 7.0);
    b.bolt("radiator support", "front wing ~", at(-0.66, 0.72, 0.80), 9.0);
    b.bolt("radiator support", "nose crossmember", at(-0.63, 0.37, 0.43), 12.0);
    b.bolt("apron ~", "frame rail ~", at(0.25, 0.50, 0.41), 9.0);
    b.bolt("apron ~", "frame rail ~", at(-0.45, 0.50, 0.43), 9.0);
    for d in [-0.03, 0.03] {
        b.bolt("front bumper bracket ~", "frame rail ~", at(-0.64, 0.42, 0.440 + d), 26.0);
        b.bolt("front bumper bracket ~", "front bumper ~", at(-0.825, 0.42, 0.470 + d), 20.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(4.35, 0.485, 0.420 + d), 26.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(4.610, 0.485, 0.540 + d), 20.0);
    }
    b.bolt("front bumper ~", "front wing ~", at(-0.36, 0.99, 0.50), 6.0);
    b.bolt("rear bumper", "quarter panel ~", at(4.18, 0.99, 0.57), 6.0);
    for (u, y, kn, on) in [(0.98, 0.60, 24.0, "front floor"), (1.55, 0.62, 24.0, "front floor"), (2.25, 0.62, 24.0, "rear floor"), (2.90, 0.49, 24.0, "boot floor"), (4.20, 0.485, 22.0, "boot floor")] {
        b.bolt(on, "frame rail ~", at(u, y, if u > 2.6 { 0.47 } else { 0.29 }), kn);
    }
    for d in [0.0, 0.06] {
        b.bolt("hood frame", "scuttle box", at(0.60 + d, 0.50, 0.97), 10.0);
        b.bolt("boot lid frame", "tail panel", at(3.46 + d, 0.55, 1.03), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.60, 0.20, 0.92), 7.0);
    b.bolt_once("boot lid", "lower back", at(4.44, 0.0, 0.76), 7.0);
    for h in [0.50, 0.84] {
        b.bolt("front door ~", "hinge post ~", at(0.850, 0.92, h), 20.0);
        b.bolt("rear door ~", "centre post ~", at(1.865, 0.92, h), 20.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.850, 0.92, 0.80), 11.0);
    b.bolt("rear door ~", "rear post ~", at(2.82, 0.90, 0.80), 11.0);
    b.bolt("engine block", "front crossmember", at(0.02, 0.16, 0.33), 28.0);
    b.bolt_once("gearbox", "gearbox crossmember", at(1.00, 0.0, 0.31), 20.0);
    b.bolt("upper arm ~", "frame rail ~", at(-0.10, 0.45, 0.47), 26.0);
    b.bolt("upper arm ~", "frame rail ~", at(0.12, 0.45, 0.46), 26.0);
    b.bolt("lower arm ~", "front crossmember", at(-0.05, 0.34, 0.29), 30.0);
    b.bolt("lower arm ~", "front crossmember", at(0.09, 0.34, 0.29), 30.0);
    for u in [0.12, 0.20] {
        b.bolt_once("steering box", "frame rail left", at(u, 0.38, 0.41), 14.0);
    }
    b.bolt("radiator", "radiator support", at(-0.62, 0.37, 0.78), 6.0);
    b.bolt("radiator", "radiator support", at(-0.62, 0.37, 0.50), 6.0);
    for u in [-0.50, -0.34] {
        b.bolt_once("battery", "apron right", at(u, -0.56, 0.64), 4.0);
    }
    for y in [0.35, 0.49] {
        b.bolt_once("brake booster", "bulkhead", at(0.625, y, 0.73), 9.0);
    }
    b.bolt_once("heater box", "bulkhead", at(0.625, -0.24, 0.74), 6.0);
    b.bolt_once("heater box", "bulkhead", at(0.625, -0.48, 0.66), 6.0);
    b.bolt("rear leaf spring ~", "frame rail ~", at(2.48, 0.575, 0.33), 30.0);
    b.bolt("rear leaf spring ~", "frame rail ~", at(3.84, 0.52, 0.40), 26.0);
    for u in [3.70, 4.06] {
        b.bolt("fuel tank", "boot floor", at(u, 0.25, 0.50), 8.0);
    }
    b.bolt_once("spare wheel", "boot floor", at(3.72, -0.38, 0.54), 6.0);
    b.bolt_once("spare wheel", "boot floor", at(3.72, -0.10, 0.54), 6.0);
    b.bolt("silencer ~", "front floor", at(1.50, 0.36, 0.26), 3.0);
    b.bolt("silencer ~", "rear floor", at(1.98, 0.36, 0.26), 3.0);
    b.bolt("tail pipe ~", "frame rail ~", at(3.84, 0.54, 0.38), 2.0);
    for y in [0.30, 0.66] {
        b.bolt("front seat cushion", "front floor", at(1.30, y, 0.37), 9.0);
        b.bolt("front seat cushion", "front floor", at(1.70, y, 0.37), 9.0);
        b.bolt("rear seat cushion", "rear floor", at(2.30, y, 0.38), 7.0);
        b.bolt("rear seat back", "rear seat wall", at(2.88, y, 0.80), 6.0);
    }
    b.weld("dash", "scuttle box", 0.12, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.88, 0.80, 0.86), 9.0);
    b.bolt_once("steering column", "dash", at(0.93, 0.40, 0.79), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.625, 0.40, 0.635), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    glasshouse(&mut b);
    face(&mut b);
    stern(&mut b);
    trim(&mut b);
    joints(&mut b);
    b.done()
}
