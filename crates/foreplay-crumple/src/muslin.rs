// SPDX-License-Identifier: MPL-2.0
//! Muslin: an ambulance of the 2000s. A van's cab with a square body of aluminium behind it, tall
//! enough to stand in: a wheeled stretcher that rolls out and stands up on its legs, cabinets with
//! sliding panes, a bench, a seat at the patient's head, oxygen, a heart monitor, and lockers
//! outside that open from the street.

use crate::heavy::{Gang, belt, big_wheel, elbow, frame, girdle, glaze, handrail, hoop, hot, lens, letters, light, line, mild, pew, pipe, poly, radiator, square, square_lamp, tread_plate, weigh};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, boxed, bullet, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, blade, glide, smooth_max, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "muslin",
    trim: Trim { paint: [0.82, 0.82, 0.80], second: [0.80, 0.13, 0.008], metal: 0.0, seats: [0.035, 0.060, 0.095], carpet: [0.26, 0.27, 0.28] },
    weighs: 4600.0,
    drives: Drives { low: false, top_speed: 36.0, to_sixty: 17.0, grip: 0.72, front_drive: 0.0, redline_rpm: 4200.0, drag_area: 3.6, spring: 145_000.0 },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 0.780;
const REAR: f32 = 4.790;
const GANG: Gang = Gang {
    tyre: Tyre { r: 0.374, wide: 0.223, bead: 0.203, hub: 0.360, blocks: false },
    base: REAR - AXLE, track: 1.750, rear_track: 2.020, twin: 0.262, springs: [0.430, 0.500], long: [0.54, 0.70], kg: 0.80,
    rim: Finish::White, hub: Finish::Steel, holes: [8, 8], drive: 1.0,
};
const FLOOR: f32 = 0.840;
/// Front and back of the body.
const BOX: [f32; 2] = [2.500, 6.840];
const HEAD: f32 = 2.692;

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The van's cabin, open behind where the body takes over.
fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let f = glide(&[[0.50, 0.900], [1.26, 0.900], [1.34, 0.950], [1.46, 1.060], [1.92, 1.540], [2.02, 1.690], [2.11, 2.05]], q.z) + 0.150 * (q.y / 0.95).powi(2) * ease(1.20, 1.45, q.z) - q.x;
    let side = q.y - glide(&[[0.50, 0.940], [0.70, 0.985], [1.05, 1.003], [1.30, 0.985], [1.40, 0.965], [1.95, 0.835], [2.12, 0.78]], q.z);
    let walls = smooth_max(f, side, 0.15);
    smooth_max(walls, q.z - (2.105 - 0.055 * (q.y / 0.8).powi(2)), 0.22).max(0.52 - q.z).max(q.x - 2.90)
}

const CAB: Hull = Hull { skin: cabin, nose: 0.898 - AXLE, tail: 2.900 - AXLE, wide: 1.004, low: 0.560, high: 2.107 };

/// The short nose.
fn bonnet(p: Vec3) -> f32 {
    let q = r(p);
    let top = glide(&[[0.12, 1.075], [0.22, 1.135], [0.50, 1.215], [1.05, 1.335]], q.x) - 0.045 * (q.y / 0.95).abs().powi(3);
    let half = glide(&[[0.12, 0.945], [0.40, 0.992], [1.05, 1.003]], q.x) - 0.050 * ease(0.80, 0.52, q.z);
    let front = 0.125 + 0.090 * (q.y / 0.95).powi(4) + 0.050 * ease(0.92, 1.12, q.z) - q.x;
    smooth_max(smooth_max(front, q.y - half, 0.12), q.z - top, 0.10).max(0.48 - q.z).max(q.x - 2.60)
}

const NOSE: Hull = Hull { skin: bonnet, nose: 0.123 - AXLE, tail: 2.600 - AXLE, wide: 1.004, low: 0.560, high: 1.345 };

/// The box: flat sheets between round corner posts.
fn module(p: Vec3) -> f32 {
    let q = r(p);
    let ends = (BOX[0] - q.x).max(q.x - BOX[1]);
    let walls = smooth_max(ends, q.y - 1.220, 0.13);
    smooth_max(walls, q.z - (HEAD - 0.012 * (q.y / 1.2).powi(2)), 0.13).max(0.50 - q.z)
}

const BODY: Hull = Hull { skin: module, nose: BOX[0] - AXLE, tail: BOX[1] - AXLE, wide: 1.220, low: 0.600, high: HEAD };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let h = if x < 0.92 { &NOSE } else { &CAB };
    let p = h.side(x - AXLE, z);
    p + h.out(p) * out
}

fn end(h: &Hull, y: f32, z: f32, out: f32) -> (Vec3, Vec3) {
    let p = h.end(y.abs(), z, false);
    let o = h.out(p);
    let p = p + o * out;
    (Vec3::new(p.x.copysign(y), p.y, p.z), Vec3::new(o.x.copysign(y), o.y, o.z))
}

const GAP: f32 = 0.0028;

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.95 || q.z < 1.2 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.870, 1.360], [0.870, 1.360], [0.745, 1.955], [-0.745, 1.955]], 0.075)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.020, 1.350], [1.130, 0.800], [1.130, 0.620], [2.170, 0.620], [2.190, 1.350], [2.150, 1.990], [1.670, 1.990]], 0.045)
}

fn door_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.170, 1.375], [2.110, 1.375], [2.085, 1.925], [1.690, 1.925]], 0.040)
}

fn arch(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    GANG.arch(q.x - AXLE, q.z, rear, 0.470, if rear { 0.450 } else { 0.430 })
}

fn lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 1.03 { return 1.0; }
    (q.y - 0.760).max(0.205 - q.x)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.45 { return 1.0; }
    square(q.y, q.z, [-0.870, 0.750], [0.870, 1.035], 0.045)
}

/// A door in the side of the box: its corners, and which side it is on (1 = left, -1 = right).
const LOCKERS: [([[f32; 2]; 2], f32); 7] = [
    ([[2.630, 0.660], [3.120, 2.080]], 1.0),
    ([[3.220, 0.660], [4.180, 1.240]], 1.0),
    ([[5.380, 0.660], [6.640, 1.460]], 1.0),
    ([[2.620, 0.660], [2.990, 2.080]], -1.0),
    ([[5.380, 0.660], [5.900, 1.240]], -1.0),
    ([[6.000, 0.660], [6.640, 2.080]], -1.0),
    ([[3.130, 0.640], [3.980, 2.380]], -1.0),
];
/// The last of them is the way in.
const WAY_IN: usize = 6;

fn locker(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    let (v, s) = LOCKERS[i];
    if p.x * s < 1.0 { return 1.0; }
    square(q.x, q.z, v[0], v[1], 0.045)
}

fn way_glass(p: Vec3) -> f32 {
    let q = r(p);
    if p.x > -1.0 { return 1.0; }
    square(q.x, q.z, [3.270, 1.620], [3.840, 2.200], 0.060)
}

fn side_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.0 || p.x > -1.0 { return 1.0; }
    square(q.x, q.z, [4.330, 1.620], [5.250, 2.050], 0.060)
}

fn tail_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 6.6 { return 1.0; }
    square(q.y, q.z, [0.002, 0.740], [0.700, 2.380], 0.020)
}

fn tail_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 6.6 { return 1.0; }
    square(q.y, q.z, [0.120, 1.560], [0.585, 2.140], 0.060)
}

fn cab(b: &mut Bench) {
    let mild = mild();
    let hem = |m: Mesh| m.hem(0.003, 0.014, |p| p.x.abs() > 1e-4);
    let skin = CAB.half(0.018, |p| { let q = r(p); -0.005 * (-((q.z - 1.130) / 0.013).powi(2)).exp() * ease(0.85, 0.9, q.y) }).keep(|p| r(p).x - 2.470);
    b.stage = 6;
    let (roof, low) = skin.drop(door).drop(screen).cut(|p| 2.005 - p.y);
    b.sheet("roof", hem(roof.clone()).both(), Finish::Paint, 1.1, 0.0, &mild);
    b.rides("headlining", roof.offset(-0.045).both(), Finish::Lining, 5.0, "roof");
    b.sheet("cab shell", hem(low).both(), Finish::Paint, 1.1, 0.0, &mild);
    glaze(b, &CAB, "windscreen", skin.keep(screen).both(), "cab shell", true, false);
    let leaf = skin.keep(|p| door(p) + GAP);
    b.sheet("front door ~", leaf.drop(door_glass).hem(0.003, 0.022, |_| true), Finish::Paint, 1.1, 0.0, &mild);
    glaze(b, &CAB, "front door glass ~", skin.keep(door_glass), "front door ~", false, false);
    b.stage = 8;
    let stripe = |p: Vec3| { let q = r(p); (q.z - 1.240).abs() - 0.060 };
    b.rides("door stripe ~", leaf.drop(door_glass).keep(stripe).offset(0.0015), Finish::Second, 0.1, "front door ~");
    let card = |x: f32, z: f32, deep: f32| on_side(x, z, -deep);
    b.rides("door card ~", Mesh::grid(50, 40, |s, t| { let (x, z) = (1.170 + 0.970 * s, 0.670 + 0.660 * t); card(x, z, 0.058 + 0.030 * ease(0.85, 0.92, z) * ease(1.12, 1.05, z)) }).flipped(), Finish::Lining, 5.0, "front door ~");
    b.rides("arm rest ~", Mesh::sweep(&path(&[card(1.42, 1.08, 0.085), card(1.70, 1.095, 0.095), card(2.02, 1.105, 0.085)], 0.02), &ellipse(0.032, 0.026, 18), true, false, |_| Vec3::Y, bullet), Finish::Black, 1.0, "front door ~");
    let k = on_side(2.050, 1.215, 0.0);
    b.rides("door handle ~", boxed(k, [0.010, 0.024, 0.075], 0.006).with(&boxed(k + Vec3::new(0.010, 0.004, 0.0), [0.006, 0.010, 0.060], 0.004)), Finish::Black, 0.4, "front door ~");

    b.stage = 7;
    let nose = NOSE.half(0.017, |p| 0.010 * ease(0.050, 0.010, arch(p, false).abs())).keep(|p| r(p).x - 0.900).drop(|p| p.y - 0.570).drop(|p| arch(p, false)).drop(mouth);
    b.sheet("front wing ~", nose.keep(|p| -lid(p)).hem(0.003, 0.016, |_| true), Finish::Paint, 1.1, 0.0, &mild);
    b.sheet("hood", hem(nose.keep(|p| lid(p) + GAP)).both(), Finish::Paint, 1.1, 0.0, &mild);
    let inner = |x: f32, y: f32| { let mut z = 1.02; while bonnet(Vec3::new(y.abs(), z, AXLE - x)) < 0.0 { z += 0.004; } z };
    b.sheet("hood frame", Mesh::grid(24, 50, |s, t| { let (x, y) = (0.280 + 0.560 * s, 0.680 * (2.0 * t - 1.0)); c(x, y, inner(x, y) - 0.028 - 0.010 * ((x * 14.0).sin() * (y * 11.0).cos()).abs()) }), Finish::Under, 0.9, 0.0, &mild);
    // written backward, to be read in a mirror
    b.rides("hood letters", letters("AMBULANCE", 0.150, 0.024, |x, z| { let (x, z) = (-x, 0.330 + 1.30 * (0.150 - z)); let h = inner(z + 0.12, x); (c(z + 0.12, x, h + 0.001), Vec3::Y) }), Finish::Second, 0.2, "hood");
    let front = |y: f32, z: f32, o: f32| end(&NOSE, y, z, o).0;
    let mut bars = Mesh::default();
    for i in 0..5 {
        bars.add(&bead(&(0..=40).map(|k| front(0.560 * (k as f32 / 20.0 - 1.0), 0.785 + 0.054 * i as f32, -0.018)).collect::<Vec<_>>(), 0.007, 0.006, false));
    }
    for i in 0..13 {
        let y = -0.540 + 0.090 * i as f32;
        bars.add(&Mesh::sweep(&[0.765f32, 0.83, 0.89, 0.95, 1.020].map(|z| front(y, z, -0.022)), &ellipse(0.005, 0.005, 8), true, false, |_| Vec3::Z, |_| 1.0));
    }
    b.rides("grille", bars, Finish::Steel, 3.0, "nose panel");
    b.rides("grille tray", Mesh::grid(12, 60, |s, t| front(0.870 * (2.0 * t - 1.0), 0.745 + 0.295 * s, -0.060)), Finish::Black, 1.5, "nose panel");
    square_lamp(b, "headlamp", front(0.715, 0.893, -0.006), (Vec3::Z + Vec3::X * 0.10).normalize(), [0.115, 0.095], "nose panel");
    let (p, o) = end(&NOSE, 0.915, 0.893, 0.0);
    b.rides("turn signal ~", lens(p, (o + Vec3::Z * 0.5).normalize(), [0.040, 0.105, 0.018]), Finish::Amber, 0.3, "front wing ~");
    b.sheet("nose panel", Mesh::grid(6, 70, |s, t| front(0.870 * (2.0 * t - 1.0), 1.030 + 0.045 * s, -0.012)).with(&Mesh::grid(12, 70, |s, t| front(0.870 * (2.0 * t - 1.0), 0.575 + 0.180 * s, -0.008))).with(&Mesh::grid(26, 6, |s, t| front(0.582 + 0.018 * t, 0.60 + 0.46 * s, -0.030))).with(&Mesh::grid(26, 6, |s, t| front(-0.600 + 0.018 * t, 0.60 + 0.46 * s, -0.030))), Finish::Black, 1.4, 0.0, &mild);
    for (n, y) in [("grille lamp left", 0.330f32), ("grille lamp right", -0.330)] {
        b.rides(n, lens(front(y, 0.893, 0.006), Vec3::Z, [0.085, 0.045, 0.030]), Finish::RedLens, 0.5, "nose panel");
    }
    b.stage = 8;
    let m = c(1.180, 1.240, 1.480);
    let k = on_side(1.160, 1.330, 0.0);
    b.rides("mirror ~", boxed(m, [0.110, 0.150, 0.040], 0.030).with(&pipe(&[k + Vec3::Y * 0.02, Vec3::new(k.x + 0.08, m.y + 0.02, m.z), m], 0.016)).with(&pipe(&[k - Vec3::Y * 0.09, Vec3::new(k.x + 0.08, m.y - 0.09, m.z), m - Vec3::Y * 0.09], 0.016)), Finish::Black, 3.4, "front door ~");
    b.rides("mirror glass ~", boxed(m + Vec3::new(0.0, 0.035, -0.0405), [0.096, 0.095, 0.001], 0.0008).with(&boxed(m + Vec3::new(0.0, -0.105, -0.0405), [0.096, 0.036, 0.001], 0.0008)), Finish::Mirror, 0.5, "front door ~");
    let wipe = |y0: f32, y1: f32| {
        let (p, o) = end(&CAB, y0, 1.325, 0.0);
        let l: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; end(&CAB, y1 + (y0 - y1) * t * 0.9 - 0.02, 1.385 + 0.08 * (1.0 - t), 0.013).0 }).collect();
        turned(p, Vec3::Y, &[[-0.01, 0.016], [0.018, 0.014], [0.022, 0.0]], 24).with(&pipe(&[p + Vec3::Y * 0.014, p.lerp(l[7], 0.5) + o * 0.022, l[7] + o * 0.007], 0.0045)).with(&Mesh::tube(&l, 0.0055, 8))
    };
    b.rides("wipers", wipe(0.55, 0.05).with(&wipe(-0.10, -0.62)), Finish::Black, 1.4, "cab shell");
    b.rides("cab step ~", tread_plate(1.02, 0.20, |a, w| c(1.14 + a, 0.830 + w, 0.480)).thick(0.004).with(&rod(c(1.30, 0.50, 0.58), c(1.30, 0.99, 0.474), 0.015)).with(&rod(c(2.00, 0.50, 0.58), c(2.00, 0.99, 0.474), 0.015)), Finish::Steel, 9.0, "rocker ~");
}

/// Walls, lockers and doors of the box, its lamps and lettering.
fn outside(b: &mut Bench, k: f32) {
    let alloy = light();
    let hem = |m: Mesh| m.hem(0.004, 0.018, |p| p.x.abs() > 1e-4);
    let skin = BODY.half(0.024, |_| 0.0);
    // the way through from the cab
    let through = |p: Vec3| { let q = r(p); if q.x > 2.7 { 1.0 } else { (cabin(c(2.5, q.y, q.z)) + 0.045).max(0.90 - q.z) } };
    let ahead = |p: Vec3| r(p).x - 2.575;
    let behind = |p: Vec3| 6.765 - r(p).x;
    let above = |p: Vec3| 2.605 - p.y;
    b.stage = 7;
    let (roof, wall) = skin.cut(above);
    b.sheet("module roof", hem(roof).both(), Finish::Paint, 3.4, 0.0, &alloy);
    b.sheet("module front", hem(wall.keep(ahead).drop(through)).both(), Finish::Paint, 3.6, 0.0, &alloy);
    let band = |p: Vec3| { let q = r(p); ((q.z - 1.240).abs() - 0.060).min((q.z - 1.130).abs() - 0.012) };
    let flat = wall.drop(ahead).drop(behind).drop(|p| arch(p, true));
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let all = if s > 0.0 { flat.clone() } else { flat.mirrored() };
        let holes = |p: Vec3| (0..LOCKERS.len()).map(|i| locker(i, p)).fold(1.0, f32::min).min(side_glass(p));
        let m = all.drop(holes);
        let on = format!("module side {n}");
        b.sheet(&on, m.clone().hem(0.004, 0.020, |_| true), Finish::Paint, 3.6, 0.0, &alloy);
        b.rides(&format!("module stripe {n}"), m.keep(band).offset(0.0015), Finish::Second, 0.4, &on);
        for (i, (v, side)) in LOCKERS.into_iter().enumerate() {
            if side != s { continue; }
            let name = if i == WAY_IN { "side entry door".to_string() } else { format!("locker door {}", i + 1) };
            let hinge = c(v[0][0], s * 1.220, 0.8);
            let turn = Quat::from_rotation_y(-s * if i == WAY_IN { 1.45 } else { 1.75 } * if s < 0.0 || i == 0 || i == 2 { k } else { 0.0 });
            let swing = |m: Mesh| m.map(|p| hinge + turn * (p - hinge));
            let leaf = all.keep(|p| locker(i, p) + GAP);
            let leaf = if i == WAY_IN { leaf.drop(way_glass) } else { leaf };
            b.sheet(&name, swing(leaf.clone().hem(0.004, 0.024, |_| true)), Finish::Paint, 2.4, 0.0, &alloy);
            let l = leaf.keep(band).offset(0.0015);
            if !l.tris.is_empty() {
                b.rides(&format!("{name} stripe"), swing(l), Finish::Second, 0.1, &name);
            }
            // a paddle in a bright dish
            let p = c(v[1][0] - 0.075, s * 1.222, if i == WAY_IN { 1.400 } else { 0.5 * (v[0][1] + v[1][1]) });
            b.rides(&format!("{name} latch"), swing(boxed(p, [0.004, 0.062, 0.050], 0.003).with(&boxed(p + Vec3::X * s * 0.008, [0.006, 0.040, 0.030], 0.004))), Finish::Steel, 0.7, &name);
            let seam = rod(c(v[0][0] - 0.004, s * 1.226, v[0][1] + 0.03), c(v[0][0] - 0.004, s * 1.226, v[1][1] - 0.03), 0.008);
            b.rides(&format!("{name} hinge"), seam, Finish::Steel, 1.0, &on);
            if i == WAY_IN {
                b.rides("side entry glass", swing(all.keep(way_glass).offset(-0.004)), Finish::Pane, 6.0, &name);
                b.rides("side entry glass seal", swing(bead(&crate::works::rim_of(&all.keep(way_glass), 200), 0.012, 0.010, true)), Finish::Rubber, 0.5, &name);
                b.rides("side entry lining", swing(Mesh::grid(20, 40, |a, t| c(v[0][0] + 0.03 + 0.79 * a, -1.170, 0.70 + 0.88 * t))), Finish::White, 4.0, &name);
                let g = c(v[1][0] - 0.12, -1.165, 1.10);
                b.rides("side entry grip", swing(handrail(g, g + Vec3::Y * 0.36, Vec3::X * 0.05, 0.013)), Finish::Steel, 1.0, &name);
            }
        }
    }
    b.rides("side window", flat.mirrored().keep(side_glass).offset(-0.004), Finish::Pane, 9.0, "module side right");
    b.rides("side window seal", bead(&crate::works::rim_of(&flat.mirrored().keep(side_glass), 200), 0.012, 0.010, true), Finish::Rubber, 0.6, "module side right");
    // trays and walls inside the lockers
    for (i, (v, s)) in LOCKERS.into_iter().enumerate().take(WAY_IN) {
        let (xa, xz, deep) = (v[0][0] - 0.035, v[1][0] + 0.035, if v[1][1] > 1.5 { 0.700 } else { 0.660 });
        let floor = |h: f32| Mesh::grid(20, 16, |a, t| c(xa + (xz - xa) * a, s * (deep + 0.50 * t), h));
        let wall = |x: f32| Mesh::grid(24, 14, |a, t| c(x, s * (deep + 0.50 * t), v[0][1] - 0.012 + (v[1][1] - v[0][1] + 0.045) * a));
        let mut m = floor(v[0][1] - 0.012).with(&floor(v[1][1] + 0.033)).with(&wall(xa)).with(&wall(xz)).with(&Mesh::grid(24, 20, |a, t| c(xa + (xz - xa) * a, s * deep, v[0][1] - 0.012 + (v[1][1] - v[0][1] + 0.045) * t)));
        if v[1][1] > 1.3 {
            m.add(&floor(0.5 * (v[0][1] + v[1][1])));
        }
        b.sheet(&format!("locker {}", i + 1), m, Finish::White, 2.0, 0.0, &alloy);
    }
    // what they hold
    let bottle = |m: Vec3, q: f32, tall: f32| turned(m, Vec3::Y, &[[0.0, 0.0], [0.0, q * 0.8], [0.02, q], [tall * 0.84, q], [tall * 0.94, q * 0.5], [tall * 0.95, q * 0.25], [tall, q * 0.25], [tall, 0.0]], 40);
    b.rides("oxygen cylinder", bottle(c(2.870, 0.960, 0.665), 0.115, 0.68), Finish::Steel, 42.0, "locker 1");
    b.rides("oxygen regulator", boxed(c(2.870, 0.960, 1.335), [0.035, 0.030, 0.030], 0.01).with(&turned(c(2.870, 1.00, 1.335), Vec3::X, &[[0.0, 0.030], [0.02, 0.030], [0.024, 0.0]], 30)), Finish::Chrome, 1.0, "locker 1");
    b.rides("splints", (0..4).fold(Mesh::default(), |m, i| m.with(&boxed(c(5.95, 0.92 + 0.045 * i as f32, 1.170), [0.016, 0.075, 0.480], 0.008))), Finish::AmberLens, 6.0, "locker 3");
    b.rides("tool chest", boxed(c(5.70, 0.93, 0.790), [0.170, 0.135, 0.240], 0.015).with(&handrail(c(5.62, 0.93, 0.92), c(5.78, 0.93, 0.92), Vec3::Y * 0.04, 0.008)), Finish::Red, 18.0, "locker 3");
    b.rides("carry boards", (0..3).fold(Mesh::default(), |m, i| m.with(&boxed(c(6.14 + 0.085 * i as f32, -0.950, 1.010), [0.205, 0.330, 0.022], 0.018))), Finish::AmberLens, 15.0, "locker 6");
    b.rides("stair chair", elbow(&[c(6.50, -0.80, 0.70), c(6.50, -0.80, 1.30), c(6.50, -1.10, 1.30), c(6.50, -1.10, 0.70)], 0.013, 0.05).with(&boxed(c(6.50, -0.95, 1.02), [0.140, 0.190, 0.012], 0.01)), Finish::Black, 9.0, "locker 6");

    // the tail and its two doors
    let back = wall.keep(behind);
    b.sheet("module tail", hem(back.drop(|p| tail_door(p) - GAP)).both(), Finish::Paint, 3.6, 0.0, &alloy);
    let leaf = back.keep(|p| tail_door(p) + GAP);
    let hinge = c(BOX[1], 0.700, 1.5);
    let turn = Quat::from_rotation_y(-1.95 * k);
    let swing = |m: Mesh| m.map(|p| hinge + turn * (p - hinge));
    b.sheet("tail door ~", swing(leaf.drop(tail_glass).hem(0.004, 0.030, |_| true)), Finish::Paint, 3.4, 0.0, &alloy);
    b.rides("tail door stripe ~", swing(leaf.keep(band).offset(0.0015)), Finish::Second, 0.1, "tail door ~");
    b.rides("tail door glass ~", swing(leaf.keep(tail_glass).offset(-0.004)), Finish::Pane, 3.0, "tail door ~");
    b.rides("tail door seal ~", swing(bead(&crate::works::rim_of(&leaf.keep(tail_glass), 180), 0.012, 0.010, true)), Finish::Rubber, 0.4, "tail door ~");
    b.rides("tail door lining ~", swing(Mesh::grid(16, 36, |a, t| c(BOX[1] - 0.045, 0.03 + 0.64 * a, 0.78 + 0.72 * t)).with(&Mesh::grid(6, 20, |a, t| c(BOX[1] - 0.047, 0.03 + 0.64 * t, 1.010 + 0.10 * a)))), Finish::White, 4.0, "tail door ~");
    let g = c(BOX[1] + 0.003, 0.085, 1.330);
    b.rides("tail door handle ~", swing(boxed(g, [0.040, 0.075, 0.004], 0.003).with(&boxed(g - Vec3::Z * 0.010, [0.022, 0.050, 0.007], 0.004))), Finish::Steel, 0.8, "tail door ~");
    let q = |z: f32| rod(c(BOX[1] + 0.006, 0.710, z - 0.05), c(BOX[1] + 0.006, 0.710, z + 0.05), 0.011);
    b.rides("tail door hinges ~", q(0.95).with(&q(1.55)).with(&q(2.20)), Finish::Steel, 1.5, "module tail");
    let g = c(BOX[1] - 0.047, 0.14, 1.55 - 0.40);
    b.rides("tail door grip ~", swing(handrail(g, g + Vec3::X * 0.42, Vec3::Z * 0.045, 0.012)), Finish::Steel, 1.0, "tail door ~");

    b.stage = 9;
    // red lamps high at every corner, white ones to work by
    let lamp = |m: Vec3, d: Vec3, half: [f32; 2]| { let q = Quat::from_rotation_arc(Vec3::Z, d); (lens(m + d * 0.012, d, [half[0], half[1], 0.026]), boxed(Vec3::ZERO, [half[0] + 0.018, half[1] + 0.018, 0.012], 0.006).turned(q).moved(m)) };
    for (n, set, d, f, on) in [
        ("front warning", vec![c(BOX[0] - 0.004, 1.02, 2.460), c(BOX[0] - 0.004, 0.62, 2.460)], Vec3::Z, Finish::RedLens, "module front"),
        ("front centre lamp", vec![c(BOX[0] - 0.004, 0.22, 2.460)], Vec3::Z, Finish::LampGlass, "module front"),
        ("side warning", vec![c(2.72, 1.224, 2.470), c(6.62, 1.224, 2.470)], Vec3::X, Finish::RedLens, "module side ~"),
        ("scene lamp", vec![c(4.150, 1.224, 2.470), c(5.280, 1.224, 2.470)], Vec3::X, Finish::LampGlass, "module side ~"),
        ("tail warning", vec![c(BOX[1] + 0.004, 1.02, 2.470)], -Vec3::Z, Finish::RedLens, "module tail"),
        ("tail work lamp", vec![c(BOX[1] + 0.004, 0.680, 2.490)], -Vec3::Z, Finish::LampGlass, "module tail"),
    ] {
        let (mut l, mut rim) = (Mesh::default(), Mesh::default());
        for m in set {
            let (a, e) = lamp(m, d, [0.110, 0.070]);
            l.add(&a);
            rim.add(&e);
        }
        b.rides(&format!("{n} ~"), l, f, 1.0, on);
        b.rides(&format!("{n} rim ~"), rim, Finish::Steel, 0.6, on);
    }
    let mut marks = Mesh::default();
    for y in [-1.0f32, -0.16, 0.0, 0.16, 1.0] {
        marks.add(&lens(c(BOX[0] - 0.002, y, 2.590), Vec3::Z, [0.034, 0.014, 0.020]));
    }
    b.rides("front markers", marks, Finish::Amber, 0.3, "module front");
    for (n, z, f) in [("tail lamp ~", 1.010f32, Finish::Red), ("tail turn signal ~", 0.880, Finish::Amber), ("reversing lamp ~", 0.750, Finish::LampGlass)] {
        b.rides(n, lens(c(BOX[1] + 0.003, 1.000, z), -Vec3::Z, [0.085, 0.050, 0.020]), f, 0.4, "module tail");
    }
    let side = |s: f32, text: &str, x0: f32, z0: f32, tall: f32, bold: f32| letters(text, tall, bold, |x, z| (c(x0 + s * x, s * 1.2225, z0 + z), Vec3::X * s));
    b.rides("lettering left", side(1.0, "AMBULANCE", 4.650, 2.060, 0.230, 0.036).with(&side(1.0, "SELVEDGE COUNTY RESCUE", 4.650, 1.860, 0.105, 0.017)).with(&side(1.0, "MEDIC 7", 4.650, 1.520, 0.150, 0.024)), Finish::Second, 0.3, "module side left");
    b.rides("lettering right", side(-1.0, "AMBULANCE", 5.050, 2.180, 0.160, 0.026).with(&side(-1.0, "MEDIC 7", 4.800, 1.400, 0.120, 0.019)), Finish::Second, 0.3, "module side right");
    b.rides("front letters", letters("AMBULANCE", 0.125, 0.020, |x, z| (c(BOX[0] - 0.003, x, 2.235 + z), Vec3::Z)), Finish::Second, 0.2, "module front");
    b.rides("tail letters", letters("AMBULANCE", 0.115, 0.018, |x, z| (c(BOX[1] + 0.004, -x, 2.435 + z), -Vec3::Z)), Finish::Second, 0.2, "module tail");
    let lip: Vec<Vec3> = (0..=60).filter_map(|i| { let (n, k) = (PI * i as f32 / 60.0).sin_cos(); let (u, z) = (0.470 * k.signum() * k.abs().powf(0.8), GANG.tyre.hub + 0.447 * n.max(0.0).powf(0.8)); (z > 0.61).then(|| c(REAR + u, 1.228, z)) }).collect();
    b.rides("rear wheel lip ~", bead(&lip, 0.014, 0.018, false), Finish::Steel, 2.0, "module side ~");
    b.rides("kick plate ~", tread_plate(1.10, 0.10, |a, w| c(5.40 + a * 1.18, 1.2235, 0.602 + w * 0.5)).flipped(), Finish::Steel, 1.0, "module side ~");
}

fn chassis(b: &mut Bench) {
    let (mild, hot, frame, soft) = (mild(), hot(), frame(), light());
    b.stage = 0;
    let rail = line(c, &[[0.180, 0.400, 0.540], [0.45, 0.400, 0.540], [0.78, 0.405, 0.600], [1.20, 0.420, 0.545], [2.00, 0.430, 0.560], [4.00, 0.430, 0.600], [4.79, 0.430, 0.650], [5.60, 0.430, 0.610], [6.780, 0.430, 0.600]]);
    b.sheet("frame rail ~", beam(&rail, 0.034, 0.080), Finish::Under, 6.5, 0.0, &frame);
    for (i, (x, z)) in [(0.260f32, 0.480f32), (1.180, 0.480), (2.100, 0.530), (3.200, 0.580), (4.150, 0.600), (5.450, 0.620), (6.700, 0.600)].into_iter().enumerate() {
        b.sheet(&format!("crossmember {}", i + 1), beam(&[c(x, -0.41, z), c(x, 0.0, z), c(x, 0.41, z)], 0.034, 0.042), Finish::Under, 4.0, 0.0, &frame);
    }
    b.stage = 2;
    b.sheet("bumper bracket ~", beam(&[c(0.040, 0.400, 0.540), c(0.14, 0.400, 0.540), c(0.32, 0.400, 0.540)], 0.008, 0.048), Finish::Under, 6.0, 0.0, &hot);
    let bar = metal(2.6e8, 4.0e8, 0.45);
    let plan: Vec<[f32; 2]> = [[0.000, 0.0], [0.006, 0.50], [0.040, 0.84], [0.130, 1.000], [0.330, 1.025]].iter().map(|p| [p[0] - AXLE, p[1]]).collect();
    b.sheet("front bumper", blade(&plan, &[[-0.030, 0.430], [-0.008, 0.432], [0.004, 0.450], [0.006, 0.530], [0.002, 0.610], [-0.012, 0.628], [-0.040, 0.630]], 1.0).both().hem(0.003, 0.008, |_| true), Finish::Chrome, 3.0, 0.0, &bar);
    b.rides("front plate", boxed(c(-0.012, 0.0, 0.525), [0.150, 0.075, 0.002], 0.001), Finish::White, 0.2, "front bumper");
    b.rides("front plate letters", letters("SR 7110", 0.070, 0.011, |x, z| (c(-0.0155, x, 0.490 + z), Vec3::Z)), Finish::Black, 0.0, "front bumper");
    GANG.put(b);
    vee_eight(b, Vec3::new(0.0, 0.235, -0.330));
    radiator(b, c(0.380, 0.0, 0.840), [0.360, 0.200], 24.0);
    b.stage = 2;
    b.lump("gearbox", turned(c(1.480, 0.0, 0.670), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.190], [0.10, 0.180], [0.20, 0.140], [0.50, 0.120], [0.72, 0.085], [0.76, 0.050], [0.77, 0.0]], 36).with(&boxed(c(1.84, 0.0, 0.550), [0.150, 0.040, 0.17], 0.015)), Finish::Alloy, 96.0, "engine");
    b.inner("prop shaft", rod(c(2.26, 0.0, 0.665), c(3.20, 0.0, 0.520), 0.042).with(&rod(c(3.26, 0.0, 0.515), c(REAR - 0.31, 0.0, GANG.tyre.hub + 0.02), 0.042)), Finish::Black, 30.0, "rear axle");
    b.lump("fuel tank", boxed(c(5.980, 0.0, 0.440), [0.360, 0.130, 0.420], 0.06), Finish::Black, 175.0, "fuel tank");
    b.lump("batteries", boxed(c(2.330, 0.660, 0.560), [0.120, 0.110, 0.200], 0.010), Finish::Black, 50.0, "batteries");
    b.lump("silencer", Mesh::sweep(&(0..=20).map(|i| c(2.60 + 0.62 * i as f32 / 20.0, -0.250, 0.430)).collect::<Vec<_>>(), &ellipse(0.115, 0.075, 28), true, false, |_| Vec3::Y, bullet).with(&pipe(&[c(1.30, -0.30, 0.58), c(1.60, -0.30, 0.42), c(2.30, -0.27, 0.41), c(2.64, -0.25, 0.43)], 0.034)).with(&pipe(&[c(3.18, -0.25, 0.43), c(3.95, -0.28, 0.48), c(4.45, -0.30, 0.78), c(5.10, -0.32, 0.78), c(5.35, -0.70, 0.46), c(5.40, -1.20, 0.43)], 0.034)), Finish::Steel, 27.0, "silencer");
    b.lump("steering box", boxed(c(0.500, 0.480, 0.610), [0.050, 0.075, 0.080], 0.025).with(&rod(c(0.50, 0.500, 0.59), c(0.52, 0.510, 0.44), 0.016)), Finish::Iron, 16.0, "steering box");
    b.lump("battery", boxed(c(0.46, 0.660, 0.900), [0.090, 0.095, 0.110], 0.008), Finish::Black, 19.0, "battery");
    b.sheet("wing apron ~", Mesh::grid(30, 24, |s, t| c(0.250 + 0.640 * s, 0.560 + 0.300 * ease(0.55, 0.95, t), 0.640 + 0.360 * t)), Finish::Under, 1.3, 0.0, &mild);
    b.sheet("wheel house ~", Mesh::grid(50, 14, |s, t| { let (n, k) = (PI * s).sin_cos(); c(AXLE - 0.470 * k.signum() * k.abs().powf(0.8), 0.640 + 0.300 * t, 0.480 + 0.330 * n.max(0.0).powf(0.7)) }), Finish::Black, 1.4, 0.0, &mild);
    b.sheet("radiator support", Mesh::grid(8, 50, |s, t| c(0.270 + 0.040 * (s - 0.5), 0.800 * (2.0 * t - 1.0), 1.045)).with(&Mesh::grid(20, 8, |s, t| c(0.270, 0.560 + 0.220 * t, 0.540 + 0.505 * s)).both()), Finish::Under, 1.6, 0.0, &mild);

    b.stage = 3;
    b.sheet("cab floor", Mesh::grid(66, 74, |s, t| {
        let (x, y) = (0.940 + 1.530 * s, 0.910 * (2.0 * t - 1.0));
        c(x, y, 0.790 + 0.330 * ease(1.15, 0.94, x))
    }).drop(|p| square(r(p).x, p.x, [0.80, -0.300], [1.700, 0.300], 0.03)), Finish::Under, 1.4, 0.0, &mild);
    b.sheet("engine cover", Mesh::grid(60, 50, |s, t| {
        let x = 0.930 + 0.800 * s;
        let l = Curve::new(&[[0.310, 0.760], [0.310, 0.96], [0.290, 1.090], [0.230, 1.130], [0.0, 1.142], [-0.230, 1.130], [-0.290, 1.090], [-0.310, 0.96], [-0.310, 0.760]]);
        let [y, z] = l.at(l.len() * t);
        c(x, y, z - 0.11 * ease(0.40, 0.64, s) * ease(0.85, 1.05, z))
    }).with(&Mesh::grid(20, 20, |s, t| c(1.728, 0.290 * (2.0 * t - 1.0), 0.78 + 0.24 * s)).flipped()), Finish::Lining, 2.2, 0.0, &mild);
    b.rides("cab mat", Mesh::grid(40, 70, |s, t| { let (x, y) = (1.180 + 1.20 * s, 0.880 * (2.0 * t - 1.0)); c(x, y, 0.800 + 0.002 * (y * 220.0).sin()) }).drop(|p| square(r(p).x, p.x, [0.80, -0.320], [1.740, 0.320], 0.03)), Finish::Carpet, 7.0, "cab floor");
    let up = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| { let q = CAB.side(p[0] - AXLE, p[1]); q - CAB.out(q) * deep }).collect::<Vec<_>>();
    b.sheet("rocker ~", beam(&up(&[[0.980, 0.640], [1.40, 0.640], [2.00, 0.640], [2.440, 0.640]], 0.052), 0.030, 0.042), Finish::Paint, 1.8, 0.0, &hot);
    b.sheet("front post ~", Mesh::sweep(&up(&[[1.030, 0.660], [1.000, 0.95], [0.975, 1.28], [1.080, 1.400], [1.30, 1.63], [1.60, 1.90], [1.74, 1.985], [2.00, 2.005], [2.30, 2.005]], 0.046), &[[-0.024, -0.019], [0.024, -0.019], [0.024, 0.019], [-0.024, 0.019]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Paint, 1.6, 0.0, &hot);
    b.sheet("rear hoop", hoop(&CAB, 2.310 - AXLE, 0.670, 0.044, [0.030, 0.018]), Finish::Paint, 1.6, 0.0, &hot);
    b.sheet("cowl rail", belt(&girdle(&CAB, 1.080 - AXLE, 1.300, 0.045, false), [0.018, 0.024]), Finish::Paint, 1.6, 0.0, &hot);
    b.sheet("header", beam(&(0..=20).map(|i| { let y = 0.72 * (i as f32 / 10.0 - 1.0); c(1.690 + 0.08 * (y / 0.7).powi(2), y, 1.985) }).collect::<Vec<_>>(), 0.018, 0.012), Finish::Paint, 1.4, 0.0, &hot);

    // the box stands on beams across the frame
    for (i, x) in BEAMS.into_iter().enumerate() {
        let half = if (x - REAR).abs() < 0.50 { 0.640 } else { 1.180 };
        b.sheet(&format!("body beam {}", i + 1), beam(&[c(x, -half, 0.740), c(x, 0.0, 0.740), c(x, half, 0.740)], 0.026, 0.046), Finish::Under, 4.0, 0.0, &hot);
    }
    b.sheet("module floor", Mesh::grid(180, 90, |s, t| c(BOX[0] + 0.04 + (BOX[1] - BOX[0] - 0.08) * s, 1.180 * (2.0 * t - 1.0), FLOOR - 0.018)).drop(|p| { let q = r(p); let tub = (q.x - REAR).abs() - 0.480; if q.y > 0.62 && tub < 0.0 { tub.max(0.62 - q.y) } else if p.x < -0.700 { square(q.x, q.y, [3.150, 0.780], [3.960, 1.30], 0.02) } else { 1.0 } }), Finish::Under, 5.5, 0.0, &soft);
    b.sheet("rear wheel tub ~", Mesh::grid(50, 24, |s, t| {
        let (n, m) = (s * PI).sin_cos();
        let x = REAR - 0.490 * m.signum() * m.abs().powf(0.8);
        let z = 0.580 + 0.370 * n.max(0.0).powf(0.5);
        if t < 0.65 { c(x, 1.205 - 0.590 * t / 0.65, z) } else { c(x, 0.615, z - (z - 0.58) * (t - 0.65) / 0.35 * 0.85) }
    }), Finish::White, 2.4, 0.0, &soft);
    b.sheet("entry step", tread_plate(0.810, 0.380, |a, w| c(3.150 + a, -1.170 + w, 0.560)).with(&Mesh::grid(14, 30, |s, t| c(3.150 + 0.81 * t, -0.790, 0.560 + 0.262 * s))).with(&Mesh::grid(14, 14, |s, t| c(3.150, -1.170 + 0.38 * t, 0.560 + 0.262 * s))).with(&Mesh::grid(14, 14, |s, t| c(3.960, -1.170 + 0.38 * t, 0.560 + 0.262 * s))), Finish::Steel, 3.0, 0.0, &soft);
    for i in 0..RIBS.len() {
        let x = RIBS[i];
        b.sheet(&format!("module rib {}", i + 1), hoop(&BODY, x - AXLE, 0.720, 0.036, [0.022, 0.022]), Finish::White, 3.0, 0.0, &soft);
    }
    let along = |y: f32, z: f32| (0..=40).map(|i| c(2.580 + 4.180 * i as f32 / 40.0, y, z)).collect::<Vec<_>>();
    b.sheet("roof rail ~", beam(&along(1.165, 2.585), 0.020, 0.024), Finish::White, 3.0, 0.0, &soft);
    b.sheet("tail post ~", beam(&[c(6.795, 0.755, 0.72), c(6.795, 0.755, 1.60), c(6.795, 0.755, 2.56)], 0.022, 0.022), Finish::White, 3.0, 0.0, &soft);
    b.sheet("tail header", beam(&[c(6.795, -1.10, 2.440), c(6.795, 0.0, 2.440), c(6.795, 1.10, 2.440)], 0.022, 0.030), Finish::White, 3.0, 0.0, &soft);
    b.sheet("bulkhead", Mesh::grid(60, 80, |s, t| c(2.560, 1.170 * (2.0 * t - 1.0), 0.84 + 1.74 * s)).drop(|p| square(p.x, p.y, [-0.330, 1.000], [0.330, 1.900], 0.06)), Finish::White, 2.6, 0.0, &soft);
    b.sheet("rear bumper", tread_plate(0.190, 2.200, |a, w| c(BOX[1] + 0.010 + a, w - 1.100, 0.560)).hem(0.010, 0.080, |_| true), Finish::Steel, 5.0, 0.0, &soft);
    b.sheet("rear bumper bracket ~", beam(&[c(6.700, 0.520, 0.520), c(6.84, 0.520, 0.510), c(6.990, 0.520, 0.505)], 0.030, 0.030), Finish::Under, 5.0, 0.0, &hot);
    b.rides("rear plate", boxed(c(BOX[1] + 0.006, 0.0, 0.660), [0.150, 0.060, 0.002], 0.001), Finish::White, 0.2, "module tail");
    b.rides("rear plate letters", letters("SR 7110", 0.070, 0.011, |x, z| (c(BOX[1] + 0.0095, -x, 0.625 + z), -Vec3::Z)), Finish::Black, 0.0, "module tail");
}

const BEAMS: [f32; 8] = [2.620, 3.080, 4.050, 4.250, 4.790, 5.340, 6.000, 6.760];
const RIBS: [f32; 6] = [3.055, 4.045, 4.245, 5.330, 5.950, 6.700];

/// The place of the driver.
fn front_seats(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    for (n, y) in [("driver", 0.560f32), ("passenger", -0.560)] {
        let (soft, legs) = pew(c(1.900, y, 0.795), 0.250, 0.480, 0.400, 0.580, 0.10);
        b.lump(&format!("{n} seat"), soft.with(&boxed(c(2.235, y, 1.845), [0.130, 0.080, 0.045], 0.040)), Finish::Leather, 17.0, &format!("{n} seat"));
        b.lump(&format!("{n} seat frame"), legs.with(&boxed(c(1.90, y, 0.93), [0.18, 0.13, 0.17], 0.02)), Finish::Black, 16.0, &format!("{n} seat"));
    }
    let prof = Curve::new(&[[0.000, 1.330], [0.160, 1.345], [0.420, 1.315], [0.460, 1.270], [0.440, 1.140], [0.380, 1.030], [0.270, 1.000]]);
    b.sheet("dash", Mesh::grid(36, 90, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.890 * (2.0 * t - 1.0);
        let pod = ease(0.88, 0.80, y) * ease(0.18, 0.28, y);
        c(0.985 + x + 0.030 * pod * ease(0.2, 0.42, x), y, z + 0.026 * pod * ease(1.23, 1.31, z))
    }), Finish::Lining, 1.8, 0.0, &mild);
    let on = |y: f32, z: f32, d: f32| c(glide(&[[1.030, 1.366], [1.140, 1.424], [1.270, 1.444]], z) + d + if y > 0.2 && y < 0.86 { 0.030 } else { 0.0 }, y, z);
    b.rides("cluster", Mesh::grid(6, 20, |s, t| on(0.330 + 0.460 * t, 1.140 + 0.130 * s, 0.003)), Finish::Black, 1.5, "dash");
    let (mut rims, mut dials, mut knobs) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.630f32, 1.205f32, 0.052f32), (0.500, 1.205, 0.052), (0.400, 1.235, 0.026), (0.400, 1.173, 0.026), (0.725, 1.235, 0.026), (0.725, 1.173, 0.026)] {
        let k = on(y, z, 0.005);
        rims.add(&turned(k, -Vec3::Z, &[[-0.006, q + 0.004], [0.005, q + 0.003], [0.007, q], [0.004, q * 0.92]], 40)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0010));
        dials.add(&turned(k, -Vec3::Z, &[[0.003, q * 0.94], [0.003, 0.0]], 40));
    }
    b.rides("dash rims", rims, Finish::Steel, 0.5, "dash");
    b.rides("dials", dials, Finish::Dial, 1.0, "dash");
    // siren box, radio, and the row of switches for the lamps
    let k = on(0.0, 1.215, 0.004);
    b.rides("siren box", boxed(k, [0.150, 0.034, 0.014], 0.004).with(&boxed(k - Vec3::Y * 0.085, [0.150, 0.034, 0.014], 0.004)).with(&boxed(k - Vec3::Y * 0.160, [0.110, 0.026, 0.012], 0.004)), Finish::Black, 5.0, "dash");
    for i in 0..9 {
        knobs.add(&boxed(on(-0.128 + 0.032 * i as f32, 1.130, 0.022), [0.009, 0.016, 0.006], 0.003));
    }
    for i in 0..3 {
        knobs.add(&turned(on(-0.10 + 0.10 * i as f32, 1.215, 0.018), -Vec3::Z, &[[0.0, 0.016], [0.016, 0.014], [0.018, 0.0]], 24));
    }
    b.rides("lamp switches", knobs, Finish::Red, 0.6, "dash");
    let m = on(-0.205, 1.170, 0.045);
    b.rides("microphone", boxed(m, [0.028, 0.042, 0.016], 0.010).with(&crate::kit::coil(m - Vec3::Y * 0.045, m + Vec3::new(0.09, -0.14, 0.0), 0.008, 0.0022, 16.0)), Finish::Black, 0.3, "dash");
    b.rides("glove box", Mesh::grid(20, 30, |s, t| on(-0.760 + 0.380 * t, 1.060 + 0.150 * s, 0.004)).thick(0.008).with(&boxed(on(-0.570, 1.190, 0.012), [0.030, 0.010, 0.006], 0.004)), Finish::Lining, 1.0, "dash");
    big_wheel(b, c(1.640, 0.560, 1.300), Vec3::new(0.0, 0.62, -0.785).normalize(), 0.195, c(1.150, 0.560, 0.990), c(0.580, 0.500, 0.660));
    b.rides("pedals", [0.660f32, 0.500].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(1.190, *y, 0.930), [0.040, 0.036, 0.007], 0.005)).with(&rod(c(1.18, *y, 0.94), c(1.12, *y, 1.12), 0.008))), Finish::Rubber, 2.0, "cab floor");
    b.rides("map box", boxed(c(1.860, 0.0, 0.950), [0.130, 0.150, 0.180], 0.015), Finish::Black, 6.0, "cab floor");
    b.rides("sun visor ~", boxed(c(1.790, 0.420, 1.965), [0.200, 0.006, 0.075], 0.005), Finish::Lining, 0.6, "roof");
}

/// The room behind: bench, cabinets, the seat at the head, all that hangs on the walls.
fn room(b: &mut Bench) {
    let soft = light();
    b.stage = 4;
    b.rides("room floor", Mesh::grid(140, 60, |s, t| c(2.590 + 4.200 * s, 1.170 * (2.0 * t - 1.0), FLOOR)).drop(|p| { let q = r(p); let tub = (q.x - REAR).abs() - 0.500; if q.y > 0.60 && tub < 0.0 { tub.max(0.60 - q.y) } else if p.x < -0.700 { square(q.x, q.y, [3.130, 0.760], [3.980, 1.30], 0.02) } else { 1.0 } }), Finish::Carpet, 95.0, "module floor");
    let wall = |s: f32, a: f32, e: f32, z0: f32, z1: f32| { let m = Mesh::grid(60, 30, |u, t| c(a + (e - a) * u, s * 1.160, z0 + (z1 - z0) * t)); if s > 0.0 { m.flipped() } else { m } };
    b.rides("room wall left", wall(1.0, 2.60, 6.72, 2.10, 2.56), Finish::White, 12.0, "module side left");
    b.rides("room wall right", wall(-1.0, 3.99, 6.72, FLOOR, 2.56).drop(|p| side_glass(Vec3::new(-1.2, p.y, p.z)) + 0.010), Finish::White, 26.0, "module side right");
    b.rides("room ceiling", Mesh::grid(80, 60, |s, t| c(2.600 + 4.140 * s, 1.140 * (2.0 * t - 1.0), 2.575 - 0.06 * ((2.0 * t - 1.0f32).abs()).powi(8))).flipped(), Finish::White, 30.0, "module roof");
    let mut lamps = Mesh::default();
    for i in 0..4 {
        for y in [0.42f32, -0.42] {
            lamps.add(&lens(c(3.15 + 0.95 * i as f32, y, 2.572), Vec3::NEG_Y, [0.075, 0.180, 0.020]));
        }
    }
    b.rides("room lamps", lamps, Finish::LampGlass, 6.0, "module roof");
    b.rides("ceiling rails", handrail(c(3.10, 0.14, 2.565), c(6.40, 0.14, 2.565), Vec3::NEG_Y * 0.085, 0.015).with(&handrail(c(3.10, -0.14, 2.565), c(6.40, -0.14, 2.565), Vec3::NEG_Y * 0.085, 0.015)), Finish::Steel, 8.0, "module roof");

    // cabinets all along the left: a counter, clear sliding doors over it, drawers under
    let box_ = |x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
        // open to the room, with its back to the wall
        let q = |u: Vec3, v: Vec3, o: Vec3| Mesh::grid(((u.length() / 0.05) as usize).max(3), ((v.length() / 0.05) as usize).max(3), |s, t| o + u * s + v * t);
        let (o, l, d, h) = (c(x0, y0, z0), c(x1, y0, z0) - c(x0, y0, z0), Vec3::X * (y1 - y0), Vec3::Y * (z1 - z0));
        q(l, d, o).with(&q(l, d, o + h)).with(&q(d, h, o)).with(&q(d, h, o + l)).with(&q(l, h, o + d))
    };
    let deep = 0.760;
    b.sheet("upper cabinets", box_(3.20, 4.62, deep + 0.06, 1.155, 1.62, 2.30).with(&box_(4.62, 6.10, deep + 0.06, 1.155, 1.62, 2.30)), Finish::White, 2.0, 0.0, &soft);
    b.sheet("lower cabinets", box_(3.20, 4.28, deep, 1.155, FLOOR + 0.450, 1.28).with(&box_(5.30, 6.10, deep, 1.155, FLOOR + 0.650, 1.42)), Finish::White, 2.0, 0.0, &soft);
    b.sheet("counter", Mesh::grid(60, 14, |s, t| c(3.18 + 2.94 * s, deep - 0.030 + 0.42 * t, 1.300 + if s > 0.72 { 0.150 } else { 0.0 })).flipped().thick(0.018), Finish::Steel, 1.2, 0.0, &soft);
    let mut frames = Mesh::default();
    for (a, z) in [(3.20f32, 4.62f32), (4.62, 6.10)] {
        for h in [1.62f32, 1.96, 2.30] {
            frames.add(&boxed(c(0.5 * (a + z), deep + 0.055, h), [0.012, 0.012, 0.5 * (z - a)], 0.003));
        }
        for x in [a, 0.5 * (a + z), z] {
            frames.add(&boxed(c(x, deep + 0.055, 1.96), [0.012, 0.340, 0.012], 0.003));
        }
    }
    b.rides("cabinet frames", frames, Finish::Alloy, 9.0, "upper cabinets");
    let mut panes = Mesh::default();
    let mut knobs = Mesh::default();
    for i in 0..8 {
        let (x, h) = (3.555 + 0.710 * (i / 2) as f32, if i % 2 == 0 { 1.79 } else { 2.13 });
        panes.add(&boxed(c(x + 0.02, deep + 0.056, h), [0.0025, 0.155, 0.335], 0.001));
        knobs.add(&turned(c(x - 0.24, deep + 0.050, h), -Vec3::X, &[[0.0, 0.016], [0.010, 0.014], [0.012, 0.0]], 20));
    }
    b.rides("cabinet panes", panes, Finish::Pane, 14.0, "upper cabinets");
    b.rides("cabinet pulls", knobs, Finish::Black, 0.4, "upper cabinets");
    // bandages, gloves, masks and bottles on the shelves
    let mut packs = Mesh::default();
    let mut boxes = Mesh::default();
    let mut vials = Mesh::default();
    for i in 0..26 {
        let x = 3.30 + 0.106 * i as f32;
        for (j, h) in [1.625f32, 1.965].into_iter().enumerate() {
            match (i * 5 + j * 3) % 4 {
                0 => { packs.add(&rod(c(x, 0.90, h + 0.045), c(x, 1.10, h + 0.045), 0.040)); }
                1 => { boxes.add(&boxed(c(x, 0.98, h + 0.075), [0.110, 0.070, 0.043], 0.004)); }
                2 => { vials.add(&turned(c(x, 0.92, h + 0.006), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.11, 0.030], [0.13, 0.014], [0.16, 0.014], [0.16, 0.0]], 24)).add(&turned(c(x, 1.03, h + 0.006), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.11, 0.030], [0.13, 0.014], [0.16, 0.014], [0.16, 0.0]], 24)); }
                _ => { packs.add(&boxed(c(x, 0.98, h + 0.030), [0.100, 0.024, 0.042], 0.010)).add(&boxed(c(x, 0.98, h + 0.082), [0.100, 0.024, 0.042], 0.010)); }
            }
        }
    }
    b.rides("bandages", packs, Finish::White, 9.0, "upper cabinets");
    b.rides("glove boxes", boxes, Finish::Second, 6.0, "upper cabinets");
    b.rides("bottles", vials, Finish::Amber, 7.0, "upper cabinets");
    b.rides("drawers", (0..3).fold(Mesh::default(), |g, i| g.with(&boxed(c(3.38 + 0.36 * i as f32, deep - 0.006, 1.165 - 0.05), [0.008, 0.130, 0.168], 0.006))).with(&(0..2).fold(Mesh::default(), |g, i| g.with(&boxed(c(5.50 + 0.40 * i as f32, deep - 0.006, 1.420 - 0.11 - 0.055), [0.008, 0.090, 0.190], 0.006)))), Finish::White, 9.0, "lower cabinets");
    b.rides("drawer pulls", (0..3).fold(Mesh::default(), |g, i| { let p = c(3.32 + 0.36 * i as f32, deep - 0.014, 1.19); g.with(&handrail(p, p - Vec3::Z * 0.12, -Vec3::X * 0.022, 0.005)) }).with(&(0..2).fold(Mesh::default(), |g, i| { let p = c(5.44 + 0.40 * i as f32, deep - 0.014, 1.29); g.with(&handrail(p, p - Vec3::Z * 0.12, -Vec3::X * 0.022, 0.005)) })), Finish::Steel, 0.8, "lower cabinets");
    // on the counter: a heart monitor with its leads, and suction
    let m = c(3.72, 0.960, 1.330);
    b.rides("heart monitor", boxed(m + Vec3::Y * 0.130, [0.110, 0.130, 0.165], 0.018).with(&handrail(m + Vec3::new(0.0, 0.250, 0.13), m + Vec3::new(0.0, 0.250, -0.13), Vec3::Y * 0.045, 0.013)), Finish::Black, 9.0, "counter");
    b.rides("monitor screen", boxed(m + Vec3::new(-0.111, 0.150, 0.045), [0.002, 0.075, 0.100], 0.001), Finish::Dial, 0.3, "counter");
    b.rides("monitor knobs", (0..6).fold(Mesh::default(), |g, i| g.with(&turned(m + Vec3::new(-0.110, 0.195 - 0.05 * (i / 2) as f32, -0.085 - 0.040 * (i % 2) as f32), -Vec3::X, &[[0.0, 0.013], [0.010, 0.011], [0.012, 0.0]], 20))), Finish::Second, 0.2, "counter");
    b.rides("monitor leads", (0..3).fold(Mesh::default(), |g, i| { let e = 0.05 * i as f32; g.with(&pipe(&[m + Vec3::new(-0.11, 0.045, -0.02 - e), m + Vec3::new(-0.19, 0.02, -0.04 - e), m + Vec3::new(-0.235, -0.16 - e, -0.02), m + Vec3::new(-0.225, -0.30, 0.06 + e)], 0.0035)) }), Finish::Black, 0.3, "counter");
    let m = c(4.80, 0.980, 1.330);
    b.rides("suction jar", turned(m, Vec3::Y, &[[0.0, 0.0], [0.0, 0.060], [0.20, 0.068], [0.205, 0.0]], 36), Finish::LampGlass, 0.8, "counter");
    b.rides("suction lid", turned(m + Vec3::Y * 0.205, Vec3::Y, &[[0.0, 0.072], [0.018, 0.070], [0.024, 0.030], [0.040, 0.012], [0.042, 0.0]], 36).with(&pipe(&[m + Vec3::Y * 0.245, m + Vec3::new(-0.10, 0.26, 0.0), m + Vec3::new(-0.16, 0.12, 0.10), m + Vec3::new(-0.10, 0.02, 0.22)], 0.007)), Finish::Red, 0.5, "counter");
    let mut taps = Mesh::default();
    for i in 0..3 {
        let p = c(4.36 + 0.10 * i as f32, 1.150, 1.480);
        taps.add(&boxed(p, [0.012, 0.035, 0.026], 0.004)).add(&rod(p - Vec3::X * 0.01, p - Vec3::X * 0.055, 0.010)).add(&rod(p + Vec3::new(-0.045, 0.0, 0.0), p + Vec3::new(-0.045, 0.10, 0.0), 0.012));
    }
    b.rides("oxygen taps", taps, Finish::Steel, 1.6, "upper cabinets");
    b.rides("glove holder", boxed(c(2.60, 0.62, 1.70), [0.140, 0.060, 0.030], 0.006).with(&boxed(c(2.60, 0.62, 1.84), [0.140, 0.060, 0.030], 0.006)), Finish::Second, 1.0, "bulkhead");

    // the bench on the right, its lid padded
    b.sheet("bench box", Mesh::grid(60, 14, |s, t| c(4.02 + 2.62 * s, -0.600, FLOOR + 0.330 * t)).with(&Mesh::grid(60, 14, |s, t| c(4.02 + 2.62 * s, -0.600 - 0.555 * t, FLOOR + 0.330))).with(&Mesh::grid(14, 14, |s, t| c(4.02, -0.600 - 0.555 * t, FLOOR + 0.330 * s))).with(&Mesh::grid(14, 14, |s, t| c(6.64, -0.600 - 0.555 * t, FLOOR + 0.330 * s))), Finish::White, 2.0, 0.0, &soft);
    b.lump("bench cushion", boxed(c(5.33, -0.870, FLOOR + 0.378), [0.275, 0.044, 1.290], 0.030), Finish::Leather, 22.0, "bench cushion");
    b.rides("bench back", (0..3).fold(Mesh::default(), |g, i| g.with(&boxed(c(4.50 + 0.85 * i as f32, -1.130, 1.440), [0.026, 0.120, 0.395], 0.022))), Finish::Leather, 9.0, "module side right");
    let strap = |x: f32| Mesh::sweep(&path(&[c(x, -1.12, 1.26), c(x + 0.02, -0.95, 1.270), c(x + 0.04, -0.70, 1.272), c(x + 0.05, -0.585, 1.20)], 0.02), &ellipse(0.0012, 0.023, 10), true, false, |_| Vec3::Z, |_| 1.0);
    b.rides("bench belts", strap(4.45).with(&strap(5.25)).with(&strap(6.10)), Finish::Black, 1.2, "bench box");
    b.rides("bench rail", pipe(&[c(4.06, -0.62, FLOOR + 0.34), c(4.06, -0.62, 1.62), c(4.06, -0.70, 1.70), c(4.06, -1.10, 1.70)], 0.016), Finish::Steel, 3.0, "bench box");
    // a seat at the patient's head, looking back
    let foot = c(2.980, 0.080, FLOOR);
    let about = |m: Mesh| m.map(|p| Vec3::new(2.0 * foot.x - p.x, p.y, 2.0 * foot.z - p.z));
    let (cushion, legs) = pew(foot, 0.230, 0.420, 0.450, 0.600, 0.10);
    b.lump("attendant seat", about(cushion), Finish::Leather, 16.0, "attendant seat");
    b.lump("attendant seat frame", about(legs).with(&boxed(foot + Vec3::Y * 0.17, [0.17, 0.17, 0.15], 0.02)), Finish::White, 20.0, "attendant seat");
    // a jump bag, a drip on its hook, a bin
    let m = c(6.38, 0.950, FLOOR);
    b.rides("jump bag", boxed(m + Vec3::Y * 0.170, [0.150, 0.165, 0.240], 0.050).with(&boxed(m + Vec3::new(-0.150, 0.130, 0.0), [0.030, 0.095, 0.170], 0.025)), Finish::Red, 11.0, "module floor");
    b.rides("jump bag straps", handrail(m + Vec3::new(0.0, 0.33, 0.12), m + Vec3::new(0.0, 0.33, -0.12), Vec3::Y * 0.07, 0.010).with(&boxed(m + Vec3::Y * 0.170, [0.153, 0.168, 0.018], 0.04)), Finish::Black, 0.6, "module floor");
    let h = c(4.75, 0.300, 2.570);
    b.rides("drip bags", [0.0f32, 0.16].iter().fold(Mesh::default(), |g, d| g.with(&boxed(h + Vec3::new(0.0, -0.190, -d), [0.052, 0.090, 0.018], 0.016))), Finish::LampGlass, 1.6, "module roof");
    b.rides("drip lines", [0.0f32, 0.16].iter().fold(Mesh::default(), |g, d| { let p = h - Vec3::Z * *d; g.with(&rod(p, p - Vec3::Y * 0.10, 0.004)).with(&pipe(&[p - Vec3::Y * 0.28, p - Vec3::Y * 0.44, p + Vec3::new(-0.10, -0.72, -0.05), p + Vec3::new(-0.13, -1.05, -0.02)], 0.0032)).with(&rod(p - Vec3::Y * 0.31, p - Vec3::Y * 0.38, 0.009)) }), Finish::Steel, 0.3, "module roof");
    b.rides("needle bin", boxed(c(6.42, 0.990, 1.300), [0.090, 0.110, 0.080], 0.012), Finish::Red, 1.0, "module side left");
}

/// The wheeled stretcher: `out` = 0 folded down on the floor, 1 out behind with its legs down.
fn stretcher(b: &mut Bench, out: f32) {
    b.stage = 8;
    let (x0, ground) = (3.560 + 4.000 * out, FLOOR + 0.004 + (0.0 - FLOOR) * out);
    let top = ground + 0.330 + 0.520 * out;
    let y0 = 0.080;
    let p = |x: f32, y: f32, z: f32| c(x0 + x, y0 + y, z);
    let mut rail = Mesh::default();
    // the bed: two long tubes with round ends
    rail.add(&elbow(&[p(0.95, 0.265, top), p(0.02, 0.265, top), p(0.02, -0.265, top), p(1.93, -0.265, top), p(1.93, 0.265, top), p(0.94, 0.265, top)], 0.0165, 0.09));
    for i in 0..6 {
        let x = 0.24 + 0.29 * i as f32;
        rail.add(&rod(p(x, -0.265, top - 0.004), p(x, 0.265, top - 0.004), 0.011));
    }
    // the carriage under it
    let low = ground + 0.075;
    rail.add(&elbow(&[p(0.95, 0.205, low + 0.055), p(0.12, 0.205, low + 0.055), p(0.12, -0.205, low + 0.055), p(1.82, -0.205, low + 0.055), p(1.82, 0.205, low + 0.055), p(0.94, 0.205, low + 0.055)], 0.0150, 0.05));
    b.lump("stretcher frame", rail, Finish::AmberLens, 22.0, "stretcher");
    let mut legs = Mesh::default();
    for s in [-1.0f32, 1.0] {
        // crossed legs, flat when the bed is down
        let reach = 0.62 - 0.18 * out;
        legs.add(&rod(p(0.95 - reach, s * 0.232, low + 0.055), p(0.95 + reach, s * 0.232, top - 0.02), 0.0145)).add(&rod(p(0.95 + reach, s * 0.215, low + 0.055), p(0.95 - reach, s * 0.215, top - 0.02), 0.0145));
        legs.add(&rod(p(0.95, s * 0.205, 0.5 * (low + 0.055 + top - 0.02)), p(0.95, s * 0.245, 0.5 * (low + 0.055 + top - 0.02)), 0.020));
    }
    legs.add(&rod(p(0.95, -0.205, 0.5 * (low + top + 0.035)), p(0.95, 0.205, 0.5 * (low + top + 0.035)), 0.011));
    b.lump("stretcher legs", legs, Finish::Steel, 11.0, "stretcher");
    let (mut wheels, mut forks) = (Mesh::default(), Mesh::default());
    for x in [0.14f32, 1.80] {
        for s in [-1.0f32, 1.0] {
            let m = p(x, s * 0.205, ground + 0.076);
            wheels.add(&turned(m - Vec3::X * 0.016, Vec3::X, &[[0.0, 0.048], [0.0, 0.066], [0.006, 0.075], [0.026, 0.075], [0.032, 0.066], [0.032, 0.048]], 44));
            forks.add(&turned(m - Vec3::X * 0.014, Vec3::X, &[[0.0, 0.0], [0.004, 0.049], [0.024, 0.049], [0.028, 0.0]], 32)).add(&boxed(m + Vec3::new(0.022, 0.040, 0.0), [0.003, 0.050, 0.018], 0.002)).add(&boxed(m + Vec3::new(-0.022, 0.040, 0.0), [0.003, 0.050, 0.018], 0.002)).add(&rod(m + Vec3::Y * 0.085, m + Vec3::Y * 0.120, 0.015));
        }
    }
    b.inner("stretcher tyres", wheels, Finish::Rubber, 4.0, "stretcher");
    b.inner("stretcher forks", forks, Finish::Steel, 5.0, "stretcher");
    // the mattress, its back raised
    let lift = 0.42f32;
    let bend = |x: f32| if x < 0.72 { ((0.72 - x) * lift.cos(), (0.72 - x) * lift.sin()) } else { (0.72 - x, 0.0) };
    let pad = Mesh::grid(96, 48, |s, t| {
        let a = t * TAU;
        let (n, m) = a.sin_cos();
        let e = (m.abs().powi(6) + n.abs().powi(6)).powf(-1.0 / 6.0);
        let x = 0.05 + 1.83 * s;
        let cap = (1.0 - (2.0 * s - 1.0).abs().powi(30)).max(0.0).powf(0.4);
        let (u, h) = bend(x);
        let up = 0.062 + 0.045 * n * e * cap;
        p(0.72 - u + if x < 0.72 { up * lift.sin() } else { 0.0 }, 0.255 * m * e * (0.9 + 0.1 * cap), top + h + up)
    });
    b.inner("mattress", pad.flipped(), Finish::Leather, 7.0, "stretcher");
    let (u, h) = bend(0.24);
    b.inner("pillow", crate::kit::blob(Vec3::new(0.200, 0.045, 0.130)).turned(Quat::from_rotation_x(lift)).moved(p(0.72 - u + 0.05, 0.0, top + h + 0.145)), Finish::White, 0.8, "stretcher");
    b.inner("blanket", Mesh::grid(70, 60, |s, t| {
        let y = 0.330 * (2.0 * t - 1.0);
        let side = (y.abs() - 0.262).max(0.0);
        let x = 0.84 + 1.02 * s;
        p(x, (y - side * y.signum()) * 1.02, top + 0.114 - side * 1.35 + 0.004 * (x * 31.0 + y * 13.0).sin() + 0.017 * (-((y.abs() - 0.10) / 0.07).powi(2)).exp() * ease(0.8, 1.0, x))
    }).thick(0.006), Finish::Lining, 1.6, "stretcher");
    let mut belts = Mesh::default();
    for x in [0.95f32, 1.38] {
        belts.add(&Mesh::sweep(&path(&[p(x, 0.272, top - 0.01), p(x, 0.268, top + 0.110), p(x, 0.12, top + 0.142), p(x, -0.12, top + 0.142), p(x, -0.268, top + 0.110), p(x, -0.272, top - 0.01)], 0.02), &ellipse(0.0015, 0.024, 10), true, false, |_| Vec3::Z, |_| 1.0));
    }
    b.inner("stretcher belts", belts, Finish::Red, 0.8, "stretcher");
    let guard = |s: f32| elbow(&[p(0.86, s * 0.290, top), p(0.90, s * 0.290, top + 0.190), p(1.36, s * 0.290, top + 0.190), p(1.40, s * 0.290, top)], 0.010, 0.05).with(&rod(p(1.04, s * 0.290, top), p(1.04, s * 0.290, top + 0.190), 0.008)).with(&rod(p(1.22, s * 0.290, top), p(1.22, s * 0.290, top + 0.190), 0.008));
    b.inner("stretcher guards", guard(1.0).with(&guard(-1.0)), Finish::Steel, 3.0, "stretcher");
    // the rail and hook on the floor that hold it
    b.rides("stretcher catch", boxed(c(3.640, 0.345, FLOOR + 0.030), [0.016, 0.030, 0.090], 0.006).with(&elbow(&[c(3.52, -0.14, FLOOR), c(3.52, -0.14, FLOOR + 0.12), c(3.52, 0.30, FLOOR + 0.12), c(3.52, 0.30, FLOOR)], 0.012, 0.04)).with(&boxed(c(5.10, 0.345, FLOOR + 0.012), [0.022, 0.010, 0.500], 0.003)), Finish::Steel, 9.0, "module floor");
}

fn joints(b: &mut Bench) {
    for i in 1..=7 {
        b.weld(&format!("crossmember {i}"), "frame rail ~", 0.09, 0.045, 24.0);
    }
    for i in 1..=BEAMS.len() {
        b.weld(&format!("body beam {i}"), "frame rail ~", 0.09, 0.045, 30.0);
        b.weld("module floor", &format!("body beam {i}"), 0.06, 0.06, 10.0);
        if i != 5 {
            b.weld(&format!("body beam {i}"), if i == 1 { "module front" } else if i == 8 { "module tail" } else { "module side ~" }, 0.10, 0.03, 12.0);
        }
    }
    for i in 1..=RIBS.len() {
        let side = "module side ~";
        b.weld(&format!("module rib {i}"), side, 0.07, 0.06, 7.0);
        b.weld(&format!("module rib {i}"), "module roof", 0.07, 0.06, 7.0);
        b.weld(&format!("module rib {i}"), "roof rail ~", 0.08, 0.05, 10.0);
        b.weld(&format!("module rib {i}"), "module floor", 0.10, 0.05, 10.0);
    }
    for (x, y, reach, kn) in [
        ("module roof", "module side ~", 0.035, 9.0), ("module roof", "module front", 0.035, 9.0), ("module roof", "module tail", 0.035, 9.0), ("module side ~", "module front", 0.035, 9.0), ("module side ~", "module tail", 0.035, 9.0), ("module floor", "module side ~", 0.07, 9.0), ("module floor", "module front", 0.09, 9.0), ("module floor", "module tail", 0.09, 9.0),
        ("roof rail ~", "module side ~", 0.09, 8.0), ("roof rail ~", "module roof", 0.09, 8.0), ("tail post ~", "module tail", 0.08, 9.0), ("tail header", "module tail", 0.08, 9.0), ("tail header", "tail post ~", 0.06, 12.0), ("tail post ~", "module floor", 0.10, 12.0),
        ("bulkhead", "module front", 0.10, 8.0), ("bulkhead", "module floor", 0.05, 9.0), ("bulkhead", "module side ~", 0.09, 8.0), ("rear wheel tub ~", "module side ~", 0.06, 8.0), ("rear wheel tub ~", "module floor", 0.10, 8.0), ("entry step", "module floor", 0.05, 8.0), ("entry step", "module side right", 0.10, 7.0),
        ("locker 1", "module side left", 0.09, 7.0), ("locker 2", "module side left", 0.09, 7.0), ("locker 3", "module side left", 0.09, 7.0), ("locker 4", "module side right", 0.09, 7.0), ("locker 5", "module side right", 0.09, 7.0), ("locker 6", "module side right", 0.09, 7.0),
        ("upper cabinets", "module side left", 0.09, 6.0), ("lower cabinets", "module side left", 0.09, 6.0), ("counter", "lower cabinets", 0.06, 5.0), ("bench box", "module floor", 0.05, 6.0), ("bench box", "module side right", 0.09, 6.0),
        ("cab shell", "module front", 0.24, 9.0), ("roof", "module front", 0.24, 9.0), ("cab floor", "bulkhead", 0.14, 9.0),
        ("cab floor", "rocker ~", 0.14, 9.0), ("cab floor", "cab shell", 0.12, 8.0), ("cab floor", "engine cover", 0.05, 7.0), ("rocker ~", "cab shell", 0.09, 9.0), ("rocker ~", "front post ~", 0.10, 14.0), ("rocker ~", "rear hoop", 0.10, 14.0), ("front post ~", "cab shell", 0.08, 8.0), ("front post ~", "roof", 0.08, 7.0), ("front post ~", "rear hoop", 0.10, 12.0), ("front post ~", "cowl rail", 0.10, 12.0), ("cowl rail", "cab shell", 0.08, 8.0),
        ("rear hoop", "cab shell", 0.07, 8.0), ("rear hoop", "roof", 0.07, 7.0), ("header", "cab shell", 0.06, 7.0), ("header", "front post ~", 0.12, 9.0), ("roof", "cab shell", 0.03, 8.0),
        ("dash", "cowl rail", 0.12, 5.0), ("front wing ~", "nose panel", 0.05, 6.0), ("front wing ~", "cab shell", 0.045, 7.0), ("front wing ~", "wing apron ~", 0.16, 7.0), ("wing apron ~", "cab shell", 0.06, 9.0), ("wing apron ~", "wheel house ~", 0.12, 7.0), ("wing apron ~", "radiator support", 0.12, 9.0), ("nose panel", "radiator support", 0.18, 7.0), ("radiator support", "crossmember 1", 0.20, 14.0),
        ("hood frame", "hood", 0.05, 4.0), ("rear bumper bracket ~", "rear bumper", 0.06, 14.0), ("rear bumper bracket ~", "crossmember 7", 0.16, 20.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.weld("windscreen", "cab shell", 0.035, 0.06, 1.8);
    b.weld("front door glass ~", "front door ~", 0.035, 0.06, 1.6);
    for z in [0.78, 1.24] {
        b.bolt("front door ~", "front post ~", c(1.090, 0.970, z), 22.0);
    }
    b.bolt("front door ~", "rear hoop", c(2.170, 0.980, 1.160), 15.0);
    b.bolt("hood", "cab shell", c(0.890, 0.640, 1.300), 10.0);
    b.bolt_once("hood", "radiator support", c(0.230, 0.0, 1.110), 8.0);
    for (i, (v, s)) in LOCKERS.into_iter().enumerate() {
        let (n, on) = (if i == WAY_IN { "side entry door".to_string() } else { format!("locker door {}", i + 1) }, if s > 0.0 { "module side left" } else { "module side right" });
        for h in [v[0][1] + 0.08, v[1][1] - 0.08] {
            b.bolt_once(&n, on, c(v[0][0], s * 1.220, h), if i == WAY_IN { 24.0 } else { 12.0 });
        }
        b.bolt_once(&n, on, c(v[1][0], s * 1.220, 0.5 * (v[0][1] + v[1][1])), if i == WAY_IN { 16.0 } else { 7.0 });
    }
    for z in [0.95, 2.20] {
        b.bolt("tail door ~", "module tail", c(BOX[1], 0.700, z), 22.0);
    }
    b.bolt("tail door ~", "module tail", c(BOX[1], 0.120, 2.380), 14.0);
    for x in [1.180, 1.800, 2.350] {
        b.bolt("cab floor", "frame rail ~", c(x, 0.430, 0.780), 120.0);
    }
    for d in [-0.025, 0.025] {
        b.bolt("bumper bracket ~", "front bumper", c(0.042, 0.400, 0.540 + d), 60.0);
        b.bolt("bumper bracket ~", "frame rail ~", c(0.310, 0.400, 0.540 + d), 80.0);
    }
    GANG.hang(b, "frame rail ~");
    b.bolt("engine block", "crossmember 2", c(1.200, 0.120, 0.600), 70.0);
    b.bolt("engine block", "frame rail ~", c(1.05, 0.150, 0.690), 80.0);
    b.bolt("gearbox", "crossmember 3", c(2.100, 0.050, 0.600), 50.0);
    b.bolt("radiator", "radiator support", c(0.380, 0.360, 0.900), 12.0);
    for x in [5.70, 6.25] {
        b.bolt("fuel tank", "frame rail ~", c(x, 0.330, 0.560), 60.0);
    }
    b.bolt_once("batteries", "frame rail left", c(2.250, 0.550, 0.570), 22.0);
    b.bolt_once("batteries", "frame rail left", c(2.420, 0.550, 0.570), 22.0);
    b.bolt_once("silencer", "crossmember 3", c(2.500, -0.260, 0.450), 9.0);
    b.bolt_once("silencer", "crossmember 4", c(3.200, -0.250, 0.500), 9.0);
    b.bolt_once("steering box", "frame rail left", c(0.500, 0.440, 0.590), 26.0);
    b.bolt_once("battery", "wing apron left", c(0.46, 0.660, 0.810), 10.0);
    for n in ["driver", "passenger"] {
        let y = if n == "driver" { 0.560 } else { -0.560 };
        for x in [1.72, 2.08] {
            b.bolt_once(&format!("{n} seat frame"), "cab floor", c(x, y, 0.795), 20.0);
        }
    }
    b.bolt_once("steering column", "cowl rail", c(1.150, 0.560, 1.000), 14.0);
    b.bolt_once("steering column", "dash", c(1.380, 0.560, 1.130), 12.0);
    for x in [2.84, 3.12] {
        b.bolt_once("attendant seat frame", "module floor", c(x, 0.080, FLOOR), 20.0);
    }
    for x in [4.30, 5.40, 6.40] {
        b.bolt_once("bench cushion", "bench box", c(x, -0.870, FLOOR + 0.330), 6.0);
    }
    b.bolt("stretcher frame", "module floor", c(3.80, 0.285, FLOOR + 0.12), 14.0);
    b.bolt("stretcher frame", "module floor", c(5.20, 0.285, FLOOR + 0.12), 14.0);
}

/// The whole ambulance; `k` = 0 on the road; its doors open up to a half, and then the
/// stretcher rolls out behind.
pub(crate) fn build(k: f32) -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    chassis(&mut b);
    front_seats(&mut b);
    room(&mut b);
    cab(&mut b);
    outside(&mut b, ease(0.0, 0.5, k));
    stretcher(&mut b, ease(0.5, 1.0, k));
    joints(&mut b);
    weigh(&mut b);
    b.done()
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    build(0.0)
}
