// SPDX-License-Identifier: MPL-2.0
//! Hopsack: a tow truck of the middle 1990s. A square American cab on a one-and-a-half-ton
//! chassis with twin rear wheels; behind it a wrecker's body with tool lockers, a boom that rises
//! and reaches, two winches with their ropes and hooks, and a lift that folds down behind to pick
//! up a car by its wheels.

use crate::heavy::{Gang, beacon, big_wheel, elbow, frame, glaze, hoop, hot, lens, letters, line, mild, pipe, poly, radiator, square, square_lamp, tread_plate, weigh};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, boxed, bullet, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, bench_seat, blade, glide, smooth_max, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "hopsack",
    trim: Trim { paint: [0.006, 0.095, 0.050], second: [0.80, 0.74, 0.58], metal: 0.0, seats: [0.13, 0.115, 0.095], carpet: [0.035, 0.034, 0.032] },
    weighs: 4500.0,
    drives: Drives { low: false, top_speed: 38.0, to_sixty: 17.0, grip: 0.74, front_drive: 0.0, redline_rpm: 4400.0, drag_area: 2.5, spring: 130_000.0 },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 0.900;
const REAR: f32 = 4.950;
const GANG: Gang = Gang {
    tyre: Tyre { r: 0.408, wide: 0.226, bead: 0.248, hub: 0.394, blocks: false },
    base: REAR - AXLE, track: 1.730, rear_track: 2.070, twin: 0.270, springs: [0.430, 0.500], long: [0.56, 0.68], kg: 0.72,
    rim: Finish::White, hub: Finish::Black, holes: [8, 10], drive: 1.0,
};
const FLOOR: f32 = 0.800;
const DECK: f32 = 0.930;

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The cabin: a straight belt, glass leaning in above it, a flat roof.
fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let f = glide(&[[0.50, 1.120], [1.24, 1.120], [1.31, 1.150], [1.42, 1.240], [1.86, 1.620], [1.95, 1.740], [2.03, 2.05]], q.z) + 0.130 * (q.y / 0.95).powi(2) * ease(1.15, 1.35, q.z) - q.x;
    let t = q.x - glide(&[[0.50, 2.720], [1.28, 2.720], [1.86, 2.625], [1.95, 2.560], [2.03, 2.30]], q.z) + 0.030 * (q.y / 0.95).powi(4);
    let side = q.y - glide(&[[0.55, 0.930], [0.70, 0.968], [1.02, 0.980], [1.23, 0.968], [1.32, 0.950], [1.88, 0.800], [2.05, 0.74]], q.z);
    let walls = smooth_max(f.max(t), side, 0.13);
    smooth_max(walls, q.z - (2.030 - 0.045 * (q.y / 0.8).powi(2)), 0.17).max(0.55 - q.z)
}

const HULL: Hull = Hull { skin: cabin, nose: 1.118 - AXLE, tail: 2.905 - AXLE, wide: 0.982, low: 0.590, high: 2.031 };

/// Bonnet and wings: long, level, sharp along the shoulder.
fn bonnet(p: Vec3) -> f32 {
    let q = r(p);
    let top = glide(&[[0.10, 1.065], [0.25, 1.135], [0.60, 1.195], [1.25, 1.262]], q.x) - 0.030 * (q.y / 0.95).abs().powi(3) + 0.012 * ease(0.52, 0.44, q.y) * ease(0.3, 0.6, q.x);
    let half = glide(&[[0.10, 0.930], [0.40, 0.972], [1.30, 0.980]], q.x) - 0.045 * ease(0.80, 0.55, q.z);
    let front = 0.100 + 0.060 * (q.y / 0.95).powi(4) + 0.030 * ease(0.95, 1.10, q.z) - q.x;
    smooth_max(smooth_max(front, q.y - half, 0.09), q.z - top, 0.075).max(0.50 - q.z).max(q.x - 2.60)
}

const NOSE: Hull = Hull { skin: bonnet, nose: 0.098 - AXLE, tail: 2.600 - AXLE, wide: 0.982, low: 0.585, high: 1.275 };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let h = if x < 1.13 { &NOSE } else { &HULL };
    let p = h.side(x - AXLE, z);
    p + h.out(p) * out
}

fn end(h: &Hull, y: f32, z: f32, tail: bool, out: f32) -> (Vec3, Vec3) {
    let p = h.end(y.abs(), z, tail);
    let o = h.out(p);
    let p = p + o * out;
    (Vec3::new(p.x.copysign(y), p.y, p.z), Vec3::new(o.x.copysign(y), o.y, o.z))
}

const GAP: f32 = 0.0028;

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.95 || q.z < 1.2 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.835, 1.315], [0.835, 1.315], [0.715, 1.890], [-0.715, 1.890]], 0.055)
}

fn back_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.690, 1.330], [0.690, 1.330], [0.640, 1.840], [-0.640, 1.840]], 0.060)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.230, 0.640], [2.360, 0.640], [2.370, 1.300], [2.300, 1.925], [1.735, 1.925], [1.245, 1.345]], 0.045)
}

fn door_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.365, 1.315], [2.285, 1.315], [2.225, 1.862], [1.765, 1.862]], 0.035)
}

fn arch(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    GANG.arch(q.x - AXLE, q.z, rear, 0.500, 0.460)
}

fn lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.98 { return 1.0; }
    (q.y - 0.805).max(0.178 - q.x)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    square(q.y, q.z, [-0.835, 0.745], [0.835, 1.020], 0.030)
}

/// Lamps in the corners of the mouth.
const LAMP: [f32; 2] = [0.700, 0.882];

fn cab(b: &mut Bench) {
    let mild = mild();
    let hem = |m: Mesh| m.hem(0.003, 0.014, |p| p.x.abs() > 1e-4);
    let skin = HULL.half(0.018, |p| {
        let q = r(p);
        // a crease along the door, and a roof with shallow ribs
        -0.005 * (-((q.z - 1.075) / 0.012).powi(2)).exp() * ease(0.85, 0.9, q.y) + 0.004 * (q.y * 24.0).cos() * ease(1.985, 2.0, q.z)
    });
    b.stage = 6;
    let shell = skin.drop(door).drop(screen).drop(back_glass);
    let (roof, low) = shell.cut(|p| 1.935 - p.y);
    b.sheet("roof", hem(roof.clone()).both(), Finish::Paint, 1.0, 0.0, &mild);
    b.rides("headlining", roof.offset(-0.045).both(), Finish::Lining, 5.0, "roof");
    b.sheet("cab shell", hem(low).both(), Finish::Paint, 1.1, 0.0, &mild);
    glaze(b, &HULL, "windscreen", skin.keep(screen).both(), "cab shell", true, false);
    glaze(b, &HULL, "rear window", skin.keep(back_glass).both(), "cab shell", false, false);
    let leaf = skin.keep(|p| door(p) + GAP);
    b.sheet("front door ~", leaf.drop(door_glass).hem(0.003, 0.022, |_| true), Finish::Paint, 1.1, 0.0, &mild);
    glaze(b, &HULL, "front door glass ~", skin.keep(door_glass), "front door ~", false, false);
    b.stage = 8;
    let card = |x: f32, z: f32, deep: f32| on_side(x, z, -deep);
    b.rides("door card ~", Mesh::grid(50, 40, |s, t| { let (x, z) = (1.270 + 1.060 * s, 0.690 + 0.600 * t); card(x, z, 0.058 + 0.030 * ease(0.05, 0.12, (z - 1.02 + 0.10).max(0.0)) * ease(0.20, 0.14, z - 0.92)) }).flipped(), Finish::Leather, 5.0, "front door ~");
    b.rides("arm rest ~", Mesh::sweep(&path(&[card(1.52, 1.02, 0.085), card(1.80, 1.035, 0.095), card(2.16, 1.045, 0.085)], 0.02), &ellipse(0.032, 0.026, 18), true, false, |_| Vec3::Y, bullet), Finish::Leather, 1.0, "front door ~");
    b.rides("window crank ~", rod(card(1.66, 0.93, 0.090), card(1.66, 0.93, 0.105), 0.016).with(&rod(card(1.66, 0.93, 0.108), card(1.75, 0.95, 0.112), 0.006)).with(&rod(card(1.75, 0.95, 0.108), card(1.75, 0.95, 0.140), 0.010)), Finish::Black, 0.3, "front door ~");
    let k = on_side(2.235, 1.180, 0.0);
    b.rides("door handle ~", boxed(k, [0.010, 0.022, 0.075], 0.006).with(&boxed(k + Vec3::new(0.010, 0.004, 0.0), [0.006, 0.010, 0.060], 0.004)), Finish::Black, 0.4, "front door ~");
    // the shop's name on the doors
    let word = |s: f32, text: &str, z0: f32, tall: f32, bold: f32| letters(text, tall, bold, |x, z| { let p = on_side(1.800 + s * x, z0 + z, 0.004); (Vec3::new(p.x * s, p.y, p.z), Vec3::X * s) });
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        b.rides(&format!("door letters {n}"), word(s, "TASSEL", 0.950, 0.095, 0.015).with(&word(s, "TOWING", 0.840, 0.070, 0.011)).with(&word(s, "24 HOURS", 0.755, 0.050, 0.008)), Finish::Second, 0.1, &format!("front door {n}"));
    }

    // bonnet and wings
    b.stage = 7;
    let nose = NOSE.half(0.017, |p| 0.012 * ease(0.050, 0.010, arch(p, false).abs())).keep(|p| r(p).x - 1.115).drop(|p| p.y - 0.590).drop(|p| arch(p, false)).drop(mouth);
    b.sheet("front wing ~", nose.keep(|p| -lid(p)).hem(0.003, 0.016, |_| true), Finish::Paint, 1.1, 0.0, &mild);
    b.sheet("hood", hem(nose.keep(|p| lid(p) + GAP)).both(), Finish::Paint, 1.1, 0.0, &mild);
    b.sheet("hood frame", Mesh::grid(30, 50, |s, t| { let (x, y) = (0.260 + 0.800 * s, 0.720 * (2.0 * t - 1.0)); let mut z = 1.02; while bonnet(Vec3::new(y.abs(), z, AXLE - x)) < 0.0 { z += 0.004; } c(x, y, z - 0.028 - 0.010 * ((x * 14.0).sin() * (y * 11.0).cos()).abs()) }), Finish::Under, 0.9, 0.0, &mild);
    b.rides("wheel lip ~", { let l: Vec<Vec3> = (0..=60).filter_map(|i| { let a = PI * i as f32 / 60.0; let (n, k) = a.sin_cos(); let u = 0.505 * k.signum() * k.abs().powf(0.8); let z = GANG.tyre.hub + 0.465 * n.max(0.0).powf(0.8); (z > 0.60).then(|| on_side(AXLE + u, z, 0.008)) }).collect(); bead(&l, 0.016, 0.012, false) }, Finish::Black, 1.5, "front wing ~");
    let mut bars = Mesh::default();
    let front = |y: f32, z: f32, o: f32| end(&NOSE, y, z, false, o).0;
    for i in 0..5 {
        bars.add(&bead(&(0..=40).map(|k| front(0.565 * (k as f32 / 20.0 - 1.0), 0.772 + 0.055 * i as f32, -0.020)).collect::<Vec<_>>(), 0.008, 0.007, false));
    }
    b.rides("grille", bars, Finish::Black, 3.0, "nose panel");
    b.rides("grille bar", bead(&(0..=60).map(|k| front(0.825 * (k as f32 / 30.0 - 1.0), 0.882, -0.008)).filter(|p| p.x.abs() < 0.575).collect::<Vec<_>>(), 0.010, 0.022, false), Finish::Second, 1.0, "nose panel");
    b.rides("grille tray", Mesh::grid(12, 50, |s, t| front(0.840 * (2.0 * t - 1.0), 0.735 + 0.295 * s, -0.060)), Finish::Black, 1.5, "nose panel");
    let m = front(LAMP[0], LAMP[1], -0.010);
    square_lamp(b, "headlamp", m, Vec3::Z, [0.105, 0.080], "nose panel");
    let m = front(0.885, 0.882, 0.0);
    b.rides("turn signal ~", lens(m, (NOSE.out(m) + Vec3::Z * 0.6).normalize(), [0.042, 0.100, 0.018]), Finish::Amber, 0.3, "front wing ~");
    let l: Vec<Vec3> = (0..=30).map(|i| front(0.90 * (i as f32 / 15.0 - 1.0), 0.690, -0.004)).collect();
    b.sheet("nose panel", Mesh::grid(8, 60, |s, t| front(0.835 * (2.0 * t - 1.0), 1.018 + 0.040 * s, -0.012)).with(&Mesh::grid(8, 60, |s, t| front(0.835 * (2.0 * t - 1.0), 0.600 + 0.145 * s, -0.008))).with(&Mesh::grid(26, 6, |s, t| front(0.590 + 0.018 * t, 0.62 + 0.42 * s, -0.030))).with(&Mesh::grid(26, 6, |s, t| front(-0.608 + 0.018 * t, 0.62 + 0.42 * s, -0.030))), Finish::Black, 1.4, 0.0, &mild);
    b.rides("nose seal", bead(&l, 0.005, 0.008, false), Finish::Rubber, 0.3, "nose panel");
    b.stage = 8;
    let foot = on_side(1.340, 1.300, 0.0);
    let m = c(1.330, 1.150, 1.400);
    b.rides("mirror ~", boxed(m, [0.090, 0.135, 0.035], 0.020).with(&pipe(&[foot - Vec3::Y * 0.10, Vec3::new(m.x - 0.03, m.y - 0.125, m.z)], 0.011)).with(&pipe(&[foot + Vec3::new(-0.06, 0.16, -0.10), Vec3::new(m.x - 0.03, m.y + 0.125, m.z)], 0.011)), Finish::Black, 2.6, "front door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0355, [0.078, 0.122, 0.001], 0.0008), Finish::Mirror, 0.4, "front door ~");
    let wipe = |y0: f32, y1: f32| {
        let (p, o) = end(&HULL, y0, 1.290, false, 0.0);
        let l: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; end(&HULL, y1 + (y0 - y1) * t * 0.9 - 0.02, 1.335 + 0.07 * (1.0 - t), false, 0.013).0 }).collect();
        turned(p, Vec3::Y, &[[-0.01, 0.016], [0.018, 0.014], [0.022, 0.0]], 24).with(&pipe(&[p + Vec3::Y * 0.014, p.lerp(l[7], 0.5) + o * 0.022, l[7] + o * 0.007], 0.0045)).with(&Mesh::tube(&l, 0.0055, 8))
    };
    b.rides("wipers", wipe(0.55, 0.05).with(&wipe(-0.10, -0.62)), Finish::Black, 1.4, "cab shell");
    let mut marks = Mesh::default();
    for y in [-0.62f32, -0.14, 0.0, 0.14, 0.62] {
        let x = 1.86 + 0.06 * (y / 0.6).powi(2);
        let z = crate::heavy::roof_at(&HULL, x - AXLE, y, 0.0);
        marks.add(&lens(c(x, y, z), Vec3::Y, [0.040, 0.026, 0.024]));
    }
    b.rides("roof markers", marks, Finish::Amber, 0.4, "roof");
    b.rides("step ~", tread_plate(1.10, 0.18, |a, w| c(1.24 + a, 0.850 + w, 0.505)).thick(0.004), Finish::Black, 9.0, "rocker ~");
    b.rides("step arms ~", rod(c(1.40, 0.50, 0.60), c(1.40, 0.98, 0.500), 0.015).with(&rod(c(2.20, 0.50, 0.60), c(2.20, 0.98, 0.500), 0.015)), Finish::Black, 3.0, "rocker ~");
}

fn chassis(b: &mut Bench) {
    let (mild, hot, frame) = (mild(), hot(), frame());
    b.stage = 0;
    let rail = line(c, &[[0.200, 0.400, 0.560], [0.55, 0.400, 0.560], [0.90, 0.405, 0.625], [1.40, 0.420, 0.580], [2.00, 0.430, 0.600], [4.10, 0.430, 0.640], [4.95, 0.430, 0.690], [5.70, 0.430, 0.660], [6.080, 0.430, 0.650]]);
    b.sheet("frame rail ~", beam(&rail, 0.034, 0.085), Finish::Under, 5.5, 0.0, &frame);
    for (i, (x, z)) in [(0.300f32, 0.500f32), (1.330, 0.515), (2.300, 0.575), (3.300, 0.620), (4.250, 0.645), (5.600, 0.665), (6.040, 0.650)].into_iter().enumerate() {
        b.sheet(&format!("crossmember {}", i + 1), beam(&[c(x, -0.41, z), c(x, 0.0, z), c(x, 0.41, z)], 0.034, 0.045), Finish::Under, 4.0, 0.0, &frame);
    }
    b.stage = 2;
    b.sheet("bumper bracket ~", beam(&[c(0.040, 0.400, 0.560), c(0.16, 0.400, 0.560), c(0.34, 0.400, 0.560)], 0.008, 0.050), Finish::Under, 6.0, 0.0, &hot);
    let bar = metal(2.6e8, 4.0e8, 0.45);
    let plan: Vec<[f32; 2]> = [[0.000, 0.0], [0.004, 0.50], [0.030, 0.82], [0.110, 0.985], [0.330, 1.010]].iter().map(|p| [p[0] - AXLE, p[1]]).collect();
    b.sheet("front bumper", blade(&plan, &[[-0.030, 0.460], [-0.008, 0.462], [0.004, 0.480], [0.006, 0.560], [0.002, 0.640], [-0.012, 0.658], [-0.040, 0.660]], 1.0).both().hem(0.003, 0.008, |_| true), Finish::Chrome, 3.0, 0.0, &bar);
    // bars to push with, faced with rubber
    let push = |y: f32| elbow(&[c(-0.020, y, 0.470), c(-0.075, y, 0.520), c(-0.075, y, 0.930), c(0.020, y, 1.000)], 0.024, 0.07);
    b.sheet("push bars", push(0.340).with(&push(-0.340)).with(&rod(c(-0.075, -0.340, 0.900), c(-0.075, 0.340, 0.900), 0.022)).with(&rod(c(-0.075, -0.340, 0.690), c(-0.075, 0.340, 0.690), 0.022)), Finish::Black, 4.0, 0.0, &hot);
    b.rides("push pads", boxed(c(-0.110, 0.340, 0.720), [0.040, 0.150, 0.018], 0.008).with(&boxed(c(-0.110, -0.340, 0.720), [0.040, 0.150, 0.018], 0.008)), Finish::Rubber, 4.0, "push bars");
    GANG.put(b);
    vee_eight(b, Vec3::new(0.0, 0.270, -0.170));
    radiator(b, c(0.360, 0.0, 0.830), [0.370, 0.200], 24.0);
    b.stage = 2;
    b.lump("gearbox", turned(c(1.440, 0.0, 0.705), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.190], [0.10, 0.180], [0.20, 0.140], [0.50, 0.120], [0.72, 0.085], [0.76, 0.050], [0.77, 0.0]], 36).with(&boxed(c(1.80, 0.0, 0.585), [0.150, 0.040, 0.17], 0.015)), Finish::Alloy, 92.0, "engine");
    b.inner("prop shaft", rod(c(2.22, 0.0, 0.700), c(3.30, 0.0, 0.560), 0.042).with(&rod(c(3.36, 0.0, 0.555), c(REAR - 0.32, 0.0, GANG.tyre.hub + 0.02), 0.042)), Finish::Black, 30.0, "rear axle");
    b.lump("power take-off", boxed(c(1.62, 0.190, 0.660), [0.070, 0.070, 0.090], 0.02).with(&turned(c(1.72, 0.190, 0.660), -Vec3::Z, &[[0.0, 0.055], [0.12, 0.055], [0.13, 0.040], [0.13, 0.0]], 28)), Finish::Iron, 19.0, "engine");
    b.lump("fuel tank", boxed(c(3.350, -0.640, 0.590), [0.150, 0.150, 0.400], 0.05), Finish::Black, 105.0, "fuel tank");
    b.lump("batteries", boxed(c(3.180, 0.640, 0.630), [0.120, 0.110, 0.230], 0.010), Finish::Black, 52.0, "batteries");
    b.lump("oil tank", boxed(c(3.700, 0.640, 0.630), [0.120, 0.140, 0.190], 0.02).with(&turned(c(3.66, 0.64, 0.765), Vec3::Y, &[[0.0, 0.035], [0.03, 0.035], [0.035, 0.0]], 24)), Finish::Steel, 62.0, "oil tank");
    b.lump("silencer", Mesh::sweep(&(0..=20).map(|i| c(2.55 + 0.62 * i as f32 / 20.0, -0.270, 0.470)).collect::<Vec<_>>(), &ellipse(0.115, 0.075, 28), true, false, |_| Vec3::Y, bullet).with(&pipe(&[c(1.20, -0.30, 0.62), c(1.50, -0.30, 0.46), c(2.20, -0.28, 0.45), c(2.60, -0.27, 0.47)], 0.032)).with(&pipe(&[c(3.12, -0.27, 0.47), c(4.05, -0.30, 0.52), c(4.60, -0.30, 0.84), c(5.25, -0.32, 0.82), c(5.65, -0.62, 0.50), c(5.98, -0.80, 0.46)], 0.032)), Finish::Steel, 26.0, "silencer");
    b.lump("steering box", boxed(c(0.620, 0.480, 0.640), [0.050, 0.075, 0.080], 0.025).with(&rod(c(0.62, 0.500, 0.62), c(0.64, 0.510, 0.47), 0.016)), Finish::Iron, 16.0, "steering box");
    b.lump("battery", boxed(c(0.50, 0.640, 0.950), [0.090, 0.095, 0.130], 0.008), Finish::Black, 19.0, "battery");
    b.lump("washer bottle", boxed(c(0.50, -0.640, 0.930), [0.080, 0.110, 0.100], 0.03), Finish::White, 4.0, "washer bottle");
    b.sheet("wing apron ~", Mesh::grid(36, 24, |s, t| c(0.230 + 0.880 * s, 0.560 + 0.300 * ease(0.55, 0.95, t), 0.700 + 0.300 * t)), Finish::Under, 1.3, 0.0, &mild);
    b.sheet("wheel house ~", Mesh::grid(50, 14, |s, t| { let a = PI * s; let (n, k) = a.sin_cos(); let p = c(AXLE - 0.500 * k.signum() * k.abs().powf(0.8), 0.620 + 0.300 * t, 0.520 + 0.350 * n.max(0.0).powf(0.7)); Vec3::new(p.x, p.y, p.z) }), Finish::Black, 1.4, 0.0, &mild);
    b.sheet("radiator support", Mesh::grid(8, 50, |s, t| c(0.250 + 0.040 * (s - 0.5), 0.800 * (2.0 * t - 1.0), 1.030)).with(&Mesh::grid(20, 8, |s, t| c(0.250, 0.560 + 0.220 * t, 0.560 + 0.470 * s)).both()), Finish::Under, 1.6, 0.0, &mild);

    b.stage = 3;
    b.sheet("cab floor", Mesh::grid(66, 74, |s, t| {
        let (x, y) = (1.150 + 1.530 * s, 0.900 * (2.0 * t - 1.0));
        let hump = ease(0.27, 0.15, y.abs()) * ease(2.25, 1.35, x);
        c(x, y, FLOOR + 0.180 * hump)
    }), Finish::Under, 1.3, 0.0, &mild);
    b.rides("cab mat", Mesh::grid(50, 70, |s, t| {
        let (x, y) = (1.230 + 1.050 * s, 0.860 * (2.0 * t - 1.0));
        c(x, y, FLOOR + 0.010 + 0.180 * ease(0.27, 0.15, y.abs()) * ease(2.25, 1.35, x) + 0.002 * (y * 220.0).sin())
    }), Finish::Carpet, 7.0, "cab floor");
    let up = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| { let q = HULL.side(p[0] - AXLE, p[1]); q - HULL.out(q) * deep }).collect::<Vec<_>>();
    b.sheet("rocker ~", beam(&up(&[[1.150, 0.660], [1.60, 0.660], [2.10, 0.660], [2.690, 0.660]], 0.052), 0.030, 0.042), Finish::Paint, 1.8, 0.0, &hot);
    b.sheet("front post ~", Mesh::sweep(&up(&[[1.180, 0.680], [1.178, 0.95], [1.180, 1.22], [1.245, 1.340], [1.45, 1.56], [1.70, 1.82], [1.83, 1.905], [2.10, 1.930], [2.46, 1.915]], 0.046), &[[-0.024, -0.019], [0.024, -0.019], [0.024, 0.019], [-0.024, 0.019]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Paint, 1.6, 0.0, &hot);
    b.sheet("rear hoop", hoop(&HULL, 2.485 - AXLE, 0.690, 0.044, [0.030, 0.018]), Finish::Paint, 1.6, 0.0, &hot);
    b.sheet("back rail", beam(&[c(2.668, -0.86, 1.240), c(2.676, 0.0, 1.240), c(2.668, 0.86, 1.240)], 0.014, 0.030), Finish::Paint, 1.4, 0.0, &hot);
    b.sheet("header", beam(&(0..=20).map(|i| { let y = 0.70 * (i as f32 / 10.0 - 1.0); c(1.790 + 0.07 * (y / 0.7).powi(2), y, 1.905) }).collect::<Vec<_>>(), 0.018, 0.012), Finish::Paint, 1.4, 0.0, &hot);
}

fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    let (cushion, back) = bench_seat(2.140 - AXLE, 1.130, 0.52, 0.47, 0.700);
    b.lump("seat cushion", cushion, Finish::Cloth, 17.0, "seat");
    b.lump("seat back", back, Finish::Cloth, 16.0, "seat");
    b.lump("seat frame", boxed(c(2.080, 0.0, 0.930), [0.62, 0.060, 0.200], 0.02), Finish::Black, 14.0, "seat");
    let prof = Curve::new(&[[0.000, 1.265], [0.120, 1.275], [0.330, 1.255], [0.365, 1.215], [0.350, 1.090], [0.300, 0.990], [0.200, 0.960]]);
    b.sheet("dash", Mesh::grid(36, 90, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.880 * (2.0 * t - 1.0);
        let pod = ease(0.70, 0.62, y) * ease(0.02, 0.10, y);
        c(1.175 + x + 0.030 * pod * ease(0.15, 0.33, x), y, z + 0.028 * pod * ease(1.18, 1.26, z))
    }), Finish::Leather, 1.8, 0.0, &mild);
    let on = |y: f32, z: f32, d: f32| c(1.572 + 0.08 * (z - 1.15) + d - if y > 0.05 && y < 0.68 { 0.0 } else { 0.030 }, y, z);
    b.rides("cluster", Mesh::grid(6, 20, |s, t| on(0.150 + 0.440 * t, 1.085 + 0.130 * s, 0.002)), Finish::Black, 1.5, "dash");
    let (mut rims, mut dials) = (Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.470f32, 1.150f32, 0.052f32), (0.350, 1.150, 0.052), (0.250, 1.180, 0.026), (0.250, 1.118, 0.026), (0.555, 1.180, 0.026), (0.555, 1.118, 0.026)] {
        let k = on(y, z, 0.004);
        rims.add(&turned(k, -Vec3::Z, &[[-0.006, q + 0.004], [0.005, q + 0.003], [0.007, q], [0.004, q * 0.92]], 40)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0010));
        dials.add(&turned(k, -Vec3::Z, &[[0.003, q * 0.94], [0.003, 0.0]], 40));
    }
    b.rides("dash rims", rims, Finish::Steel, 0.5, "dash");
    b.rides("dials", dials, Finish::Dial, 1.0, "dash");
    let k = on(-0.020, 1.120, 0.004);
    b.rides("radio", boxed(k, [0.092, 0.028, 0.010], 0.004).with(&boxed(k - Vec3::Y * 0.070, [0.092, 0.026, 0.010], 0.004)), Finish::Black, 1.6, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(0.050f32, 1.120f32), (-0.090, 1.120), (0.045, 1.050), (-0.020, 1.050), (-0.085, 1.050)] {
        knobs.add(&turned(on(y, z, 0.014), -Vec3::Z, &[[0.0, 0.012], [0.014, 0.011], [0.016, 0.0]], 20));
    }
    for y in [-0.24f32, -0.70, 0.76] {
        for i in 0..5 {
            knobs.add(&boxed(on(y, 1.150 + 0.014 * i as f32, 0.004), [0.060, 0.003, 0.008], 0.002));
        }
    }
    b.rides("dash knobs", knobs, Finish::Black, 0.6, "dash");
    b.rides("glove box", boxed(on(-0.480, 1.090, 0.004), [0.170, 0.045, 0.008], 0.006), Finish::Leather, 1.0, "dash");
    // a two-way radio, its coiled lead, and a clipboard on the seat
    let k = c(1.560, -0.060, 0.960);
    b.rides("two-way radio", boxed(k, [0.095, 0.030, 0.085], 0.006), Finish::Black, 2.0, "dash");
    b.rides("microphone", boxed(k + Vec3::new(0.120, 0.030, -0.09), [0.028, 0.040, 0.016], 0.010).with(&crate::kit::coil(k + Vec3::new(0.120, -0.010, -0.09), k + Vec3::new(0.080, -0.10, -0.02), 0.008, 0.0022, 16.0)), Finish::Black, 0.3, "dash");
    b.rides("clipboard", boxed(c(2.060, -0.260, 1.198), [0.120, 0.003, 0.160], 0.002).turned(Quat::IDENTITY), Finish::Wood, 0.4, "cab floor");
    b.rides("job sheets", boxed(c(2.070, -0.260, 1.203), [0.108, 0.002, 0.142], 0.001), Finish::White, 0.1, "cab floor");
    big_wheel(b, c(1.700, 0.410, 1.240), Vec3::new(0.0, 0.50, -0.866), 0.195, c(1.290, 0.410, 0.990), c(0.680, 0.480, 0.690));
    b.rides("pedals", [0.520f32, 0.400].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(1.300, *y, 0.930), [0.042, 0.036, 0.007], 0.005)).with(&rod(c(1.29, *y, 0.94), c(1.24, *y, 1.12), 0.008))), Finish::Rubber, 2.0, "cab floor");
    b.rides("lever box", boxed(c(1.720, 0.060, 1.060), [0.070, 0.070, 0.090], 0.015).with(&[-0.04f32, 0.0, 0.04].iter().fold(Mesh::default(), |m, d| m.with(&rod(c(1.72, 0.06 + d, 1.12), c(1.70, 0.06 + d, 1.22), 0.005)).with(&crate::kit::blob(Vec3::splat(0.011)).moved(c(1.70, 0.06 + d, 1.225))))), Finish::Black, 3.0, "cab floor");
    b.rides("inside mirror", boxed(c(1.760, 0.0, 1.800), [0.125, 0.032, 0.008], 0.007).with(&rod(c(1.755, 0.0, 1.81), c(1.76, 0.0, 1.875), 0.005)), Finish::Black, 0.5, "cab shell");
    b.rides("sun visor ~", boxed(c(1.880, 0.400, 1.895), [0.200, 0.006, 0.075], 0.005), Finish::Lining, 0.6, "roof");
    let strap = |s: f32| Mesh::sweep(&path(&[c(2.50, s * 0.760, 1.72), c(2.46, s * 0.70, 1.45), c(2.20, s * 0.30, 1.160)], 0.03), &ellipse(0.0012, 0.023, 10), true, false, |_| Vec3::X, |_| 1.0);
    b.rides("belts of the seats", strap(1.0).with(&strap(-1.0)), Finish::Rubber, 0.8, "cab shell");
}

/// Upper line of the lockers.
fn ridge(x: f32) -> f32 {
    glide(&[[2.86, 1.235], [4.40, 1.235], [5.50, 1.150], [6.14, 1.060]], x)
}

const FRONT: f32 = 2.880;
const TAIL: f32 = 6.120;

/// Outer sill, side, shoulder, inner wall and deck of the wrecker's body.
fn wrecker(b: &mut Bench, k: f32) {
    let (mild, hot) = (mild(), hot());
    let section = |x: f32, t: f32| {
        let h = ridge(x);
        let l = Curve::new(&[[1.150, 0.560], [1.172, 0.600], [1.180, 0.800], [1.176, h - 0.060], [1.160, h - 0.015], [1.115, h], [0.740, h], [0.700, h - 0.012], [0.690, h - 0.050], [0.690, DECK + 0.03], [0.665, DECK], [0.0, DECK]]);
        l.at(l.len() * t)
    };
    let all = Mesh::grid(170, 110, |s, t| { let x = FRONT + (TAIL - FRONT) * s; let [y, z] = section(x, t); c(x, y.max(0.0), z) }).flipped();
    let hole = |p: Vec3| { let q = r(p); if q.y < 1.0 { 1.0 } else { GANG.arch(q.x - AXLE, q.z, true, 0.500, 0.470) } };
    let locker = |i: usize, p: Vec3| { let q = r(p); if q.y < 1.12 { return 1.0; } let v = LOCKERS[i]; square(q.x, q.z, v[0], v[1], 0.030) };
    b.stage = 7;
    let (deck, side) = all.cut(|p| p.x - 0.678);
    b.sheet("deck", deck.map(|p| { let q = r(p); let _ = q; p }).both(), Finish::Black, 3.0, 0.0, &mild);
    b.rides("deck plate", tread_plate(TAIL - FRONT - 0.06, 1.30, |a, w| c(FRONT + 0.03 + a, 0.65 - w, DECK + 0.004)).flipped(), Finish::Steel, 18.0, "deck");
    let side = side.drop(hole);
    let panel = side.drop(|p| locker(0, p)).drop(|p| locker(1, p));
    b.sheet("body side ~", panel.hem(0.003, 0.018, |_| true), Finish::Paint, 1.6, 0.0, &mild);
    // a cream sweep down the side
    let stripe = |p: Vec3| { let q = r(p); if q.y < 1.1 { return 1.0; } (q.z - (ridge(q.x) - 0.105)).abs() - 0.020 };
    b.rides("body stripe ~", side.keep(stripe).offset(0.0016), Finish::Second, 0.2, "body side ~");
    for i in 0..2 {
        let n = format!("locker door {} ~", i + 1);
        // open lockers show what they hold
        let [a, z] = LOCKERS[i];
        let turn = Quat::from_rotation_y(if i == 0 { -1.75 } else { 1.75 } * k);
        let x = if i == 0 { a[0] } else { z[0] };
        let hinge = c(x, 1.176, 0.8);
        let swing = |m: Mesh| m.map(|p| hinge + turn * (p - hinge));
        let leaf = side.keep(|p| locker(i, p) + GAP);
        b.sheet(&n, swing(leaf.clone().hem(0.003, 0.020, |_| true)), Finish::Paint, 1.4, 0.0, &mild);
        b.rides(&format!("{} stripe ~", n.trim_end_matches(" ~")), swing(leaf.keep(stripe).offset(0.0016)), Finish::Second, 0.1, &n);
        let lock = c(if i == 0 { z[0] - 0.08 } else { a[0] + 0.07 }, 1.180, 0.5 * (a[1] + z[1]));
        b.rides(&format!("{} latch ~", n.trim_end_matches(" ~")), swing(boxed(lock, [0.004, 0.045, 0.038], 0.003).with(&boxed(lock + Vec3::X * 0.006, [0.005, 0.030, 0.020], 0.003))), Finish::Steel, 0.6, &n);
        // back, floor and shelf of the locker
        let (xa, xz) = (a[0] - 0.04, z[0] + 0.04);
        let tray = |h: f32| Mesh::grid(30, 14, |s, t| c(xa + (xz - xa) * s, 0.740 + 0.420 * t, h));
        b.sheet(&format!("locker {} ~", i + 1), tray(a[1] - 0.012).with(&Mesh::grid(30, 18, |s, t| c(xa + (xz - xa) * s, 0.735, a[1] - 0.012 + (z[1] - a[1] + 0.06) * t))).with(&if i == 0 { tray(0.5 * (a[1] + z[1])) } else { Mesh::default() }), Finish::Black, 1.4, 0.0, &mild);
    }
    let link = |m: Vec3, up: bool| { let l: Vec<Vec3> = (0..24).map(|i| { let a = i as f32 / 24.0 * TAU; let (n, c) = a.sin_cos(); m + Vec3::new(if up { 0.0 } else { 0.012 * c }, if up { 0.012 * c } else { 0.0 }, 0.022 * n) }).collect(); Mesh::sweep(&l, &ellipse(0.0038, 0.0038, 8), true, true, |_| if up { Vec3::X } else { Vec3::Y }, |_| 1.0) };
    let mut chain = Mesh::default();
    for j in 0..3 {
        for i in 0..14 {
            chain.add(&link(c(3.12 + 0.034 * i as f32, 0.90 + 0.05 * j as f32, 0.655), i % 2 == 0));
        }
    }
    b.rides("chains ~", chain, Finish::Steel, 16.0, "locker 1 ~");
    b.rides("pulley blocks ~", [3.68f32, 3.88].iter().fold(Mesh::default(), |m, x| m.with(&turned(c(*x, 0.96, 0.740), Vec3::X, &[[-0.030, 0.0], [-0.030, 0.085], [-0.022, 0.092], [-0.010, 0.078], [0.010, 0.078], [0.022, 0.092], [0.030, 0.085], [0.030, 0.0]], 40))), Finish::Red, 12.0, "locker 1 ~");
    b.rides("jack ~", rod(c(3.18, 0.96, 0.915), c(3.62, 0.96, 0.915), 0.034).with(&boxed(c(3.12, 0.96, 0.915), [0.070, 0.040, 0.060], 0.01)).with(&rod(c(3.62, 0.96, 0.915), c(3.95, 0.96, 0.935), 0.012)), Finish::Red, 14.0, "locker 1 ~");
    b.rides("fire extinguisher ~", turned(c(5.780, 0.940, 0.640), Vec3::Y, &[[0.0, 0.0], [0.0, 0.050], [0.24, 0.050], [0.28, 0.028], [0.30, 0.013], [0.33, 0.013], [0.33, 0.0]], 32), Finish::Red, 5.0, "locker 2 ~");

    // the ends of the lockers
    let close = |x: f32, low: f32| Mesh::grid(22, 18, |s, t| c(x, 0.695 + 0.478 * t, low + (ridge(x) - 0.006 - low) * s));
    b.sheet("body front ~", close(FRONT + 0.004, 0.570).hem(0.003, 0.014, |_| true), Finish::Paint, 1.4, 0.0, &mild);
    b.sheet("body tail ~", close(TAIL - 0.004, 0.570).flipped().hem(0.003, 0.014, |_| true), Finish::Paint, 1.6, 0.0, &mild);
    b.sheet("rear wheel tub ~", Mesh::grid(50, 24, |s, t| {
        let (n, m) = (s * PI).sin_cos();
        let x = REAR - 0.515 * m.signum() * m.abs().powf(0.8);
        let z = 0.560 + 0.345 * n.max(0.0).powf(0.6);
        if t < 0.65 { c(x, 1.168 - 0.480 * t / 0.65, z) } else { c(x, 0.688, z - (z - 0.56) * (t - 0.65) / 0.35 * 0.85) }
    }), Finish::Black, 1.6, 0.0, &mild);
    for (i, x) in BEARERS.into_iter().enumerate() {
        b.sheet(&format!("deck bearer {}", i + 1), beam(&[c(x, -1.10, 0.845 - 0.0), c(x, 0.0, 0.845), c(x, 1.10, 0.845)].map(|p| if p.x.abs() > 1.0 { Vec3::new(p.x.signum() * if (x - REAR).abs() < 0.6 { 0.66 } else { 1.120 }, p.y, p.z) } else { p }), 0.030, 0.075), Finish::Under, 4.0, 0.0, &hot);
    }
    b.stage = 9;
    let z = 0.860;
    for (n, y, f) in [("tail lamp ~", 1.085f32, Finish::Red), ("brake lamp ~", 0.960, Finish::Red), ("tail turn signal ~", 0.835, Finish::Amber)] {
        b.rides(n, lens(c(TAIL + 0.001, y, z), -Vec3::Z, [0.052, 0.052, 0.016]), f, 0.3, "body tail ~");
        b.rides(&format!("{} seal ~", n.trim_end_matches(" ~")), lens(c(TAIL - 0.002, y, z), -Vec3::Z, [0.060, 0.060, 0.008]), Finish::Rubber, 0.2, "body tail ~");
    }
    b.rides("reversing lamp ~", lens(c(TAIL + 0.001, 0.900, 0.700), -Vec3::Z, [0.055, 0.030, 0.014]), Finish::LampGlass, 0.3, "body tail ~");
    b.rides("side marker ~", lens(c(3.02, 1.180, 0.640), Vec3::X, [0.045, 0.018, 0.014]).with(&lens(c(3.02, 1.180, 0.640), Vec3::X, [0.045, 0.018, 0.014])), Finish::Amber, 0.2, "body side ~");
    b.rides("mud flap ~", Mesh::grid(20, 16, |s, t| c(5.640 + 0.03 * s * s, 0.700 + 0.460 * t, 0.590 - 0.400 * s)).thick(0.009), Finish::Rubber, 5.0, "body side ~");
    b.rides("mud flap letters ~", Mesh::grid(4, 16, |s, t| c(5.690, 0.740 + 0.380 * t, 0.255 + 0.045 * s)).flipped(), Finish::Steel, 0.4, "body side ~");
    b.rides("rear plate", boxed(c(TAIL + 0.004, 0.930, 1.000), [0.150, 0.038, 0.002], 0.001), Finish::White, 0.2, "body tail left");
    b.rides("rear plate letters", letters("TT 1240", 0.050, 0.008, |x, z| (c(TAIL + 0.008, 0.930 - x, 0.975 + z), -Vec3::Z)), Finish::Black, 0.0, "body tail left");
}

const LOCKERS: [[[f32; 2]; 2]; 2] = [[[3.040, 0.640], [4.140, 1.070]], [[5.560, 0.620], [5.990, 0.980]]];
const BEARERS: [f32; 5] = [3.050, 3.650, 4.350, 5.500, 5.950];

/// Mast, boom, ropes, hooks and the lift behind. `k`: 0 folded for the road, 1 at work.
fn gear(b: &mut Bench, k: f32) {
    let plate = hot();
    b.stage = 8;
    let ear = |y: f32| {
        let l = [[3.86f32, DECK + 0.004], [4.62, DECK + 0.004], [4.56, 1.10], [4.24, 1.420], [4.04, 1.420], [3.90, 1.10]];
        Mesh::plate(&l.map(|p| c(p[0], y, p[1]))).refine(0.05).thick(0.014)
    };
    b.lump("boom mast", ear(0.235).with(&ear(-0.235)).with(&ear(0.180)).with(&ear(-0.180)).with(&boxed(c(4.24, 0.0, DECK + 0.03), [0.340, 0.026, 0.420], 0.006)).with(&boxed(c(3.96, 0.0, 1.06), [0.235, 0.11, 0.010], 0.004)), Finish::Black, 190.0, "boom mast");
    let pivot = c(4.140, 0.0, 1.340);
    let a = (12.0 + 25.0 * k).to_radians();
    let (n, m) = a.sin_cos();
    let along = Vec3::new(0.0, n, -m);
    let up = Vec3::new(0.0, m, n);
    let on = |s: f32, y: f32, h: f32| pivot + along * s + Vec3::X * y + up * h;
    let boxy = |s0: f32, s1: f32, w: f32, h: f32| { let q = Quat::from_mat3(&bevy_math::Mat3::from_cols(Vec3::X, up, Vec3::X.cross(up))); boxed(Vec3::ZERO, [w, h, 0.5 * (s1 - s0)], 0.010).turned(q).moved(on(0.5 * (s0 + s1), 0.0, 0.0)) };
    let reach = 1.720 + 1.050 * k;
    let outer = boxy(-0.10, 1.560, 0.115, 0.135).with(&rod(on(0.0, -0.250, 0.0), on(0.0, 0.250, 0.0), 0.038)).with(&boxy(1.500, 1.570, 0.126, 0.146)).with(&boxy(0.62, 0.74, 0.122, 0.142));
    b.lump("boom", outer, Finish::Second, 175.0, "boom");
    b.lump("boom reach", boxy(reach - 1.50, reach, 0.092, 0.110), Finish::Black, 92.0, "boom");
    b.inner("boom letters", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&letters("TASSEL", 0.110, 0.019, |x, z| (on(1.08 + s * x, s * 0.1165, z - 0.060), Vec3::X * *s)))), Finish::Paint, 0.1, "boom");
    // head with two sheaves
    let tip = reach + 0.02;
    let cheek = |y: f32| Mesh::plate(&[[-0.10f32, -0.11], [0.10, -0.10], [0.19, 0.02], [0.17, 0.12], [0.06, 0.17], [-0.10, 0.11]].map(|p| on(tip + p[0], y, p[1]))).thick(0.012);
    b.lump("boom head", cheek(0.135).with(&cheek(-0.135)).with(&cheek(0.0)).with(&rod(on(tip + 0.08, -0.150, 0.045), on(tip + 0.08, 0.150, 0.045), 0.022)), Finish::Black, 34.0, "boom");
    let sheave = |y: f32| turned(on(tip + 0.08, y - 0.022, 0.045), Vec3::X, &[[0.0, 0.0], [0.0, 0.092], [0.006, 0.094], [0.016, 0.078], [0.028, 0.078], [0.038, 0.094], [0.044, 0.092], [0.044, 0.0]], 40);
    b.lump("boom sheaves", sheave(0.068).with(&sheave(-0.068)), Finish::Steel, 14.0, "boom");
    // rams from the deck
    let low = c(4.560, 0.0, DECK + 0.10);
    let high = on(1.150, 0.0, -0.150);
    let ram = |y: f32| { let (p, q) = (low + Vec3::X * y, high + Vec3::X * y); let d = (q - p).normalize(); rod(p, p + d * 0.46, 0.048).with(&rod(p - Vec3::X * 0.05, p + Vec3::X * 0.05, 0.030)) };
    let shine = |y: f32| { let (p, q) = (low + Vec3::X * y, high + Vec3::X * y); let d = (q - p).normalize(); rod(p + d * 0.44, q, 0.027).with(&rod(q - Vec3::X * 0.045, q + Vec3::X * 0.045, 0.028)) };
    b.lump("boom rams", ram(0.170).with(&ram(-0.170)), Finish::Black, 46.0, "boom");
    b.inner("ram rods", shine(0.170).with(&shine(-0.170)), Finish::Chrome, 24.0, "boom");
    b.inner("ram hoses", [0.170f32, -0.170].iter().fold(Mesh::default(), |g, y| g.with(&pipe(&[low + Vec3::new(*y, 0.05, 0.05), low + Vec3::new(y * 0.9, 0.20, 0.20), c(4.20, y * 0.7, DECK + 0.05)], 0.011))), Finish::Rubber, 4.0, "boom");
    // two winches on the mast, wound with rope
    let mut drums = Mesh::default();
    let mut wound = Mesh::default();
    let mut motors = Mesh::default();
    for y in [0.115f32, -0.115] {
        let m = c(3.930, y, 1.330);
        drums.add(&turned(m - Vec3::X * 0.095, Vec3::X, &[[0.0, 0.0], [0.0, 0.118], [0.010, 0.120], [0.014, 0.060], [0.176, 0.060], [0.180, 0.120], [0.190, 0.118], [0.190, 0.0]], 44));
        for i in 0..14 {
            let x = -0.078 + 0.012 * i as f32;
            wound.add(&turned(m + Vec3::X * (x - 0.006), Vec3::X, &[[0.0, 0.086], [0.003, 0.0915], [0.006, 0.0930], [0.009, 0.0915], [0.012, 0.086]], 40));
        }
        motors.add(&rod(m + Vec3::X * 0.095 * y.signum(), m + Vec3::X * 0.260 * y.signum(), 0.050)).add(&boxed(m + Vec3::X * 0.118 * y.signum(), [0.026, 0.085, 0.085], 0.02));
    }
    b.lump("winch drums", drums, Finish::Black, 66.0, "boom mast");
    b.lump("winch motors", motors, Finish::Red, 40.0, "boom mast");
    let mut rope = Mesh::default();
    let mut hooks = Mesh::default();
    let mut weights = Mesh::default();
    for (i, y) in [0.068f32, -0.068].into_iter().enumerate() {
        let from = c(3.930, y * 1.5, 1.422);
        let over = on(tip + 0.08, y, 0.045 + 0.084);
        let round: Vec<Vec3> = (0..=8).map(|j| { let t = (90.0 - 90.0 * j as f32 / 8.0).to_radians(); on(tip + 0.08, y, 0.045) + (Vec3::new(0.0, 0.0, -1.0) * t.cos() + Vec3::Y * t.sin()) * 0.084 }).collect();
        let _ = over;
        let hang = 0.30 + if i == 0 { 1.10 } else { 0.35 } * k;
        let e = *round.last().unwrap_or(&from);
        let knot = e - Vec3::Y * hang;
        let mut l = vec![from];
        l.extend(round);
        l.push(knot);
        rope.add(&Mesh::tube(&l.windows(2).flat_map(|w| (0..8).map(|j| w[0].lerp(w[1], j as f32 / 8.0)).collect::<Vec<_>>()).chain([knot]).collect::<Vec<_>>(), 0.0070, 8));
        weights.add(&turned(knot + Vec3::Y * 0.04, -Vec3::Y, &[[0.0, 0.0], [0.0, 0.016], [0.03, 0.030], [0.10, 0.034], [0.13, 0.022], [0.14, 0.0]], 28));
        let h = knot - Vec3::Y * 0.10;
        let bend: Vec<Vec3> = [[0.0f32, 0.0f32], [0.0, -0.045], [0.028, -0.075], [0.050, -0.120], [0.030, -0.165], [-0.012, -0.172], [-0.046, -0.145], [-0.052, -0.112]].iter().map(|p| h + Vec3::new(0.0, p[1], p[0])).collect();
        hooks.add(&Mesh::sweep(&path(&bend, 0.008), &ellipse(0.0125, 0.0155, 16), true, false, |_| Vec3::X, |t| 1.05 - 0.55 * t * t)).add(&rod(h + Vec3::new(0.0, -0.060, 0.020), h + Vec3::new(0.0, -0.118, -0.050), 0.004));
    }
    b.inner("winch rope", wound.with(&rope), Finish::Steel, 26.0, "boom");
    b.inner("hook weights", weights, Finish::Black, 7.0, "boom");
    b.inner("tow hooks", hooks, Finish::Red, 6.0, "boom");

    // the lift: an arm on a slide at the tail, a crossbar, two cradles for the wheels
    let foot = c(6.180, 0.0, 0.620);
    b.lump("lift post", boxed(c(6.085, 0.0, 0.760), [0.150, 0.250, 0.055], 0.01).with(&[-0.12f32, 0.12].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(6.17, *y, 0.640), [0.014, 0.090, 0.085], 0.006)))).with(&rod(c(6.180, -0.150, 0.620), c(6.180, 0.150, 0.620), 0.030)), Finish::Black, 96.0, "lift");
    let a = (95.0 - 101.0 * k).to_radians();
    let (n, m) = a.sin_cos();
    let (d, u) = (Vec3::new(0.0, n, -m), Vec3::new(0.0, m, n));
    let q = Quat::from_mat3(&bevy_math::Mat3::from_cols(Vec3::X, u, Vec3::X.cross(u)));
    let slab = |s0: f32, s1: f32, w: f32, h: f32, y: f32, up: f32| boxed(Vec3::ZERO, [w, h, 0.5 * (s1 - s0)], 0.008).turned(q).moved(foot + d * 0.5 * (s0 + s1) + Vec3::X * y + u * up);
    let long = 1.180 + 0.42 * k;
    b.lump("lift arm", slab(0.0, 0.980, 0.075, 0.060, 0.0, 0.0), Finish::Black, 68.0, "lift");
    b.lump("lift reach", slab(long - 0.90, long, 0.058, 0.044, 0.0, 0.0), Finish::Steel, 38.0, "lift");
    let bar = slab(long - 0.060, long + 0.060, 0.780, 0.050, 0.0, 0.0).with(&slab(long - 0.09, long + 0.09, 0.110, 0.066, 0.0, 0.0));
    b.lump("lift crossbar", bar, Finish::Second, 58.0, "lift");
    let mut cradle = Mesh::default();
    for s in [-1.0f32, 1.0] {
        cradle.add(&slab(long + 0.02, long + 0.50, 0.030, 0.024, s * 0.780, 0.010)).add(&slab(long + 0.02, long + 0.50, 0.030, 0.024, s * 0.560, 0.010)).add(&slab(long + 0.46, long + 0.52, 0.150, 0.040, s * 0.670, 0.030)).add(&slab(long + 0.02, long + 0.08, 0.150, 0.040, s * 0.670, 0.030));
    }
    b.lump("wheel cradles", if k < 0.5 { cradle.map(|p| { let v = p - foot; let s = v.dot(d); foot + d * (2.0 * long - s) + Vec3::X * v.x + u * (v.dot(u) - 0.085) }).flipped() } else { cradle }, Finish::Red, 44.0, "lift");
    let (p, e) = (c(5.990, 0.0, 0.930), foot + d * 0.42 + u * 0.075);
    let w = (e - p).normalize();
    b.inner("lift ram", rod(p, p + w * p.distance(e) * 0.62, 0.042), Finish::Black, 18.0, "lift");
    b.inner("lift ram rod", rod(p + w * p.distance(e) * 0.60, e, 0.024), Finish::Chrome, 9.0, "lift");

    // small wheels on a rack, to put under a car whose own won't turn
    let dolly = Tyre { r: 0.175, wide: 0.100, bead: 0.100, hub: 0.17, blocks: false };
    let rubber = dolly.mesh();
    let hub = turned(Vec3::X * -0.03, Vec3::X, &[[0.0, 0.0], [0.0, 0.102], [0.05, 0.102], [0.055, 0.080], [0.050, 0.040], [0.085, 0.035], [0.088, 0.0]], 32);
    let spots: Vec<Vec3> = [(4.95f32, 0.93f32), (5.33, 0.93)].iter().map(|p| c(p.0, p.1, ridge(p.0) + 0.215)).collect();
    b.lump("dolly tyres ~", spots.iter().fold(Mesh::default(), |m, p| m.with(&rubber.clone().moved(*p))), Finish::Rubber, 18.0, "dolly ~");
    b.lump("dolly wheels ~", spots.iter().fold(Mesh::default(), |m, p| m.with(&hub.clone().moved(*p))).with(&rod(spots[0] - Vec3::X * 0.09, spots[1] - Vec3::X * 0.09, 0.022)).with(&boxed(c(5.14, 0.86, ridge(5.14) + 0.045), [0.030, 0.045, 0.230], 0.006)), Finish::White, 22.0, "dolly ~");
    let _ = plate;

    // hoop behind the cab with the lamps that warn
    b.stage = 9;
    let x = 2.960;
    b.rides("pylon", elbow(&[c(x, 1.060, 1.230), c(x, 1.020, 1.900), c(x, 0.92, 2.120), c(x, -0.92, 2.120), c(x, -1.020, 1.900), c(x, -1.060, 1.230)], 0.034, 0.12).with(&rod(c(x, -0.98, 1.98), c(x, 0.98, 1.98), 0.018)), Finish::Second, 38.0, "body side ~");
    b.rides("light bar", boxed(c(x, 0.0, 2.185), [0.640, 0.018, 0.120], 0.008).with(&boxed(c(x, 0.0, 2.235), [0.070, 0.045, 0.110], 0.010)), Finish::Black, 9.0, "body side ~");
    b.rides("light bar lenses", boxed(c(x, 0.370, 2.240), [0.275, 0.044, 0.115], 0.030).with(&boxed(c(x, -0.370, 2.240), [0.275, 0.044, 0.115], 0.030)), Finish::AmberLens, 3.0, "body side ~");
    let mut spin = Mesh::default();
    for y in [0.52f32, 0.24, -0.24, -0.52] {
        spin.add(&turned(c(x, y, 2.205), Vec3::Y, &[[0.0, 0.030], [0.065, 0.045], [0.066, 0.0]], 28));
    }
    b.rides("light bar mirrors", spin, Finish::Mirror, 1.0, "body side ~");
    {
        let (p, d) = (c(x + 0.06, 0.80, 2.030), Vec3::new(0.0, -0.45, -0.9).normalize());
        b.rides("work lamp ~", turned(p, d, &[[0.0, 0.0], [0.0, 0.050], [0.04, 0.076], [0.06, 0.080], [0.06, 0.072]], 36), Finish::Black, 1.2, "body side ~");
        b.rides("work lamp glass ~", turned(p + d * 0.052, d, &[[0.0, 0.074], [0.010, 0.05], [0.013, 0.0]], 36), Finish::LampGlass, 0.3, "body side ~");
    }
    let mut levers = boxed(c(5.960, 1.200, 1.000), [0.020, 0.040, 0.110], 0.006);
    for i in 0..5 {
        let p = c(5.880 + 0.040 * i as f32, 1.212, 1.030);
        levers.add(&rod(p, p + Vec3::new(0.035, 0.075, 0.0), 0.0045)).add(&crate::kit::blob(Vec3::splat(0.011)).moved(p + Vec3::new(0.036, 0.080, 0.0)));
    }
    b.rides("control levers ~", levers, Finish::Black, 5.0, "body side ~");
    b.rides("broom", rod(c(3.10, -0.600, DECK + 0.03), c(4.40, -0.600, DECK + 0.03), 0.013).with(&boxed(c(4.46, -0.600, DECK + 0.05), [0.050, 0.040, 0.040], 0.01)), Finish::Wood, 1.2, "deck");
    b.rides("traffic cones", (0..3).fold(Mesh::default(), |g, i| g.with(&turned(c(3.42, 0.480, DECK + 0.010 + 0.045 * i as f32), Vec3::Y, &[[0.0, 0.0], [0.0, 0.150], [0.014, 0.150], [0.016, 0.105], [0.34, 0.026], [0.35, 0.0]], 36))), Finish::AmberLens, 4.0, "deck");
    let _ = beacon;
}

fn joints(b: &mut Bench) {
    for i in 1..=7 {
        b.weld(&format!("crossmember {i}"), "frame rail ~", 0.09, 0.045, 24.0);
    }
    for i in 1..=BEARERS.len() {
        b.weld(&format!("deck bearer {i}"), "deck", 0.05, 0.06, 14.0);
        b.weld(&format!("deck bearer {i}"), "frame rail ~", 0.10, 0.045, 26.0);
    }
    for (x, y, reach, kn) in [
        ("body side ~", "deck", 0.04, 12.0), ("body side ~", "body front ~", 0.04, 9.0), ("body side ~", "body tail ~", 0.04, 9.0), ("deck", "body tail ~", 0.05, 9.0), ("deck", "body front ~", 0.05, 9.0), ("rear wheel tub ~", "body side ~", 0.05, 8.0), ("rear wheel tub ~", "deck", 0.09, 8.0),
        ("locker 1 ~", "body side ~", 0.07, 7.0), ("locker 2 ~", "body side ~", 0.07, 7.0),
        ("cab floor", "rocker ~", 0.10, 9.0), ("cab floor", "cab shell", 0.09, 8.0), ("rocker ~", "cab shell", 0.09, 9.0), ("rocker ~", "front post ~", 0.10, 14.0), ("rocker ~", "rear hoop", 0.10, 14.0), ("front post ~", "cab shell", 0.08, 8.0), ("front post ~", "roof", 0.08, 7.0), ("front post ~", "rear hoop", 0.10, 12.0),
        ("rear hoop", "cab shell", 0.07, 8.0), ("rear hoop", "roof", 0.07, 7.0), ("back rail", "cab shell", 0.06, 7.0), ("back rail", "rear hoop", 0.24, 9.0), ("header", "cab shell", 0.06, 7.0), ("header", "front post ~", 0.12, 9.0), ("roof", "cab shell", 0.03, 8.0),
        ("dash", "cab shell", 0.09, 5.0), ("front wing ~", "nose panel", 0.05, 6.0), ("front wing ~", "cab shell", 0.045, 7.0), ("front wing ~", "wing apron ~", 0.14, 7.0), ("wing apron ~", "cab shell", 0.06, 9.0), ("wing apron ~", "wheel house ~", 0.10, 7.0), ("wing apron ~", "radiator support", 0.12, 9.0), ("nose panel", "radiator support", 0.16, 7.0), ("radiator support", "crossmember 1", 0.18, 14.0),
        ("hood frame", "hood", 0.05, 4.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.weld("windscreen", "cab shell", 0.035, 0.06, 1.8);
    b.weld("rear window", "cab shell", 0.035, 0.06, 1.6);
    b.weld("front door glass ~", "front door ~", 0.035, 0.06, 1.6);
    for z in [0.78, 1.18] {
        b.bolt("front door ~", "front post ~", c(1.250, 0.960, z), 22.0);
    }
    b.bolt("front door ~", "rear hoop", c(2.350, 0.960, 1.120), 15.0);
    b.bolt("hood", "cab shell", c(1.105, 0.700, 1.240), 10.0);
    b.bolt_once("hood", "radiator support", c(0.200, 0.0, 1.090), 8.0);
    for i in 0..2 {
        let [a, z] = LOCKERS[i];
        let x = if i == 0 { [a[0], z[0]] } else { [z[0], a[0]] };
        for h in [a[1] + 0.06, z[1] - 0.06] {
            b.bolt(&format!("locker door {} ~", i + 1), "body side ~", c(x[0], 1.178, h), 6.0);
        }
        b.bolt(&format!("locker door {} ~", i + 1), "body side ~", c(x[1], 1.178, 0.5 * (a[1] + z[1])), 4.0);
    }
    for x in [1.300, 1.900, 2.560] {
        b.bolt("cab floor", "frame rail ~", c(x, 0.430, 0.780), 140.0);
    }
    for d in [-0.025, 0.025] {
        b.bolt("bumper bracket ~", "front bumper", c(0.042, 0.400, 0.560 + d), 30.0);
        b.bolt("bumper bracket ~", "frame rail ~", c(0.330, 0.400, 0.560 + d), 45.0);
    }
    b.weld("push bars", "front bumper", 0.06, 0.04, 14.0);
    b.bolt("push bars", "bumper bracket ~", c(-0.020, 0.340, 0.500), 20.0);
    GANG.hang(b, "frame rail ~");
    b.bolt("engine block", "crossmember 2", c(1.200, 0.120, 0.640), 70.0);
    b.bolt("engine block", "frame rail ~", c(0.95, 0.150, 0.720), 80.0);
    b.bolt("gearbox", "crossmember 3", c(2.180, 0.050, 0.630), 50.0);
    b.bolt("radiator", "radiator support", c(0.360, 0.370, 0.900), 12.0);
    for x in [3.10, 3.60] {
        b.bolt_once("fuel tank", "frame rail right", c(x, -0.500, 0.640), 40.0);
    }
    b.bolt_once("batteries", "frame rail left", c(3.10, 0.530, 0.640), 22.0);
    b.bolt_once("batteries", "frame rail left", c(3.30, 0.530, 0.640), 22.0);
    b.bolt_once("oil tank", "frame rail left", c(3.60, 0.530, 0.640), 24.0);
    b.bolt_once("oil tank", "frame rail left", c(3.80, 0.530, 0.640), 24.0);
    b.bolt_once("silencer", "crossmember 3", c(2.560, -0.270, 0.520), 9.0);
    b.bolt_once("silencer", "crossmember 6", c(5.600, -0.560, 0.570), 7.0);
    b.bolt_once("steering box", "frame rail left", c(0.620, 0.440, 0.620), 26.0);
    b.bolt_once("battery", "wing apron left", c(0.50, 0.640, 0.860), 10.0);
    b.bolt_once("washer bottle", "wing apron right", c(0.50, -0.640, 0.830), 5.0);
    for x in [1.92, 2.24] {
        b.bolt("seat frame", "cab floor", c(x, 0.520, 0.880), 16.0);
    }
    b.bolt_once("steering column", "cab shell", c(1.200, 0.410, 0.940), 14.0);
    b.bolt_once("steering column", "dash", c(1.480, 0.410, 1.100), 12.0);
    for x in [3.90, 4.55] {
        b.bolt("boom mast", "deck", c(x, 0.300, DECK), 120.0);
    }
    b.bolt("boom mast", "deck bearer 3", c(4.35, 0.300, DECK), 120.0);
    b.bolt("boom", "boom mast", c(4.140, 0.235, 1.340), 150.0);
    b.bolt("boom rams", "deck", c(4.560, 0.170, DECK + 0.05), 90.0);
    b.bolt("lift post", "crossmember 7", c(6.060, 0.13, 0.680), 90.0);
    b.bolt("lift post", "deck", c(6.060, 0.13, 0.960), 60.0);
    b.bolt("lift arm", "lift post", c(6.180, 0.075, 0.620), 120.0);
    b.bolt("dolly wheels ~", "body side ~", c(5.00, 0.86, 1.190), 8.0);
    b.bolt("dolly wheels ~", "body side ~", c(5.30, 0.86, 1.170), 8.0);
}

/// The whole truck; `k` = 0 on the road, 1 with boom, rope and lift out and the lockers open.
pub(crate) fn build(k: f32) -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    chassis(&mut b);
    inside(&mut b);
    cab(&mut b);
    wrecker(&mut b, k);
    gear(&mut b, k);
    joints(&mut b);
    weigh(&mut b);
    b.done()
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    build(0.0)
}
