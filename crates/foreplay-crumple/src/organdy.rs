// SPDX-License-Identifier: MPL-2.0
//! Organdy: silver, from the year 1967, with two doors of glass from the roof to the sill, so that
//! all four silver seats stand in a shop window. A roof of glass too, honeycomb on the dash, a
//! straight six across the tail under black tiles laid like a roof.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::wedge::{Cage, Drape, Legs, Mill, alloy, dials, glaze, grp, half_shaft, helm, hot, mild, plastic, poly, radiator, settle, shell_seat, silencer, square};
use crate::works::{bead, beam};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_6, PI, TAU};

pub const CAR: Car = Car {
    name: "organdy",
    trim: Trim { paint: [0.560, 0.565, 0.560], second: [0.400, 0.010, 0.012], metal: 0.70, seats: [0.430, 0.430, 0.415], carpet: [0.110, 0.108, 0.104] },
    weighs: 1310.0,
    drives: Drives { low: true, top_speed: 62.0, to_sixty: 9.0, grip: 0.95, front_drive: 0.0, redline_rpm: 7000.0, drag_area: 0.56, spring: 34_000.0 },
    make,
};

const AXLE: f32 = 0.920;
const REAR: f32 = 3.540;
const TRACK: f32 = 1.424;
const TYRE: Tyre = Tyre { r: 0.3260, wide: 0.205, bead: 0.1900, hub: 0.317, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, pillars and edge of the roof, shoulder, rubbing strip, top of the bright sill, lower
/// edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.578, 0.0], [0.30, 0.0, 0.660, 0.0], [0.65, 0.0, 0.727, 0.0], [1.00, 0.0, 0.764, 0.0], [1.35, 0.0, 0.784, 1.0], [2.21, 0.0, 1.070, 0.0], [2.42, 0.0, 1.100, 0.0], [3.00, 0.0, 1.094, 0.0], [3.27, 0.0, 1.060, 0.0], [3.80, 0.0, 0.942, 0.0], [4.45, 0.0, 0.774, 0.0]],
        &[[0.0, 0.640, 0.572, 0.0], [0.30, 0.660, 0.653, 0.0], [0.65, 0.680, 0.722, 0.0], [1.00, 0.695, 0.752, 0.0], [1.39, 0.700, 0.762, 1.0], [2.24, 0.552, 1.050, 0.0], [2.45, 0.545, 1.074, 0.0], [3.00, 0.550, 1.068, 0.0], [3.27, 0.575, 1.034, 0.0], [3.80, 0.662, 0.920, 0.0], [4.45, 0.750, 0.760, 0.0]],
        &[[0.0, 0.752, 0.548, 0.0], [0.30, 0.785, 0.625, 0.0], [0.65, 0.800, 0.692, 0.0], [0.95, 0.806, 0.714, 0.0], [1.37, 0.812, 0.690, 0.0], [2.20, 0.820, 0.655, 0.0], [3.05, 0.826, 0.660, 0.0], [3.54, 0.828, 0.712, 0.0], [4.00, 0.818, 0.720, 0.0], [4.45, 0.790, 0.728, 0.0]],
        &[[0.0, 0.764, 0.500, 0.0], [0.30, 0.812, 0.530, 0.0], [0.65, 0.838, 0.553, 0.0], [1.37, 0.849, 0.586, 0.0], [2.50, 0.850, 0.592, 0.0], [3.60, 0.848, 0.602, 0.0], [4.45, 0.812, 0.612, 0.0]],
        &[[0.0, 0.742, 0.350, 0.0], [0.65, 0.828, 0.345, 0.0], [1.37, 0.842, 0.338, 0.0], [3.00, 0.842, 0.338, 0.0], [3.90, 0.832, 0.350, 0.0], [4.45, 0.795, 0.400, 0.0]],
        &[[0.0, 0.700, 0.250, 0.0], [0.65, 0.800, 0.230, 0.0], [1.35, 0.822, 0.197, 0.0], [3.00, 0.822, 0.197, 0.0], [3.90, 0.808, 0.240, 0.0], [4.45, 0.760, 0.300, 0.0]],
    ],
    round: &[0.0, 0.040, 0.035, 0.050, 0.010, 0.0],
    crown: &[0.012, 0.006, 0.004, 0.006, 0.0],
    cells: &[50, 36, 16, 26, 14],
    from: 0.0,
    to: 4.45,
    soft: 0.030,
    nose,
    tail,
    fade: [0.35, 0.30],
    brim: [0.012, 0.014],
};

fn nose(y: f32, z: f32) -> f32 {
    0.060 * (y / 0.76).powf(2.4) + 0.060 * ease(0.42, 0.25, z)
}
fn tail(y: f32, z: f32) -> f32 {
    0.030 * (y / 0.8).powi(2) + 0.070 * ease(0.58, 0.34, z)
}
fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(0.0, 4.45))
}
fn strip_z(x: f32) -> f32 {
    SKIN.line(3, x.clamp(0.0, 4.45)).y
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

const GAP: f32 = 0.0022;
const SILL: f32 = 0.337;

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    let s = SKIN.line(2, q.x.clamp(0.0, 4.45));
    if q.z < s.y - 0.02 || q.x > 1.5 { return 1.0; }
    (nose(q.y, q.z) + 0.030 - q.x).max(q.x - 1.318).max(q.y - s.x + 0.006)
}
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.70 { return 1.0; }
    (1.372 - q.x).max(q.x - 2.205).max(q.y - edge(q.x).x + 0.030)
}
fn roof_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 1.0 { return 1.0; }
    square(Vec2::new(q.x, q.y), [2.330, -0.330], [3.060, 0.330], 0.025)
}
/// The door hinges in the roof and takes everything with it down to the sill.
fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.30 { return 1.0; }
    let flank = poly(Vec2::new(q.x, q.z), &[[1.425, 0.606], [1.690, SILL + 0.004], [2.930, SILL + 0.004], [3.120, 0.610], [3.215, 1.30], [2.330, 1.30], [2.270, 1.034], [1.600, 0.733]], 0.012);
    flank.max(0.362 - q.y).max(if q.y < edge(q.x).x { 2.300 - q.x } else { -1.0 })
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.640, 0.632], [2.245, 0.998], [2.390, 1.040], [3.130, 1.030], [3.070, 0.632]], 0.014)
}
fn low_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.535, 0.560], [3.030, 0.560], [2.865, 0.385], [1.722, 0.385]], 0.012)
}
fn deck(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.70 || q.x < 3.0 { return 1.0; }
    (3.335 - q.x).max(q.x - 4.330).max(q.y - edge(q.x).x + 0.075)
}
fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    let one = |x: f32| {
        let d = Vec2::new(q.x - x, q.z - 0.322);
        if d.y > 0.0 { d.length() - 0.356 } else { d.x.abs() - 0.356 }
    };
    one(AXLE).min(one(REAR))
}
fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.35 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.742, 0.372], [0.742, 0.548], 0.002).max(q.x - 0.110)
}
fn rump(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.30 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.755, 0.470], [0.755, 0.708], 0.006).min(square(Vec2::new(q.y, q.z), [-0.540, 0.0], [0.540, 0.446], 0.006))
}
fn intake(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.245, 0.398], [0.255, 0.446], [0.480, 0.456], [0.500, 0.398]], 0.008)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0100, c);
    let seam = [1.395f32, 3.345];
    let cutq = |p: Vec3| seam.iter().all(|s| (r(p).x - s).abs() > 1e-4) && p.x.abs() > 1e-4;
    let whole = skin.drop(|p| hood(p).min(screen(p)).min(roof_glass(p)).min(door(p)).min(deck(p)).min(mouth(p)).min(rump(p)).min(intake(p)) - GAP).drop(arch);
    let upper = whole.keep(|p| SILL + 0.0015 - r(p).z);
    let lower = whole.keep(|p| r(p).z - SILL + 0.0015);
    b.stage = 3;
    b.sheet("front body", upper.keep(|p| r(p).x - seam[0]).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("middle body", upper.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 15.0, &mild);
    b.sheet("rear body", upper.keep(|p| seam[1] - r(p).x).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 25.0, &mild);
    b.sheet("sill panel ~", fold(lower.keep(|p| (0.92 - r(p).x).max(r(p).x - 3.54)).keep(|p| 0.5 - r(p).y), 0.002, 0.012), Finish::Alloy, 0.9, 5.0, &mild);
    b.sheet("front pan", fold(lower.keep(|p| r(p).x - 0.92), 0.002, 0.012).both(), Finish::Alloy, 0.9, 4.0, &mild);
    b.sheet("rear pan", fold(lower.keep(|p| 3.54 - r(p).x), 0.002, 0.012).both(), Finish::Alloy, 0.9, 4.0, &mild);
    // the black rubbing strip all round
    let run = |from: f32, to: f32| {
        let n = ((to - from) / 0.03) as usize;
        bead(&(0..=n).map(|k| { let x = from + (to - from) * k as f32 / n as f32; side(x, strip_z(x), 0.0010) }).collect::<Vec<_>>(), 0.0075, 0.0055, false)
    };
    b.rides("rubbing strip front ~", run(0.110, 0.660).with(&run(1.186, 1.410)), Finish::Rubber, 0.2, "front body");
    b.rides("rubbing strip rear ~", run(3.135, 3.275).with(&run(3.812, 4.385)), Finish::Rubber, 0.2, "rear body");
    b.stage = 5;
    glaze(b, "windscreen", skin.keep(screen).both(), "middle body", 6.0, 15.0, 0.011, &laminated());
    glaze(b, "roof glass", skin.keep(roof_glass).both(), "middle body", 5.0, 9.0, 0.009, &toughened());
    let pane = |s: f32, t: f32| c(3.240 + 0.055 * s, (2.0 * t - 1.0) * (0.560 - 0.03 * s), 0.735 + 0.285 * s);
    b.sheet("rear window", Mesh::grid(14, 40, pane), Finish::Pane, 4.0, 4.0, &toughened());
    b.stage = 6;
    let leaf = skin.keep(|p| door(p) + GAP).drop(|p| window(p).min(low_window(p)));
    b.sheet("door ~", fold(leaf, 0.002, 0.020), Finish::Paint, 1.0, 13.0, &alloy());
    glaze(b, "door glass ~", skin.keep(window), "door ~", 4.0, 9.0, 0.008, &toughened());
    glaze(b, "lower door glass ~", skin.keep(low_window), "door ~", 4.0, 4.0, 0.007, &toughened());
    for (n, f) in [("door glass trim ~", window as fn(Vec3) -> f32), ("lower door glass trim ~", low_window)] {
        b.rides(n, bead(&crate::works::rim_of(&skin.keep(|p| f(p) - 0.011), 260), 0.0035, 0.0035, true), Finish::Chrome, 0.3, "door ~");
    }
    b.rides("rubbing strip door ~", run(1.445, 3.100), Finish::Rubber, 0.2, "door ~");
    b.rides("door handle ~", boxed(side(2.330, 0.608, 0.004), [0.004, 0.008, 0.060], 0.003), Finish::Chrome, 0.3, "door ~");
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP).drop(|p| arch(p) - 0.004), 0.002, 0.016).both(), Finish::Paint, 1.1, 14.0, &alloy());
    b.sheet("hood frame", skin.keep(|p| hood(p) + 0.030).offset(-0.018).keep(|p| {
        let q = r(p);
        (-(hood(p) + 0.105)).min((q.y - 0.50 * ((q.x - 0.68) / 0.55).abs()).abs() - 0.030)
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 4.0, &alloy());
    b.rides("hood vent ~", (0..4).fold(Mesh::default(), |m, i| m.with(&bead(&[0.24f32, 0.37, 0.50].map(|y| top(1.215 + 0.018 * i as f32, y, 0.0005)), 0.0035, 0.002, false))), Finish::Black, 0.1, "hood");
    tiles(b, &skin);
    let on = |x: f32, y: f32| top(x, y, 0.010);
    for (n, y, q) in [("wiper left", 0.330f32, 0.06f32), ("wiper right", -0.160, -0.43)] {
        b.rides(n, rod(top(1.345, y, 0.006), on(1.560, y - 0.200), 0.0045).with(&Mesh::tube(&path(&[on(1.440, q - 0.24 + 0.24), on(1.560, y - 0.200), on(1.690, y - 0.150)], 0.02), 0.0042, 8)).with(&blob(Vec3::new(0.016, 0.012, 0.016)).moved(top(1.345, y, 0.006))), Finish::Black, 0.5, "middle body");
    }
    b.rides("mirror", boxed(c(2.150, 0.0, 0.975), [0.105, 0.030, 0.014], 0.012).with(&rod(c(2.160, 0.0, 0.990), c(2.245, 0.0, 1.055), 0.007)), Finish::Black, 0.4, "middle body");
    b.rides("mirror glass", boxed(c(2.165, 0.0, 0.975), [0.096, 0.024, 0.0012], 0.001), Finish::Mirror, 0.1, "middle body");
    ends(b, &skin);
}

/// Black tiles in staggered rows: each lies on two of the row behind it with a hole between.
fn tiles(b: &mut Bench, skin: &Mesh) {
    let plate = skin.keep(|p| deck(p) + GAP);
    let frame = plate.clone().keep(|p| -(deck(p) + 0.028)).hem(0.003, 0.012, |p| p.x.abs() > 1e-4).both();
    let mut m = frame;
    let (long, wide) = (0.178f32, 0.232f32);
    for i in 0..6 {
        let x = 3.375 + long * 0.5 + 0.158 * i as f32;
        for j in -4..=4 {
            if (i + j) % 2 != 0 { continue; }
            let room = edge(x).x - 0.095;
            let (a, z) = (((j as f32 - 0.5) * wide).max(-room), ((j as f32 + 0.5) * wide).min(room));
            if z - a < 0.05 { continue; }
            // a shallow box, open at its rear end
            let mid = 0.5 * (a + z);
            let half = 0.5 * (z - a) - 0.0015;
            let (p, q) = (top(x - long * 0.5, mid, 0.002), top(x + long * 0.5, mid, 0.030));
            let d = q - p;
            let turn = Quat::from_rotation_arc(-Vec3::Z, d.normalize());
            let len = 0.5 * d.length();
            m.add(&Mesh::block(Vec3::new(half, 0.0016, len), 0.0012).turned(turn).moved((p + q) * 0.5));
            for s in [-1.0f32, 1.0] {
                m.add(&Mesh::block(Vec3::new(0.0014, 0.0150, len), 0.0010).turned(turn).moved((p + q) * 0.5 + Vec3::new(s * half, -0.0145, 0.0)));
            }
        }
    }
    for y in [-0.348f32, -0.116, 0.116, 0.348] {
        m.add(&beam(&[top(3.350, y, -0.034), top(3.80, y, -0.034), top(4.320, y, -0.034)], 0.004, 0.010));
    }
    b.caged("engine lid", m, plate.both(), Finish::Black, 1.4, 12.0, &alloy());
}

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    // a black mouth across the nose with six square lamps in it
    let lips = |lo: f32, hi: f32, back: f32| Mesh::grid(160, 14, |s, t| face((2.0 * s - 1.0) * 0.735, lo + (hi - lo) * t, -back));
    let mut box_ = lips(0.374, 0.546, 0.085);
    for (z, flip) in [(0.374f32, false), (0.546, true)] {
        let w = Mesh::grid(160, 6, |s, t| face((2.0 * s - 1.0) * 0.735, z, -0.085 * t));
        box_.add(&if flip { w } else { w.flipped() });
    }
    b.sheet("headlamp panel", box_, Finish::Black, 2.0, 3.4, &plastic());
    let (mut bowls, mut glass, mut rims) = (Mesh::default(), Mesh::default(), Mesh::default());
    for y in [0.130f32, 0.300, 0.550] {
        let put = |u: f32, v: f32, back: f32| face(y + 0.066 * u, 0.4960 + 0.036 * v, -0.016 - back) ;
        let ring = |a: f32, t: f32| { let (s, k) = (t * TAU).sin_cos(); let e = (s.abs().powi(6) + k.abs().powi(6)).powf(-1.0 / 6.0); (a * k * e, a * s * e) };
        bowls.add(&Mesh::grid(18, 60, |a, t| { let (u, v) = ring(a, t); put(u, v, 0.006 + 0.044 * (1.0 - a * a)) })).add(&blob(Vec3::new(0.010, 0.010, 0.018)).moved(put(0.0, 0.0, 0.034)));
        glass.add(&Mesh::grid(8, 60, |a, t| { let (u, v) = ring(a, t); put(u, v, 0.0007 * (u * 42.0).sin()) }));
        rims.add(&bead(&(0..60).map(|i| { let (u, v) = ring(1.03, i as f32 / 60.0); put(u, v, 0.0) }).collect::<Vec<_>>(), 0.0032, 0.0040, true));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.9, "headlamp panel");
    b.rides("headlamp ~", glass, Finish::LampGlass, 0.8, "headlamp panel");
    b.rides("headlamp rim ~", rims, Finish::Chrome, 0.3, "headlamp panel");
    let corner = |lo: f32, hi: f32| Mesh::grid(20, 14, |s, t| { let y = 0.655 + 0.078 * s; face(y, lo + (hi - lo) * t, -0.006 + 0.0008 * (y * 600.0).sin()) });
    b.rides("front turn lamp ~", corner(0.452, 0.538), Finish::Red, 0.2, "headlamp panel");
    b.rides("front marker ~", corner(0.436, 0.450), Finish::Amber, 0.1, "headlamp panel");
    // the ribbed bumpers: a black block cut across by grooves
    let ribbed = |put: &dyn Fn(f32, f32, f32) -> Vec3, wide: f32, lo: f32, hi: f32, n: f32| {
        Mesh::grid(900, 22, |s, t| {
            let y = (2.0 * s - 1.0) * wide;
            let a = t * PI;
            let groove = (((s * n).fract() * 2.0 - 1.0).abs() * 6.0 - 4.6).clamp(0.0, 1.0);
            let ends = (1.0 - (2.0 * s - 1.0).abs().powi(40)).max(0.0).sqrt();
            let e = a.sin().abs().powf(0.35) * ends;
            put(y, 0.5 * (lo + hi) - 0.5 * (hi - lo) * a.cos().signum() * a.cos().abs().powf(0.45), -0.030 + (0.072 - 0.022 * groove) * e)
        })
    };
    b.sheet("front bumper", ribbed(&|y, z, o| face(y, z, o), 0.742, 0.362, 0.434, 52.0), Finish::Rubber, 5.0, 6.0, &plastic());
    b.sheet("front bumper bar", beam(&[c(0.180, -0.60, 0.398), c(0.125, -0.32, 0.398), c(0.112, 0.0, 0.398), c(0.125, 0.32, 0.398), c(0.180, 0.60, 0.398)], 0.016, 0.022), Finish::Under, 2.0, 5.0, &hot());
    b.rides("front intake ~", skin.keep(|p| intake(p) - 0.003).offset(-0.030), Finish::Black, 0.3, "front body");
    b.rides("front intake bars ~", (0..4).fold(Mesh::default(), |m, i| m.with(&bead(&[0.262f32, 0.37, 0.488].map(|x| side(x, 0.409 + 0.0105 * i as f32, -0.010)), 0.0022, 0.004, false))), Finish::Black, 0.1, "front body");
    // tail: lamps outside, a dark plate between, ribs below, and the silencer with its fins
    let back = |y: f32, z: f32, d: f32| stern(y, z, -d);
    let mut plate = Mesh::grid(140, 16, |s, t| back((2.0 * s - 1.0) * 0.752, 0.472 + 0.234 * t, 0.030)).flipped();
    for (z, flip) in [(0.472f32, true), (0.706, false)] {
        let w = Mesh::grid(140, 5, |s, t| back((2.0 * s - 1.0) * 0.752, z, 0.030 * t));
        plate.add(&if flip { w.flipped() } else { w });
    }
    b.sheet("tail panel", plate, Finish::Black, 2.0, 3.0, &plastic());
    let lens = |lo: f32, hi: f32, z0: f32, z1: f32| Mesh::grid(((hi - lo) * 900.0) as usize, 16, |s, t| { let y = lo + (hi - lo) * s; back(y, z0 + (z1 - z0) * t, 0.006 - 0.0008 * (y * 560.0).sin() * ease(0.0, 0.06, t.min(1.0 - t))) }).flipped();
    b.rides("tail lamp ~", lens(0.440, 0.742, 0.622, 0.694), Finish::Red, 0.5, "tail panel");
    b.rides("rear turn lamp ~", lens(0.600, 0.742, 0.592, 0.619), Finish::Amber, 0.2, "tail panel");
    b.rides("reversing lamp ~", lens(0.440, 0.597, 0.592, 0.619), Finish::White, 0.2, "tail panel");
    b.rides("tail plate", Mesh::grid(20, 10, |s, t| back(-0.24 + 0.48 * s, 0.595 + 0.098 * t, 0.018)).flipped(), Finish::Steel, 0.6, "tail panel");
    b.sheet("rear bumper", ribbed(&|y, z, o| stern(y, z, o), 0.765, 0.484, 0.578, 52.0).flipped(), Finish::Rubber, 5.0, 7.0, &plastic());
    b.sheet("rear bumper bar", beam(&[c(4.340, -0.60, 0.530), c(4.375, -0.32, 0.530), c(4.380, 0.0, 0.530), c(4.375, 0.32, 0.530), c(4.340, 0.60, 0.530)], 0.016, 0.022), Finish::Under, 2.0, 5.0, &hot());
}

/// Cast, with a ring of long slots inside a ring of short ones, and a nut with three ears.
pub(crate) fn wheel() -> (Mesh, Mesh) {
    let (k, h) = (TYRE.bead, 0.095);
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let mut rim = Mesh::lathe(&v(&[[h - 0.014, k - 0.018], [h - 0.003, k - 0.010], [h, k], [h + 0.002, k + 0.012], [h - 0.006, k + 0.014], [h - 0.015, k + 0.002], [h - 0.05, k - 0.004], [0.0, k - 0.022], [-h + 0.03, k - 0.006], [-h, k + 0.010], [-h + 0.002, k - 0.004], [-h + 0.04, k - 0.028], [h - 0.060, k - 0.030], [h - 0.036, k - 0.026], [h - 0.014, k - 0.018]]), 140);
    let deep = h - 0.024;
    let face = Curve::new(&[[deep - 0.016, k - 0.024], [deep - 0.004, k - 0.034], [deep, k - 0.052], [deep - 0.006, 0.100], [deep - 0.004, 0.066], [deep + 0.004, 0.054], [deep + 0.006, 0.0005]]);
    let disc = Mesh::grid(90, 420, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let (a, q) = (p.z.atan2(p.y), p.y.hypot(p.z));
        let cell = |n: f32, off: f32| ((a / (TAU / n) + off).rem_euclid(1.0) - 0.5) * TAU / n * q;
        let long = square(Vec2::new(cell(6.0, 0.0), q), [-0.036, 0.074], [0.036, 0.096], 0.008);
        let short = square(Vec2::new(cell(6.0, 0.5), q), [-0.050, 0.112], [0.050, k - 0.044], 0.010);
        long.min(short)
    }).hem(0.004, 0.018, |p| (0.06..k - 0.026).contains(&p.y.hypot(p.z)));
    rim.add(&disc);
    let mut nut = turned(Vec3::X * (deep + 0.004), Vec3::X, &[[0.0, 0.034], [0.012, 0.032], [0.026, 0.022], [0.030, 0.0]], 40);
    for i in 0..3 {
        let (s, c) = (TAU * i as f32 / 3.0).sin_cos();
        let d = Vec3::new(0.0, c, s);
        nut.add(&Mesh::sweep(&[Vec3::X * (deep + 0.018) + d * 0.015, Vec3::X * (deep + 0.020) + d * 0.040, Vec3::X * (deep + 0.016) + d * 0.064], &crate::kit::ellipse(0.013, 0.006, 16), true, false, |_| Vec3::X, |t| 1.0 - 0.35 * t));
    }
    (rim, nut)
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.215, tail: 4.260,
    high: [0.545, 0.620, 0.680, 0.650], low: [0.350, 0.265, 0.300, 0.420], rail: [0.415, 0.480],
    scuttle: 1.420, wall: 3.170, scuttle_top: [1.370, 0.690, 0.690], wall_top: [3.235, 0.640, 0.700],
    sill: [0.780, 0.262, 0.052], floor: 0.212, tub: [0.352, 0.352], hub: [0.324, 0.324], mass: 150.0,
};

fn legs(w: &(Mesh, Mesh)) -> [Legs<'_>; 2] {
    let one = |axle, x: f32, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track: TRACK, tyre: TYRE, inner, arms, top, gas: false, wheel: &w.0, nuts: &w.1, rim: Finish::Silver, cap: Finish::Silver };
    [one("front", AXLE, 0.440, [0.460, 0.250], 0.640), one("rear", REAR, 0.500, [0.475, 0.285], 0.690)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    let along = |x: f32, down: f32| { let y = edge(x).x - 0.012; [x, y, SKIN.top(x, y) - down] };
    tube(b, "screen post ~", &[[1.425, 0.690, 0.700], along(1.56, 0.034), along(1.90, 0.034), along(2.24, 0.038)], 0.011, 0.013, 3.6);
    tube(b, "roof bow", &[[2.262, -0.525, 1.018], [2.262, -0.30, 1.040], [2.262, 0.0, 1.046], [2.262, 0.30, 1.040], [2.262, 0.525, 1.018]], 0.022, 0.011, 2.6);
    tube(b, "roof rail ~", &[[2.275, 0.346, 1.040], [2.70, 0.346, 1.060], [3.150, 0.346, 1.040]], 0.011, 0.012, 1.8);
    tube(b, "roof bow rear", &[[3.170, -0.545, 1.004], [3.165, -0.30, 1.034], [3.160, 0.0, 1.038], [3.165, 0.30, 1.034], [3.170, 0.545, 1.004]], 0.022, 0.011, 2.6);
    tube(b, "rear pillar ~", &[[3.190, 0.545, 1.000], [3.215, 0.640, 0.870], [3.215, 0.760, 0.680], [3.190, 0.785, 0.500], [3.170, 0.785, 0.310]], 0.028, 0.014, 5.0);
    tube(b, "deck rail ~", &[[3.230, 0.560, 0.980], [3.45, 0.590, 0.950], [3.80, 0.640, 0.872], [4.280, 0.700, 0.750]], 0.012, 0.013, 2.4);
    b.sheet("front bumper arm ~", beam(&[c(0.125, 0.330, 0.398), c(0.235, 0.385, 0.390)], 0.014, 0.022), Finish::Under, 1.8, 0.8, &steel);
    b.sheet("rear bumper arm ~", beam(&[c(4.250, 0.450, 0.530), c(4.370, 0.440, 0.530)], 0.014, 0.022), Finish::Under, 1.8, 0.8, &steel);
    let w = wheel();
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(1.100, -0.34, 0.330), c(1.100, 0.34, 0.330), 0.019).with(&rod(c(1.100, 0.34, 0.330), c(1.035, 0.630, 0.315), 0.007)).with(&rod(c(1.100, -0.34, 0.330), c(1.035, -0.630, 0.315), 0.007)), Finish::Alloy, 7.0, "steering rack");
    mill(b);
    silencer(b, c(4.285, 0.0, 0.385), 0.440, [0.055, 0.055], &[(-0.360, 0.024), (0.360, 0.024)], c(4.400, 0.0, 0.345));
    let mut fins = Mesh::default();
    for i in 0..25 {
        fins.add(&boxed(c(4.285, -0.336 + 0.028 * i as f32, 0.385), [0.0016, 0.068, 0.068], 0.001));
    }
    b.lump("silencer fins", fins, Finish::Alloy, 3.0, "exhaust");
}

/// All that drives and stops it: engine, gearbox, shafts, radiator, tanks, spare wheel, exhaust pipe.
pub(crate) fn mill(b: &mut Bench) {
    // half of a twelve, lying across behind the rear wheels
    b.stage = 4;
    Mill { place: c(3.930, 0.045, 0.440), turn: Quat::IDENTITY, row: 6, pitch: 0.094, lean: &[FRAC_PI_6], tall: 0.185, trumpets: true, covers: Finish::Black, mass: 160.0 }.build(b);
    let mut case = boxed(c(3.640, -0.030, 0.330), [0.300, 0.110, 0.120], 0.03);
    for i in 0..9 {
        case.add(&boxed(c(3.640, -0.270 + 0.060 * i as f32, 0.330), [0.004, 0.120, 0.130], 0.003));
    }
    b.lump("gearbox", case, Finish::Alloy, 52.0, "engine");
    b.inner("drive shaft ~", half_shaft(c(REAR + 0.03, 0.300, 0.330), c(REAR, 0.560, 0.317)), Finish::Black, 6.0, "engine");
    let (fins, slab) = radiator(c(3.440, 0.0, 0.660), 0.380, 0.130, -0.35);
    b.caged("radiator", fins, slab, Finish::Black, 1.2, 11.0, &alloy());
    b.rides("radiator fan ~", turned(c(3.492, 0.185, 0.660), Vec3::new(0.0, 0.34, -0.94), &[[0.0, 0.112], [0.03, 0.112], [0.03, 0.104], [0.004, 0.104], [0.004, 0.030], [0.04, 0.030], [0.04, 0.0]], 48), Finish::Black, 1.6, "radiator");
    b.inner("coolant hoses", Mesh::tube(&path(&[c(3.49, 0.34, 0.750), c(3.66, 0.40, 0.740), c(3.80, 0.37, 0.600)], 0.012), 0.018, 14).with(&Mesh::tube(&path(&[c(3.42, 0.34, 0.560), c(3.56, 0.41, 0.500), c(3.80, 0.40, 0.440)], 0.012), 0.018, 14)), Finish::Rubber, 2.0, "engine");
    b.lump("oil tank", turned(c(4.050, 0.590, 0.440), Vec3::Y, &[[0.0, 0.0], [0.0, 0.070], [0.200, 0.070], [0.215, 0.050], [0.218, 0.025], [0.236, 0.025], [0.238, 0.0]], 44), Finish::Alloy, 14.0, "oil tank");
    b.lump("fuel tank", boxed(c(0.560, 0.0, 0.450), [0.340, 0.085, 0.170], 0.04), Finish::Black, 60.0, "fuel tank");
    b.lump("spare wheel", { let w = wheel().0; TYRE.mesh().with(&w).turned(Quat::from_rotation_z(PI / 2.0)).map(|p| p * Vec3::new(0.94, 0.80, 0.94)).moved(c(1.060, 0.0, 0.590)) }, Finish::Tyre, 12.0, "spare wheel");
    b.lump("battery", boxed(c(4.060, -0.580, 0.500), [0.080, 0.085, 0.110], 0.008), Finish::Black, 15.0, "battery");
    b.lump("brake cylinder", rod(c(1.260, 0.360, 0.590), c(1.370, 0.360, 0.590), 0.022).with(&turned(c(1.300, 0.360, 0.610), Vec3::Y, &[[0.0, 0.0], [0.0, 0.024], [0.05, 0.026], [0.056, 0.0]], 28)), Finish::Black, 2.5, "brake cylinder");
    b.lump("exhaust pipe", Mesh::tube(&path(&[c(3.80, -0.23, 0.300), c(3.90, -0.26, 0.235), c(4.12, -0.26, 0.250), c(4.230, -0.24, 0.340)], 0.015), 0.027, 16), Finish::Steel, 3.5, "exhaust");
}

/// A six-sided loop round `o`, flat side up, in the plane of `a` and `u`.
pub(crate) fn comb(o: Vec3, a: Vec3, u: Vec3, q: f32) -> Vec<Vec3> {
    (0..6).map(|i| { let (s, c) = (TAU * (i as f32 + 0.5) / 6.0).sin_cos(); o + a * q * c + u * q * s }).collect()
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    // silver hide in three broad facets, a seam between them
    let facets = |s: f32, q: f32| {
        let seam = |d: f32| ease(0.0, 0.022, d.abs());
        let hex = (q.abs() * 0.80 + (2.0 * ((s * 2.0).fract()) - 1.0).abs() * 0.42) - 0.62;
        0.024 * seam(hex) - 0.014 * ease(0.03, -0.10, hex) * ease(0.80, 0.55, q.abs()) * ease(0.97, 0.88, s) + 0.038 * ease(0.70, 0.97, q.abs()) * ease(0.03, 0.2, s) * ease(0.86, 0.72, s)
    };
    let spine = [[1.790, 0.255], [1.815, 0.365], [1.930, 0.392], [2.120, 0.352], [2.235, 0.338], [2.300, 0.395], [2.370, 0.580], [2.440, 0.750], [2.485, 0.870], [2.506, 0.880]];
    let taper = |s: f32| 0.252 - 0.090 * ease(0.74, 1.0, s);
    let (pad, shell) = shell_seat(&spine, taper, facets, |a, w, z| c(a, 0.365 + w, z));
    b.lump("front seat ~", pad.with(&shell), Finish::Leather, 14.0, "front seat ~");
    let rear = spine.map(|[x, z]| [2.560 + (x - 1.790) * 0.82, 0.255 + (z - 0.255) * 0.90]);
    let (pad, shell) = shell_seat(&rear, taper, facets, |a, w, z| c(a, 0.345 + w, z));
    b.lump("rear seat ~", pad.with(&shell), Finish::Leather, 11.0, "rear seat ~");
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(80, 60, |s, t| { let (x, y) = (1.440 + 1.710 * s, -0.745 + 1.49 * t); c(x, y, 0.245 + hump(y)) }), Finish::Carpet, 8.0, "floor");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let z = 0.245 + 0.082 * t; c(1.450 + 1.690 * s, 0.735 + 0.085 * ease(0.300, 0.322, z), z) }), Finish::Alloy, 1.6, "floor");
    b.rides("footwell", Mesh::grid(20, 40, |s, t| c(1.450 - 0.040 * s, -0.735 + 1.47 * t, 0.245 + 0.400 * s)), Finish::Carpet, 1.6, "front bulkhead");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(3.150 + 0.060 * s, (2.0 * t - 1.0) * (0.74 - 0.12 * s), 0.330 + 0.400 * s)), Finish::Leather, 2.0, 2.6, &grp());
    let shelf = Curve::new(&[[1.430, 0.725], [1.520, 0.742], [1.640, 0.742], [1.720, 0.725], [1.745, 0.690], [1.720, 0.660], [1.660, 0.640]]);
    b.sheet("dash", Mesh::grid(50, 120, |s, t| { let [x, z] = shelf.at(shelf.len() * s); let y = 2.0 * t - 1.0; c(x, y * (0.640 + 0.050 * ease(1.43, 1.60, x)), z - 0.035 * y * y) }), Finish::Black, 3.0, 7.0, &grp());
    // honeycomb hangs under it from door to door, and runs down between the seats
    let (a, u) = (Vec3::X, Vec3::new(0.0, 0.94, 0.34));
    let q = 0.0335f32;
    let mut cells = Mesh::default();
    let mut fills = Mesh::default();
    let mut spots = vec![];
    for j in 0..3 {
        for i in -9..=9 {
            let y = (i as f32 + 0.5 * (j % 2) as f32) * q * 1.80;
            if y.abs() > 0.620 { continue; }
            let o = c(1.700, y, 0.628) - u * (j as f32 * q * 1.56);
            cells.add(&bead(&comb(o, a, u, q * 0.95), 0.0030, 0.0085, true));
            let driver = (0.22..0.50).contains(&y);
            if driver && j < 2 {
                spots.push((o, q * 0.74));
            } else if (i + 2 * j) % 5 == 0 {
                fills.add(&Mesh::plate(&comb(o + Vec3::Z * 0.004, a, u, q * 0.90)));
            }
        }
    }
    b.rides("dash comb back", Mesh::grid(8, 60, |s, t| c(1.690 - 0.045 * s, -0.655 + 1.31 * t, 0.664 - 0.150 * s)), Finish::Black, 1.4, "dash");
    b.rides("dash comb", cells, Finish::Silver, 2.0, "dash");
    b.rides("dash comb lights", fills, Finish::Red, 0.3, "dash");
    let (bright, faces) = dials(&spots, a.cross(u) * if a.cross(u).z < 0.0 { 1.0 } else { -1.0 });
    b.rides("dial rims", bright, Finish::White, 0.2, "dash");
    b.rides("dials", faces, Finish::Dial, 0.3, "dash");
    let mut console = Mesh::default();
    let mut buttons = Mesh::default();
    for i in 0..9 {
        for j in 0..2 {
            let o = c(1.790 + 0.0530 * i as f32, (j as f32 - 0.5) * 0.061 + if i % 2 == 0 { 0.0 } else { 0.0305 } - 0.015, 0.398);
            console.add(&bead(&comb(o, Vec3::Z, Vec3::X, 0.0325), 0.0030, 0.010, true));
            if (i + j) % 3 == 1 {
                buttons.add(&turned(o - Vec3::Y * 0.010, Vec3::Y, &[[0.0, 0.016], [0.014, 0.015], [0.017, 0.0]], 24));
            }
        }
    }
    b.lump("console", boxed(c(2.000, 0.0, 0.372), [0.080, 0.018, 0.270], 0.012), Finish::Black, 3.0, "console");
    b.inner("console comb", console, Finish::Silver, 0.8, "console");
    b.inner("console buttons", buttons, Finish::Red, 0.2, "console");
    b.inner("gear lever", rod(c(1.930, 0.0, 0.390), c(1.900, 0.0, 0.520), 0.006).with(&blob(Vec3::splat(0.022)).moved(c(1.898, 0.0, 0.532))), Finish::Black, 0.6, "console");
    helm(b, c(1.900, 0.365, 0.655), Vec3::new(0.0, 0.36, -0.933), 0.185, 0.0135, &[(PI / 2.0, 0.040), (-PI / 2.0, 0.040), (0.0, 0.040)], 0.034, Finish::Black, Finish::Alloy, c(1.560, 0.365, 0.525), c(1.115, 0.250, 0.345));
    b.rides("pedals", [0.455f32, 0.365, 0.275].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.590, y, 0.380), [0.026, 0.036, 0.006], 0.004)).with(&rod(c(1.585, y, 0.380), c(1.430, y, 0.560), 0.006))), Finish::Alloy, 1.6, "front bulkhead");
    b.inner("belt buckle ~", boxed(c(2.240, 0.120, 0.420), [0.010, 0.040, 0.014], 0.005), Finish::Red, 0.2, "front seat ~");
    b.sheet("parcel shelf", Mesh::grid(12, 40, |s, t| c(3.180 + 0.110 * s, (2.0 * t - 1.0) * 0.600, 0.728)), Finish::Leather, 2.0, 1.6, &grp());
}

fn joints(b: &mut Bench) {
    for l in legs(&(Mesh::default(), Mesh::default())) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "middle body", 0.03, 7.0), ("rear body", "middle body", 0.03, 7.0), ("sill panel ~", "middle body", 0.03, 6.0), ("sill panel ~", "sill tube ~", 0.10, 7.0),
        ("front pan", "front body", 0.03, 5.0), ("rear pan", "rear body", 0.03, 5.0), ("front body", "front wheel tub ~", 0.10, 6.0), ("rear body", "rear wheel tub ~", 0.10, 6.0),
        ("front body", "hinge post ~", 0.18, 6.0), ("middle body", "screen post ~", 0.06, 6.0), ("middle body", "roof bow", 0.06, 7.0), ("middle body", "roof rail ~", 0.05, 6.0), ("middle body", "roof bow rear", 0.06, 7.0), ("middle body", "rear pillar ~", 0.09, 7.0), ("rear body", "deck rail ~", 0.06, 6.0), ("rear body", "rear pillar ~", 0.16, 6.0),
        ("screen post ~", "hinge post ~", 0.08, 26.0), ("screen post ~", "scuttle upper tube", 0.08, 24.0), ("screen post ~", "roof bow", 0.06, 26.0), ("roof rail ~", "roof bow", 0.06, 22.0), ("roof rail ~", "roof bow rear", 0.06, 22.0),
        ("rear pillar ~", "roof bow rear", 0.06, 28.0), ("rear pillar ~", "sill tube ~", 0.07, 32.0), ("rear pillar ~", "lock post ~", 0.18, 28.0), ("deck rail ~", "rear pillar ~", 0.07, 22.0), ("deck rail ~", "tail post ~", 0.27, 18.0),
        ("front bumper arm ~", "front post ~", 0.12, 18.0), ("rear bumper arm ~", "tail post ~", 0.06, 18.0), ("hood frame", "hood", 0.03, 2.5), ("bulkhead lining", "engine bulkhead", 0.14, 2.0), ("parcel shelf", "rear wall upper tube", 0.07, 2.0),
        ("rear window", "roof bow rear", 0.15, 2.5), ("rear window", "parcel shelf", 0.06, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen", "middle body", 0.045, 0.05, 2.5);
    b.weld("windscreen", "screen post ~", 0.07, 0.05, 2.5);
    b.weld("roof glass", "middle body", 0.04, 0.05, 2.5);
    b.weld("door glass ~", "door ~", 0.035, 0.05, 2.5);
    b.weld("lower door glass ~", "door ~", 0.035, 0.05, 2.0);
    b.weld("headlamp panel", "front body", 0.06, 0.08, 2.0);
    b.weld("headlamp panel", "front bumper bar", 0.09, 0.10, 2.0);
    b.weld("front bumper", "headlamp panel", 0.08, 0.08, 2.0);
    b.weld("tail panel", "rear body", 0.05, 0.08, 2.0);
    b.weld("rear bumper", "tail panel", 0.08, 0.08, 2.0);
    b.weld("rear bumper", "rear bumper bar", 0.12, 0.08, 2.0);
    b.weld("dash", "scuttle upper tube", 0.14, 0.14, 4.0);
    b.bolt("front bumper bar", "front bumper arm ~", c(0.128, 0.330, 0.398), 18.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.368, 0.430, 0.530), 18.0);
    b.bolt("hood frame", "front body", c(0.180, 0.640, 0.585), 10.0);
    b.bolt("hood frame", "scuttle upper tube", c(1.320, 0.450, 0.725), 12.0);
    b.bolt("door ~", "roof rail ~", c(2.420, 0.360, 1.075), 20.0);
    b.bolt("door ~", "roof rail ~", c(3.030, 0.360, 1.070), 20.0);
    b.bolt("door ~", "sill tube ~", c(2.330, 0.810, 0.335), 14.0);
    b.bolt("engine lid", "deck rail ~", c(3.420, 0.560, 0.960), 8.0);
    b.bolt("engine lid", "deck rail ~", c(4.200, 0.660, 0.780), 8.0);
    b.bolt("steering rack", "front lower tube ~", c(1.100, 0.34, 0.300), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(3.950, 0.38, 0.370), 70.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.640, 0.38, 0.320), 70.0);
    b.bolt("radiator", "rear upper tube ~", c(3.440, 0.420, 0.680), 8.0);
    b.bolt_once("oil tank", "rear upper tube left", c(4.050, 0.500, 0.650), 8.0);
    b.bolt_once("battery", "rear upper tube right", c(4.060, -0.520, 0.600), 8.0);
    b.bolt("fuel tank", "front lower tube ~", c(0.560, 0.360, 0.390), 16.0);
    b.bolt("spare wheel", "front upper tube ~", c(1.060, 0.340, 0.610), 9.0);
    b.bolt_once("brake cylinder", "front bulkhead", c(1.385, 0.360, 0.590), 4.0);
    b.bolt("silencer", "tail lower crossmember", c(4.260, 0.300, 0.410), 8.0);
    b.bolt("front seat ~", "floor", c(1.880, 0.365, 0.260), 10.0);
    b.bolt("front seat ~", "floor", c(2.260, 0.365, 0.250), 10.0);
    b.bolt("rear seat ~", "floor", c(2.640, 0.345, 0.260), 10.0);
    b.bolt("rear seat ~", "floor", c(2.920, 0.345, 0.250), 10.0);
    b.bolt("console", "floor", c(1.850, 0.050, 0.345), 5.0);
    b.bolt_once("steering column", "dash", c(1.600, 0.365, 0.600), 8.0);
    b.bolt_once("steering column", "front bulkhead", c(1.400, 0.330, 0.460), 6.0);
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
