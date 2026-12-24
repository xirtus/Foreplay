// SPDX-License-Identifier: MPL-2.0
//! Tulle: a white saucer from the year 1970, two shells laid lip to lip with a red line between
//! them. Screen, roof and side glass are one canopy that slides forward to let two people in
//! beside twelve cylinders' worth of trumpets under a black lid with twenty-four holes. The
//! wheels hide in pods; small windows show what turns inside.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::wedge::{Cage, Drape, Legs, Mill, alloy, dials, glaze, grp, half_shaft, helm, hot, mild, plastic, poly, radiator, settle, shell_seat, silencer, square};
use crate::works::{bead, beam};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_6, PI, TAU};

pub const CAR: Car = Car {
    name: "tulle",
    trim: Trim { paint: [0.740, 0.730, 0.700], second: [0.30, 0.008, 0.010], metal: 0.0, seats: [0.330, 0.012, 0.012], carpet: [0.020, 0.019, 0.019] },
    weighs: 900.0,
    drives: Drives { low: true, top_speed: 85.0, to_sixty: 3.4, grip: 1.12, front_drive: 0.0, redline_rpm: 8500.0, drag_area: 0.48, spring: 34_000.0 },
    make,
};

const AXLE: f32 = 1.055;
const REAR: f32 = 3.460;
const FRONT_TYRE: Tyre = Tyre { r: 0.3012, wide: 0.225, bead: 0.1950, hub: 0.293, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.3250, wide: 0.290, bead: 0.1950, hub: 0.316, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, edge of the roof, swell over the wheels, both sides of the lip, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.412, 0.0], [0.40, 0.0, 0.528, 0.0], [0.82, 0.0, 0.645, 0.0], [1.34, 0.0, 0.752, 0.0], [1.76, 0.0, 0.862, 0.0], [2.12, 0.0, 0.917, 0.0], [2.47, 0.0, 0.935, 0.0], [3.11, 0.0, 0.892, 0.0], [3.95, 0.0, 0.790, 0.0], [4.48, 0.0, 0.662, 0.0]],
        &[[0.0, 0.480, 0.409, 0.0], [0.40, 0.515, 0.522, 0.0], [0.82, 0.548, 0.632, 0.0], [1.34, 0.585, 0.730, 0.0], [1.90, 0.600, 0.862, 0.0], [2.47, 0.600, 0.908, 0.0], [3.11, 0.620, 0.874, 0.0], [3.95, 0.680, 0.776, 0.0], [4.48, 0.720, 0.655, 0.0]],
        &[[0.0, 0.585, 0.402, 0.0], [0.40, 0.735, 0.474, 0.0], [0.75, 0.806, 0.570, 0.0], [1.06, 0.836, 0.632, 0.0], [1.40, 0.832, 0.612, 0.0], [1.85, 0.832, 0.654, 0.0], [2.50, 0.852, 0.700, 0.0], [3.05, 0.892, 0.716, 0.0], [3.50, 0.930, 0.728, 0.0], [3.95, 0.890, 0.690, 0.0], [4.48, 0.800, 0.585, 0.0]],
        &[[0.0, 0.662, 0.398, 0.0], [0.25, 0.830, 0.408, 0.0], [0.60, 0.950, 0.420, 0.0], [1.05, 1.005, 0.434, 0.0], [1.80, 1.020, 0.446, 0.0], [3.40, 1.020, 0.470, 0.0], [4.00, 0.975, 0.490, 0.0], [4.48, 0.862, 0.508, 0.0]],
        &[[0.0, 0.662, 0.362, 0.0], [0.25, 0.830, 0.372, 0.0], [0.60, 0.950, 0.384, 0.0], [1.05, 1.005, 0.398, 0.0], [1.80, 1.020, 0.410, 0.0], [3.40, 1.020, 0.434, 0.0], [4.00, 0.975, 0.454, 0.0], [4.48, 0.862, 0.472, 0.0]],
        &[[0.0, 0.600, 0.312, 0.0], [0.40, 0.800, 0.264, 0.0], [0.70, 0.922, 0.198, 0.0], [0.86, 0.945, 0.166, 0.0], [1.28, 0.945, 0.164, 0.0], [1.60, 0.915, 0.196, 0.0], [2.95, 0.915, 0.204, 0.0], [3.20, 0.950, 0.196, 0.0], [3.74, 0.950, 0.196, 0.0], [4.05, 0.880, 0.262, 0.0], [4.48, 0.780, 0.362, 0.0]],
    ],
    round: &[0.0, 0.050, 0.070, 0.006, 0.006, 0.0],
    crown: &[0.004, 0.006, 0.006, 0.0, 0.010],
    cells: &[50, 30, 40, 4, 30],
    from: 0.0,
    to: 4.48,
    soft: 0.045,
    nose,
    tail,
    fade: [0.30, 0.25],
    brim: [0.012, 0.012],
};

fn nose(y: f32, z: f32) -> f32 {
    0.040 * (y / 0.66).powi(2) + 0.030 * ease(0.36, 0.31, z)
}
fn tail(y: f32, z: f32) -> f32 {
    0.035 * (y / 0.86).powi(2) + 0.012 * ease(0.46, 0.36, z)
}
fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(0.0, 4.48))
}
fn belt(x: f32) -> f32 {
    SKIN.line(3, x).y - 0.018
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

const GAP: f32 = 0.0020;

fn above(q: Vec3) -> bool {
    q.y < edge(q.x).x && q.z > 0.45
}
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.55 { return 1.0; }
    poly(Vec2::new(q.x, q.y), &[[1.050, -1.0], [1.050, 0.430], [1.135, 0.535], [1.300, 0.570], [1.840, 0.522], [1.905, 0.440], [1.915, -1.0]], 0.030)
}
fn flank_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.466, 0.888], [2.20, 0.876], [1.90, 0.830], [1.360, 0.694], [1.730, 0.500], [2.466, 0.520]], 0.012)
}
fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.522, 0.890], [3.110, 0.848], [2.930, 0.700], [2.730, 0.524], [2.522, 0.521]], 0.012)
}
/// The canopy: roof and side glass in one, down to the lip behind the front pods.
fn canopy(p: Vec3) -> f32 {
    let q = r(p);
    let long = (1.022 - q.x).max(q.x - 2.492);
    if above(q) { long } else { long.max(flank_glass(p) - 0.024) }
}
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if !above(q) { return 1.0; }
    (0.085 - q.x).max(q.x - 1.000).max(q.y - 0.455 - 0.055 * q.x)
}
fn lamp(p: Vec3) -> f32 {
    let q = r(p);
    if !above(q) { return 1.0; }
    square(Vec2::new(q.x, q.y), [0.205, 0.085], [0.385, 0.425], 0.006)
}
fn lid(p: Vec3) -> f32 {
    let q = r(p);
    if !above(q) { return 1.0; }
    square(Vec2::new(q.x, q.y), [2.660, -0.480], [3.440, 0.480], 0.030)
}
fn front_peep(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.68 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.900, 0.535], [0.955, 0.612], [1.175, 0.618], [1.245, 0.535]], 0.022)
}
fn rear_peep(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.68 { return 1.0; }
    let d = Vec2::new((q.x - 3.480) / 1.52, q.z - 0.545);
    (d.length() - 0.222).max(-d.y)
}
fn hollow(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.80 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.560, 0.10], [1.665, 0.300], [1.770, 0.362], [2.830, 0.376], [2.925, 0.320], [3.045, 0.10]], 0.020)
}
fn strip(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.20 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.612, 0.344], [0.612, 0.390], 0.003)
}
fn recess(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.30 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.815, 0.452], [0.815, 0.552], 0.004)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0100, c);
    let seam = [1.480f32, 2.505];
    let cutq = |p: Vec3| seam.iter().all(|s| (r(p).x - s).abs() > 1e-4) && p.x.abs() > 1e-4;
    let up = |p: Vec3| { let q = r(p); belt(q.x) + 0.0165 - q.z };
    let down = |p: Vec3| { let q = r(p); q.z - belt(q.x) + 0.0165 };
    let shell = skin.drop(|p| canopy(p).min(hood(p)).min(lid(p)).min(front_peep(p)).min(rear_peep(p)).min(quarter(p)).min(strip(p)).min(recess(p)).min(hollow(p)) - GAP);
    let upper = shell.keep(up);
    let lower = shell.keep(down);
    b.stage = 3;
    b.sheet("front body", upper.keep(|p| r(p).x - seam[0]).hem(0.003, 0.014, cutq).both(), Finish::Paint, 0.9, 15.0, &mild);
    b.sheet("flank ~", upper.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.003, 0.014, cutq), Finish::Paint, 0.9, 4.0, &mild);
    b.sheet("rear body", upper.keep(|p| seam[1] - r(p).x).hem(0.003, 0.014, cutq).both(), Finish::Paint, 0.9, 27.0, &mild);
    b.sheet("front pan", fold(lower.keep(|p| r(p).x - 2.30), 0.003, 0.014).both(), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("rear pan", fold(lower.keep(|p| 2.303 - r(p).x), 0.003, 0.014).both(), Finish::Paint, 0.9, 14.0, &mild);
    b.sheet("sill panel ~", skin.keep(|p| hollow(p) - 0.004).map(|p| { let d = -hollow(p); p - Vec3::X * 0.050 * ease(-0.004, 0.030, d) }), Finish::Black, 1.0, 5.0, &mild);
    // the red line in the lip
    let red = |z: f32, lo: f32, hi: f32, n: usize| -> Vec<Vec3> { (0..=n).map(|i| { let x = lo + (hi - lo) * i as f32 / n as f32; side(x, belt(x) + z, -0.0045) }).collect() };
    let band = |lo: f32, hi: f32, n: usize| { let (a, z) = (red(-0.0175, lo, hi, n), red(0.0175, lo, hi, n)); Mesh::grid(n, 4, |s, t| { let i = (s * n as f32).round() as usize; a[i].lerp(z[i], t) }) };
    b.rides("red line ~", band(0.035, 2.300, 220), Finish::Tape, 0.3, "front pan");
    b.rides("red line rear ~", band(2.300, 4.455, 200), Finish::Tape, 0.3, "rear pan");
    // windows over the wheels are open, with a dark inner skin
    b.rides("front peephole rim ~", bead(&crate::works::rim_of(&skin.keep(front_peep), 120), 0.003, 0.004, true), Finish::Black, 0.1, "front body");
    b.rides("rear peephole rim ~", bead(&crate::works::rim_of(&skin.keep(rear_peep), 160), 0.003, 0.004, true), Finish::Black, 0.1, "rear body");
    b.stage = 6;
    b.sheet("canopy", fold(skin.keep(|p| canopy(p) + GAP).drop(|p| screen(p).min(flank_glass(p))), 0.003, 0.016).both(), Finish::Paint, 1.0, 13.0, &mild);
    glaze(b, "windscreen", skin.keep(screen).both(), "canopy", 6.0, 18.0, 0.011, &laminated());
    glaze(b, "door glass ~", skin.keep(flank_glass), "canopy", 4.0, 6.0, 0.009, &toughened());
    b.sheet("rear quarter glass ~", fold(skin.keep(quarter), 0.002, 0.008), Finish::Black, 3.0, 2.6, &plastic());
    b.rides("canopy lining", Mesh::grid(20, 60, |s, t| { let x = 1.950 + 0.52 * s; let y = (2.0 * t - 1.0) * 0.545; c(x, y, SKIN.top(x, y.abs()) - 0.030) }), Finish::Lining, 1.4, "canopy");
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP).drop(|p| lamp(p) - 0.001), 0.003, 0.014).both(), Finish::Paint, 1.1, 8.0, &alloy());
    let slit: Vec<Vec3> = (0..=60).map(|i| { let x = 0.095 + 0.90 * i as f32 / 60.0; top(x, 0.455 + 0.055 * x, -0.0015) }).collect();
    b.rides("hood slit ~", bead(&slit, 0.0055, 0.002, false), Finish::Black, 0.1, "front body");
    // the black lid with its holes
    let punched = |p: Vec3| {
        let q = r(p);
        let mut d = 1.0f32;
        for i in 0..4 {
            for j in 0..3 {
                d = d.min(Vec2::new(q.x - 2.795 - 0.170 * i as f32, q.y - 0.115 - 0.128 * j as f32).length() - 0.0480);
            }
        }
        d
    };
    let plate = skin.keep(|p| lid(p) + GAP);
    let open = plate.clone().refine(0.007).drop(punched).hem(0.003, 0.010, |p| p.x.abs() > 1e-4).both();
    b.caged("engine lid", open, plate.both(), Finish::Black, 1.2, 6.5, &alloy());
    // one long wiper with two blades, two mirrors on stalks
    let on = |x: f32, y: f32| top(x, y, 0.010);
    let blade = |x: f32| Mesh::tube(&path(&[on(x, -0.42), on(x + 0.012, 0.0), on(x + 0.050, 0.36)], 0.02), 0.0045, 8);
    b.rides("wiper", blade(1.110).with(&blade(1.140)).with(&rod(top(1.030, 0.05, 0.004), on(1.125, -0.02), 0.0055)).with(&blob(Vec3::new(0.020, 0.012, 0.020)).moved(top(1.030, 0.05, 0.004))), Finish::Black, 0.9, "canopy");
    let foot = side(1.560, 0.735, 0.0);
    let ball = foot + Vec3::new(0.115, 0.060, 0.010);
    b.rides("mirror ~", rod(foot, ball, 0.008).with(&turned(ball + Vec3::Z * 0.045, -Vec3::Z, &[[-0.03, 0.0], [-0.022, 0.030], [0.0, 0.050], [0.045, 0.062], [0.062, 0.062], [0.062, 0.056]], 40)), Finish::Black, 0.5, "canopy");
    b.rides("mirror glass ~", turned(ball - Vec3::Z * 0.012, -Vec3::Z, &[[0.0, 0.057], [0.001, 0.0]], 40), Finish::Mirror, 0.1, "canopy");
    ends(b, &skin);
}

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    let glass = skin.keep(|p| lamp(p) + 0.0005);
    b.sheet("headlamp housing ~", glass.clone().offset(-0.075).hem(0.004, 0.060, |_| true), Finish::Black, 2.0, 1.2, &plastic());
    let mut bowls = Mesh::default();
    for i in 0..4 {
        let o = top(0.305, 0.130 + 0.083 * i as f32, -0.030);
        bowls.add(&Mesh::grid(18, 56, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let e = (s.abs().powi(5) + k.abs().powi(5)).powf(-0.2);
            o + Vec3::new(0.038 * a * k * e, 0.024 * a * s * e - 0.050 * (1.0 - a * a), 0.074 * a * s * e)
        })).add(&blob(Vec3::new(0.011, 0.014, 0.011)).moved(o - Vec3::Y * 0.036));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.8, "headlamp housing ~");
    let flute = |p: Vec3| 0.0007 * (p.x * 520.0).sin();
    b.sheet("headlamp ~", crate::wedge::pressed(glass.clone(), flute), Finish::Fluted, 3.0, 0.8, &plastic());
    b.rides("headlamp rim ~", bead(&crate::works::rim_of(&glass, 160), 0.0022, 0.0022, true), Finish::Black, 0.1, "headlamp housing ~");
    // the black strip across the nose, a lamp at each end of it
    let span = |lo: f32, hi: f32, back: f32, rib: f32| Mesh::grid(((hi - lo) * 700.0) as usize, 10, |s, t| { let y = lo + (hi - lo) * s; face(y, 0.3455 + 0.043 * t, -back + 0.0007 * (y * rib).sin()) });
    b.sheet("nose strip", span(-0.610, 0.610, 0.016, 0.0), Finish::Black, 2.5, 1.6, &plastic());
    b.rides("front marker ~", span(0.430, 0.520, 0.004, 700.0), Finish::White, 0.1, "nose strip");
    b.rides("front turn lamp ~", span(0.524, 0.608, 0.004, 700.0), Finish::Amber, 0.1, "nose strip");
    b.sheet("front bumper bar", beam(&[c(0.150, -0.50, 0.350), c(0.105, -0.25, 0.350), c(0.100, 0.0, 0.350), c(0.105, 0.25, 0.350), c(0.150, 0.50, 0.350)], 0.014, 0.018), Finish::Under, 1.8, 3.2, &hot());
    // the tail is one deep black slot
    let back = |y: f32, z: f32, d: f32| stern(y, z, -d);
    let mut cave = Mesh::grid(120, 10, |s, t| back((2.0 * s - 1.0) * 0.812, 0.4535 + 0.097 * t, 0.120)).flipped();
    for z in [0.4535f32, 0.5505] {
        let wall = Mesh::grid(120, 8, |s, t| back((2.0 * s - 1.0) * 0.812, z, 0.120 * t));
        cave.add(&if z < 0.5 { wall } else { wall.flipped() });
    }
    b.sheet("tail panel", cave, Finish::Black, 2.0, 3.0, &plastic());
    let fin = |z: f32| bead(&(0..=40).map(|i| back(-0.44 + 0.88 * i as f32 / 40.0, z, 0.030)).collect::<Vec<_>>(), 0.0016, 0.012, false);
    b.rides("tail fins", fin(0.478).with(&fin(0.502)).with(&fin(0.526)), Finish::Black, 0.6, "tail panel");
    for (n, lo, hi, f) in [("tail lamp ~", 0.640f32, 0.808f32, Finish::Red), ("rear turn lamp ~", 0.560, 0.636, Finish::Amber), ("reversing lamp ~", 0.500, 0.556, Finish::White)] {
        b.rides(n, Mesh::grid(((hi - lo) * 900.0) as usize, 12, |s, t| { let y = lo + (hi - lo) * s; back(y, 0.4600 + 0.084 * t, 0.016 - 0.0009 * (y * 500.0).sin()) }).flipped(), f, 0.3, "tail panel");
    }
    b.sheet("rear bumper bar", beam(&[c(4.350, -0.56, 0.412), c(4.385, -0.30, 0.412), c(4.390, 0.0, 0.412), c(4.385, 0.30, 0.412), c(4.350, 0.56, 0.412)], 0.014, 0.018), Finish::Under, 1.8, 3.2, &hot());
}

/// White, five broad spokes, five nuts.
pub(crate) fn wheel(t: &Tyre, half: f32) -> (Mesh, Mesh) {
    let (k, h) = (t.bead, half);
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let mut rim = Mesh::lathe(&v(&[[h - 0.012, k - 0.018], [h - 0.002, k - 0.010], [h, k], [h + 0.002, k + 0.012], [h - 0.006, k + 0.014], [h - 0.015, k + 0.002], [h - 0.05, k - 0.004], [0.0, k - 0.022], [-h + 0.03, k - 0.006], [-h, k + 0.010], [-h + 0.002, k - 0.004], [-h + 0.04, k - 0.028], [h - 0.070, k - 0.030], [h - 0.040, k - 0.026], [h - 0.012, k - 0.018]]), 140);
    let deep = h - 0.030;
    let face = Curve::new(&[[deep - 0.022, k - 0.024], [deep - 0.014, k - 0.045], [deep - 0.002, 0.085], [deep - 0.004, 0.062], [deep - 0.010, 0.050], [deep - 0.010, 0.030], [deep + 0.004, 0.026], [deep + 0.008, 0.0005]]);
    let disc = Mesh::grid(90, 420, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        // each spoke is crowned along its middle
        let w = ((t * 5.0).rem_euclid(1.0) - 0.5).abs() * 2.0;
        Vec3::new(x + 0.008 * w * ease(0.06, 0.09, q) * ease(k - 0.02, k - 0.05, q), q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let a = ((p.z.atan2(p.y) / (TAU / 5.0)).rem_euclid(1.0) - 0.5) * TAU / 5.0;
        let q = p.y.hypot(p.z);
        poly(Vec2::new(q * a.sin().abs(), q * a.cos()), &[[-1.0, 0.080], [0.012, 0.080], [0.073, k - 0.055], [0.066, k - 0.034], [-1.0, k - 0.028]], 0.010)
    }).hem(0.004, 0.020, |p| (0.06..k - 0.026).contains(&p.y.hypot(p.z)));
    rim.add(&disc);
    let mut nuts = turned(Vec3::X * (deep + 0.006), Vec3::X, &[[0.0, 0.024], [0.010, 0.022], [0.012, 0.0]], 32);
    for i in 0..5 {
        let (s, c) = (TAU * i as f32 / 5.0).sin_cos();
        nuts.add(&turned(Vec3::new(deep - 0.010, 0.040 * c, 0.040 * s), Vec3::X, &[[0.0, 0.010], [0.014, 0.0095], [0.018, 0.0]], 6));
    }
    (rim, nuts)
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.200, tail: 4.260,
    high: [0.395, 0.540, 0.660, 0.590], low: [0.335, 0.220, 0.280, 0.420], rail: [0.390, 0.420],
    scuttle: 1.430, wall: 2.520, scuttle_top: [1.360, 0.660, 0.590], wall_top: [2.600, 0.660, 0.730],
    sill: [0.800, 0.225, 0.048], floor: 0.178, tub: [0.330, 0.352], hub: [0.300, 0.322], mass: 105.0,
};

fn legs(w: &[(Mesh, Mesh); 2]) -> [Legs<'_>; 2] {
    let one = |i: usize, axle, x: f32, track, tyre, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track, tyre, inner, arms, top, gas: false, wheel: &w[i].0, nuts: &w[i].1, rim: Finish::White, cap: Finish::Steel };
    [one(0, "front", AXLE, 1.480, FRONT_TYRE, 0.420, [0.425, 0.210], 0.560), one(1, "rear", REAR, 1.490, REAR_TYRE, 0.450, [0.455, 0.265], 0.680)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    // the lip is a ring of tube, and the canopy lies on it
    let lip = |x: f32| [x, SKIN.line(3, x).x - 0.075, belt(x) + 0.004];
    tube(b, "lip tube ~", &[lip(1.42), lip(1.75), lip(2.10), lip(2.56)], 0.016, 0.018, 3.4);
    tube(b, "lip tube front ~", &[[0.210, 0.420, 0.366], [0.36, 0.640, 0.370], lip(0.62)], 0.014, 0.014, 1.4);
    tube(b, "lip tube rear ~", &[lip(3.86), [4.12, 0.840, 0.462], [4.250, 0.450, 0.470]], 0.014, 0.014, 1.6);
    tube(b, "lip strut ~", &[[2.46, 0.815, 0.260], [2.48, 0.900, 0.420]], 0.016, 0.016, 0.7);
    tube(b, "lip strut front ~", &[[1.46, 0.815, 0.260], [1.45, 0.900, 0.410]], 0.016, 0.016, 0.7);
    tube(b, "canopy arch", &[[2.420, -0.800, 0.690], [2.430, -0.590, 0.862], [2.435, -0.30, 0.894], [2.435, 0.0, 0.900], [2.435, 0.30, 0.894], [2.430, 0.590, 0.862], [2.420, 0.800, 0.690]], 0.018, 0.012, 3.0);
    let along = |x: f32, down: f32| [x, edge(x).x - 0.010, SKIN.top(x, edge(x).x - 0.010) - down];
    tube(b, "canopy rail ~", &[along(1.10, 0.034), along(1.34, 0.032), along(1.62, 0.032), along(1.90, 0.032), along(2.420, 0.036)], 0.011, 0.012, 2.6);
    tube(b, "canopy front bow", &[[1.095, -0.535, 0.650], [1.036, -0.30, 0.652], [1.034, 0.0, 0.655], [1.036, 0.30, 0.652], [1.095, 0.535, 0.650]], 0.012, 0.012, 1.8);
    tube(b, "roll hoop", &[[2.565, -0.780, 0.560], [2.590, -0.590, 0.820], [2.600, 0.0, 0.870], [2.590, 0.590, 0.820], [2.565, 0.780, 0.560]], 0.018, 0.016, 4.2);
    tube(b, "deck rail ~", &[[2.610, 0.565, 0.830], [3.050, 0.570, 0.824], [3.460, 0.590, 0.785], [3.95, 0.560, 0.720], [4.250, 0.440, 0.615]], 0.013, 0.013, 2.4);
    b.sheet("front bumper arm ~", beam(&[c(0.110, 0.300, 0.350), c(0.205, 0.360, 0.350)], 0.012, 0.018), Finish::Under, 1.8, 0.4, &steel);
    b.sheet("rear bumper arm ~", beam(&[c(4.250, 0.380, 0.420), c(4.380, 0.380, 0.414)], 0.012, 0.018), Finish::Under, 1.8, 0.5, &steel);
    let w = [wheel(&FRONT_TYRE, 0.108), wheel(&REAR_TYRE, 0.140)];
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(1.210, -0.32, 0.290), c(1.210, 0.32, 0.290), 0.018).with(&rod(c(1.210, 0.32, 0.290), c(1.150, 0.650, 0.285), 0.007)).with(&rod(c(1.210, -0.32, 0.290), c(1.150, -0.650, 0.285), 0.007)), Finish::Alloy, 6.0, "steering rack");
    mill(b);
    for (n, s) in [("exhaust pipe left", 1.0f32), ("exhaust pipe right", -1.0)] {
        b.lump(n, Mesh::tube(&path(&[c(3.24, s * 0.250, 0.270), c(3.50, s * 0.265, 0.215), c(3.80, s * 0.230, 0.230), c(4.02, s * 0.190, 0.400), c(4.12, s * 0.180, 0.460)], 0.015), 0.027, 16), Finish::Steel, 3.5, "exhaust");
    }
    silencer(b, c(4.130, 0.0, 0.495), 0.360, [0.070, 0.055], &[(-0.330, 0.026), (-0.255, 0.026), (0.255, 0.026), (0.330, 0.026)], c(4.430, 0.0, 0.502));
}

/// Engine, gearbox, radiators and tanks.
pub(crate) fn mill(b: &mut Bench) {
    b.stage = 4;
    Mill { place: c(3.045, 0.0, 0.350), turn: Quat::from_rotation_y(-PI / 2.0), row: 6, pitch: 0.094, lean: &[-FRAC_PI_6, FRAC_PI_6], tall: 0.185, trumpets: true, covers: Finish::Second, mass: 185.0 }.build(b);
    let mut case = boxed(c(3.600, 0.0, 0.345), [0.110, 0.125, 0.140], 0.03).with(&boxed(c(3.860, 0.0, 0.350), [0.085, 0.105, 0.150], 0.02));
    for i in 0..8 {
        case.add(&boxed(c(3.725 + 0.040 * i as f32, 0.0, 0.350), [0.094, 0.114, 0.004], 0.003));
    }
    b.lump("gearbox", case, Finish::Alloy, 48.0, "engine");
    b.inner("drive shaft ~", half_shaft(c(REAR + 0.03, 0.120, 0.330), c(REAR, 0.590, 0.316)), Finish::Black, 6.0, "engine");
    for (n, s) in [("radiator left", 1.0f32), ("radiator right", -1.0)] {
        let (fins, slab) = radiator(Vec3::ZERO, 0.150, 0.085, 0.0);
        let set = |m: Mesh| m.turned(Quat::from_rotation_y(PI / 2.0)).moved(c(2.790, s * 0.720, 0.420));
        b.caged(n, set(fins), set(slab), Finish::Black, 1.2, 6.0, &alloy());
    }
    b.rides("radiator fan ~", turned(c(2.790, 0.690, 0.420), -Vec3::X, &[[0.0, 0.078], [0.03, 0.078], [0.03, 0.070], [0.004, 0.070], [0.004, 0.026], [0.04, 0.026], [0.04, 0.0]], 40), Finish::Black, 1.2, "rear upper tube ~");
    b.inner("coolant hoses", Mesh::tube(&path(&[c(2.70, 0.70, 0.480), c(2.68, 0.50, 0.500), c(2.70, 0.20, 0.480)], 0.012), 0.017, 14).both(), Finish::Rubber, 2.0, "engine");
    b.lump("oil tank", turned(c(3.900, 0.330, 0.430), Vec3::Y, &[[0.0, 0.0], [0.0, 0.080], [0.180, 0.080], [0.200, 0.060], [0.204, 0.028], [0.222, 0.028], [0.224, 0.0]], 44), Finish::Alloy, 14.0, "oil tank");
    b.lump("fuel tank ~", boxed(c(2.000, 0.700, 0.275), [0.050, 0.055, 0.330], 0.025), Finish::Black, 22.0, "fuel tank ~");
    b.lump("battery", boxed(c(0.560, 0.170, 0.400), [0.110, 0.070, 0.085], 0.008), Finish::Black, 14.0, "battery");
    b.lump("brake cylinder", rod(c(1.260, 0.330, 0.480), c(1.360, 0.330, 0.480), 0.022).with(&turned(c(1.300, 0.330, 0.500), Vec3::Y, &[[0.0, 0.0], [0.0, 0.024], [0.05, 0.026], [0.056, 0.0]], 28)), Finish::Black, 2.0, "brake cylinder");
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    // ribs across, bolsters down the sides
    let ribs = |s: f32, q: f32| {
        let in_ = ease(0.72, 0.64, q.abs()) * ease(0.04, 0.08, s) * ease(0.86, 0.82, s);
        0.014 * (1.0 - in_) + in_ * 0.015 * (1.0 - (2.0 * (s * 16.0).fract() - 1.0).abs().powi(6)) + 0.034 * ease(0.70, 0.95, q.abs()) * ease(0.02, 0.2, s) * ease(0.84, 0.72, s)
    };
    let spine = [[1.660, 0.250], [1.700, 0.330], [1.830, 0.335], [2.020, 0.290], [2.130, 0.275], [2.205, 0.330], [2.310, 0.520], [2.405, 0.680], [2.450, 0.775], [2.470, 0.785]];
    let (pad, shell) = shell_seat(&spine, |s| 0.245 - 0.075 * ease(0.78, 1.0, s), ribs, |a, w, z| c(a, 0.315 + w, z));
    b.lump("seat ~", pad.with(&shell), Finish::Leather, 11.0, "seat ~");
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.450 + 1.050 * s, -0.765 + 1.53 * t); c(x, y, 0.210 + hump(y)) }), Finish::Carpet, 5.0, "floor");
    b.rides("sill trim ~", Mesh::grid(50, 24, |s, t| { let z = 0.210 + 0.235 * t; let x = 1.440 + 1.060 * s; c(x, 0.755 + 0.175 * ease(0.33, 0.44, z), z) }), Finish::Black, 1.4, "floor");
    b.rides("footwell", Mesh::grid(20, 40, |s, t| c(1.460 - 0.060 * s, -0.730 + 1.46 * t, 0.210 + 0.340 * s)), Finish::Carpet, 1.2, "front bulkhead");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(2.498 + 0.052 * s, (2.0 * t - 1.0) * (0.74 - 0.14 * s), 0.32 + 0.42 * s)), Finish::Leather, 2.0, 2.2, &grp());
    let shelf = Curve::new(&[[1.120, 0.632], [1.260, 0.662], [1.400, 0.672], [1.490, 0.660], [1.520, 0.625], [1.490, 0.540], [1.450, 0.470]]);
    b.sheet("dash", Mesh::grid(50, 120, |s, t| { let [x, z] = shelf.at(shelf.len() * s); let y = 2.0 * t - 1.0; c(x, y * (0.510 + 0.20 * ease(1.12, 1.42, x)), z - 0.055 * y * y) }), Finish::Black, 3.0, 6.0, &grp());
    let pod = c(1.500, 0.315, 0.640);
    b.lump("instrument panel", boxed(pod, [0.165, 0.055, 0.045], 0.03), Finish::Black, 1.6, "instrument panel");
    let spots: Vec<(Vec3, f32)> = [(-0.110f32, 0.026f32), (-0.045, 0.034), (0.035, 0.034), (0.100, 0.026)].iter().map(|&(y, q)| (pod + Vec3::new(y, 0.0, -0.0455), q)).collect();
    let (bright, faces) = dials(&spots, -Vec3::Z);
    b.inner("dial rims", bright, Finish::White, 0.2, "instrument panel");
    b.inner("dials", faces, Finish::Dial, 0.2, "instrument panel");
    helm(b, c(1.720, 0.315, 0.610), Vec3::new(0.0, 0.34, -0.940), 0.165, 0.0140, &[(PI / 2.0, 0.036), (-PI / 2.0, 0.036), (0.0, 0.036)], 0.036, Finish::Black, Finish::Alloy, c(1.460, 0.315, 0.515), c(1.225, 0.240, 0.300));
    // a black ball at each elbow, with a vent and the switches in it
    let o = c(1.830, 0.800, 0.470);
    b.lump("switch ball ~", blob(Vec3::splat(0.090)).moved(o), Finish::Black, 1.6, "switch ball ~");
    let look = Vec3::new(-0.62, 0.62, -0.48).normalize();
    let vent = (0..4).fold(Mesh::default(), |m, i| m.with(&turned(o + look * (0.0885 - 0.0035 * i as f32), look, &[[0.0, 0.016 + 0.0080 * i as f32], [0.0030, 0.0145 + 0.0080 * i as f32], [0.0, 0.0125 + 0.0080 * i as f32]], 36)));
    b.inner("ball vent ~", vent, Finish::Alloy, 0.2, "switch ball ~");
    let (fwd, up) = (look.cross(Vec3::Y).normalize(), Vec3::Y);
    let keys = (0..6).fold(Mesh::default(), |m, i| { let a = -1.0 + 0.40 * i as f32; let d = (look * 0.62 + (fwd * a.sin() + up * a.cos()) * 0.78).normalize(); m.with(&rod(o + d * 0.086, o + d * 0.104, 0.0045)) });
    b.inner("ball switches ~", keys, Finish::Second, 0.1, "switch ball ~");
    b.rides("pedals", [0.405f32, 0.315, 0.225].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.560, y, 0.330), [0.026, 0.034, 0.006], 0.004)).with(&rod(c(1.555, y, 0.330), c(1.440, y, 0.490), 0.006))), Finish::Alloy, 1.6, "front bulkhead");
    b.lump("gear lever", rod(c(1.850, 0.0, 0.320), c(1.820, 0.0, 0.440), 0.006).with(&blob(Vec3::splat(0.022)).moved(c(1.818, 0.0, 0.452))).with(&boxed(c(1.850, 0.0, 0.312), [0.040, 0.008, 0.060], 0.006)), Finish::Alloy, 1.2, "gear lever");
    b.inner("belt buckle ~", boxed(c(2.150, 0.095, 0.350), [0.010, 0.040, 0.014], 0.005), Finish::Black, 0.2, "seat ~");
}

fn joints(b: &mut Bench) {
    for l in legs(&[(Mesh::default(), Mesh::default()), (Mesh::default(), Mesh::default())]) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "flank ~", 0.03, 7.0), ("rear body", "flank ~", 0.03, 7.0), ("front body", "front pan", 0.05, 6.0), ("flank ~", "front pan", 0.05, 6.0), ("rear body", "rear pan", 0.05, 6.0), ("flank ~", "rear pan", 0.05, 6.0), ("front pan", "rear pan", 0.03, 7.0),
        ("sill panel ~", "front pan", 0.04, 5.0), ("sill panel ~", "rear pan", 0.04, 5.0), ("sill panel ~", "sill tube ~", 0.10, 6.0),
        ("front body", "front wheel tub ~", 0.10, 6.0), ("rear body", "rear wheel tub ~", 0.10, 6.0), ("flank ~", "lip tube ~", 0.10, 6.0), ("front body", "lip tube front ~", 0.11, 5.0), ("rear body", "lip tube rear ~", 0.11, 5.0), ("rear body", "deck rail ~", 0.06, 6.0), ("rear body", "roll hoop", 0.07, 6.0),
        ("front body", "front upper tube ~", 0.16, 5.0),
        ("lip strut ~", "sill tube ~", 0.07, 24.0), ("lip strut ~", "lip tube ~", 0.06, 24.0), ("lip strut front ~", "sill tube ~", 0.07, 24.0), ("lip strut front ~", "lip tube ~", 0.06, 24.0), ("lip tube front ~", "front lower tube ~", 0.08, 18.0), ("lip tube rear ~", "tail post ~", 0.09, 18.0),
        ("canopy arch", "canopy", 0.05, 7.0), ("canopy rail ~", "canopy", 0.05, 7.0), ("canopy front bow", "canopy", 0.06, 7.0), ("canopy rail ~", "canopy front bow", 0.06, 22.0), ("canopy rail ~", "canopy arch", 0.06, 24.0),
        ("roll hoop", "rear wall upper tube", 0.10, 26.0), ("roll hoop", "lock post ~", 0.12, 26.0), ("deck rail ~", "roll hoop", 0.06, 22.0), ("deck rail ~", "tail crossmember", 0.07, 18.0),
        ("front bumper arm ~", "front lower tube ~", 0.06, 16.0), ("rear bumper arm ~", "rear lower tube ~", 0.07, 16.0), ("bulkhead lining", "engine bulkhead", 0.14, 2.0),
        ("rear quarter glass ~", "rear body", 0.04, 2.0), ("nose strip", "front pan", 0.05, 2.0), ("nose strip", "front bumper bar", 0.09, 2.0), ("tail panel", "rear body", 0.05, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen", "canopy", 0.04, 0.05, 3.0);
    b.weld("door glass ~", "canopy", 0.04, 0.05, 2.5);
    b.weld("headlamp housing ~", "hood", 0.09, 0.08, 1.5);
    b.weld("headlamp ~", "headlamp housing ~", 0.10, 0.08, 1.0);
    b.weld("dash", "scuttle upper tube", 0.14, 0.14, 4.0);
    b.bolt("canopy", "lip tube ~", c(1.760, 0.900, 0.480), 14.0);
    b.bolt("canopy", "lip tube ~", c(2.420, 0.930, 0.480), 14.0);
    b.bolt("canopy front bow", "scuttle upper tube", c(1.200, 0.400, 0.620), 10.0);
    b.bolt("canopy arch", "roll hoop", c(2.510, 0.560, 0.845), 12.0);
    b.bolt("hood", "front body", c(0.980, 0.500, 0.670), 8.0);
    b.bolt("hood", "front upper tube ~", c(0.360, 0.380, 0.460), 5.0);
    b.bolt("engine lid", "deck rail ~", c(2.720, 0.520, 0.860), 7.0);
    b.bolt("engine lid", "deck rail ~", c(3.380, 0.530, 0.820), 7.0);
    b.bolt("front bumper bar", "front bumper arm ~", c(0.112, 0.300, 0.350), 16.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.378, 0.380, 0.413), 16.0);
    b.bolt("steering rack", "front lower tube ~", c(1.210, 0.32, 0.260), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(3.050, 0.26, 0.290), 80.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.700, 0.26, 0.330), 80.0);
    b.bolt("radiator ~", "rear lower tube ~", c(2.790, 0.590, 0.350), 6.0);
    b.bolt_once("oil tank", "rear upper tube left", c(3.900, 0.400, 0.600), 8.0);
    b.bolt("fuel tank ~", "sill tube ~", c(1.800, 0.760, 0.250), 12.0);
    b.bolt("fuel tank ~", "sill tube ~", c(2.200, 0.760, 0.250), 12.0);
    b.bolt_once("battery", "front lower tube left", c(0.560, 0.330, 0.350), 8.0);
    b.bolt_once("brake cylinder", "front bulkhead", c(1.380, 0.330, 0.480), 4.0);
    b.bolt("silencer", "tail crossmember", c(4.190, 0.280, 0.550), 6.0);
    b.bolt("seat ~", "floor", c(1.780, 0.315, 0.230), 9.0);
    b.bolt("seat ~", "floor", c(2.120, 0.315, 0.220), 9.0);
    b.bolt_once("instrument panel", "dash", c(1.480, 0.315, 0.650), 3.0);
    b.bolt("switch ball ~", "lip tube ~", c(1.830, 0.890, 0.450), 4.0);
    b.bolt_once("gear lever", "floor", c(1.850, 0.0, 0.305), 3.0);
    b.bolt_once("steering column", "dash", c(1.480, 0.315, 0.540), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.390, 0.300, 0.440), 6.0);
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
