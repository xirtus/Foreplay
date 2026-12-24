// SPDX-License-Identifier: MPL-2.0
//! Tulle drawn a second time, every edge measured off seven photographs of the one car: a hood
//! that is one flat plane from lip to screen, a glass set in a frame like a visor, a lid with
//! four columns of holes, a tail cut round in plan with a black box in it. The wheel is on the
//! right, the lever beside it on a sill as wide as a bench, and the red pads lie in pairs on black.

use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tulle::{self, mill, wheel};
use crate::wedge::{Cage, Drape, Legs, alloy, dials, glaze, grp, helm, hot, mild, plastic, poly, settle, silencer, square};
use crate::works::{bead, beam, rim_of};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "tulle-v2",
    trim: Trim { paint: [0.780, 0.780, 0.775], second: [0.620, 0.014, 0.010], metal: 0.0, seats: [0.560, 0.016, 0.012], carpet: [0.016, 0.016, 0.017] },
    make,
    ..tulle::CAR
};

const AXLE: f32 = 1.055;
const REAR: f32 = 3.460;
const FRONT_TYRE: Tyre = Tyre { r: 0.3012, wide: 0.225, bead: 0.1950, hub: 0.293, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.3250, wide: 0.340, bead: 0.1950, hub: 0.316, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, edge of hood, roof and lid, shoulder, both sides of the red line, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.390, 0.0], [0.15, 0.0, 0.440, 0.0], [0.30, 0.0, 0.500, 0.0], [0.62, 0.0, 0.617, 0.0], [0.95, 0.0, 0.698, 0.0], [1.25, 0.0, 0.762, 0.0], [1.55, 0.0, 0.828, 0.0], [1.85, 0.0, 0.884, 0.0], [2.15, 0.0, 0.918, 0.0], [2.50, 0.0, 0.935, 0.0], [2.90, 0.0, 0.928, 0.0], [3.20, 0.0, 0.900, 0.0], [3.55, 0.0, 0.856, 0.0], [3.95, 0.0, 0.795, 0.0], [4.25, 0.0, 0.732, 0.0], [4.48, 0.0, 0.668, 0.0]],
        &[[0.0, 0.500, 0.387, 0.0], [0.15, 0.506, 0.437, 0.0], [0.30, 0.514, 0.495, 0.0], [0.62, 0.545, 0.610, 0.0], [0.95, 0.612, 0.672, 0.0], [1.25, 0.655, 0.714, 0.0], [1.46, 0.645, 0.765, 0.0], [1.74, 0.610, 0.836, 0.0], [2.02, 0.592, 0.874, 0.0], [2.31, 0.588, 0.900, 0.0], [2.65, 0.590, 0.900, 0.0], [3.10, 0.600, 0.852, 0.0], [3.50, 0.595, 0.812, 0.0], [3.90, 0.572, 0.764, 0.0], [4.20, 0.553, 0.710, 0.0], [4.48, 0.535, 0.655, 0.0]],
        &[[0.0, 0.600, 0.385, 0.0], [0.20, 0.800, 0.402, 0.0], [0.42, 0.800, 0.468, 0.0], [0.66, 0.748, 0.575, 0.0], [0.88, 0.722, 0.638, 0.0], [1.10, 0.735, 0.655, 0.0], [1.30, 0.770, 0.640, 0.0], [1.56, 0.790, 0.625, 0.0], [1.85, 0.795, 0.655, 0.0], [2.20, 0.795, 0.680, 0.0], [2.55, 0.805, 0.678, 0.0], [2.80, 0.835, 0.640, 0.0], [2.97, 0.878, 0.612, 0.0], [3.10, 0.898, 0.680, 0.0], [3.25, 0.894, 0.742, 0.0], [3.45, 0.888, 0.770, 0.0], [3.65, 0.890, 0.728, 0.0], [3.85, 0.880, 0.620, 0.0], [4.02, 0.862, 0.540, 0.0], [4.20, 0.815, 0.540, 0.0], [4.48, 0.754, 0.571, 0.0]],
        &[[0.0, 0.640, 0.383, 0.0], [0.07, 0.735, 0.385, 0.0], [0.20, 0.838, 0.390, 0.0], [0.43, 0.893, 0.403, 0.0], [0.80, 0.938, 0.412, 0.0], [1.13, 0.965, 0.420, 0.0], [1.65, 0.984, 0.434, 0.0], [2.40, 0.985, 0.450, 0.0], [3.00, 0.980, 0.460, 0.0], [3.45, 0.972, 0.468, 0.0], [3.90, 0.950, 0.476, 0.0], [4.20, 0.932, 0.481, 0.0], [4.48, 0.890, 0.486, 0.0]],
        &[[0.0, 0.640, 0.342, 0.0], [0.07, 0.735, 0.344, 0.0], [0.20, 0.838, 0.348, 0.0], [0.43, 0.893, 0.360, 0.0], [0.80, 0.938, 0.368, 0.0], [1.13, 0.965, 0.375, 0.0], [1.65, 0.984, 0.386, 0.0], [2.40, 0.985, 0.402, 0.0], [3.00, 0.980, 0.412, 0.0], [3.45, 0.972, 0.420, 0.0], [3.90, 0.950, 0.429, 0.0], [4.20, 0.932, 0.435, 0.0], [4.48, 0.890, 0.440, 0.0]],
        &[[0.0, 0.560, 0.326, 0.0], [0.24, 0.720, 0.280, 0.0], [0.52, 0.810, 0.225, 0.0], [0.85, 0.858, 0.182, 0.0], [1.18, 0.866, 0.174, 0.0], [1.42, 0.862, 0.140, 0.0], [1.60, 0.855, 0.130, 0.0], [2.20, 0.850, 0.128, 0.0], [2.85, 0.860, 0.132, 0.0], [3.02, 0.866, 0.172, 0.0], [3.20, 0.870, 0.202, 0.0], [3.50, 0.870, 0.230, 0.0], [3.80, 0.850, 0.250, 0.0], [4.10, 0.790, 0.284, 0.0], [4.48, 0.640, 0.366, 0.0]],
    ],
    round: &[0.0, 0.030, 0.022, 0.004, 0.004, 0.0],
    crown: &[-1.0, 0.004, 0.004, 0.0, 0.008],
    cells: &[50, 32, 40, 5, 30],
    from: 0.0,
    to: 4.48,
    soft: 0.045,
    nose,
    tail,
    fade: [0.30, 0.70],
    brim: [0.006, 0.008],
};

fn nose(y: f32, z: f32) -> f32 {
    0.050 * (y / 0.60).powi(2) + 0.030 * ease(0.340, 0.320, z)
}
/// Seen from above the tail is cut in one round sweep.
fn tail(y: f32, z: f32) -> f32 {
    0.350 * (y / 0.885).abs().powf(3.2) + 0.040 * ease(0.430, 0.366, z)
}
fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(0.0, 4.48))
}
fn lip(j: usize, x: f32) -> f32 {
    SKIN.line(j, x.clamp(0.0, 4.48)).y
}
fn belt(x: f32) -> f32 {
    0.5 * (lip(3, x) + lip(4, x))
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

/// Glass, roof and side glass lie above this line; hood and wheel panel before it.
fn before(q: Vec3) -> f32 {
    let k = if q.y < 0.530 { 0.655 } else if q.y < 0.690 { 0.655 + (q.y - 0.530) * 2.90 } else { 1.119 + (q.y - 0.690) * 1.70 };
    (k - q.x) * if q.y < 0.530 { 1.0 } else { 0.40 }
}
fn joint(z: f32) -> f32 {
    2.425 + 0.200 * (z - 0.440)
}
fn canopy(p: Vec3) -> f32 {
    let q = r(p);
    before(q).max(q.x - joint(q.z)).max(lip(3, q.x) + 0.004 - q.z)
}
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.55 { return 1.0; }
    poly(Vec2::new(q.x, q.y), &[[0.730, -1.0], [0.730, 0.330], [0.765, 0.440], [0.860, 0.535], [0.985, 0.592], [1.140, 0.622], [1.300, 0.612], [1.600, 0.556], [1.800, 0.512], [1.862, 0.470], [1.886, 0.400], [1.896, -1.0]], 0.030)
}
/// Both side windows in one outline: the front half is glass, the rear half black.
fn window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.137, 0.834], [2.80, 0.602], [2.600, 0.503], [2.50, 0.488], [1.72, 0.490], [1.60, 0.512], [1.50, 0.572], [1.42, 0.632], [1.294, 0.712], [1.462, 0.753], [1.744, 0.824], [2.025, 0.862], [2.306, 0.887], [2.65, 0.886]], 0.008)
}
fn flank_glass(p: Vec3) -> f32 {
    let q = r(p);
    window(p).max(q.x - joint(q.z) + 0.012)
}
fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    window(p).max(joint(q.z) + 0.004 - q.x)
}
fn slit(x: f32) -> f32 {
    0.500 + 0.055 * x
}
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.7 || q.z < 0.386 { return 1.0; }
    (0.075 - q.x).max(q.x - 0.632).max(q.y - slit(q.x))
}
fn lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.7 || q.z < 0.40 { return 1.0; }
    square(Vec2::new(q.x, q.y), [0.150, 0.075], [0.290, 0.455], 0.004)
}
fn lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.6 || q.x < 2.0 { return 1.0; }
    crate::shape::rounded(Vec2::new(q.x - 3.280, q.y), Vec2::new(0.615, edge(q.x).x - 0.030), 0.022)
}
fn front_peep(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.55 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.226, 0.526], [1.216, 0.546], [1.142, 0.634], [1.050, 0.638], [0.852, 0.578], [0.850, 0.558], [0.910, 0.526]], 0.014)
}
fn rear_peep(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.68 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.075, 0.533], [3.085, 0.585], [3.14, 0.647], [3.25, 0.708], [3.36, 0.730], [3.45, 0.734], [3.54, 0.727], [3.64, 0.693], [3.71, 0.637], [3.745, 0.580], [3.748, 0.533]], 0.014)
}
fn hollow(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.78 || q.z > 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.405, 0.05], [1.412, 0.186], [1.475, 0.250], [1.560, 0.318], [1.650, 0.360], [1.800, 0.372], [2.500, 0.380], [2.680, 0.372], [2.780, 0.340], [2.920, 0.245], [2.945, 0.200], [2.945, 0.05]], 0.020)
}
/// Between the two lips.
fn groove(p: Vec3) -> f32 {
    let q = r(p);
    (lip(4, q.x) - 0.001 - q.z).max(q.z - lip(3, q.x) - 0.001)
}
const BOX: [f32; 3] = [0.540, 0.428, 0.562];
fn recess(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.10 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-BOX[0], BOX[1]], [BOX[0], BOX[2]], 0.008)
}

/// Below the red line the metal stands out round each front wheel.
fn pod(p: Vec3) -> Vec3 {
    let q = r(p);
    if q.y < 0.70 || q.z > 0.34 || q.x > 1.40 { return p; }
    p + Vec3::X * 0.052 * ((0.338 - q.z) / 0.160).clamp(0.0, 1.0) * ease(0.765, 0.835, q.x) * ease(1.265, 1.205, q.x)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0100, c).map(pod);
    let seam = [1.480f32, 2.505];
    let cutq = |p: Vec3| seam.iter().all(|s| (r(p).x - s).abs() > 1e-4) && p.x.abs() > 1e-4;
    let shell = skin.drop(|p| canopy(p).min(hood(p)).min(lid(p)).min(front_peep(p)).min(rear_peep(p)).min(quarter(p)).min(groove(p)).min(recess(p)).min(hollow(p)) - GAP);
    let upper = shell.keep(|p| belt(r(p).x) - r(p).z);
    let lower = shell.keep(|p| r(p).z - belt(r(p).x));
    b.stage = 3;
    b.sheet("front body", upper.keep(|p| r(p).x - seam[0]).hem(0.0025, 0.016, cutq).both(), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("flank ~", upper.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.0025, 0.016, cutq), Finish::Paint, 0.9, 4.0, &mild);
    b.sheet("rear body", upper.keep(|p| seam[1] - r(p).x).hem(0.0025, 0.016, cutq).both(), Finish::Paint, 0.9, 27.0, &mild);
    b.sheet("front pan", fold(lower.keep(|p| r(p).x - 2.18), 0.0025, 0.016).both(), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("rear pan", fold(lower.keep(|p| 2.183 - r(p).x), 0.0025, 0.016).both(), Finish::Paint, 0.9, 14.0, &mild);
    b.sheet("sill panel ~", skin.keep(|p| hollow(p) - 0.004).map(|p| { let d = -hollow(p); p - Vec3::X * 0.055 * ease(-0.004, 0.040, d) }), Finish::Black, 1.0, 5.0, &mild);
    // the red line lies at the bottom of the groove, with clear lamps at its front and amber ones at its back
    let band = skin.keep(|p| groove(p) - 0.0006).map(|p| p - Vec3::X * p.x.signum() * 0.0085 * ease(0.10, 0.25, r(p).x));
    let part = |lo: f32, hi: f32| band.keep(move |p| (lo - r(p).x).max(r(p).x - hi)).drop(|p| recess(p));
    b.rides("red line ~", part(0.228, 2.180), Finish::Tape, 0.3, "front pan");
    b.rides("red line rear ~", part(2.180, 4.085), Finish::Tape, 0.3, "rear pan");
    b.rides("tail lamp ~", part(4.085, 4.180), Finish::Red, 0.2, "rear pan");
    b.rides("rear turn lamp ~", part(4.182, 4.48), Finish::Amber, 0.3, "rear pan");
    // panel lines round the wheels
    let line = |k: &[[f32; 2]]| bead(&path(&k.iter().map(|p| side(p[0], p[1], -0.0006)).collect::<Vec<_>>(), 0.02), 0.0016, 0.0010, false);
    b.rides("front panel line ~", line(&[[0.722, 0.578], [0.704, 0.500], [0.692, 0.420]]), Finish::Black, 0.05, "front body");
    b.rides("front panel lower line ~", line(&[[0.692, 0.364], [0.716, 0.290], [0.728, 0.198]]).with(&line(&[[1.590, 0.384], [1.592, 0.350]])), Finish::Black, 0.05, "front pan");
    b.rides("rear panel line ~", line(&[[3.066, 0.560], [3.050, 0.540], [3.042, 0.470]]).with(&line(&[[3.762, 0.570], [3.800, 0.530], [3.806, 0.482]])), Finish::Black, 0.05, "rear body");
    b.rides("rear panel lower line ~", line(&[[3.042, 0.410], [3.046, 0.300], [3.046, 0.186]]).with(&line(&[[3.806, 0.424], [3.804, 0.340], [3.800, 0.254]])), Finish::Black, 0.05, "rear pan");
    let dot = |x: f32, z: f32| turned(side(x, z, -0.0005), Vec3::X, &[[0.0, 0.0065], [0.0012, 0.0055], [0.0014, 0.0]], 24);
    b.rides("front panel lock ~", dot(1.150, 0.349), Finish::Black, 0.05, "front pan");
    b.rides("rear panel lock ~", dot(3.429, 0.391), Finish::Black, 0.05, "rear pan");
    b.rides("canopy lock ~", Mesh::grid(20, 4, |s, t| side(2.530 + 0.105 * s, 0.4715 + 0.013 * t, 0.0008)).with(&dot(2.500, 0.478)), Finish::Paint, 0.1, "rear body");
    b.rides("front peephole rim ~", bead(&rim_of(&skin.keep(front_peep), 120), 0.0025, 0.003, true), Finish::Black, 0.1, "front body");
    b.rides("rear peephole rim ~", bead(&rim_of(&skin.keep(rear_peep), 160), 0.0025, 0.003, true), Finish::Black, 0.1, "rear body");
    let deck: Vec<Vec3> = (0..=30).map(|i| { let x = 3.905 + 0.545 * i as f32 / 30.0; top(x, edge(x).x - 0.022, -0.0004) }).collect();
    b.rides("deck line ~", bead(&deck, 0.0016, 0.0010, false).with(&bead(&(0..=8).map(|i| stern(0.513, 0.568 + 0.075 * i as f32 / 8.0, 0.0004)).collect::<Vec<_>>(), 0.0016, 0.0010, false)), Finish::Black, 0.05, "rear body");
    b.stage = 6;
    b.sheet("canopy", fold(skin.keep(|p| canopy(p) + GAP).drop(|p| screen(p).min(flank_glass(p))), 0.0025, 0.016).both(), Finish::Paint, 1.0, 13.0, &mild);
    glaze(b, "windscreen", skin.keep(screen).both(), "canopy", 6.0, 20.0, 0.013, &laminated());
    glaze(b, "door glass ~", skin.keep(flank_glass), "canopy", 4.0, 6.0, 0.009, &toughened());
    b.sheet("rear quarter glass ~", fold(skin.keep(|p| quarter(p) + 0.001), 0.002, 0.008), Finish::Black, 3.0, 2.6, &plastic());
    b.rides("canopy pillar ~", skin.keep(|p| flank_glass(p).max(joint(r(p).z) - 0.055 - r(p).x)).offset(-0.010), Finish::Black, 0.5, "canopy");
    b.rides("canopy frame lining", fold(skin.keep(|p| canopy(p) + 0.010).drop(|p| screen(p).min(flank_glass(p)) - 0.003), 0.002, 0.006).both().offset(-0.0175), Finish::Black, 1.6, "canopy");
    b.rides("canopy lining", Mesh::grid(20, 60, |s, t| { let x = 1.930 + 0.52 * s; let y = (2.0 * t - 1.0) * 0.545; c(x, y, SKIN.top(x, y.abs()) - 0.030) }), Finish::Carpet, 1.4, "canopy");
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP).drop(|p| lamp(p) - 0.001), 0.0025, 0.014).both(), Finish::Paint, 1.1, 8.0, &alloy());
    let cut = |from: f32, to: f32, wide: f32| bead(&(0..=40).map(|i| { let x = from + (to - from) * i as f32 / 40.0; top(x, slit(x), -0.0012) }).collect::<Vec<_>>(), wide, 0.0018, false);
    b.rides("hood slit ~", cut(0.400, 0.628, 0.0070).with(&cut(0.080, 0.400, 0.0016)), Finish::Black, 0.1, "front body");
    // the black lid: four columns of six holes, two each side of a plain middle
    let punched = |p: Vec3| {
        let q = r(p);
        let mut d = 1.0f32;
        for i in 0..6 {
            for y in [0.242f32, 0.424] {
                d = d.min(Vec2::new(q.x - 2.800 - 0.192 * i as f32, q.y - y).length() - 0.0740);
            }
        }
        d
    };
    let plate = skin.keep(|p| lid(p) + GAP);
    let open = plate.clone().refine(0.007).drop(punched).hem(0.003, 0.010, |p| p.x.abs() > 1e-4).both();
    b.caged("engine lid", open, plate.both(), Finish::Black, 1.2, 6.5, &alloy());
    // two wipers, each parked across the whole foot of the screen
    let wiper = |s: f32, x: f32, up: f32| {
        let on = |x: f32, y: f32, h: f32| top(x, y, h);
        let base = on(0.688, s * 0.470, 0.0);
        rod(base, base + Vec3::Y * 0.030, 0.0085)
            .with(&Mesh::tube(&path(&[base + Vec3::Y * 0.026, on(x - 0.020, s * 0.30, up + 0.020), on(x, s * 0.02, up + 0.016), on(x, -s * 0.08, up + 0.010)], 0.02), 0.0050, 10))
            .with(&bead(&(0..=30).map(|i| on(x + 0.004, s * (0.330 - 0.62 * i as f32 / 30.0), up)).collect::<Vec<_>>(), 0.0035, 0.0065, false))
    };
    b.rides("wiper", wiper(1.0, 0.742, 0.010).with(&wiper(-1.0, 0.722, 0.020)), Finish::Black, 0.9, "canopy");
    ends(b, &skin);
}

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    // two windows in the hood, each sunk a little, with three lamps behind it
    let glass = skin.keep(|p| lamp(p) + 0.012);
    b.sheet("headlamp housing ~", skin.keep(|p| lamp(p) + 0.0005).offset(-0.070).hem(0.004, 0.058, |_| true), Finish::Paint, 2.0, 1.2, &plastic());
    let mut bowls = Mesh::default();
    for (i, k) in [1.0f32, 1.0, 0.8].iter().enumerate() {
        let o = top(0.226, 0.150 + 0.118 * i as f32, -0.030);
        bowls.add(&Mesh::grid(18, 56, |a, t| {
            let (s, c) = (t * TAU).sin_cos();
            let e = (s.abs().powi(4) + c.abs().powi(4)).powf(-0.25);
            o + Vec3::new(0.056 * a * c * e * k, 0.022 * a * s * e - 0.026 * (1.0 - a * a), 0.056 * a * s * e * k)
        })).add(&blob(Vec3::new(0.011, 0.012, 0.011)).moved(o - Vec3::Y * 0.014));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.8, "headlamp housing ~");
    b.rides("headlamp back ~", glass.clone().offset(-0.058), Finish::Silver, 0.2, "headlamp housing ~");
    b.sheet("headlamp ~", glass.clone().offset(-0.006), Finish::LampGlass, 3.0, 0.8, &plastic());
    b.rides("headlamp rim ~", bead(&rim_of(&skin.keep(|p| lamp(p) - 0.001), 160), 0.0024, 0.0016, true), Finish::Black, 0.1, "headlamp housing ~");
    let shade = Mesh::grid(30, 4, |s, t| { let y = 0.090 + 0.350 * s; top(0.278 + 0.010 * t, y, -0.0035) });
    b.rides("headlamp shade ~", shade, Finish::Black, 0.1, "headlamp housing ~");
    // across the nose the groove is black; at its corners it holds a clear lamp
    let nose_band = skin.keep(|p| groove(p).max(r(p).x - 0.226) + 0.0006);
    b.sheet("nose strip", nose_band.keep(|p| r(p).y - 0.527).both().offset(-0.012), Finish::Black, 2.5, 1.6, &plastic());
    let corner = nose_band.drop(|p| r(p).y - 0.530);
    b.sheet("front turn lamp ~", corner.clone().offset(-0.004), Finish::Fluted, 2.5, 0.4, &plastic());
    b.rides("front turn lamp back ~", corner.offset(-0.022), Finish::Silver, 0.1, "front turn lamp ~");
    let post = |f: &dyn Fn(f32) -> Vec3| bead(&(0..=6).map(|i| f(0.3455 + 0.036 * i as f32 / 6.0)).collect::<Vec<_>>(), 0.0030, 0.0015, false);
    b.rides("front turn lamp rim ~", post(&|z| face(0.532, z, -0.002)).with(&post(&|z| side(0.222, z + 0.006, -0.003))), Finish::White, 0.05, "front turn lamp ~");
    b.sheet("front bumper bar", beam(&[c(0.170, -0.50, 0.350), c(0.105, -0.25, 0.350), c(0.095, 0.0, 0.350), c(0.105, 0.25, 0.350), c(0.170, 0.50, 0.350)], 0.014, 0.018), Finish::Under, 1.8, 3.2, &hot());
    let scoop = |k: &[[f32; 2]; 3]| { let p = k.map(|q| side(q[0], q[1], 0.0006)); Mesh::grid(16, 16, |s, t| { let a = p[0].lerp(p[1], s); let q = a.lerp(p[2], t); side(AXLE - q.z, q.y, 0.0006) }) };
    b.rides("brake duct ~", scoop(&[[0.300, 0.318], [0.560, 0.236], [0.470, 0.244]]), Finish::Black, 0.1, "front pan");
    // the tail holds one deep black box: a white plate in the middle, two square pipes each side
    let back = |y: f32, z: f32, d: f32| { let p = stern(y, z, 0.0); Vec3::new(p.x, p.y, p.z + d) };
    let (w, lo, hi) = (BOX[0] - 0.002, BOX[1] + 0.002, BOX[2] - 0.002);
    let deep = |y: f32| c(4.330, y, 0.0).z;
    let mut cave = Mesh::grid(100, 12, |s, t| { let y = (2.0 * s - 1.0) * w; Vec3::new(y, lo + (hi - lo) * t, deep(y)) }).flipped();
    for z in [lo, hi] {
        let wall = Mesh::grid(100, 8, |s, t| { let p = back((2.0 * s - 1.0) * w, z, 0.0); Vec3::new(p.x, p.y, p.z + (deep(p.x) - p.z) * t) });
        cave.add(&if z == lo { wall } else { wall.flipped() });
    }
    for s in [-1.0f32, 1.0] {
        let wall = Mesh::grid(12, 8, |a, t| { let p = back(s * w, lo + (hi - lo) * a, 0.0); Vec3::new(p.x, p.y, p.z + (deep(p.x) - p.z) * t) });
        cave.add(&if s > 0.0 { wall } else { wall.flipped() });
    }
    b.sheet("tail panel", cave, Finish::Black, 2.0, 3.0, &plastic());
    b.rides("number plate", Mesh::block(Vec3::new(0.165, 0.046, 0.003), 0.003).moved(c(4.440, 0.0, 0.494)).with(&rod(c(4.335, 0.10, 0.494), c(4.440, 0.10, 0.494), 0.006)).with(&rod(c(4.335, -0.10, 0.494), c(4.440, -0.10, 0.494), 0.006)), Finish::White, 0.6, "tail panel");
    b.rides("number plate lamp", boxed(c(4.440, 0.0, 0.547), [0.150, 0.006, 0.014], 0.003), Finish::Silver, 0.2, "tail panel");
    let mut squares = Mesh::default();
    for y in [0.262f32, 0.420] {
        let ring = |x: f32, dy: f32, dz: f32| (0..48).map(|i| { let (s, k) = (i as f32 / 48.0 * TAU).sin_cos(); let e = (s.abs().powi(8) + k.abs().powi(8)).powf(-0.125); c(x, y + dy * k * e, 0.496 + dz * s * e) }).collect::<Vec<_>>();
        let (a, z) = (ring(4.345, 0.069, 0.034), ring(4.450, 0.069, 0.034));
        squares.add(&Mesh::grid(48, 6, |s, t| { let i = (s * 48.0).round() as usize % 48; a[i].lerp(z[i], t) }).thick(0.003)).add(&bead(&z, 0.0022, 0.0022, true));
    }
    b.rides("tail pipe trim ~", squares, Finish::Black, 0.8, "tail panel");
    b.sheet("rear bumper bar", beam(&[c(4.200, -0.56, 0.392), c(4.290, -0.30, 0.392), c(4.300, 0.0, 0.392), c(4.290, 0.30, 0.392), c(4.200, 0.56, 0.392)], 0.014, 0.018), Finish::Under, 1.8, 3.2, &hot());
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.200, tail: 4.260,
    high: [0.390, 0.520, 0.660, 0.590], low: [0.335, 0.220, 0.280, 0.400], rail: [0.390, 0.420],
    scuttle: 1.430, wall: 2.520, scuttle_top: [1.360, 0.660, 0.590], wall_top: [2.600, 0.660, 0.730],
    sill: [0.780, 0.215, 0.048], floor: 0.165, tub: [0.330, 0.352], hub: [0.300, 0.322], mass: 105.0,
};

fn legs(w: &[(Mesh, Mesh); 2]) -> [Legs<'_>; 2] {
    let one = |i: usize, axle, x: f32, track, tyre, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track, tyre, inner, arms, top, gas: false, wheel: &w[i].0, nuts: &w[i].1, rim: Finish::White, cap: Finish::Steel };
    [one(0, "front", AXLE, 1.460, FRONT_TYRE, 0.420, [0.425, 0.210], 0.560), one(1, "rear", REAR, 1.330, REAR_TYRE, 0.410, [0.455, 0.265], 0.680)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    // a ring of tube behind the red line, and the canopy lies on it
    let ring = |x: f32| [x, SKIN.line(3, x).x - 0.070, belt(x) + 0.004];
    tube(b, "lip tube ~", &[ring(1.42), ring(1.75), ring(2.10), ring(2.56)], 0.016, 0.018, 3.4);
    tube(b, "lip tube front ~", &[[0.210, 0.420, 0.366], [0.36, 0.640, 0.370], ring(0.62)], 0.014, 0.014, 1.4);
    tube(b, "lip tube rear ~", &[ring(3.84), [4.05, 0.780, 0.455], [4.200, 0.450, 0.462]], 0.014, 0.014, 1.6);
    tube(b, "lip strut ~", &[[2.46, 0.795, 0.250], [2.48, 0.880, 0.420]], 0.016, 0.016, 0.7);
    tube(b, "lip strut front ~", &[[1.46, 0.795, 0.250], [1.45, 0.880, 0.410]], 0.016, 0.016, 0.7);
    tube(b, "canopy arch", &[[2.420, -0.790, 0.650], [2.445, -0.590, 0.852], [2.455, -0.30, 0.892], [2.455, 0.0, 0.898], [2.455, 0.30, 0.892], [2.445, 0.590, 0.852], [2.420, 0.790, 0.650]], 0.018, 0.012, 3.0);
    let along = |x: f32, down: f32| [x, edge(x).x - 0.004, SKIN.top(x, edge(x).x - 0.004) - down];
    tube(b, "canopy rail ~", &[along(1.08, 0.036), along(1.34, 0.032), along(1.62, 0.032), along(1.90, 0.032), along(2.420, 0.036)], 0.011, 0.012, 2.6);
    let f = |x: f32, y: f32| [x, y, SKIN.top(x, y.abs()) - 0.032];
    tube(b, "canopy front bow", &[f(1.080, -0.625), f(0.880, -0.575), f(0.725, -0.460), f(0.692, -0.250), f(0.690, 0.0), f(0.692, 0.250), f(0.725, 0.460), f(0.880, 0.575), f(1.080, 0.625)], 0.012, 0.012, 2.2);
    tube(b, "roll hoop", &[[2.580, -0.760, 0.540], [2.610, -0.580, 0.815], [2.620, 0.0, 0.868], [2.610, 0.580, 0.815], [2.580, 0.760, 0.540]], 0.018, 0.016, 4.2);
    tube(b, "deck rail ~", &[[2.625, 0.575, 0.832], [3.050, 0.580, 0.812], [3.460, 0.575, 0.770], [3.95, 0.540, 0.708], [4.180, 0.440, 0.610]], 0.013, 0.013, 2.4);
    b.sheet("front bumper arm ~", beam(&[c(0.110, 0.300, 0.350), c(0.205, 0.360, 0.350)], 0.012, 0.018), Finish::Under, 1.8, 0.4, &steel);
    b.sheet("rear bumper arm ~", beam(&[c(4.180, 0.380, 0.405), c(4.285, 0.380, 0.394)], 0.012, 0.018), Finish::Under, 1.8, 0.5, &steel);
    let w = [wheel(&FRONT_TYRE, 0.108), wheel(&REAR_TYRE, 0.165)];
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(1.210, -0.32, 0.290), c(1.210, 0.32, 0.290), 0.018).with(&rod(c(1.210, 0.32, 0.290), c(1.150, 0.640, 0.285), 0.007)).with(&rod(c(1.210, -0.32, 0.290), c(1.150, -0.640, 0.285), 0.007)), Finish::Alloy, 6.0, "steering rack");
    mill(b);
    for (n, s) in [("exhaust pipe left", 1.0f32), ("exhaust pipe right", -1.0)] {
        b.lump(n, Mesh::tube(&path(&[c(3.24, s * 0.250, 0.270), c(3.50, s * 0.265, 0.215), c(3.80, s * 0.230, 0.230), c(3.96, s * 0.190, 0.400), c(4.06, s * 0.180, 0.460)], 0.015), 0.027, 16), Finish::Steel, 3.5, "exhaust");
    }
    silencer(b, c(4.110, 0.0, 0.495), 0.340, [0.070, 0.055], &[(-0.420, 0.026), (-0.262, 0.026), (0.262, 0.026), (0.420, 0.026)], c(4.322, 0.0, 0.496));
}

/// The sill inside: a bench of black felt from the seat to the side, at this height.
const BENCH: f32 = 0.408;

fn inside(b: &mut Bench) {
    b.stage = 5;
    // one black shell for each, and pads laid on it in pairs
    let spine = Curve::new(&[[1.630, 0.235], [1.665, 0.300], [1.760, 0.305], [1.900, 0.272], [2.030, 0.238], [2.110, 0.246], [2.170, 0.315], [2.260, 0.470], [2.350, 0.625], [2.400, 0.715], [2.425, 0.790]]);
    let len = spine.len();
    let on = |s: f32, up: f32| {
        let [x, z] = spine.at(s * len);
        let ([a, d], [e, g]) = (spine.at((s - 0.01) * len), spine.at((s + 0.01) * len));
        let n = Vec2::new(-(g - d), e - a).normalize_or_zero();
        Vec2::new(x, z) + n * up
    };
    let mid = 0.300f32;
    let shell = Mesh::grid(70, 24, |s, t| { let q = 2.0 * t - 1.0; let p = on(0.01 + 0.98 * s, -0.016 + 0.030 * ease(0.86, 1.0, q.abs())); c(p.x, mid + 0.248 * q, p.y) }).thick(0.010);
    // a cushion: full in the middle, drawn down to the shell all round, sewn a finger inside its edge
    let pad = |s: [f32; 2], w: [f32; 2], fat: f32, round: f32| {
        Mesh::grid(44, 30, |a, t| {
            let e = |k: f32, p: f32| (1.0 - (2.0 * k - 1.0).abs().powf(p)).max(0.0).powf(0.42);
            let seam = 0.0030 * (-((t - 0.10) / 0.018).powi(2)).exp() + 0.0030 * (-((t - 0.90) / 0.018).powi(2)).exp();
            let up = fat * e(a, round) * e(t, 7.0) - seam;
            let p = on(s[0] + (s[1] - s[0]) * a, up - 0.004);
            c(p.x, mid + w[0] + (w[1] - w[0]) * t, p.y)
        })
    };
    let mut red = pad([0.075, 0.215], [-0.232, 0.232], 0.058, 2.6);
    for w in [[-0.232f32, -0.006], [0.006, 0.232]] {
        red.add(&pad([0.232, 0.445], w, 0.046, 5.0));
        red.add(&pad([0.500, 0.838], w, 0.052, 6.0));
    }
    // the head rolls on a bar of its own
    red.add(&pad([0.862, 0.990], [-0.215, 0.215], 0.085, 2.8));
    b.lump("seat ~", red, Finish::Leather, 8.0, "seat ~");
    b.inner("seat shell ~", shell, Finish::Black, 4.0, "seat ~");
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.450 + 1.050 * s, -0.550 + 1.10 * t); c(x, y, 0.196 + 0.150 * ease(0.040, 0.022, y.abs()) * ease(1.60, 1.75, x)) }), Finish::Carpet, 5.0, "floor");
    b.rides("footwell", Mesh::grid(20, 40, |s, t| c(1.460 - 0.060 * s, -0.730 + 1.46 * t, 0.200 + 0.340 * s)), Finish::Carpet, 1.2, "front bulkhead");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(2.498 + 0.052 * s, (2.0 * t - 1.0) * (0.74 - 0.14 * s), 0.32 + 0.42 * s)), Finish::Carpet, 2.0, 2.2, &grp());
    // the wide sill
    let sill = Curve::new(&[[0.556, 0.200], [0.562, 0.390], [0.576, BENCH], [0.860, BENCH + 0.004], [0.900, 0.420], [0.914, 0.462]]);
    b.sheet("sill trim ~", Mesh::grid(60, 40, |s, t| { let [y, z] = sill.at(sill.len() * t); let x = 1.440 + 1.060 * s; c(x, y, z) }), Finish::Carpet, 2.5, 3.0, &grp());
    let rib = |s: f32, t: f32| { let m = (s.min(1.0 - s) * 0.42).min(t.min(1.0 - t) * 0.20); if m < 0.010 { 0.006 } else { 0.0035 + 0.0018 * (t * 13.0 * TAU).sin().signum() } };
    b.rides("sill mat ~", Mesh::grid(60, 160, |s, t| c(1.985 + 0.420 * s, 0.640 + 0.200 * t, BENCH + 0.002 + rib(s, t))), Finish::Rubber, 0.8, "sill trim ~");
    // a glossy black ball half sunk in each sill, with a nozzle for air in its cap
    let o = c(1.800, 0.735, BENCH - 0.010);
    b.lump("air ball ~", blob(Vec3::new(0.098, 0.088, 0.098)).moved(o).drop(|p| 0.034 - (p - o).with_y(0.0).length() - 1.0 * (o.y + 0.05 - p.y).max(0.0)).with(&turned(o, Vec3::Y, &[[0.0, 0.118], [0.016, 0.118], [0.020, 0.108], [0.020, 0.090]], 60)), Finish::Tube, 1.6, "air ball ~");
    b.inner("air ball nozzle ~", turned(o + Vec3::Y * 0.060, Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.024, 0.034], [0.028, 0.034], [0.028, 0.030], [0.004, 0.022], [0.004, 0.0]], 44), Finish::Black, 0.2, "air ball ~");
    b.inner("air ball keys ~", (0..5).fold(Mesh::default(), |m, i| { let a = TAU * (i as f32 + 0.25) / 5.0; let d = Vec3::new(a.cos() * 0.70, 0.60, a.sin() * 0.70); let p = o + Vec3::new(d.x * 0.090, d.y * 0.096, d.z * 0.090); m.with(&blob(Vec3::new(0.017, 0.006, 0.011)).turned(Quat::from_rotation_y(-a)).moved(p)) }), Finish::Steel, 0.1, "air ball ~");
    // the dashboard: a long shelf up to the glass, a face that leans back to the knees
    let shelf = Curve::new(&[[0.930, 0.640], [1.150, 0.690], [1.350, 0.700], [1.470, 0.686], [1.496, 0.662], [1.482, 0.560], [1.452, 0.480]]);
    let dash = |s: f32, y: f32| { let [x, z] = shelf.at(shelf.len() * s); let low = SKIN.top(x.min(1.40), y.abs().min(0.60)) - 0.045; c(x, y, z.min(low) - 0.010 * (y / 0.6).powi(2)) };
    b.sheet("dash", Mesh::grid(60, 120, |s, t| { let y = 2.0 * t - 1.0; let [x, _] = shelf.at(shelf.len() * s); dash(s, y * (0.500 + 0.210 * ease(0.93, 1.42, x))) }), Finish::Carpet, 3.0, 6.0, &grp());
    // four small dials in the middle, in a long box with a lip over them
    b.lump("instrument panel", boxed(c(1.505, 0.055, 0.622), [0.190, 0.044, 0.032], 0.010).with(&boxed(c(1.532, 0.055, 0.668), [0.194, 0.008, 0.034], 0.006)), Finish::Carpet, 1.6, "instrument panel");
    let spots: Vec<(Vec3, f32)> = (0..4).map(|i| (c(1.5385, 0.190 - 0.090 * i as f32, 0.624), 0.029)).collect();
    let (bright, faces) = dials(&spots, -Vec3::Z);
    b.inner("dial rims", bright, Finish::Steel, 0.2, "instrument panel");
    b.inner("dials", faces, Finish::Dial, 0.2, "instrument panel");
    // the wheel on the right, a black drum behind it, slots for air beside it
    let hub = c(1.715, -mid, 0.590);
    let axis = Vec3::new(0.0, 0.36, -0.933).normalize();
    helm(b, hub, axis, 0.170, 0.0150, &[(PI / 2.0, 0.030), (-PI / 2.0, 0.030), (0.0, 0.030)], 0.034, Finish::Leather, Finish::Alloy, c(1.450, -mid, 0.500), c(1.225, -0.240, 0.300));
    for p in &mut b.parts {
        if p.name == "steering wheel" || p.name == "steering wheel boss" { p.finish = Finish::Rubber; }
    }
    b.inner("steering wheel plate", (0..6).fold(turned(hub - axis * 0.004, axis, &[[0.0, 0.040], [0.003, 0.040], [0.004, 0.036], [0.004, 0.0]], 48), |m, i| { let (s, k) = (TAU * i as f32 / 6.0).sin_cos(); let q = Quat::from_rotation_arc(Vec3::Z, axis); m.with(&turned(hub + q * Vec3::new(0.031 * s, 0.031 * k, -0.002), axis, &[[0.0, 0.0045], [0.0035, 0.004], [0.004, 0.0]], 6)) }), Finish::Black, 0.1, "steering wheel");
    let drum = c(1.560, -mid, 0.545);
    b.lump("column drum", turned(drum, axis, &[[-0.130, 0.0], [-0.130, 0.098], [0.028, 0.098], [0.032, 0.094], [0.032, 0.088], [0.020, 0.086], [0.020, 0.0]], 64), Finish::Black, 1.8, "column drum");
    let stalk = drum + axis * 0.010 + Vec3::new(-0.095, 0.010, 0.0);
    b.inner("column stalk", rod(stalk, stalk + Vec3::new(-0.105, -0.006, -0.030), 0.0045).with(&blob(Vec3::new(0.016, 0.008, 0.008)).moved(stalk + Vec3::new(-0.105, -0.006, -0.030))), Finish::Black, 0.2, "column drum");
    b.rides("dash vent", (0..3).fold(Mesh::default(), |m, i| m.with(&boxed(c(1.425, -0.500 - 0.026 * i as f32, 0.688 - 0.001 * i as f32), [0.0080, 0.006, 0.036], 0.003))), Finish::Silver, 0.2, "dash");
    // one large dial in the side of the footwell, where the right knee points
    let look = Vec3::new(0.62, 0.20, -0.76).normalize();
    let spot = c(1.560, -0.655, 0.510);
    b.lump("speedometer housing", turned(spot, look, &[[-0.090, 0.0], [-0.090, 0.060], [0.000, 0.066], [0.006, 0.066], [0.006, 0.058], [-0.012, 0.055], [-0.012, 0.0]], 56), Finish::Black, 0.8, "speedometer housing");
    let (bright, faces) = dials(&[(spot - look * 0.010, 0.050)], look);
    b.inner("speedometer rim", bright, Finish::Steel, 0.1, "speedometer housing");
    b.inner("speedometer", faces, Finish::Dial, 0.1, "speedometer housing");
    b.rides("pedals", [0.385f32, 0.300, 0.215].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.540, -y, 0.310), [0.026, 0.034, 0.006], 0.004)).with(&rod(c(1.535, -y, 0.310), c(1.440, -y, 0.470), 0.006))), Finish::Alloy, 1.6, "front bulkhead");
    // the lever on the right sill, in a raised block with an open gate; ahead of it a small choke
    let g = c(1.930, -0.605, BENCH + 0.018);
    let mut gate = boxed(g, [0.052, 0.022, 0.095], 0.006);
    gate.add(&rod(g + Vec3::new(0.0, 0.02, 0.01), g + Vec3::new(0.006, 0.150, 0.030), 0.0055)).add(&blob(Vec3::new(0.017, 0.024, 0.017)).moved(g + Vec3::new(0.006, 0.166, 0.032)));
    b.lump("gear lever", gate, Finish::Black, 1.2, "gear lever");
    b.inner("gear gate", (0..5).fold(Mesh::default(), |m, i| m.with(&boxed(g + Vec3::new(0.0, 0.0225, -0.034 + 0.017 * i as f32), [0.030, 0.0015, 0.0035], 0.001))).with(&rod(g + Vec3::new(-0.030, 0.026, 0.066), g + Vec3::new(0.034, 0.030, 0.074), 0.004)), Finish::Steel, 0.1, "gear lever");
    b.rides("canopy catch ~", boxed(c(2.110, 0.594, BENCH + 0.004), [0.013, 0.003, 0.075], 0.003).with(&boxed(c(2.120, 0.594, BENCH + 0.008), [0.006, 0.004, 0.030], 0.003)), Finish::Steel, 0.2, "sill trim ~");
}

fn joints(b: &mut Bench) {
    for l in legs(&[(Mesh::default(), Mesh::default()), (Mesh::default(), Mesh::default())]) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "flank ~", 0.03, 7.0), ("rear body", "flank ~", 0.03, 7.0), ("front body", "front pan", 0.07, 6.0), ("flank ~", "front pan", 0.07, 6.0), ("flank ~", "rear pan", 0.07, 6.0), ("rear body", "rear pan", 0.07, 6.0), ("front pan", "lip tube ~", 0.12, 6.0), ("rear pan", "lip tube ~", 0.12, 6.0),
        ("sill panel ~", "front pan", 0.04, 5.0), ("sill panel ~", "rear pan", 0.04, 5.0), ("sill panel ~", "sill tube ~", 0.10, 6.0),
        ("front body", "front wheel tub ~", 0.12, 6.0), ("rear body", "rear wheel tub ~", 0.12, 6.0), ("flank ~", "lip tube ~", 0.10, 6.0), ("front body", "lip tube front ~", 0.11, 5.0), ("rear body", "lip tube rear ~", 0.13, 5.0), ("rear body", "deck rail ~", 0.07, 6.0), ("rear body", "roll hoop", 0.08, 6.0),
        ("front body", "front upper tube ~", 0.18, 5.0),
        ("lip strut ~", "sill tube ~", 0.07, 24.0), ("lip strut ~", "lip tube ~", 0.06, 24.0), ("lip strut front ~", "sill tube ~", 0.07, 24.0), ("lip strut front ~", "lip tube ~", 0.06, 24.0), ("lip tube front ~", "front lower tube ~", 0.08, 18.0), ("lip tube rear ~", "tail post ~", 0.11, 18.0),
        ("canopy arch", "canopy", 0.06, 7.0), ("canopy rail ~", "canopy", 0.05, 7.0), ("canopy front bow", "canopy", 0.06, 7.0), ("canopy rail ~", "canopy front bow", 0.06, 22.0), ("canopy rail ~", "canopy arch", 0.06, 24.0),
        ("roll hoop", "rear wall upper tube", 0.10, 26.0), ("roll hoop", "lock post ~", 0.13, 26.0), ("deck rail ~", "roll hoop", 0.06, 22.0), ("deck rail ~", "tail crossmember", 0.09, 18.0),
        ("front bumper arm ~", "front lower tube ~", 0.06, 16.0), ("rear bumper arm ~", "rear lower tube ~", 0.09, 16.0), ("bulkhead lining", "engine bulkhead", 0.14, 2.0),
        ("rear quarter glass ~", "rear body", 0.04, 2.0), ("nose strip", "front pan", 0.05, 2.0), ("nose strip", "front bumper bar", 0.10, 2.0), ("tail panel", "rear body", 0.06, 2.0), ("front turn lamp ~", "front pan", 0.05, 1.5),
        ("sill trim ~", "floor", 0.10, 2.0), ("sill trim ~", "sill tube ~", 0.20, 2.0), ("sill trim ~", "lip tube ~", 0.12, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen", "canopy", 0.04, 0.05, 3.0);
    b.weld("door glass ~", "canopy", 0.04, 0.05, 2.5);
    b.weld("headlamp housing ~", "hood", 0.09, 0.08, 1.5);
    b.weld("headlamp ~", "headlamp housing ~", 0.10, 0.08, 1.0);
    b.weld("dash", "scuttle upper tube", 0.16, 0.14, 4.0);
    b.bolt("canopy", "lip tube ~", c(1.760, 0.910, 0.470), 14.0);
    b.bolt("canopy", "lip tube ~", c(2.380, 0.930, 0.475), 14.0);
    b.bolt("canopy front bow", "front upper tube ~", c(1.000, 0.550, 0.620), 10.0);
    b.bolt("canopy arch", "roll hoop", c(2.530, 0.560, 0.840), 12.0);
    b.bolt("hood", "front body", c(0.600, 0.520, 0.600), 8.0);
    b.bolt("hood", "front upper tube ~", c(0.360, 0.380, 0.460), 5.0);
    b.bolt("engine lid", "deck rail ~", c(2.740, 0.540, 0.850), 7.0);
    b.bolt("engine lid", "deck rail ~", c(3.820, 0.530, 0.740), 7.0);
    b.bolt("front bumper bar", "front bumper arm ~", c(0.108, 0.300, 0.350), 16.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.285, 0.380, 0.393), 16.0);
    b.bolt("steering rack", "front lower tube ~", c(1.210, 0.32, 0.260), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(3.050, 0.26, 0.290), 80.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.700, 0.26, 0.330), 80.0);
    b.bolt("radiator ~", "rear lower tube ~", c(2.790, 0.590, 0.350), 6.0);
    b.bolt_once("oil tank", "rear upper tube left", c(3.900, 0.400, 0.600), 8.0);
    b.bolt("fuel tank ~", "sill tube ~", c(1.800, 0.740, 0.240), 14.0);
    b.bolt("fuel tank ~", "sill tube ~", c(2.200, 0.740, 0.240), 14.0);
    b.bolt_once("battery", "front lower tube left", c(0.560, 0.330, 0.350), 8.0);
    b.bolt_once("brake cylinder", "front bulkhead", c(1.380, 0.330, 0.480), 4.0);
    b.bolt("silencer", "tail crossmember", c(4.170, 0.280, 0.550), 6.0);
    b.bolt("seat ~", "floor", c(1.750, 0.300, 0.200), 9.0);
    b.bolt("seat ~", "floor", c(2.110, 0.300, 0.200), 9.0);
    b.bolt_once("instrument panel", "dash", c(1.490, 0.055, 0.640), 3.0);
    b.bolt_once("speedometer housing", "dash", c(1.500, -0.600, 0.520), 3.0);
    b.bolt("air ball ~", "sill trim ~", c(1.800, 0.735, 0.400), 3.0);
    b.bolt_once("gear lever", "sill trim right", c(1.930, -0.605, 0.410), 3.0);
    b.bolt_once("column drum", "dash", c(1.490, -0.300, 0.560), 4.0);
    b.bolt_once("steering column", "scuttle upper tube", c(1.420, -0.300, 0.540), 18.0);
    b.bolt_once("steering column", "front bulkhead", c(1.390, -0.300, 0.440), 16.0);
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
