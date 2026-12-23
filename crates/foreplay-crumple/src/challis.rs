// SPDX-License-Identifier: MPL-2.0
//! Challis: the family's long box of the early two-thousands. Seven seats in three rows, a door
//! that slides on each side, a vee-six lying across under a short sloping hood, and a third row
//! that folds into a well in the floor behind the rear axle.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Helm, Leaf, fold, hot, mild, plastic, poly, smooth_min};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, toughened, turned};
use crate::rig::{Fix, Role};
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "challis",
    trim: Trim { paint: [0.600, 0.450, 0.300], second: [0.500, 0.500, 0.470], metal: 0.62, seats: [0.330, 0.285, 0.230], carpet: [0.215, 0.205, 0.185] },
    weighs: 1982.0,
    drives: Drives { low: false, top_speed: 53.0, to_sixty: 8.6, grip: 0.80, front_drive: 1.0, redline_rpm: 6300.0, drag_area: 1.02, spring: 36_000.0 },
    make,
};

const AXLE: f32 = 0.955;
const REAR: f32 = 3.955;
const CARCASS: Body = Body {
    hull: Hull { skin: body, nose: -0.005 - AXLE, tail: 5.050 - AXLE, wide: 0.960, low: 0.290, high: 1.450 },
    axle: AXLE,
    rear: REAR,
    track: [1.679, 1.679],
    tyre: Tyre { r: 0.338, wide: 0.226, bead: 0.2045, hub: 0.325, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    CARCASS.c(x, y, z)
}

/// The outlines were read off with everything above a metre a little stretched; this takes it out.
const TALL: f32 = 0.920;

/// A height from the outlines, as it is above the road.
fn low(z: f32) -> f32 {
    if z > 1.0 { 1.0 + (z - 1.0) * TALL } else { z }
}

/// A place in the frame of the outlines.
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), if p.y > 1.0 { 1.0 + (p.y - 1.0) / TALL } else { p.y })
}

/// How far the nose falls back toward its corners.
fn plan(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.20, 0.022], [0.41, 0.100], [0.60, 0.195], [0.74, 0.300], [0.82, 0.385], [0.88, 0.475], [0.93, 0.600], [0.965, 0.780]], y.abs())
}

fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.22, 0.480], [0.274, 0.330], [0.307, 0.166], [0.345, 0.115], [0.383, 0.092], [0.486, 0.040], [0.560, 0.010], [0.620, 0.0], [0.660, 0.004], [0.716, 0.022], [0.760, 0.048], [0.806, 0.082], [0.95, 0.180]], z) + plan(y)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.26, 4.800], [0.330, 4.900], [0.373, 4.985], [0.427, 5.030], [0.529, 5.042], [0.590, 5.036], [0.640, 5.006], [0.700, 4.986], [0.767, 4.980], [0.936, 4.969], [1.088, 4.944], [1.206, 4.890], [1.291, 4.842], [1.443, 4.768], [1.601, 4.680], [1.726, 4.590], [1.82, 4.500]], z)
        - 0.052 * (y / 0.88).abs().powf(4.0) - 0.030 * (y / 0.88).powi(2) * ease(1.15, 1.45, z)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.880], [0.300, 0.905], [0.390, 0.928], [0.540, 0.944], [0.717, 0.950], [0.920, 0.950], [1.060, 0.935], [1.130, 0.916], [1.200, 0.892], [1.330, 0.850], [1.430, 0.815], [1.485, 0.794], [1.580, 0.752], [1.700, 0.690], [1.80, 0.630]], z)
        - 0.105 * ease(2.25, 1.45, x) * ease(1.10, 1.36, z) - 0.018 * ease(3.9, 4.8, x) - 0.012 * ease(1.6, 0.8, x) * ease(0.85, 1.0, z)
}

fn roof(x: f32, y: f32) -> f32 {
    glide(&[[1.50, 1.500], [1.657, 1.570], [1.80, 1.630], [1.944, 1.688], [2.158, 1.740], [2.444, 1.786], [2.800, 1.812], [3.156, 1.815], [3.582, 1.806], [4.042, 1.790], [4.359, 1.772], [4.518, 1.760], [4.641, 1.745]], x) - 0.050 * (y.abs() / 0.66).powf(2.6)
}

/// Hood and wings seen from above.
fn deck(x: f32, y: f32) -> f32 {
    let u = x - plan(y) * ease(1.35, 0.20, x);
    glide(&[[-0.20, 0.600], [0.017, 0.716], [0.099, 0.800], [0.200, 0.868], [0.350, 0.938], [0.500, 0.996], [0.650, 1.048], [0.800, 1.096], [0.950, 1.140], [1.100, 1.178], [1.30, 1.215]], u) - 0.062 * (y.abs() / 0.84).powf(4.0) * ease(0.20, 0.60, x)
}

/// The windscreen: how far back it stands.
fn screen_at(y: f32, z: f32) -> f32 {
    let k = (z - 1.149) / 0.441;
    0.985 + 0.815 * k - 0.022 * (k.clamp(0.0, 1.0) * PI).sin() + (0.245 - 0.075 * k.clamp(0.0, 1.0)) * (y / 0.80).powi(2)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    let round = smooth_max(f.max(t), q.y - flank(q.x, q.z), if f > t { 0.050 } else { 0.085 });
    let cabin = smooth_max(q.z - roof(q.x, q.y), (screen_at(q.y, q.z) - q.x) * 0.48, 0.045);
    let top = smooth_min(q.z - deck(q.x, q.y), cabin, 0.012);
    smooth_max(round, top, 0.028 + 0.050 * ease(0.60, 1.40, q.x)).max(0.232 - q.z)
}

const GAP: f32 = 0.0026;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.62 { return 0.1; }
    [(AXLE, 0.420, 0.342), (REAR, 0.408, 0.327)].iter().map(|(x, a, z)| {
        let d = Vec2::new(q.x - x, q.z - z);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

/// Lower edge of the hood, over grille and lamps.
fn lip(y: f32) -> f32 {
    0.8045 + 0.020 * (y.abs() / 0.88).powi(3)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.76 || q.x > 1.30 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, -0.2], [0.900, -0.2], [0.885, 0.400], [0.868, 0.530], [0.843, 0.750], [0.818, 1.050], [0.805, 1.150], [0.770, 1.160], [0.600, 1.055], [0.400, 0.985], [-0.3, 0.940]], 0.010).max(lip(q.y) - q.z)
}

/// From here back it is the wing, in front the bumper cover and the lamp.
fn behind(z: f32) -> f32 {
    glide(&[[0.22, 0.690], [0.300, 0.640], [0.696, 0.612], [0.706, 0.475], [0.732, 0.476], [0.780, 0.510], [0.824, 0.552], [0.95, 0.600]], z)
}

fn mask(p: Vec3) -> f32 {
    let q = r(p);
    (q.x - behind(q.z)).max(q.z - lip(q.y))
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 2.3 || q.z < 1.05 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 1.202], [0.300, 1.197], [0.560, 1.182], [0.775, 1.150], [0.715, 1.250], [0.664, 1.370], [0.626, 1.586], [0.400, 1.606], [-0.3, 1.612]], 0.028)
}

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.381, 0.295], [1.407, 0.558], [1.394, 0.879], [1.392, 1.056], [1.357, 1.204], [1.476, 1.338], [1.691, 1.510], [1.865, 1.642], [1.990, 1.688], [2.200, 1.708], [2.551, 1.719], [2.539, 1.340], [2.517, 1.125], [2.505, 0.914], [2.506, 0.563], [2.506, 0.295]], 0.016).max(pillar(q))
}

/// Inside the outer edge of the screen's pillar.
fn pillar(q: Vec3) -> f32 {
    if q.z < 1.12 || q.x > 2.2 { return -1.0; }
    0.842 - 0.330 * (q.z - 1.118) - q.y
}

fn slide(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.512, 0.295], [2.512, 0.563], [2.511, 0.914], [2.523, 1.125], [2.545, 1.340], [2.557, 1.719], [3.552, 1.712], [3.568, 1.341], [3.575, 1.137], [3.546, 0.917], [3.521, 0.663], [3.486, 0.295]], 0.016)
}

fn front_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.452, 1.092], [2.408, 1.118], [2.440, 1.400], [2.464, 1.664], [2.249, 1.656], [2.052, 1.629], [1.905, 1.571], [1.730, 1.459], [1.605, 1.341], [1.460, 1.196]], 0.018)
}

fn slide_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.572, 1.140], [3.545, 1.142], [3.541, 1.341], [3.528, 1.686], [2.588, 1.684], [2.580, 1.340]], 0.026)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.594, 1.154], [4.319, 1.176], [4.410, 1.206], [4.461, 1.270], [4.473, 1.343], [4.448, 1.509], [4.393, 1.650], [4.315, 1.684], [4.023, 1.690], [3.578, 1.692], [3.590, 1.341]], 0.022)
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.70 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.432, 0.800], [0.600, 0.803], [0.750, 0.809], [0.960, 0.823], [0.960, 0.690], [0.874, 0.694], [0.705, 0.689], [0.508, 0.682], [0.384, 0.683], [0.402, 0.722]], 0.010).max(q.x - behind(q.z) + 0.004)
}

fn grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.632], [0.0, 0.632], [0.178, 0.648], [0.297, 0.673], [0.362, 0.703], [0.392, 0.748], [0.408, 0.800], [-0.3, 0.802]], 0.012)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.5 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.466], [0.496, 0.464], [0.470, 0.415], [0.406, 0.352], [-0.3, 0.351]], 0.012)
}

/// The slots at the corners of the bumper.
fn slot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.7 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.586, 0.452], [0.739, 0.445], [0.700, 0.380], [0.574, 0.370]], 0.012)
}

/// The gate in the tail, glass and all.
fn gate(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.25 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 0.572], [0.479, 0.572], [0.598, 0.581], [0.663, 0.630], [0.712, 0.721], [0.724, 1.084], [0.800, 1.120], [0.806, 1.224], [0.668, 1.716], [0.500, 1.732], [-0.4, 1.740]], 0.012)
}

fn gate_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.25 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.192], [0.400, 1.199], [0.782, 1.226], [0.640, 1.694], [0.400, 1.708], [-0.4, 1.712]], 0.026)
}

/// The number plate's recess.
fn pocket(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.5 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 0.877], [0.186, 0.877], [0.204, 0.930], [0.214, 1.086], [-0.4, 1.086]], 0.012)
}

/// The lamp on the gate, and its other half on the corner of the body.
fn gate_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.5 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.222, 1.080], [0.717, 1.080], [0.713, 0.903], [0.330, 0.903], [0.242, 0.940]], 0.010)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.4 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[4.722, 1.080], [4.664, 1.010], [4.676, 0.930], [4.712, 0.886], [5.200, 0.886], [5.200, 1.080]], 0.012).max(0.729 - q.y)
}

/// The rear bumper's cover.
fn skirt(p: Vec3) -> f32 {
    let q = r(p);
    let top = 0.632 - 0.006 * ease(0.95, 0.70, q.y);
    (q.z - top).max(4.340 - q.x)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let a = arch(p);
    // a soft flare round each arch, a rolled rib low along the doors, a line under the glass
    let lipped = 0.013 * ease(0.075, 0.020, a) * ease(0.50, 0.60, q.x) * ease(4.80, 4.70, q.x) * ease(0.001, 0.008, front_door(p));
    let on = ease(1.455, 1.475, q.x) * ease(3.455, 3.435, q.x) * ease(0.0, 0.006, (front_door(p).min(slide(p))).abs());
    let strip = 0.012 * ease(0.533, 0.543, q.z) * ease(0.586, 0.576, q.z) * on;
    let hip = 0.004 * ease(1.075, 1.045, q.z) * ease(0.990, 1.010, q.z) * ease(1.2, 1.6, q.x) * ease(4.75, 4.5, q.x);
    let track = -0.007 * ease(0.923, 0.929, q.z) * ease(0.967, 0.961, q.z) * ease(3.560, 3.585, q.x) * ease(4.690, 4.670, q.x);
    let roofs = -0.006 * ease(0.020, 0.008, (q.y - 0.575).abs()) * ease(1.95, 2.1, q.x) * ease(4.45, 4.3, q.x) * ease(1.60, 1.68, q.z);
    let mut all = strip + track + roofs + if q.y > 0.6 { lipped + hip } else { 0.0 };
    if q.x > 4.4 {
        all += -0.030 * ease(0.004, -0.010, pocket(p)) + 0.0035 * ease(0.0, -0.004, gate_lamp(p).min(tail_lamp(p)));
    }
    if q.x < 0.85 {
        all += -0.003 * ease(0.014, 0.0, headlamp(p)) - 0.016 * ease(0.022, 0.002, slot(p)) - 0.014 * ease(0.020, 0.002, mouth(p)) + 0.004 * ease(0.490, 0.510, q.z) * ease(0.560, 0.540, q.z) * ease(0.9, 0.7, q.y);
    }
    // two creases run back along the hood from the ends of the grille
    if q.x < 1.1 && q.z > 0.80 {
        let line = 0.400 + 0.250 * ease(0.15, 1.05, q.x);
        all += 0.0055 * ease(-0.045, 0.0, q.y - line) * ease(0.030, 0.0, q.y - line) * ease(0.16, 0.32, q.x);
    }
    all
}

const BONES: Frame = Frame {
    rail: [0.250, 0.530, 0.480],
    box_: [0.046, 0.070, 2.6],
    fire: 1.170,
    cowl: [1.240, 1.060],
    floor: 0.350,
    sill: [1.440, 3.440, 0.830, 0.365],
    kick: 3.420,
    bed: 0.590,
    end: 4.830,
    well: [4.520, 0.260, 0.170],
    tunnel: [0.030, 0.140, 0.0],
    seats: [1.860, 2.300],
    tower: [0.965, 0.610, 0.905],
    brace: [0.330, 0.330, 0.770, 0.640],
    hinge: &[[1.455, 0.370], [1.445, 0.820], [1.400, 1.060]],
    centre: &[[2.508, 0.350], [2.510, 0.900], [2.530, 1.180], [2.552, 1.590]],
    back: &[[3.600, 0.430], [3.650, 0.800], [3.660, 1.100], [3.610, 1.570]],
    pillar: &[[1.330, 1.070], [1.560, 1.270], [1.880, 1.500]],
    gutter: &[[1.890, 1.505], [2.100, 1.560], [2.600, 1.590], [3.500, 1.600], [4.420, 1.605]],
    bows: &[1.900, 2.560, 3.580, 4.400],
    bow_wide: 0.600,
    arch: [0.418, 0.406],
    heavy: 1.22,
};

/// Where the engine lies; only its place and size are used, the six is drawn below.
const ENGINE: Four = Four { at: Vec3::new(-0.110, 0.470, 0.165), across: true, lean: 0.0, size: 1.0, cover: Finish::Alloy, iron: false };

/// A vee-six across the car: two banks of three sixty degrees apart, one toward the radiator and
/// one toward the bulkhead, a broad inlet box on top, belts on the right.
fn six(b: &mut Bench) {
    // out toward the bulkhead, up, and toward the belts
    let v = |back: f32, up: f32, along: f32| ENGINE.at + Vec3::new(-along, up, -back);
    let g = "engine";
    let turn = |m: Mesh| m.map(|p| v(p.x, p.y, p.z));
    let bank = |s: f32, m: Mesh| m.turned(Quat::from_rotation_z(-s * PI / 6.0));
    let mut block = boxed(Vec3::new(0.0, 0.020, 0.0), [0.125, 0.105, 0.205], 0.020);
    let mut heads = Mesh::default();
    let mut covers = Mesh::default();
    let mut bolts = Mesh::default();
    for s in [-1.0f32, 1.0] {
        let z = 0.018 * s;
        block.add(&bank(s, boxed(Vec3::new(0.0, 0.165, z), [0.066, 0.110, 0.185], 0.012)));
        for i in 0..4 {
            block.add(&bank(s, boxed(Vec3::new(0.0, 0.165, z - 0.165 + 0.110 * i as f32), [0.071, 0.095, 0.005], 0.003)));
        }
        heads.add(&bank(s, boxed(Vec3::new(0.0, 0.325, z), [0.080, 0.050, 0.200], 0.010)));
        let lid = Mesh::grid(50, 34, |a, t| {
            let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
            let round = (1.0 - p.abs().powi(14)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(8)).max(0.0).powf(0.4);
            let rib = 0.003 * ((p * 22.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.80, 0.70, w.abs()) * ease(0.92, 0.84, p.abs());
            Vec3::new(0.074 * w, 0.374 + 0.048 * round + rib, z + 0.192 * p)
        });
        covers.add(&bank(s, lid.flipped()));
        for i in 0..3 {
            for t in [-1.0f32, 1.0] {
                bolts.add(&bank(s, turned(Vec3::new(0.066 * t, 0.376, z - 0.150 + 0.150 * i as f32), Vec3::Y, &[[0.0, 0.008], [0.010, 0.008], [0.012, 0.0]], 6)));
            }
        }
    }
    b.lump("engine block", turn(block), Finish::Alloy, 72.0, g);
    b.lump("oil sump", turn(boxed(Vec3::new(0.0, -0.125, 0.0), [0.120, 0.055, 0.190], 0.028)), Finish::Black, 8.0, g);
    b.lump("cylinder heads", turn(heads), Finish::Alloy, 26.0, g);
    b.lump("cam covers", turn(covers), Finish::Black, 4.0, g);
    b.inner("cam cover bolts", turn(bolts), Finish::Steel, 0.4, g);
    // the inlet box over the vee, six runners bending down into it
    let chest = Mesh::sweep(&path(&[v(-0.010, 0.440, -0.180), v(-0.010, 0.440, 0.170)], 0.02), &ellipse(0.115, 0.046, 36), true, false, |_| Vec3::Y, bullet);
    let mut runners = Mesh::default();
    for i in 0..3 {
        let z = -0.125 + 0.125 * i as f32;
        for s in [-1.0f32, 1.0] {
            runners.add(&Mesh::tube(&path(&[v(0.085 * s, 0.452, z), v(0.150 * s, 0.440, z), v(0.125 * s, 0.375, z + 0.01 * s), v(0.060 * s, 0.300, z + 0.018 * s)], 0.01), 0.022, 16));
        }
    }
    b.lump("inlet manifold", chest, Finish::Alloy, 6.5, g);
    b.lump("inlet runners", runners, Finish::Alloy, 4.0, g);
    let ribs = (0..5).fold(Mesh::default(), |m, i| m.with(&boxed(v(-0.010, 0.486, -0.110 + 0.050 * i as f32), [0.004, 0.004, 0.080], 0.003)));
    b.inner("inlet manifold ribs", ribs, Finish::Alloy, 0.3, g);
    b.lump("throttle body", turned(v(-0.010, 0.440, -0.180), Vec3::X, &[[0.0, 0.040], [0.030, 0.040], [0.030, 0.050], [0.045, 0.050], [0.045, 0.036], [0.075, 0.036], [0.075, 0.0]], 36), Finish::Alloy, 1.6, g);
    // spark coils stand in the covers, one to a cylinder
    let coils = (0..6).fold(Mesh::default(), |m, i| { let s = if i < 3 { -1.0 } else { 1.0 }; m.with(&bank(s, boxed(Vec3::new(0.030 * s, 0.424, 0.018 * s - 0.110 + 0.110 * (i % 3) as f32), [0.018, 0.012, 0.028], 0.005))) });
    b.inner("spark coils", turn(coils), Finish::Rubber, 1.2, g);
    // exhaust: a short cast pipe on each side, both into one below
    let mut ex = Mesh::default();
    for s in [-1.0f32, 1.0] {
        for i in 0..3 {
            let z = 0.018 * s - 0.110 + 0.110 * i as f32;
            ex.add(&Mesh::tube(&path(&[v(0.222 * s, 0.240, z), v(0.262 * s, 0.215, z * 0.8), v(0.258 * s, 0.140, z * 0.3)], 0.01), 0.020, 14));
        }
        ex.add(&Mesh::tube(&path(&[v(0.258 * s, 0.150, 0.0), v(0.240 * s, 0.020, -0.010), v(0.190 * s, -0.175, -0.030), v(0.100 + 0.060 * s, -0.205, -0.040)], 0.012), 0.027, 18));
    }
    b.lump("exhaust manifold", ex, Finish::Iron, 9.0, g);
    let drum = |p: Vec3, r: f32, l: f32| turned(p, Vec3::X, &[[0.0, 0.0], [0.0, r * 0.7], [0.012, r], [l - 0.012, r], [l, r * 0.7], [l, 0.0]], 32);
    b.lump("alternator", drum(v(-0.200, 0.290, 0.225), 0.066, 0.140), Finish::Alloy, 6.0, g);
    b.lump("cooling compressor", drum(v(-0.190, -0.040, 0.225), 0.058, 0.170), Finish::Alloy, 6.5, g);
    b.lump("steering pump", drum(v(0.020, 0.360, 0.225), 0.045, 0.080), Finish::Iron, 3.0, g);
    b.lump("starter motor", drum(v(-0.170, 0.060, -0.120), 0.038, 0.140), Finish::Black, 4.0, g);
    b.lump("oil filter", turned(v(-0.120, -0.060, 0.080), Vec3::new(0.0, -0.45, 0.9), &[[0.0, 0.0], [0.0, 0.038], [0.075, 0.039], [0.090, 0.032], [0.092, 0.0]], 32), Finish::White, 0.7, g);
    let wheels = [(0.0f32, 0.0f32, 0.078f32), (-0.190, -0.040, 0.058), (-0.200, 0.290, 0.030), (0.020, 0.360, 0.055), (0.030, 0.180, 0.050)];
    let pulleys = wheels.iter().fold(Mesh::default(), |m, (x, y, r)| m.with(&turned(v(*x, *y, 0.226), -Vec3::X, &[[0.0, 0.0], [0.0, *r], [0.005, r + 0.004], [0.009, r - 0.002], [0.026, r - 0.002], [0.030, r + 0.004], [0.034, *r], [0.034, r * 0.5], [0.026, r * 0.45], [0.026, 0.0]], 40)));
    b.inner("pulleys", pulleys, Finish::Black, 4.0, g);
    let belt: Vec<Vec3> = [(0.0f32, 0.0f32, 0.080f32, -1.2f32, 0.4f32), (0.030, 0.180, 0.052, -0.2, 0.3), (0.020, 0.360, 0.057, 0.1, 1.9), (-0.200, 0.290, 0.032, 1.9, 3.3), (-0.190, -0.040, 0.060, 3.1, 4.6)]
        .iter().flat_map(|(x, y, r, a, z)| (0..=14).map(move |i| { let w = a + (z - a) * i as f32 / 14.0; v(x + r * w.cos(), y + r * w.sin(), 0.244) })).collect();
    b.inner("belt", Mesh::sweep(&crate::kit::resample(&belt, 200), &ellipse(0.0035, 0.011, 10), true, true, |_| Vec3::X, |_| 1.0), Finish::Rubber, 0.4, g);
    b.inner("dipstick", Mesh::tube(&path(&[v(-0.140, 0.020, -0.060), v(-0.215, 0.200, -0.070), v(-0.200, 0.440, -0.075)], 0.012), 0.0042, 8), Finish::Amber, 0.2, g);
}

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let skin = CARCASS.skin(0.0105, press).drop(arch);
    let walls = skin.drop(screen).drop(|p| hood(p) - GAP);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); ((q.y - 0.44 * ((q.x - 0.62) / 0.42).abs()).abs() - 0.035).min((q.x - 0.62).abs() - 0.040) }, [12.0, 7.0]);

    b.stage = 10;
    let front = walls.keep(|p| mask(p) + GAP);
    let cover = front.drop(headlamp).drop(grille).drop(mouth).drop(slot);
    b.sheet("front bumper cover", fold(cover, 0.003, 0.016).both(), Finish::Paint, 3.0, 6.4, &soft);
    nose_fittings(b, &front);

    b.stage = 7;
    let side = walls.drop(|p| mask(p) - GAP);
    let lead = |p: Vec3| { let q = r(p); q.x - glide(&[[0.295, 1.381], [0.558, 1.407], [0.879, 1.394], [1.056, 1.392], [1.130, 1.376]], q.z) };
    let wing = |p: Vec3| lead(p).max(r(p).z - 1.122).max(0.45 - r(p).y);
    b.sheet("front wing ~", fold(side.keep(|p| wing(p) + GAP), 0.002, 0.014), Finish::Paint, 0.8, 4.2, &mild);

    b.stage = 4;
    let shell = side.drop(|p| wing(p) - GAP).drop(|p| front_door(p).min(slide(p)) - GAP).drop(quarter).drop(|p| tail_lamp(p) - 0.001).drop(|p| gate(p) - GAP).drop(|p| skirt(p) - GAP);
    let top = |p: Vec3| 0.585 - r(p).y;
    let up = |p: Vec3| 1.545 - r(p).z;
    b.sheet("roof", fold(shell.keep(|p| -top(p)).keep(up), 0.002, 0.012).both(), Finish::Paint, 0.8, 27.0, &mild);
    b.rides("headlining", skin.keep(|p| -top(p)).keep(|p| up(p).max(2.02 - r(p).x).max(r(p).x - 4.36)).offset(-0.040).both(), Finish::Lining, 4.0, "roof");
    b.sheet("body side ~", fold(shell.keep(|p| top(p).min(1.545 - r(p).z)), 0.002, 0.014), Finish::Paint, 0.8, 21.0, &mild);

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 16.5, 0.0090, true);
    fam::pane(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 6.0, 0.0060, Finish::Smoked, &toughened());
    b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    let edge = |m: Mesh, f: fn(Vec3) -> f32, w: f32| m.keep(move |p| -(f(p) + w));
    b.rides("windscreen black band", edge(skin.keep(screen), screen, 0.036).offset(-0.0065).both(), Finish::Black, 0.1, "windscreen");
    b.rides("quarter glass black band ~", edge(skin.keep(quarter), quarter, 0.040).offset(-0.0065), Finish::Black, 0.1, "quarter glass ~");
    b.sheet("cowl louvre", skin.keep(|p| -hood(p) + GAP).keep(|p| { let q = r(p); (q.x - 1.30).max(0.86 - q.x).max(q.y - 0.790) }).keep(|p| -screen(p)).offset(0.001).both(), Finish::Black, 2.5, 1.5, &soft);
    doors(b, &skin);
    rear(b, &skin, &walls);
}

fn nose_fittings(b: &mut Bench, front: &Mesh) {
    let soft = plastic();
    let on = "front bumper cover";
    b.stage = 9;
    // the lamp: clear glass, a big bowl inboard, a smaller one, amber at the corner
    let lens = front.keep(|p| headlamp(p) + 0.0015);
    b.sheet("headlamp ~", lens.clone().offset(-0.001).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 2.0, &soft);
    let deep = |d: f32| move |p: Vec3| { let k = (headlamp(p) / -0.018).clamp(0.0, 1.0).sqrt(); p + Vec3::new(-0.36, -0.05, -0.93) * (0.012 + d * k) };
    b.rides("headlamp shell ~", lens.clone().map(deep(0.052)), Finish::Steel, 0.7, "headlamp ~");
    let amber = |p: Vec3| { let q = r(p); 0.775 - 0.06 * (q.z - 0.755) - q.y };
    b.rides("turn lamp ~", lens.keep(amber).offset(-0.004), Finish::Amber, 0.2, "headlamp ~");
    let mut bowls = Mesh::default();
    let mut bulbs = Mesh::default();
    for (y, z, s) in [(0.560f32, 0.745f32, 1.0f32), (0.692, 0.750, 0.80)] {
        let m = CARCASS.nose(y, z, -0.040);
        let aim = Vec3::new(0.10, 0.0, 1.0).normalize();
        bowls.add(&turned(m, aim, &[[-0.040, 0.010], [-0.036, 0.024], [-0.020, 0.044 * s], [0.004, 0.055 * s], [0.010, 0.058 * s], [0.008, 0.060 * s]], 56));
        bulbs.add(&turned(m - aim * 0.036, aim, &[[0.0, 0.009], [0.020, 0.009], [0.028, 0.015 * s], [0.034, 0.014 * s], [0.038, 0.0]], 24));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.5, "headlamp ~");
    b.rides("headlamp bulbs ~", bulbs, Finish::Chrome, 0.05, "headlamp ~");

    // grille: a bright frame, four dark bars across, fine uprights behind
    let back = |f: fn(Vec3) -> f32, d: f32| front.keep(move |p| f(p) - 0.004).map(move |p| p - Vec3::Z * d).both();
    let hole = front.keep(grille).both();
    b.rides("grille frame", bead(&rim_of(&hole, 360), 0.0085, 0.0085, true), Finish::Chrome, 0.6, on);
    b.rides("grille backing", back(grille, 0.050), Finish::Black, 0.4, on);
    let span = |z: f32| (0..=60).map(|i| -0.42 + 0.84 * i as f32 / 60.0).filter(|y| grille(CARCASS.nose(*y, z, 0.0)) < 0.002).collect::<Vec<_>>();
    let mut bars = Mesh::default();
    for z in [0.667f32, 0.700, 0.733, 0.766] {
        let l: Vec<Vec3> = span(z).iter().map(|y| CARCASS.nose(*y, z, -0.012)).collect();
        if l.len() > 2 { bars.add(&Mesh::sweep(&l, &ellipse(0.0065, 0.0110, 14), true, false, |_| Vec3::Y, |_| 1.0)); }
    }
    b.rides("grille bars", bars, Finish::Black, 0.8, on);
    let mut posts = Mesh::default();
    for i in -26..=26i32 {
        let y = 0.0150 * i as f32;
        let l: Vec<Vec3> = (0..=16).map(|k| CARCASS.nose(y, 0.634 + 0.166 * k as f32 / 16.0, -0.030)).filter(|p| grille(*p) < 0.002).collect();
        if l.len() > 1 { posts.add(&Mesh::tube(&[l[0], l[l.len() - 1]], 0.0016, 6)); }
    }
    b.rides("grille uprights", posts, Finish::Black, 0.3, on);

    // the mouth: two bars, and a net behind
    b.rides("mouth backing", back(mouth, 0.055), Finish::Black, 0.4, on);
    let mut bars = Mesh::default();
    for (z, w) in [(0.436f32, 0.476f32), (0.408, 0.458), (0.380, 0.428)] {
        bars.add(&Mesh::sweep(&(0..=40).map(|k| CARCASS.nose(w * (k as f32 / 20.0 - 1.0), z, -0.020)).collect::<Vec<_>>(), &ellipse(0.0055, 0.0120, 12), true, false, |_| Vec3::Y, |_| 1.0));
    }
    for i in -6..=6i32 {
        let y = 0.066 * i as f32;
        bars.add(&rod(CARCASS.nose(y, 0.462, -0.024), CARCASS.nose(y, 0.355, -0.024), 0.0032));
    }
    b.rides("mouth bars", bars, Finish::Cladding, 0.8, on);
    b.rides("corner slots ~", front.keep(|p| slot(p) - 0.004).map(|p| p - Vec3::new(0.25, 0.0, 0.97) * 0.032), Finish::Black, 0.3, on);
    let mut bars = Mesh::default();
    for z in [0.430f32, 0.410, 0.390] {
        bars.add(&Mesh::tube(&(0..=10).map(|k| CARCASS.nose(0.584 + 0.128 * k as f32 / 10.0, z, -0.024)).collect::<Vec<_>>(), 0.0032, 8));
    }
    b.rides("corner slot bars ~", bars, Finish::Cladding, 0.1, on);
    b.rides("front plate", boxed(CARCASS.nose(0.0, 0.540, 0.018), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.3, on);
    b.rides("front plate holder", boxed(CARCASS.nose(0.0, 0.540, 0.010), [0.160, 0.084, 0.005], 0.003), Finish::Black, 0.2, on);
    let s = |x: f32, z: f32| CARCASS.side(x, z, 0.004);
    b.rides("side marker ~", Mesh::grid(8, 20, |a, t| { let w = Vec2::from_angle(t * TAU) * a; let p = s(0.700 + 0.032 * w.x.signum() * w.x.abs().powf(0.6), 0.795 + 0.013 * w.y.signum() * w.y.abs().powf(0.6)); p + Vec3::X * 0.003 * (1.0 - a) }), Finish::Amber, 0.05, "front wing ~");

    b.stage = 8;
    fam::bumper(b, &CARCASS, "front", [[0.108, 0.0], [0.185, 0.36], [0.335, 0.61]], 0.525, [0.028, 0.050], 2.0, -0.044, "front rail ~", [0.250, 0.530]);
    b.weld(on, "front wing ~", 0.05, 0.10, 0.8);
    b.weld(on, "headlamp ~", 0.03, 0.08, 1.0);
    b.bolt("headlamp ~", "radiator support", c(0.330, 0.600, 0.740), 1.5);
    b.weld(on, "wheel arch liner ~", 0.09, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.200, 0.300, 0.790), 2.0);
}

fn doors(b: &mut Bench, skin: &Mesh) {
    let leaf = |f: fn(Vec3) -> f32, w: fn(Vec3) -> f32| (skin.keep(move |p| f(p) + GAP).drop(w), skin.keep(w));
    let (s, g) = leaf(front_door, front_window);
    fam::door(b, &CARCASS, Leaf { name: "front door", skin: s, glass: g, x: [1.480, 2.460], z: [0.370, 1.070], kg: [16.0, 4.8], hinge: "hinge post ~", latch: "centre post ~", backward: false, casing: Finish::Moulded, pane: Finish::Pane, winder: false });
    let (s, g) = leaf(slide, slide_window);
    let from = b.parts.len();
    fam::door(b, &CARCASS, Leaf { name: "sliding door", skin: s, glass: g, x: [2.560, 3.500], z: [0.370, 1.100], kg: [19.0, 5.2], hinge: "centre post ~", latch: "rear post ~", backward: false, casing: Finish::Moulded, pane: Finish::Smoked, winder: false });
    // it runs on rollers, not on hinges
    for p in &mut b.parts[from..] {
        p.name = p.name.replace("sliding door hinges", "sliding door rollers");
    }
    let edge = |f: fn(Vec3) -> f32, w: f32| skin.keep(f).keep(move |p| -(f(p) + w)).offset(-0.0065);
    b.rides("sliding door glass black band ~", edge(slide_window, 0.036), Finish::Black, 0.1, "sliding door glass ~");
    // black round the windows: posts of the doors and the corner the mirror stands on
    let posts = skin.keep(|p| { let q = r(p); (front_door(p) + 0.004).max(-front_window(p) + 0.006).max(1.095 - q.z).max((2.405 - q.x).min(q.x - 1.47)) });
    b.rides("front door post cover ~", posts.offset(0.0016), Finish::Black, 0.3, "front door ~");
    let posts = skin.keep(|p| { let q = r(p); (slide(p) + 0.004).max(-slide_window(p) + 0.007).max(1.130 - q.z) });
    b.rides("sliding door post cover ~", posts.offset(0.0016), Finish::Black, 0.3, "sliding door ~");
    for (n, x) in [("front door", 2.350f32), ("sliding door", 2.690)] {
        handle(b, n, x);
    }
    let m = c(1.545, 1.030, low(1.170));
    fam::mirror(b, "front door ~", m, c(1.500, 0.895, low(1.115)), Vec3::new(0.118, 0.074, 0.078), 0.50, Finish::Paint);
    // the slot the rear roller runs in, down the flank to the tail
    let line: Vec<Vec3> = (0..=60).map(|i| CARCASS.side(3.590 + 1.080 * i as f32 / 60.0, 0.945, 0.0)).collect();
    b.rides("sliding door track ~", bead(&line, 0.0035, 0.0125, false), Finish::Black, 0.5, "body side ~");
    b.rides("sliding door lower rail ~", beam(&[c(2.600, 0.800, 0.330), c(3.460, 0.800, 0.330)], 0.018, 0.010), Finish::Under, 1.6, "sill ~");
}

/// A flap handle in the body's colour, let into an oval dish.
fn handle(b: &mut Bench, n: &str, x: f32) {
    let s = |x: f32, z: f32, out: f32| CARCASS.side(x, z, out);
    let on = format!("{n} ~");
    let egg = |a: f32, t: f32, w: f32, h: f32| { let (y, x) = (t * TAU).sin_cos(); [w * a * x.signum() * x.abs().powf(0.75), h * a * y.signum() * y.abs().powf(0.75)] };
    b.rides(&format!("{n} handle dish ~"), Mesh::grid(20, 48, |a, t| { let [u, w] = egg(a, t, 0.108, 0.041); s(x + u, 0.932 + w, 0.0030 * ease(0.86, 0.94, a) * ease(1.0, 0.96, a) + 0.0008) }), Finish::Under, 0.1, &on);
    b.rides(&format!("{n} handle ~"), Mesh::grid(18, 48, |a, t| { let [u, w] = egg(a, t, 0.094, 0.022); s(x + u, 0.941 + w, 0.006 + 0.012 * (1.0 - a.powi(4))) }).hem(0.002, 0.008, |_| true), Finish::Paint, 0.3, &on);
    if n == "front door" {
        b.rides(&format!("{n} lock ~"), turned(s(x + 0.075, 0.903, 0.001), Vec3::X, &[[0.0, 0.009], [0.003, 0.008], [0.004, 0.0]], 24), Finish::Steel, 0.05, &on);
    }
}

fn rear(b: &mut Bench, skin: &Mesh, walls: &Mesh) {
    let (mild, soft) = (mild(), plastic());
    b.stage = 8;
    let g = skin.keep(|p| gate(p) + GAP);
    let metal = g.drop(gate_glass);
    b.sheet("tailgate", fold(metal.clone(), 0.002, 0.016).both(), Finish::Paint, 0.8, 15.0, &mild);
    let ribs = |p: Vec3| (-(gate(p) + 0.070)).min(-(gate_glass(p) - 0.004) + 0.040).min((r(p).y - 0.36).abs() - 0.035).max(gate(p) + 0.014);
    b.sheet("tailgate frame", metal.offset(-0.018).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 9.0, &mild);
    b.weld("tailgate frame", "tailgate", 0.040, 0.045, 4.0);
    fam::pane(b, "rear window", g.keep(gate_glass).both(), "tailgate", 4.0, 9.5, 0.0060, Finish::Smoked, &toughened());
    b.weld("rear window", "tailgate", 0.035, 0.05, 2.0);
    b.rides("rear window black band", g.keep(gate_glass).keep(|p| -(gate_glass(p) + 0.045)).offset(-0.0065).both(), Finish::Black, 0.1, "rear window");
    b.bolt("tailgate", "rear header", c(4.480, 0.420, low(1.690)), 9.0);
    // a lip over the glass, with the high lamp in it
    let lipped = |s: f32, t: f32| {
        let y = 0.605 * (t * 2.0 - 1.0);
        let side = (y / 0.605f32).abs().powi(6);
        let root = CARCASS.top(4.470, y, 0.002);
        let tip = c(4.665 - 0.075 * (y / 0.605).powi(2), y, root.y - 0.004 + 0.004 * side);
        let under = CARCASS.tail(y, low(1.700), 0.003);
        let at = |k: f32| if k < 0.62 { root.lerp(tip, (k / 0.62).powf(0.95)) + Vec3::Y * 0.004 * (k / 0.62 * PI).sin() } else { tip.lerp(under, ((k - 0.62) / 0.38).powf(1.2)) };
        at(s)
    };
    b.rides("roof spoiler", Mesh::grid(28, 80, lipped), Finish::Paint, 2.0, "tailgate");
    b.rides("third brake lamp", boxed(c(4.652, 0.0, lipped(0.62, 0.5).y - 0.017), [0.128, 0.010, 0.006], 0.004), Finish::RedLens, 0.2, "tailgate");

    b.stage = 4;
    b.sheet("tail post ~", { let k: Vec<Vec3> = [[4.780, 0.620], [4.790, 0.850], [4.740, 1.080], [4.620, 1.350], [4.480, 1.560], [4.420, 1.640]].iter().map(|p| c(p[0], CARCASS.wall(p[0], p[1], 0.062), p[1])).collect(); beam(&k, 0.022, 0.028) }, Finish::Under, 1.3, 6.0, &hot());
    for (on, reach, kn) in [("tail wall", 0.16, 8.0), ("body side ~", 0.09, 7.0), ("roof rail ~", 0.12, 8.0), ("rear header", 0.16, 7.0)] {
        b.weld("tail post ~", on, reach, 0.045, kn);
    }
    b.bolt_once("tailgate", "tail wall", c(4.930, 0.0, 0.640), 14.0);

    b.stage = 9;
    // red over all but the lower outer half: that is amber, with a clear block in it
    let g = skin.keep(|p| gate_lamp(p) + 0.002);
    let low_part = |p: Vec3| { let q = r(p); (q.z - 0.976).max(0.352 + 0.30 * (0.976 - q.z) - q.y) };
    let white = |p: Vec3| { let q = r(p); low_part(p).max((q.y - 0.560).abs() - 0.062) };
    b.sheet("tailgate lamp ~", g.clone().offset(0.004).hem(0.002, 0.018, |_| true).drop(low_part), Finish::RedLens, 3.0, 0.9, &soft);
    b.rides("tailgate turn lamp ~", g.keep(low_part).drop(white).offset(0.0035), Finish::Amber, 0.2, "tailgate lamp ~");
    b.rides("tailgate reversing lamp ~", g.keep(white).offset(0.0035), Finish::LampGlass, 0.1, "tailgate lamp ~");
    b.rides("tailgate lamp shell ~", g.map(|p| p - Vec3::Z * -0.022), Finish::Steel, 0.4, "tailgate lamp ~");
    b.weld("tailgate lamp ~", "tailgate", 0.035, 0.07, 1.5);
    let g = skin.keep(|p| tail_lamp(p) + 0.002);
    let low_part = |p: Vec3| r(p).z - 0.976;
    b.sheet("tail lamp ~", g.clone().offset(0.004).hem(0.002, 0.018, |_| true).drop(low_part), Finish::RedLens, 3.0, 0.7, &soft);
    b.rides("tail turn lamp ~", g.keep(low_part).offset(0.0035), Finish::Amber, 0.2, "tail lamp ~");
    b.rides("tail lamp shell ~", g.map(|p| p + Vec3::new(-0.55, 0.0, 0.80) * 0.022), Finish::Steel, 0.3, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.07, 1.5);
    b.rides("rear plate", boxed(CARCASS.tail(0.0, 0.985, -0.024), [0.152, 0.076, 0.0012], 0.001).turned(Quat::IDENTITY), Finish::White, 0.2, "tailgate");
    b.rides("plate lamps", [-0.09f32, 0.09].iter().fold(Mesh::default(), |g, y| g.with(&boxed(CARCASS.tail(*y, 1.066, -0.014), [0.026, 0.006, 0.010], 0.003))), Finish::LampGlass, 0.05, "tailgate");
    b.rides("tailgate handle", Mesh::grid(16, 48, |a, t| { let (y, x) = (t * TAU).sin_cos(); let k = |v: f32| v.signum() * v.abs().powf(0.6); CARCASS.tail(0.105 * a * k(x), 0.709 + 0.034 * a * k(y), 0.010 * (1.0 - a.powi(5)) + 0.001) }).flipped(), Finish::Paint, 0.3, "tailgate");
    b.rides("tailgate handle gap", Mesh::sweep(&(0..=60).map(|i| { let (y, x) = (i as f32 / 60.0 * TAU).sin_cos(); let k = |v: f32| v.signum() * v.abs().powf(0.6); CARCASS.tail(0.106 * k(x), 0.709 + 0.035 * k(y), 0.0012) }).collect::<Vec<_>>(), &ellipse(0.0018, 0.0018, 8), true, true, |_| Vec3::Z, |_| 1.0), Finish::Black, 0.02, "tailgate");
    let (a, e) = (CARCASS.tail(0.0, low(1.205), 0.012), CARCASS.tail(-0.400, low(1.250), 0.014));
    b.rides("rear wiper", turned(a, -Vec3::Z, &[[-0.012, 0.018], [0.014, 0.016], [0.020, 0.0]], 24).with(&Mesh::tube(&[a - Vec3::Z * 0.010, a.lerp(e, 0.5) - Vec3::Z * 0.010, e], 0.0055, 8)).with(&bead(&(0..=12).map(|i| CARCASS.tail(-0.10 - 0.42 * i as f32 / 12.0, low(1.224 + 0.030 * i as f32 / 12.0), 0.010)).collect::<Vec<_>>(), 0.004, 0.006, false)), Finish::Black, 0.5, "tailgate");

    b.stage = 10;
    b.sheet("rear bumper cover", fold(walls.keep(|p| skirt(p) + GAP).drop(|p| gate(p) - GAP), 0.003, 0.014).both(), Finish::Paint, 3.0, 6.8, &soft);
    b.rides("rear bumper step", Mesh::grid(8, 70, |s, t| { let y = 0.580 * (t * 2.0 - 1.0); let p = CARCASS.tail(y, 0.560, 0.002 - 0.050 * s); Vec3::new(p.x, 0.5640 + 0.006 * s + 0.0015 * ((s * 24.0).sin() * 2.0).clamp(-1.0, 1.0), p.z) }).hem(0.002, 0.024, |_| true), Finish::Rubber, 0.6, "rear bumper cover");
    b.stage = 8;
    fam::bumper(b, &CARCASS, "rear", [[4.950, 0.0], [4.935, 0.36], [4.860, 0.64]], 0.480, [0.024, 0.046], 1.8, 0.0, "rear rail ~", [4.840, 0.545]);
    b.weld("rear bumper cover", "rear bumper beam", 0.13, 0.18, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.05, 0.08, 0.8);
    b.rides("fuel door", Mesh::grid(18, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; let k = |v: f32| v.signum() * v.abs().powf(0.7); CARCASS.side(4.500 + 0.080 * k(w.x), 0.800 + 0.075 * k(w.y), 0.0015) }).hem(0.0015, 0.003, |_| true), Finish::Paint, 0.3, "body side left");
    // rails along the roof on four feet, joined by two bars
    let rail = |x: f32| CARCASS.top(x, 0.620, 0.0);
    let mut l = vec![rail(2.700) + Vec3::Y * 0.006, rail(2.780) + Vec3::Y * 0.034];
    l.extend((1..8).map(|i| rail(2.780 + 0.190 * i as f32) + Vec3::Y * 0.042));
    l.extend([rail(4.270) + Vec3::Y * 0.034, rail(4.350) + Vec3::Y * 0.006]);
    let feet = [2.735f32, 3.240, 3.780, 4.315].iter().fold(Mesh::default(), |g, x| g.with(&boxed(rail(*x) + Vec3::Y * 0.012, [0.016, 0.016, 0.050], 0.010)));
    b.rides("roof rack rail ~", Mesh::sweep(&path(&l, 0.02), &ellipse(0.0125, 0.0100, 16), true, false, |_| Vec3::Y, |_| 1.0).with(&feet), Finish::Black, 1.4, "roof");
    b.rides("roof rack bars", [3.150f32, 3.950].iter().fold(Mesh::default(), |g, x| { let p = rail(*x) + Vec3::Y * 0.050; let m = CARCASS.top(*x, 0.0, 0.040); g.with(&Mesh::sweep(&path(&[Vec3::new(-p.x, p.y, p.z), m, p], 0.03), &ellipse(0.018, 0.009, 16), true, false, |_| Vec3::Y, |_| 1.0)) }), Finish::Black, 2.0, "roof");
    let foot = CARCASS.top(2.060, 0.500, 0.0);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.200, -0.230), 0.0026).with(&blob(Vec3::new(0.012, 0.010, 0.024)).moved(foot)), Finish::Black, 0.1, "roof");
    for (n, x, on) in [("front mud flap ~", 1.372f32, "front wing ~"), ("rear mud flap ~", 4.362, "body side ~")] {
        b.rides(n, Mesh::grid(10, 10, |s, t| c(x + 0.02 * s, 0.845 + 0.075 * (t * 2.0 - 1.0), 0.370 - 0.150 * s)).thick(0.004), Finish::Rubber, 0.4, on);
    }
}

/// Engine, axles, wheels and what hangs below.
fn works(b: &mut Bench) {
    let o = &CARCASS;
    b.stage = 4;
    six(b);
    fam::transaxle(b, o, ENGINE, 98.0);
    fam::bay(b, &Bay {
        radiator: c(0.372, 0.0, 0.560),
        half: [0.380, 0.205],
        fans: 2,
        hoses: [ENGINE.at + Vec3::new(0.200, 0.300, 0.200), ENGINE.at + Vec3::new(-0.150, 0.060, 0.150)],
        battery: c(0.560, 0.520, 0.690),
        air: c(0.900, 0.480, 0.790),
        inlet: ENGINE.at + Vec3::new(0.255, 0.440, 0.010),
        booster: c(1.200, 0.380, 0.850),
        washer: c(0.470, -0.700, 0.520),
        coolant: c(0.560, -0.520, 0.740),
        fuses: c(0.800, -0.600, 0.870),
    });
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.930, 0.400, 0.255), c(1.160, 0.400, 0.255)], c(1.180, 0.0, 0.380), 0.150);
    fam::cradle(b, o, [0.500, 1.240], 0.245, 0.430);
    fam::mounts(b, o, &BONES, ENGINE, 1.120, 0.245);
    b.stage = 3;
    fam::rear_links(b, o, &BONES, c(3.960, 0.620, 0.820), 0.140);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.at + Vec3::new(0.040, -0.205, -0.130), c(1.150, 0.0, 0.200), c(1.420, 0.0, 0.270), c(3.150, 0.040, 0.270), c(3.600, 0.120, 0.270), c(3.950, 0.100, 0.250), c(4.250, -0.250, 0.300)], 0.027, Some([c(1.500, 0.0, 0.265), c(1.840, 0.0, 0.265)]), [c(4.330, -0.600, 0.330), c(4.760, -0.600, 0.340)], [0.120, 0.080], &[c(4.750, -0.600, 0.330), c(4.900, -0.610, 0.290), c(5.020, -0.615, 0.275)]);
    fam::tank(b, c(2.860, -0.120, 0.265), [0.480, 0.062, 0.330], c(4.460, 0.870, 0.800), 68.0);
    b.bolt("fuel tank", "rear floor", c(2.860, 0.330, 0.315), 12.0);
    b.bolt("exhaust pipe", "front floor", c(1.560, 0.050, 0.310), 3.0);
    b.bolt_once("silencer", "boot floor", c(4.400, -0.560, 0.410), 3.0);
    let (star, nuts) = fam::star_wheel(7, [0.044, 0.0300, 0.0440], &[[0.0, 0.040], [0.050, 0.041], [0.085, 0.048], [0.120, 0.060], [0.160, 0.072], [0.196, 0.078]], 1.0);
    let cap = turned(Vec3::X * 0.038, Vec3::X, &[[0.0, 0.034], [0.006, 0.0335], [0.010, 0.030], [0.012, 0.0]], 48);
    fam::wheels(b, o, "rear ~ corner", &star, Finish::Silver, &[("nuts", &nuts, Finish::Steel), ("cap", &cap, Finish::Silver)], [12.5, 9.5]);
    b.stage = 5;
    // the thin spare lies under the floor behind the front seats
    let small = Tyre { r: 0.330, wide: 0.135, bead: 0.2045, hub: 0.330, blocks: false }.mesh();
    let (rim, _) = crate::works::steel_wheel(0.2045, 0.055, 8, [0.0230, 0.0110], 5);
    b.lump("spare wheel", small.with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| p * 0.86).moved(c(2.080, -0.420, 0.268)), Finish::Tyre, 15.0, "spare wheel");
    b.bolt_once("spare wheel", "front floor", c(2.080, -0.420, 0.340), 8.0);
}

/// Two chairs, two more behind them, a bench at the back, and a wide dash with the lever on the column.
fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &CARCASS;
    b.stage = 5;
    let seat = Chair { x: 2.080, y: 0.400, h: 0.755, floor: 0.395, wide: 0.265, tall: 0.600, bolster: 0.034, ribs: 0.0, cloth: Finish::Weave };
    // the second row is the same chair again under another name
    let mut extra = Bench { stage: b.stage, ..Bench::default() };
    fam::chair(&mut extra, o, &Chair { x: 3.010, wide: 0.250, tall: 0.570, ..seat });
    fam::chair(b, o, &seat);
    let other = |s: &str| s.replace("front ", "middle ");
    for mut p in extra.parts {
        p.name = other(&p.name);
        p.role = match p.role {
            Role::Lump(g, hard) => Role::Lump(other(&g), hard),
            Role::Rides(on) => Role::Rides(other(&on)),
            sheet => sheet,
        };
        b.parts.push(p);
    }
    for (i, x) in BONES.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.300, 0.405), 12.0);
    }
    for x in [2.800, 3.200] {
        b.bolt("middle seat runners ~", "rear floor", c(x, 0.300, 0.370), 14.0);
    }
    fam::rear_bench(b, o, 3.960, 0.880, [0.440, 0.520, 0.600], &[-0.40, 0.0, 0.40], Finish::Weave);
    b.lump("rear seat legs", [-0.50f32, 0.50].iter().fold(Mesh::default(), |m, y| m.with(&rod(c(3.800, *y, 0.780), c(3.780, *y, 0.605), 0.014)).with(&rod(c(4.140, *y, 0.780), c(4.160, *y, 0.605), 0.014))), Finish::Black, 7.0, "rear seat");
    b.bolt("rear seat legs", "boot floor", c(3.780, 0.500, 0.605), 10.0);
    b.bolt("rear seat legs", "boot floor", c(4.160, 0.500, 0.605), 12.0);
    let pan = |x0: f32, x1: f32, w: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 90, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, w * (t * 2.0 - 1.0)); c(x, y, fam::pan(&BONES, x, y) + 0.018) });
    b.rides("front carpet", pan(1.230, 2.460, 0.785), Finish::Carpet, 13.0, "front floor");
    b.rides("rear carpet", pan(2.470, 3.400, 0.785), Finish::Carpet, 11.0, "rear floor");
    b.rides("load carpet", Mesh::grid(46, 90, |s, t| { let (x, y) = (3.440 + 1.360 * s, 0.590 * (t * 2.0 - 1.0)); c(x, y, 0.612 - 0.165 * ease(0.262, 0.232, Vec2::new(x - 4.520, y).length())) }), Finish::Carpet, 9.0, "boot floor");
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32| Mesh::grid(50, 24, move |s, t| { let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t); c(x, o.wall(x, z, 0.095 + 0.050 * ease(0.62, 0.52, t)), z) });
    b.rides("side casing ~", casing(3.620, 4.720, 0.620, 1.130), Finish::Moulded, 5.5, "body side ~");
    b.rides("sill trim ~", Mesh::grid(50, 10, |s, t| c(1.470 + 1.930 * s, 0.755 + 0.075 * t, 0.440 - 0.012 * (1.0 - t) - 0.03 * (1.0 - t).powi(6))), Finish::Moulded, 1.0, "sill ~");
    let post = |k: &'static [[f32; 2]], w: f32, d: f32| { let l = Curve::new(k); Mesh::grid(30, 8, move |s, t| { let [x, z] = l.at(l.len() * s); let x = x + w * (t - 0.5); c(x, o.wall(x, z, d + 0.012 * (1.0 - (2.0 * t - 1.0).powi(4))), z) }) };
    b.rides("post trim ~", post(&[[2.515, 0.480], [2.520, 0.900], [2.540, 1.180], [2.555, 1.560]], 0.130, 0.090), Finish::Lining, 0.9, "centre post ~");
    b.rides("rear post trim ~", post(&[[3.640, 1.120], [3.640, 1.300], [3.600, 1.560]], 0.110, 0.090), Finish::Lining, 0.6, "rear post ~");
    b.rides("screen pillar trim ~", post(&[[1.420, 1.110], [1.620, 1.290], [1.900, 1.490]], 0.080, 0.082), Finish::Lining, 0.5, "screen pillar ~");

    // the dash: a long shelf under the glass, a hood over the dials, a wide middle that leans back
    b.stage = 5;
    let prof = Curve::new(&[[1.290, 1.070], [1.400, 1.092], [1.560, 1.096], [1.660, 1.084], [1.700, 1.058], [1.704, 1.010], [1.684, 0.950], [1.690, 0.880], [1.680, 0.780], [1.620, 0.700], [1.520, 0.670]]);
    let hump = |y: f32| ease(0.235, 0.165, (y - 0.400).abs());
    let mid = |y: f32| ease(0.200, 0.140, y.abs());
    b.sheet("dash", Mesh::grid(64, 130, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.790 * (t * 2.0 - 1.0);
        let h = hump(y);
        c(x + 0.030 * (y / 0.79).powi(4) + 0.030 * h * ease(1.56, 1.68, x) * ease(1.00, 1.05, z) + 0.030 * mid(y) * ease(1.05, 0.95, z), y, z + 0.046 * h * ease(1.04, 1.09, z) * ease(1.40, 1.54, x))
    }), Finish::Moulded, 3.0, 16.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.520, 0.790, 0.960), 8.0);
    let on = |y: f32, z: f32, d: f32| c(1.690 + d, y, z);
    b.rides("dial panel", boxed(on(0.400, 1.030, 0.050), [0.172, 0.062, 0.010], 0.006), Finish::Black, 0.8, "dash");
    fam::dials(b, "dash", on(0.400, 1.030, 0.0625), Quat::IDENTITY, &[[0.054, 0.002, 0.050], [-0.054, 0.002, 0.050], [0.134, -0.006, 0.027], [-0.134, -0.006, 0.027]]);
    // the hood over them is one low arch
    let arch = |s: f32, t: f32| { let (w, h) = (t * PI).sin_cos(); on(0.400 - h.signum() * h.abs().powf(0.7) * (0.200 - 0.012 * s), 0.985 + 0.125 * w.max(0.0).powf(0.55) - 0.010 * s, 0.010 + 0.105 * s * (0.35 + 0.65 * w)) };
    b.rides("dial hood", Mesh::grid(12, 70, arch).hem(0.005, 0.012, |_| true), Finish::Moulded, 0.9, "dash");
    let face = |y: f32, z: f32, d: f32| c(1.726 + d, y, z);
    b.rides("centre stack", Mesh::grid(30, 24, |s, t| face(0.150 * (t * 2.0 - 1.0), 1.010 - 0.310 * s, -0.004 + 0.006 * (s * PI).sin())).hem(0.004, 0.030, |_| true), Finish::Moulded, 1.4, "dash");
    b.rides("radio", boxed(face(0.0, 0.905, 0.006), [0.100, 0.046, 0.008], 0.004), Finish::Black, 1.8, "dash");
    b.rides("radio display", boxed(face(0.0, 0.930, 0.0145), [0.060, 0.010, 0.001], 0.0008), Finish::Dial, 0.05, "dash");
    let mut keys = Mesh::default();
    for i in 0..6 { keys.add(&boxed(face(-0.052 + 0.021 * i as f32, 0.888, 0.015), [0.0085, 0.006, 0.003], 0.002)); }
    for y in [-0.080f32, 0.080] { keys.add(&turned(face(y, 0.900, 0.014), -Vec3::Z, &[[0.0, 0.013], [0.012, 0.012], [0.014, 0.0]], 28)); }
    b.rides("radio keys", keys, Finish::Steel, 0.2, "dash");
    b.rides("heater panel", boxed(face(0.0, 0.795, 0.006), [0.115, 0.034, 0.006], 0.004), Finish::Black, 0.5, "dash");
    b.rides("heater knobs", [-0.075f32, 0.0, 0.075].iter().fold(Mesh::default(), |m, y| m.with(&turned(face(*y, 0.795, 0.012), -Vec3::Z, &[[0.0, 0.024], [0.006, 0.023], [0.008, 0.018], [0.022, 0.016], [0.024, 0.0]], 32))), Finish::Carpet, 0.4, "dash");
    b.rides("vents", [-0.700f32, -0.070, 0.070, 0.700].iter().fold(Mesh::default(), |m, y| m.with(&fam::vent(if y.abs() < 0.1 { face(*y, 0.985, 0.008) } else { on(*y, 0.985, 0.040) }, [0.058, 0.026], 4))), Finish::Black, 0.8, "dash");
    b.rides("switch panels", [[0.660f32, 0.900], [0.640, 0.840]].iter().fold(Mesh::default(), |m, k| m.with(&boxed(on(k[0], k[1], 0.012), [0.050, 0.024, 0.010], 0.004))), Finish::Black, 0.3, "dash");
    b.rides("passenger vent", fam::vent(on(-0.560, 0.965, 0.016), [0.058, 0.044], 5), Finish::Black, 0.3, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.660 + 0.420 * t, 0.780 + 0.130 * s, 0.003 + 0.008 * (s * PI).sin())).flipped().hem(0.003, 0.008, |_| true), Finish::Moulded, 0.9, "dash");
    // a tray that folds up between the front chairs
    b.rides("centre tray", boxed(c(2.060, 0.0, 0.690), [0.115, 0.014, 0.210], 0.010).with(&rod(c(1.960, 0.0, 0.680), c(1.960, 0.0, 0.390), 0.014)).with(&rod(c(2.160, 0.0, 0.680), c(2.160, 0.0, 0.390), 0.014)).with(&[-0.052f32, 0.052].iter().fold(Mesh::default(), |g, y| g.with(&turned(c(1.930, *y, 0.700), Vec3::Y, &[[0.0, 0.038], [0.008, 0.041], [0.008, 0.036], [0.002, 0.034], [0.002, 0.0]], 32)))), Finish::Moulded, 2.6, "front floor");
    let axis = Vec3::new(0.0, 0.560, -0.830).normalize();
    let hub = c(1.845, 0.400, 0.985);
    fam::helm(b, &Helm { mid: hub, axis, r: 0.192, spokes: &[0.10, PI - 0.10, -1.25, PI + 1.25], pad: [0.086, 0.070], foot: c(1.500, 0.400, 0.760), toe: c(1.310, 0.380, 0.480) });
    // the gear lever comes out of the column on the right
    let k = hub - axis * 0.090;
    b.rides("gear lever", Mesh::tube(&path(&[k + Vec3::new(-0.030, 0.0, 0.0), k + Vec3::new(-0.130, 0.020, -0.010), k + Vec3::new(-0.205, 0.062, -0.030)], 0.012), 0.0085, 12).with(&blob(Vec3::new(0.026, 0.017, 0.017)).moved(k + Vec3::new(-0.220, 0.070, -0.032))), Finish::Black, 0.7, "steering column");
    for p in &mut b.parts {
        match p.name.as_str() {
            "steering wheel" | "steering wheel spokes" => p.finish = Finish::Moulded,
            "steering wheel pad" => p.finish = Finish::Black,
            _ => {}
        }
    }
    b.bolt_once("steering column", "dash", c(1.660, 0.400, 0.860), 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.300, 0.380, 0.500), 5.0);
    fam::pedals(b, "bulkhead", c(1.430, 0.375, 0.560), false);
    b.lump("heater box", boxed(c(1.470, -0.120, 0.800), [0.340, 0.125, 0.095], 0.03).with(&turned(c(1.470, -0.520, 0.800), Vec3::X, &[[0.0, 0.0], [0.0, 0.085], [0.14, 0.085], [0.14, 0.0]], 36)), Finish::Black, 14.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.340, 0.200, 0.800), 5.0);
    b.rides("cabin mirror", boxed(c(1.800, 0.0, 1.400), [0.115, 0.032, 0.012], 0.010).with(&rod(c(1.790, 0.0, 1.415), c(1.740, 0.0, 1.490), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.33f32, 0.33].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.190, 0.085, 0.009], 0.008).turned(Quat::from_rotation_x(-1.15)).moved(c(1.960, *y, 1.545)))), Finish::Lining, 0.9, "roof");
    b.rides("roof lamp", boxed(c(2.200, 0.0, 1.615), [0.070, 0.010, 0.050], 0.008), Finish::LampGlass, 0.2, "roof");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    // the loom runs from the fuse box through the bulkhead and back along the left sill
    let loom = path(&[c(1.330, -0.560, 0.700), c(1.420, -0.700, 0.500), c(1.560, -0.715, 0.440), c(3.420, -0.715, 0.440)], 0.03);
    b.rides("wiring loom", Mesh::tube(&loom, 0.017, 14), Finish::Rubber, 22.0, "rear floor");
    b.rides("rear heater unit", boxed(c(4.430, 0.690, 0.830), [0.075, 0.150, 0.190], 0.03), Finish::Black, 10.0, "body side left");
    fam::belt(b, "front belt ~", "centre post ~", &[sh(2.545, 1.400, 0.112), sh(2.530, 1.000, 0.140), sh(2.510, 0.480, 0.140)]);
    fam::belt(b, "middle belt ~", "body side ~", &[sh(3.640, 1.480, 0.115), sh(3.560, 1.000, 0.170), sh(3.500, 0.560, 0.180)]);
    fam::belt(b, "rear belt ~", "body side ~", &[sh(4.480, 1.460, 0.115), sh(4.380, 1.180, 0.150), sh(4.260, 0.920, 0.190)]);
    let on = |y: f32, z: f32, out: f32| { let p = c(screen_at(y, z), y, low(z)); p + Vec3::new(0.0, 0.86, 0.50) * out };
    b.stage = 9;
    fam::wipers(b, "windscreen", &[
        [on(0.600, 1.120, 0.010), on(0.250, 1.200, 0.024), on(0.560, 1.170, 0.012), on(-0.060, 1.210, 0.012)],
        [on(-0.060, 1.136, 0.010), on(-0.420, 1.200, 0.024), on(-0.140, 1.184, 0.012), on(-0.690, 1.205, 0.012)],
    ]);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("roof", "tail post ~", 0.16, 6.0), ("windscreen", "roof", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 2.5), ("windscreen", "scuttle box", 0.16, 2.5), ("cowl louvre", "scuttle box", 0.16, 1.0),
        ("body side ~", "tail wall", 0.16, 7.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.380, 0.880, 0.900), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.600, 0.800, 0.840), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.080, 0.730 + d, 0.990), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.300, 0.01, 0.830), 7.0);
    b.bolt("radiator", "radiator support", c(0.350, 0.360, 0.740), 4.0);
    b.bolt("radiator", "radiator support", c(0.350, 0.360, 0.380), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.560, 0.600, 0.600), 5.0);
    b.bolt_once("battery tray", "front rail left", c(0.560, 0.530, 0.570), 5.0);
    b.bolt_once("air box", "apron left", c(0.900, 0.560, 0.770), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.400, -0.640, 0.560), 2.0);
    b.bolt_once("coolant bottle", "apron right", c(0.560, -0.590, 0.720), 2.0);
    b.bolt_once("fuse box", "apron right", c(0.800, -0.630, 0.850), 2.0);
    for y in [0.310, 0.450] {
        b.bolt_once("brake booster", "bulkhead", c(1.200, y, 0.850), 9.0);
    }
}

/// Weights of whole parts as sold, where the shared drawings are for a smaller car.
fn heavier(b: &mut Bench) {
    const KG: &[(&str, f32)] = &[
        ("front seat cushion", 13.5), ("front seat back", 13.5), ("middle seat cushion", 13.0), ("middle seat back", 13.0),
        ("front seat runners", 6.0), ("middle seat runners", 6.0), ("rear seat cushion", 14.0), ("rear seat back", 17.0),
        ("engine block", 88.0), ("cylinder heads", 34.0), ("gearbox", 104.0), ("sliding door casing", 9.0), ("front door casing", 6.5),
        ("side casing", 9.0), ("dash", 21.0), ("front carpet", 22.0), ("rear carpet", 19.0), ("load carpet", 14.0), ("headlining", 7.0),
        ("body side", 26.0), ("tailgate", 18.0), ("front wheel", 11.0), ("rear wheel", 11.0),
    ];
    for p in &mut b.parts {
        let plain = p.name.trim_end_matches(" left").trim_end_matches(" right");
        if let Some((_, kg)) = KG.iter().find(|k| k.0 == plain) {
            p.mass = *kg;
        }
    }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &CARCASS, &BONES);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    heavier(&mut b);
    b.done()
}
