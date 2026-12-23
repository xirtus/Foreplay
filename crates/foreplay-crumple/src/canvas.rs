// SPDX-License-Identifier: MPL-2.0
//! Canvas: a boxy little wagon for surfboards and dogs. Upright and wide, grey plastic along its
//! flanks and bumpers, doors that open from the middle like a cupboard with no post between them,
//! a tail that splits into hatch and gate, and a floor one can hose down.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Helm, Leaf, fold, hot, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, cast_wheel, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "canvas",
    trim: Trim { paint: [0.45, 0.47, 0.50], second: [0.105, 0.106, 0.108], metal: 0.60, seats: [0.085, 0.088, 0.100], carpet: [0.110, 0.111, 0.116] },
    weighs: 1530.0,
    drives: Drives { low: false, top_speed: 49.0, to_sixty: 9.4, grip: 0.86, front_drive: 1.0, redline_rpm: 6500.0, drag_area: 1.12, spring: 33_000.0 },
    make,
};

const AXLE: f32 = 0.870;
const REAR: f32 = 3.446;
const CARCASS: Body = Body {
    hull: Hull { skin: body, nose: 0.02 - AXLE, tail: 4.250 - AXLE, wide: 0.905, low: 0.300, high: 1.500 },
    axle: AXLE,
    rear: REAR,
    track: [1.577, 1.582],
    tyre: Tyre { r: 0.353, wide: 0.221, bead: 0.2045, hub: 0.339, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    CARCASS.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.28, 0.070], [0.34, 0.022], [0.44, 0.002], [0.55, 0.004], [0.595, 0.020], [0.625, 0.066], [0.66, 0.078], [0.80, 0.088], [0.92, 0.104], [0.98, 0.130]], z) + 0.150 * (y / 0.85).abs().powf(3.0)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.28, 4.180], [0.38, 4.232], [0.46, 4.250], [0.59, 4.250], [0.635, 4.232], [0.665, 4.165], [0.72, 4.158], [1.04, 4.150], [1.20, 4.122], [1.45, 4.055], [1.65, 3.995], [1.80, 3.945]], z) - 0.055 * (y / 0.85).abs().powf(3.6)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.28, 0.858], [0.42, 0.882], [0.60, 0.892], [0.90, 0.893], [1.06, 0.884], [1.20, 0.862], [1.40, 0.815], [1.65, 0.748], [1.80, 0.705]], z) - 0.046 * ease(1.25, 0.20, x) - 0.012 * ease(3.2, 4.2, x)
}

fn roof(x: f32, y: f32) -> f32 {
    glide(&[[1.40, 1.640], [1.60, 1.690], [1.85, 1.732], [2.20, 1.766], [2.70, 1.784], [3.20, 1.776], [3.60, 1.748], [4.10, 1.690]], x) - 0.040 * (y.abs() / 0.70).powf(2.6)
}

/// Hood and wings seen from above.
fn deck(x: f32, y: f32) -> f32 {
    glide(&[[0.05, 0.930], [0.14, 0.966], [0.25, 0.992], [0.45, 1.030], [0.75, 1.077], [1.05, 1.118], [1.35, 1.150]], x) - 0.034 * (y.abs() / 0.80).powf(3.2)
}

fn screen_at(y: f32, z: f32) -> f32 {
    let k = (z - 1.145) / 0.50;
    1.105 + 0.430 * k - 0.022 * (k.clamp(0.0, 1.0) * PI).sin() + 0.095 * (y / 0.78).abs().powf(2.4)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    let round = smooth_max(f.max(t), q.y - flank(q.x, q.z), if f > t { 0.12 } else { 0.085 });
    let cabin = smooth_max(q.z - roof(q.x, q.y), (screen_at(q.y, q.z) - q.x) * 0.76, 0.050);
    let top = smooth_min(q.z - deck(q.x, q.y), cabin, 0.012);
    smooth_max(round, top, if q.x < 1.0 { 0.055 } else { 0.080 }).max(0.27 - q.z)
}

const GAP: f32 = 0.0026;
const ARCH: f32 = 0.408;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 0.1; }
    [AXLE, REAR].iter().map(|x| {
        let d = Vec2::new(q.x - x, q.z - 0.352);
        if d.y > 0.0 { d.length() - ARCH } else { d.x.abs() - ARCH + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.90 || q.x > 1.3 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 0.118], [0.30, 0.124], [0.52, 0.152], [0.660, 0.205], [0.715, 0.330], [0.742, 0.700], [0.758, 1.120], [0.40, 1.066], [-0.3, 1.052]], 0.010)
}

/// Front and side in one plastic moulding, back to the wing.
fn mask(p: Vec3) -> f32 {
    let q = r(p);
    q.x - (0.400 - 0.060 * ease(0.62, 0.90, q.z))
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.85 || q.z < 1.05 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 1.148], [0.40, 1.156], [0.752, 1.176], [0.655, 1.636], [0.40, 1.655], [-0.3, 1.660]], 0.030)
}

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.432, 0.478], [1.398, 0.700], [1.352, 0.960], [1.312, 1.170], [1.690, 1.600], [1.790, 1.652], [2.364, 1.676], [2.386, 1.200], [2.398, 0.478]], 0.022)
}

fn rear_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.404, 0.478], [2.392, 1.200], [2.370, 1.676], [3.010, 1.670], [3.062, 1.200], [3.060, 0.960], [3.000, 0.740], [2.905, 0.560], [2.850, 0.478]], 0.022)
}

fn front_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.505, 1.188], [2.292, 1.196], [2.282, 1.606], [1.795, 1.592], [1.505, 1.270]], 0.042)
}

fn rear_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    square(Vec2::new(q.x, q.z), [2.488, 1.200], [2.944, 1.608], 0.055)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.108, 1.205], [4.035, 1.205], [3.925, 1.622], [3.062, 1.640]], 0.016)
}

/// Grey over the side windows, from the pillars to the tail.
fn brow(p: Vec3) -> f32 {
    let q = r(p);
    let low = glide(&[[1.10, 1.050], [1.30, 1.142], [1.69, 1.590], [1.80, 1.645], [2.40, 1.670], [3.02, 1.664], [3.08, 1.644], [4.10, 1.620]], q.x);
    (low - q.z).max(0.560 + 0.10 * ease(1.75, 1.45, q.x) - q.y)
}

/// Plastic along the flanks: over the arches, along the sills, and up behind the rear door.
fn clad(p: Vec3) -> f32 {
    let q = r(p);
    let top = if q.x < 2.0 { glide(&[[0.30, 0.898], [1.36, 0.926]], q.x) } else { glide(&[[2.9, 0.985], [4.2, 0.985]], q.x) };
    let near = if q.x < 2.0 { q.x - 1.90 } else { 2.60 - q.x };
    (q.z - top).max(near).min(q.z - 0.470)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { return 1.0; }
    square(Vec2::new(q.y + 0.9 * (4.13 - q.x).max(0.0), q.z), [0.742, 0.742], [1.080, 1.055], 0.016)
}

fn gate(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.728, 0.668], [0.728, 1.112], 0.016)
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.118], [0.775, 1.118], [0.672, 1.674], [-0.4, 1.690]], 0.018)
}

fn hatch_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.176], [0.718, 1.176], [0.630, 1.608], [-0.4, 1.622]], 0.040)
}

/// How far round the front corner.
fn round(q: Vec3) -> f32 {
    q.y + 0.75 * (q.x - 0.10).max(0.0)
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.45 { return 1.0; }
    poly(Vec2::new(round(q), q.z), &[[0.476, 0.706], [0.930, 0.716], [0.948, 0.884], [0.462, 0.882]], 0.028)
}

fn upper_grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.3 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.770], [0.300, 0.770], [0.345, 0.888], [-0.3, 0.896]], 0.014)
}

fn lower_grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.3 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.400, 0.482], [0.400, 0.606], 0.012) }
}

fn fog(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { 1.0 } else { Vec2::new((q.y - 0.632) * 0.90, q.z - 0.470).length() - 0.056 }
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let lip = 0.015 * ease(0.078, 0.050, arch(p)) * ease(0.30, 0.36, q.z);
    // the masks of lamps and grille stand proud; ribs run along the roof
    let rib = -0.005 * [0.20f32, 0.42].iter().map(|y| ease(0.020, 0.008, (q.y - y).abs())).sum::<f32>() * ease(1.70, 1.86, q.x) * ease(3.86, 3.70, q.x) * ease(1.60, 1.70, q.z);
    let frame = 0.009 * ease(0.040, 0.028, upper_grille(p));
    let side = -0.006 * ease(0.472, 0.462, q.z) * ease(0.6, 0.7, q.y) * ease(1.25, 1.35, q.x) * ease(3.05, 2.95, q.x);
    lip + rib + frame + side
}

const BONES: Frame = Frame {
    rail: [0.150, 0.500, 0.505],
    box_: [0.048, 0.075, 3.8],
    fire: 0.985,
    cowl: [1.150, 1.108],
    floor: 0.385,
    sill: [1.360, 2.960, 0.815, 0.405],
    kick: 3.060,
    bed: 0.620,
    end: 4.085,
    well: [3.700, 0.270, 0.120],
    tunnel: [0.040, 0.130, 0.0],
    seats: [1.830, 2.240],
    tower: [0.890, 0.590, 0.945],
    brace: [0.300, 0.370, 0.905, 0.690],
    hinge: &[[1.335, 0.410], [1.300, 0.800], [1.235, 1.090]],
    centre: &[],
    back: &[[3.030, 0.420], [3.125, 0.780], [3.115, 1.200], [3.060, 1.640]],
    pillar: &[[1.205, 1.080], [1.400, 1.330], [1.640, 1.600]],
    gutter: &[[1.620, 1.590], [1.850, 1.660], [2.400, 1.690], [3.060, 1.685], [3.880, 1.640]],
    bows: &[1.660, 2.300, 3.020, 3.880],
    bow_wide: 0.650,
    arch: [0.402, 0.402],
    heavy: 1.12,
};

const ENGINE: Four = Four { at: Vec3::new(-0.130, 0.490, 0.120), across: true, lean: 0.12, size: 1.08, cover: Finish::Black, iron: false };

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let skin = CARCASS.skin(0.0105, press).drop(arch);
    let walls = skin.drop(screen).drop(|p| hood(p) - GAP);
    b.stage = 9;
    let lid = skin.keep(|p| hood(p) + GAP);
    fam::lid(b, "hood", lid, hood, |p| { let q = r(p); ((q.y - 0.42 * ((q.x - 0.62) / 0.42).abs()).abs() - 0.035).min((q.x - 0.62).abs() - 0.040) }, [10.5, 6.0]);

    // nose: one big grey moulding with everything let into it
    b.stage = 10;
    let front = walls.keep(|p| mask(p) + GAP).keep(|p| p.y - 1.08);
    let cover = front.drop(headlamp).drop(upper_grille).drop(lower_grille).drop(fog);
    b.sheet("front bumper cover", fold(cover, 0.003, 0.016).both(), Finish::Second, 3.0, 9.0, &soft);
    nose_fittings(b, &front);

    // wings: paint above, plastic below
    b.stage = 7;
    let side = walls.drop(|p| mask(p) - GAP);
    let lead = |p: Vec3| { let q = r(p); q.x - glide(&[[0.40, 1.432], [0.70, 1.398], [0.96, 1.352], [1.17, 1.312]], q.z) };
    let wing = side.keep(|p| lead(p) + GAP).keep(|p| (r(p).z - 1.165).max(r(p).x - 1.5)).keep(|p| 0.45 - r(p).y);
    b.sheet("front wing ~", fold(wing.clone(), 0.002, 0.014), Finish::Paint, 0.8, 3.6, &mild);
    b.rides("front wing cladding ~", fold(wing.keep(clad).offset(0.0045), 0.003, 0.004), Finish::Second, 2.2, "front wing ~");

    // everything behind the doors, up into the roof
    b.stage = 4;
    let shell = side.drop(|p| lead(p).max(r(p).z - 1.165) - GAP).drop(|p| front_door(p).min(rear_door(p)) - GAP).drop(quarter).drop(|p| tail_lamp(p) - 0.001).drop(|p| gate(p).min(hatch(p)) - GAP);
    let top = |p: Vec3| 0.560 + 0.10 * ease(1.75, 1.45, r(p).x) - r(p).y;
    let lid = shell.keep(|p| -top(p)).keep(|p| 1.55 - p.y);
    b.sheet("roof", fold(lid, 0.002, 0.012).both(), Finish::Paint, 0.8, 20.0, &mild);
    b.rides("headlining", skin.keep(|p| -top(p)).keep(|p| (1.55 - p.y).max(1.72 - r(p).x).max(r(p).x - 3.84)).offset(-0.036).both(), Finish::Lining, 3.0, "roof");
    let flankside = shell.keep(top).drop(|p| (r(p).z - 0.655).max(3.85 - r(p).x));
    let rail = flankside.keep(brow);
    b.sheet("body side ~", fold(flankside.clone(), 0.002, 0.014), Finish::Paint, 0.8, 17.0, &mild);
    b.rides("roof side trim ~", rail.offset(0.0045).hem(0.003, 0.004, |_| true), Finish::Second, 2.2, "body side ~");
    let grey = flankside.keep(clad).keep(|p| -brow(p));
    b.rides("sill cladding ~", fold(grey.keep(|p| r(p).x - 2.88).offset(0.0045), 0.003, 0.004), Finish::Second, 2.6, "body side ~");
    b.rides("rear wing cladding ~", fold(grey.keep(|p| 2.885 - r(p).x).offset(0.0045), 0.003, 0.004), Finish::Second, 2.6, "body side ~");

    // the glass
    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 14.5, 0.0100, true);
    fam::glaze(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 5.2, 0.0070, false);
    b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    let edge = |m: Mesh, f: fn(Vec3) -> f32| m.keep(move |p| -(f(p) + 0.036));
    b.rides("windscreen black band", edge(skin.keep(screen), screen).offset(-0.0065).both(), Finish::Black, 0.1, "windscreen");
    b.rides("quarter glass black band ~", edge(skin.keep(quarter), quarter).offset(-0.0065), Finish::Black, 0.1, "quarter glass ~");
    b.sheet("cowl louvre", skin.keep(|p| { let q = r(p); (-hood(p) + GAP).max(q.x - 1.32).max(1.02 - q.x).max(q.y - 0.74).max(-screen(p)) }).offset(0.001).both(), Finish::Black, 2.5, 1.2, &soft);
    doors(b, &skin);
    rear(b, &skin, &walls);
}

fn nose_fittings(b: &mut Bench, front: &Mesh) {
    let soft = plastic();
    let on = "front bumper cover";
    b.stage = 9;
    let cover = front.keep(|p| headlamp(p) + 0.0015);
    let amber = |p: Vec3| 0.846 - round(r(p));
    b.sheet("headlamp ~", cover.clone().offset(-0.001).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 1.6, &soft);
    let deep = |d: f32| move |p: Vec3| { let k = (headlamp(p) / -0.020).clamp(0.0, 1.0).sqrt(); p + Vec3::new(-0.30, -0.04, -0.95) * (0.008 + d * k) };
    b.rides("headlamp shell ~", cover.drop(amber).map(deep(0.055)), Finish::Steel, 0.6, "headlamp ~");
    b.rides("turn lamp ~", cover.keep(amber).map(deep(0.018)), Finish::Amber, 0.2, "headlamp ~");
    let m = c(0.165, 0.628, 0.795);
    b.rides("headlamp bowl ~", turned(m, Vec3::Z, &[[-0.050, 0.010], [-0.046, 0.026], [-0.028, 0.055], [0.004, 0.076], [0.010, 0.080], [0.008, 0.083]], 60), Finish::Mirror, 0.4, "headlamp ~");
    b.rides("headlamp bulb ~", turned(m - Vec3::Z * 0.048, Vec3::Z, &[[0.0, 0.010], [0.026, 0.010], [0.034, 0.018], [0.040, 0.017], [0.046, 0.0]], 24), Finish::Chrome, 0.05, "headlamp ~");
    b.rides("headlamp flutes ~", (0..11).fold(Mesh::default(), |g, i| { let y = 0.530 + 0.018 * i as f32; let p = |z: f32| CARCASS.nose(y, z, -0.006); g.with(&Mesh::tube(&(0..=6).map(|k| p(0.735 + 0.120 * k as f32 / 6.0)).collect::<Vec<_>>(), 0.0013, 6)) }), Finish::LampGlass, 0.05, "headlamp ~");

    // honeycomb above, bars below, fog lamps in their cups
    let back = |f: fn(Vec3) -> f32, d: f32| front.keep(move |p| f(p) - 0.004).map(move |p| p - Vec3::Z * d).both();
    b.rides("upper grille backing", back(upper_grille, 0.040), Finish::Black, 0.3, on);
    let mut mesh = Mesh::default();
    let (w, h) = (0.0215f32, 0.0150f32);
    for i in -16..=16 {
        for j in 0..9 {
            let (y, z) = (w * i as f32 + if j % 2 == 0 { 0.0 } else { w * 0.5 }, 0.772 + h * j as f32);
            let p = |dy: f32, dz: f32| { let q = CARCASS.nose(y + dy, z + dz, -0.016); (upper_grille(q) < 0.004).then_some(q) };
            for (u, v) in [(-0.5f32, 0.0f32), (0.5, 0.0)] {
                if let (Some(a), Some(e)) = (p(0.0, h * 0.62), p(w * u, h * 0.24 + v)) { mesh.add(&Mesh::tube(&[a, e], 0.0021, 6)); }
            }
            if let (Some(a), Some(e)) = (p(w * 0.5, h * 0.24), p(w * 0.5, -h * 0.30)) { mesh.add(&Mesh::tube(&[a, e], 0.0021, 6)); }
        }
    }
    b.rides("upper grille mesh", mesh, Finish::Black, 0.6, on);
    let rim = rim_of(&front.keep(upper_grille).both(), 240);
    b.rides("upper grille rim", bead(&rim, 0.0045, 0.0045, true), Finish::Second, 0.2, on);
    b.rides("lower grille backing", back(lower_grille, 0.055), Finish::Black, 0.4, on);
    let bars = (0..4).fold(Mesh::default(), |g, i| g.with(&bead(&(0..=30).map(|k| CARCASS.nose(0.398 * (k as f32 / 15.0 - 1.0), 0.500 + 0.029 * i as f32, -0.020)).collect::<Vec<_>>(), 0.010, 0.0042, false)));
    let posts = (0..7).fold(Mesh::default(), |g, i| { let y = -0.33 + 0.11 * i as f32; g.with(&rod(CARCASS.nose(y, 0.484, -0.026), CARCASS.nose(y, 0.604, -0.030), 0.0032)) });
    b.rides("lower grille", bars.with(&posts), Finish::Second, 0.8, on);
    let f = c(0.082, 0.632, 0.470);
    let aim = Vec3::new(0.14, 0.0, 0.99).normalize();
    b.rides("fog lamp cup ~", turned(f, aim, &[[-0.030, 0.034], [-0.010, 0.044], [0.020, 0.055], [0.046, 0.062]], 48).flipped(), Finish::Second, 0.2, on);
    b.rides("fog lamp ~", turned(f - aim * 0.012, aim, &[[-0.030, 0.0], [-0.024, 0.016], [-0.004, 0.038], [0.000, 0.040]], 40).flipped(), Finish::Mirror, 0.2, on);
    b.rides("fog lamp glass ~", turned(f - aim * 0.012, aim, &[[0.000, 0.040], [0.007, 0.034], [0.011, 0.0]], 40), Finish::LampGlass, 0.2, on);
    b.rides("front plate", boxed(c(-0.010, 0.0, 0.440), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.3, "front bumper beam");
    b.rides("front plate holder", boxed(c(-0.003, 0.0, 0.440), [0.160, 0.084, 0.006], 0.003), Finish::Black, 0.2, "front bumper beam");
    let mark = |x: f32| Mesh::grid(12, 14, move |s, t| { let k = s - 0.5; CARCASS.side(x + 0.110 * k, 0.822 + (0.026 + 0.012 * k) * (t * 2.0 - 1.0), 0.006 + 0.006 * (1.0 - (2.0 * k).powi(6)) * (1.0 - (2.0 * t - 1.0).powi(6))) });
    b.rides("side marker ~", mark(0.500), Finish::AmberLens, 0.1, "front wing ~");
    b.rides("side marker back ~", mark(0.500).offset(-0.005), Finish::Amber, 0.05, "front wing ~");
    b.stage = 8;
    fam::bumper(b, &CARCASS, "front", [[0.090, 0.0], [0.108, 0.40], [0.170, 0.66]], 0.500, [0.026, 0.052], 1.8, -0.046, "front rail ~", [0.150, 0.500]);
    b.weld(on, "front wing ~", 0.05, 0.10, 0.8);
    b.weld(on, "headlamp ~", 0.03, 0.08, 1.0);
    b.bolt("headlamp ~", "radiator support", c(0.260, 0.600, 0.850), 1.5);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.180, 0.400, 0.915), 2.0);
}

fn doors(b: &mut Bench, skin: &Mesh) {
    let leaf = |f: fn(Vec3) -> f32, w: fn(Vec3) -> f32| (skin.keep(move |p| f(p) + GAP).drop(w), skin.keep(w));
    let (s, g) = leaf(front_door, front_window);
    fam::door(b, &CARCASS, Leaf { name: "front door", skin: s, glass: g, x: [1.440, 2.355], z: [0.500, 1.165], kg: [13.0, 4.2], hinge: "hinge post ~", latch: "rear door ~", backward: false, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    let (s, g) = leaf(rear_door, rear_window);
    fam::door(b, &CARCASS, Leaf { name: "rear door", skin: s, glass: g, x: [2.440, 2.990], z: [0.560, 1.165], kg: [11.0, 2.6], hinge: "rear post ~", latch: "", backward: true, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    // the rear door carries the post the other cars have between the doors, pinned top and bottom
    let at = |x: f32, z: f32| c(x, CARCASS.wall(x, z, 0.040), z);
    b.sheet("rear door post ~", beam(&[at(2.445, 0.500), at(2.440, 0.900), at(2.432, 1.250), at(2.420, 1.640)], 0.016, 0.022), Finish::Under, 1.8, 5.5, &hot());
    b.weld("rear door post ~", "rear door ~", 0.065, 0.06, 8.0);
    b.bolt("rear door post ~", "sill ~", at(2.445, 0.500), 18.0);
    b.bolt("rear door post ~", "roof rail ~", at(2.420, 1.640), 16.0);
    // both handles share one black cup over the joint
    let cup = Mesh::grid(26, 50, |a, t| {
        let (sn, cs) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.55);
        CARCASS.side(2.392 + 0.118 * a * f(cs), 0.985 + 0.040 * a * f(sn), 0.0045 - 0.003 * a.powi(8))
    });
    b.rides("front door cup ~", cup.keep(|p| r(p).x - 2.388), Finish::Black, 0.2, "front door ~");
    b.rides("rear door cup ~", cup.keep(|p| 2.394 - r(p).x), Finish::Black, 0.2, "rear door ~");
    let bar = |x0: f32, x1: f32| Mesh::sweep(&path(&[CARCASS.side(x0, 0.985, 0.004), CARCASS.side(x0 + (x1 - x0) * 0.18, 0.985, 0.022), CARCASS.side(x0 + (x1 - x0) * 0.85, 0.985, 0.024), CARCASS.side(x1, 0.985, 0.010)], 0.006), &ellipse(0.0065, 0.0125, 14), true, false, |_| Vec3::Y, |_| 1.0);
    b.rides("front door handle ~", bar(2.282, 2.384), Finish::Black, 0.3, "front door ~");
    let m = CARCASS.side(1.560, 1.265, 0.155);
    fam::mirror(b, "front door ~", m, CARCASS.side(1.520, 1.222, -0.004), Vec3::new(0.105, 0.072, 0.082), 0.46, Finish::Black);
    let k = CARCASS.side(3.092, 1.290, 0.008);
    b.rides("quarter glass hinge ~", boxed(k, [0.010, 0.052, 0.016], 0.007), Finish::Black, 0.2, "body side ~");
}

fn rear(b: &mut Bench, skin: &Mesh, walls: &Mesh) {
    let (mild, soft) = (mild(), plastic());
    b.stage = 8;
    let g = skin.keep(|p| gate(p) + GAP);
    fam::lid(b, "drop gate", g, gate, |p| (r(p).y - 0.30).abs() - 0.035, [8.5, 5.0]);
    let h = skin.keep(|p| hatch(p) + GAP);
    b.sheet("tailgate", fold(h.drop(hatch_glass), 0.002, 0.016).both(), Finish::Second, 0.8, 7.5, &mild);
    fam::glaze(b, "rear window", h.keep(hatch_glass).both(), "tailgate", 4.0, 8.0, 0.0080, false);
    b.weld("rear window", "tailgate", 0.035, 0.05, 2.0);
    b.bolt("tailgate", "rear header", c(3.960, 0.420, 1.690), 9.0);
    b.bolt_once("tailgate", "drop gate frame", c(4.130, 0.0, 1.110), 7.0);
    b.stage = 4;
    b.sheet("tail post ~", { let k: Vec<Vec3> = [[4.020, 0.680], [4.015, 1.000], [3.965, 1.250], [3.870, 1.610]].iter().map(|p| c(p[0], CARCASS.wall(p[0], p[1], 0.062), p[1])).collect(); beam(&k, 0.022, 0.026) }, Finish::Under, 1.2, 5.0, &hot());
    for (on, reach, kn) in [("tail wall", 0.16, 8.0), ("body side ~", 0.09, 7.0), ("roof rail ~", 0.10, 8.0), ("rear header", 0.14, 7.0)] {
        b.weld("tail post ~", on, reach, 0.045, kn);
    }
    for z in [0.720, 1.020] {
        b.bolt("drop gate", "tail post ~", c(4.110, 0.705, z), 8.0);
    }
    b.stage = 9;
    let lens = skin.keep(|p| tail_lamp(p) + 0.002);
    let clear = |p: Vec3| 0.955 - p.y;
    b.sheet("tail lamp ~", lens.clone().offset(0.003).hem(0.002, 0.018, |_| true).drop(clear), Finish::RedLens, 3.0, 1.1, &soft);
    b.rides("tail turn lamp ~", lens.keep(clear).offset(0.003).hem(0.002, 0.012, |_| true), Finish::AmberLens, 0.3, "tail lamp ~");
    b.rides("tail lamp shell ~", lens.map(|p| p + Vec3::new(-0.45, 0.0, 0.85) * 0.022), Finish::Steel, 0.4, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.07, 1.5);
    b.stage = 10;
    let bumper = walls.keep(|p| (r(p).z - 0.655 + GAP).max(3.852 - r(p).x));
    b.sheet("rear bumper cover", fold(bumper, 0.003, 0.014).both(), Finish::Second, 3.0, 6.5, &soft);
    b.rides("rear bumper step", Mesh::grid(8, 60, |s, t| { let y = 0.62 * (t * 2.0 - 1.0); let p = CARCASS.tail(y, 0.6350, -0.012 - 0.030 * s); Vec3::new(p.x, 0.6480 + 0.0015 * ((s * 24.0).sin() * 2.0).clamp(-1.0, 1.0), p.z) }), Finish::Rubber, 0.4, "rear bumper cover");
    let m = |y: f32| CARCASS.tail(y, 0.500, 0.0015);
    b.rides("rear reflectors ~", Mesh::grid(4, 12, |s, t| { let p = m(0.560 + 0.100 * t); Vec3::new(p.x, 0.490 + 0.030 * s, p.z) }).flipped().thick(0.002), Finish::Red, 0.05, "rear bumper cover");
    b.stage = 8;
    fam::bumper(b, &CARCASS, "rear", [[4.175, 0.0], [4.160, 0.36], [4.128, 0.62]], 0.530, [0.024, 0.048], 1.6, 0.0, "tail wall", [4.130, 0.480]);
    b.weld("rear bumper cover", "rear bumper beam", 0.13, 0.18, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.05, 0.08, 0.8);
    b.rides("rear plate", boxed(CARCASS.tail(0.0, 0.860, 0.004), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, "drop gate");
    b.rides("plate lamp bar", Mesh::sweep(&(0..=30).map(|i| CARCASS.tail(0.215 * (i as f32 / 15.0 - 1.0), 0.965, 0.008)).collect::<Vec<_>>(), &ellipse(0.013, 0.016, 14), true, false, |_| Vec3::Y, bullet), Finish::Second, 0.4, "drop gate");
    b.rides("gate handle", boxed(CARCASS.tail(0.0, 1.075, 0.002), [0.075, 0.016, 0.010], 0.007), Finish::Black, 0.3, "drop gate");
    b.rides("third brake lamp", boxed(CARCASS.tail(0.0, 1.650, 0.002), [0.110, 0.011, 0.010], 0.005), Finish::RedLens, 0.2, "tailgate");
    let (a, e) = (CARCASS.tail(0.0, 1.150, 0.012), CARCASS.tail(0.330, 1.250, 0.014));
    b.rides("rear wiper", turned(a, -Vec3::Z, &[[-0.012, 0.018], [0.014, 0.016], [0.020, 0.0]], 24).with(&Mesh::tube(&[a - Vec3::Z * 0.010, a.lerp(e, 0.5) - Vec3::Z * 0.010, e], 0.0055, 8)).with(&bead(&(0..=12).map(|i| CARCASS.tail(0.10 + 0.32 * i as f32 / 12.0, 1.205 + 0.075 * i as f32 / 12.0, 0.010)).collect::<Vec<_>>(), 0.004, 0.006, false)), Finish::Black, 0.5, "tailgate");
    b.rides("fuel door", Mesh::grid(18, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; CARCASS.side(3.760 + 0.080 * w.x, 0.870 + 0.080 * w.y, 0.0075 - 0.002 * s.powi(12)) }), Finish::Second, 0.3, "body side left");
    let foot = c(3.830, 0.560, 1.728);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.140, -0.200), 0.0030).with(&blob(Vec3::new(0.014, 0.012, 0.026)).moved(foot)), Finish::Black, 0.1, "roof");
    for (n, x, on) in [("front mud flap ~", 1.292f32, "front wing ~"), ("rear mud flap ~", 3.868, "body side ~")] {
        b.rides(n, Mesh::grid(10, 10, |s, t| c(x + 0.02 * s, 0.790 + 0.085 * (t * 2.0 - 1.0), 0.420 - 0.200 * s)).thick(0.004), Finish::Rubber, 0.4, on);
    }
}

/// Engine, axles, wheels and what hangs below.
fn works(b: &mut Bench) {
    let o = &CARCASS;
    b.stage = 4;
    fam::four(b, ENGINE);
    fam::transaxle(b, o, ENGINE, 82.0);
    fam::bay(b, &Bay {
        radiator: c(0.335, 0.0, 0.640),
        half: [0.370, 0.215],
        fans: 2,
        hoses: [ENGINE.p(0.09, 0.300, -0.200), ENGINE.p(0.10, 0.050, 0.080)],
        battery: c(0.600, 0.470, 0.800),
        air: c(0.880, 0.340, 0.900),
        inlet: ENGINE.p(0.232, 0.200, -0.250),
        booster: c(1.045, 0.420, 0.900),
        washer: c(0.440, -0.600, 0.520),
        coolant: c(0.480, -0.560, 0.840),
        fuses: c(0.820, -0.610, 0.960),
    });
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.850, 0.390, 0.270), c(1.070, 0.390, 0.270)], c(1.090, 0.0, 0.400), 0.130);
    fam::cradle(b, o, [0.500, 1.130], 0.265, 0.410);
    fam::mounts(b, o, &BONES, ENGINE, 1.130, 0.265);
    b.stage = 3;
    fam::rear_links(b, o, &BONES, c(3.440, 0.600, 0.800), 0.135);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.060, 0.0, 0.300), c(1.300, 0.0, 0.330), c(2.700, 0.020, 0.330), c(3.100, 0.060, 0.310), c(3.450, 0.050, 0.290), c(3.720, -0.180, 0.340)], 0.026, Some([c(1.450, 0.0, 0.330), c(1.760, 0.0, 0.330)]), [c(3.780, -0.420, 0.375), c(3.800, 0.0, 0.375)], [0.125, 0.085], &[c(3.860, -0.430, 0.360), c(4.000, -0.470, 0.350), c(4.190, -0.480, 0.330)]);
    fam::tank(b, c(2.640, -0.080, 0.305), [0.420, 0.062, 0.280], c(3.720, 0.830, 0.860), 58.0);
    b.bolt("fuel tank", "rear floor", c(2.640, 0.300, 0.350), 12.0);
    b.bolt("exhaust pipe", "front floor", c(1.500, 0.060, 0.350), 3.0);
    b.bolt_once("silencer", "boot floor", c(3.785, 0.0, 0.460), 3.0);
    let face = Curve::new(&[[0.040, 0.0], [0.040, 0.0310], [0.0425, 0.0420], [0.050, 0.0600], [0.056, 0.0820], [0.059, 0.1050], [0.059, 0.1300], [0.056, 0.1500], [0.050, 0.1610]]);
    let (star, nuts) = cast_wheel(5, [0.0300, 0.0275], &face, 1.085);
    let star = star.map(|p| Vec3::new(p.x * 1.05, p.y, p.z));
    let cap = turned(Vec3::X * 0.038, Vec3::X, &[[0.0, 0.034], [0.010, 0.033], [0.014, 0.027], [0.0155, 0.0]], 48);
    fam::wheels(b, o, "rear ~ corner", &star, Finish::Silver, &[("nuts", &nuts, Finish::Steel), ("cap", &cap, Finish::Silver)], [12.0, 9.5]);
    b.stage = 5;
    let small = Tyre { r: 0.330, wide: 0.150, bead: 0.2045, hub: 0.330, blocks: false }.mesh();
    let (rim, _) = crate::works::steel_wheel(0.2045, 0.060, 8, [0.0230, 0.0110], 5);
    b.lump("spare wheel", small.with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.80, p.y * 0.8, p.z * 0.80)).moved(c(3.700, 0.0, 0.580)), Finish::Tyre, 15.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.700, 0.200, 0.520), 6.0);
}

/// Four chairs, a tall plain dash and a rubber floor.
fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &CARCASS;
    b.stage = 5;
    fam::chair(b, o, &Chair { x: 2.020, y: 0.370, h: 0.800, floor: 0.440, wide: 0.255, tall: 0.590, bolster: 0.030, ribs: 0.003, cloth: Finish::Leather });
    for x in BONES.seats {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", if x < 2.0 { 1 } else { 2 }), c(x, 0.300, 0.450), 12.0);
    }
    fam::rear_bench(b, o, 3.060, 0.880, [0.440, 0.500, 0.560], &[-0.32, 0.32], Finish::Leather);
    b.lump("rear seat legs", [-0.42f32, -0.12, 0.12, 0.42].iter().fold(Mesh::default(), |m, y| m.with(&rod(c(2.920, *y, 0.780), c(2.880, *y, 0.430), 0.012)).with(&rod(c(3.180, *y, 0.780), c(3.220, *y, 0.650), 0.012))), Finish::Black, 5.0, "rear seat");
    b.bolt("rear seat legs", "rear floor", c(2.880, 0.420, 0.430), 9.0);
    b.bolt("rear seat legs", "boot floor", c(3.220, 0.420, 0.650), 9.0);
    // the floor: ribbed rubber from pedals to tail
    let pan = |x0: f32, x1: f32, w: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 100, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, w * (t * 2.0 - 1.0)); c(x, y, fam::pan(&BONES, x, y) + 0.016 + 0.0022 * (((y * 34.0).fract().abs() - 0.5).abs() * 8.0 - 2.0).clamp(-1.0, 1.0)) });
    b.rides("floor mat", pan(1.060, 2.420, 0.770), Finish::Cloth, 16.0, "front floor");
    b.rides("rear floor mat", pan(2.430, 3.055, 0.770), Finish::Cloth, 8.0, "rear floor");
    b.rides("load floor mat", Mesh::grid(34, 60, |s, t| c(3.065 + 1.010 * s, 0.610 * (t * 2.0 - 1.0), 0.640)), Finish::Cloth, 7.0, "boot floor");
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32| Mesh::grid(40, 24, move |s, t| { let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t); c(x, o.wall(x, z, 0.095 + 0.030 * ease(0.62, 0.55, t)), z) });
    b.rides("side casing ~", casing(3.120, 4.030, 0.640, 1.185), Finish::Carpet, 3.6, "body side ~");
    b.rides("sill trim ~", Mesh::grid(40, 10, |s, t| c(1.440 + 1.420 * s, 0.735 + 0.075 * t, 0.476 - 0.012 * (1.0 - t) - 0.03 * (1.0 - t).powi(6))), Finish::Black, 0.8, "sill ~");
    b.rides("rear post trim ~", Mesh::grid(30, 8, |s, t| { let z = 1.190 + 0.430 * s; let x = 3.012 + 0.110 * t - 0.09 * s; c(x, o.wall(x, z, 0.100), z) }), Finish::Lining, 0.6, "body side ~");
    b.rides("screen pillar trim ~", Mesh::grid(24, 6, |s, t| { let (x, z) = (1.290 + 0.360 * s + 0.065 * t, 1.180 + 0.410 * s); c(x, o.wall(x, z, 0.078), z) }), Finish::Lining, 0.4, "screen pillar ~");

    // dash: a shelf, a hooded pair of dials, a silver stack in the middle with the gear lever
    b.stage = 5;
    let prof = Curve::new(&[[1.255, 1.128], [1.360, 1.150], [1.480, 1.154], [1.585, 1.146], [1.625, 1.122], [1.628, 1.070], [1.600, 1.020], [1.592, 0.965], [1.612, 0.930], [1.600, 0.860], [1.540, 0.790], [1.440, 0.760]]);
    b.sheet("dash", Mesh::grid(60, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.745 * (t * 2.0 - 1.0);
        let h = ease(0.215, 0.165, (y - 0.370).abs());
        c(x + 0.030 * (y / 0.76).powi(4) + 0.034 * h * ease(1.48, 1.60, x) * ease(1.06, 1.11, z), y, z + 0.052 * h * ease(1.10, 1.15, z) * ease(1.36, 1.48, x))
    }), Finish::Carpet, 3.0, 14.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.440, 0.750, 1.040), 8.0);
    let on = |y: f32, z: f32, d: f32| c(1.606 + d, y, z);
    b.rides("dial panel", boxed(on(0.370, 1.108, 0.012), [0.165, 0.058, 0.010], 0.006), Finish::Black, 0.8, "dash");
    fam::dials(b, "dash", on(0.370, 1.108, 0.0245), Quat::IDENTITY, &[[0.0, 0.004, 0.050], [0.098, -0.002, 0.036], [-0.098, -0.002, 0.036]]);
    let stack = Mesh::grid(40, 24, |s, t| { let y = 0.135 * (t * 2.0 - 1.0); let z = 1.110 - 0.330 * s; c(1.652 + 0.020 * s - 0.012 * (y / 0.135).powi(4), y, z) }).hem(0.004, 0.040, |_| true);
    b.rides("centre stack", stack, Finish::Silver, 1.4, "dash");
    let face = |y: f32, z: f32, d: f32| c(1.662 + d, y, z);
    b.rides("radio", boxed(face(0.0, 1.000, 0.004), [0.100, 0.044, 0.008], 0.004), Finish::Black, 1.6, "dash");
    b.rides("radio display", boxed(face(0.0, 1.022, 0.0125), [0.055, 0.010, 0.001], 0.0008), Finish::Dial, 0.05, "dash");
    let mut keys = Mesh::default();
    for i in 0..6 { keys.add(&boxed(face(-0.052 + 0.021 * i as f32, 0.984, 0.013), [0.0085, 0.006, 0.003], 0.002)); }
    for y in [-0.080f32, 0.080] { keys.add(&turned(face(y, 0.996, 0.012), -Vec3::Z, &[[0.0, 0.013], [0.012, 0.012], [0.014, 0.0]], 28)); }
    b.rides("radio keys", keys, Finish::Steel, 0.2, "dash");
    b.rides("heater knobs", [-0.075f32, 0.0, 0.075].iter().fold(Mesh::default(), |m, y| m.with(&turned(face(*y, 0.870, 0.006), -Vec3::Z, &[[0.0, 0.028], [0.006, 0.027], [0.008, 0.020], [0.024, 0.018], [0.026, 0.0]], 32))), Finish::Black, 0.4, "dash");
    b.rides("vents", [-0.640f32, -0.066, 0.066, 0.640].iter().fold(Mesh::default(), |m, y| { let z = if y.abs() < 0.1 { 1.080 } else { 1.090 }; m.with(&fam::vent(if y.abs() < 0.1 { face(*y, z, 0.008) } else { on(*y, z, 0.034) }, [0.056, 0.026], 4)) }), Finish::Black, 0.8, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.640 + 0.420 * t, 0.850 + 0.120 * s, 0.004 + 0.008 * (s * PI).sin())).flipped().hem(0.003, 0.008, |_| true), Finish::Carpet, 0.9, "dash");
    let k = c(1.720, 0.060, 0.930);
    b.rides("gear lever", rod(k - Vec3::new(0.0, 0.050, -0.060), k + Vec3::new(0.0, 0.060, -0.060), 0.008).with(&blob(Vec3::new(0.021, 0.028, 0.021)).moved(k + Vec3::new(0.0, 0.074, -0.066))), Finish::Black, 0.7, "dash");
    b.rides("gear gate", boxed(k - Vec3::new(0.015, 0.046, -0.050), [0.050, 0.008, 0.040], 0.006), Finish::Black, 0.4, "dash");
    b.rides("console tray", Mesh::grid(30, 20, |s, t| { let w = t * 2.0 - 1.0; c(1.560 + 0.520 * s, 0.085 * w, 0.470 + 0.050 * ease(0.0, 0.12, s) + 0.040 * w.abs().powi(6)) }).thick(0.003), Finish::Carpet, 1.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.180, 0.055, 0.520), c(2.060, 0.055, 0.590), c(1.900, 0.055, 0.615)], 0.02), 0.013, 14), Finish::Black, 0.9, "front floor");
    fam::helm(b, &Helm { mid: c(1.735, 0.370, 1.045), axis: Vec3::new(0.0, 0.50, -0.87), r: 0.190, spokes: &[0.10, PI - 0.10, -1.25, PI + 1.25], pad: [0.082, 0.066], foot: c(1.400, 0.370, 0.860), toe: c(1.120, 0.340, 0.520) });
    b.bolt_once("steering column", "dash", c(1.560, 0.370, 0.920), 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.130, 0.340, 0.540), 5.0);
    fam::pedals(b, "bulkhead", c(1.290, 0.345, 0.600), false);
    b.lump("heater box", boxed(c(1.340, -0.120, 0.900), [0.330, 0.120, 0.090], 0.03).with(&turned(c(1.340, -0.500, 0.900), Vec3::X, &[[0.0, 0.0], [0.0, 0.085], [0.14, 0.085], [0.14, 0.0]], 36)), Finish::Black, 11.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.260, 0.200, 0.900), 5.0);
    b.rides("cabin mirror", boxed(c(1.640, 0.0, 1.560), [0.115, 0.032, 0.012], 0.010).with(&rod(c(1.630, 0.0, 1.575), c(1.580, 0.0, 1.640), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.33f32, 0.33].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.190, 0.078, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(c(1.735, *y, 1.628)))), Finish::Lining, 0.9, "roof");
    b.rides("roof lamp", boxed(c(2.060, 0.0, 1.705), [0.060, 0.010, 0.040], 0.008), Finish::LampGlass, 0.2, "roof");
    b.rides("grab handles ~", Mesh::tube(&path(&[c(2.55, 0.600, 1.655), c(2.57, 0.590, 1.625), c(2.72, 0.590, 1.625), c(2.74, 0.600, 1.655)], 0.01), 0.007, 10), Finish::Lining, 0.2, "roof");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "rear door ~", &[sh(2.475, 1.500, 0.085), sh(2.460, 1.100, 0.125), sh(2.440, 0.580, 0.135)]);
    fam::belt(b, "rear belt ~", "body side ~", &[sh(3.420, 1.560, 0.110), sh(3.330, 1.200, 0.190), sh(3.250, 0.820, 0.250)]);
    let on = |y: f32, z: f32, out: f32| { let p = c(screen_at(y, z), y, z); p + Vec3::new(0.0, 0.62, 0.78) * out };
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [on(0.420, 1.136, 0.010), on(0.090, 1.205, 0.022), on(0.340, 1.180, 0.012), on(-0.180, 1.224, 0.012)],
        [on(-0.180, 1.136, 0.010), on(-0.460, 1.205, 0.022), on(-0.230, 1.184, 0.012), on(-0.690, 1.232, 0.012)],
    ]);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("roof", "tail post ~", 0.16, 6.0), ("windscreen", "roof", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 2.5), ("windscreen", "scuttle box", 0.10, 2.5), ("cowl louvre", "scuttle box", 0.10, 1.0),
        ("body side ~", "tail wall", 0.14, 7.0), ("rear post ~", "roof bow 2", 0.16, 6.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.300, 0.850, 0.980), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.500, 0.740, 0.940), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.060, 0.690 + d, 1.030), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.260, 0.01, 0.950), 7.0);
    b.bolt("radiator", "radiator support", c(0.320, 0.360, 0.820), 4.0);
    b.bolt("radiator", "radiator support", c(0.320, 0.360, 0.450), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.600, 0.540, 0.700), 5.0);
    b.bolt_once("battery tray", "front rail left", c(0.600, 0.500, 0.690), 5.0);
    b.bolt_once("air box", "apron left", c(0.900, 0.440, 0.860), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.370, -0.600, 0.520), 2.0);
    b.bolt_once("coolant bottle", "apron right", c(0.480, -0.600, 0.810), 2.0);
    b.bolt_once("fuse box", "apron right", c(0.820, -0.620, 0.930), 2.0);
    for y in [0.340, 0.500] {
        b.bolt_once("brake booster", "bulkhead", c(1.050, y, 0.900), 9.0);
    }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &CARCASS, &BONES);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    b.done()
}
