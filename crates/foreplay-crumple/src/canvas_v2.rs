// SPDX-License-Identifier: MPL-2.0
//! Canvas: a boxy little wagon for surfboards and dogs. Upright and wide, grey plastic along its
//! flanks and bumpers, doors that open from the middle like a cupboard with no post between them,
//! a tail that splits into hatch and gate, and a floor one can hose down.

use crate::cockpit::{Face, Gauge, Wheel};
use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Leaf, fold, hot, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::switchgear::{self as gear, ROUND};
use crate::works::{Hull, bead, beam, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "canvas-v2",
    trim: Trim { paint: [0.45, 0.47, 0.50], second: [0.225, 0.220, 0.228], metal: 0.60, seats: [0.085, 0.088, 0.100], carpet: [0.060, 0.060, 0.064] },
    weighs: 1530.0,
    drives: Drives { low: false, top_speed: 49.0, to_sixty: 9.4, grip: 0.86, front_drive: 1.0, redline_rpm: 6500.0, drag_area: 1.12, spring: 33_000.0 },
    make,
};

const AXLE: f32 = 0.870;
const REAR: f32 = 3.446;
const CARCASS: Body = Body {
    hull: Hull { skin: body, nose: 0.115 - AXLE, tail: 4.400 - AXLE, wide: 0.905, low: 0.300, high: 1.500 },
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

/// The nose stands in two steps: the bumper's blocks, then the face with lamps and grille.
fn nose(y: f32, z: f32) -> f32 {
    let y = y.abs();
    glide(&[[0.26, 0.260], [0.30, 0.190], [0.36, 0.150], [0.45, 0.137], [0.57, 0.135], [0.60, 0.142], [0.622, 0.160], [0.640, 0.184], [0.75, 0.190], [0.92, 0.216], [0.95, 0.232], [1.00, 0.285]], z)
        + glide(&[[0.0, 0.0], [0.37, 0.002], [0.487, 0.014], [0.60, 0.055], [0.66, 0.095], [0.745, 0.165], [0.81, 0.270], [0.86, 0.400], [0.93, 0.620]], y)
}

fn tail(y: f32, z: f32) -> f32 {
    let step = glide(&[[0.28, 0.060], [0.36, 0.165], [0.45, 0.185], [0.520, 0.168], [0.550, 0.115], [0.574, 0.0]], z);
    glide(&[[0.28, 4.200], [0.45, 4.214], [0.62, 4.214], [0.86, 4.200], [1.06, 4.145], [1.20, 4.112], [1.43, 4.092], [1.65, 4.058], [1.76, 4.010]], z) + step * ease(0.84, 0.58, y.abs()) - 0.070 * (y / 0.85).abs().powf(3.6)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.28, 0.858], [0.42, 0.884], [0.60, 0.892], [0.90, 0.890], [1.06, 0.880], [1.15, 0.862], [1.20, 0.845], [1.40, 0.785], [1.60, 0.722], [1.74, 0.660]], z)
        - 0.055 * ease(2.30, 1.35, x) * ease(1.12, 1.45, z) - 0.050 * ease(1.30, 0.45, x) - 0.030 * ease(3.3, 4.2, x)
}

fn roof(x: f32, y: f32) -> f32 {
    glide(&[[1.30, 1.560], [1.46, 1.632], [1.56, 1.665], [1.70, 1.700], [1.84, 1.726], [2.20, 1.765], [2.59, 1.784], [2.98, 1.788], [3.37, 1.779], [3.76, 1.756], [4.10, 1.728]], x) - 0.030 * (y.abs() / 0.64).powf(3.0)
}

/// Hood and wings seen from above.
fn deck(x: f32, y: f32) -> f32 {
    glide(&[[0.22, 0.925], [0.28, 0.958], [0.36, 0.990], [0.45, 1.020], [0.62, 1.066], [0.81, 1.104], [1.00, 1.128], [1.30, 1.156]], x) - 0.040 * (y.abs() / 0.72).powf(3.0)
}

fn screen_at(y: f32, z: f32) -> f32 {
    let k = (z - 1.130) / 0.48;
    1.066 + 0.415 * k - 0.020 * (k.clamp(0.0, 1.0) * PI).sin() + 0.165 * (y / 0.715).abs().powf(2.4)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    let round = smooth_max(f.max(t), q.y - flank(q.x, q.z), if f > t { 0.055 } else { 0.080 });
    let cabin = smooth_max(q.z - roof(q.x, q.y), (screen_at(q.y, q.z) - q.x) * 0.76, 0.050);
    let top = smooth_min(q.z - deck(q.x, q.y), cabin, 0.012);
    smooth_max(round, top, 0.034 + 0.046 * ease(0.60, 1.20, q.x)).max(0.27 - q.z)
}

const GAP: f32 = 0.0026;
const ARCH: f32 = 0.432;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 0.1; }
    [AXLE, REAR].iter().map(|x| {
        let d = Vec2::new(q.x - x - 0.008, q.z - 0.354);
        if d.y > 0.0 { d.length() - ARCH } else { d.x.abs() - ARCH + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.90 || q.x > 1.35 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 0.05], [0.728, 0.05], [0.730, 0.420], [0.744, 0.700], [0.742, 1.020], [0.728, 1.195], [0.40, 1.075], [-0.3, 1.040]], 0.008).max(lip(q) - q.z)
}

/// Where the painted metal ends and the plastic face begins.
fn lip(q: Vec3) -> f32 {
    0.942 + 0.004 * (q.y / 0.72).powi(4)
}

/// The plastic face, from its upper edge down and back to the wing.
fn mask(p: Vec3) -> f32 {
    let q = r(p);
    (q.x - glide(&[[0.30, 0.640], [0.655, 0.640], [0.700, 0.570], [0.745, 0.520], [0.793, 0.490], [0.95, 0.487]], q.z)).max(q.z - lip(q))
}

/// The blocks of the bumper either side of its middle.
fn block(q: Vec3) -> f32 {
    square(Vec2::new(q.y, q.z), [0.377, 0.10], [0.768, 0.622], 0.012)
}

/// The end pieces of the bumper, below the wing.
fn corner(p: Vec3) -> f32 {
    let q = r(p);
    (q.z - 0.489).max(0.776 - q.y).max(q.x - 0.9)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.95 || q.z < 1.05 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 1.150], [0.40, 1.150], [0.660, 1.148], [0.588, 1.606], [0.40, 1.628], [-0.3, 1.636]], 0.030)
}

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.408, 0.432], [1.355, 0.570], [1.328, 0.728], [1.328, 0.986], [1.307, 1.085], [1.283, 1.140], [1.296, 1.225], [1.363, 1.314], [1.515, 1.459], [1.631, 1.567], [1.730, 1.622], [1.844, 1.650], [2.152, 1.688], [2.459, 1.700], [2.447, 1.200], [2.449, 0.950], [2.426, 0.432]], 0.016)
}

fn rear_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.432, 0.432], [2.455, 0.950], [2.453, 1.200], [2.465, 1.700], [2.940, 1.702], [3.090, 1.690], [3.150, 1.640], [3.142, 1.560], [3.110, 1.430], [3.096, 1.215], [3.122, 1.130], [3.124, 1.046], [3.112, 0.882], [3.062, 0.779], [2.860, 0.517], [2.780, 0.455], [2.690, 0.434]], 0.016)
}

fn front_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.350, 1.160], [1.774, 1.176], [2.200, 1.187], [2.336, 1.310], [2.366, 1.480], [2.372, 1.614], [1.985, 1.598], [1.742, 1.565], [1.660, 1.508], [1.436, 1.290]], 0.030)
}

fn rear_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.608, 1.200], [2.980, 1.212], [3.036, 1.476], [3.056, 1.640], [2.565, 1.628], [2.520, 1.334]], 0.034)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.106, 1.218], [3.980, 1.236], [3.962, 1.650], [3.166, 1.648], [3.120, 1.430]], 0.012)
}

/// Grey over the side windows, from the pillars to the tail.
fn brow(p: Vec3) -> f32 {
    let q = r(p);
    let low = glide(&[[1.10, 0.990], [1.215, 1.130], [1.300, 1.285], [1.365, 1.325], [1.515, 1.470], [1.640, 1.590], [1.85, 1.640], [3.10, 1.640], [3.18, 1.645], [4.10, 1.648]], q.x);
    (low - q.z).max(0.545 + 0.105 * ease(1.75, 1.45, q.x) - q.y)
}

/// Plastic along the flanks: over the arches, along the sills, and up behind the rear door.
fn clad(p: Vec3) -> f32 {
    let q = r(p);
    let top = if q.x < 2.0 { 0.947 + 0.0536 * (q.x - 0.487) } else { 1.045 + 0.017 * (q.x - 3.145) };
    let near = if q.x < 2.0 { q.x - 1.90 } else { 2.60 - q.x };
    (q.z - top).max(near).min(q.z - 0.470)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.8 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.935, 1.064], [3.942, 0.925], [3.954, 0.862], [4.066, 0.786], [4.60, 0.786], [4.60, 1.064]], 0.010).max(0.745 - q.y)
}

fn gate(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.732, 0.584], [0.732, 1.112], 0.016)
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.118], [0.760, 1.118], [0.628, 1.688], [-0.4, 1.704]], 0.018)
}

fn hatch_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.176], [0.706, 1.176], [0.592, 1.626], [-0.4, 1.640]], 0.040)
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.52 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.487, 0.706], [0.647, 0.711], [0.694, 0.722], [0.730, 0.790], [0.746, 0.888], [0.484, 0.886], [0.474, 0.858]], 0.016)
}

fn upper_grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.784], [0.240, 0.784], [0.300, 0.905], [-0.3, 0.905]], 0.012)
}

/// The panel round the grille, a piece of its own.
fn surround(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.748], [0.318, 0.748], [0.374, 1.100], [-0.3, 1.100]], 0.010)
}

fn lower_grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.374, 0.490], [0.374, 0.616], 0.006) }
}

fn fog(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.5 { 1.0 } else { Vec2::new((q.y - 0.645) * 0.92, q.z - 0.486).length() - 0.066 }
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let a = arch(p);
    // a broad band round each arch, with a crease where it leaves the flank
    let lip = 0.021 * ease(0.138, 0.126, a) * ease(0.46, 0.54, q.x) * ease(4.06, 3.98, q.x) * ease(0.001, 0.007, front_door(p).min(rear_door(p)));
    // ribs run along the roof
    let rib = -0.005 * [0.16f32, 0.33, 0.50].iter().map(|y| ease(0.016, 0.006, (q.y - y).abs())).sum::<f32>() * ease(1.70, 1.86, q.x) * ease(3.86, 3.70, q.x) * ease(1.60, 1.70, q.z);
    if q.x > 0.80 { return lip + rib - 0.007 * ease(0.436, 0.426, q.z) * ease(0.6, 0.7, q.y) * ease(1.40, 1.46, q.x) * ease(2.95, 2.85, q.x); }
    // the face: lamps sunk in a soft frame, the grille's panel proud, the middle of the bumper and
    // its ends set back behind the blocks
    let lamp = -0.012 * ease(0.026, 0.004, headlamp(p));
    let panel = 0.007 * ease(0.004, -0.004, surround(p)) - 0.010 * ease(0.018, 0.002, upper_grille(p));
    let low = ease(0.632, 0.616, q.z);
    let back = low * if q.y < 0.5 { -0.044 * ease(0.0, 0.010, block(q)) } else { -0.016 * ease(0.0, 0.020, block(q)) * ease(0.92, 0.84, q.y) };
    let bowl = -0.010 * ease(0.022, 0.002, fog(p));
    let cut = -0.004 * ease(0.005, 0.001, (corner(p)).abs());
    lip + lamp + panel + back + bowl + cut
}

const BONES: Frame = Frame {
    rail: [0.285, 0.500, 0.505],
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
    brace: [0.372, 0.370, 0.905, 0.640],
    hinge: &[[1.335, 0.410], [1.300, 0.800], [1.235, 1.090]],
    centre: &[],
    back: &[[2.960, 0.440], [3.140, 0.800], [3.160, 1.200], [3.200, 1.630]],
    pillar: &[[1.205, 1.080], [1.400, 1.330], [1.640, 1.600]],
    gutter: &[[1.660, 1.590], [1.850, 1.655], [2.400, 1.690], [3.060, 1.695], [3.900, 1.660]],
    bows: &[1.700, 2.320, 3.060, 3.920],
    bow_wide: 0.620,
    arch: [0.424, 0.424],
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
    let cover = front.drop(headlamp).drop(|p| surround(p) - 0.001).drop(lower_grille).drop(fog).drop(|p| corner(p) - 0.001);
    b.sheet("front bumper cover", fold(cover, 0.003, 0.016).both(), Finish::Moulded, 3.0, 7.0, &soft);
    b.sheet("grille panel", fold(front.keep(|p| surround(p) + 0.001).drop(upper_grille), 0.003, 0.018).both(), Finish::Moulded, 3.0, 1.0, &soft);
    b.weld("grille panel", "front bumper cover", 0.03, 0.06, 1.0);
    b.sheet("front bumper end ~", fold(front.keep(|p| corner(p) + 0.001), 0.003, 0.012), Finish::Moulded, 3.0, 0.6, &soft);
    b.weld("front bumper end ~", "front bumper cover", 0.03, 0.05, 1.0);
    nose_fittings(b, &front);

    // wings: paint above, plastic below
    b.stage = 7;
    let side = walls.drop(|p| mask(p) - GAP);
    let lead = |p: Vec3| { let q = r(p); q.x - glide(&[[0.432, 1.408], [0.570, 1.355], [0.728, 1.328], [0.986, 1.328], [1.085, 1.307], [1.140, 1.283], [1.17, 1.284]], q.z) };
    let wing = side.keep(|p| lead(p) + GAP).keep(|p| (r(p).z - 1.165).max(r(p).x - 1.5)).keep(|p| 0.45 - r(p).y);
    b.sheet("front wing ~", fold(wing.clone(), 0.002, 0.014), Finish::Paint, 0.8, 3.6, &mild);
    b.rides("front wing cladding ~", fold(wing.keep(clad).offset(0.0045), 0.003, 0.004), Finish::Cladding, 2.2, "front wing ~");

    // everything behind the doors, up into the roof
    b.stage = 4;
    let shell = side.drop(|p| lead(p).max(r(p).z - 1.165) - GAP).drop(|p| front_door(p).min(rear_door(p)) - GAP).drop(quarter).drop(|p| tail_lamp(p) - 0.001).drop(|p| gate(p).min(hatch(p)) - GAP);
    let top = |p: Vec3| 0.545 + 0.105 * ease(1.75, 1.45, r(p).x) - r(p).y;
    let lid = shell.keep(|p| -top(p)).keep(|p| 1.55 - p.y);
    b.sheet("roof", fold(lid, 0.002, 0.012).both(), Finish::Paint, 0.8, 20.0, &mild);
    b.rides("headlining", skin.keep(|p| -top(p)).keep(|p| (1.55 - p.y).max(1.72 - r(p).x).max(r(p).x - 3.84)).offset(-0.036).both(), Finish::Lining, 3.0, "roof");
    let flankside = shell.keep(top).drop(|p| (r(p).z - 0.566).max(3.83 - r(p).x));
    let rail = flankside.keep(brow);
    b.sheet("body side ~", fold(flankside.clone(), 0.002, 0.014), Finish::Paint, 0.8, 17.0, &mild);
    b.rides("roof side trim ~", rail.offset(0.0045).hem(0.003, 0.004, |_| true), Finish::Cladding, 2.2, "body side ~");
    let grey = flankside.keep(clad).keep(|p| -brow(p));
    b.rides("sill cladding ~", fold(grey.keep(|p| r(p).x - 2.88).offset(0.0045), 0.003, 0.004), Finish::Cladding, 2.6, "body side ~");
    b.rides("rear wing cladding ~", fold(grey.keep(|p| 2.885 - r(p).x).offset(0.0045), 0.003, 0.004), Finish::Cladding, 2.6, "body side ~");

    // the glass
    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 14.5, 0.0100, true);
    fam::pane(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 5.2, 0.0070, Finish::Smoked, &toughened());
    b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    let edge = |m: Mesh, f: fn(Vec3) -> f32| m.keep(move |p| -(f(p) + 0.036));
    b.rides("windscreen black band", edge(skin.keep(screen), screen).offset(-0.0065).both(), Finish::Black, 0.1, "windscreen");
    b.rides("quarter glass black band ~", skin.keep(quarter).keep(|p| -(quarter(p) + 0.036).max(3.188 + 0.10 * (1.65 - r(p).z) * -1.0 - r(p).x)).offset(-0.0065), Finish::Black, 0.1, "quarter glass ~");
    b.sheet("cowl louvre", skin.keep(|p| { let q = r(p); (-hood(p) + GAP).max(q.x - 1.32).max(1.02 - q.x).max(q.y - 0.74).max(-screen(p)) }).offset(0.001).both(), Finish::Black, 2.5, 1.2, &soft);
    doors(b, &skin);
    rear(b, &skin, &walls);
}

fn nose_fittings(b: &mut Bench, front: &Mesh) {
    let soft = plastic();
    let on = "front bumper cover";
    b.stage = 9;
    let cover = front.keep(|p| headlamp(p) + 0.0015);
    let amber = |p: Vec3| { let q = r(p); 0.690 - 0.012 * ((q.z - 0.800) / 0.08).powi(2) - q.y };
    b.sheet("headlamp ~", cover.clone().offset(-0.001).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 1.6, &soft);
    let deep = |d: f32| move |p: Vec3| { let k = (headlamp(p) / -0.020).clamp(0.0, 1.0).sqrt(); p + Vec3::new(-0.30, -0.04, -0.95) * (0.015 + d * k) };
    b.rides("headlamp shell ~", cover.clone().map(deep(0.055)), Finish::Steel, 0.6, "headlamp ~");
    b.rides("turn lamp ~", cover.keep(amber).offset(-0.003), Finish::Amber, 0.2, "headlamp ~");
    let m = c(0.318, 0.598, 0.802);
    b.rides("headlamp bowl ~", turned(m, Vec3::Z, &[[-0.050, 0.010], [-0.046, 0.026], [-0.028, 0.055], [0.004, 0.076], [0.010, 0.080], [0.008, 0.083]], 60), Finish::Mirror, 0.4, "headlamp ~");
    b.rides("headlamp bulb ~", turned(m - Vec3::Z * 0.048, Vec3::Z, &[[0.0, 0.010], [0.026, 0.010], [0.034, 0.018], [0.040, 0.017], [0.046, 0.0]], 24), Finish::Chrome, 0.05, "headlamp ~");

    // honeycomb above, bars below, fog lamps in their cups
    let back = |f: fn(Vec3) -> f32, d: f32| front.keep(move |p| f(p) - 0.004).map(move |p| p - Vec3::Z * d).both();
    b.rides("upper grille backing", back(upper_grille, 0.045), Finish::Black, 0.3, "grille panel");
    let mut mesh = Mesh::default();
    let (w, h) = (0.0215f32, 0.0150f32);
    for i in -15..=15 {
        for j in 0..10 {
            let (y, z) = (w * i as f32 + if j % 2 == 0 { 0.0 } else { w * 0.5 }, 0.778 + h * j as f32);
            let p = |dy: f32, dz: f32| { let q = CARCASS.nose(y + dy, z + dz, -0.022); (upper_grille(q) < 0.004).then_some(q) };
            for (u, v) in [(-0.5f32, 0.0f32), (0.5, 0.0)] {
                if let (Some(a), Some(e)) = (p(0.0, h * 0.62), p(w * u, h * 0.24 + v)) { mesh.add(&Mesh::tube(&[a, e], 0.0021, 6)); }
            }
            if let (Some(a), Some(e)) = (p(w * 0.5, h * 0.24), p(w * 0.5, -h * 0.30)) { mesh.add(&Mesh::tube(&[a, e], 0.0021, 6)); }
        }
    }
    b.rides("upper grille mesh", mesh, Finish::Black, 0.6, "grille panel");
    b.rides("lower grille backing", back(lower_grille, 0.055), Finish::Black, 0.4, on);
    // one bar across, seven uprights, and the cooler's fins behind them
    let bar = Mesh::tube(&(0..=40).map(|k| { let y = 0.374 * (k as f32 / 20.0 - 1.0); c(0.166, y, 0.558) }).collect::<Vec<_>>(), 0.0075, 14);
    let posts = (0..7).fold(Mesh::default(), |g, i| { let y = -0.336 + 0.112 * i as f32; g.with(&boxed(c(0.196, y, 0.553), [0.007, 0.064, 0.016], 0.003)) });
    b.rides("lower grille", bar.with(&posts), Finish::Cladding, 0.8, on);
    b.rides("lower grille fins", (0..11).fold(Mesh::default(), |g, i| g.with(&boxed(c(0.222, 0.0, 0.496 + 0.0115 * i as f32), [0.366, 0.0022, 0.008], 0.001))), Finish::Cladding, 0.5, on);
    let f = c(0.286, 0.655, 0.486);
    let aim = Vec3::new(0.30, 0.0, 0.95).normalize();
    b.rides("fog lamp cup ~", Mesh::grid(14, 60, |s, t| {
        let (k, n) = (t * TAU).sin_cos();
        let edge = CARCASS.nose(0.645 + 0.0730 * n, 0.486 + 0.0672 * k, -0.002);
        let inner = f + Quat::from_rotation_arc(Vec3::Z, aim) * Vec3::new(0.041 * n, 0.041 * k, 0.002);
        edge.lerp(inner, s) - aim * (0.012 * (s * PI).sin())
    }), Finish::Moulded, 0.2, on);
    b.rides("fog lamp ~", turned(f - aim * 0.012, aim, &[[-0.030, 0.0], [-0.024, 0.016], [-0.004, 0.038], [0.000, 0.040]], 40).flipped(), Finish::Mirror, 0.2, on);
    b.rides("fog lamp glass ~", turned(f - aim * 0.012, aim, &[[0.000, 0.040], [0.007, 0.034], [0.011, 0.0]], 40), Finish::LampGlass, 0.2, on);
    b.rides("front plate", boxed(c(0.128, 0.0, 0.424), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.3, "front bumper beam");
    b.rides("front plate holder", boxed(c(0.135, 0.0, 0.424), [0.160, 0.084, 0.006], 0.003), Finish::Black, 0.2, "front bumper beam");
    // a three-cornered marker in the wing
    let mark = |p: Vec3| { let q = r(p); if q.y < 0.6 { 1.0 } else { poly(Vec2::new(q.x, q.z), &[[0.532, 0.843], [0.640, 0.900], [0.638, 0.913], [0.531, 0.912]], 0.008) } };
    let flag = CARCASS.skin(0.0070, press).keep(mark);
    b.rides("side marker ~", flag.clone().offset(0.0095).hem(0.002, 0.006, |_| true), Finish::LampGlass, 0.1, "front wing ~");
    b.rides("side marker back ~", flag.offset(0.0060), Finish::Amber, 0.05, "front wing ~");
    b.stage = 8;
    fam::bumper(b, &CARCASS, "front", [[0.250, 0.0], [0.254, 0.40], [0.315, 0.62]], 0.415, [0.026, 0.052], 1.8, -0.036, "front rail ~", [0.288, 0.500]);
    b.weld(on, "front wing ~", 0.05, 0.10, 0.8);
    b.weld(on, "headlamp ~", 0.03, 0.08, 1.0);
    b.bolt("headlamp ~", "radiator support", c(0.365, 0.600, 0.850), 1.5);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.330, 0.400, 0.900), 2.0);
}

fn doors(b: &mut Bench, skin: &Mesh) {
    let leaf = |f: fn(Vec3) -> f32, w: fn(Vec3) -> f32| (skin.keep(move |p| f(p) + GAP).drop(w), skin.keep(w));
    let (s, g) = leaf(front_door, front_window);
    fam::door(b, &CARCASS, Leaf { name: "front door", skin: s, glass: g, x: [1.440, 2.400], z: [0.470, 1.150], kg: [13.0, 4.2], hinge: "hinge post ~", latch: "rear door ~", backward: false, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    let (s, g) = leaf(rear_door, rear_window);
    fam::door(b, &CARCASS, Leaf { name: "rear door", skin: s, glass: g, x: [2.490, 3.030], z: [0.540, 1.165], kg: [11.0, 2.6], hinge: "rear post ~", latch: "", backward: true, casing: Finish::Carpet, pane: Finish::Smoked, winder: false });
    // the rear door carries the post the other cars have between the doors, pinned top and bottom
    let at = |x: f32, z: f32| c(x, CARCASS.wall(x, z, 0.040), z);
    b.sheet("rear door post ~", beam(&[at(2.485, 0.480), at(2.490, 0.900), at(2.488, 1.250), at(2.490, 1.650)], 0.016, 0.022), Finish::Under, 1.8, 5.5, &hot());
    b.weld("rear door post ~", "rear door ~", 0.065, 0.06, 8.0);
    b.bolt("rear door post ~", "sill ~", at(2.485, 0.480), 18.0);
    b.bolt("rear door post ~", "roof rail ~", at(2.490, 1.650), 16.0);
    // both handles share one black cup over the joint
    let ring = |a: f32, t: f32| {
        // eight sides, long ones above and below, with a scoop for the fingers
        let (sn, cs) = (t * TAU).sin_cos();
        let k = 1.0 / (cs.abs()).max(sn.abs()).max((cs.abs() + sn.abs()) * 0.700);
        [2.387 + 0.168 * a * k * cs, 1.010 + 0.069 * a * k * sn]
    };
    let cup = Mesh::grid(30, 96, |a, t| {
        let [x, z] = ring(a, t);
        let scoop = 0.008 * ease(1.0, 0.45, Vec2::new((x - 2.330) / 0.075, (z - 1.012) / 0.058).length());
        CARCASS.side(x, z, 0.0055 - 0.0045 * a.powi(10) - scoop)
    });
    b.rides("front door cup ~", cup.keep(|p| r(p).x - 2.446), Finish::Cladding, 0.2, "front door ~");
    b.rides("rear door cup ~", cup.keep(|p| 2.454 - r(p).x), Finish::Cladding, 0.2, "rear door ~");
    let bar = |x0: f32, x1: f32| Mesh::sweep(&path(&[CARCASS.side(x0, 1.012, 0.004), CARCASS.side(x0 + (x1 - x0) * 0.18, 1.012, 0.022), CARCASS.side(x0 + (x1 - x0) * 0.85, 1.012, 0.024), CARCASS.side(x1, 1.012, 0.010)], 0.006), &ellipse(0.0065, 0.0125, 14), true, false, |_| Vec3::Y, |_| 1.0);
    b.rides("front door handle ~", bar(2.252, 2.444), Finish::Cladding, 0.3, "front door ~");
    b.rides("rear door pull ~", bar(2.545, 2.456), Finish::Cladding, 0.2, "rear door ~");
    let m = c(1.352, 1.010, 1.316);
    fam::mirror(b, "front door ~", m, c(1.460, 0.800, 1.262), Vec3::new(0.128, 0.076, 0.086), 0.34, Finish::Cladding);
    let arm = [m + Vec3::new(-0.050, -0.022, 0.004), m.lerp(c(1.460, 0.800, 1.262), 0.55) - Vec3::Y * 0.012, c(1.462, 0.795, 1.250)];
    b.rides("mirror arm ~", Mesh::sweep(&path(&arm, 0.01), &ellipse(0.038, 0.030, 24), true, false, |_| Vec3::Y, |_| 1.0), Finish::Cladding, 0.3, "front door ~");
    // the corner of the window the mirror stands on, and the hinge of the rear pane
    let sail = skin.keep(|p| { let q = r(p); if q.y < 0.45 { 1.0 } else { poly(Vec2::new(q.x, q.z), &[[1.352, 1.162], [1.520, 1.168], [1.548, 1.385], [1.436, 1.288]], 0.012) } });
    b.rides("mirror sail ~", sail.offset(0.0045), Finish::Cladding, 0.2, "front door ~");
    let k = CARCASS.side(3.158, 1.300, 0.012);
    b.rides("quarter glass hinge ~", boxed(k, [0.014, 0.066, 0.034], 0.008), Finish::Black, 0.2, "body side ~");
}

fn rear(b: &mut Bench, skin: &Mesh, walls: &Mesh) {
    let (mild, soft) = (mild(), plastic());
    b.stage = 8;
    let g = skin.keep(|p| gate(p) + GAP);
    fam::lid(b, "drop gate", g, gate, |p| (r(p).y - 0.30).abs() - 0.035, [8.5, 5.0]);
    let h = skin.keep(|p| hatch(p) + GAP);
    b.sheet("tailgate", fold(h.drop(hatch_glass), 0.002, 0.016).both(), Finish::Cladding, 0.8, 7.5, &mild);
    fam::pane(b, "rear window", h.keep(hatch_glass).both(), "tailgate", 4.0, 8.0, 0.0080, Finish::Smoked, &toughened());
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
    let clear = |p: Vec3| 0.976 - p.y;
    b.sheet("tail lamp ~", lens.clone().offset(0.010).hem(0.003, 0.020, |_| true).drop(clear), Finish::RedLens, 3.0, 1.1, &soft);
    b.rides("tail turn lamp ~", lens.keep(clear).offset(0.004).hem(0.002, 0.012, |_| true), Finish::LampGlass, 0.3, "tail lamp ~");
    b.rides("tail lamp shell ~", lens.map(|p| p + Vec3::new(-0.45, 0.0, 0.85) * 0.022), Finish::Steel, 0.4, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.07, 1.5);
    b.stage = 10;
    let bumper = walls.keep(|p| (r(p).z - 0.566 + GAP).max(3.832 - r(p).x));
    b.sheet("rear bumper cover", fold(bumper, 0.003, 0.014).both(), Finish::Cladding, 3.0, 6.5, &soft);
    b.rides("rear bumper step", Mesh::grid(8, 60, |s, t| { let y = 0.62 * (t * 2.0 - 1.0); let p = CARCASS.tail(y, 0.5450, -0.012 - 0.060 * s); Vec3::new(p.x, 0.5640 + 0.0015 * ((s * 24.0).sin() * 2.0).clamp(-1.0, 1.0), p.z) }), Finish::Rubber, 0.4, "rear bumper cover");
    let m = |y: f32| CARCASS.tail(y, 0.470, 0.0015);
    b.rides("rear reflectors ~", Mesh::grid(4, 12, |s, t| { let p = m(0.560 + 0.100 * t); Vec3::new(p.x, 0.455 + 0.030 * s, p.z) }).flipped().thick(0.002), Finish::Red, 0.05, "rear bumper cover");
    b.stage = 8;
    fam::bumper(b, &CARCASS, "rear", [[4.285, 0.0], [4.275, 0.36], [4.225, 0.62]], 0.470, [0.024, 0.044], 1.6, 0.0, "rear rail ~", [4.080, 0.520]);
    b.weld("rear bumper cover", "rear bumper beam", 0.13, 0.18, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.05, 0.08, 0.8);
    b.rides("rear plate", boxed(CARCASS.tail(0.0, 0.860, 0.004), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, "drop gate");
    b.rides("plate lamp bar", Mesh::sweep(&(0..=30).map(|i| CARCASS.tail(0.215 * (i as f32 / 15.0 - 1.0), 0.965, 0.008)).collect::<Vec<_>>(), &ellipse(0.013, 0.016, 14), true, false, |_| Vec3::Y, bullet), Finish::Cladding, 0.4, "drop gate");
    b.rides("gate handle", boxed(CARCASS.tail(0.0, 1.075, 0.002), [0.075, 0.016, 0.010], 0.007), Finish::Black, 0.3, "drop gate");
    b.rides("third brake lamp", boxed(CARCASS.tail(0.0, 1.650, 0.002), [0.110, 0.011, 0.010], 0.005), Finish::RedLens, 0.2, "tailgate");
    let (a, e) = (CARCASS.tail(0.0, 1.150, 0.012), CARCASS.tail(0.330, 1.250, 0.014));
    b.rides("rear wiper", turned(a, -Vec3::Z, &[[-0.012, 0.018], [0.014, 0.016], [0.020, 0.0]], 24).with(&Mesh::tube(&[a - Vec3::Z * 0.010, a.lerp(e, 0.5) - Vec3::Z * 0.010, e], 0.0055, 8)).with(&bead(&(0..=12).map(|i| CARCASS.tail(0.10 + 0.32 * i as f32 / 12.0, 1.205 + 0.075 * i as f32 / 12.0, 0.010)).collect::<Vec<_>>(), 0.004, 0.006, false)), Finish::Black, 0.5, "tailgate");
    b.rides("fuel door", Mesh::grid(18, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; CARCASS.side(3.760 + 0.080 * w.x, 0.870 + 0.080 * w.y, 0.0075 - 0.002 * s.powi(12)) }), Finish::Cladding, 0.3, "body side left");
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
        radiator: c(0.410, 0.0, 0.640),
        half: [0.370, 0.215],
        fans: 2,
        hoses: [ENGINE.p(0.09, 0.300, -0.200), ENGINE.p(0.10, 0.050, 0.080)],
        battery: c(0.600, 0.470, 0.800),
        air: c(0.880, 0.340, 0.900),
        inlet: ENGINE.p(0.232, 0.200, -0.250),
        booster: c(1.045, 0.420, 0.900),
        washer: c(0.480, -0.590, 0.560),
        coolant: c(0.520, -0.560, 0.840),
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
    let (star, nuts) = fam::star_wheel(5, [0.052, 0.0335, 0.0520], &[[0.0, 0.046], [0.050, 0.046], [0.085, 0.052], [0.120, 0.064], [0.160, 0.076], [0.196, 0.082]], 1.0);
    let cap = turned(Vec3::X * 0.042, Vec3::X, &[[0.0, 0.033], [0.006, 0.0325], [0.010, 0.029], [0.012, 0.0]], 48);
    fam::wheels(b, o, "rear ~ corner", &star, Finish::Silver, &[("nuts", &nuts, Finish::Steel), ("cap", &cap, Finish::Silver)], [12.0, 9.5]);
    b.stage = 5;
    let small = Tyre { r: 0.330, wide: 0.150, bead: 0.2045, hub: 0.330, blocks: false }.mesh();
    let (rim, _) = crate::works::steel_wheel(0.2045, 0.060, 8, [0.0230, 0.0110], 5);
    b.lump("spare wheel", small.with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.80, p.y * 0.8, p.z * 0.80)).moved(c(3.700, 0.0, 0.580)), Finish::Tyre, 15.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.700, 0.200, 0.520), 6.0);
}

/// Four chairs, a tall plain dash and a rubber floor.
/// The open shelf before the passenger: a dark slot across the dash.
fn on_shelf(on: &dyn Fn(f32, f32, f32) -> Vec3) -> Mesh {
    let slot = |u: f32, v: f32| on(-u, v, 0.012);
    Face(&slot).tile([0.380, 1.010], [0.190, 0.030], 0.012, &[[0.0, 0.0], [0.004, 0.006], [0.009, 0.006], [0.013, 0.001]], true)
}

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &CARCASS;
    b.stage = 5;
    fam::folding_chair(b, o, &Chair { x: 2.020, y: 0.370, h: 0.800, floor: 0.440, wide: 0.255, tall: 0.590, bolster: 0.030, ribs: 0.003, cloth: Finish::Weave }, false);
    for x in BONES.seats {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", if x < 2.0 { 1 } else { 2 }), c(x, 0.300, 0.450), 12.0);
    }
    // two rear chairs on their own: each lies flat, or swings up against the wall, or comes out
    let (rx, ry, rh) = (3.040, 0.345, 0.880);
    fam::folding_chair(b, o, &Chair { x: rx, y: ry, h: rh, floor: 0.440, wide: 0.258, tall: 0.560, bolster: 0.018, ribs: 0.003, cloth: Finish::Weave }, true);
    let frame = [-0.21f32, 0.21].iter().fold(Mesh::default(), |m, y| m.with(&rod(c(rx - 0.200, ry + y, rh - 0.140), c(rx + 0.210, ry + y, rh - 0.140), 0.013))).with(&rod(c(rx - 0.170, ry - 0.21, rh - 0.140), c(rx - 0.170, ry + 0.30, rh - 0.140), 0.013)).with(&rod(c(rx + 0.180, ry - 0.21, rh - 0.140), c(rx + 0.180, ry + 0.30, rh - 0.140), 0.013));
    b.inner("rear seat frame ~", frame, Finish::Black, 3.0, "rear seat base ~");
    b.inner("rear seat hook ~", Mesh::tube(&path(&[c(rx - 0.20, ry - 0.20, rh - 0.130), c(rx - 0.235, ry - 0.20, rh - 0.170), c(rx - 0.215, ry - 0.20, rh - 0.215), c(rx - 0.190, ry - 0.20, rh - 0.180)], 0.01), 0.0045, 10), Finish::Steel, 0.1, "rear seat base ~");
    // the wall side turns on two stout brackets
    let bracket = [-0.170f32, 0.180].iter().fold(Mesh::default(), |m, x| m.with(&boxed(c(rx + x, 0.670, rh - 0.060), [0.012, 0.085, 0.022], 0.006)));
    b.inner("rear seat brackets ~", bracket, Finish::Black, 1.6, "rear seat base ~");
    b.bolt("rear seat cushion ~", "body side ~", c(rx - 0.170, 0.700, rh - 0.030), 14.0);
    b.bolt("rear seat cushion ~", "rear wheelhouse ~", c(rx + 0.180, 0.680, rh - 0.060), 14.0);
    // the legs tuck up under the cushion
    let low = |x: f32| fam::pan(&BONES, x, 0.2) + 0.018;
    let (fx, bx) = (rx - 0.150, rx + 0.165);
    let leg = |x: f32, foot: f32| [-0.17f32, 0.17].iter().fold(Mesh::default(), |m, y| m.with(&rod(c(x, ry + y, rh - 0.150), c(foot, ry + y, low(foot)), 0.012))).with(&rod(c(foot, ry - 0.19, low(foot)), c(foot, ry + 0.19, low(foot)), 0.012));
    for (n, x, foot, on) in [("rear seat front leg ~", fx, fx - 0.020, "rear floor"), ("rear seat back leg ~", bx, bx + 0.020, "boot floor")] {
        b.lump(n, leg(x, foot), Finish::Black, 1.5, n);
        b.bolt(n, "rear seat cushion ~", c(x, ry, rh - 0.140), 10.0);
        b.bolt(n, on, c(foot, ry, low(foot)), 9.0);
    }
    // the floor: ribbed rubber from pedals to tail
    let pan = |x0: f32, x1: f32, w: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 100, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, w * (t * 2.0 - 1.0)); c(x, y, fam::pan(&BONES, x, y) + 0.016 + 0.0022 * (((y * 34.0).fract().abs() - 0.5).abs() * 8.0 - 2.0).clamp(-1.0, 1.0)) });
    b.rides("floor mat", pan(1.060, 2.420, 0.770), Finish::Cloth, 16.0, "front floor");
    b.rides("rear floor mat", pan(2.430, 3.055, 0.770), Finish::Cloth, 8.0, "rear floor");
    b.rides("load floor mat", Mesh::grid(34, 60, |s, t| c(3.065 + 1.010 * s, 0.610 * (t * 2.0 - 1.0), 0.640)), Finish::Cloth, 7.0, "boot floor");
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32| Mesh::grid(40, 24, move |s, t| { let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t); c(x, o.wall(x, z, 0.095 + 0.030 * ease(0.62, 0.55, t)), z) });
    b.rides("side casing ~", casing(3.120, 4.030, 0.640, 1.185), Finish::Leather, 3.6, "body side ~");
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
    }), Finish::Leather, 3.0, 14.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.440, 0.750, 1.040), 8.0);
    let on = |y: f32, z: f32, d: f32| c(1.606 + d, y, z);
    b.rides("dial panel", boxed(on(0.370, 1.108, 0.050), [0.165, 0.052, 0.010], 0.006), Finish::Dial, 0.8, "dash");
    let brow = |u: f32, v: f32| on(-u, v, 0.054);
    b.rides("dial hood", Face(&brow).frame([-0.370, 1.108], [0.174, 0.060], 0.045, 0.011, 0.034), Finish::Leather, 0.5, "dash");
    let face = |u: f32, v: f32| on(-u, v, 0.0605);
    let face = Face(&face);
    b.rides("dial rings", [[-0.370f32, 1.112, 0.0530], [-0.478, 1.104, 0.0400], [-0.262, 1.104, 0.0400]].iter().fold(Mesh::default(), |g, k| { let (p, n) = face.spot(k[0], k[1]); g.with(&turned(p, n, &[[0.0, k[2]], [0.005, k[2] * 0.995], [0.006, k[2] * 0.975], [0.001, k[2] * 0.955]], 64)) }), Finish::Silver, 0.1, "dash");
    gear::dials(b, "dash", &face, &[
        Gauge { mid: [-0.370, 1.112], r: 0.0490, sweep: ROUND, marks: 8, fine: 3, words: &["0", "20", "40", "60", "80", "100", "120", "140"], red: 2.0, hand: 0.0 },
        Gauge { mid: [-0.478, 1.104], r: 0.0360, sweep: ROUND, marks: 9, fine: 1, words: &["0", "1", "2", "3", "4", "5", "6", "7", "8"], red: 0.80, hand: 0.0 },
        Gauge { mid: [-0.262, 1.104], r: 0.0360, sweep: [PI, 0.0], marks: 5, fine: 1, words: &["E", "", "", "", "F"], red: 2.0, hand: 0.70 },
    ]);
    // the middle: a tall silver frame round vents, radio, three knobs, and the gear lever in a ring
    let lean = |v: f32| 1.660 + 0.11 * (1.135 - v);
    let stack = |u: f32, v: f32| c(lean(v), -u, v);
    let mid = Face(&stack);
    b.rides("centre stack", mid.lid([0.0, 0.940], [0.142, 0.195], 0.045, 0.010).with(&Mesh::grid(20, 2, |s, t| { let v = 0.765 + 0.350 * s; c(lean(v) - 0.050 * t, 0.1415, v) }).both()), Finish::Silver, 2.2, "dash");
    let inner = |u: f32, v: f32| { let (p, n) = mid.spot(u, v); p + n * 0.0105 };
    let inner = Face(&inner);
    b.rides("centre panel", inner.lid([0.0, 0.942], [0.122, 0.179], 0.034, 0.002), Finish::Black, 0.8, "dash");
    b.rides("glove shelf", on_shelf(&on), Finish::Black, 0.4, "dash");
    gear::vents(b, "dash", &inner, Finish::Silver, &[[-0.0580, 1.085, 0.0500, 0.0200], [0.0580, 1.085, 0.0500, 0.0200]]);
    b.rides("radio", inner.lid([0.0, 1.012], [0.0900, 0.0400], 0.005, 0.0060), Finish::Steel, 1.6, "dash");
    b.rides("radio display", inner.lid([0.0, 1.0230], [0.0450, 0.0110], 0.002, 0.0070).with(&inner.lid([0.0, 1.0440], [0.0560, 0.0018], 0.001, 0.0068)), Finish::Dial, 0.05, "dash");
    let round = [-0.0700f32, 0.0700].iter().fold(Mesh::default(), |g, u| { let (p, n) = inner.spot(*u, 1.010); g.with(&turned(p, n, &[[0.005, 0.0145], [0.016, 0.0138], [0.018, 0.0115], [0.018, 0.0]], 40)) });
    b.rides("radio keys", gear::row(&inner, [-0.0400, 1.0000], [0.0400, 1.0000], 5, [0.0060, 0.0050], 0.0085).with(&gear::row(&inner, [-0.0720, 0.9810], [0.0720, 0.9810], 7, [0.0100, 0.0048], 0.0085)).with(&round), Finish::Black, 0.2, "dash");
    gear::knobs(b, "dash", &inner, &[[-0.0770, 0.9260, 0.0220, PI * 0.8], [0.0, 0.9260, 0.0220, PI * 0.5], [0.0770, 0.9260, 0.0220, PI * 0.6]]);
    let (ring, n) = inner.spot(0.0, 0.8300);
    b.rides("gear ring", turned(ring, n, &[[0.0, 0.0620], [0.007, 0.0610], [0.009, 0.0580], [0.008, 0.0540], [0.001, 0.0530]], 64), Finish::Silver, 0.2, "dash");
    b.rides("gear gate", turned(ring, n, &[[0.0026, 0.0550], [0.0026, 0.0]], 48).with(&inner.frame([0.0, 0.8300], [0.0130, 0.0420], 0.008, 0.004, 0.0060)), Finish::Dial, 0.3, "dash");
    b.rides("hazard switch", inner.lid([-0.0880, 0.8750], [0.0110, 0.0095], 0.003, 0.0060), Finish::Red, 0.03, "dash");
    let ends = |u: f32, v: f32| c(1.628 + 0.030 * (u / 0.76f32).powi(4), -u, v);
    for (side, u) in [("left", -0.632f32), ("right", 0.632)] {
        let [r, l, d] = gear::puff(&Face(&ends), [u, 1.050], 0.0460, 7);
        b.rides(&format!("end vent ring {side}"), r, Finish::Silver, 0.1, "dash");
        b.rides(&format!("end vent {side}"), l, Finish::Black, 0.2, "dash");
        b.rides(&format!("end vent throat {side}"), d, Finish::Dial, 0.05, "dash");
    }
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.640 + 0.420 * t, 0.850 + 0.120 * s, 0.004 + 0.008 * (s * PI).sin())).flipped().hem(0.003, 0.008, |_| true), Finish::Leather, 0.9, "dash");
    // the lever comes straight out of the ring, bent up to the hand
    let k = ring + n * 0.004 - Vec3::Y * 0.010;
    let top = k + n * 0.092 + Vec3::Y * 0.070;
    b.rides("gear lever", Mesh::tube(&path(&[k, k + n * 0.045 + Vec3::Y * 0.014, top], 0.006), 0.0085, 16), Finish::Steel, 0.6, "dash");
    b.rides("gear knob", blob(Vec3::new(0.0190, 0.0300, 0.0200)).turned(Quat::from_rotation_x(-0.5)).moved(top + n * 0.004 + Vec3::Y * 0.012), Finish::Black, 0.2, "dash");
    b.rides("stack foot", gear::console(c, &[[1.660, 0.770], [1.690, 0.745], [1.690, 0.700], [1.672, 0.620], [1.680, 0.550], [1.740, 0.505], [1.800, 0.500]], [0.120, 0.100], 0.110), Finish::Leather, 1.0, "front floor");
    b.rides("console tray", Mesh::grid(30, 20, |s, t| { let w = t * 2.0 - 1.0; c(1.560 + 0.520 * s, 0.085 * w, 0.470 + 0.050 * ease(0.0, 0.12, s) + 0.040 * w.abs().powi(6)) }).thick(0.003), Finish::Leather, 1.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.180, 0.055, 0.520), c(2.060, 0.055, 0.590), c(1.900, 0.055, 0.615)], 0.02), 0.013, 14), Finish::Black, 0.9, "front floor");
    fam::kick_trim(b, &CARCASS, &BONES);
    gear::steer(b, &gear::Helm {
        mid: c(1.735, 0.370, 1.045),
        axis: Vec3::new(0.0, 0.50, -0.87),
        wheel: Wheel { r: 0.190, grip: [0.0148, 0.0158], pad: &[[0.0, 0.046], [0.060, 0.046], [0.106, 0.040], [0.122, 0.024], [0.114, -0.010], [0.094, -0.056], [0.076, -0.094], [0.052, -0.109], [0.0, -0.111]], swell: 0.018, spokes: &[([0.098, 0.016], [0.189, 0.024], [0.024, 0.034]), ([0.058, -0.082], [0.094, -0.166], [0.020, 0.032])] },
        flat: 0.190,
        skins: [Finish::Black, Finish::Black],
        foot: c(1.400, 0.370, 0.860),
        toe: c(1.120, 0.340, 0.520),
    }, |b, on| {
        b.inner("steering wheel keys", on.lid([0.0, -0.022], [0.034, 0.0035], 0.003, 0.0215), Finish::Black, 0.05, "steering wheel");
        b.inner("steering wheel trim", on.lid([0.0, -0.126], [0.060, 0.0220], 0.010, 0.0020), Finish::Black, 0.1, "steering wheel");
    });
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
    b.bolt_once("hood frame", "radiator support", c(0.360, 0.01, 0.945), 7.0);
    b.bolt("radiator", "radiator support", c(0.392, 0.360, 0.820), 4.0);
    b.bolt("radiator", "radiator support", c(0.392, 0.360, 0.450), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.600, 0.540, 0.700), 5.0);
    b.bolt_once("battery tray", "front rail left", c(0.600, 0.500, 0.690), 5.0);
    b.bolt_once("air box", "apron left", c(0.900, 0.440, 0.860), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.420, -0.590, 0.560), 2.0);
    b.bolt_once("coolant bottle", "apron right", c(0.520, -0.600, 0.810), 2.0);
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
