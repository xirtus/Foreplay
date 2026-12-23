// SPDX-License-Identifier: MPL-2.0
//! Serge: a tall electric hatchback of the twenties in police black and white. One smooth shell
//! with no grille, half a tonne of battery between its sills, a motor on each axle, a push bar in
//! front, lamps on the roof and a hard bench behind a screen for its guests.

use crate::farm::{letters, plastic, seat};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, rod, toughened, turned};
use crate::outfit::{arms, battery, corners, cross_rib, floor, helm, pedals, post, servo, settle, skin_of, smooth_min, wall, wheel_box, wheels};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::vehicle::Matter;
use crate::works::{beam, cast_wheel, glide, inside_by, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "serge",
    trim: Trim { paint: [0.010, 0.011, 0.014], second: [0.80, 0.80, 0.79], metal: 0.0, seats: [0.050, 0.050, 0.054], carpet: [0.022, 0.022, 0.024] },
    weighs: 2060.0,
    drives: Drives { low: true, top_speed: 60.0, to_sixty: 4.9, grip: 1.0, front_drive: 0.45, redline_rpm: 16_000.0, drag_area: 0.68, spring: 46_000.0 },
    make,
};

const REAR: f32 = 2.890;
const TRACK: f32 = 1.636;
const TYRE: Tyre = Tyre { r: 0.356, wide: 0.250, bead: 0.2455, hub: 0.345, blocks: false };
const GAP: f32 = 0.0020;

// ---- the shape, all one smooth surface ----

fn middle(u: f32) -> f32 {
    glide(&[[-0.95, 0.715], [-0.86, 0.765], [-0.78, 0.812], [-0.66, 0.862], [-0.45, 0.920], [-0.20, 0.965], [0.05, 1.010], [0.30, 1.042], [0.60, 1.062], [2.40, 1.075], [2.90, 1.110], [3.30, 1.150], [3.55, 1.178], [3.72, 1.198], [3.95, 1.215]], u)
}

fn crest(u: f32) -> f32 {
    glide(&[[-0.95, 0.660], [-0.84, 0.725], [-0.72, 0.800], [-0.55, 0.875], [-0.30, 0.942], [0.0, 0.985], [0.30, 1.003], [0.70, 1.010], [1.80, 1.028], [2.40, 1.050], [2.90, 1.082], [3.30, 1.100], [3.60, 1.108], [3.95, 1.110]], u)
}

fn top(u: f32, y: f32) -> f32 {
    let y = y.abs();
    let t = ease(0.40, 0.84, y);
    // the hood lies a little lower than the wings that frame it
    let fold = 0.012 * ease(0.52, 0.66, y) * ease(0.86, 0.72, y) * ease(-0.75, -0.45, u) * ease(0.7, 0.2, u);
    middle(u) + (crest(u) - middle(u)) * t - 0.012 * (y / 0.8).powi(2) * (1.0 - t) + fold
}

fn side(u: f32, h: f32) -> f32 {
    let wide = glide(&[[-0.95, 0.875], [-0.55, 0.935], [-0.20, 0.955], [0.10, 0.957], [0.55, 0.946], [1.20, 0.940], [1.90, 0.944], [2.50, 0.955], [2.90, 0.9605], [3.25, 0.945], [3.55, 0.912], [3.90, 0.860]], u);
    let tuck = glide(&[[0.17, 0.060], [0.26, 0.030], [0.40, 0.010], [0.56, 0.0], [0.70, 0.002], [0.82, 0.014], [0.92, 0.036], [1.00, 0.066], [1.08, 0.108], [1.16, 0.160]], h);
    // hollowed low down between the wheels
    let hollow = 0.018 * ease(0.45, 0.95, u) * ease(2.45, 2.05, u) * ease(0.24, 0.40, h) * ease(0.66, 0.46, h);
    wide - tuck - hollow
}

fn nose(y: f32, h: f32) -> f32 {
    let y = y.abs();
    let plan = glide(&[[0.0, -0.888], [0.20, -0.882], [0.40, -0.858], [0.55, -0.822], [0.70, -0.758], [0.80, -0.678], [0.88, -0.570], [0.94, -0.42], [1.0, -0.20]], y);
    // a full brow, a hollow face under it, then the lip over the only opening
    let brow = 0.004 * ease(0.58, 0.68, h) + 0.026 * ease(0.70, 0.62, h) * ease(0.44, 0.52, h) * ease(0.64, 0.48, y);
    plan + brow + 0.055 * ease(0.31, 0.19, h) + 0.012 * ease(0.70, 0.80, h)
}

fn tail(y: f32, h: f32) -> f32 {
    let back = glide(&[[0.24, 3.735], [0.32, 3.790], [0.44, 3.842], [0.58, 3.863], [0.68, 3.860], [0.80, 3.832], [0.92, 3.790], [1.02, 3.752], [1.10, 3.732], [1.16, 3.742], [1.24, 3.752]], h);
    back - 0.175 * (y.abs() / 0.9).powf(2.7)
}

fn screen(y: f32, h: f32) -> f32 {
    let k = ((h - 1.05) / 0.515).max(-0.05);
    let a = y.abs() / (0.790 - 0.21 * k);
    0.330 + 0.960 * k - 0.045 * (k.clamp(0.0, 1.0) * PI).sin() + (0.300 - 0.170 * k) * a.powf(2.3)
}

fn back(y: f32, h: f32) -> f32 {
    let k = ((h - 1.180) / 0.390).max(0.0);
    3.690 - 1.060 * k + 0.130 * (k.clamp(0.0, 1.0) * PI).sin() - (0.090 - 0.02 * k) * (y / 0.62).powi(2)
}

fn flank(u: f32, h: f32) -> f32 {
    0.838 - 0.400 * (h - 1.0) - 0.18 * (h - 1.0).max(0.0).powi(2) - 0.115 * ease(2.0, 3.7, u) - 0.02 * ease(1.2, 0.5, u)
}

/// The tables below are for a car whose waist sits lower; this is by how much it is raised.
fn raised(h: f32) -> f32 {
    0.055 * ease(0.50, 0.95, h) * ease(1.50, 1.18, h)
}

fn lower(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y - raised(p.y));
    let e = 0.004;
    let slope = Vec2::new(top(u, y + e) - top(u, y - e), top(u + e, y) - top(u - e, y)).length() / (2.0 * e);
    let over = (h - top(u, y)) / (1.0 + slope * slope).sqrt();
    let shell = smooth_max(over, (y - side(u, h)) * 0.95, 0.075);
    let front = smooth_max(shell, (nose(y, h) - u) * 0.90, 0.070);
    smooth_max(front, (u - tail(y, h)) * 0.94, 0.045)
}

fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs().min(0.95), p.y);
    let steep = |f: fn(f32, f32) -> f32| {
        let e = 0.004;
        1.0 / (1.0 + ((f(y + e, h) - f(y - e, h)) / (2.0 * e)).powi(2) + ((f(y, h + e) - f(y, h - e)) / (2.0 * e)).powi(2)).sqrt()
    };
    let d = u - 1.620;
    let roof = 1.624 - if d < 0.0 { 0.075 * (-d / 0.50).powf(2.1) } else { 0.058 * (d / 1.02).powf(2.1) } - 0.050 * (y / 0.55).powf(2.4);
    let lid = smooth_max(h - roof, (y - flank(u, h)) * 0.91, 0.080);
    let front = smooth_max(lid, (screen(y, h) - u) * steep(screen), 0.050);
    smooth_max(front, (u - back(y, h)) * steep(back), 0.045)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 0.90 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.045) }
}

// ---- where it is cut; every function is below zero inside ----

fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y - raised(p.y))
}

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.55 { return 0.2; }
    let v = Vec3::new(v.x, v.y, p.y);
    [[0.0, 0.402], [REAR, 0.396]].map(|a| {
        let d = Vec2::new(v.x - a[0], v.z - 0.350);
        if d.y > 0.0 { d.length() - a[1] } else { d.x.abs() - a[1] + 0.10 * d.y.abs() }
    }).into_iter().fold(1.0, f32::min)
}

/// Belongs to the glasshouse rather than the body.
fn upper(p: Vec3) -> f32 {
    0.012 - lower(p)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    smooth_max(v.y - (flank(v.x, v.z) - 0.058), v.x - 1.262 + 0.05 * (v.y / 0.55).powi(2), 0.030).max(upper(p))
}

fn skylight(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.y), &[[1.335, -0.5], [1.320, 0.485], [1.60, 0.510], [2.10, 0.505], [2.530, 0.470], [2.545, -0.5]], 0.012).max(1.40 - v.z)
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    smooth_max(v.y - (flank(v.x, v.z) - 0.085), (2.665 - v.x).max(v.x - 3.440 + 0.05 * (v.y / 0.6).powi(2)), 0.040).max(1.12 - v.z)
}

/// The back door, glass and all.
fn gate(p: Vec3) -> f32 {
    let v = q(p);
    let half = glide(&[[0.690, 0.470], [0.74, 0.520], [0.86, 0.575], [0.98, 0.605], [1.08, 0.625], [1.16, 0.640], [1.24, 0.632], [1.36, 0.590], [1.46, 0.548], [1.58, 0.500]], v.z);
    smooth_max(v.y - half, 0.700 - v.z, 0.050).max(2.600 - v.x)
}

fn side_glass(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.42 { return 1.0; }
    corners(Vec2::new(v.x, v.z), &[[0.700, 1.030], [0.780, 1.083], [0.960, 1.210], [1.140, 1.330], [1.310, 1.415], [1.480, 1.470], [1.650, 1.498], [1.850, 1.505], [2.050, 1.492], [2.250, 1.455], [2.450, 1.395], [2.650, 1.313], [2.820, 1.228], [2.930, 1.165], [2.880, 1.128], [2.600, 1.095], [2.200, 1.072], [1.700, 1.055], [1.100, 1.040]], 0.008)
}

fn fore(h: f32) -> f32 { 0.735 - 0.030 * ease(0.75, 0.30, h) }
fn mid(h: f32) -> f32 { 1.815 - 0.020 * ease(0.90, 0.35, h) }
fn aft(h: f32) -> f32 {
    glide(&[[0.30, 2.400], [0.42, 2.440], [0.56, 2.520], [0.70, 2.620], [0.84, 2.705], [0.98, 2.745], [1.14, 2.760]], h)
}
const SILL: f32 = 0.335;

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    let edge = -0.742 + 0.075 * (v.y / 0.5).powi(2) + 0.14 * (v.y / 0.62).powi(6);
    let near = 0.430 + 0.250 * (v.y / 0.79).powf(2.3);
    smooth_max(edge - v.x, v.y - 0.575 - 0.120 * ease(-0.55, 0.45, v.x), 0.060).max(v.x - near).max(0.72 - v.z)
}

fn lamp(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.38 { return 1.0; }
    let hold = glide(&[[-0.835, 0.690], [-0.78, 0.712], [-0.70, 0.752], [-0.58, 0.812], [-0.46, 0.866], [-0.34, 0.912], [-0.26, 0.938]], v.x);
    let half = glide(&[[-0.835, 0.012], [-0.78, 0.040], [-0.70, 0.056], [-0.58, 0.056], [-0.46, 0.043], [-0.34, 0.022], [-0.26, 0.002]], v.x);
    ((v.z - hold).abs() - half).max(v.x + 0.262).max(glide(&[[-0.84, 0.435], [-0.70, 0.560], [-0.50, 0.670], [-0.26, 0.745]], v.x) - v.y)
}

/// The lamps behind, from the lid round the corner to a point on the side.
fn tail_lamp(p: Vec3) -> f32 {
    let v = q(p);
    if v.x < 3.2 { return 1.0; }
    let s = v.y + 0.9 * (tail(0.0, v.z) - v.x);
    corners(Vec2::new(s, v.z), &[[0.400, 0.985], [0.640, 0.934], [0.880, 0.905], [1.030, 0.914], [1.110, 0.965], [1.270, 1.052], [1.040, 1.046], [0.800, 1.034], [0.560, 1.016], [0.405, 1.000]], 0.008)
}

fn strobe(p: Vec3) -> f32 {
    let v = q(p);
    if v.x > -0.3 { return 1.0; }
    corners(Vec2::new(v.y, v.z), &[[0.615, 0.545], [0.900, 0.560], [0.915, 0.592], [0.890, 0.604], [0.600, 0.585]], 0.006)
}

fn mouth(p: Vec3) -> f32 {
    let v = q(p);
    if v.x > -0.3 { return 1.0; }
    corners(Vec2::new(v.y, v.z), &[[-0.5, 0.270], [0.52, 0.272], [0.600, 0.292], [0.520, 0.350], [0.440, 0.366], [-0.5, 0.372]], 0.010)
}

/// The front cover: all of the face below the lamps and the hood.
fn face(p: Vec3) -> f32 {
    let v = q(p);
    let line = glide(&[[-0.90, 0.70], [-0.70, 0.752], [-0.47, 0.862]], v.x);
    (v.x + 0.455).max((v.z - line).min(v.y - 0.45))
}

fn rump(p: Vec3) -> f32 {
    let v = q(p);
    (3.230 - v.x).max(v.z - 0.705 + 0.030 * ease(3.7, 3.3, v.x))
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&whole, at(u, y, h), off)
}

fn mild() -> Matter { metal(1.75e8, 3.1e8, 0.80) }
fn hot() -> Matter { metal(4.2e8, 6.2e8, 0.40) }

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(whole, at(3.93, 0.0, 0.17), at(-0.95, 1.02, 1.67), 0.017, 0.0005);
    let skin = skin.keep(|p| 0.196 - p.y).drop(arch);

    // glass first, then everything else from what is left
    b.stage = 5;
    let (front, sky, rear) = (skin.keep(|p| wind(p) + 0.003), skin.keep(|p| skylight(p) + 0.003), skin.keep(|p| rear_light(p) + 0.003));
    b.sheet("windscreen", front.clone().offset(-0.002).both(), Finish::Glass, 5.0, 18.0, &laminated());
    b.sheet("roof glass", sky.clone().offset(-0.002).both(), Finish::Pane, 5.0, 16.0, &laminated());
    b.sheet("rear window", rear.clone().offset(-0.002).both(), Finish::Pane, 4.0, 10.0, &toughened());
    for (n, g, on) in [("windscreen seal", &front, "roof"), ("roof glass seal", &sky, "roof"), ("rear window seal", &rear, "tailgate")] {
        b.rides(n, Mesh::sweep(&rim_of(&g.both(), 420), &ellipse(0.0060, 0.0032, 10), true, true, |_| Vec3::Y, |_| 1.0), Finish::Rubber, 0.6, on);
    }
    // the glass is printed black round its edge
    b.rides("windscreen border", front.offset(-0.0065).keep(|p| -(wind(p) + 0.034)).both(), Finish::Black, 0.3, "windscreen");
    b.rides("rear window border", rear.offset(-0.0065).keep(|p| -(rear_light(p) + 0.045)).both(), Finish::Black, 0.3, "rear window");

    let holes = skin.drop(wind).drop(skylight).drop(side_glass).drop(lamp).drop(tail_lamp).drop(strobe).drop(mouth);
    let body = holes.drop(|p| gate(p) - GAP).drop(|p| hood(p) - GAP);
    let cowl = |p: Vec3| { let v = q(p); (v.x - 1.05).max(0.430 + 0.250 * (v.y / 0.79).powf(2.3) - v.x).max(-upper(p) - 0.0).max(v.y - 0.72) };
    let door = |p: Vec3| { let v = q(p); smooth_max((fore(v.z) - v.x).max(v.x - aft(v.z)), SILL - v.z, 0.030).max(-upper(p)).max(0.5 - v.y) };
    b.stage = 2;
    let roof = |p: Vec3| if q(p).x < 2.70 { upper(p) } else { 1.205 - p.y };
    let high = body.keep(roof);
    b.sheet("roof", fold(high, 0.002, 0.012).both(), Finish::Paint, 1.0, 14.0, &mild);
    let low = body.drop(roof);
    b.stage = 6;
    let doors = low.keep(|p| door(p) + GAP);
    b.sheet("front door ~", fold(doors.keep(|p| q(p).x - mid(p.y) + GAP), 0.0018, 0.020), Finish::Second, 0.9, 13.5, &mild);
    b.sheet("rear door ~", fold(doors.keep(|p| mid(p.y) + GAP - q(p).x), 0.0018, 0.020), Finish::Second, 0.9, 12.0, &mild);
    let rest = low.drop(|p| door(p) - GAP).drop(cowl);
    b.stage = 7;
    let wing = rest.drop(|p| face(p) - GAP).keep(|p| (q(p).x - fore(p.y) + GAP).max(SILL - 0.03 - p.y));
    b.sheet("front wing ~", fold(wing, 0.0018, 0.013), Finish::Paint, 0.9, 4.6, &mild);
    b.stage = 2;
    let flanks = rest.drop(|p| rump(p) - GAP).keep(|p| (fore(p.y) + GAP - q(p).x).min(p.y - SILL + 0.03 - GAP).max(0.10 - q(p).x));
    b.sheet("body side ~", fold(flanks, 0.0018, 0.012), Finish::Paint, 1.0, 19.0, &mild);
    b.stage = 9;
    b.sheet("front bumper cover", rest.keep(|p| face(p) + GAP).both().hem(0.0025, 0.013, |_| true), Finish::Paint, 3.0, 6.0, &plastic());
    // painted above, bare and dark below
    let aft_cover = rest.keep(|p| rump(p) + GAP);
    let dark = |p: Vec3| p.y - glide(&[[0.0, 0.470], [0.45, 0.472], [0.70, 0.440], [0.90, 0.330]], p.x.abs());
    b.sheet("rear bumper cover", aft_cover.clone().both().hem(0.0025, 0.013, |_| true), Finish::Paint, 3.0, 5.5, &plastic());
    b.rides("rear apron", aft_cover.keep(dark).both().offset(0.0022).hem(0.0015, 0.005, |_| true), Finish::Black, 1.2, "rear bumper cover");
    b.rides("cowl louvre", low.keep(cowl).both().offset(-0.003).with(&(0..9).fold(Mesh::default(), |m, i| { let y = 0.07 * (i as f32 - 4.0); m.with(&boxed(lay(0.460 + 0.250 * (y.abs() / 0.79f32).powf(2.3), y, 1.10, 0.0), [0.024, 0.0025, 0.010], 0.001)) })), Finish::Black, 1.2, "scuttle box");

    b.stage = 8;
    let bonnet = holes.keep(|p| hood(p) + GAP).drop(upper);
    b.sheet("hood", fold(bonnet.clone(), 0.0018, 0.013).both(), Finish::Paint, 1.0, 9.5, &metal(1.2e8, 2.4e8, 0.35));
    let brace = |p: Vec3| { let i = hood(p); (-(i + 0.070)).min(((q(p).y - 0.45 * ((q(p).x + 0.15) / 0.45).abs()).abs() - 0.038).min((q(p).x + 0.15).abs() - 0.040)).max(i + 0.014) };
    b.sheet("hood frame", bonnet.offset(-0.016).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 6.0, &metal(1.2e8, 2.4e8, 0.35));
    b.stage = 6;
    let lid = holes.drop(rear_light).keep(|p| gate(p) + GAP);
    b.sheet("tailgate", fold(lid.clone(), 0.0018, 0.013).both(), Finish::Paint, 1.0, 13.5, &mild);
    b.sheet("tailgate frame", lid.offset(-0.018).keep(|p| (gate(p) + 0.010).max(-0.075 - gate(p).max(0.70 - p.y))).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 9.0, &mild);
    let lip: Vec<Vec3> = (0..=70).map(|i| { let y = 0.600 * (i as f32 / 35.0 - 1.0); lay(3.735 - 0.17 * (y.abs() / 0.9).powf(2.7), y, 1.245, 0.002) }).collect();
    b.rides("tailgate lip", Mesh::sweep(&lip, &[[-0.050, -0.004], [0.004, -0.006], [0.018, 0.012], [0.012, 0.016], [-0.050, 0.003]].map(Vec2::from), true, false, |_| Vec3::Y, bullet), Finish::Black, 0.8, "tailgate");

    // side glass has no frame, only a black seal it slides in
    b.stage = 6;
    let line = metal(2.2e8, 3.6e8, 0.6);
    let square = [Vec2::new(-0.010, -0.010), Vec2::new(0.010, -0.010), Vec2::new(0.010, 0.010), Vec2::new(-0.010, 0.010)];
    for (n, a, z, kg, on) in [("front door", 0.0f32, 1.808f32, 4.6f32, "front door ~"), ("rear door", 1.832, 2.500, 3.6, "rear door ~"), ("quarter", 2.525, 9.0, 1.5, "body side ~")] {
        let pane = skin.keep(|p| (side_glass(p) + 0.006).max(a - q(p).x).max(q(p).x - z));
        b.sheet(&format!("{n} glass ~"), pane.clone().offset(-0.003), Finish::Pane, 4.0, kg, &toughened());
        b.caged(&format!("{n} glass seal ~"), Mesh::sweep(&rim_of(&pane, 260), &ellipse(0.0080, 0.0045, 10), true, true, |_| Vec3::X, |_| 1.0), Mesh::sweep(&rim_of(&pane, 60), &square, true, true, |_| Vec3::X, |_| 1.0), Finish::Black, 1.0, 1.2, &line);
        b.weld(&format!("{n} glass ~"), &format!("{n} glass seal ~"), 0.03, 0.06, 1.6);
        b.weld(&format!("{n} glass seal ~"), on, 0.06, 0.05, 5.0);
    }
    b.stage = 2;
    let pillar = skin.keep(|p| (side_glass(p) - 0.001).max((q(p).x - 1.820).abs() - 0.052)).offset(0.0004);
    b.rides("centre post cover ~", pillar, Finish::Black, 0.4, "centre post ~");

    // black lips round the wheels, and black sills
    let trim = |k: usize| skin.keep(move |p| { let (r, u) = [(0.402, 0.0), (0.396, REAR)][k]; let d = Vec2::new(q(p).x - u, p.y - 0.350); (if d.y > 0.0 { d.length() } else { d.x.abs() + 0.10 * d.y.abs() }) - r - 0.050 }).drop(|p| 0.55 - p.x).offset(0.0035).hem(0.002, 0.012, |_| true);
    b.stage = 7;
    b.rides("front arch lip ~", trim(0).keep(|p| 0.30 - p.y), Finish::Black, 0.7, "front wing ~");
    b.stage = 2;
    b.rides("rear arch lip ~", trim(1).keep(|p| 0.30 - p.y), Finish::Black, 0.7, "body side ~");
    b.rides("sill cover ~", skin.keep(|p| (p.y - 0.322).max(0.40 - q(p).x).max(q(p).x - 2.50).max(0.5 - p.x)).offset(0.0045).hem(0.002, 0.010, |_| true), Finish::Black, 2.0, "body side ~");

    lamps(b, &skin);
}

fn lamps(b: &mut Bench, skin: &Mesh) {
    b.stage = 9;
    let cover = skin.keep(|p| lamp(p) + 0.0015);
    b.sheet("headlamp ~", cover.clone().hem(0.0015, 0.010, |_| true), Finish::LampGlass, 3.0, 1.8, &plastic());
    let deep = |d: f32| move |p: Vec3| p + Vec3::new(-0.45, -0.20, -0.80) * (0.006 + d * (lamp(p) / -0.024).clamp(0.0, 1.0).sqrt());
    b.rides("headlamp shell ~", cover.clone().map(deep(0.055)), Finish::Black, 1.0, "headlamp ~");
    let mut cups = Mesh::default();
    for (u, h, r) in [(-0.745f32, 0.728f32, 0.027f32), (-0.655, 0.772, 0.031), (-0.545, 0.824, 0.028)] {
        let m = lay(u, 0.80, h + raised(h), -0.034);
        cups.add(&turned(m, Vec3::new(0.25, 0.0, 0.97), &[[-0.018, 0.0], [-0.010, r * 0.6], [0.008, r], [0.011, r + 0.002], [0.008, r + 0.003]], 36));
        cups.add(&blob(Vec3::new(0.70 * r, 0.70 * r, 0.012)).moved(m));
    }
    b.rides("headlamp lenses ~", cups, Finish::Chrome, 0.6, "headlamp ~");
    // a thin line of light along the upper edge
    let brow: Vec<Vec3> = (0..=40).map(|i| { let u = -0.80 + 0.48 * i as f32 / 40.0; let h = glide(&[[-0.835, 0.702], [-0.78, 0.752], [-0.70, 0.808], [-0.58, 0.868], [-0.46, 0.909], [-0.34, 0.934]], u) - 0.010; lay(u, 0.80, h + raised(h), -0.009) }).collect();
    b.rides("headlamp light strip ~", Mesh::sweep(&brow, &ellipse(0.0045, 0.0035, 8), true, false, |_| Vec3::Y, |_| 1.0), Finish::White, 0.1, "headlamp ~");
    b.rides("low lamp ~", skin.keep(|p| strobe(p) + 0.0015).hem(0.0015, 0.008, |_| true), Finish::LampGlass, 0.4, "front bumper cover");
    let beads = (0..5).fold(Mesh::default(), |m, i| { let y = 0.650 + 0.050 * i as f32; m.with(&boxed(at(nose(y, 0.575) + 0.022, y, 0.573 + 0.003 * i as f32), [0.016, 0.010, 0.006], 0.004)) });
    b.rides("low lamp cups ~", beads.with(&skin.keep(|p| strobe(p) + 0.0015).map(|p| p + Vec3::new(-0.3, 0.0, -0.95) * 0.030)), Finish::Steel, 0.2, "front bumper cover");
    b.rides("mouth", Mesh::grid(8, 60, |s, t| { let y = 0.62 * (2.0 * t - 1.0); at(nose(y, 0.32) + 0.050, y, 0.262 + 0.118 * s) }).with(&(0..4).fold(Mesh::default(), |m, i| { let l: Vec<Vec3> = (0..=40).map(|k| { let y = 0.53 * (k as f32 / 20.0 - 1.0); at(nose(y, 0.32) + 0.024, y, 0.288 + 0.021 * i as f32) }).collect(); m.with(&Mesh::sweep(&l, &ellipse(0.012, 0.0028, 8), true, false, |_| Vec3::Y, |_| 1.0)) })), Finish::Black, 1.0, "front bumper cover");

    b.stage = 6;
    let red = skin.keep(|p| tail_lamp(p) + 0.0015);
    for (n, m, on) in [("outer tail lamp", red.drop(|p| gate(p) - GAP), "body side ~"), ("inner tail lamp", red.keep(|p| gate(p) + GAP), "tailgate")] {
        b.sheet(&format!("{n} ~"), m.clone().hem(0.0015, 0.010, |_| true), Finish::RedLens, 3.0, 0.9, &plastic());
        b.weld(&format!("{n} ~"), on, 0.03, 0.06, 1.5);
        b.rides(&format!("{n} shell ~"), m.map(|p| p + Vec3::new(-0.30, 0.0, 0.95) * 0.034), Finish::Steel, 0.4, &format!("{n} ~"));
    }
    let c: Vec<Vec3> = path(&[lay(3.44, 0.95, 1.064, -0.012), lay(3.60, 0.90, 0.999, -0.012), lay(3.72, 0.76, 0.989, -0.012), lay(3.75, 0.66, 1.012, -0.012), lay(3.72, 0.76, 1.066, -0.012), lay(3.62, 0.86, 1.074, -0.012)], 0.01);
    b.rides("tail lamp hook ~", Mesh::sweep(&c, &ellipse(0.0075, 0.0060, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::White, 0.1, "outer tail lamp ~");
    b.rides("rear reflector ~", Mesh::grid(4, 20, |s, t| { let y = 0.560 + 0.190 * t; lay(tail(y, 0.440), y, 0.425 + 0.020 * s, 0.005) }), Finish::RedLens, 0.1, "rear bumper cover");
    let y0 = |y: f32, h: f32, o: f32| lay(tail(y, h), y, h, o);
    b.rides("rear plate", Mesh::grid(8, 20, |s, t| y0(0.152 * (2.0 * t - 1.0), 0.810 + 0.150 * s, 0.006)).thick(0.0015), Finish::White, 0.3, "tailgate");
    b.rides("rear plate holder", Mesh::grid(8, 20, |s, t| y0(0.162 * (2.0 * t - 1.0), 0.802 + 0.166 * s, 0.003)), Finish::Black, 0.1, "tailgate");

    for (n, u, h) in [("front door", 1.600f32, 0.985f32), ("rear door", 2.560, 1.010)] {
        let l: Vec<Vec3> = (0..=16).map(|i| lay(u - 0.105 + 0.21 * i as f32 / 16.0, 0.95, h, 0.0025)).collect();
        b.rides(&format!("{n} handle ~"), Mesh::sweep(&l, &ellipse(0.0025, 0.0125, 14), true, false, |_| Vec3::Y, bullet), Finish::Black, 0.3, &format!("{n} ~"));
    }
    let m = at(0.960, 1.000, 1.150);
    let egg = Mesh::grid(40, 60, |s, t| {
        let (a, e) = (s * PI, t * TAU);
        let k = |v: f32| v.signum() * v.abs().powf(0.62);
        let r = a.sin().max(0.0).powf(0.62);
        m + Vec3::new(0.108 * k(e.cos()) * r, 0.062 * k(e.sin()) * r, 0.082 * a.cos().max(-0.35) - 0.016 * k(e.cos()) * r)
    }).weld(1e-5);
    b.rides("mirror ~", egg.with(&Mesh::sweep(&path(&[at(0.960, 0.915, 1.102), at(0.950, 0.840, 1.085)], 0.01), &ellipse(0.036, 0.014, 18), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Paint, 1.0, "front door ~");
    b.rides("mirror glass ~", Mesh::grid(2, 40, |s, t| { let (y, x) = (t * TAU).sin_cos(); let k = |v: f32| v.signum() * v.abs().powf(0.62); m + Vec3::new(0.095 * k(x) * s, 0.052 * k(y) * s, -0.0305) }), Finish::Mirror, 0.2, "front door ~");
    let mut w = Mesh::default();
    for (y, l) in [(0.52f32, 0.62f32), (-0.10, 0.50)] {
        let on = |y: f32, h: f32| at(screen(y, h) - 0.013, y, h);
        let foot = on(y, 1.095);
        w.add(&rod(foot, on(y - 0.5 * l, 1.145), 0.0045)).add(&blob(Vec3::new(0.014, 0.012, 0.014)).moved(foot));
        w.add(&Mesh::tube(&(0..=20).map(|i| { let k = i as f32 / 20.0; on(y - 0.02 - l * k, 1.128 + 0.024 * k) }).collect::<Vec<_>>(), 0.0050, 8));
    }
    b.stage = 8;
    b.rides("wipers", w, Finish::Black, 1.2, "scuttle box");
}

/// What makes it a police car.
fn duty(b: &mut Bench) {
    b.stage = 10;
    // letters read from front to back on the left, from back to front on the right
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let on = |a: f32, h: f32, long: f32, u: f32| { let x = u + s * (a - 0.5 * long); lay(x, 0.95, h, 0.0022) * Vec3::new(s, 1.0, 1.0) };
        let word = letters("POLICE", 0.200, |a, h| on(a, 0.665 + h, 0.98, 1.560));
        // the word runs over the shut line between the doors
        let door = |rear: bool| word.clone().keep(move |p| { let d = -p.z - 1.808; if rear { 0.006 - d } else { d + 0.006 } });
        b.rides(&format!("lettering front {n}"), door(false), Finish::Black, 0.05, &format!("front door {n}"));
        b.rides(&format!("lettering rear {n}"), door(true), Finish::Black, 0.05, &format!("rear door {n}"));
        b.rides(&format!("number {n}"), letters("17", 0.105, |a, h| on(a, 0.840 + h, 0.16, 3.16)), Finish::White, 0.02, &format!("body side {n}"));
    }
    b.rides("lettering behind", letters("POLICE", 0.075, |a, h| lay(tail(0.0, 0.73), a - 0.19 - 0.0, 0.722 + h * 0.8, 0.003) * Vec3::new(-1.0, 1.0, 1.0)), Finish::White, 0.03, "tailgate");

    // the bar on the roof: a low black tray, coloured ends, white lamps between
    let roof_at = |u: f32, y: f32| settle(&cabin, at(u, y, 1.62), 0.0).y;
    let (u, h) = (1.780, roof_at(1.780, 0.0) + 0.042);
    let wide = |t: f32| 0.600 * (2.0 * t - 1.0);
    let tray = Mesh::sweep(&(0..=40).map(|i| at(u + 0.035 * (wide(i as f32 / 40.0) / 0.6).powi(4), wide(i as f32 / 40.0), h)).collect::<Vec<_>>(), &[[-0.140, -0.012], [0.140, -0.012], [0.146, 0.0], [0.140, 0.008], [-0.140, 0.008], [-0.146, 0.0]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0);
    let feet = [1.0f32, -1.0].iter().fold(tray, |m, s| { let r = roof_at(u, 0.530); m.with(&boxed(at(u, 0.545 * s, 0.5 * (h + r) - 0.004), [0.022, 0.5 * (h - r) + 0.004, 0.070], 0.008)) });
    b.lump("light bar", feet, Finish::Black, 14.0, "light bar");
    let lens = |a: f32, z: f32| Mesh::grid(24, 40, move |s, t| {
        let y = a + (z - a) * s;
        let e = t * TAU;
        let k = |v: f32| v.signum() * v.abs().powf(0.45);
        let end = (1.0 - ((s - 0.5).abs() * 2.0).powi(12)).max(0.0).sqrt();
        at(u + 0.035 * (y / 0.6).powi(4) + 0.134 * k(e.cos()) * (0.94 + 0.06 * end), y, h + 0.031 + 0.026 * k(e.sin()) * (0.90 + 0.10 * end))
    });
    b.inner("light bar red lens", lens(0.150, 0.590), Finish::RedLens, 0.8, "light bar");
    b.inner("light bar blue lens", lens(-0.590, -0.150), Finish::BlueLens, 0.8, "light bar");
    b.inner("light bar clear lens", lens(-0.146, 0.146), Finish::LampGlass, 0.5, "light bar");
    let mut cups = Mesh::default();
    for i in 0..12 {
        let y = 0.095 * (i as f32 - 5.5);
        for s in [1.0f32, -1.0] {
            let m = at(u + 0.092 * s, y, h + 0.030);
            cups.add(&boxed(m, [0.040, 0.016, 0.004], 0.003));
            for j in 0..3 {
                cups.add(&turned(m + Vec3::new(0.026 * (j as f32 - 1.0), 0.0, -0.004 * s), -Vec3::Z * s, &[[0.0, 0.004], [0.010, 0.012], [0.011, 0.0125]], 16));
            }
        }
    }
    b.inner("light bar lamps", cups, Finish::Chrome, 1.0, "light bar");
    for s in [-0.545f32, 0.545] {
        b.bolt_once("light bar", "roof", at(u - 0.050, s, roof_at(u, 0.530)), 9.0);
        b.bolt_once("light bar", "roof", at(u + 0.050, s, roof_at(u, 0.530)), 9.0);
    }

    // push bar: two plates, three tubes and a wrap to either side
    let mut bar = Mesh::default();
    let f = |y: f32| nose(y, 0.50) - 0.060;
    for s in [1.0f32, -1.0] {
        let edge = path(&[at(-0.915, 0.300 * s, 0.300), at(-0.965, 0.300 * s, 0.360), at(-0.985, 0.300 * s, 0.520), at(-0.970, 0.300 * s, 0.720), at(-0.930, 0.300 * s, 0.840)], 0.012);
        bar.add(&Mesh::sweep(&edge, &[[-0.0045, -0.038], [0.0045, -0.038], [0.0045, 0.038], [-0.0045, 0.038]].map(Vec2::from), true, false, |_| Vec3::X, |t| 0.72 + 0.28 * (t * PI).sin()));
        let wrap = path(&[at(-0.975, 0.300 * s, 0.470), at(f(0.45) - 0.02, 0.45 * s, 0.470), at(f(0.62), 0.62 * s, 0.470), at(f(0.76), 0.77 * s, 0.470), at(f(0.86), 0.875 * s, 0.470), at(-0.50, 0.970 * s, 0.470)], 0.012);
        bar.add(&Mesh::tube(&wrap, 0.019, 18)).add(&blob(Vec3::splat(0.019)).moved(at(-0.50, 0.970 * s, 0.470)));
    }
    for (u, h) in [(-0.985f32, 0.470f32), (-0.980, 0.620), (-0.945, 0.810)] {
        bar.add(&rod(at(u, -0.300, h), at(u, 0.300, h), 0.019));
    }
    // rubber down the front of the plates
    b.stage = 11;
    let sketch = Mesh::grid(24, 32, |s, t| at(-0.950 - 0.072 * (s * PI).sin().max(0.0).sqrt(), 0.31 * (2.0 * t - 1.0), 0.31 + 0.52 * s));
    b.caged("push bar", bar, sketch, Finish::Black, 3.0, 15.0, &hot());
    b.rides("push bar pads ~", Mesh::sweep(&path(&[at(-0.998, 0.300, 0.370), at(-1.022, 0.300, 0.520), at(-1.008, 0.300, 0.715)], 0.012), &ellipse(0.016, 0.012, 14), true, false, |_| Vec3::X, bullet), Finish::Rubber, 0.6, "push bar");
    b.sheet("push bar bracket ~", beam(&[at(-0.700, 0.300, 0.335), at(-0.80, 0.300, 0.322), at(-0.930, 0.300, 0.330)], 0.012, 0.024), Finish::Black, 3.0, 2.2, &hot());
    for (n, y, g) in [("red", 0.130f32, Finish::RedLens), ("blue", -0.130, Finish::BlueLens)] {
        b.rides(&format!("push bar {n} lamp"), boxed(at(-1.002, y, 0.620), [0.062, 0.014, 0.010], 0.005), g, 0.2, "push bar");
        b.rides(&format!("push bar {n} lamp case"), boxed(at(-0.990, y, 0.620), [0.070, 0.021, 0.012], 0.005), Finish::Black, 0.3, "push bar");
    }
    b.rides("front plate", boxed(at(-0.990, 0.0, 0.545), [0.152, 0.036, 0.0015], 0.001), Finish::White, 0.2, "push bar");

    // the lamp by the left post, turned from inside
    b.stage = 10;
    let c = at(0.690, 0.905, 1.215);
    let aim = Vec3::new(0.10, 0.02, 1.0).normalize();
    b.rides("spot lamp", turned(c, aim, &[[-0.070, 0.0], [-0.066, 0.030], [-0.040, 0.058], [0.010, 0.075], [0.034, 0.077], [0.038, 0.073]], 44).with(&rod(c - Vec3::Y * 0.05, at(0.765, 0.790, 1.115), 0.011)), Finish::Black, 1.4, "screen post left");
    b.rides("spot lamp glass", turned(c, aim, &[[0.034, 0.073], [0.041, 0.050], [0.043, 0.0]], 40), Finish::LampGlass, 0.2, "screen post left");
    b.rides("spot lamp bowl", turned(c, aim, &[[-0.030, 0.0], [-0.022, 0.040], [0.010, 0.064], [0.030, 0.070]], 40), Finish::Chrome, 0.2, "screen post left");
    let mut whips = Mesh::default();
    for y in [-0.22f32, 0.22] {
        let foot = settle(&cabin, at(2.600, y, 1.58), 0.0);
        whips.add(&turned(foot, Vec3::Y, &[[0.0, 0.020], [0.010, 0.018], [0.030, 0.006], [0.034, 0.0]], 24)).add(&rod(foot + Vec3::Y * 0.03, foot + Vec3::new(0.0, 0.42, -0.05), 0.0018));
    }
    b.rides("radio whips", whips, Finish::Black, 0.3, "roof");

    // inside: a screen between front and back, a hard bench, radios, a computer on an arm
    b.stage = 5;
    let part = |y: f32, h: f32| at(1.905 + 0.030 * ease(0.9, 1.3, h), y, h);
    let half = |h: f32| glide(&[[0.36, 0.74], [0.95, 0.745], [1.15, 0.700], [1.30, 0.625], [1.44, 0.540]], h);
    let slab = |lo: f32, hi: f32, o: f32| Mesh::grid(((hi - lo) / 0.02) as usize, 70, move |s, t| { let h = lo + (hi - lo) * s; part(half(h) * (2.0 * t - 1.0), h) - Vec3::Z * o });
    b.sheet("partition", slab(0.40, 1.445, 0.0).drop(|p| (p.x.abs() - half(p.y) + 0.05).max(0.955 - p.y).max(p.y - 1.41)).hem(0.004, 0.015, |_| true), Finish::Black, 1.2, 13.0, &mild());
    b.rides("partition window", slab(0.945, 1.425, 0.004).keep(|p| p.x.abs() - half(p.y) + 0.035), Finish::Pane, 6.0, "partition");
    let bars = (0..9).fold(Mesh::default(), |m, i| { let y = 0.13 * (i as f32 - 4.0); let hi = if y.abs() > 0.45 { 1.20 } else { 1.41 }; m.with(&rod(part(y, 0.955) + Vec3::Z * 0.014, part(y, hi) + Vec3::Z * 0.014, 0.0055)) });
    b.rides("partition bars", bars.with(&rod(part(-0.66, 1.17) + Vec3::Z * 0.014, part(0.66, 1.17) + Vec3::Z * 0.014, 0.0065)), Finish::Steel, 3.0, "partition");
    let bench = Mesh::grid(60, 90, |s, t| {
        let y = 0.690 * (2.0 * t - 1.0);
        let l = Curve::new(&[[2.110, 0.340], [2.105, 0.530], [2.140, 0.560], [2.300, 0.530], [2.540, 0.505], [2.620, 0.530], [2.680, 0.700], [2.760, 0.920], [2.815, 1.040], [2.850, 1.045]]);
        let [u, h] = l.at(l.len() * s);
        // two hollows to sit in, and a channel down the middle
        let dip = 0.035 * ((y.abs() - 0.345) / 0.24).clamp(-1.0, 1.0).powi(2);
        at(u - dip * ease(0.45, 0.62, s), y, h + dip * ease(0.10, 0.22, s) * ease(0.62, 0.45, s))
    });
    b.sheet("rear seat", bench, Finish::Black, 4.0, 19.0, &plastic());
    b.lump("console", boxed(at(1.330, 0.0, 0.480), [0.115, 0.110, 0.330], 0.02), Finish::Black, 14.0, "console");
    let mut keys = Mesh::default();
    for r in 0..3 {
        for k in 0..5 {
            keys.add(&boxed(at(1.120 + 0.028 * r as f32, 0.040 * (k as f32 - 2.0), 0.594), [0.015, 0.005, 0.010], 0.003));
        }
    }
    b.inner("switch panel", keys, Finish::Steel, 0.6, "console");
    let radio = |u: f32| boxed(at(u, 0.0, 0.592), [0.090, 0.004, 0.034], 0.003);
    b.inner("radio faces", radio(1.250).with(&radio(1.340)).with(&radio(1.430)), Finish::Dial, 0.6, "console");
    b.inner("radio microphone", boxed(at(1.300, 0.085, 0.622), [0.026, 0.020, 0.038], 0.012).with(&coil(at(1.340, 0.095, 0.600), at(1.500, 0.095, 0.600), 0.008, 0.0022, 16.0)), Finish::Rubber, 0.3, "console");
    let arm = rod(at(1.180, -0.080, 0.59), at(1.180, -0.150, 0.800), 0.016);
    b.inner("computer", arm.with(&boxed(at(1.170, -0.200, 0.815), [0.155, 0.011, 0.115], 0.006)).with(&boxed(Vec3::ZERO, [0.155, 0.105, 0.008], 0.006).turned(bevy_math::Quat::from_rotation_x(-0.30)).moved(at(1.040, -0.200, 0.915))), Finish::Black, 4.5, "console");
    b.inner("computer screen", boxed(Vec3::ZERO, [0.143, 0.092, 0.001], 0.001).turned(bevy_math::Quat::from_rotation_x(-0.30)).moved(at(1.050, -0.200, 0.917)), Finish::Dial, 0.3, "console");
    let mut rows = Mesh::default();
    for r in 0..5 {
        for k in 0..14 {
            rows.add(&boxed(at(1.120 + 0.020 * r as f32, -0.075 - 0.0192 * k as f32, 0.829), [0.008, 0.002, 0.008], 0.0015));
        }
    }
    b.inner("computer keys", rows, Finish::Under, 0.2, "console");
    b.stage = 6;
    b.lump("equipment box", boxed(at(3.260, 0.180, 0.735), [0.360, 0.125, 0.260], 0.015).with(&boxed(at(3.260, -0.390, 0.700), [0.160, 0.090, 0.240], 0.012)), Finish::Black, 32.0, "equipment box");
    let mut latches = Mesh::default();
    for y in [0.0f32, 0.36] {
        latches.add(&boxed(at(3.524, y, 0.800), [0.024, 0.030, 0.006], 0.004));
    }
    b.inner("equipment box latches", latches.with(&rod(at(3.54, 0.10, 0.74), at(3.54, 0.26, 0.74), 0.007)), Finish::Steel, 0.6, "equipment box");
    b.bolt("equipment box", "boot floor", at(3.080, 0.36, 0.60), 8.0);
    b.bolt("equipment box", "boot floor", at(3.440, 0.36, 0.60), 8.0);
}

fn shell(b: &mut Bench) {
    let (mild, hot) = (metal(1.9e8, 3.2e8, 0.70), metal(3.1e8, 4.6e8, 0.50));
    let press = metal(9.5e8, 1.25e9, 0.16);
    b.stage = 0;
    b.sheet("front rail ~", beam(&[at(-0.660, 0.490, 0.445), at(-0.20, 0.490, 0.450), at(0.300, 0.500, 0.445)], 0.042, 0.068), Finish::Alloy, 3.3, 12.0, &hot);
    b.sheet("rail foot ~", beam(&[at(0.200, 0.498, 0.445), at(0.330, 0.510, 0.430), at(0.500, 0.590, 0.345), at(0.680, 0.720, 0.275), at(0.900, 0.790, 0.262)], 0.050, 0.080), Finish::Under, 4.0, 14.0, &press);
    // pressed hot, like the posts: past the bulkhead nothing is meant to give
    b.sheet("inner foot ~", beam(&[at(0.260, 0.475, 0.440), at(0.480, 0.450, 0.420), at(0.640, 0.440, 0.372), at(0.900, 0.440, 0.350), at(1.230, 0.440, 0.350)], 0.036, 0.036), Finish::Under, 2.6, 5.5, &press);
    b.sheet("bulkhead crossmember", beam(&[at(0.500, -0.780, 0.430), at(0.505, 0.0, 0.430), at(0.500, 0.780, 0.430)], 0.026, 0.050), Finish::Under, 2.2, 7.0, &press);
    b.sheet("sill ~", beam(&[at(0.690, 0.838, 0.262), at(1.60, 0.838, 0.262), at(2.460, 0.838, 0.264)], 0.040, 0.066), Finish::Under, 2.0, 18.0, &hot);
    b.sheet("rear rail ~", beam(&[at(2.280, 0.770, 0.290), at(2.430, 0.680, 0.345), at(2.580, 0.575, 0.465), at(2.89, 0.545, 0.520), at(3.30, 0.545, 0.490), at(3.700, 0.535, 0.480)], 0.040, 0.052), Finish::Alloy, 2.2, 11.0, &hot);
    let flat = |_: f32| 0.0;
    b.sheet("front floor", floor(0.560, 1.760, 0.800, 0.3175, flat), Finish::Under, 0.9, 16.0, &mild);
    b.sheet("rear floor", floor(1.750, 2.420, 0.800, 0.3175, flat).with(&Mesh::grid(12, 80, |s, t| at(2.420 + 0.100 * s, 0.78 * (2.0 * t - 1.0), 0.3175 + 0.262 * s))).weld(6e-3), Finish::Under, 0.9, 12.0, &mild);
    b.sheet("boot floor", Mesh::grid(66, 60, |s, t| {
        let (u, y) = (2.500 + 1.190 * s, 0.640 * (2.0 * t - 1.0));
        at(u, y, 0.592 + 0.005 * ((y * 28.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s))
    }), Finish::Alloy, 2.0, 17.0, &mild);
    for (i, u) in [1.200f32, 1.650, 2.150].into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), cross_rib(u, 0.795, 0.055, 0.045, |_| 0.316), Finish::Under, 1.6, 5.0, &hot);
    }
    // the battery hangs under the floor in a tray of its own, bolted along both sills
    b.sheet("battery tray", Mesh::grid(100, 76, |s, t| {
        let (k, w) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let lip = ease(0.955, 0.985, k.abs()).max(ease(0.940, 0.975, w.abs()));
        at(1.530 + 0.880 * k, 0.755 * w, 0.170 + 0.118 * lip)
    }), Finish::Alloy, 3.0, 54.0, &metal(1.6e8, 2.4e8, 0.25));
    b.lump("battery pack", (0..4).fold(boxed(at(1.530, 0.0, 0.196), [0.690, 0.016, 0.810], 0.006), |m, i| m.with(&boxed(at(1.530, 0.345 * (i as f32 - 1.5), 0.245), [0.158, 0.036, if i == 0 || i == 3 { 0.740 } else { 0.805 }], 0.008))), Finish::Black, 455.0, "battery pack");
    b.inner("battery cables", Mesh::tube(&path(&[at(0.740, 0.060, 0.262), at(0.600, 0.060, 0.262), at(0.330, 0.080, 0.300), at(0.120, 0.090, 0.390)], 0.015), 0.011, 12).with(&Mesh::tube(&path(&[at(2.330, 0.060, 0.262), at(2.460, 0.060, 0.300), at(2.640, 0.080, 0.400)], 0.015), 0.011, 12)), Finish::Amber, 5.0, "battery pack");
    b.stage = 1;
    b.sheet("bulkhead", wall(0.470, 0.785, 0.330, 0.965), Finish::Under, 1.3, 13.0, &mild);
    b.sheet("scuttle box", beam(&[at(0.665, -0.740, 0.945), at(0.540, -0.40, 0.975), at(0.500, 0.0, 0.985), at(0.540, 0.40, 0.975), at(0.665, 0.740, 0.945)], 0.050, 0.030), Finish::Under, 1.2, 8.0, &mild);
    b.sheet("hinge post ~", post(&[at(0.735, 0.842, 0.275), at(0.735, 0.850, 0.60), at(0.745, 0.815, 0.920)], 0.034, 0.046), Finish::Under, 1.8, 8.0, &press);
    let up = |k: &[Vec3], w: f32, d: f32| post(&path(k, 0.05).into_iter().map(|p| if p.y > 1.06 { inside_by(cabin, p, 0.012 + w.hypot(d)) } else { p }).collect::<Vec<_>>(), w, d);
    b.sheet("screen post ~", up(&[at(0.745, 0.795, 0.915), at(0.800, 0.775, 1.040), at(0.980, 0.730, 1.190), at(1.200, 0.650, 1.360), at(1.390, 0.600, 1.470)], 0.017, 0.022), Finish::Under, 2.0, 4.6, &press);
    b.sheet("centre post ~", up(&[at(1.830, 0.845, 0.275), at(1.830, 0.855, 0.60), at(1.820, 0.815, 0.980), at(1.820, 0.760, 1.120), at(1.820, 0.660, 1.330), at(1.820, 0.600, 1.500)], 0.022, 0.040), Finish::Under, 2.0, 8.5, &press);
    b.sheet("rear post ~", up(&[at(2.490, 0.800, 0.620), at(2.780, 0.790, 0.920), at(3.020, 0.745, 1.110), at(2.980, 0.690, 1.210), at(2.760, 0.640, 1.340), at(2.580, 0.590, 1.450)], 0.022, 0.034), Finish::Under, 1.6, 7.0, &hot);
    b.sheet("roof rail ~", up(&[at(1.350, 0.590, 1.450), at(1.850, 0.590, 1.530), at(2.600, 0.570, 1.440)], 0.020, 0.018), Finish::Under, 1.8, 4.2, &hot);
    let bow = |u: f32, w: f32| Mesh::grid(8, 50, move |s, t| { let y = 0.560 * (2.0 * t - 1.0); let p = inside_by(cabin, at(u + w * (2.0 * s - 1.0), y, 1.58), 0.012 + 0.018 * (s * PI).sin()); Vec3::new(y, p.y, p.z) });
    b.sheet("screen header", bow(1.330, 0.040), Finish::Under, 1.2, 2.2, &hot);
    b.sheet("rear header", bow(2.565, 0.034), Finish::Under, 1.2, 2.2, &hot);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.630, 0.925], 0.410, [0.330, 0.790], 0.80), Finish::Alloy, 1.6, 7.0, &mild);
    b.sheet("apron ~", Mesh::grid(60, 30, |s, t| {
        let u = -0.560 + 1.030 * s;
        let near = ease(0.24, 0.12, u.abs());
        let (y, h) = if t < 0.65 { let k = t / 0.65; (0.545 + 0.050 * k - 0.030 * near * k, 0.470 + 0.330 * k) } else { let k = (t - 0.65) / 0.35; (0.595 - 0.030 * near + (0.150 + 0.030 * near) * k, 0.800 + 0.020 * k) };
        at(u, y, h + 0.055 * ease(-0.56, 0.3, u) * t)
    }), Finish::Alloy, 2.0, 11.0, &hot);
    b.sheet("upper rail ~", beam(&[at(-0.560, 0.700, 0.690), at(-0.300, 0.740, 0.775), at(0.150, 0.760, 0.850), at(0.750, 0.785, 0.865)], 0.026, 0.028), Finish::Under, 1.6, 4.6, &hot);
    let frame = Mesh::grid(24, 74, |s, t| at(-0.580, 0.660 * (2.0 * t - 1.0), 0.300 + 0.490 * s)).drop(|p| (p.x.abs() - 0.40).max((p.y - 0.475).abs() - 0.135));
    b.sheet("radiator support", frame.hem(0.004, 0.026, |p| p.x.abs() < 0.65), Finish::Under, 1.4, 6.0, &mild);
    // under the front lid, a tub for luggage where an engine would be
    b.sheet("front trunk", Mesh::grid(50, 60, |s, t| {
        let (k, w) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let e = |v: f32| (1.0 - (v * 1.30).abs().powi(8)).max(0.0).powf(0.30);
        let e = e(k) * e(w);
        at(-0.090 + 0.470 * k, 0.630 * w, 0.850 - 0.225 * e)
    }), Finish::Carpet, 3.0, 5.0, &plastic());
    b.sheet("tail wall", Mesh::grid(14, 64, |s, t| { let y = 0.640 * (2.0 * t - 1.0); let h = 0.420 + 0.260 * s; at(tail(y, h) - 0.095, y, h) }), Finish::Under, 1.2, 6.0, &mild);
    b.stage = 7;
    b.sheet("wheel arch liner ~", Mesh::grid(48, 16, |s, t| {
        let w = PI * (s * 1.06 - 0.03);
        let (u, h) = (-0.425 * w.cos(), 0.350 + 0.425 * w.sin().max(-0.12));
        at(u, 0.915 - 0.285 * t, h)
    }), Finish::Black, 1.5, 1.6, &plastic());
    b.stage = 3;
    b.sheet("front cradle", beam(&[at(-0.330, -0.360, 0.255), at(-0.330, 0.360, 0.255)], 0.036, 0.030).with(&beam(&[at(0.330, -0.380, 0.255), at(0.330, 0.380, 0.255)], 0.036, 0.030)).with(&beam(&[at(-0.340, 0.360, 0.255), at(0.340, 0.390, 0.255)], 0.036, 0.030)).with(&beam(&[at(-0.340, -0.360, 0.255), at(0.340, -0.390, 0.255)], 0.036, 0.030)), Finish::Black, 2.4, 19.0, &hot);
    b.sheet("rear cradle", beam(&[at(2.640, -0.440, 0.300), at(2.640, 0.440, 0.300)], 0.036, 0.030).with(&beam(&[at(3.170, -0.440, 0.300), at(3.170, 0.440, 0.300)], 0.036, 0.030)).with(&beam(&[at(2.630, 0.430, 0.300), at(3.180, 0.430, 0.300)], 0.036, 0.034)).with(&beam(&[at(2.630, -0.430, 0.300), at(3.180, -0.430, 0.300)], 0.036, 0.034)), Finish::Black, 2.4, 20.0, &hot);
    b.stage = 8;
    let across = |d: f32, h: f32| (0..=12).map(|i| { let y = 0.660 * (i as f32 / 6.0 - 1.0); at(nose(y, h) + d, y, h) }).collect::<Vec<_>>();
    b.sheet("front bumper beam", beam(&across(0.130, 0.440), 0.026, 0.056), Finish::Alloy, 2.6, 6.5, &hot);
    let foam = Matter { density: 60.0, young: 2.0e7, yield_curve: vec![[0.0, 4.0e5], [0.8, 9.0e5]], ..plastic() };
    b.sheet("front bumper foam", beam(&across(0.075, 0.440), 0.018, 0.050), Finish::White, 12.0, 0.8, &foam);
    b.sheet("crash can ~", beam(&[at(-0.735, 0.490, 0.442), at(-0.690, 0.490, 0.443), at(-0.640, 0.490, 0.444)], 0.034, 0.050), Finish::Alloy, 2.0, 1.4, &mild);
    b.sheet("rear bumper beam", beam(&(0..=12).map(|i| { let y = 0.640 * (i as f32 / 6.0 - 1.0); at(tail(y, 0.52) - 0.052, y, 0.520) }).collect::<Vec<_>>(), 0.024, 0.052), Finish::Alloy, 2.2, 5.0, &hot);
}

/// A motor lying across the car with its gears, its brain on top, and shafts to both hubs.
fn motor(b: &mut Bench, n: &str, u: f32, h: f32, kg: f32) {
    let m = at(u, 0.0, h);
    // finned round the barrel
    let ribs: Vec<[f32; 2]> = [[0.0, 0.0], [0.0, 0.112]].into_iter().chain((0..12).flat_map(|i| { let x = 0.010 + 0.0165 * i as f32; [[x, 0.120], [x + 0.006, 0.120], [x + 0.007, 0.111], [x + 0.0155, 0.111]] })).chain([[0.215, 0.120], [0.225, 0.110], [0.225, 0.0]]).collect();
    let drum = turned(m + Vec3::new(0.030, 0.0, -0.060), Vec3::X, &ribs, 60);
    let gears = boxed(m + Vec3::new(-0.040, 0.0, 0.010), [0.070, 0.115, 0.165], 0.05).with(&turned(m + Vec3::new(-0.105, 0.0, 0.075), -Vec3::X, &[[0.0, 0.085], [0.020, 0.080], [0.030, 0.050], [0.030, 0.0]], 40));
    // a leg each to the cradle, ahead and behind
    let legs = if n == "engine" { [-0.330f32, 0.330] } else { [-0.220, 0.310] }.map(|d| at(u + d - 0.030, 0.0, 0.300));
    let drum = drum.with(&rod(m + Vec3::new(0.140, -0.06, -0.10), legs[1] + Vec3::X * 0.180, 0.026));
    let gears = gears.with(&rod(m + Vec3::new(-0.050, -0.06, 0.12), legs[0] - Vec3::X * 0.080, 0.026));
    b.lump(&format!("{n} motor"), drum, Finish::Alloy, 0.55 * kg, n);
    b.lump(&format!("{n} gears"), gears, Finish::Alloy, 0.27 * kg, n);
    b.lump(&format!("{n} inverter"), boxed(m + Vec3::new(0.060, 0.155, -0.020), [0.190, 0.036, 0.130], 0.012).with(&boxed(m + Vec3::new(0.060, 0.193, -0.020), [0.165, 0.006, 0.105], 0.004)), Finish::Black, 0.18 * kg, n);
    b.inner(&format!("{n} cables"), (0..3).fold(Mesh::default(), |g, i| g.with(&Mesh::tube(&path(&[m + Vec3::new(0.10 + 0.04 * i as f32, 0.150, -0.140), m + Vec3::new(0.10 + 0.04 * i as f32, 0.120, -0.200), m + Vec3::new(0.12 + 0.04 * i as f32, 0.020, -0.190)], 0.008), 0.009, 12))), Finish::Amber, 2.0, n);
    let cup = |p: Vec3, d: Vec3| turned(p, d, &[[0.0, 0.0], [0.0, 0.048], [0.05, 0.048], [0.07, 0.032], [0.12, 0.017], [0.12, 0.0]], 28);
    let hub = at(if n == "engine" { 0.0 } else { REAR }, TRACK * 0.5 - 0.130, TYRE.hub);
    let inn = m + Vec3::new(0.265, 0.0, 0.040);
    b.inner(&format!("{n} half shaft ~"), rod(inn, hub, 0.0135).with(&cup(inn, (hub - inn).normalize())).with(&cup(hub, (inn - hub).normalize())), Finish::Black, 5.5, n);
}

fn works(b: &mut Bench) {
    b.stage = 4;
    motor(b, "engine", 0.030, 0.400, 78.0);
    motor(b, "rear motor", REAR - 0.030, 0.400, 98.0);
    b.stage = 3;
    arms(b, TYRE.hub, TRACK, [0.560, 0.350], [0.600, 0.262], true);
    b.lump("steering rack", rod(at(0.185, -0.36, 0.330), at(0.185, 0.36, 0.330), 0.024).with(&rod(at(0.185, 0.36, 0.330), at(0.130, TRACK * 0.5 - 0.145, 0.280), 0.009)).with(&rod(at(0.185, -0.36, 0.330), at(0.130, 0.145 - TRACK * 0.5, 0.280), 0.009)).with(&boxed(at(0.215, 0.14, 0.355), [0.090, 0.045, 0.045], 0.02)), Finish::Alloy, 13.0, "steering rack");
    // five links to each back wheel
    let g = "rear ~ corner";
    let hub = at(REAR, TRACK * 0.5 - 0.085, TYRE.hub);
    let o = |x: f32, y: f32, z: f32| hub + Vec3::new(x, y, z);
    b.lump("rear lower arm ~", boxed(at(REAR + 0.130, 0.560, 0.262), [0.170, 0.022, 0.050], 0.016).with(&rod(at(REAR + 0.130, 0.395, 0.262), o(-0.040, -0.110, -0.120), 0.022)), Finish::Black, 7.0, g);
    b.inner("rear links ~", rod(at(REAR - 0.160, 0.400, 0.300), o(-0.045, -0.080, 0.120), 0.014).with(&rod(at(REAR - 0.100, 0.440, 0.470), o(-0.050, 0.140, 0.050), 0.014)).with(&rod(at(REAR + 0.080, 0.440, 0.470), o(-0.050, 0.140, -0.040), 0.014)).with(&rod(at(REAR - 0.300, 0.560, 0.330), o(-0.050, -0.110, 0.030), 0.014)), Finish::Black, 5.0, g);
    b.inner("rear upright ~", Mesh::tube(&path(&[o(-0.040, -0.120, -0.03), o(-0.050, 0.0, 0.0), o(-0.050, 0.145, 0.0)], 0.01), 0.030, 14).with(&rod(o(-0.05, 0.0, 0.0), o(0.07, 0.0, 0.0), 0.040)), Finish::Alloy, 9.0, g);
    b.inner("rear spring ~", coil(at(REAR + 0.130, 0.575, 0.285), at(REAR + 0.130, 0.565, 0.500), 0.055, 0.0075, 5.0), Finish::Black, 5.0, g);
    let (p, r) = (o(-0.070, -0.040, -0.110), at(REAR + 0.090, 0.610, 0.735));
    b.lump("rear damper ~", rod(p, p.lerp(r, 0.62), 0.024).with(&rod(p, r, 0.0095)), Finish::Black, 3.5, g);
    b.inner("rear brake disc ~", turned(o(0.0, 0.0, 0.0), Vec3::X, &[[0.0, 0.07], [0.0, 0.1675], [0.010, 0.1675], [0.010, 0.155], [0.016, 0.155], [0.016, 0.1675], [0.026, 0.1675], [0.026, 0.09], [0.050, 0.085], [0.050, 0.0]], 80), Finish::Steel, 9.0, g);
    b.inner("rear caliper ~", boxed(o(0.012, 0.030, -0.135), [0.040, 0.070, 0.034], 0.012), Finish::Iron, 4.0, g);
    b.stage = 4;
    let mut fins = boxed(at(-0.625, 0.0, 0.470), [0.385, 0.150, 0.012], 0.004);
    for i in 0..48 {
        fins.add(&boxed(at(-0.625, 0.0, 0.326 + 0.0062 * i as f32), [0.382, 0.0005, 0.016], 0.0002));
    }
    b.caged("radiator", fins, boxed(at(-0.625, 0.0, 0.470), [0.400, 0.155, 0.015], 0.012), Finish::Black, 1.0, 10.0, &metal(1.0e8, 2.0e8, 0.4));
    battery(b, at(0.330, -0.420, 0.800), 5.0);
    servo(b, at(0.468, 0.400, 0.700), 0.085);
    b.lump("heat pump", boxed(at(0.350, -0.10, 0.680), [0.230, 0.090, 0.080], 0.03).with(&rod(at(0.300, 0.14, 0.560), at(0.300, 0.30, 0.560), 0.055)), Finish::Black, 24.0, "heat pump");
    b.stage = 10;
    let line = Curve::new(&[[0.048, 0.0], [0.048, 0.0310], [0.047, 0.0420], [0.050, 0.0600], [0.056, 0.0850], [0.061, 0.1100], [0.063, 0.1320], [0.062, 0.1500], [0.056, 0.1610]]);
    let (star, nuts) = cast_wheel(10, [0.0115, 0.0100], &line, TYRE.bead / 0.1812);
    let wide = |m: Mesh| m.map(|p| Vec3::new(if p.x < 0.0 { p.x * 1.24 } else { p.x * 1.12 }, p.y, p.z));
    let nuts = nuts.with(&turned(Vec3::X * 0.0445, Vec3::X, &[[0.0, 0.040], [0.008, 0.038], [0.012, 0.028], [0.0135, 0.0]], 48));
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front ~ corner", "rear ~ corner"], (&wide(star), Finish::Silver, 11.5), (&wide(nuts), Finish::Steel, 0.7), None, 12.0);
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    let (cushion, back_) = seat(1.500, 0.385, 0.570, 0.255, 0.50, 0.640, 0.36, 5.0);
    let rest = boxed(at(2.020, 0.385, 1.265), [0.130, 0.080, 0.045], 0.04).map(|p| p + Vec3::Z * 0.10).with(&rod(at(1.890, 0.335, 1.14), at(1.915, 0.335, 1.22), 0.006)).with(&rod(at(1.890, 0.435, 1.14), at(1.915, 0.435, 1.22), 0.006));
    b.lump("front seat cushion ~", cushion, Finish::Leather, 11.0, "front seat ~");
    b.lump("front seat back ~", back_.map(|p| Vec3::new(p.x, p.y, p.z + 0.05 * ease(0.60, 1.2, p.y))).with(&rest), Finish::Leather, 11.0, "front seat ~");
    b.inner("front seat runners ~", boxed(at(1.480, 0.200, 0.380), [0.016, 0.050, 0.22], 0.006).with(&boxed(at(1.480, 0.570, 0.380), [0.016, 0.050, 0.22], 0.006)), Finish::Steel, 5.0, "front seat ~");
    let mat = |a: f32, z: f32| Mesh::grid(50, 60, move |s, t| at(a + (z - a) * s, 0.780 * (2.0 * t - 1.0), 0.331));
    b.rides("front carpet", mat(0.520, 1.755), Finish::Carpet, 7.0, "front floor");
    b.rides("rear carpet", mat(1.765, 2.410), Finish::Rubber, 5.0, "rear floor");
    b.rides("boot mat", Mesh::grid(20, 30, |s, t| at(2.92 + 0.74 * s, 0.61 * (2.0 * t - 1.0), 0.602)), Finish::Carpet, 3.0, "boot floor");
    b.rides("kick panel ~", Mesh::grid(20, 30, |s, t| at(0.480 + 0.300 * s, 0.792 + 0.012 * s, 0.335 + 0.60 * t)), Finish::Carpet, 0.7, "hinge post ~");
    b.stage = 6;
    let steel = metal(1.9e8, 3.2e8, 0.6);
    for (n, a, z) in [("front door", 0.815f32, 1.775f32), ("rear door", 1.870, 2.480)] {
        let casing = Mesh::grid(50, 60, |s, t| {
            let (u, h) = (a + (z - a) * s, 0.370 + 0.655 * t);
            let rest = 0.060 * ease(0.50, 0.56, t) * ease(0.72, 0.64, t) * ease(0.10, 0.24, s) * ease(0.98, 0.88, s);
            at(u, 0.835 - 0.045 * ease(0.72, 1.0, t) - rest, h)
        });
        b.sheet(&format!("{n} casing ~"), casing.clone(), if a < 1.0 { Finish::Leather } else { Finish::Black }, 2.0, 4.5, &steel);
        b.weld(&format!("{n} casing ~"), &format!("{n} ~"), 0.20, 0.10, 3.0);
        b.sheet(&format!("{n} beam ~"), beam(&[at(a - 0.045, 0.875, 0.560), at((a + z) * 0.5, 0.885, 0.540), at(z + 0.010, 0.880, 0.520)], 0.012, 0.024), Finish::Under, 2.0, 3.4, &metal(9.0e8, 1.2e9, 0.15));
        b.weld(&format!("{n} beam ~"), &format!("{n} ~"), 0.085, 0.09, 9.0);
        b.weld(&format!("{n} beam ~"), &format!("{n} casing ~"), 0.14, 0.30, 4.0);
        if a < 1.0 {
            b.rides("door button ~", turned(at(1.330, 0.772, 0.795), Vec3::Y, &[[0.0, 0.010], [0.004, 0.010], [0.005, 0.0]], 20).with(&Mesh::grid(3, 40, |s, t| at(0.93 + 0.70 * t, 0.8285, 0.880 + 0.010 * s))), Finish::Steel, 0.1, "front door casing ~");
        }
    }
    b.stage = 5;
    // a plain shelf, one long vent, a strip of wood, and a single screen for everything
    let dash = Curve::new(&[[0.620, 0.985], [0.760, 1.005], [0.900, 0.992], [0.985, 0.962], [1.005, 0.940], [0.990, 0.918], [0.985, 0.870], [1.000, 0.850], [0.985, 0.800], [0.900, 0.735], [0.80, 0.700]]);
    let bend = |y: f32| 0.055 * (y / 0.76f32).powi(4);
    b.sheet("dash", Mesh::grid(54, 110, |s, t| { let [u, h] = dash.at(dash.len() * s); let y = 0.765 * (2.0 * t - 1.0); at(u + bend(y), y, h - 0.030 * (y / 0.76).powi(4)) }), Finish::Leather, 3.0, 19.0, &plastic());
    let on = |y: f32, h: f32, d: f32| at(0.987 + bend(y) + d, y, h - 0.030 * (y / 0.76f32).powi(4));
    b.rides("dash veneer", Mesh::grid(6, 90, |s, t| on(0.735 * (2.0 * t - 1.0), 0.872 + 0.034 * s, 0.006)), Finish::Wood, 0.8, "dash");
    b.rides("dash vent", Mesh::grid(4, 90, |s, t| on(0.735 * (2.0 * t - 1.0), 0.910 + 0.016 * s, 0.004)), Finish::Black, 0.3, "dash");
    let lean = bevy_math::Quat::from_rotation_x(-0.12);
    b.rides("middle screen", boxed(Vec3::ZERO, [0.168, 0.098, 0.007], 0.006).turned(lean).moved(at(1.060, 0.0, 0.930)).with(&rod(at(1.050, 0.0, 0.900), at(0.985, 0.0, 0.900), 0.022)), Finish::Black, 3.0, "dash");
    b.rides("middle screen glass", boxed(Vec3::ZERO, [0.161, 0.091, 0.001], 0.001).turned(lean).moved(at(1.0682, 0.0, 0.931)), Finish::Dial, 0.4, "dash");
    let mut marks = Mesh::default();
    let glass = |x: f32, y: f32| at(1.0700, 0.0, 0.931) + lean * Vec3::new(-x, y, 0.0);
    for (a, z) in [([0.045f32, -0.080f32], [0.020f32, 0.030f32]), ([0.020, 0.030], [0.075, 0.075]), ([-0.045, -0.060], [0.150, 0.010]), ([0.100, -0.085], [0.085, 0.085])] {
        marks.add(&rod(glass(a[0], a[1]), glass(z[0], z[1]), 0.0012));
    }
    for i in 0..7 {
        marks.add(&boxed(glass(-0.135 + 0.045 * i as f32, -0.082), [0.007, 0.0045, 0.0006], 0.0005));
    }
    b.rides("middle screen map", marks, Finish::White, 0.05, "dash");
    helm(b, at(1.205, 0.385, 0.920), Vec3::new(0.0, 0.40, -0.92), 0.178, 0.0150, &[1.65, -1.65, PI], at(0.900, 0.385, 0.785), at(0.300, 0.300, 0.420), Finish::Leather);
    pedals(b, 0.640, 0.480, &[[0.36, 0.070], [0.20, 0.026]], "bulkhead");
    b.rides("mirror inside", boxed(at(1.215, 0.0, 1.440), [0.120, 0.030, 0.010], 0.009).with(&rod(at(1.205, 0.0, 1.455), at(1.175, 0.0, 1.500), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("dash camera", boxed(at(1.150, -0.140, 1.455), [0.040, 0.026, 0.026], 0.010).with(&turned(at(1.124, -0.140, 1.455), Vec3::Z, &[[0.0, 0.016], [0.010, 0.014], [0.011, 0.0]], 24)), Finish::Black, 0.3, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.160, 0.070, 0.008], 0.007).turned(bevy_math::Quat::from_rotation_x(-1.15)).moved(at(1.330, 0.330 * s, 1.492)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.7, "roof");
    b.rides("headlining ~", Mesh::grid(50, 10, |s, t| { let (u, y) = (1.360 + 1.180 * s, 0.505 + 0.075 * t); inside_by(cabin, at(u, y, 1.55), 0.050) }), Finish::Lining, 0.8, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front rail ~", "rail foot ~", 0.05, 48.0), ("rail foot ~", "front floor", 0.10, 20.0), ("rail foot ~", "bulkhead", 0.12, 20.0), ("rail foot ~", "sill ~", 0.07, 36.0), ("rail foot ~", "hinge post ~", 0.12, 26.0), ("front floor", "bulkhead", 0.10, 8.0), ("inner foot ~", "rail foot ~", 0.08, 40.0), ("inner foot ~", "front floor", 0.06, 18.0), ("inner foot ~", "floor crossmember 1", 0.07, 20.0), ("inner foot ~", "bulkhead crossmember", 0.07, 24.0), ("bulkhead crossmember", "rail foot ~", 0.08, 30.0), ("bulkhead crossmember", "bulkhead", 0.05, 12.0), ("bulkhead crossmember", "hinge post ~", 0.24, 24.0), ("crash can ~", "front rail ~", 0.04, 14.0), ("crash can ~", "front bumper beam", 0.06, 14.0),
        ("sill ~", "front floor", 0.06, 9.0), ("sill ~", "rear floor", 0.06, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("floor crossmember 1", "front floor", 0.02, 8.0), ("floor crossmember 2", "front floor", 0.02, 8.0), ("floor crossmember 3", "rear floor", 0.02, 8.0), ("floor crossmember 1", "sill ~", 0.06, 9.0), ("floor crossmember 2", "sill ~", 0.06, 9.0), ("floor crossmember 3", "sill ~", 0.06, 9.0),
        ("rear rail ~", "rear floor", 0.09, 9.0), ("rear rail ~", "boot floor", 0.09, 9.0), ("rear rail ~", "sill ~", 0.08, 12.0), ("boot floor", "rear floor", 0.05, 7.0), ("boot floor", "tail wall", 0.06, 7.0), ("tail wall", "rear rail ~", 0.09, 10.0), ("tail wall", "rear bumper beam", 0.06, 10.0),
        ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "hinge post ~", 0.09, 10.0), ("hinge post ~", "sill ~", 0.06, 11.0), ("hinge post ~", "bulkhead", 0.30, 9.0), ("hinge post ~", "body side ~", 0.09, 7.0), ("sill ~", "body side ~", 0.07, 7.0), ("centre post ~", "sill ~", 0.05, 12.0), ("centre post ~", "roof rail ~", 0.07, 10.0),
        ("rear post ~", "roof rail ~", 0.07, 9.0), ("rear post ~", "body side ~", 0.10, 7.0), ("rear post ~", "roof", 0.08, 7.0), ("rear post ~", "rear wheelhouse ~", 0.14, 8.0), ("rear post ~", "rear rail ~", 0.24, 9.0),
        ("screen post ~", "hinge post ~", 0.06, 11.0), ("screen post ~", "scuttle box", 0.13, 8.0), ("screen post ~", "roof", 0.05, 7.0), ("screen post ~", "roof rail ~", 0.05, 9.0), ("screen post ~", "screen header", 0.09, 8.0), ("roof rail ~", "roof", 0.05, 7.0), ("roof rail ~", "screen header", 0.07, 8.0), ("roof rail ~", "rear header", 0.07, 8.0), ("screen header", "roof", 0.04, 6.0), ("rear header", "roof", 0.04, 6.0),
        ("roof", "body side ~", 0.05, 7.0), ("body side ~", "rear wheelhouse ~", 0.09, 9.0), ("rear wheelhouse ~", "boot floor", 0.08, 7.0), ("rear wheelhouse ~", "rear rail ~", 0.09, 8.0),
        ("apron ~", "front rail ~", 0.09, 14.0), ("apron ~", "upper rail ~", 0.05, 12.0), ("apron ~", "bulkhead", 0.06, 16.0), ("upper rail ~", "hinge post ~", 0.09, 24.0), ("radiator support", "apron ~", 0.08, 7.0), ("radiator support", "upper rail ~", 0.08, 8.0), ("radiator support", "front rail ~", 0.08, 8.0),
        ("hood frame", "hood", 0.03, 3.5), ("tailgate frame", "tailgate", 0.035, 4.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "roof", 0.05), ("windscreen", "scuttle box", 0.14), ("roof glass", "roof", 0.05), ("rear window", "tailgate", 0.05)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    for (x, y, reach, pitch, kn) in [
        ("front wing ~", "upper rail ~", 0.16, 0.17, 6.0), ("front bumper cover", "front wing ~", 0.05, 0.08, 0.8), ("front bumper cover", "front bumper foam", 0.10, 0.15, 0.8), ("front bumper cover", "wheel arch liner ~", 0.08, 0.10, 0.5), ("front bumper foam", "front bumper beam", 0.06, 0.12, 0.6),
        ("rear bumper cover", "body side ~", 0.05, 0.08, 0.8), ("rear bumper cover", "rear bumper beam", 0.09, 0.20, 0.8), ("headlamp ~", "front wing ~", 0.03, 0.08, 1.2), ("headlamp ~", "front bumper cover", 0.03, 0.08, 0.8), ("wheel arch liner ~", "front wing ~", 0.06, 0.12, 0.6), ("front trunk", "radiator support", 0.20, 0.20, 1.0), ("front trunk", "apron ~", 0.17, 0.20, 1.0),
        ("partition", "centre post ~", 0.14, 0.10, 6.0), ("partition", "rear floor", 0.12, 0.12, 6.0), ("rear seat", "rear floor", 0.09, 0.10, 4.0), ("rear seat", "boot floor", 0.16, 0.10, 4.0), ("dash", "scuttle box", 0.13, 0.16, 5.0),
        ("battery tray", "sill ~", 0.10, 0.12, 22.0), ("battery tray", "front floor", 0.05, 0.12, 8.0), ("battery tray", "rear floor", 0.05, 0.12, 8.0), ("push bar bracket ~", "front bumper beam", 0.10, 0.03, 9.0),
    ] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", at(0.690, 0.910, 0.80), 7.0);
    b.bolt("front wing ~", "hinge post ~", at(0.690, 0.920, 0.42), 7.0);
    for (u, y) in [(0.80f32, 0.60f32), (1.25, 0.60), (1.80, 0.60), (2.26, 0.60), (1.00, 0.20), (2.05, 0.20)] {
        b.bolt("battery pack", "battery tray", at(u, y, 0.180), 40.0);
    }
    b.bolt("push bar bracket ~", "push bar", at(-0.930, 0.290, 0.345), 18.0);
    b.bolt("push bar bracket ~", "push bar", at(-0.930, 0.290, 0.325), 18.0);
    for d in [0.0, 0.06] {
        b.bolt("hood frame", "upper rail ~", at(0.38 + d, 0.640, 0.930), 9.0);
        b.bolt("tailgate frame", "rear header", at(2.60 + d, 0.42, 1.52), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.600, 0.01, 0.840), 7.0);
    b.bolt_once("tailgate frame", "tail wall", at(3.77, 0.0, 0.690), 8.0);
    for h in [0.50, 0.82] {
        b.bolt("front door ~", "hinge post ~", at(0.780, 0.900, h), 36.0);
        b.bolt("rear door ~", "centre post ~", at(1.850, 0.900, h), 30.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.795, 0.900, 0.70), 22.0);
    b.bolt("rear door ~", "rear post ~", at(2.640, 0.880, 0.78), 13.0);
    b.bolt("front cradle", "front rail ~", at(-0.300, 0.430, 0.340), 26.0);
    b.bolt("front cradle", "rail foot ~", at(0.330, 0.450, 0.320), 28.0);
    b.bolt_once("engine motor", "front cradle", at(0.330, 0.180, 0.290), 24.0);
    b.bolt_once("engine gears", "front cradle", at(-0.330, -0.080, 0.290), 22.0);
    b.bolt_once("rear motor motor", "rear cradle", at(3.150, 0.180, 0.300), 26.0);
    b.bolt_once("rear motor gears", "rear cradle", at(2.630, -0.080, 0.300), 24.0);
    b.bolt("rear cradle", "rear rail ~", at(2.660, 0.500, 0.380), 26.0);
    b.bolt("rear cradle", "rear rail ~", at(3.160, 0.500, 0.390), 26.0);
    b.bolt("upper arm ~", "apron ~", at(-0.10, 0.565, 0.600), 26.0);
    b.bolt("upper arm ~", "apron ~", at(0.11, 0.565, 0.590), 26.0);
    b.bolt("lower arm ~", "front cradle", at(-0.11, 0.360, 0.262), 28.0);
    b.bolt("lower arm ~", "front cradle", at(0.15, 0.370, 0.262), 28.0);
    b.bolt("steering rack", "front cradle", at(0.260, 0.300, 0.300), 15.0);
    b.bolt("rear lower arm ~", "rear cradle", at(3.020, 0.420, 0.270), 28.0);
    b.bolt("rear damper ~", "rear wheelhouse ~", at(REAR + 0.09, 0.620, 0.750), 24.0);
    b.bolt("radiator", "radiator support", at(-0.600, 0.395, 0.560), 4.0);
    b.bolt("radiator", "radiator support", at(-0.600, 0.395, 0.380), 4.0);
    b.bolt_once("battery", "apron right", at(0.330, -0.540, 0.760), 4.0);
    b.bolt_once("brake booster", "bulkhead", at(0.468, 0.350, 0.700), 8.0);
    b.bolt_once("brake booster", "bulkhead", at(0.468, 0.450, 0.700), 8.0);
    b.bolt("heat pump", "bulkhead", at(0.450, 0.090, 0.690), 7.0);
    for y in [0.200, 0.570] {
        b.bolt("front seat cushion ~", "floor crossmember 1", at(1.280, y, 0.390), 12.0);
        b.bolt("front seat cushion ~", "floor crossmember 2", at(1.660, y, 0.390), 12.0);
    }
    b.bolt("console", "floor crossmember 1", at(1.200, 0.070, 0.350), 9.0);
    b.bolt("console", "floor crossmember 2", at(1.640, 0.070, 0.350), 9.0);
    b.bolt("dash", "hinge post ~", at(0.800, 0.780, 0.830), 8.0);
    b.bolt_once("steering column", "dash", at(0.960, 0.385, 0.810), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.468, 0.325, 0.540), 5.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    duty(&mut b);
    joints(&mut b);
    b.done()
}
