// SPDX-License-Identifier: MPL-2.0
//! Damask, second drawing: the same car with its skin, face and tail measured off the parts it was
//! built from. Frame, engine, seats and wheels are those of the first (`damask`); what one sees
//! from outside is new. Both ends are one soft moulding each, silver above, a black band round the
//! middle, and the lamps sit back in deep openings.

use crate::chassis::Mid;
use crate::damask::{self, Exhaust};
use crate::damask_cabin;
use crate::kit::{Bench, Car, Trim, Finish, Piece, boxed, laminated, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::tailor::*;
use crate::works::{beam, bead, glide, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

pub const CAR: Car = Car { name: "damask-v2", trim: Trim { seats: [0.098, 0.100, 0.107], carpet: [0.060, 0.061, 0.065], ..damask::CAR.trim }, make, ..damask::CAR };

const FORM: Form = Form { skin: body, axle: 0.925, rear: 3.333, tail: 4.267 };
const AXLE: f32 = FORM.axle;
const REAR: f32 = FORM.rear;

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// How far the face falls back toward the corners, and the tail comes forward.
fn bow(y: f32) -> f32 { 0.130 * (y.abs() / 0.90).powf(2.8) }
fn stern(y: f32) -> f32 { 0.055 * (y.abs() / 0.90).powf(2.4) }

/// Chin, undercut, black band, lip, and the header over the lamps.
fn nose(y: f32, z: f32) -> f32 {
    glide(&[
        [0.236, 0.205], [0.246, 0.186], [0.262, 0.190], [0.290, 0.212], [0.340, 0.232], [0.385, 0.232], [0.402, 0.190], [0.420, 0.100], [0.438, 0.036], [0.450, 0.014], [0.480, 0.003], [0.520, 0.000], [0.566, 0.000],
        [0.580, 0.004], [0.590, 0.014], [0.600, 0.034], [0.650, 0.074], [0.700, 0.114], [0.712, 0.134], [0.722, 0.186], [0.78, 0.50],
    ], z) + bow(y)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.25, 3.85], [0.29, 4.03], [0.33, 4.120], [0.36, 4.165], [0.39, 4.200], [0.405, 4.216], [0.420, 4.238], [0.436, 4.256], [0.460, 4.265], [0.520, 4.267], [0.590, 4.264], [0.602, 4.250], [0.620, 4.226], [0.650, 4.209], [0.845, 4.160], [0.860, 4.140], [0.872, 4.095], [0.880, 4.050], [0.93, 3.80]], z) - stern(y)
}

/// Height of hood, screen, roof and the slope behind it.
fn crown(x: f32, y: f32) -> f32 {
    let k = (y / 0.80).abs();
    let hood = glide(&[[0.10, 0.690], [0.20, 0.717], [0.30, 0.730], [0.60, 0.757], [1.00, 0.796], [1.30, 0.826], [1.45, 0.840], [1.70, 0.848]], x) - 0.018 * k.powf(2.6);
    let screen = 0.836 + (x - 1.385 - 0.150 * k.powf(2.2)) / 2.18;
    let roof = glide(&[[1.90, 1.080], [2.05, 1.116], [2.20, 1.133], [2.45, 1.140], [2.70, 1.138], [2.90, 1.126], [3.10, 1.100], [3.28, 1.070], [3.60, 1.006], [3.80, 0.955], [4.00, 0.897], [4.08, 0.874], [4.30, 0.82]], x) - 0.020 * (y / 0.5).abs().powf(2.4);
    smin(hood.max(screen), roof, 0.030)
}

fn flank(x: f32, z: f32) -> f32 {
    // the glass starts lower than the crest of the wings
    let z = z + 0.032 * ease(1.45, 1.80, x) * ease(1.05, 0.84, z) * ease(0.62, 0.76, z);
    let side = glide(&[[0.15, 0.815], [0.24, 0.850], [0.330, 0.866], [0.45, 0.900], [0.560, 0.923], [0.588, 0.9275], [0.600, 0.9275], [0.640, 0.921], [0.74, 0.906], [0.800, 0.893], [0.822, 0.884], [0.838, 0.868], [0.862, 0.840], [0.95, 0.735], [1.05, 0.610], [1.10, 0.545], [1.16, 0.460]], z);
    let lip = |u: f32, h: f32, k: f32| k * ease(0.500, 0.385, Vec2::new(x - u, z - h).length());
    // the chin is narrower than the wings, and flares at its foot
    let chin = ease(0.66, 0.56, x) * ease(0.412, 0.375, z) * (0.092 - 0.026 * ease(0.300, 0.252, z));
    // beside the lamps the face leans in toward its top
    let cheek = 0.072 * ease(0.80, 0.12, x) * ease(0.592, 0.705, z);
    side - cheek - 0.030 * ease(1.1, 0.05, x) - 0.014 * ease(3.5, 4.2, x) + lip(AXLE, 0.290, 0.016) + lip(REAR, 0.310, 0.020) - chin
}

fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.72;
    let side = q.y - flank(q.x, q.z);
    let top = (q.z - crown(q.x, q.y)) * 0.90;
    let over = smooth_max(side, top, if q.x < 1.9 { 0.050 } else { 0.034 });
    smooth_max(over, ends, 0.024)
}

const GAP: f32 = 0.0026;
/// The black band round the nose, and the one round the tail.
const BAND: [f32; 2] = [0.4520, 0.5775];
const STERN: [f32; 2] = [0.4360, 0.6000];

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 0.3; }
    let one = |x: f32, z: f32, rad: f32| Vec2::new(q.x - x, (q.z - z).max(0.0) * 0.985).length() - rad;
    one(AXLE, 0.288, 0.366).min(one(REAR, 0.312, 0.366))
}

/// Where the front moulding ends and the steel begins, and the same behind.
fn front_cut(p: Vec3) -> f32 {
    let q = r(p);
    q.x - 0.286 - 0.018 * (q.y / 0.85).powi(4)
}
fn rear_cut(p: Vec3) -> f32 {
    let q = r(p);
    glide(&[[0.39, 3.996], [0.594, 4.006], [0.80, 3.985], [0.877, 3.962]], q.z) + 0.076 * (1.0 - (q.y / 0.86).powi(4)).max(0.0) - q.x
}
/// The lower edge of the steel; black below it.
fn skirt(p: Vec3) -> f32 {
    let q = r(p);
    q.z - glide(&[[0.20, 0.404], [0.31, 0.402], [0.59, 0.352], [1.20, 0.326], [2.95, 0.326], [3.60, 0.312], [3.72, 0.320], [4.00, 0.384], [4.25, 0.42]], q.x)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.64 || q.x > 1.8 { 1.0 } else { poly(q.x, q.y, &[[0.10, -0.1], [0.10, 0.742], [1.462, 0.752], [1.392, 0.45], [1.372, -0.1]], 0.008).max(-front_cut(p)) }
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.20 { return 1.0; }
    poly(q.x, q.z, &[[1.672, 0.20], [1.672, 0.326], [1.504, 0.823], [1.604, 0.872], [2.105, 1.107], [2.135, 1.30], [2.830, 1.30], [2.858, 1.08], [2.884, 0.87], [2.850, 0.752], [2.690, 0.525], [2.510, 0.326], [2.510, 0.20]], 0.006).max(0.232 - q.y)
}
fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.78 { 1.0 } else { poly(q.x, q.z, &[[1.655, 0.818], [2.110, 1.062], [2.170, 1.080], [2.735, 1.080], [2.778, 0.860], [2.760, 0.818]], 0.014) }
}
fn quarter_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.78 { 1.0 } else { poly(q.x, q.z, &[[3.032, 1.064], [3.090, 1.058], [3.735, 0.908], [3.765, 0.818], [3.085, 0.823]], 0.012) }
}
fn quarter_vent(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.78 { 1.0 } else { poly(q.x, q.z, &[[2.900, 1.076], [2.975, 1.074], [3.024, 0.823], [2.942, 0.823]], 0.008) }
}
fn quarter_gills(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.78 { 1.0 } else { poly(q.x, q.z, &[[3.748, 0.903], [3.860, 0.856], [3.868, 0.826], [3.850, 0.818], [3.778, 0.818]], 0.010) }
}
/// Seen from above, with the bow of the screen taken out.
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.80 || q.x > 2.3 { return 1.0; }
    poly(q.x - 0.150 * (q.y / 0.80).powf(2.2), q.y, &[[1.402, -0.1], [1.402, 0.735], [2.008, 0.462], [2.008, -0.1]], 0.012)
}
/// The well between the sails, over rear window and engine.
fn well(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.8 { 1.0 } else { poly(q.x, q.y, &[[2.950, -0.1], [2.950, 0.445], [3.600, 0.612], [4.004, 0.716], [4.004, -0.1]], 0.010) }
}

/// Lamps and grille share one opening across the whole face.
const MOUTH: &[[f32; 2]] = &[[-0.800, 0.597], [0.800, 0.597], [0.776, 0.705], [-0.776, 0.705]];
/// A turn lamp sits in a long pocket in the band.
const POCKET: &[[f32; 2]] = &[[0.488, 0.4700], [0.736, 0.4700], [0.736, 0.5570], [0.488, 0.5570]];
/// Tail lamps and plate share one tray.
const TRAY: &[[f32; 2]] = &[[-0.812, 0.652], [0.812, 0.652], [0.832, 0.700], [0.704, 0.843], [-0.704, 0.843], [-0.832, 0.700]];
const TAIL_LAMP: &[[f32; 2]] = &[[0.298, 0.664], [0.782, 0.664], [0.788, 0.716], [0.694, 0.832], [0.298, 0.832]];

/// The plate the headlamps stand in, and the floor of the tail lamp tray.
fn lamp_wall(y: f32) -> f32 { 0.128 + bow(y) }
fn tray(y: f32, z: f32) -> f32 { 4.198 - 0.330 * (z - 0.652) - stern(y) }

/// An outline with rounded corners, in even steps.
pub(crate) fn ring(v: &[[f32; 2]], round: f32, step: f32) -> Vec<Vec2> {
    let v: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    let n = v.len();
    let mut out: Vec<Vec2> = vec![];
    for i in 0..n {
        let (a, m, z) = (v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
        let (p, q) = (m + (a - m).normalize() * round, m + (z - m).normalize() * round);
        if let Some(&last) = out.last() {
            let k = (last.distance(p) / step).ceil() as usize;
            out.extend((1..k).map(|j| last.lerp(p, j as f32 / k as f32)));
        }
        out.extend((0..=5).map(|j| { let t = j as f32 / 5.0; p.lerp(m, t).lerp(m.lerp(q, t), t) }));
    }
    let (last, first) = (out[out.len() - 1], out[0]);
    let k = (last.distance(first) / step).ceil() as usize;
    out.extend((1..k).map(|j| last.lerp(first, j as f32 / k as f32)));
    out
}

/// Distance to the same outline, for cutting it out of a sheet.
pub(crate) fn cut_of(v: &[[f32; 2]], round: f32) -> impl Fn(f32, f32) -> f32 {
    let v: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    let n = v.len();
    // drawn in by the radius first, because rounding grows it again
    let small: Vec<[f32; 2]> = (0..n).map(|i| {
        let (a, b) = ((v[i] - v[(i + n - 1) % n]).normalize(), (v[(i + 1) % n] - v[i]).normalize());
        let (p, q) = (a.perp(), b.perp());
        (v[i] + (p + q) * (round / (1.0 + p.dot(q)))).to_array()
    }).collect();
    move |a, b| poly(a, b, &small, round)
}

/// Join a half to its mirror, then fold every edge down.
fn whole(m: &Mesh, bend: f32, deep: f32) -> Mesh {
    let mut m = m.both();
    // stop up the pinholes left where the halves meet
    for (l, shut) in m.loops() {
        if (3..=14).contains(&l.len()) && (shut || m.points[l[0] as usize].distance(m.points[l[l.len() - 1] as usize]) < 0.02) {
            let mid = m.points.len() as u32;
            m.points.push(l.iter().map(|&i| m.points[i as usize]).sum::<Vec3>() / l.len() as f32);
            m.tris.extend((0..l.len()).map(|k| [l[(k + 1) % l.len()], l[k], mid]));
        }
    }
    m.hem(bend, deep, |_| true)
}

/// Raise a half off the skin, its middle staying in the middle.
fn lift(half: Mesh, by: f32) -> Mesh {
    let mid: Vec<usize> = (0..half.points.len()).filter(|&i| half.points[i].x.abs() < 1e-4).collect();
    let mut m = half.offset(by);
    mid.into_iter().for_each(|i| m.points[i].x = 0.0);
    m
}

/// Walls from a rim back to where `to` puts each of its points.
pub(crate) fn walls(rim: &[Vec3], to: impl Fn(Vec3) -> Vec3) -> Mesh {
    let n = rim.len();
    Mesh::grid(5, n, |s, t| { let p = rim[(t * n as f32).round() as usize % n]; p.lerp(to(p), s) }).weld(1e-5)
}

/// A shallow pan let into the skin: walls and a floor.
pub(crate) fn pan(rim: &[Vec3], to: impl Fn(Vec3) -> Vec3) -> Mesh {
    let n = rim.len();
    let floor: Vec<Vec3> = rim.iter().map(|p| to(*p)).collect();
    let mid = floor.iter().sum::<Vec3>() / n as f32;
    walls(rim, &to).with(&Mesh::grid(5, n, |s, t| floor[(t * n as f32).round() as usize % n].lerp(mid, s))).weld(1e-5)
}

/// A rectangle with round corners, half sizes `w` and `h`, at `t` round it.
fn slab(t: f32, w: f32, h: f32, round: f32) -> Vec2 {
    let i = (t * 40.0).round() as usize % 40;
    let a = (i / 10) as f32 * FRAC_PI_2 + (i % 10) as f32 / 9.0 * FRAC_PI_2;
    let s = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]][i / 10];
    Vec2::new(s[0] * (w - round), s[1] * (h - round)) + Vec2::from_angle(a) * round
}

/// A rim drawn as steps of `[in from the edge, ahead]`.
fn bezel(o: Vec3, w: f32, h: f32, round: f32, steps: &[[f32; 2]]) -> Mesh {
    Mesh::grid(steps.len() - 1, 40, |s, t| {
        let [i, d] = steps[(s * (steps.len() - 1) as f32).round() as usize];
        let p = slab(t, w - i, h - i, (round - i).max(0.002));
        o + Vec3::new(p.x, p.y, d)
    }).weld(1e-6)
}

fn panels(b: &mut Bench) {
    let (steel, soft) = (stainless(), plastic());
    let skin = FORM.half(0.0076, 0.185, 1.16, 0.96).drop(arch);
    let x = |p: Vec3| r(p).x;
    let y = |p: Vec3| r(p).y;
    let clean = skin.keep(|p| -skirt(p));
    let sheet = clean.drop(front_cut).drop(rear_cut);
    let body = sheet.drop(|p| door(p) - GAP).drop(screen).drop(well);

    // wings, hood and quarters, each a sheet of its own
    b.stage = 7;
    let wing = body.keep(|p| x(p) - 2.0).keep(|p| GAP - front_cut(p)).drop(|p| hood(p) - GAP);
    let cowl = |p: Vec3| (y(p) - 0.752).max(1.30 - x(p)).max(p.y - 0.864);
    b.sheet("front wing ~", fold(wing.drop(cowl).keep(|p| 0.70 - y(p)).drop(|p| 0.862 - p.y), 0.0018, 0.013), Finish::Brushed, 1.0, 8.0, &steel);
    b.sheet("scuttle panel", whole(&wing.keep(cowl), 0.0018, 0.012), Finish::Black, 1.5, 2.5, &soft);
    b.stage = 9;
    let lid = sheet.keep(|p| hood(p) + GAP);
    b.sheet("hood", whole(&lid, 0.0018, 0.012), Finish::Brushed, 1.0, 11.0, &steel);
    b.sheet("hood frame", fold(lid.offset(-0.018).keep(|p| {
        let q = r(p);
        let brace = ((q.y - 0.62 * ((q.x - 0.84) / 0.55).abs()).abs() - 0.035).min((q.x - 0.84).abs() - 0.04);
        (-(hood(p) + 0.075)).min(brace).max(hood(p) + 0.014)
    }), 0.004, 0.006).both(), Finish::Under, 0.9, 4.0, &mild());
    let press = |y: f32| line(&(0..=60).map(|i| FORM.top(0.32 + 1.03 * i as f32 / 60.0, y + 0.06 * (1.0 - i as f32 / 60.0), 0.0004)).collect::<Vec<_>>(), 0.0030, 0.0012);
    b.rides("hood crease ~", press(0.50), Finish::Brushed, 0.05, "hood");

    b.stage = 5;
    let top = body.keep(|p| 0.862 - p.y).keep(|p| x(p) - 2.95);
    b.sheet("roof", whole(&top.keep(|p| (y(p) - 0.44).min(x(p) - 2.60)), 0.0018, 0.010), Finish::Brushed, 1.0, 5.0, &steel);
    let behind = sheet.drop(|p| door(p) - GAP).keep(|p| 2.45 - x(p)).drop(well);
    let quarter = behind.keep(|p| 0.44 - y(p)).drop(|p| rear_cut(p) - GAP).drop(quarter_window).drop(quarter_vent).drop(quarter_gills);
    b.sheet("quarter panel ~", fold(quarter, 0.0018, 0.012), Finish::Brushed, 1.0, 13.0, &steel);
    glaze(b, "quarter glass ~", sheet.keep(quarter_window), "quarter panel ~", 4.0, 3.2, &toughened(), (Finish::Black, 0.0065));
    let fins = |n: usize, f: &dyn Fn(f32, f32) -> [f32; 2]| {
        (0..n).fold(Mesh::default(), |m, i| {
            let l: Vec<Vec3> = (0..=12).map(|k| { let [x, z] = f((i as f32 + 0.5) / n as f32, k as f32 / 12.0); FORM.side(x, z, -0.003) }).collect();
            m.with(&bead(&l, 0.0040, 0.0060, false))
        })
    };
    let vent = fins(4, &|t, k| { let z = 0.828 + 0.242 * k; [2.944 + 0.076 * t - 0.170 * (z - 0.823), z] });
    b.rides("quarter vent ~", sheet.keep(quarter_vent).offset(-0.012).with(&vent), Finish::Black, 0.7, "quarter panel ~");
    let gills = fins(6, &|t, k| { let x = 3.768 + 0.090 * t; [x - 0.022 * k, 0.823 + (0.068 - 0.044 * t) * k] });
    b.rides("quarter slats ~", sheet.keep(quarter_gills).offset(-0.012).with(&gills), Finish::Black, 0.3, "quarter panel ~");

    // the doors, glass and all, up to the middle of the roof
    b.stage = 6;
    let grip = [[2.489, 0.538], [2.612, 0.538], [2.612, 0.572], [2.489, 0.572]];
    let hold = cut_of(&grip, 0.006);
    let leaf = sheet.keep(|p| door(p) + GAP);
    b.sheet("door ~", fold(leaf.drop(door_window).drop(|p| hold(x(p), p.y)), 0.0018, 0.020), Finish::Brushed, 1.0, 14.0, &steel);
    glaze(b, "door glass ~", leaf.keep(door_window), "door ~", 4.0, 5.5, &toughened(), (Finish::Black, 0.0070));
    let lining = leaf.clone().offset(-0.040).keep(|p| door(p) + 0.030).drop(|p| door_window(p) - 0.016);
    b.sheet("door casing ~", lining.map(|p| {
        // an arm rest, and a pocket under it
        let q = r(p);
        let rest = 0.050 * ease(0.560, 0.585, q.z) * ease(0.660, 0.640, q.z) * ease(1.72, 1.84, q.x) * ease(2.62, 2.50, q.x);
        Vec3::new(p.x - rest, p.y, p.z)
    }).hem(0.004, 0.012, |_| true), Finish::Leather, 2.0, 5.5, &soft);
    b.sheet("door beam ~", beam(&[FORM.side(1.695, 0.47, -0.060), FORM.side(2.10, 0.47, -0.060), FORM.side(2.52, 0.47, -0.060)], 0.016, 0.040), Finish::Under, 2.0, 6.0, &hot());
    b.rides("door pull ~", Mesh::tube(&path(&[FORM.side(1.98, 0.700, -0.045), FORM.side(2.10, 0.715, -0.085), FORM.side(2.22, 0.700, -0.045)], 0.008), 0.009, 14), Finish::Black, 0.2, "door casing ~");
    // the little window one pays tolls through
    let toll = [[2.000, 0.820], [2.225, 0.940], [2.290, 0.952], [2.500, 0.952], [2.545, 0.934], [2.604, 0.820]];
    let frame: Vec<Vec3> = path(&toll.map(|p| Vec3::new(p[0], p[1], 0.0)), 0.012).iter().map(|p| FORM.side(p.x, p.y, 0.001)).collect();
    b.rides("toll window frame ~", bead(&frame, 0.0045, 0.0055, false), Finish::Black, 0.4, "door ~");
    let m = FORM.side(1.812, 0.850, 0.090);
    let arm = beam(&[FORM.side(1.715, 0.812, 0.002), FORM.side(1.770, 0.832, 0.022), m - Vec3::new(0.060, 0.010, -0.010)], 0.012, 0.016);
    b.rides("mirror ~", boxed(m, [0.082, 0.050, 0.046], 0.022).with(&arm), Finish::Black, 1.0, "door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0465, [0.070, 0.040, 0.0015], 0.001), Finish::Mirror, 0.1, "door ~");
    let rim: Vec<Vec3> = ring(&grip, 0.006, 0.010).iter().map(|p| FORM.side(p.x, p.y, 0.0)).collect();
    b.rides("door handle ~", pan(&rim, |p| p - Vec3::X * 0.024), Finish::Brushed, 0.2, "door ~");
    b.rides("door lock ~", turned(FORM.side(2.760, 0.730, -0.001), Vec3::X, &[[0.0, 0.012], [0.003, 0.011], [0.004, 0.0]], 28), Finish::Steel, 0.05, "door ~");

    // a black strip along the side hides where the panels meet the tub; the marker lamps lie in it
    let height = |x: f32| 0.581 - 0.014 * ease(1.10, 0.62, x);
    let strip = |half: f32| sheet.keep(move |p| (p.y - height(x(p))).abs() - half).drop(|p| arch(p) - 0.004).keep(|p| 0.80 - y(p));
    let whole = strip(0.0115);
    for (stage, n, on, from, to) in [(7, "front waist line ~", "front wing ~", 0.0f32, 2.0f32), (6, "door waist line ~", "door ~", 0.0, 9.0), (5, "rear waist line ~", "quarter panel ~", 2.0, 9.0)] {
        b.stage = stage;
        let mine = whole.keep(|p| (from - x(p)).max(x(p) - to)).keep(|p| if stage == 6 { door(p) + GAP } else { GAP - door(p) });
        b.rides(n, mine.offset(0.0065).hem(0.002, 0.006, |_| true), Finish::Black, 0.4, on);
    }
    b.stage = 8;
    let mark = |from: f32, to: f32| strip(0.0085).keep(|p| (from - x(p)).max(x(p) - to)).offset(0.0092).hem(0.0015, 0.004, |_| true);
    b.rides("front side marker ~", mark(0.342, 0.547), Finish::Amber, 0.1, "front wing ~");
    b.rides("rear side marker ~", mark(3.790, 3.970), Finish::Red, 0.1, "quarter panel ~");

    let chin = skin.drop(|p| -skirt(p));
    b.sheet("sill cover ~", fold(chin.keep(|p| (1.0 - x(p)).max(x(p) - 3.32)), 0.002, 0.012), Finish::Black, 2.5, 3.0, &soft);
    front(b, &clean, &chin);
    rear(b, &clean, &chin);
    lids(b, &sheet);
}

/// The face: one moulding, its band, the chin under it, lamps and grille.
fn front(b: &mut Bench, clean: &Mesh, chin: &Mesh) {
    let soft = plastic();
    let x = |p: Vec3| r(p).x;
    let y = |p: Vec3| r(p).y;
    let fascia = clean.keep(front_cut);
    let (mouth, pocket) = (cut_of(MOUTH, 0.014), cut_of(POCKET, 0.008));
    b.stage = 7;
    b.sheet("nose panel", whole(&fascia.keep(|p| BAND[1] - p.y).drop(|p| mouth(p.x, p.y)), 0.0025, 0.012), Finish::Silver, 3.0, 9.0, &soft);
    let rim: Vec<Vec3> = ring(MOUTH, 0.014, 0.012).iter().map(|p| FORM.front(p.x, p.y, 0.0)).collect();
    b.rides("lamp ledge", walls(&rim, |p| Vec3::new(p.x, if p.y < 0.65 { p.y + 0.010 } else { p.y }, c(lamp_wall(p.x) + 0.004, 0.0, 0.0).z)), Finish::Silver, 0.8, "nose panel");
    b.stage = 8;
    b.sheet("front bumper", whole(&lift(fascia.keep(|p| (BAND[0] - p.y).max(p.y - BAND[1] + 0.0015)).drop(|p| pocket(p.x, p.y)), 0.0040), 0.004, 0.014), Finish::Black, 4.0, 17.0, &soft);
    b.sheet("front lower fascia", whole(&fascia.keep(|p| p.y - BAND[0] + 0.0015), 0.002, 0.010), Finish::Silver, 3.0, 1.5, &soft);
    // the chin: solid at the corners, open to the radiator between them
    let low = chin.keep(|p| x(p) - 0.70);
    let gap = |p: Vec3| square(y(p), p.y, [-0.545, 0.284], [0.545, 0.392], 0.010).max(x(p) - 0.45);
    b.sheet("front valance", whole(&low.keep(|p| 0.246 - p.y).drop(gap), 0.004, 0.012), Finish::Black, 3.0, 3.5, &soft);
    let mut mesh = Mesh::default();
    for i in 0..9 {
        let z = 0.290 + 0.0125 * i as f32;
        mesh.add(&bead(&[c(0.285, -0.55, z), c(0.270, 0.0, z), c(0.285, 0.55, z)], 0.0016, 0.0016, false));
    }
    for i in 0..45 {
        let y = -0.55 + 0.025 * i as f32;
        mesh.add(&bead(&[c(0.272 + 0.045 * y * y, y, 0.284), c(0.272 + 0.045 * y * y, y, 0.394)], 0.0016, 0.0016, false));
    }
    b.rides("air intake mesh", mesh, Finish::Black, 0.6, "front valance");
    b.sheet("front bumper bar", beam(&[c(0.170, -0.62, 0.490), c(0.098, -0.36, 0.490), c(0.084, 0.0, 0.490), c(0.098, 0.36, 0.490), c(0.170, 0.62, 0.490)], 0.024, 0.034), Finish::Under, 2.0, 9.0, &hot());

    // turn lamps, set back flat in pockets that open outward
    let rim: Vec<Vec3> = ring(POCKET, 0.008, 0.010).iter().map(|p| FORM.front(p.x, p.y, 0.0)).collect();
    b.rides("turn lamp pocket ~", pan(&rim, |p| Vec3::new(p.x, p.y, p.z.min(c(0.078, 0.0, 0.0).z) - 0.004)), Finish::Black, 0.3, "front bumper");
    let o = c(0.066, 0.588, 0.5150);
    b.rides("front turn lamp ~", bezel(o, 0.084, 0.0335, 0.005, &[[0.0, -0.014], [0.0, 0.004], [0.0015, 0.006]]).with(&Mesh::grid(90, 12, |s, t| {
        let y = 0.0825 * (2.0 * s - 1.0);
        o + Vec3::new(y, 0.032 * (2.0 * t - 1.0), 0.0062 + 0.0006 * (y * TAU / 0.0066).sin())
    })), Finish::Amber, 0.2, "front bumper");
    b.rides("turn lamp screws ~", [-0.076, 0.076].iter().fold(Mesh::default(), |m, y| m.with(&turned(o + Vec3::new(*y, 0.0, 0.006), Vec3::Z, &[[0.0, 0.0036], [0.0016, 0.0030], [0.002, 0.0]], 16))), Finish::Steel, 0.02, "front bumper");

    // the black wall behind, the grille before it, and four sealed lamps
    let (lamps, half) = ([0.500f32, 0.6865], [0.0825f32, 0.0490]);
    let hole = |p: Vec3| lamps.iter().map(|m| square(y(p), p.y, [m - half[0] + 0.006, 0.6105], [m + half[0] - 0.006, 0.6985], 0.010)).fold(1.0, f32::min);
    b.sheet("lamp frame ~", Mesh::grid(80, 26, |s, t| { let y = 0.400 + 0.404 * s; c(lamp_wall(y), y, 0.594 + 0.114 * t) }).drop(hole), Finish::Black, 2.0, 0.8, &soft);
    b.sheet("grille", Mesh::grid(80, 14, |s, t| { let y = 0.402 * (2.0 * s - 1.0); c(lamp_wall(y), y, 0.592 + 0.116 * t) }), Finish::Black, 2.5, 1.2, &soft);
    let lean = |z: f32| 0.062 + 0.36 * (z - 0.592);
    let mut bars = Mesh::default();
    for i in 0..11 {
        let z = 0.5935 + 0.0104 * i as f32;
        let l: Vec<Vec3> = (0..=40).map(|k| { let y = 0.402 * (k as f32 / 20.0 - 1.0); c(lean(z) + 0.012 + bow(y), y, z) }).collect();
        bars.add(&bead(&l, 0.0125, 0.0022, false));
    }
    for s in [-1.0f32, 1.0] {
        bars.add(&beam(&[c(lean(0.594) + 0.020 + bow(0.4), 0.404 * s, 0.594), c(lean(0.700) + 0.020 + bow(0.4), 0.404 * s, 0.700)], 0.003, 0.020));
    }
    b.rides("grille bars", bars, Finish::Black, 0.8, "grille");
    for (n, m) in ["inner", "outer"].into_iter().zip(lamps) {
        let o = c(lamp_wall(m) - 0.012, m, 0.6545);
        b.rides(&format!("{n} lamp rim ~"), bezel(o, half[0], half[1], 0.012, &[[0.0, -0.020], [0.0, 0.008], [0.0015, 0.011], [0.0060, 0.011], [0.0080, 0.006]]), Finish::Silver, 0.2, "lamp frame ~");
        let (w, h) = (half[0] - 0.007, half[1] - 0.007);
        b.rides(&format!("{n} headlamp ~"), Mesh::grid(150, 30, |s, t| {
            let (u, v) = (2.0 * s - 1.0, 2.0 * t - 1.0);
            // moulded prisms, finer in the middle block
            let pitch = if u.abs() < 0.42 && v.abs() < 0.45 { 0.0050 } else { 0.0100 };
            o + Vec3::new(w * u, h * v, 0.006 + 0.009 * (1.0 - u * u) * (1.0 - v * v) + 0.0007 * (w * u * TAU / pitch).sin())
        }), Finish::LampGlass, 0.7, "lamp frame ~");
        b.rides(&format!("{n} lamp bowl ~"), Mesh::grid(20, 40, |a, t| {
            let p = slab(t, w * a.max(0.02), h * a.max(0.02), 0.008 * a.max(0.02));
            o + Vec3::new(p.x, p.y, 0.003 - 0.060 * (1.0 - a * a))
        }), Finish::Mirror, 0.3, "lamp frame ~");
        b.rides(&format!("{n} lamp bulb ~"), turned(o - Vec3::Z * 0.052, Vec3::Z, &[[0.0, 0.009], [0.026, 0.009], [0.032, 0.0]], 20), Finish::Steel, 0.05, "lamp frame ~");
    }
}

/// The back: moulding, band, slotted strip, deflector, and the tray with lamps and plate.
fn rear(b: &mut Bench, clean: &Mesh, chin: &Mesh) {
    let soft = plastic();
    let x = |p: Vec3| r(p).x;
    let y = |p: Vec3| r(p).y;
    let fascia = clean.keep(rear_cut).drop(well);
    let cut = cut_of(TRAY, 0.020);
    b.stage = 7;
    b.sheet("tail panel", whole(&fascia.keep(|p| STERN[1] - p.y).drop(|p| cut(p.x, p.y)), 0.0025, 0.012), Finish::Silver, 3.0, 9.5, &soft);
    let rim: Vec<Vec3> = ring(TRAY, 0.020, 0.012).iter().map(|p| FORM.back(p.x, p.y, 0.0)).collect();
    b.rides("tail lamp tray", walls(&rim, |p| c(tray(p.x, p.y), p.x, p.y)).with(&Mesh::grid(170, 20, |s, t| { let (y, z) = (0.835 * (2.0 * s - 1.0), 0.651 + 0.196 * t); c(tray(y, z), y, z) }).keep(|p| cut(p.x, p.y))), Finish::Silver, 1.2, "tail panel");
    b.stage = 8;
    b.sheet("rear bumper", whole(&lift(fascia.keep(|p| (STERN[0] - p.y).max(p.y - STERN[1] + 0.0015)), 0.0040), 0.004, 0.014), Finish::Black, 4.0, 18.0, &soft);
    let slot = |p: Vec3| (0..4).map(|k| { let m = 0.0575 + 0.115 * k as f32; square(y(p), p.y, [m - 0.046, 0.4075], [m + 0.046, 0.4235], 0.007) }).fold(1.0, f32::min);
    let under = fascia.keep(|p| p.y - STERN[0] + 0.0015);
    b.sheet("rear lower fascia", whole(&under.keep(|p| 0.398 - p.y).drop(slot), 0.002, 0.010), Finish::Silver, 3.0, 1.2, &soft);
    let pipe = |p: Vec3| Vec2::new(y(p) - 0.575, p.y - 0.345).length() - 0.060;
    let low = chin.keep(|p| 3.45 - x(p)).with(&under.keep(|p| p.y - 0.398)).weld(1e-5);
    b.sheet("rear valance", fold(low.keep(|p| {
        // the edge climbs toward the tail at the sides
        let side = glide(&[[3.62, 0.252], [3.80, 0.302], [4.00, 0.368], [4.20, 0.388]], x(p));
        0.285 + (side - 0.285) * ease(0.55, 0.78, y(p)) - p.y
    }).drop(pipe), 0.002, 0.010).both(), Finish::Black, 3.0, 3.5, &soft);
    b.sheet("rear bumper bar", beam(&[c(4.150, -0.60, 0.515), c(4.190, -0.36, 0.515), c(4.198, 0.0, 0.515), c(4.190, 0.36, 0.515), c(4.150, 0.60, 0.515)], 0.024, 0.042), Finish::Under, 2.0, 9.0, &hot());

    // a black panel in the tray; on it a lamp on either side and the bezel of the plate
    let on = |y: f32, z: f32, off: f32| c(tray(y, z) + off, y, z);
    let inner = TRAY.iter().map(|p| [p[0] - 0.012 * p[0].signum(), if p[1] < 0.66 { 0.657 } else if p[1] > 0.8 { 0.839 } else { 0.702 }]).collect::<Vec<_>>();
    let inner = cut_of(&inner, 0.014);
    b.sheet("tail lamp panel", Mesh::grid(190, 24, |s, t| on(0.83 * (2.0 * s - 1.0), 0.655 + 0.187 * t, 0.007)).keep(|p| inner(p.x, p.y)), Finish::Black, 2.5, 2.2, &soft);
    let columns = [0.3040f32, 0.3430, 0.4360, 0.5400, 0.6340, 0.7000, 0.7840];
    let rows = [0.6690f32, 0.7215, 0.7745, 0.8270];
    let edge = cut_of(TAIL_LAMP, 0.010);
    let lens = |p: Vec3| edge(p.x, p.y) + 0.004;
    let mut kinds: [Mesh; 4] = Default::default();
    for i in 0..6 {
        for j in 0..3 {
            let (a, z) = ([columns[i] + 0.002, rows[j] + 0.002], [columns[i + 1] - 0.002, rows[j + 1] - 0.002]);
            // a pressed diamond pattern inside each square
            let m = Mesh::grid(32, 20, |s, t| {
                let (y, z) = (a[0] + (z[0] - a[0]) * s, a[1] + (z[1] - a[1]) * t);
                on(y, z, if i == 2 { 0.010 } else { 0.013 } + 0.00025 * ((y * 420.0).sin() * (z * 420.0).sin()))
            }).keep(lens);
            kinds[[0, 1, 2, 1, 3, 3][i]].add(&m);
        }
    }
    let [white, red, deep, amber] = kinds;
    b.rides("reversing lamp ~", white, Finish::White, 0.3, "tail lamp panel");
    b.rides("tail lamp ~", red, Finish::Red, 0.6, "tail lamp panel");
    b.rides("tail reflector ~", deep, Finish::Red, 0.2, "tail lamp panel");
    b.rides("tail turn lamp ~", amber, Finish::Amber, 0.4, "tail lamp panel");
    // the grid stands proud of the lenses
    let outline: Vec<Vec3> = ring(TAIL_LAMP, 0.010, 0.012).iter().map(|p| on(p.x, p.y, 0.014)).collect();
    let mut grid = bead(&outline, 0.0055, 0.0055, true);
    let mut bar = |l: [[f32; 2]; 2]| {
        grid.add(&bead(&(0..=16).map(|k| Vec2::from(l[0]).lerp(Vec2::from(l[1]), k as f32 / 16.0)).map(|p| on(p.x, p.y, 0.0155)).collect::<Vec<_>>(), 0.0030, 0.0030, false));
    };
    for y in &columns[1..6] {
        // the outer corner is cut away
        bar([[*y, 0.666], [*y, if *y > 0.694 { 0.832 - (*y - 0.694) * 1.234 } else { 0.831 }]]);
    }
    for z in &rows[1..3] {
        bar([[0.300, *z], [if *z > 0.716 { 0.788 - (*z - 0.716) * 0.810 } else { 0.787 }, *z]]);
    }
    b.rides("tail lamp grid ~", grid, Finish::Black, 0.3, "tail lamp panel");
    let face = bevy_math::Quat::from_rotation_x(0.32);
    let mut pads = Mesh::default();
    for i in 0..2 {
        for j in 0..3 {
            let p = on(0.199 + 0.052 * i as f32, 0.692 + 0.0545 * j as f32, 0.007);
            pads.add(&boxed(Vec3::ZERO, [0.0225, 0.0230, 0.0035], 0.002).turned(face).moved(p));
        }
    }
    b.rides("plate bezel ~", pads.with(&boxed(on(0.115, 0.836, 0.018), [0.030, 0.007, 0.014], 0.003)), Finish::Black, 0.3, "tail lamp panel");
    b.rides("plate", boxed(Vec3::ZERO, [0.152, 0.076, 0.0015], 0.001).turned(face).moved(on(0.0, 0.742, 0.014)), Finish::White, 0.3, "tail lamp panel");
}

/// Over the engine: window, slats, and a lid with a grille in it. Then the windscreen.
fn lids(b: &mut Bench, sheet: &Mesh) {
    let x = |p: Vec3| r(p).x;
    let y = |p: Vec3| r(p).y;
    b.stage = 9;
    let deck = sheet.keep(|p| well(p) + 0.004);
    let glass = deck.both().keep(|p| x(p) - 3.520).offset(-0.075).keep(|p| y(p) - 0.440);
    glaze(b, "rear window", glass, "roof hoop panel", 4.0, 7.0, &toughened(), (Finish::Rubber, 0.0070));
    b.sheet("engine lid", whole(&lift(deck.keep(|p| 3.500 - x(p)), -0.008), 0.003, 0.016), Finish::Black, 3.0, 8.0, &grp());
    let mut grid = Mesh::default();
    for i in 0..22 {
        let x = 3.690 + 0.0135 * i as f32;
        for s in [-1.0f32, 1.0] {
            grid.add(&line(&(0..=24).map(|k| FORM.top(x, s * (0.045 + 0.275 * k as f32 / 24.0), 0.000)).collect::<Vec<_>>(), 0.0032, 0.0050));
        }
    }
    b.rides("engine lid grille", grid, Finish::Black, 1.0, "engine lid");
    let wide = |x: f32| glide(&[[2.95, 0.440], [3.60, 0.607], [4.03, 0.723]], x);
    let slat = slats(6, 0.034, |a, t| { let x = 2.965 + 0.800 * a; FORM.top(x, wide(x) * (1.0 - 2.0 * t) * 0.996, -0.024) }, Vec3::Y);
    b.sheet("rear slats", slat, Finish::Black, 2.0, 6.0, &alloy());
    b.sheet("slat rail ~", beam(&(0..=6).map(|i| { let x = 2.960 + 0.82 * i as f32 / 6.0; FORM.top(x, wide(x) - 0.020, -0.034) }).collect::<Vec<_>>(), 0.008, 0.012), Finish::Black, 1.5, 1.0, &alloy());
    b.stage = 5;
    // the tub under roof and well, which carries the glass
    b.sheet("roof hoop panel", whole(&lift(sheet.keep(|p| (y(p) - 0.60).max(2.60 - x(p)).max(x(p) - 3.62)), -0.060).keep(|p| 0.90 - p.y).drop(|p| (y(p) - 0.395).max(2.985 - x(p)).max(x(p) - 3.48)), 0.003, 0.012), Finish::Black, 3.0, 5.0, &grp());
    glaze(b, "windscreen", sheet.keep(screen).both(), "scuttle panel", 6.0, 14.0, &laminated(), (Finish::Black, 0.0100));
    wipers(b, &[[[0.42, 0.012], [-0.02, 0.060]], [[-0.20, 0.012], [-0.60, 0.085]]], |y, h| {
        let x = 1.395 + 0.150 * (y / 0.80f32).abs().powf(2.2) + 0.63 * h;
        let p = FORM.top(x, y.abs(), 0.006);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

fn make() -> (Vec<Piece>, Vec<Fix>) { build(|_, _| ()) }

/// The whole car, with `more` put into its cabin.
pub(crate) fn build(more: impl Fn(&mut Bench, &Form)) -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let m = Mid { form: FORM, ends: [0.250, 4.020], ..damask::chassis() };
    damask::frame(&mut b, &m);
    damask::works(&mut b, &m, &Exhaust { silencer: [4.020, 0.352], tip: [[4.030, 0.440, 0.345], [4.140, 0.535, 0.338], [4.262, 0.585, 0.322]] });
    damask_cabin::inside(&mut b, &m);
    more(&mut b, &FORM);
    panels(&mut b);
    damask::joints(&mut b, &FORM, &[
        ("front lower fascia", "front bumper"), ("front lower fascia", "front valance"), ("rear lower fascia", "rear bumper"), ("rear lower fascia", "rear valance"),
    ]);
    // the beam inside the door leans on both posts, so that a crash does not throw the door off
    b.weld("door beam ~", "hinge post ~", 0.17, 0.05, 14.0);
    b.weld("door beam ~", "lock post ~", 0.16, 0.05, 11.0);
    b.done()
}
