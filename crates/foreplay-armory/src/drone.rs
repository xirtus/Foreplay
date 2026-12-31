// SPDX-License-Identifier: MPL-2.0
//! A hunting drone of our own design: a two-part cowl over a dark hull, four ducted rotors on
//! carbon arms, an eye on a yoke and a gun slung under the belly. Its middle is the origin, +Z
//! ahead, +Y up; the rotors are made apart so that a game can spin them.

use crate::guns::{BRIGHT, Bench, Look, STEEL};
use crate::solid::{Way, block, eased, lofted, milled, ring, soft, turned, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

/// How far out a rotor's axle stands, and how high its hub sits.
pub const AXLE: (f64, f64) = (0.52, 0.100);
/// The end of the gun's barrel.
pub const MUZZLE: DVec3 = DVec3::new(0.0, -0.160, 0.340);
/// Half the width of a rotor over its tips.
pub const TIP: f64 = 0.282;

const BONE: Look = (Stuff::PaintedSteel, 1.0);
const FLAME: Look = (Stuff::PaintedSteel, 0.5);
const CARBON: Look = (Stuff::Dark, 0.0);
const RUBBER: Look = (Stuff::Dark, 1.0);
const BLACK: Look = (Stuff::Aluminium, 0.0);
const GREY: Look = (Stuff::Aluminium, 0.5);
const COPPER: Look = (Stuff::Bronze, 0.0);
const LENS: Look = (Stuff::Glass, 0.0);
const RED: Look = (Stuff::StainedGlass, 0.0);
const GREEN: Look = (Stuff::StainedGlass, 1.0);

/// The way out to rotor `k`, counted from ahead on the left towards the tail.
#[must_use]
pub fn outward(k: usize) -> DVec3 {
    let a = FRAC_PI_2 * (k as f64 + 0.5);
    v3(a.sin(), 0.0, a.cos())
}

/// Half the hull's width and how far it stands up and hangs down, along z.
const LINES: [[f64; 4]; 9] = [
    [-0.292, 0.040, 0.034, 0.018],
    [-0.272, 0.066, 0.052, 0.034],
    [-0.205, 0.100, 0.080, 0.056],
    [-0.090, 0.133, 0.104, 0.076],
    [0.030, 0.139, 0.106, 0.084],
    [0.110, 0.121, 0.086, 0.080],
    [0.160, 0.094, 0.062, 0.068],
    [0.188, 0.070, 0.044, 0.054],
    [0.200, 0.050, 0.030, 0.040],
];

/// The hull's sizes at every step along z.
fn stations() -> &'static [[f64; 4]] {
    static STATIONS: OnceLock<Vec<[f64; 4]>> = OnceLock::new();
    STATIONS.get_or_init(|| {
        let of = |k: usize| eased(&LINES.map(|l| [l[0], l[k]]), 5);
        let (w, up, low) = (of(1), of(2), of(3));
        (0..w.len()).map(|i| [w[i].x, w[i].y, up[i].y, low[i].y]).collect()
    })
}

fn at(z: f64) -> [f64; 4] {
    let s = stations();
    let i = s.partition_point(|row| row[0] < z).saturating_sub(1).min(s.len() - 2);
    let t = ((z - s[i][0]) / (s[i + 1][0] - s[i][0])).clamp(0.0, 1.0);
    std::array::from_fn(|k| s[i][k] + (s[i + 1][k] - s[i][k]) * t)
}

/// A point of the skin at `z`, `a` round from the left side over the top, `out` off it.
fn skin(z: f64, a: f64, out: f64) -> DVec3 {
    let [_, w, up, low] = at(z);
    let (s, c) = a.sin_cos();
    let h = if s < 0.0 { low } else { up };
    // a little square in the shoulders
    let p = 2.0 / 2.5;
    let q = v2(w * c.signum() * c.abs().powf(p), h * s.signum() * s.abs().powf(p));
    let n = v2(c.signum() * c.abs().powf(2.0 - p) / w, s.signum() * s.abs().powf(2.0 - p) / h).normalize_or(DVec2::Y);
    let q = q + n * out;
    v3(q.x, q.y, z)
}

/// Where something stands on the skin: the point, and right, out and ahead of it.
fn seat(z: f64, a: f64) -> (DVec3, DMat3) {
    let p = skin(z, a, 0.0);
    let ahead = (skin(z + 0.004, a, 0.0) - skin(z - 0.004, a, 0.0)).normalize();
    let round = (skin(z, a - 0.02, 0.0) - skin(z, a + 0.02, 0.0)).normalize();
    let out = ahead.cross(round).normalize();
    (p, DMat3::from_cols(out.cross(ahead).normalize(), out, ahead))
}

/// A mesh turned by `m` and set down on `p`.
pub(crate) fn set(mut mesh: PieceMesh, p: DVec3, m: DMat3) -> PieceMesh {
    for v in &mut mesh.vertices {
        v.pos = (m * DVec3::from(v.pos.map(f64::from)) + p).as_vec3().to_array();
        v.normal = (m * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
    }
    mesh
}

/// Turned about +Y so that +Z looks along `d`.
pub(crate) fn facing(d: DVec3) -> DMat3 {
    DMat3::from_cols(DVec3::Y.cross(d).normalize(), DVec3::Y, d)
}

/// A round bar or cable along a line eased through points.
pub(crate) fn tube(points: &[DVec3], each: usize, r: f64, sides: usize) -> PieceMesh {
    let of = |f: fn(&DVec3) -> f64| eased(&points.iter().enumerate().map(|(i, p)| [i as f64, f(p)]).collect::<Vec<_>>(), each);
    let (x, y, z) = (of(|p| p.x), of(|p| p.y), of(|p| p.z));
    let line: Vec<DVec3> = (0..x.len()).map(|i| v3(x[i].y, y[i].y, z[i].y)).collect();
    let n = line.len();
    let way = |i: usize| (line[(i + 1).min(n - 1)] - line[i.saturating_sub(1)]).normalize();
    // the frame is carried along the line, so nothing twists
    let mut side = way(0).any_orthonormal_vector();
    let rings: Vec<Vec<DVec3>> = (0..n)
        .map(|i| {
            let d = way(i);
            side = (side - d * side.dot(d)).normalize();
            ring(line[i], side, d.cross(side), r, r, 2.0, sides)
        })
        .collect();
    lofted(&rings)
}

/// Half of the hull's shell, over (`up`) or under the belt, `out` off the hull.
fn shell(up: bool, out: f64, belt: f64) -> PieceMesh {
    let sign = if up { 1.0 } else { -1.0 };
    let n = 30;
    let rings: Vec<Vec<DVec3>> = stations()
        .iter()
        .map(|s| {
            let mut r: Vec<DVec3> = (0..=n)
                .map(|i| {
                    let mut p = skin(s[0], sign * PI * f64::from(i) / f64::from(n), out);
                    p.y = if up { p.y.max(belt) } else { p.y.min(belt) };
                    p
                })
                .collect();
            // the rim turns in
            let (a, b) = (r[0], r[r.len() - 1]);
            for (p, k) in [(b, 0.985), (b, 0.80), (a, 0.80), (a, 0.985)] {
                r.push(v3(p.x * k, belt, p.z));
            }
            r
        })
        .collect();
    lofted(&rings)
}

/// A plate that follows the skin from `z[0]` to `z[1]` and `a[0]` to `a[1]`, `out` off it.
fn plate(z: [f64; 2], a: [f64; 2], out: f64) -> PieceMesh {
    let (n, m) = (14, 12);
    let mix = |r: [f64; 2], t: f64| r[0] + (r[1] - r[0]) * t;
    // both ends and both sides are broken edges
    let steps: Vec<(f64, f64)> = [(0.0, out - 0.004), (0.0, out - 0.0008)].into_iter().chain((0..=n).map(|i| (0.008 + 0.984 * f64::from(i) / f64::from(n), out))).chain([(1.0, out - 0.0008), (1.0, out - 0.004)]).collect();
    let rings: Vec<Vec<DVec3>> = steps
        .iter()
        .map(|&(t, o)| {
            let z = mix(z, t);
            let over = (0..=m).map(|j| {
                let k = f64::from(j) / f64::from(m);
                skin(z, mix(a, k), if j == 0 || j == m { o - 0.0010 } else { o })
            });
            over.chain((0..=m).rev().map(|j| skin(z, mix(a, f64::from(j) / f64::from(m)), out - 0.006))).collect()
        })
        .collect();
    lofted(&rings)
}

fn hull(b: &mut Bench) {
    // the dark hull shows only in the gap between the shells
    let core: Vec<Vec<DVec3>> = stations().iter().map(|s| (0..40).map(|k| skin(s[0], TAU * f64::from(k) / 40.0, -0.004)).collect()).collect();
    b.put(lofted(&core), CARBON);
    b.put(shell(true, 0.0, 0.0060), BONE);
    b.put(shell(false, 0.0, -0.0060), GREY);

    // a flame stripe over the shoulders and one on the brow
    for a in [[0.72, 0.98], [PI - 0.98, PI - 0.72]] {
        b.put(plate([-0.236, 0.118], a, 0.0012), FLAME);
    }
    b.put(plate([0.128, 0.150], [0.55, PI - 0.55], 0.0012), FLAME);

    // the battery under its strap, a latch at its end
    b.put(plate([-0.180, 0.040], [1.12, PI - 1.12], 0.0100), CARBON);
    for z in [-0.150, 0.004] {
        b.put(plate([z, z + 0.022], [1.06, PI - 1.06], 0.0122), RUBBER);
        let (p, m) = seat(z + 0.011, FRAC_PI_2);
        b.put(set(block(v3(-0.014, 0.0116, -0.0075), v3(0.014, 0.0160, 0.0075), 0.0012), p, m), STEEL);
        b.put(set(block(v3(-0.010, 0.0150, -0.0035), v3(0.010, 0.0172, 0.0035), 0.0008), p, m), BLACK);
    }
    // charge lights
    for i in 0..4 {
        let (p, m) = seat(-0.106 + 0.009 * f64::from(i), FRAC_PI_2);
        b.put(set(block(v3(0.020, 0.0090, -0.0028), v3(0.027, 0.0108, 0.0028), 0.0004), p, m), if i == 3 { RUBBER } else { GREEN });
    }

    // louvres on both flanks, over a dark opening
    for flip in [false, true] {
        let round = |a: f64| if flip { PI - a } else { a };
        let mut a = [round(0.24), round(0.60)];
        a.sort_by(f64::total_cmp);
        b.put(plate([-0.170, -0.040], a, 0.0006), RUBBER);
        for i in 0..8 {
            let (p, m) = seat(-0.160 + 0.0158 * f64::from(i), round(0.42));
            let fin = milled(&soft(&[[-0.0050, 0.0000], [0.0050, 0.0040], [0.0058, 0.0056], [0.0040, 0.0060], [-0.0050, 0.0020]], 0.0004), Way::Across, -0.0215, 0.0215, 0.0005);
            b.put(set(fin, p, m), GREY);
        }
        // screws along the belt, never quite the same turn
        for (i, z) in [-0.250, -0.190, -0.020, 0.060, 0.135].into_iter().enumerate() {
            for (k, up) in [0.13, -0.15].into_iter().enumerate() {
                let (p, m) = seat(z + 0.0015 * f64::from((i * 5 + k * 3) as u32 % 4), round(up));
                b.screw(p, m.y_axis, 0.0032);
            }
        }
    }
    // cooling slots in the tail
    for i in 0..5 {
        let y = -0.012 + 0.0085 * f64::from(i);
        let w = 0.034 - 0.0012 * f64::from(i * i);
        b.put(block(v3(-w, y, -0.300), v3(w, y + 0.0042, -0.286), 0.0010), if i == 2 { BRIGHT } else { BLACK });
    }
    // two swept fins with a whip aerial behind each
    for x in [-1.0, 1.0] {
        let fin = milled(&soft(&[[-0.180, 0.0], [-0.262, 0.0], [-0.318, 0.088], [-0.284, 0.094], [-0.236, 0.040]], 0.006), Way::Across, -0.0028, 0.0028, 0.0010);
        let lean = DMat3::from_rotation_z(-x * 0.42);
        b.put(set(fin, v3(x * 0.046, 0.052, 0.0), lean), BONE);
        let tip = milled(&soft(&[[-0.2990, 0.060], [-0.3180, 0.0885], [-0.2840, 0.0945], [-0.2700, 0.078]], 0.003), Way::Across, -0.0034, 0.0034, 0.0008);
        b.put(set(tip, v3(x * 0.046, 0.052, 0.0), lean), FLAME);
        b.put(tube(&[v3(x * 0.028, 0.058, -0.235), v3(x * 0.030, 0.115, -0.262), v3(x * 0.036, 0.172, -0.310)], 8, 0.0013, 8), RUBBER);
        b.put(turned(&[[-0.004, 0.0052], [0.006, 0.0052], [0.012, 0.0024], [0.012, 0.0]], v3(x * 0.028, 0.058, -0.235), v3(0.0, 0.9, -0.42), 14), BLACK);
    }
    // the dome of the compass
    let (p, m) = seat(0.076, FRAC_PI_2);
    b.put(turned(&[[-0.004, 0.0250], [0.0040, 0.0250], [0.0052, 0.0238], [0.0100, 0.0215], [0.0136, 0.0160], [0.0152, 0.0080], [0.0156, 0.0]], p, m.y_axis, 30), CARBON);
}

/// The eye: a ball in a yoke, a deep lens with a red light in it, and a hood over it.
fn eye(b: &mut Bench) {
    let c = v3(0.0, -0.020, 0.222);
    let r = 0.046;
    b.put(turned(&[[0.160, 0.030], [0.196, 0.030], [0.198, 0.028], [0.206, 0.028]], v3(0.0, c.y, 0.0), DVec3::Z, 26), BLACK);
    let mut ball: Vec<[f64; 2]> = (0..=22).map(|i| { let a = PI * (1.0 - 0.80 * f64::from(i) / 22.0); [r * a.cos(), r * a.sin()] }).collect();
    let end = ball[22];
    ball.extend([[end[0] + 0.0030, end[1]], [end[0] + 0.0042, end[1] - 0.0012], [end[0] + 0.0042, 0.0225], [0.0310, 0.0215]]);
    b.put(turned(&ball, c, DVec3::Z, 40), CARBON);
    // rings step down into the lens
    b.put(turned(&[[0.0300, 0.0232], [0.0395, 0.0232], [0.0405, 0.0222], [0.0405, 0.0196], [0.0350, 0.0180], [0.0350, 0.0160]], c, DVec3::Z, 36), BRIGHT);
    b.put(turned(&[[0.0325, 0.0182], [0.0362, 0.0150], [0.0378, 0.0118], [0.0382, 0.0108]], c, DVec3::Z, 32), LENS);
    b.put(turned(&[[0.0340, 0.0112], [0.0388, 0.0102], [0.0402, 0.0060], [0.0406, 0.0]], c, DVec3::Z, 24), RED);
    for x in [-1.0, 1.0] {
        // the yoke and its bearing
        let arm = milled(&soft(&[[0.150, -0.034], [0.222, -0.036], [0.236, -0.020], [0.222, -0.004], [0.150, 0.000]], 0.006), Way::Across, 0.0475, 0.0560, 0.0014);
        b.put(if x > 0.0 { arm } else { crate::solid::mirrored(arm) }, GREY);
        b.put(turned(&[[0.0555, 0.0125], [0.0590, 0.0125], [0.0602, 0.0113], [0.0602, 0.0062], [0.0580, 0.0056], [0.0580, 0.0]], v3(0.0, c.y, c.z), DVec3::X * x, 24), BRIGHT);
        // a small second eye on each side of the nose
        let q = v3(x * 0.072, 0.004, 0.164);
        let d = v3(x * 0.42, 0.05, 1.0);
        b.put(turned(&[[-0.020, 0.0110], [0.010, 0.0110], [0.0112, 0.0098], [0.0112, 0.0078], [0.0075, 0.0074]], q, d, 22), BLACK);
        b.put(turned(&[[0.0060, 0.0078], [0.0086, 0.0050], [0.0094, 0.0]], q, d, 18), LENS);
    }
    let hood: Vec<Vec<DVec3>> = [(0.170, 0.050, 0.030), (0.205, 0.052, 0.034), (0.246, 0.049, 0.035), (0.262, 0.044, 0.033)]
        .iter()
        .map(|&(z, w, h)| {
            let arc = |k: f64, i: i32| { let a = 0.30 + (PI - 0.60) * f64::from(i) / 16.0; v3(w * k * a.cos(), c.y + 0.018 + h * k * a.sin(), z) };
            (0..=16).map(|i| arc(1.0, i)).chain((0..=16).rev().map(|i| arc(0.93, i))).collect()
        })
        .collect();
    b.put(lofted(&hood), BONE);
}

/// The gun on its ring under the belly, with a drum of rounds.
fn sting(b: &mut Bench) {
    let y = MUZZLE.y;
    b.put(turned(&[[0.066, 0.052], [0.092, 0.052], [0.094, 0.050], [0.094, 0.043], [0.098, 0.043], [0.098, 0.047], [0.108, 0.047], [0.110, 0.045], [0.110, 0.0]], DVec3::ZERO, -DVec3::Y, 40), BLACK);
    for i in 0..10 {
        let a = TAU * f64::from(i) / 10.0 + 0.1;
        b.screw(v3(0.0465 * a.cos(), -0.0935, 0.0465 * a.sin()), -DVec3::Y, 0.0026);
    }
    for x in [-1.0, 1.0] {
        let cheek = milled(&soft(&[[-0.030, -0.104], [0.030, -0.104], [0.018, y - 0.012], [-0.018, y - 0.012]], 0.007), Way::Across, 0.0250, 0.0310, 0.0012);
        b.put(if x > 0.0 { cheek } else { crate::solid::mirrored(cheek) }, GREY);
        b.put(turned(&[[0.0305, 0.0085], [0.0340, 0.0085], [0.0350, 0.0075], [0.0350, 0.0]], v3(0.0, y, 0.0), DVec3::X * x, 6), STEEL);
    }
    // the receiver, a cooling jacket and the barrel in it
    b.put(milled(&soft(&[[-0.082, y - 0.020], [0.080, y - 0.022], [0.092, y - 0.012], [0.092, y + 0.014], [0.078, y + 0.024], [-0.060, y + 0.024], [-0.082, y + 0.012]], 0.005), Way::Across, -0.0215, 0.0215, 0.0030), BLACK);
    b.put(block(v3(-0.0235, y + 0.002, -0.050), v3(-0.0205, y + 0.013, 0.010), 0.0008), BRIGHT);
    let mut jacket = vec![[0.088, 0.0165], [0.100, 0.0165]];
    for i in 0..11 {
        let z = 0.103 + 0.0120 * f64::from(i);
        jacket.extend([[z, 0.0125], [z + 0.0050, 0.0125], [z + 0.0055, 0.0170], [z + 0.0062, 0.0176], [z + 0.0098, 0.0176], [z + 0.0105, 0.0170]]);
    }
    jacket.extend([[0.236, 0.0125], [0.236, 0.0]]);
    b.round(&jacket, y, 26, GREY);
    b.round(&[[0.230, 0.0078], [0.300, 0.0072]], y, 20, STEEL);
    b.round(&[[0.296, 0.0], [0.296, 0.0110], [0.298, 0.0124], [0.306, 0.0124], [0.307, 0.0092], [0.312, 0.0092], [0.313, 0.0124], [0.321, 0.0124], [0.322, 0.0092], [0.327, 0.0092], [0.328, 0.0124], [0.3385, 0.0124], [0.340, 0.0110], [0.340, 0.0056], [0.318, 0.0050], [0.318, 0.0]], y, 24, BLACK);
    // the drum hangs on the left, a belt chute runs up into the hull
    let d = v3(0.024, y - 0.004, -0.030);
    let mut drum = vec![[0.0, 0.0], [0.0, 0.034], [0.003, 0.037]];
    for i in 0..4 {
        let x = 0.0070 + 0.0095 * f64::from(i);
        drum.extend([[x, 0.037], [x + 0.001, 0.0352], [x + 0.0035, 0.0352], [x + 0.0045, 0.037]]);
    }
    drum.extend([[0.045, 0.037], [0.048, 0.034], [0.048, 0.022], [0.046, 0.021], [0.046, 0.010], [0.051, 0.009], [0.051, 0.0]]);
    b.put(turned(&drum, d, DVec3::X, 40), CARBON);
    b.put(tube(&[v3(-0.018, y + 0.008, -0.030), v3(-0.046, y + 0.016, -0.034), v3(-0.062, y + 0.050, -0.040), v3(-0.056, y + 0.094, -0.044)], 8, 0.0100, 12), RUBBER);
    for i in 0..7 {
        let t = f64::from(i) / 6.0;
        let p = v3(-0.030 - 0.032 * (t * 1.5).min(1.0), y + 0.012 + 0.066 * t * t, -0.032 - 0.010 * t);
        b.put(turned(&[[-0.0018, 0.0112], [-0.0010, 0.0122], [0.0010, 0.0122], [0.0018, 0.0112]], p, v3(-1.0 + t, 0.15 + t, -0.05), 14), BLACK);
    }
}

/// An arm, its motor and the duct round its rotor.
fn arm(b: &mut Bench, k: usize) {
    let d = outward(k);
    let side = DVec3::Y.cross(d);
    let (far, _) = AXLE;
    let along = |r: f64, y: f64| d * r + DVec3::Y * y;
    // flat carbon spar, thick at the root
    let spar = eased(&[[0.085, 0.004], [0.150, 0.010], [0.280, 0.024], [0.420, 0.034], [0.520, 0.036]], 6);
    let n = spar.len() - 1;
    let rings: Vec<Vec<DVec3>> = spar
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let t = i as f64 / n as f64;
            ring(along(q.x, q.y), side, DVec3::Y, 0.0270 - 0.0110 * t, 0.0150 - 0.0060 * t, 3.2, 26)
        })
        .collect();
    b.put(lofted(&rings), CARBON);
    // the clamp at its root, with two bolts
    let clamp: Vec<Vec<DVec3>> = [(0.146, 0.94), (0.149, 1.0), (0.183, 0.97), (0.186, 0.91)].iter().map(|&(r, s)| ring(along(r, 0.0095 + (r - 0.15) * 0.10), side, DVec3::Y, 0.0320 * s, 0.0200 * s, 4.0, 28)).collect();
    b.put(lofted(&clamp), GREY);
    for x in [-1.0, 1.0] {
        b.screw(along(0.166, 0.0288) + side * (x * 0.019), DVec3::Y, 0.0040);
    }
    // a band of flame, so that its nose and tail tell apart
    if d.z > 0.0 {
        let band: Vec<Vec<DVec3>> = [0.232, 0.262].iter().map(|&r| { let t = (r - 0.085) / 0.435; ring(along(r, 0.0196 + (r - 0.232) * 0.10), side, DVec3::Y, 0.0278 - 0.0110 * t, 0.0158 - 0.0060 * t, 3.2, 26) }).collect();
        b.put(lofted(&band), FLAME);
    }
    // three wires to the motor, held by clips
    for (i, look) in [RUBBER, COPPER, RUBBER].into_iter().enumerate() {
        let s = side * (0.0052 * (i as f64 - 1.0));
        b.put(tube(&[along(0.170, -0.006) + s, along(0.215, 0.001) + s, along(0.300, 0.0105) + s, along(0.420, 0.0205) + s, along(0.492, 0.0220) + s * 1.8], 5, 0.0023, 9), look);
    }
    for r in [0.215, 0.310, 0.405] {
        let clip = block(v3(-0.0110, -0.0045, -0.0040), v3(0.0110, 0.0040, 0.0040), 0.0010);
        b.put(set(clip, along(r, 0.0010 + (r - 0.215) * 0.100), facing(d)), BLACK);
    }

    // the motor: a foot, copper windings behind the slots of its bell
    let c = d * far;
    let turn = |line: &[[f64; 2]], n: usize| turned(line, c, DVec3::Y, n);
    b.put(turn(&[[0.004, 0.0], [0.004, 0.0240], [0.008, 0.0320], [0.044, 0.0400], [0.048, 0.0400], [0.050, 0.0385], [0.050, 0.0]], 34), GREY);
    b.put(turn(&[[0.050, 0.0260], [0.053, 0.0300], [0.068, 0.0300], [0.071, 0.0260]], 30), COPPER);
    b.put(turn(&[[0.074, 0.0], [0.074, 0.0352], [0.0755, 0.0366], [0.0820, 0.0366], [0.0855, 0.0330], [0.0875, 0.0200], [0.0940, 0.0160], [0.0940, 0.0]], 36), BLACK);
    for i in 0..12 {
        let a = TAU * f64::from(i) / 12.0;
        let m = facing(v3(a.sin(), 0.0, a.cos()));
        b.put(set(block(v3(-0.0036, 0.050, 0.0305), v3(0.0036, 0.0755, 0.0362), 0.0006), c, m), BLACK);
    }

    // the duct: a lipped ring, thicker above, with a rubber bumper round it
    let duct = [[0.0600, 0.2930], [0.0600, 0.3010], [0.0640, 0.3060], [0.0760, 0.3085], [0.0980, 0.3115], [0.1160, 0.3130], [0.1240, 0.3105], [0.1280, 0.3050], [0.1270, 0.2985], [0.1215, 0.2935], [0.1100, 0.2895], [0.0900, 0.2880], [0.0700, 0.2895], [0.0600, 0.2930]];
    b.put(turn(&duct, 72), BONE);
    b.put(turn(&[[0.0850, 0.3080], [0.0850, 0.3150], [0.0865, 0.3165], [0.1005, 0.3165], [0.1020, 0.3150], [0.1020, 0.3080]], 72), RUBBER);
    // vanes hold it to the motor, set at a slant to the wash
    for i in 0..5 {
        let a = d.x.atan2(d.z) + TAU * (f64::from(i) + 0.5) / 5.0;
        let e = v3(a.sin(), 0.0, a.cos());
        let s = DVec3::Y.cross(e);
        let rings: Vec<Vec<DVec3>> = (0..=6)
            .map(|j| {
                let t = f64::from(j) / 6.0;
                let lean = 0.55 - 0.25 * t;
                let (x, y) = (s * lean.sin() + DVec3::Y * lean.cos(), DVec3::Y * lean.sin() - s * lean.cos());
                ring(c + e * (0.032 + 0.260 * t) + DVec3::Y * (0.030 + 0.042 * t), x, y, 0.0125 - 0.0030 * t, 0.0022, 2.0, 16)
            })
            .collect();
        b.put(lofted(&rings), CARBON);
    }
    // a lamp on the duct's outer side: red on the left, green on the right, red behind
    let lamp = c + d * 0.3155 + DVec3::Y * 0.0935;
    b.put(set(block(v3(-0.0150, -0.0060, -0.0040), v3(0.0150, 0.0060, 0.0030), 0.0016), lamp, facing(d)), BLACK);
    b.put(set(block(v3(-0.0110, -0.0030, 0.0020), v3(0.0110, 0.0030, 0.0046), 0.0010), lamp, facing(d)), if d.z > 0.0 && d.x < 0.0 { GREEN } else { RED });
}

/// Two bent runners to land on.
fn runners(b: &mut Bench) {
    let low = -0.212;
    for x in [-1.0, 1.0] {
        b.put(tube(&[v3(x * 0.128, low + 0.030, 0.186), v3(x * 0.128, low + 0.006, 0.160), v3(x * 0.128, low, 0.110), v3(x * 0.128, low, 0.0), v3(x * 0.128, low, -0.130), v3(x * 0.128, low + 0.004, -0.170)], 7, 0.0056, 12), CARBON);
        for z in [-0.105, 0.095] {
            b.put(tube(&[v3(x * 0.070, -0.052, z * 0.80), v3(x * 0.098, -0.100, z * 0.92), v3(x * 0.120, -0.165, z), v3(x * 0.128, low, z)], 7, 0.0050, 12), GREY);
            b.put(turned(&[[-0.013, 0.0072], [-0.012, 0.0082], [0.012, 0.0082], [0.013, 0.0072]], v3(x * 0.128, low, z), DVec3::Z, 16), BLACK);
            b.put(turned(&[[-0.004, 0.0130], [0.010, 0.0130], [0.014, 0.0100], [0.016, 0.0052]], v3(x * 0.074, -0.058, z * 0.81), v3(x * 0.42, -0.90, z * 0.6), 20), BLACK);
        }
        for z in [-0.148, 0.125] {
            b.put(turned(&[[-0.016, 0.0060], [-0.015, 0.0080], [0.015, 0.0080], [0.016, 0.0060]], v3(x * 0.128, low, z), DVec3::Z, 14), RUBBER);
        }
    }
}

/// The drone without its rotors.
#[must_use]
pub fn drone() -> BuildingModel {
    let mut b = Bench::default();
    hull(&mut b);
    eye(&mut b);
    sting(&mut b);
    runners(&mut b);
    (0..4).for_each(|k| arm(&mut b, k));
    b.finish()
}

/// A rotor of three twisted blades round +Y, its hub at the origin. It bites when it turns from +Z
/// to +X, `back` the other way.
#[must_use]
pub fn rotor(back: bool) -> BuildingModel {
    let mut b = Bench::default();
    let hand = if back { -1.0 } else { 1.0 };
    for i in 0..3 {
        let a = TAU * f64::from(i) / 3.0;
        let e = v3(a.sin(), 0.0, a.cos());
        // the way the blade moves
        let go = v3(a.cos(), 0.0, -a.sin()) * hand;
        let blade = |from: f64, to: f64, thick: f64| {
            let rings: Vec<Vec<DVec3>> = (0..=16)
                .map(|j| {
                    let t = from + (to - from) * f64::from(j) / 16.0;
                    let r = 0.012 + (TIP - 0.012) * t;
                    let pitch = 0.62 - 0.42 * t.sqrt();
                    let wide = (0.011 + 0.052 * t.powf(0.7) * (1.0 - 0.62 * t)) * (1.0 - ((t - 0.90).max(0.0) / 0.10).powi(2) * 0.55);
                    let (x, y) = (go * pitch.cos() + DVec3::Y * pitch.sin(), DVec3::Y * pitch.cos() - go * pitch.sin());
                    let mid = e * r + DVec3::Y * (0.004 * t) - go * (0.010 * t * t);
                    // a cambered section, blunt ahead and thin behind
                    (0..24)
                        .map(|k| {
                            let (s, c) = (TAU * (f64::from(k) + 0.5) / 24.0).sin_cos();
                            let deep = (0.0030 - 0.0016 * t + thick) * (1.0 + 0.55 * c);
                            mid + x * (wide * 0.5 * c) + y * (s * deep + 0.0030 * (1.0 - c * c))
                        })
                        .collect()
                })
                .collect();
            lofted(&rings)
        };
        b.put(blade(0.0, 0.90, 0.0), CARBON);
        b.put(blade(0.90, 1.0, 0.0001), FLAME);
    }
    b.put(turned(&[[-0.0060, 0.0], [-0.0060, 0.0170], [-0.0045, 0.0185], [0.0060, 0.0185], [0.0085, 0.0160], [0.0085, 0.0]], DVec3::ZERO, DVec3::Y, 28), GREY);
    b.put(turned(&[[0.0080, 0.0098], [0.0150, 0.0098], [0.0162, 0.0086], [0.0162, 0.0]], DVec3::ZERO, DVec3::Y, 6), BRIGHT);
    b.put(turned(&[[0.0150, 0.0050], [0.0230, 0.0050], [0.0250, 0.0030], [0.0250, 0.0]], DVec3::ZERO, DVec3::Y, 14), STEEL);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(m: &BuildingModel) -> impl Iterator<Item = (Stuff, DVec3)> + '_ {
        m.pieces.iter().flat_map(|q| {
            let s = &m.shapes[q.shape as usize];
            s.lods[0].mesh.vertices.iter().map(move |v| {
                assert!((v.normal.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 0.02, "{v:?}");
                (s.stuff, DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3]))))
            })
        })
    }

    #[test]
    fn the_rotors_turn_free_in_their_ducts() {
        for back in [false, true] {
            let r = rotor(back);
            let (low, high, wide) = points(&r).fold((9.0f64, -9.0f64, 0.0f64), |(l, h, w), (_, p)| (l.min(p.y), h.max(p.y), w.max(p.x.hypot(p.z))));
            assert!(wide < 0.2875 && wide > 0.27, "{wide}");
            assert!(low > -0.012 && high < 0.03, "{low} {high}");
        }
        let t0 = std::time::Instant::now();
        let d = drone();
        let dt = t0.elapsed();
        println!("drone: {} triangles, {} shapes, {:.2} ms", d.triangles(0), d.shapes.len(), dt.as_secs_f64() * 1e3);
        assert!(d.shapes.len() <= 16, "drone shapes {}", d.shapes.len());
        assert!((10_000..90_000).contains(&d.triangles(0)), "{}", d.triangles(0));
        for (stuff, p) in points(&d) {
            assert!(p.is_finite());
            assert!(p.y > -0.23 && p.z <= MUZZLE.z.max(0.70), "{p}");
            for k in 0..4 {
                let c = outward(k) * AXLE.0;
                let r = (p.x - c.x).hypot(p.z - c.z);
                // nothing in the disc the blades sweep
                assert!(!(r > 0.022 && r < TIP && (AXLE.1 - 0.009..AXLE.1 + 0.02).contains(&p.y)), "{stuff:?} at {p} in the way of rotor {k}");
            }
        }
    }
}
