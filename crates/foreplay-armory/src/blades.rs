// SPDX-License-Identifier: MPL-2.0
//! Blades and poles: forged steel, wound grips, wood.

use crate::guns::{BRASS, BRIGHT, Bench, CORD, LEATHER, STEEL, WALNUT};
use crate::solid::{Way, eased, lofted, milled, ridged, ring, soft, turned, v2, v3};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::building_pieces::PieceMesh;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blade {
    Machete,
    Great,
    Dual,
    Staff,
    Spear,
    Dagger,
    Hatchet,
}

impl Blade {
    pub const ALL: [Blade; 7] = [Blade::Machete, Blade::Great, Blade::Dual, Blade::Staff, Blade::Spear, Blade::Dagger, Blade::Hatchet];
}

/// One place along a blade: z, the back's y, the edge's y, half the thickness.
type Station = [f64; 4];

/// Single edged: a back with a groove under it, a bevel down to the edge.
fn single(line: &[Station]) -> PieceMesh {
    let ring = |s: &Station| -> (f64, Vec<DVec2>) {
        let [z, b, e, t] = *s;
        let y = |k: f64| b + (e - b) * k;
        let right = [v2(t * 0.75, b), v2(t, y(0.04)), v2(t, y(0.14)), v2(t * 0.55, y(0.20)), v2(t * 0.55, y(0.32)), v2(t * 0.95, y(0.38)), v2(t * 0.80, y(0.70)), v2(0.00025, e)];
        (z, right.iter().copied().chain(right.iter().rev().map(|p| v2(-p.x, p.y))).collect())
    };
    let half = [0.3, 0.5, 0.2, 0.3, 0.0, 0.3, 0.5, 1.0];
    let edge: Vec<f64> = half.iter().chain(half.iter().rev()).copied().collect();
    ridged(&line.iter().map(ring).collect::<Vec<_>>(), &edge)
}

/// Double edged: a ridge or groove along the middle, bevels to both sides. Stations give z, half
/// the width, half the thickness and how deep the groove is, 0 to 1.
fn double(line: &[Station]) -> PieceMesh {
    let ring = |s: &Station| -> (f64, Vec<DVec2>) {
        let [z, w, t, deep] = *s;
        let floor = t * (1.0 - 0.6 * deep);
        let right = [v2(0.00025, -w), v2(t * 0.72, -w * 0.62), v2(t, -w * 0.30), v2(floor, -w * 0.18), v2(floor, w * 0.18), v2(t, w * 0.30), v2(t * 0.72, w * 0.62), v2(0.00025, w)];
        (z, right.iter().copied().chain(right.iter().rev().map(|p| v2(-p.x, p.y))).collect())
    };
    let half = [1.0, 0.4, 0.3, 0.0, 0.0, 0.3, 0.4, 1.0];
    let edge: Vec<f64> = half.iter().chain(half.iter().rev()).copied().collect();
    ridged(&line.iter().map(ring).collect::<Vec<_>>(), &edge)
}

/// Leather or cord wound round a grip from `z[0]` to `z[1]`, a little fuller in the middle; `oval`
/// for a blade's, so that one feels the edge.
fn wound(b: &mut Bench, z: [f64; 2], r: f64, turn: f64, oval: bool, look: crate::guns::Look) {
    let (wide, tall) = if oval { (0.90, 1.06) } else { (1.0, 1.0) };
    let n = ((z[1] - z[0]) / turn * 7.0).ceil() as usize;
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let at = z[0] + (z[1] - z[0]) * t;
            let full = r * (0.96 + 0.05 * (t * std::f64::consts::PI).sin()) * if i == 0 || i == n { 0.93 } else { 1.0 };
            (0..18)
                .map(|k| {
                    let a = TAU * k as f64 / 18.0;
                    let lap = (at / turn - k as f64 / 18.0).rem_euclid(1.0);
                    let g = full + r * 0.075 * (lap * std::f64::consts::PI).sin().powf(0.5) - r * 0.04;
                    v3(a.cos() * g * wide, a.sin() * g * tall, at)
                })
                .collect()
        })
        .collect();
    b.put(lofted(&rings), look);
}

/// A cross guard along y whose arms lean towards the point and end in knobs.
fn quillons(b: &mut Bench, z: f64, long: f64, thick: f64, lean: f64, look: crate::guns::Look) {
    let n = 28;
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let u = f64::from(i) / f64::from(n) * 2.0 - 1.0;
            let a = u.abs();
            let knob = 0.62 * (-((a - 0.94) / 0.045).powi(2)).exp();
            let k = (1.0 - 0.45 * a + knob) * if i == 0 || i == n { 0.45 } else { 1.0 };
            ring(v3(0.0, u * long, z + lean * a * a), DVec3::X, DVec3::Z, thick * k * (1.0 + 0.5 * (-(a / 0.12).powi(2)).exp()), thick * 0.8 * k, 2.6, 16)
        })
        .collect();
    b.put(lofted(&rings), look);
}

/// Stations along a few given ones, eased.
fn along(p: &[Station], each: usize) -> Vec<Station> {
    let col = |c: usize| eased(&p.iter().map(|s| [s[0], s[c]]).collect::<Vec<_>>(), each);
    let (a, b, c) = (col(1), col(2), col(3));
    (0..a.len()).map(|i| [a[i].x, a[i].y, b[i].y, c[i].y]).collect()
}

/// Stations to a point: from width `w` at `z[0]` to nothing at `z[1]`.
fn point(line: &mut Vec<Station>, z: [f64; 2], w: f64, t: f64) {
    for i in 1..=10 {
        let k = f64::from(i) / 10.0;
        line.push([z[0] + (z[1] - z[0]) * k, w * (1.0 - k.powf(1.7)) + 0.0002, t * (1.0 - 0.75 * k), 0.0]);
    }
}

fn pole(b: &mut Bench, z: [f64; 2], r: f64) {
    // grown wood is never quite straight nor quite round
    let n = 48;
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            let at = z[0] + (z[1] - z[0]) * t;
            let calm = (at.abs() / 0.35).min(1.0);
            let w = r * (1.0 + 0.030 * calm * (at * 17.0).sin() + 0.02 * calm * (at * 41.0 + 1.0).sin());
            ring(v3(0.0018 * calm * (at * 6.1 + 0.7).sin(), 0.0015 * calm * (at * 4.7).cos(), at), DVec3::X, DVec3::Y, w, w * 1.015, 2.1, 18)
        })
        .collect();
    b.put(lofted(&rings), WALNUT);
}

fn machete() -> Bench {
    let mut b = Bench::default();
    let mut line = along(&[[0.112, -0.0150, 0.0190, 0.0030], [0.30, -0.0148, 0.0205, 0.0028], [0.55, -0.0135, 0.0245, 0.0025], [0.72, -0.0110, 0.0270, 0.0021], [0.80, -0.0075, 0.0262, 0.0018]], 8);
    for i in 1..=10 {
        let k = f64::from(i) / 10.0;
        line.push([0.80 + 0.10 * k, -0.0075 + 0.0215 * k.powf(1.25), 0.0262 - 0.0120 * k.powi(3), 0.0018 * (1.0 - 0.7 * k)]);
    }
    b.put(single(&line), BRIGHT);
    wound(&mut b, [-0.098, 0.096], 0.0172, 0.0125, true, LEATHER);
    b.round(&[[0.094, 0.0], [0.094, 0.0180], [0.097, 0.0198], [0.101, 0.0198], [0.104, 0.0175], [0.104, 0.0]], 0.0, 24, BRASS);
    b.put(milled(&soft(&[[-0.0150, -0.030], [0.0150, -0.030], [0.0190, 0.0], [0.0150, 0.036], [0.0060, 0.050], [-0.0060, 0.050], [-0.0150, 0.036], [-0.0190, 0.0]], 0.006), Way::Along, 0.103, 0.111, 0.0016), STEEL);
    b.put(milled(&soft(&[[0.0055, -0.0185], [0.0055, 0.0230], [-0.0055, 0.0230], [-0.0055, -0.0185]], 0.002), Way::Along, 0.110, 0.122, 0.0012), BRASS);
    b.round(&[[-0.130, 0.0], [-0.130, 0.0060], [-0.128, 0.0145], [-0.121, 0.0205], [-0.112, 0.0215], [-0.104, 0.0190], [-0.100, 0.0175], [-0.096, 0.0175], [-0.096, 0.0]], 0.0, 24, BRASS);
    b
}

fn great() -> Bench {
    let mut b = Bench::default();
    let mut line = along(&[[0.095, 0.0290, 0.0048, 1.0], [0.40, 0.0275, 0.0044, 1.0], [0.72, 0.0255, 0.0038, 1.0], [0.86, 0.0245, 0.0035, 0.25], [1.00, 0.0228, 0.0032, 0.0]], 8);
    point(&mut line, [1.00, 1.22], 0.0228, 0.0032);
    b.put(double(&line), BRIGHT);
    wound(&mut b, [-0.085, 0.074], 0.0172, 0.0120, true, LEATHER);
    wound(&mut b, [-0.258, -0.098], 0.0168, 0.0120, true, LEATHER);
    for z in [-0.0915, 0.0780, -0.2620] {
        b.round(&[[z - 0.007, 0.0], [z - 0.007, 0.0180], [z - 0.004, 0.0200], [z, 0.0188], [z + 0.004, 0.0200], [z + 0.007, 0.0180], [z + 0.007, 0.0]], 0.0, 24, BRASS);
    }
    quillons(&mut b, 0.090, 0.128, 0.0112, 0.022, STEEL);
    // small lugs that catch a blade
    b.both(turned(&[[0.0, 0.0050], [0.018, 0.0034], [0.024, 0.0046], [0.028, 0.0]], v3(0.004, 0.0, 0.095), v3(0.35, 0.0, 1.0), 14), STEEL);
    // the wheel at the end
    b.put(turned(&[[-0.0145, 0.0], [-0.0145, 0.0080], [-0.0115, 0.0115], [-0.0115, 0.0200], [-0.0070, 0.0270], [0.0070, 0.0270], [0.0115, 0.0200], [0.0115, 0.0115], [0.0145, 0.0080], [0.0145, 0.0]], v3(0.0, 0.0, -0.287), DVec3::X, 32), STEEL);
    b.round(&[[-0.3180, 0.0], [-0.3180, 0.0045], [-0.3150, 0.0065], [-0.3110, 0.0065]], 0.0, 12, BRASS);
    b
}

fn dual() -> Bench {
    let mut b = Bench::default();
    let mut line = along(&[[0.100, -0.0130, 0.0165, 0.0030], [0.25, -0.0135, 0.0165, 0.0028], [0.42, -0.0085, 0.0210, 0.0025], [0.56, 0.0000, 0.0275, 0.0021]], 9);
    for i in 1..=10 {
        let k = f64::from(i) / 10.0;
        line.push([0.56 + 0.19 * k, 0.0000 + 0.0330 * k.powf(1.35), 0.0275 + 0.0062 * (k * 3.0).sin() * (1.0 - k) + 0.0060 * k, 0.0021 * (1.0 - 0.7 * k)]);
    }
    b.put(single(&line), BRIGHT);
    wound(&mut b, [-0.088, 0.086], 0.0172, 0.0080, true, CORD);
    quillons(&mut b, 0.094, 0.042, 0.0085, 0.016, BRASS);
    b.round(&[[-0.115, 0.0], [-0.115, 0.0095], [-0.111, 0.0170], [-0.104, 0.0200], [-0.096, 0.0185], [-0.090, 0.0172], [-0.086, 0.0172], [-0.086, 0.0]], 0.0, 8, BRASS);
    b
}

fn cap(b: &mut Bench, z: f64, to: f64, r: f64) {
    let d = to.signum();
    let l = to.abs();
    b.put(turned(&[[0.0, r], [0.003, r + 0.0016], [0.007, r + 0.0016], [0.009, r + 0.0006], [l - 0.012, r + 0.0006], [l - 0.010, r + 0.0018], [l - 0.004, r + 0.0018], [l, r - 0.004], [l, 0.0]], v3(0.0, 0.0, z), DVec3::Z * d, 24), BRASS);
}

fn staff() -> Bench {
    let mut b = Bench::default();
    pole(&mut b, [-0.945, 0.795], 0.0168);
    wound(&mut b, [-0.085, 0.085], 0.0188, 0.0070, false, CORD);
    wound(&mut b, [-0.305, -0.135], 0.0188, 0.0070, false, CORD);
    cap(&mut b, 0.735, 0.075, 0.0172);
    cap(&mut b, -0.885, -0.075, 0.0172);
    b
}

fn spear() -> Bench {
    let mut b = Bench::default();
    pole(&mut b, [-0.945, 0.700], 0.0163);
    wound(&mut b, [-0.085, 0.085], 0.0188, 0.0070, false, CORD);
    wound(&mut b, [-0.305, -0.135], 0.0188, 0.0070, false, CORD);
    // a leaf on a socket, bound with cord, two pins
    let mut line = along(&[[0.752, 0.0060, 0.0052, 0.0], [0.775, 0.0170, 0.0050, 0.0], [0.815, 0.0290, 0.0046, 0.0], [0.870, 0.0270, 0.0040, 0.0]], 7);
    point(&mut line, [0.870, 1.010], 0.0270, 0.0040);
    b.put(double(&line), BRIGHT);
    b.round(&[[0.640, 0.0160], [0.640, 0.0185], [0.644, 0.0196], [0.650, 0.0185], [0.700, 0.0165], [0.742, 0.0100], [0.748, 0.0112], [0.754, 0.0098], [0.775, 0.0055], [0.800, 0.0]], 0.0, 22, STEEL);
    wound(&mut b, [0.590, 0.638], 0.0182, 0.0050, false, CORD);
    for z in [0.660, 0.682] {
        b.both(turned(&[[0.0, 0.0030], [0.0202, 0.0030], [0.0212, 0.0018], [0.0212, 0.0]], v3(0.0, 0.0, z), DVec3::X, 10), BRASS);
    }
    b.put(turned(&[[0.0, 0.0165], [0.002, 0.0180], [0.008, 0.0180], [0.012, 0.0160], [0.065, 0.0030], [0.070, 0.0]], v3(0.0, 0.0, -0.920), -DVec3::Z, 20), STEEL);
    b
}

fn dagger() -> Bench {
    let mut b = Bench::default();
    let mut line = along(&[[0.080, 0.0170, 0.0036, 1.0], [0.140, 0.0160, 0.0034, 1.0], [0.185, 0.0152, 0.0031, 0.0]], 7);
    point(&mut line, [0.185, 0.302], 0.0152, 0.0031);
    b.put(double(&line), BRIGHT);
    wound(&mut b, [-0.078, 0.066], 0.0168, 0.0095, true, LEATHER);
    quillons(&mut b, 0.073, 0.037, 0.0080, 0.010, STEEL);
    b.round(&[[-0.103, 0.0], [-0.103, 0.0070], [-0.099, 0.0150], [-0.091, 0.0195], [-0.084, 0.0170], [-0.079, 0.0165], [-0.076, 0.0165], [-0.076, 0.0]], 0.0, 22, STEEL);
    b
}

fn hatchet() -> Bench {
    let mut b = Bench::default();
    // the haft: oval, swelling to a knob at its foot
    let n = 46;
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            let z = -0.128 + 0.628 * t;
            let foot = (-((z + 0.105) / 0.028).powi(2)).exp();
            let bow = 0.010 * ((z - 0.05) / 0.45).max(0.0) * (1.0 - ((z - 0.05) / 0.45).max(0.0)) * 4.0;
            let end = if i == 0 { 0.7 } else { 1.0 };
            ring(v3(0.0, -bow - 0.004 * foot, z), DVec3::X, DVec3::Y, (0.0148 + 0.0025 * foot) * end, (0.0185 + 0.0065 * foot) * end, 2.2, 22)
        })
        .collect();
    b.put(lofted(&rings), WALNUT);
    // the head, from the poll through the eye to the edge
    let head: Vec<Vec<DVec3>> = [
        [-0.0430, 0.0130, 0.0200], [-0.0410, 0.0150, 0.0222], [-0.0250, 0.0165, 0.0225], [-0.0120, 0.0225, 0.0235], [0.0080, 0.0225, 0.0235], [0.0240, 0.0150, 0.0250], [0.0450, 0.0098, 0.0330], [0.0700, 0.0062, 0.0460], [0.0880, 0.0036, 0.0550],
    ]
    .iter()
    .map(|[y, x, z]| ring(v3(0.0, *y, 0.440 - (z - 0.022) * 0.45), DVec3::X, DVec3::Z, *x, *z, 5.0, 28))
    .collect();
    b.put(lofted(&head), STEEL);
    let bit: Vec<Vec<DVec3>> = [[0.0875, 0.0037, 0.0548], [0.0960, 0.0020, 0.0590], [0.1060, 0.0003, 0.0625]].iter().map(|[y, x, z]| ring(v3(0.0, *y, 0.440 - (z - 0.022) * 0.45), DVec3::X, DVec3::Z, *x, *z, 5.0, 28)).collect();
    b.put(lofted(&bit), BRIGHT);
    // a wedge in the eye
    b.put(milled(&soft(&[[-0.0018, -0.013], [0.0018, -0.013], [0.0018, 0.011], [-0.0018, 0.011]], 0.0006), Way::Along, 0.496, 0.5015, 0.0004), BRIGHT);
    wound(&mut b, [0.330, 0.392], 0.0190, 0.0065, false, LEATHER);
    b
}

/// A blade or pole: the right hand at the origin round z, the point along +Z, the edge up.
#[must_use]
pub fn blade(what: Blade) -> BuildingModel {
    match what {
        Blade::Machete => machete(),
        Blade::Great => great(),
        Blade::Dual => dual(),
        Blade::Staff => staff(),
        Blade::Spear => spear(),
        Blade::Dagger => dagger(),
        Blade::Hatchet => hatchet(),
    }
    .finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blades_reach_as_far_as_they_strike_and_fill_the_hand() {
        for (what, tip, end) in [(Blade::Machete, 0.90, -0.13), (Blade::Great, 1.22, -0.318), (Blade::Dual, 0.75, -0.115), (Blade::Staff, 0.81, -0.96), (Blade::Spear, 1.01, -0.99), (Blade::Dagger, 0.302, -0.103), (Blade::Hatchet, 0.5015, -0.128)] {
            let m = blade(what);
            let all: Vec<DVec3> = m.pieces.iter().flat_map(|q| m.shapes[q.shape as usize].lods[0].mesh.vertices.iter().map(move |v| DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3]))))).collect();
            assert!(all.iter().all(|p| p.is_finite()), "{what:?}");
            let (lo, hi) = all.iter().fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p.z), h.max(p.z)));
            println!("{what:?} {} triangles", m.triangles(0));
            assert!((hi - tip).abs() < 0.002 && (lo - end).abs() < 0.002, "{what:?} {lo} {hi}");
            // what the fist closes round
            let r = all.iter().filter(|p| p.z.abs() < 0.03).map(|p| p.x.hypot(p.y)).fold(0.0, f64::max);
            assert!((0.0150..0.0205).contains(&r), "{what:?} {r}");
            assert!((500..30_000).contains(&m.triangles(0)));
        }
    }
}
