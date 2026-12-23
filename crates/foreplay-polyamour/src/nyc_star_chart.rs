// SPDX-License-Identifier: MPL-2.0
//! The gold sky on the ceiling of Grand Central's main hall (`foreplay-polyamour::nyc_star_chart`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published: about 2,500 stars, 60 of them lit, and the winter zodiac from Aquarius to Cancer with
//! Orion and Pegasus, painted in gold on blue-green and the wrong way round. The figures here are
//! our own drawings: each is a union of simple solids in the plane whose outline is traced, so none
//! is copied from the painted ones. The chart is measured in metres along the hall and along the
//! curve of the vault, both from the middle of the ceiling.

use crate::nyc_figures::{blend, egg, limb};
use crate::nyc_masonry::{v2, v3};
use bevy_math::DVec2;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Lines and stars, `(place, radius)`.
#[derive(Clone, Debug, Default)]
pub struct Chart {
    pub lines: Vec<Vec<DVec2>>,
    pub stars: Vec<(DVec2, f64)>,
}

/// Lines where `f` is zero inside the box, traced on a grid of the size `cell`.
pub fn contour(f: &dyn Fn(DVec2) -> f64, lo: DVec2, hi: DVec2, cell: f64) -> Vec<Vec<DVec2>> {
    let n = ((hi - lo) / cell).ceil();
    let (nx, ny) = (n.x as i64, n.y as i64);
    let at = |i: i64, j: i64| lo + v2(i as f64, j as f64) * cell;
    let d: Vec<f64> = (0..=ny).flat_map(|j| (0..=nx).map(move |i| (i, j))).map(|(i, j)| f(at(i, j))).collect();
    let val = |i: i64, j: i64| d[(i + j * (nx + 1)) as usize];
    // crossings are named by the grid edge they lie on
    let mut next: HashMap<[i64; 3], [i64; 3]> = HashMap::new();
    let mut place: HashMap<[i64; 3], DVec2> = HashMap::new();
    for j in 0..ny {
        for i in 0..nx {
            let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let e = [[i, j, 0], [i + 1, j, 1], [i, j + 1, 0], [i, j, 1]];
            let inside = c.map(|(a, b)| val(a, b) < 0.0);
            let (mut ins, mut outs) = (Vec::new(), Vec::new());
            for k in 0..4 {
                let l = (k + 1) % 4;
                if inside[k] == inside[l] {
                    continue;
                }
                let (a, b) = (val(c[k].0, c[k].1), val(c[l].0, c[l].1));
                place.insert(e[k], at(c[k].0, c[k].1).lerp(at(c[l].0, c[l].1), a / (a - b)));
                if inside[k] { outs.push(e[k]) } else { ins.push(e[k]) }
            }
            for (a, b) in ins.iter().zip(&outs) {
                next.insert(*a, *b);
            }
        }
    }
    let mut starts: Vec<_> = next.keys().copied().collect();
    starts.sort_unstable();
    let mut lines = Vec::new();
    for s in starts {
        let mut line = Vec::new();
        let mut at = s;
        while let Some(b) = next.remove(&at) {
            line.push(place[&at]);
            at = b;
        }
        if line.len() > 6 {
            line.push(place[&at]);
            lines.push(line);
        }
    }
    lines
}

type Solid = Box<dyn Fn(DVec2) -> f64>;

fn oval(c: [f64; 2], r: [f64; 2], turn: f64) -> Solid {
    let (s, k) = turn.to_radians().sin_cos();
    Box::new(move |p| {
        let q = p - DVec2::from(c);
        egg(v3(q.x * k + q.y * s, q.y * k - q.x * s, 0.0), v3(0.0, 0.0, 0.0), v3(r[0], r[1], 1.0))
    })
}
fn rod(a: [f64; 2], b: [f64; 2], r: [f64; 2]) -> Solid {
    Box::new(move |p| limb(p.extend(0.0), DVec2::from(a).extend(0.0), DVec2::from(b).extend(0.0), r[0], r[1]))
}
fn union(parts: Vec<Solid>, k: f64) -> Solid {
    Box::new(move |p| parts.iter().fold(f64::MAX, |d, s| blend(d.min(1e3), s(p), k)))
}

/// Smooth line through points.
fn stroke(p: &[[f64; 2]]) -> Vec<DVec2> {
    let q = |i: isize| DVec2::from(p[i.clamp(0, p.len() as isize - 1) as usize]);
    let mut v = Vec::new();
    for i in 0..p.len() as isize - 1 {
        let (a, b, c, d) = (q(i - 1), q(i), q(i + 1), q(i + 2));
        for k in 0..8 {
            let t = f64::from(k) / 8.0;
            v.push(0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t));
        }
    }
    v.push(q(p.len() as isize - 1));
    v
}

/// Joints of a person two units tall: head, chest, hips, then elbow and hand, knee and foot of
/// the left and the right side as seen.
struct Pose([[f64; 2]; 11]);

fn person(p: &Pose) -> Solid {
    let [head, chest, hips, le, lh, re, rh, lk, lf, rk, rf] = p.0;
    let s = |e: f64| [chest[0] + e * 0.17, chest[1] + 0.10];
    let h = |e: f64| [hips[0] + e * 0.09, hips[1] - 0.03];
    union(
        vec![
            oval(head, [0.095, 0.125], 0.0),
            rod(head, chest, [0.055, 0.07]),
            rod([chest[0], chest[1] + 0.03], hips, [0.165, 0.115]),
            rod([chest[0] - 0.12, chest[1] + 0.09], [chest[0] + 0.12, chest[1] + 0.09], [0.075, 0.075]),
            oval(hips, [0.155, 0.11], 0.0),
            rod(s(-1.0), le, [0.066, 0.048]),
            rod(le, lh, [0.050, 0.032]),
            oval(lh, [0.045, 0.045], 0.0),
            rod(s(1.0), re, [0.066, 0.048]),
            rod(re, rh, [0.050, 0.032]),
            oval(rh, [0.045, 0.045], 0.0),
            rod(h(-1.0), lk, [0.100, 0.060]),
            rod(lk, lf, [0.066, 0.036]),
            rod(lf, [lf[0] - 0.10, lf[1] - 0.03], [0.038, 0.026]),
            rod(h(1.0), rk, [0.100, 0.060]),
            rod(rk, rf, [0.066, 0.036]),
            rod(rf, [rf[0] + 0.10, rf[1] - 0.03], [0.038, 0.026]),
        ],
        0.035,
    )
}

/// The zodiac over a hall `long` by `arc` metres.
pub fn winter_sky(long: f64, arc: f64) -> Chart {
    let mut c = Chart::default();
    let k = long / 75.4;
    let mut add = |solid: Option<(Solid, [f64; 4])>, strokes: &[&[[f64; 2]]], stars: &[[f64; 2]], at: [f64; 2], size: f64, turn: f64| {
        let (s, t) = turn.to_radians().sin_cos();
        // drawn as if seen from outside the sky, like the real one
        let put = |p: DVec2| (DVec2::from(at) + v2(p.x * t - p.y * s, p.x * s + p.y * t) * size) * k;
        if let Some((f, b)) = solid {
            c.lines.extend(contour(&*f, v2(b[0], b[1]), v2(b[2], b[3]), 0.017).into_iter().map(|l| l.into_iter().map(put).collect::<Vec<_>>()));
        }
        c.lines.extend(strokes.iter().map(|l| stroke(l).into_iter().map(put).collect::<Vec<_>>()));
        c.stars.extend(stars.iter().enumerate().map(|(i, p)| (put(DVec2::from(*p)), if i < 3 { 0.13 } else { 0.095 })));
    };

    // Cancer
    let mut crab = vec![oval([0.0, 0.0], [0.42, 0.30], 0.0)];
    for e in [-1.0, 1.0] {
        crab.push(rod([e * 0.33, 0.16], [e * 0.62, 0.42], [0.07, 0.05]));
        crab.push(rod([e * 0.62, 0.42], [e * 0.52, 0.66], [0.06, 0.08]));
        crab.push(rod([e * 0.52, 0.66], [e * 0.30, 0.92], [0.09, 0.015]));
        crab.push(rod([e * 0.56, 0.70], [e * 0.50, 0.96], [0.05, 0.012]));
        for i in 0..4 {
            let y = 0.08 - 0.12 * f64::from(i);
            let q = [e * (0.70 - 0.04 * f64::from(i)), y + 0.12 - 0.07 * f64::from(i)];
            crab.push(rod([e * 0.36, y], q, [0.045, 0.035]));
            crab.push(rod(q, [e * (0.90 - 0.10 * f64::from(i)), y - 0.16 - 0.06 * f64::from(i)], [0.035, 0.008]));
        }
    }
    add(Some((union(crab, 0.02), [-1.1, -0.9, 1.1, 1.1])), &[&[[-0.30, 0.02], [-0.12, -0.10], [0.12, -0.10], [0.30, 0.02]], &[[-0.22, 0.14], [0.0, 0.08], [0.22, 0.14]]], &[[0.0, 0.05], [0.12, -0.05], [-0.13, 0.0], [0.55, 0.62], [-0.60, 0.45]], [31.5, 1.2], 3.4, -8.0);

    // Gemini: two figures arm in arm
    let one = person(&Pose([[-0.38, 1.0], [-0.36, 0.62], [-0.36, 0.14], [-0.72, 0.42], [-0.62, 0.08], [-0.10, 0.44], [0.12, 0.60], [-0.46, -0.36], [-0.52, -0.86], [-0.24, -0.36], [-0.24, -0.86]]));
    let two = person(&Pose([[0.36, 1.0], [0.36, 0.62], [0.36, 0.14], [0.12, 0.38], [-0.05, 0.26], [0.72, 0.52], [0.86, 0.90], [0.26, -0.36], [0.24, -0.86], [0.50, -0.36], [0.58, -0.86]]));
    add(Some((Box::new(move |p| one(p).min(two(p))), [-1.0, -1.1, 1.2, 1.3])), &[&[[0.80, 0.62], [0.90, 1.0], [0.92, 1.2]], &[[-0.70, 0.55], [-0.66, 0.10], [-0.60, -0.3]]], &[[-0.38, 1.02], [0.36, 1.02], [-0.24, -0.84], [0.50, -0.36], [-0.36, 0.14], [0.26, -0.36]], [18.0, 1.8], 3.9, 12.0);

    // Orion with club and lion's skin, below the ecliptic
    let hunter = person(&Pose([[0.02, 1.02], [0.0, 0.62], [0.02, 0.12], [-0.46, 0.80], [-0.36, 1.18], [0.46, 0.66], [0.80, 0.78], [-0.24, -0.30], [-0.42, -0.78], [0.30, -0.28], [0.36, -0.82]]));
    let club = rod([-0.34, 1.10], [-0.62, 1.72], [0.035, 0.11]);
    let skin = union(vec![oval([0.92, 0.70], [0.13, 0.40], 8.0), rod([0.86, 0.36], [0.72, 0.02], [0.08, 0.02]), rod([0.98, 0.36], [1.06, 0.04], [0.06, 0.02])], 0.03);
    add(
        Some((Box::new(move |p| hunter(p).min(club(p)).min(skin(p))), [-1.0, -1.1, 1.3, 1.95])),
        &[&[[-0.14, 0.16], [0.02, 0.10], [0.18, 0.16]], &[[0.05, 0.10], [0.10, -0.08], [0.10, -0.24]]],
        &[[-0.20, 0.72], [0.36, -0.80], [0.20, 0.72], [-0.12, 0.17], [0.02, 0.11], [0.16, 0.06], [-0.42, -0.76], [0.09, -0.10]],
        [9.0, -8.2],
        3.9,
        -14.0,
    );

    // Taurus: the front half
    let mut bull = vec![
        oval([0.30, 0.10], [0.62, 0.36], 6.0),
        rod([-0.10, 0.22], [-0.42, 0.34], [0.33, 0.24]),
        rod([-0.46, 0.38], [-0.80, 0.10], [0.17, 0.09]),
        rod([-0.02, -0.12], [-0.44, -0.40], [0.13, 0.065]),
        rod([-0.44, -0.40], [-0.28, -0.70], [0.06, 0.04]),
        rod([0.10, -0.16], [-0.06, -0.62], [0.13, 0.055]),
        rod([-0.06, -0.62], [0.16, -0.86], [0.055, 0.04]),
        rod([-0.50, 0.50], [-0.34, 0.54], [0.05, 0.02]),
        rod([0.72, 0.0], [0.80, -0.44], [0.20, 0.07]),
        rod([0.80, -0.44], [0.70, -0.86], [0.07, 0.045]),
    ];
    for (a, b, e) in [([-0.56, 0.52], [-0.80, 0.70], [-0.74, 1.02]), ([-0.44, 0.54], [-0.40, 0.86], [-0.56, 1.10])] {
        bull.push(rod(a, b, [0.055, 0.045]));
        bull.push(rod(b, e, [0.045, 0.008]));
    }
    add(Some((union(bull, 0.04), [-1.1, -1.05, 1.15, 1.25])), &[&[[-0.62, 0.34], [-0.58, 0.37], [-0.54, 0.34], [-0.58, 0.31], [-0.62, 0.34]], &[[-0.16, 0.46], [-0.24, 0.20], [-0.16, -0.02]], &[[0.88, 0.16], [1.02, -0.10], [0.96, -0.46]]], &[[-0.60, 0.34], [-0.74, 1.0], [-0.56, 1.06], [-0.70, 0.18], [-0.50, 0.22], [0.10, 0.36], [0.16, 0.40], [0.13, 0.31]], [2.0, 1.6], 4.4, 6.0);

    // Aries lying down, looking back
    let ram = union(
        vec![
            oval([0.05, 0.0], [0.62, 0.30], 0.0),
            rod([-0.42, 0.10], [-0.58, 0.48], [0.22, 0.14]),
            rod([-0.60, 0.54], [-0.88, 0.40], [0.13, 0.07]),
            rod([-0.34, -0.20], [-0.74, -0.30], [0.09, 0.05]),
            rod([-0.74, -0.30], [-0.52, -0.42], [0.05, 0.035]),
            rod([0.44, -0.18], [0.20, -0.40], [0.13, 0.05]),
            rod([0.20, -0.40], [0.52, -0.44], [0.05, 0.035]),
            rod([0.64, 0.08], [0.84, -0.06], [0.07, 0.05]),
        ],
        0.05,
    );
    let horn: Vec<[f64; 2]> = (0..=16).map(|i| { let t = f64::from(i) / 16.0; let r = 0.26 * (1.0 - 0.72 * t); [-0.46 + r * (2.2 - t * 8.5).cos(), 0.52 + r * (2.2 - t * 8.5).sin()] }).collect();
    let wool: Vec<Vec<[f64; 2]>> = (0..5).map(|i| { let x = -0.25 + 0.17 * f64::from(i); (0..=10).map(|j| { let a = TAU * f64::from(j) / 10.0; [x + 0.055 * a.cos(), 0.05 * f64::from(i % 2) + 0.055 * a.sin()] }).collect() }).collect();
    let mut strokes: Vec<&[[f64; 2]]> = vec![&horn];
    strokes.extend(wool.iter().map(|w| &w[..]));
    add(Some((ram, [-1.1, -0.6, 1.05, 0.95])), &strokes, &[[-0.62, 0.62], [-0.74, 0.54], [-0.80, 0.44], [0.40, 0.18]], [-11.0, 1.6], 3.9, 6.0);

    // Pisces: two fishes on a cord
    let fish = || union(vec![oval([0.0, 0.0], [0.48, 0.17], 0.0), rod([0.40, 0.0], [0.72, 0.18], [0.07, 0.03]), rod([0.40, 0.0], [0.72, -0.18], [0.07, 0.03]), rod([-0.05, 0.10], [0.12, 0.30], [0.08, 0.015]), rod([0.0, -0.10], [0.14, -0.26], [0.06, 0.015])], 0.05);
    let marks: [&[[f64; 2]]; 3] = [&[[-0.30, 0.12], [-0.24, 0.0], [-0.30, -0.12]], &[[-0.40, 0.04], [-0.37, 0.06], [-0.35, 0.03], [-0.38, 0.01], [-0.40, 0.04]], &[[-0.10, 0.02], [0.10, 0.0], [0.34, 0.0]]];
    for (at, turn, end) in [([-23.0, 4.2], 24.0, 0.0), ([-24.5, -2.4], -160.0, 0.0)] {
        let _: f64 = end;
        add(Some((fish(), [-0.7, -0.5, 0.95, 0.5])), &marks, &[[-0.30, 0.05], [0.0, 0.0], [0.30, 0.04]], at, 3.1, turn);
    }
    add(None, &[&[[-20.8, 5.3], [-18.4, 5.0], [-17.0, 3.0], [-18.0, 0.8], [-20.0, -0.4], [-22.2, -1.6]]], &[[-17.1, 2.6], [-18.6, 5.0], [-19.4, -0.2]], [0.0, 0.0], 1.0, 0.0);

    // Pegasus: head, forelegs and a wing, the other way up as on old charts
    let mut horse = vec![
        oval([0.25, 0.0], [0.52, 0.27], 4.0),
        rod([-0.12, 0.10], [-0.44, 0.52], [0.23, 0.12]),
        rod([-0.46, 0.56], [-0.78, 0.36], [0.115, 0.06]),
        rod([-0.40, 0.66], [-0.38, 0.80], [0.035, 0.008]),
        rod([-0.10, -0.10], [-0.52, -0.16], [0.11, 0.055]),
        rod([-0.52, -0.16], [-0.62, -0.48], [0.05, 0.035]),
        rod([0.02, -0.14], [-0.22, -0.46], [0.11, 0.055]),
        rod([-0.22, -0.46], [-0.06, -0.74], [0.05, 0.035]),
    ];
    for i in 0..6 {
        let a = f64::from(i);
        horse.push(rod([0.16 + 0.03 * a, 0.20], [0.16 + 0.17 * a, 1.02 - 0.09 * a], [0.07, 0.035]));
    }
    add(Some((union(horse, 0.03), [-1.0, -0.95, 1.3, 1.25])), &[&[[-0.28, 0.70], [-0.12, 0.48], [0.0, 0.22]], &[[-0.66, 0.50], [-0.62, 0.52], [-0.59, 0.49]]], &[[-0.76, 0.40], [0.0, 0.05], [0.74, 0.02], [0.20, 0.95], [-0.40, 0.50]], [-27.5, 11.2], 3.5, 8.0);

    // Aquarius pouring from an urn
    let pourer = person(&Pose([[0.0, 1.0], [0.02, 0.60], [0.10, 0.12], [-0.42, 0.46], [-0.66, 0.66], [0.40, 0.42], [0.10, 0.34], [-0.26, -0.12], [-0.22, -0.66], [0.42, -0.24], [0.74, -0.58]]));
    let urn = union(vec![oval([-0.84, 0.62], [0.20, 0.13], -28.0), rod([-0.98, 0.54], [-1.08, 0.46], [0.07, 0.10])], 0.03);
    add(
        Some((Box::new(move |p| pourer(p).min(urn(p))), [-1.3, -0.95, 1.05, 1.3])),
        &[&[[-1.10, 0.42], [-1.22, 0.10], [-1.06, -0.24], [-1.22, -0.60], [-1.0, -0.95]], &[[-1.02, 0.42], [-1.10, 0.10], [-0.94, -0.22], [-1.08, -0.56], [-0.84, -0.92]], &[[0.12, 0.70], [0.42, 0.10], [0.30, -0.40]]],
        &[[-0.18, 0.68], [0.20, 0.66], [-0.84, 0.62], [0.10, 0.12], [-1.05, -0.24]],
        [-33.0, 0.6],
        3.6,
        -6.0,
    );

    // Triangulum and the fly over the ram
    add(None, &[&[[-13.0, 10.5], [-10.0, 12.4]], &[[-10.0, 12.4], [-9.6, 10.2]], &[[-9.6, 10.2], [-13.0, 10.5]]], &[[-13.0, 10.5], [-10.0, 12.4], [-9.6, 10.2]], [0.0, 0.0], 1.0, 0.0);
    let fly = union(vec![oval([0.0, 0.0], [0.34, 0.12], 0.0), oval([0.12, 0.26], [0.36, 0.12], 48.0), oval([0.12, -0.26], [0.36, 0.12], -48.0), oval([-0.36, 0.0], [0.10, 0.10], 0.0)], 0.02);
    add(Some((fly, [-0.6, -0.7, 0.6, 0.7])), &[], &[[-0.34, 0.0], [0.1, 0.0]], [-4.8, 10.6], 1.5, 30.0);

    // the ecliptic as a double band, the equator, and hour lines
    let wave = |x: f64| 1.4 + 2.6 * (x / 37.7 * 1.3 + 0.3).sin();
    for off in [-0.16, 0.16] {
        c.lines.push((0..=150).map(|i| { let x = -37.6 + 75.2 * f64::from(i) / 150.0; v2(x, wave(x) + off) * k }).collect());
    }
    for i in 0..150 {
        let x = -37.4 + 0.5 * f64::from(i);
        c.lines.push(vec![v2(x, wave(x) - 0.16) * k, v2(x, wave(x) + 0.16) * k]);
    }
    c.lines.push((0..=150).map(|i| { let x = -37.6 + 75.2 * f64::from(i) / 150.0; v2(x, -5.2 + 0.35 * (x * 0.06).cos()) * k }).collect());

    // field stars, thicker along the Milky Way
    let mut h: u32 = 1913;
    let mut roll = || {
        h ^= h << 13;
        h ^= h >> 17;
        h ^= h << 5;
        f64::from(h) / f64::from(u32::MAX)
    };
    let half = v2(long, arc) * 0.5;
    while c.stars.len() < 2500 {
        let p = v2(roll() * 2.0 - 1.0, roll() * 2.0 - 1.0) * half;
        let milky = (-((p.x / k - 14.0 - 0.55 * p.y / k) / 5.0).powi(2)).exp();
        if roll() < 0.42 + 0.58 * milky {
            c.stars.push((p, 0.018 + 0.040 * roll().powi(5)));
        }
    }
    let inside = |p: &DVec2| p.x.abs() <= half.x && p.y.abs() <= half.y;
    c.lines.iter_mut().for_each(|l| l.retain(inside));
    c.lines.retain(|l| l.len() > 1);
    c.stars.retain(|s| inside(&s.0));
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_is_one_line() {
        let l = contour(&|p| p.length() - 1.0, v2(-1.5, -1.5), v2(1.5, 1.5), 0.05);
        assert_eq!(l.len(), 1);
        assert!(l[0].iter().all(|p| (p.length() - 1.0).abs() < 0.01));
        assert!(l[0][0].distance(l[0][l[0].len() - 1]) < 1e-9);
    }

    #[test]
    fn the_sky_has_its_stars() {
        // about 2,500 (Metropolitan Transportation Authority)
        let c = winter_sky(75.4, 48.0);
        assert!((c.stars.len() as f64 / 2500.0 - 1.0).abs() < 0.02, "{}", c.stars.len());
        assert!(c.lines.len() > 150);
        assert_eq!(c.lines, winter_sky(75.4, 48.0).lines);
    }
}
