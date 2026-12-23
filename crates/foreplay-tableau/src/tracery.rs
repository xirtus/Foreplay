// SPDX-License-Identifier: MPL-2.0
//! Tracery: wheels of bars to fill a round, no two alike, and the medallions of the panels
//! without a picture. The lower ones carry the signs of the Passion.

use crate::cast::stuff;
use crate::frame::{GOLD, Opening, PALE, border, dye, ground, leaf, lift};
use crate::props::{ball, beam, tube, with};
use crate::stage::Thing;
use crate::stations::rack;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::TAU;

const SIDES: [f32; 2] = [1.0, -1.0];

fn on(a: f32) -> Vec2 {
    vec2(a.cos(), a.sin())
}

pub(crate) fn ring(c: Vec2, r: f32) -> Vec<Vec2> {
    arc(c, r, 0.0, TAU, 56)
}

fn arc(c: Vec2, r: f32, a: f32, b: f32, n: usize) -> Vec<Vec2> {
    (0..=n).map(|i| c + r * on(a + (b - a) * i as f32 / n as f32)).collect()
}

/// A round with `n` lobes; `sharp` draws the lobes out into points.
fn lobes(c: Vec2, r: f32, n: usize, deep: f32, sharp: bool, turn: f32) -> Vec<Vec2> {
    (0..=n * 24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let f = (t - t.floor()) - 0.5;
            let k = if sharp { 1.0 - 2.0 * f.abs() } else { (1.0 - 4.0 * f * f).max(0.0).sqrt() };
            c + r * (1.0 - deep + deep * k) * on(turn + t / n as f32 * TAU)
        })
        .collect()
}

/// What fills a round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Fill {
    /// Rounds side by side.
    Foils(usize),
    /// Fish bladders, chasing one another.
    Flames(usize),
    /// A star of so many points, each line passing over that many.
    Star(usize, usize),
    /// Pointed petals.
    Petals(usize),
    /// A wheel of little columns with arches between.
    Wheel(usize),
    /// A square laid over a square, with leaves.
    Squares,
    /// Petals of circles through one another.
    Woven(usize),
}

/// The bars of a round of radius `r`; the outer ring is not among them.
pub(crate) fn wheel(c: Vec2, r: f32, fill: Fill) -> Thing {
    let mut out = Thing { both: true, ..Thing::default() };
    let w = (r * 0.055).max(0.0042);
    let mut bar = |p: &[Vec2], k: f32, z: f32, hue: Vec3| {
        let o = std::mem::take(&mut out);
        out = with(o, dye(tube(&lift(p, z), |_| w * k, 8), hue));
    };
    let mut leaves = Vec::new();
    match fill {
        Fill::Foils(n) => {
            let q = (TAU * 0.5 / n as f32).sin();
            let s = r * 0.94 * q / (1.0 + q);
            for i in 0..n {
                let d = on((i as f32 + 0.5) / n as f32 * TAU + TAU / 4.0);
                bar(&ring(c + d * (r * 0.94 - s), s), 1.0, 0.0, GOLD);
                bar(&lobes(c + d * (r * 0.94 - s), s * 0.62, 3, 0.45, false, d.y.atan2(d.x)), 0.6, 0.002, PALE);
            }
            leaves.push((c, r * 0.16));
        }
        Fill::Flames(n) => {
            let half = TAU * 0.5 / n as f32;
            for i in 0..n {
                let a = 2.0 * half * i as f32 + TAU / 4.0;
                // half a round from the middle to the rim
                bar(&arc(c + on(a) * r * 0.49, r * 0.49, a + TAU * 0.5, a + TAU, 30), 1.25, 0.0, PALE);
                let (far, wide) = (0.63f32, (0.63 * half.sin() * 0.76).min(0.29));
                let d = on(a + half - far.acos());
                bar(&ring(c + d * r * far, r * wide), 0.9, 0.0, GOLD);
                bar(&lobes(c + d * r * far, r * wide * 0.74, 3, 0.42, false, d.y.atan2(d.x)), 0.7, 0.002, PALE);
            }
            leaves.push((c, r * 0.10));
        }
        Fill::Star(n, over) => {
            for i in 0..n {
                let p = |k: usize| c + r * 0.97 * on((k % n) as f32 / n as f32 * TAU + TAU / 4.0);
                bar(&[p(i), p(i + over)], 1.0, 0.003 * (i % 2) as f32, if i % 2 == 0 { PALE } else { GOLD });
            }
            bar(&ring(c, r * (TAU * 0.5 * over as f32 / n as f32).cos() * 0.88), 0.7, 0.0, GOLD);
            for i in 0..n {
                leaves.push((c + r * 0.80 * on((i as f32 + 0.5) / n as f32 * TAU + TAU / 4.0), r * 0.09));
            }
            leaves.push((c, r * 0.17));
        }
        Fill::Petals(n) => {
            for i in 0..n {
                let a = i as f32 / n as f32 * TAU + TAU / 4.0;
                for s in SIDES {
                    let line: Vec<Vec2> = (0..=24)
                        .map(|k| {
                            let t = k as f32 / 24.0;
                            c + on(a) * r * (0.18 + 0.78 * t) + on(a + TAU / 4.0) * s * r * 0.92 / n as f32 * 1.55 * (t * TAU * 0.5).sin().max(0.0).powf(0.8)
                        })
                        .collect();
                    bar(&line, 1.0, 0.0, if i % 2 == 0 { PALE } else { GOLD });
                }
                bar(&[c + on(a) * r * 0.30, c + on(a) * r * 0.80], 0.5, 0.0, GOLD);
                leaves.push((c + r * 0.84 * on(a + TAU * 0.5 / n as f32), r * 0.085));
            }
            bar(&ring(c, r * 0.17), 1.1, 0.004, PALE);
        }
        Fill::Wheel(n) => {
            for i in 0..n {
                let a = i as f32 / n as f32 * TAU + TAU / 4.0;
                bar(&[c + on(a) * r * 0.26, c + on(a) * r * 0.74], 1.0, 0.0, PALE);
                let b = a + TAU * 0.5 / n as f32;
                let s = r * 0.74 * (TAU * 0.5 / n as f32).sin();
                bar(&arc(c + on(b) * r * 0.74 * (TAU * 0.5 / n as f32).cos(), s, b - TAU / 4.0, b + TAU / 4.0, 16), 1.0, 0.003, GOLD);
            }
            bar(&ring(c, r * 0.26), 1.2, 0.003, GOLD);
            bar(&lobes(c, r * 0.20, 4, 0.40, false, 0.0), 0.6, 0.003, PALE);
        }
        Fill::Squares => {
            for k in 0..2 {
                let p: Vec<Vec2> = (0..=4).map(|i| c + r * 0.95 * on(i as f32 * TAU / 4.0 + k as f32 * TAU / 8.0)).collect();
                bar(&p, 1.1, 0.003 * k as f32, [PALE, GOLD][k]);
            }
            bar(&lobes(c, r * 0.58, 4, 0.36, false, TAU / 8.0), 1.0, 0.002, PALE);
            for i in 0..8 {
                leaves.push((c + r * 0.80 * on((i as f32 + 0.5) * TAU / 8.0), r * 0.08));
            }
            leaves.push((c, r * 0.18));
        }
        Fill::Woven(n) => {
            for i in 0..n {
                let d = on(i as f32 / n as f32 * TAU + TAU / 4.0);
                bar(&ring(c + d * r * 0.47, r * 0.48), 0.9, 0.003 * (i % 2) as f32, if i % 2 == 0 { GOLD } else { PALE });
            }
            leaves.push((c, r * 0.12));
        }
    }
    for (p, s) in leaves {
        for d in [vec2(0.0, 0.6), vec2(0.0, -0.6), vec2(0.6, 0.0), vec2(-0.6, 0.0)] {
            out = with(out, leaf(p + d * s * 0.3, d, s * 0.75, 0.008));
        }
    }
    out
}

/// The signs of the Passion, drawn about the origin within a radius of 1.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Sign {
    Chalice,
    Scourge,
    Thorns,
    Dice,
    Hammer,
    Nails,
    Ladder,
    Banner,
}

fn put(t: Thing, hue: Vec3) -> Thing {
    let tint = if t.tint.is_empty() { vec![hue; t.at.len()] } else { t.tint.iter().map(|c| *c * hue).collect() };
    Thing { tint, ..t }
}

fn carve(sign: Sign) -> Vec<(Thing, u16)> {
    let p = |x: f32, y: f32| vec3(x, y, 0.0);
    let line = |a: &[Vec3], r: f32| tube(a, move |_| r, 10);
    let white = vec3(1.0, 1.0, 0.95);
    match sign {
        Sign::Chalice => {
            let shape = [(-0.72, 0.36), (-0.66, 0.34), (-0.60, 0.12), (-0.34, 0.07), (-0.26, 0.15), (-0.18, 0.07), (-0.04, 0.10), (0.04, 0.27), (0.20, 0.36), (0.42, 0.40), (0.44, 0.42)];
            let path: Vec<Vec3> = shape.iter().map(|s| p(0.0, s.0)).collect();
            let n = shape.len() - 1;
            let cup = tube(
                &path,
                |t| {
                    let f = t * n as f32;
                    let i = (f as usize).min(n - 1);
                    shape[i].1 + (shape[i + 1].1 - shape[i].1) * (f - i as f32)
                },
                40,
            );
            // the host over it, in rays
            let host = with(ball(p(0.0, 0.68), vec3(0.19, 0.19, 0.03)), with(line(&[p(0.0, 0.58), p(0.0, 0.78)], 0.018), line(&[p(-0.08, 0.70), p(0.08, 0.70)], 0.018)));
            vec![(put(cup, GOLD), rack::HALO), (put(host, white), rack::WHITE)]
        }
        Sign::Scourge => {
            let mut stone = crate::props::column(p(0.0, -0.86), 1.70, 0.19);
            stone.tint.iter_mut().for_each(|c| *c *= 1.15);
            let mut whip = Thing { both: true, ..Thing::default() };
            for s in SIDES {
                whip = with(whip, line(&[vec3(-0.62 * s, -0.66, 0.24 + 0.02 * s), vec3(0.10 * s, 0.14, 0.24 + 0.02 * s)], 0.040));
                for k in 0..3 {
                    let f = k as f32 - 1.0;
                    let t: Vec<Vec3> = (0..=20)
                        .map(|i| {
                            let t = i as f32 / 20.0;
                            vec3((0.10 + 0.55 * t + 0.10 * f * t) * s, 0.14 + 0.62 * t - 0.75 * t * t - 0.20 * f * t + 0.05 * (t * 11.0 + f).sin(), 0.26 + 0.02 * s)
                        })
                        .collect();
                    whip = with(whip, tube(&t, |_| 0.020, 7));
                    whip = with(whip, ball(t[20], Vec3::splat(0.042)));
                }
            }
            vec![(stone, rack::WHITE), (put(whip, GOLD), rack::HALO)]
        }
        Sign::Thorns => {
            let mut t = Thing { both: true, ..Thing::default() };
            for s in 0..4 {
                let path: Vec<Vec3> = (0..=90)
                    .map(|i| {
                        let a = i as f32 / 90.0 * TAU;
                        let b = a * 7.0 + s as f32 * TAU / 4.0;
                        (on(a) * (0.60 + 0.085 * b.cos())).extend(0.085 * b.sin())
                    })
                    .collect();
                t = with(t, tube(&path, |_| 0.034, 8));
            }
            for i in 0..26 {
                let a = i as f32 / 26.0 * TAU + 0.1;
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                let d = on(a + 0.75 * s) * s;
                let q = on(a) * (0.60 + 0.08 * s);
                t = with(t, tube(&[q.extend(0.05), (q + d * 0.12).extend(0.09), (q + d * 0.25).extend(0.10)], |t| 0.030 * (1.0 - t) + 0.003, 7));
            }
            let blood = with(line(&[p(-0.12, 0.0), p(0.12, 0.0)], 0.045), line(&[p(0.0, 0.12), p(0.0, -0.18)], 0.045));
            vec![(put(t, vec3(0.95, 0.80, 0.35)), rack::LEAF), (put(blood, GOLD), rack::HALO)]
        }
        Sign::Dice => {
            let mut all = Thing::default();
            let mut pips = Thing::default();
            for (k, (at, turn)) in [(p(-0.34, -0.26), 0.25f32), (p(0.36, -0.20), -0.32), (p(0.02, 0.38), 0.10)].into_iter().enumerate() {
                let q = Quat::from_rotation_z(turn) * Quat::from_rotation_x(0.45) * Quat::from_rotation_y(0.55 - 0.35 * k as f32);
                let mut b = beam(at, Vec3::splat(0.48), q, k as i32);
                b.tint = vec![white; b.at.len()];
                all = with(all, b);
                let faces = [(Vec3::Z, Vec3::X, Vec3::Y, [5, 6, 3][k]), (Vec3::Y, Vec3::X, Vec3::Z, [2, 3, 1][k]), (Vec3::NEG_X, Vec3::Z, Vec3::Y, [4, 2, 6][k]), (Vec3::X, Vec3::Z, Vec3::Y, [3, 1, 2][k])];
                for (n, u, v, eyes) in faces {
                    let spots: &[(f32, f32)] = match eyes {
                        1 => &[(0.0, 0.0)],
                        2 => &[(-1.0, -1.0), (1.0, 1.0)],
                        3 => &[(-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)],
                        4 => &[(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)],
                        5 => &[(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (0.0, 0.0)],
                        _ => &[(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0)],
                    };
                    for (a, b) in spots {
                        pips = with(pips, ball(at + q * (n * 0.236 + (u * *a + v * *b) * 0.125), Vec3::splat(0.036)));
                    }
                }
            }
            vec![(all, rack::WHITE), (put(pips, Vec3::splat(0.03)), rack::WHITE)]
        }
        Sign::Hammer => {
            let q = Quat::from_rotation_z(0.62);
            let at = |x: f32, y: f32, z: f32| q * vec3(x, y, z);
            let shaft = beam(at(0.0, -0.10, 0.0), vec3(0.11, 1.45, 0.10), q, 3);
            let mut head = beam(at(0.0, 0.60, 0.02), vec3(0.58, 0.24, 0.22), q, 4);
            head.tint = vec![Vec3::ONE; head.at.len()];
            // the pincers
            let f = Quat::from_rotation_z(-0.62);
            let mut grip = Thing { both: true, ..Thing::default() };
            for s in SIDES {
                let path = [vec3(0.20 * s, -0.84, 0.16), vec3(0.17 * s, -0.40, 0.16), vec3(0.03 * s, 0.24, 0.16), vec3(-0.13 * s, 0.42, 0.16), vec3(-0.17 * s, 0.60, 0.16), vec3(-0.02 * s, 0.76, 0.16)].map(|p| f * p);
                grip = with(grip, tube(&path, |_| 0.048, 10));
            }
            grip = with(grip, ball(f * vec3(0.0, 0.28, 0.19), Vec3::splat(0.075)));
            vec![(put(shaft, vec3(1.3, 1.3, 1.3)), rack::AMBER), (head, rack::STEEL), (put(grip, vec3(0.9, 0.9, 1.0)), rack::STEEL)]
        }
        Sign::Nails => {
            let mut t = Thing { both: true, ..Thing::default() };
            for (k, a) in [-0.42f32, 0.0, 0.42].into_iter().enumerate() {
                let q = Quat::from_rotation_z(a);
                let z = 0.05 * k as f32;
                let (foot, top) = (q * vec3(0.0, -0.10, 0.0) + p(-1.05 * a, -0.62), q * vec3(0.0, 1.10, 0.0) + p(-1.05 * a, -0.42));
                t = with(t, tube(&[foot + Vec3::Z * z, foot.lerp(top, 0.5) + Vec3::Z * z, top + Vec3::Z * z], |t| 0.012 + 0.062 * t, 4));
                t = with(t, ball(top + Vec3::Z * z, vec3(0.145, 0.085, 0.11)));
            }
            vec![(put(t, vec3(0.95, 0.95, 1.0)), rack::STEEL)]
        }
        Sign::Ladder => {
            let (lo, hi) = (p(0.0, -0.86), p(0.0, 0.86));
            let side = p(0.21, 0.0);
            let mut l = with(line(&[lo - side, hi - side], 0.045), line(&[lo + side, hi + side], 0.045));
            for i in 1..8 {
                let q = lo.lerp(hi, i as f32 / 8.0);
                l = with(l, line(&[q - side, q + side], 0.032));
            }
            let (a, b) = (vec3(-0.62, -0.66, 0.10), vec3(0.52, 0.66, 0.10));
            let d = (b - a).normalize();
            let lance = line(&[a, b], 0.028);
            let point = tube(&[b, b + d * 0.05, b + d * 0.24], |t| if t < 0.3 { 0.05 + 0.08 * t } else { 0.095 * (1.0 - t) + 0.004 }, 4);
            let (a, b) = (vec3(0.62, -0.66, 0.16), vec3(-0.52, 0.62, 0.16));
            let reed = line(&[a, b], 0.026);
            let mut sponge = ball(b + vec3(-0.04, 0.05, 0.0), vec3(0.16, 0.14, 0.12));
            sponge.tint = sponge.at.iter().map(|q| Vec3::splat(0.55 + 0.6 * crate::props::noise(*q * 34.0))).collect();
            vec![(put(l, GOLD), rack::HALO), (with(put(lance, vec3(0.8, 0.8, 0.8)), put(reed, vec3(0.8, 0.8, 0.8))), rack::AMBER), (put(point, Vec3::ONE), rack::STEEL), (sponge, rack::WHITE)]
        }
        Sign::Banner => {
            let staff = with(line(&[p(-0.30, -0.88), p(-0.30, 0.86)], 0.032), line(&[p(-0.42, 0.72), p(-0.18, 0.72)], 0.032));
            let cloth = |red: bool| {
                let (w, h) = (120usize, 90usize);
                let mut t = crate::props::sheet([w as u32, h as u32], |u, v| vec3(-0.27 + 1.02 * u, 0.58 - 0.66 * v - 0.10 * u + 0.05 * (u * 8.0).sin() * u, 0.09 * (u * 9.0 - v).sin() * u.sqrt()), |_| Vec3::ONE);
                t.tris = t
                    .tris
                    .chunks_exact(2)
                    .enumerate()
                    .filter(|(i, _)| {
                        let (u, v) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                        (((u - 0.40).abs() < 0.075) || ((v - 0.5).abs() < 0.11)) == red && u < 0.78 + 0.22 * (2.0 * v - 1.0).abs()
                    })
                    .flat_map(|(_, t)| t.to_vec())
                    .collect();
                t
            };
            vec![(put(staff, GOLD), rack::HALO), (cloth(false), rack::WHITE), (cloth(true), rack::RUBY)]
        }
    }
}

/// How a medallion's rim runs.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Rim {
    Round,
    /// So many lobes.
    Lobed(usize),
    /// So many points.
    Pointed(usize),
    /// Lobes and points by turns, as on the doors of the baptistery in Florence.
    Mixed,
}

impl Rim {
    fn line(self, c: Vec2, r: f32) -> Vec<Vec2> {
        match self {
            Self::Round => ring(c, r),
            Self::Lobed(n) => lobes(c, r * 1.08, n, 0.26, false, TAU / 4.0 - TAU * 0.5 / n as f32),
            Self::Pointed(n) => lobes(c, r * 1.16, n, 0.20, true, TAU / 4.0 - TAU * 0.5 / n as f32),
            Self::Mixed => (0..=192)
                .map(|i| {
                    let a = i as f32 / 192.0 * TAU + TAU / 4.0;
                    let q = on(a - TAU / 4.0);
                    let square = 0.80 / (q.x.abs() + q.y.abs());
                    let m = q.abs().max_element();
                    let n = q.abs().min_element();
                    // a round on each side of a square set on its corner
                    let k = std::f32::consts::FRAC_1_SQRT_2 * (m + n);
                    let (d, s) = (0.60, 0.46);
                    let half = d * k;
                    let lobe = half * half - d * d + s * s;
                    let lobe = if lobe > 0.0 { half + lobe.sqrt() } else { 0.0 };
                    c + r * 1.04 * square.max(lobe) * on(a)
                })
                .collect(),
        }
    }
}

fn within(line: &[Vec2], p: Vec2) -> bool {
    line.windows(2).filter(|w| (w[0].y > p.y) != (w[1].y > p.y) && p.x < w[0].x + (p.y - w[0].y) / (w[1].y - w[0].y) * (w[1].x - w[0].x)).count() % 2 == 1
}

/// How many medallions there are.
pub const MEDALLIONS: usize = 18;

/// A small panel with medallion number `k`: 0 to 3 and 8 to 11 are pure tracery, 4 to 7 and 12 to
/// 15 the signs of the Passion, 16 and 17 spare.
#[must_use]
pub fn medallion(o: &Opening, k: usize) -> Vec<Thing> {
    use rack::{AMBER, BLUE, GREEN, RUBY, TEAL, VIOLET};
    let (rim, fill, sign, heart, ground_, net) = match k {
        0 => (Rim::Round, Fill::Flames(3), None, RUBY, BLUE, 0.052),
        1 => (Rim::Lobed(8), Fill::Star(8, 3), None, GREEN, RUBY, 0.046),
        2 => (Rim::Round, Fill::Petals(6), None, VIOLET, BLUE, 0.060),
        3 => (Rim::Pointed(6), Fill::Foils(6), None, BLUE, RUBY, 0.050),
        4 => (Rim::Lobed(4), Fill::Foils(4), Some(Sign::Chalice), VIOLET, BLUE, 0.056),
        5 => (Rim::Round, Fill::Wheel(12), Some(Sign::Scourge), BLUE, RUBY, 0.048),
        6 => (Rim::Pointed(8), Fill::Wheel(8), Some(Sign::Thorns), RUBY, BLUE, 0.052),
        7 => (Rim::Mixed, Fill::Squares, Some(Sign::Dice), TEAL, VIOLET, 0.050),
        8 => (Rim::Mixed, Fill::Wheel(8), None, RUBY, TEAL, 0.054),
        9 => (Rim::Round, Fill::Woven(8), None, BLUE, VIOLET, 0.046),
        10 => (Rim::Lobed(5), Fill::Flames(5), None, GREEN, BLUE, 0.052),
        11 => (Rim::Round, Fill::Squares, None, RUBY, GREEN, 0.050),
        12 => (Rim::Pointed(4), Fill::Foils(8), Some(Sign::Hammer), RUBY, GREEN, 0.050),
        13 => (Rim::Lobed(3), Fill::Foils(3), Some(Sign::Nails), BLUE, RUBY, 0.054),
        14 => (Rim::Round, Fill::Star(8, 2), Some(Sign::Ladder), VIOLET, BLUE, 0.048),
        15 => (Rim::Lobed(12), Fill::Petals(12), Some(Sign::Banner), BLUE, AMBER, 0.052),
        16 => (Rim::Lobed(6), Fill::Star(7, 2), None, RUBY, BLUE, 0.052),
        _ => (Rim::Round, Fill::Foils(5), None, TEAL, RUBY, 0.052),
    };
    let c = vec2(0.0, o.high * 0.5);
    let r = o.wide * 0.27;
    let edge = rim.line(c, r);
    let mut lines = Thing { both: true, ..Thing::default() };
    lines = with(lines, dye(tube(&lift(&edge, 0.0), |_| 0.013, 10), PALE));
    let inner: Vec<Vec2> = edge.iter().map(|p| c + (*p - c) * 0.91).collect();
    lines = with(lines, dye(tube(&lift(&inner, -0.004), |_| 0.0055, 8), GOLD));
    let own = |f: Fill, r: f32| wheel(c, r, f);
    let near = edge.iter().map(|p| p.distance(c)).fold(f32::MAX, f32::min);
    let mut out = Vec::new();
    if let Some(s) = sign {
        // the sign stands in a smaller round, the tracery runs behind it round the edge
        let small = near * 0.74;
        let mut t = own(fill, near * 0.90);
        let at = t.at.clone();
        t.tris.retain(|t| t.iter().all(|i| at[*i as usize].truncate().distance(c) > small));
        lines = with(lines, t);
        lines = with(lines, dye(tube(&lift(&ring(c, small), 0.004), |_| 0.0085, 9), PALE));
        for (t, piece) in carve(s) {
            let k = small * 0.94;
            let t = t.moved(|p| c.extend(0.05) + p * k * vec3(1.0, 1.0, 0.6), |n| n);
            out.push(Thing { piece, stuff: stuff::FRAME, both: true, ..t });
        }
        let g = if heart == BLUE { RUBY } else { BLUE };
        let g = if g == ground_ && heart != VIOLET { AMBER } else { g };
        let g = if s == Sign::Banner { GREEN } else { g };
        out.push(ground(o, g, -0.045, 0.034, &|p| p.distance(c) < small));
    } else {
        lines = with(lines, own(fill, near * 0.90));
    }
    // leaves at the turns of the rim, and in the corners a leaf of another kind each time
    let n = match rim {
        Rim::Round => 6 + 2 * (k % 2),
        Rim::Lobed(n) | Rim::Pointed(n) => n,
        Rim::Mixed => 8,
    };
    for i in 0..n {
        let turn = if matches!(rim, Rim::Lobed(_)) { 0.5 } else { 0.0 };
        let d = on((i as f32 + turn) / n as f32 * TAU + TAU / 4.0);
        let at = edge.iter().copied().max_by(|a, b| (*a - c).normalize().dot(d).total_cmp(&(*b - c).normalize().dot(d))).unwrap_or(c);
        lines = with(lines, leaf(at + d * 0.010, d, r * if n > 8 { 0.13 } else { 0.19 }, 0.01));
    }
    let (w, h) = (o.wide * 0.5 - 0.115, o.high * 0.5 - 0.115);
    for x in SIDES {
        for y in SIDES {
            let q = c + vec2(x * w, y * h);
            let d = (c - q).normalize();
            match k % 4 {
                0 => lines = with(lines, leaf(q, d, 0.075, 0.0)),
                1 => lines = with(lines, dye(tube(&lift(&lobes(q, 0.055, 4, 0.4, false, TAU / 8.0), 0.0), |_| 0.0065, 8), GOLD)),
                2 => {
                    for a in [-0.8f32, 0.0, 0.8] {
                        lines = with(lines, leaf(q, Vec2::from_angle(a).rotate(d), 0.050, 0.0));
                    }
                }
                _ => {
                    // a tendril
                    let line: Vec<Vec2> = (0..=30)
                        .map(|i| {
                            let t = i as f32 / 30.0;
                            q + 0.065 * (1.0 - 0.8 * t) * Vec2::from_angle(x * y * t * 7.5).rotate(-d)
                        })
                        .collect();
                    lines = with(lines, dye(tube(&lift(&line, 0.0), |t| 0.0085 - 0.004 * t, 8), GOLD));
                    lines = with(lines, leaf(line[0], d.perp() * x * y, 0.040, 0.004));
                }
            }
        }
    }
    out.push(Thing { piece: rack::FRAME, stuff: stuff::FRAME, ..lines });
    out.push(ground(o, heart, -0.05, net, &|p| within(&edge, p)));
    out.push(ground(o, ground_, -0.055, net, &|p| !within(&edge, p)));
    out.extend(border(o));
    out
}
