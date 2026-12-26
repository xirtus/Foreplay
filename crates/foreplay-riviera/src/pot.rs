// SPDX-License-Identifier: MPL-2.0
//! Clay pots as a village potter throws them: walls with the lines of the fingers in them, a rim
//! that is never quite round, relief pressed on by hand, earth with crumbs in it. Metres; the foot
//! stands at height 0.

use crate::sculpt::{grid, smooth, v3};
use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::TAU;

/// What the potter made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pot {
    /// A flowerpot with a collar, 24 cm high.
    Flower,
    /// A round-bellied herb pot with a rope band, 20 cm.
    Belly,
    /// A lemon tree's pot with garlands and a heavy rim, 50 cm.
    Garland,
    /// A tall oil jar with three ears, 78 cm.
    Jar,
    /// A trough for a window sill, 1 m long, its back at z = 0.
    Trough,
}

impl Pot {
    pub const ALL: [Pot; 5] = [Pot::Flower, Pot::Belly, Pot::Garland, Pot::Jar, Pot::Trough];
    pub const NAMES: [&str; 5] = ["flower", "belly", "garland", "jar", "trough"];
}

/// How fine: rows along the wall and sides round it.
#[derive(Clone, Copy, Debug)]
struct Fine {
    rows: usize,
    sides: usize,
    /// Relief is modelled, not left out.
    relief: bool,
}

/// The outside from the foot up to the lip, then down the inside to the earth: (radius, height).
fn line(pot: Pot) -> (&'static [[f64; 2]], usize) {
    match pot {
        // the number says where the lip is
        Pot::Flower => (&[[0.086, 0.000], [0.094, 0.004], [0.100, 0.014], [0.108, 0.060], [0.121, 0.120], [0.133, 0.176], [0.135, 0.181], [0.1455, 0.184], [0.1475, 0.189], [0.1505, 0.226], [0.1500, 0.236], [0.1455, 0.2405], [0.1395, 0.2370], [0.1350, 0.2240], [0.1310, 0.2020]], 11),
        Pot::Belly => (&[[0.070, 0.000], [0.078, 0.004], [0.079, 0.012], [0.074, 0.018], [0.088, 0.036], [0.112, 0.066], [0.127, 0.102], [0.124, 0.136], [0.111, 0.162], [0.106, 0.174], [0.112, 0.184], [0.128, 0.192], [0.131, 0.198], [0.126, 0.203], [0.114, 0.198], [0.103, 0.186], [0.100, 0.172]], 13),
        Pot::Garland => (&[[0.186, 0.000], [0.202, 0.006], [0.206, 0.020], [0.200, 0.034], [0.188, 0.044], [0.194, 0.056], [0.216, 0.120], [0.240, 0.220], [0.259, 0.320], [0.268, 0.392], [0.266, 0.412], [0.278, 0.418], [0.284, 0.428], [0.278, 0.438], [0.284, 0.446], [0.304, 0.456], [0.315, 0.472], [0.314, 0.490], [0.302, 0.501], [0.286, 0.498], [0.274, 0.484], [0.266, 0.462], [0.262, 0.440]], 18),
        Pot::Jar => (&[[0.118, 0.000], [0.130, 0.006], [0.134, 0.022], [0.128, 0.034], [0.140, 0.070], [0.182, 0.190], [0.224, 0.330], [0.244, 0.460], [0.232, 0.570], [0.194, 0.655], [0.156, 0.704], [0.142, 0.730], [0.146, 0.745], [0.166, 0.756], [0.172, 0.768], [0.166, 0.780], [0.150, 0.779], [0.134, 0.764], [0.128, 0.735], [0.140, 0.700], [0.170, 0.650]], 15),
        Pot::Trough => (&[], 0),
    }
}

/// Points at even steps along a line, rounded where it turns.
fn along(p: &[[f64; 2]], n: usize) -> Vec<[f64; 2]> {
    let g = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
    let at = |i: isize, t: f64| -> [f64; 2] {
        let (a, b, c, d) = (g(i - 1), g(i), g(i + 1), g(i + 2));
        // eased a little less than a full spline, so that ridges stay ridges
        std::array::from_fn(|k| {
            let (m0, m1) = ((c[k] - a[k]) * 0.32, (d[k] - b[k]) * 0.32);
            let (t2, t3) = (t * t, t * t * t);
            b[k] * (2.0 * t3 - 3.0 * t2 + 1.0) + m0 * (t3 - 2.0 * t2 + t) + c[k] * (3.0 * t2 - 2.0 * t3) + m1 * (t3 - t2)
        })
    };
    let dense: Vec<[f64; 2]> = (0..p.len() as isize - 1).flat_map(|i| (0..12).map(move |k| (i, f64::from(k) / 12.0))).map(|(i, t)| at(i, t)).chain([p[p.len() - 1]]).collect();
    // short ridges get their share of rows too
    let long: Vec<f64> = dense.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) + 0.0011).collect();
    let all: f64 = long.iter().sum();
    let (mut i, mut gone) = (0, 0.0);
    (0..=n)
        .map(|k| {
            let want = all * k as f64 / n as f64;
            while i + 1 < long.len() && gone + long[i] < want {
                gone += long[i];
                i += 1;
            }
            let t = ((want - gone) / long[i]).clamp(0.0, 1.0);
            [dense[i][0] + (dense[i + 1][0] - dense[i][0]) * t, dense[i][1] + (dense[i + 1][1] - dense[i][1]) * t]
        })
        .collect()
}

fn bump(x: f64, w: f64) -> f64 {
    let t = (1.0 - (x / w).powi(2)).max(0.0);
    t * t
}

/// A rope laid round at height `y`: how far it stands out.
fn rope(a: f64, h: f64, y: f64, thick: f64, turns: f64) -> f64 {
    thick * bump(h - y, thick * 1.15).sqrt() * (0.62 + 0.38 * (a * turns + (h - y) * 260.0).cos())
}

/// Relief on the outside at angle `a` and height `h`.
fn relief(pot: Pot, a: f64, h: f64) -> f64 {
    match pot {
        Pot::Belly => rope(a, h, 0.150, 0.0055, 34.0),
        Pot::Garland => {
            // six garlands of leaves between knobs, a rope under the rim
            let k = (a / TAU * 6.0).rem_euclid(1.0) - 0.5;
            let hang = 0.300 + 0.300 * k * k;
            let fat = 0.010 + 0.013 * (1.0 - (2.0 * k).powi(2));
            let leaf = 0.60 + 0.40 * ((k * 74.0).sin() * ((h - hang) * 210.0 + k * 20.0).cos());
            let swag = 0.0125 * bump(h - hang, fat * 1.5).sqrt() * leaf;
            let from_knob = ((0.5 - k.abs()) * TAU / 6.0 * 0.262).hypot(h - 0.378);
            let knob = 0.0150 * bump(from_knob, 0.027).sqrt() * (0.80 + 0.20 * (((h - 0.378).atan2(0.5 - k.abs())) * 5.0).cos());
            let tail = 0.0065 * bump((0.5 - k.abs()) * TAU / 6.0 * 0.25 - 0.006 * (h * 90.0).sin(), 0.011) * smooth(0.235, 0.262, h) * smooth(0.366, 0.340, h);
            swag.max(knob).max(tail) + rope(a, h, 0.402, 0.0060, 58.0)
        }
        Pot::Jar => rope(a, h, 0.600, 0.0075, 44.0) + 0.0045 * bump(h - 0.330 - 0.013 * (a * 13.0).sin(), 0.007) + 0.0035 * (bump(h - 0.305, 0.0055) + bump(h - 0.357, 0.0055)),
        _ => 0.0,
    }
}

/// Crumbly earth as a round lid of radius `r` at height `y`.
fn earth(r: f64, y: f64, fine: Fine, seed: u64) -> PieceMesh {
    let n = (fine.sides / 2).max(6);
    let rows = if fine.relief { 7 } else { 2 };
    let own = (seed % 97) as f64;
    let p: Vec<Vec<DVec3>> = (0..=rows)
        .map(|i| {
            let k = 1.0 - i as f64 / rows as f64;
            (0..n)
                .map(|j| {
                    let a = TAU * j as f64 / n as f64;
                    let crumb = if fine.relief { ((a * 7.0 + own + k * 9.0).sin() * (k * 31.0 + a * 3.0).cos() + (a * 13.0 + k * 23.0).sin() * 0.6) * 0.035 * k * (1.0 - k * 0.5) } else { 0.0 };
                    v3(a.cos() * r * k, y + r * (0.10 * (1.0 - k * k) + crumb), -a.sin() * r * k)
                })
                .collect()
        })
        .collect();
    grid(&p, true)
}

fn thrown(pot: Pot, fine: Fine, seed: u64) -> (PieceMesh, PieceMesh) {
    let mut r = Rng::new(seed ^ 0x90_77E4);
    let mut own = || r.span(0.0, TAU);
    let (p0, p1, p2, p3) = (own(), own(), own(), own());
    let (shape, lip) = line(pot);
    let top = shape[lip][1];
    let rows = along(shape, fine.rows);
    let lip_row = (0..rows.len()).max_by(|a, b| rows[*a][1].total_cmp(&rows[*b][1])).unwrap_or(0);
    let skin: Vec<Vec<DVec3>> = rows
        .iter()
        .enumerate()
        .map(|(i, &[r, h])| {
            let up = h / top;
            (0..fine.sides)
                .map(|j| {
                    let a = TAU * j as f64 / fine.sides as f64;
                    // out of round, more so towards the rim, and a rim that dips
                    let mut q = r * (1.0 + up * (0.010 * (a * 2.0 + p0).cos() + 0.005 * (a * 3.0 + p1).cos()));
                    let y = h + top * 0.010 * up * up * (a + p2).cos() + 0.0014 * up * (a * 5.0 + p3).sin();
                    if fine.relief {
                        // the fingers' spiral
                        q += 0.0007 * ((h * 620.0) + a).sin();
                        if i <= lip_row {
                            q += relief(pot, a, h);
                        }
                    }
                    v3(a.cos() * q, y, -a.sin() * q)
                })
                .collect()
        })
        .collect();
    let mut clay = grid(&skin, true);
    if pot == Pot::Jar && fine.sides > 10 {
        // three ears from the neck to the shoulder
        for k in 0..3 {
            let a = p0 + TAU * f64::from(k) / 3.0;
            let (o, s) = (v3(a.cos(), 0.0, -a.sin()), v3(a.sin(), 0.0, a.cos()));
            let path = [[0.148, 0.716], [0.186, 0.732], [0.222, 0.716], [0.238, 0.672], [0.230, 0.626], [0.212, 0.596]];
            let n = if fine.relief { 14 } else { 6 };
            let line = along(&path, n);
            let ear: Vec<Vec<DVec3>> = (0..=n)
                .map(|i| {
                    let (b, c) = (line[i.saturating_sub(1)], line[(i + 1).min(n)]);
                    let d = (o * (c[0] - b[0]) + DVec3::Y * (c[1] - b[1])).normalize();
                    let out = s.cross(d);
                    let wide = 0.019 + 0.010 * (2.0 * i as f64 / n as f64 - 1.0).powi(2);
                    let sides = if fine.relief { 12 } else { 6 };
                    (0..sides).map(|j| { let (y, x) = (TAU * j as f64 / sides as f64).sin_cos(); o * line[i][0] + DVec3::Y * line[i][1] + s * (x * wide) + out * (-y * (0.0095 - 0.0022 * (x * 6.0).cos().max(0.0))) }).collect()
                })
                .collect();
            join(&mut clay, grid(&ear, true));
        }
    }
    let [er, ey] = shape[shape.len() - 1];
    // an oil jar holds the dark, not earth
    let (er, ey) = if pot == Pot::Jar { (er * 1.04, ey - 0.02) } else { (er * 1.02, ey + 0.004) };
    (clay, earth(er, ey, fine, seed))
}

/// Both in one.
fn join(a: &mut PieceMesh, b: PieceMesh) {
    let first = a.vertices.len() as u32;
    a.vertices.extend(b.vertices);
    a.indices.extend(b.indices.iter().map(|i| i + first));
}

/// A trough pressed in a mould: bowed walls, a lip, a row of lozenges, three feet.
fn trough(fine: Fine, seed: u64) -> (PieceMesh, PieceMesh) {
    let own = (seed % 31) as f64;
    // half depth and height over the feet, outside then inside
    let shape = [[0.070, 0.016], [0.078, 0.019], [0.081, 0.030], [0.087, 0.090], [0.092, 0.138], [0.093, 0.144], [0.103, 0.147], [0.107, 0.152], [0.109, 0.172], [0.107, 0.181], [0.101, 0.185], [0.092, 0.182], [0.086, 0.168], [0.083, 0.150]];
    let rows = along(&shape, fine.rows);
    let lip = (0..rows.len()).max_by(|a, b| rows[*a][1].total_cmp(&rows[*b][1])).unwrap_or(0);
    // round the long sides and the short ones; both have points where the relief needs them
    let (far, near) = (fine.sides * 2, (fine.sides / 4).max(2));
    let round: Vec<(f64, f64)> = {
        let run = |a: [f64; 2], b: [f64; 2], n: usize| (0..n).map(move |k| { let t = k as f64 / n as f64; (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) });
        run([-1.0, 1.0], [1.0, 1.0], far).chain(run([1.0, 1.0], [1.0, -1.0], near)).chain(run([1.0, -1.0], [-1.0, -1.0], (far / 4).max(4))).chain(run([-1.0, -1.0], [-1.0, 1.0], near)).collect()
    };
    let skin: Vec<Vec<DVec3>> = rows
        .iter()
        .enumerate()
        .map(|(i, &[w, h])| {
            round
                .iter()
                .map(|&(u, v)| {
                    let long = 0.500 - (0.109 - w);
                    // corners rounded, the front a little bowed from the drying
                    let c = 0.022 * (u.abs().powi(24) * v.abs().powi(6));
                    let bow = 0.0035 * (1.0 - u * u) * h / 0.18 + 0.0010 * (u * 9.0 + own).sin();
                    let mut z = v * (w - c + bow);
                    let x = u * (long - c);
                    if fine.relief && i <= lip && v > 0.999 {
                        let k = (u * 7.0 * 0.5).rem_euclid(1.0) - 0.5;
                        let d = (k * 0.99 / 7.0 * 2.0 / 0.050).abs() + ((h - 0.086) / 0.036).abs();
                        z += 0.0055 * smooth(1.0, 0.72, d) - 0.0030 * smooth(0.62, 0.40, d);
                    }
                    v3(x, h + 0.0016 * (u * 4.0 + own).sin() * h / 0.18, 0.111 + z)
                })
                .collect()
        })
        .collect();
    let mut clay = grid(&skin, true);
    if fine.relief {
        for x in [-0.40, 0.012, 0.41] {
            let foot: Vec<Vec<DVec3>> = [(1.0, 0.0), (1.05, 0.004), (0.96, 0.024)].iter().map(|&(k, y)| (0..12).map(|j| { let a = TAU * f64::from(j) / 12.0; v3(x + 0.030 * k * a.cos(), y, 0.111 - 0.062 * k * a.sin()) }).collect()).collect();
            join(&mut clay, grid(&foot, true));
        }
    }
    let n = if fine.relief { 26 } else { 3 };
    let bed: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let u = 2.0 * f64::from(i) / f64::from(n) - 1.0;
            (0..=6).map(|j| { let v = f64::from(j) / 3.0 - 1.0; v3(u * 0.476, 0.153 + 0.007 * (1.0 - v * v) + if fine.relief { 0.004 * (u * 41.0 + v * 5.0).sin() * (v * 4.0 + u * 17.0).cos() } else { 0.0 }, 0.111 + v * 0.084) }).collect()
        })
        .collect();
    (clay, grid(&bed, false))
}

/// The pot and what is in it. `step` 0 is for the hand, 1 for across a room, 2 for across a square.
#[must_use]
pub fn made(what: Pot, step: usize, seed: u64) -> (PieceMesh, PieceMesh) {
    let big = matches!(what, Pot::Garland | Pot::Jar);
    let fine = match step {
        0 if what == Pot::Garland => Fine { rows: 92, sides: 192, relief: true },
        0 if big => Fine { rows: 84, sides: 120, relief: true },
        0 if what == Pot::Belly => Fine { rows: 48, sides: 96, relief: true },
        0 if what == Pot::Trough => Fine { rows: 60, sides: 84, relief: true },
        0 => Fine { rows: 42, sides: 48, relief: true },
        1 => Fine { rows: if big { 20 } else { 13 }, sides: if big { 24 } else { 16 }, relief: false },
        _ => Fine { rows: 6, sides: 9, relief: false },
    };
    if what == Pot::Trough { trough(fine, seed) } else { thrown(what, fine, seed) }
}

/// How much of the sky a point of a pot sees: less inside, under the rim and at the foot.
#[must_use]
pub fn open(what: Pot, at: [f32; 3], normal: [f32; 3]) -> f32 {
    let high = match what { Pot::Flower => 0.24, Pot::Belly => 0.20, Pot::Garland => 0.50, Pot::Jar => 0.78, Pot::Trough => 0.185 };
    let z = if what == Pot::Trough { at[2] - 0.111 } else { at[2] };
    let inward = if what == Pot::Trough { -(z * normal[2]).signum() * normal[2].abs() } else { -(at[0] * normal[0] + z * normal[2]) / at[0].hypot(z).max(0.01) };
    let foot = 0.62 + 0.38 * (at[1] / (high * 0.35)).clamp(0.0, 1.0);
    let inside = 1.0 - 0.55 * inward.clamp(0.0, 1.0) * (1.0 - ((at[1] / high - 0.93) / 0.07).clamp(0.0, 1.0));
    foot * inside * (0.86 + 0.14 * normal[1].clamp(-1.0, 1.0))
}

#[must_use]
pub fn pot(what: Pot, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let (clay, earth) = made(what, 0, seed);
    m.once(clay, Stuff::Terracotta);
    m.once(earth, Stuff::Dark);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pots_are_whole_at_every_step() {
        for what in Pot::ALL {
            for step in 0..3 {
                for m in [made(what, step, 3).0, made(what, step, 3).1] {
                    assert!(m.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite()) && (DVec3::from(v.normal.map(f64::from)).length() - 1.0).abs() < 0.02 && v.pos[1] > -0.004), "{what:?} {step}");
                    for v in &m.vertices {
                        let o = open(what, v.pos, v.normal);
                        assert!((0.2..=1.0).contains(&o), "{what:?} {o}");
                    }
                }
                println!("{what:?} {step}: {} triangles", made(what, step, 3).0.indices.len() / 3);
            }
        }
    }
}
