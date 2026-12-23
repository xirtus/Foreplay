// SPDX-License-Identifier: MPL-2.0
//! The carved Corinthian capitals of the Palace of Fine Arts
//! (`foreplay-polyamour::fair_palace_capital`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Two rows of eight acanthus leaves whose tips roll over, stalks between them that send a strong
//! scroll to each corner and two small ones to the middle of every side, a bound-reed ring at the
//! foot and a deeply hollowed abacus with cut corners. Drawn here after the photographs "Palace of
//! Fine Arts capital" and "Ellerhusen maidens 1915" (Wikimedia Commons); the proportions are read
//! off them against the shaft. The unit is the lower diameter of the column, foot at Y = 0.

use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, tube};
use crate::classical::*;
use crate::classical_column::ball;
use crate::fair_palace_ornament::{rose, scallop, tongue, turned_by};
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Height of the capital in lower diameters.
pub const HEIGHT: f64 = 7.0 / 6.0;
/// Radius of the shaft under it.
const NECK: f64 = 0.4325;
/// From the axis to a corner of the abacus; est. from the photograph.
const CORNER: f64 = 0.93;

/// Radius of the bell at a height.
fn bell(y: f64) -> f64 {
    let t = (y / 0.98).clamp(0.0, 1.0);
    NECK - 0.015 + 0.03 * t + 0.115 * t.powf(4.0)
}

/// An acanthus leaf `w` wide and `h` high on the bell, its middle at the angle 0 (+Z).
pub fn acanthus(w: f64, h: f64, foot: f64, roll: f64, fine: usize) -> PieceMesh {
    let (nu, nv) = [(4usize, 7usize), (12, 20), (26, 44)][fine.min(2)];
    let lobes = 5.0;
    let point = |u: f64, v: f64, back: f64| {
        // the middle line climbs the bell, then rolls over outwards
        let turn = 0.70;
        let e = u.abs();
        let v = (v + 0.05 * e * e).min(1.0);
        let r = h * roll;
        let (mut out, mut y, mut dir) = (
            0.030 + 0.045 * h * (PI * (v / turn).min(1.0)).sin().powi(2),
            h * (v / turn).min(1.0) - r * 0.2,
            FRAC_PI_2,
        );
        if v > turn {
            let a = (v - turn) / (1.0 - turn) * 3.6;
            out += r * (1.0 - a.cos());
            y += r * a.sin();
            dir = FRAC_PI_2 - a;
        }
        // outline: broad below the roll, drawn in at foot and tip, cut into lobes and teeth
        let body = (0.62 + 0.42 * (PI * (v * 0.95 + 0.08)).sin().max(0.0))
            * if v > 0.80 {
                (1.0 - ((v - 0.80) / 0.22).powi(2)).max(0.03).sqrt()
            } else {
                1.0
            };
        let phase = lobes * v - 0.20;
        let cut = (PI * phase).cos().abs().powi(4);
        let teeth = if fine > 0 {
            0.035 * (PI * phase * 3.0).sin().abs()
        } else {
            0.0
        };
        let half = w * 0.5 * body * (1.0 - 0.24 * cut - teeth);
        // carving: a stout rib, folds that run out into every lobe, eyes where the lobes part
        let rib = 0.024 * (-(u * 7.0).powi(2)).exp();
        let fold = 0.020 * e.powf(0.6) * (1.0 - 0.3 * e) * (TAU * (phase - 0.55 * e)).cos();
        let small = if fine > 1 {
            0.006 * e * (TAU * 3.0 * (phase - 0.55 * e)).cos()
        } else {
            0.0
        };
        // edges lift off the bell
        let lift = 0.055 * h * e * e;
        let k = (w / 0.34).clamp(0.4, 1.3);
        let n = (rib + fold + small + lift) * k - back;
        let (o, y) = (out + n * dir.sin(), foot + y - n * dir.cos());
        let rho = bell(y.min(0.98)) + o;
        let a = u * half / (rho * 0.96);
        v3(rho * a.sin(), y, rho * a.cos())
    };
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let v = i as f64 / nv as f64;
            let u = |j: usize| -1.0 + 2.0 * j as f64 / nu as f64;
            (0..=nu)
                .map(|j| point(u(j), v, 0.0))
                .chain((0..=nu).rev().map(|j| point(u(j), v, 0.022)))
                .collect()
        })
        .collect();
    skin(&rows, true)
}

/// A flat band rolled along `path` (in the plane that holds `side` as its normal), with raised
/// edges; its width runs from `w0` to `w1`.
pub(crate) fn tape(path: &[DVec3], side: DVec3, w0: f64, w1: f64, thick: f64) -> PieceMesh {
    let k = path.len();
    let rows: Vec<Vec<DVec3>> = (0..k)
        .map(|i| {
            let d = (path[(i + 1).min(k - 1)] - path[i.max(1) - 1]).normalize_or(DVec3::Y);
            let n = side.cross(d).normalize_or(DVec3::X) * thick;
            let w = (w0 + (w1 - w0) * i as f64 / (k - 1) as f64) * 0.5;
            [
                (1.0, 1.0),
                (1.0, 0.78),
                (0.35, 0.62),
                (0.35, 0.10),
                (0.9, 0.0),
                (0.35, -0.10),
                (0.35, -0.62),
                (1.0, -0.78),
                (1.0, -1.0),
                (-1.0, -1.0),
                (-1.0, 1.0),
            ]
            .map(|(a, b)| path[i] + n * a + side * w * b)
            .to_vec()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(
        &mut m,
        &lid(&rows[0], (path[0] - path[1]).normalize_or(DVec3::Y)),
    );
    join(
        &mut m,
        &lid(
            &rows[k - 1],
            (path[k - 1] - path[k - 2]).normalize_or(DVec3::Y),
        ),
    );
    m
}

/// Rises from `a` and rolls into a spiral about `eye`, first touching it at `r`; plane (x, Y).
fn scroll(a: DVec2, eye: DVec2, r: f64, turns: f64, x: DVec3, n: usize) -> Vec<DVec3> {
    let start = eye + v2(-r * 0.35, r * 0.94);
    let mut p: Vec<DVec2> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            // Bezier that arrives level at the top of the spiral
            let (c0, c1) = (
                a + v2(0.02, (start.y - a.y) * 0.75),
                start - v2((start.x - a.x) * 0.55, r * 0.05),
            );
            a * (1.0 - t).powi(3)
                + c0 * 3.0 * t * (1.0 - t).powi(2)
                + c1 * 3.0 * t * t * (1.0 - t)
                + start * t.powi(3)
        })
        .collect();
    let m = (n as f64 * turns * 1.6) as usize;
    let a0 = (start - eye).to_angle();
    p.extend((0..=m).map(|i| {
        let t = i as f64 / m as f64;
        eye + DVec2::from_angle(a0 - t * TAU * turns) * r * (1.0 - 0.80 * t)
    }));
    p.into_iter().map(|q| x * q.x + DVec3::Y * q.y).collect()
}

/// Abacus: four hollow sides with cut corners. Points are (out, up).
fn abacus(y0: f64, y1: f64, fine: usize) -> PieceMesh {
    let n = [3, 8, 18][fine.min(2)];
    let cut = 0.085;
    // plan with corners on the diagonals
    let ring = |grow: f64| -> Vec<DVec2> {
        let mut p = vec![];
        for s in 0..4 {
            let t = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(s));
            let c = CORNER * std::f64::consts::FRAC_1_SQRT_2;
            let (a, b) = (
                v2(-c + cut * 0.7, c + cut * 0.7),
                v2(c - cut * 0.7, c + cut * 0.7),
            );
            for i in 0..=n {
                let u = -1.0 + 2.0 * i as f64 / n as f64;
                let x = a.x + (b.x - a.x) * (u + 1.0) * 0.5;
                let hollow = 0.235 * (1.0 - u * u);
                let q = t * v3(x * (1.0 + grow / c), 0.0, a.y - hollow + grow);
                p.push(v2(q.x, -q.z));
            }
        }
        p
    };
    let h = y1 - y0;
    let mut rows = vec![];
    for (g, y) in [
        (-0.13, 0.0),
        (-0.13, 0.04),
        (-0.115, 0.22),
        (-0.075, 0.42),
        (-0.030, 0.54),
        (-0.030, 0.62),
        (-0.010, 0.64),
        (0.0, 0.72),
        (0.0, 0.90),
        (-0.012, 0.98),
        (-0.02, 1.0),
    ] {
        rows.push(
            ring(g)
                .into_iter()
                .map(|p| v3(p.x, y0 + h * y, p.y))
                .collect::<Vec<_>>(),
        );
    }
    let k = rows.len() - 1;
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[k], DVec3::Y));
    outward(m)
}

/// The whole capital. `consoles` puts a scallop on a small bracket in the middle of every side, as
/// on the colonnades; the rotunda has a figure there, which is a piece of its own.
pub fn capital(consoles: bool, fine: usize) -> PieceMesh {
    let sides = [20, 40, 72][fine.min(2)];
    // bell and lip
    let mut p: Vec<DVec2> = vec![v2(0.0, 0.0), v2(NECK - 0.02, 0.0)];
    p.extend((0..=10).map(|i| {
        let y = 0.06 + 0.92 * f64::from(i) / 10.0;
        v2(bell(y), y)
    }));
    p.extend([
        v2(0.565, 0.985),
        v2(0.565, 1.01),
        v2(0.50, 1.02),
        v2(0.0, 1.02),
    ]);
    let mut m = turned(&p, sides);
    // ring of reeds bound with ribbon
    let ring: Vec<DVec2> = round(NECK + 0.012, 0.0, 0.055);
    let mut all = vec![v2(NECK - 0.03, 0.0)];
    all.extend(ring);
    all.push(v2(NECK - 0.03, 0.055));
    join(&mut m, &turned(&all, sides));
    if fine > 0 {
        for i in 0..24 {
            let a = TAU * f64::from(i) / 24.0;
            let r = NECK + 0.010;
            for d in if fine > 1 {
                &[-0.020, 0.020][..]
            } else {
                &[0.0][..]
            } {
                join(
                    &mut m,
                    &ball(
                        v3((a + d).sin() * r, 0.0275, (a + d).cos() * r),
                        v3(0.008, 0.032, 0.008) + v3(0.026, 0.0, 0.026) * 0.6,
                        3 + fine,
                    ),
                );
            }
        }
    }
    let turn = |k: PieceMesh, a: f64| turned_by(k, DMat3::from_rotation_y(a), DVec3::ZERO);
    let (low, high) = (
        acanthus(0.42, 0.37, 0.05, 0.20, fine),
        acanthus(0.44, 0.70, 0.05, 0.125, fine),
    );
    for i in 0..8 {
        let a = FRAC_PI_4 * f64::from(i);
        join(&mut m, &turn(high.clone(), a));
        join(&mut m, &turn(low.clone(), a + FRAC_PI_4 * 0.5));
    }
    let n = [4, 9, 16][fine.min(2)];
    let mut quarter_ = PieceMesh::default();
    // corner scrolls: two bands side by side that lean on each other on the diagonal
    let diag = v3(FRAC_PI_4.sin(), 0.0, FRAC_PI_4.cos());
    let across = v3(diag.z, 0.0, -diag.x);
    for s in [-1.0, 1.0] {
        let path = scroll(v2(0.47, 0.60), v2(0.745, 0.845), 0.135, 1.75, diag, n);
        let k = path.len() as f64;
        let path: Vec<DVec3> = path
            .into_iter()
            .enumerate()
            .map(|(i, q)| {
                // starts at the stalk 0.2 beside the diagonal, ends next to its twin
                let t = i as f64 / k;
                q + across * s * (0.055 + 0.20 * (1.0 - (t * 3.0).min(1.0)).powi(2))
            })
            .collect();
        join(&mut quarter_, &tape(&path, across, 0.10, 0.085, 0.016));
        // eye of the scroll
        join(
            &mut quarter_,
            &ball(
                diag * 0.745 + DVec3::Y * 0.845 + across * s * 0.095,
                DVec3::splat(0.036),
                [3, 5, 8][fine.min(2)],
            ),
        );
        // leaf that wraps the stalk, and one that rides on the scroll up to the abacus
        if fine > 0 {
            let leaf = tongue(0.13, 0.27, 0.10, 0.022, 3.5, fine);
            let a = FRAC_PI_4 - s * 0.30;
            join(
                &mut quarter_,
                &turned_by(
                    leaf,
                    DMat3::from_rotation_y(a) * DMat3::from_rotation_x(0.30),
                    v3(a.sin() * 0.475, 0.56, a.cos() * 0.475),
                ),
            );
            let ride = tongue(0.10, 0.30, 0.09, 0.022, 3.5, fine);
            join(
                &mut quarter_,
                &turned_by(
                    ride,
                    DMat3::from_rotation_y(FRAC_PI_4) * DMat3::from_rotation_x(0.95),
                    diag * 0.545 + across * s * 0.105 + DVec3::Y * 0.83,
                ),
            );
            let hang = turned_by(
                rose(0.045, fine - 1),
                DMat3::from_rotation_y(FRAC_PI_4 + s * FRAC_PI_2),
                diag * 0.745 + DVec3::Y * 0.845 + across * s * 0.10,
            );
            join(&mut quarter_, &hang);
        }
    }
    // the small scrolls that meet in the middle of the side
    for s in [-1.0, 1.0] {
        let x = v3(-s, 0.0, 0.0);
        let path = scroll(v2(-0.30, 0.62), v2(-0.125, 0.885), 0.085, 1.5, x, n);
        let path: Vec<DVec3> = path
            .into_iter()
            .map(|q| {
                q + DVec3::Z
                    * (0.50 + 0.045 * ((q.y - 0.62) / 0.3).clamp(0.0, 1.0)
                        - 0.10 * (q.x.abs() - 0.12).max(0.0))
            })
            .collect();
        join(&mut quarter_, &tape(&path, DVec3::Z, 0.075, 0.060, 0.012));
        join(
            &mut quarter_,
            &ball(
                v3(s * 0.125, 0.885, 0.575),
                DVec3::splat(0.024),
                [3, 4, 7][fine.min(2)],
            ),
        );
    }
    if consoles {
        // scroll bracket with a scallop over it, in front of the abacus
        let path: Vec<DVec3> = (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                v3(
                    0.0,
                    0.80 + 0.33 * t,
                    0.565 + 0.10 * (PI * t * 0.9).sin() + 0.055 * t,
                )
            })
            .collect();
        join(&mut quarter_, &tube(&path, 0.050, [4, 6, 10][fine.min(2)]));
        join(
            &mut quarter_,
            &turned_by(
                scallop(0.17, fine),
                DMat3::from_rotation_x(0.25),
                v3(0.0, 0.95, 0.635),
            ),
        );
        if fine > 0 {
            for s in [-1.0, 1.0] {
                let l = tongue(0.09, 0.22, 0.06, 0.018, 2.5, fine - 1);
                join(
                    &mut quarter_,
                    &turned_by(
                        l,
                        DMat3::from_rotation_z(-s * 0.7),
                        v3(s * 0.03, 0.78, 0.58),
                    ),
                );
            }
        }
    }
    for s in 0..4 {
        join(&mut m, &turn(quarter_.clone(), FRAC_PI_2 * f64::from(s)));
    }
    join(&mut m, &abacus(0.985, HEIGHT, fine));
    m
}
