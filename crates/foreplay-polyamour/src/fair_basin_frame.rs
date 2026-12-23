// SPDX-License-Identifier: MPL-2.0
//! What stands behind the plaster of the Grand Basin, 1893: piles and planks of the quays, bents
//! of the bridges, cribs under pedestals and steps, and the made ground in pieces
//! (`foreplay-polyamour::fair_basin_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: the shores of the basin were timber piling with a facing of staff. ESTIMATES: the
//! size and distance of every pile, wale, tie and girder.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::classical::v3;
use crate::classical_run::Run;
use crate::fair_frame::Works;
use bevy_math::DVec3;
use std::collections::HashMap;

/// Thickness of the plaster in front of the piles.
pub(crate) const COAT: f64 = 0.10;
/// Middle of the piles behind the face of the wall, and their thickness.
const PILE: [f64; 2] = [0.30, 0.26];

/// A wall that holds earth: the line of its face at the top, and how high it is.
pub(crate) struct Bank {
    pub top: Vec<DVec3>,
    pub high: f64,
}

/// Piles, wales, planks and ties behind the walls along water and terraces.
/// `pitch` is the distance of the piles.
pub(crate) fn bank_frame(w: &mut Works, banks: &[Bank], pitch: f64) {
    for b in banks {
        let run = Run::new(b.top.clone(), false);
        let mut cuts: Vec<f64> = run
            .stretches()
            .iter()
            .filter(|s| s.turns[1].abs() > 0.35)
            .map(|s| s.to)
            .collect();
        cuts.push(run.length());
        let mut from = 0.0;
        for to in cuts {
            let l = to - from - 0.8;
            if l > 0.4 {
                let n = (l / pitch).ceil();
                let at: Vec<(DVec3, DVec3)> = (0..=n as usize)
                    .map(|i| run.at(from + 0.4 + l * i as f64 / n))
                    .collect();
                stretch(w, &at, b.high);
            }
            from = to;
        }
    }
}

fn stretch(w: &mut Works, at: &[(DVec3, DVec3)], high: f64) {
    let head = -DVec3::Y * 0.16;
    let foot = -DVec3::Y * (high + 1.0);
    let in_line = |i: usize, back: f64| at[i].0 - at[i].1 * back;
    for (i, &(_, out)) in at.iter().enumerate() {
        let p = in_line(i, PILE[0]);
        w.timber_post(p + foot, p.y + head.y, PILE[1]);
        // a tie to a pile in the firm ground behind
        if i % 3 == 1 && high > 2.0 {
            let y = DVec3::Y * -(0.75_f64.min(high * 0.4));
            w.timber(p + y, p - out * 3.2 + y, 0.16, 0.20);
            let q = p - out * 3.2;
            w.timber_post(q + foot * 0.6, q.y - 0.4, 0.22);
        }
    }
    for i in 0..at.len() - 1 {
        // wales on the piles, planks upright against the earth
        for y in [-0.34, -high * 0.62] {
            w.timber(
                in_line(i, PILE[0]) + DVec3::Y * y,
                in_line(i + 1, PILE[0]) + DVec3::Y * y,
                0.18,
                0.24,
            );
        }
        let back = PILE[0] + PILE[1] * 0.5 + 0.03;
        let rows = (high / 1.2).ceil();
        let deep = (high + 0.1 - 0.3) / rows;
        for k in 0..rows as usize {
            let y = DVec3::Y * -(0.3 + deep * (k as f64 + 0.5));
            w.timber(
                in_line(i, back) + y,
                in_line(i + 1, back) + y,
                0.07,
                deep - 0.01,
            );
        }
    }
}

/// Timber crib that fills a block of plaster from `lo` to `hi`, both inside the plaster.
pub(crate) fn crib(w: &mut Works, lo: DVec3, hi: DVec3, wide: f64) {
    let cut = |a: f64, b: f64, most: f64| -> Vec<f64> {
        let n = ((b - a) / most).ceil().max(1.0);
        (0..=n as usize)
            .map(|i| a + (b - a) * i as f64 / n)
            .collect()
    };
    let r = wide * 0.5;
    let mid = v3((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
    let h = (hi - lo) * 0.5;
    w.cage(
        mid,
        0.0,
        &cut(r - h.x, h.x - r, 2.6),
        &cut(r - h.z, h.z - r, 2.6),
        &cut(0.0, hi.y - lo.y, 3.2),
        wide,
    );
}

/// Sloping timbers under a flight that goes down from `top` by `rise` over `run` along `dir`.
pub(crate) fn stringers(w: &mut Works, top: DVec3, dir: DVec3, width: f64, rise: f64, run: f64) {
    let side = DVec3::Y.cross(dir);
    let n = (width / 2.2).round().max(1.0);
    for i in 0..=n as usize {
        let p = top + side * (width - 0.4) * (i as f64 / n - 0.5);
        w.timber(
            p - DVec3::Y * 0.42 + dir * 0.1,
            p - DVec3::Y * (rise + 0.1) + dir * (run - 0.5),
            0.14,
            0.28,
        );
    }
}

/// Bents and girders of a bridge along X: piles in the piers `ends` and in the banks, girders with
/// their upper edge just under the roadway `deck`.
pub(crate) fn bridge_frame(
    m: &mut BuildingModel,
    half: f64,
    wide: f64,
    water: f64,
    ends: &[f64],
    deck: impl Fn(f64) -> f64,
) {
    let mut w = Works::new(m);
    let mut bents = vec![-half - 0.45];
    bents.extend(ends);
    bents.push(half + 0.45);
    let n = ((wide - 1.4) / 2.6).round().max(2.0);
    let zs: Vec<f64> = (0..=n as usize)
        .map(|i| (wide * 0.5 - 0.7) * (2.0 * i as f64 / n - 1.0))
        .collect();
    let y = |x: f64| deck(x) - 0.17;
    for &x in &bents {
        for &z in &zs {
            w.timber_post(v3(x, -water - 1.8, z), y(x), 0.34);
        }
        for z in zs.windows(2) {
            w.timber(v3(x, y(x) - 0.7, z[0]), v3(x, y(x) - 0.7, z[1]), 0.24, 0.3);
            w.timber(
                v3(x, -water - 0.6, z[0]),
                v3(x, y(x) - 0.7, z[1]),
                0.14,
                0.22,
            );
        }
    }
    for b in bents.windows(2) {
        let n = ((b[1] - b[0]) / 3.2).ceil();
        let at: Vec<f64> = (0..=n as usize)
            .map(|i| b[0] + (b[1] - b[0]) * i as f64 / n)
            .collect();
        for x in at.windows(2) {
            for &z in &zs {
                w.girder(v3(x[0], y(x[0]), z), v3(x[1], y(x[1]), z), 0.46, 0.18);
            }
        }
        for &x in &at[1..at.len() - 1] {
            for z in zs.windows(2) {
                w.timber(
                    v3(x, y(x) - 0.14, z[0]),
                    v3(x, y(x) - 0.14, z[1]),
                    0.14,
                    0.2,
                );
            }
        }
    }
}

/// Bents under the round steps of the fountain: `rings` are radius and height of every step.
pub(crate) fn steps_frame(w: &mut Works, centre: DVec3, rings: &[[f64; 2]], half: f64, foot: f64) {
    let outer = rings.iter().map(|r| r[0]).fold(1.0, f64::max);
    let n = (2.0 * half * outer / 2.8).ceil() as usize;
    let at = |i: usize, r: f64, y: f64| {
        let a = -half + 2.0 * half * i as f64 / n as f64;
        centre + v3(r * a.cos(), y, r * a.sin())
    };
    for i in 0..=n {
        for r in rings {
            w.timber_post(at(i, r[0], foot), centre.y + r[1], 0.2);
            if i < n {
                w.timber(
                    at(i, r[0], r[1] - 0.1),
                    at(i + 1, r[0], r[1] - 0.1),
                    0.14,
                    0.2,
                );
            }
        }
    }
}

/// Made ground: a skin of points, `rows` of equal length, cut into clods up to `size` long that
/// are `deep` thick. The top stays one smooth surface.
pub(crate) fn made_ground(
    m: &mut BuildingModel,
    rows: &[Vec<DVec3>],
    deep: f64,
    size: f64,
    stuff: Stuff,
) {
    let (nr, nc) = (rows.len(), rows.first().map_or(0, Vec::len));
    if nr < 2 || nc < 2 {
        return;
    }
    let normal = |i: usize, j: usize| {
        let d = rows[(i + 1).min(nr - 1)][j] - rows[i.saturating_sub(1)][j];
        let e = rows[i][(j + 1).min(nc - 1)] - rows[i][j.saturating_sub(1)];
        let n = d.cross(e).normalize_or(DVec3::Y);
        if n.y < 0.0 { -n } else { n }
    };
    // which way round the cells lie
    let twist: f64 = (0..nr - 1)
        .flat_map(|i| (0..nc - 1).map(move |j| (i, j)))
        .map(|(i, j)| {
            (rows[i][j + 1] - rows[i][j])
                .cross(rows[i + 1][j] - rows[i][j])
                .y
        })
        .sum();
    let cuts = |n: usize, cell: f64| -> Vec<usize> {
        let k = ((n as f64 * cell / size).ceil() as usize).clamp(1, n);
        (0..=k).map(|i| i * n / k).collect()
    };
    let longest = |f: &dyn Fn(usize, usize) -> f64| {
        (0..nr)
            .flat_map(|i| (0..nc).map(move |j| (i, j)))
            .map(|(i, j)| f(i, j))
            .fold(0.0, f64::max)
    };
    let down = longest(&|i, j| {
        if i + 1 < nr {
            rows[i][j].distance(rows[i + 1][j])
        } else {
            0.0
        }
    });
    let along = longest(&|i, j| {
        if j + 1 < nc {
            rows[i][j].distance(rows[i][j + 1])
        } else {
            0.0
        }
    });
    for a in cuts(nr - 1, down).windows(2) {
        for b in cuts(nc - 1, along).windows(2) {
            let mut g = PieceMesh::default();
            let mut put = |p: DVec3, n: DVec3| {
                g.vertices.push(PieceVertex {
                    pos: p.as_vec3().to_array(),
                    normal: n.as_vec3().to_array(),
                    uv: [p.x as f32, p.z as f32],
                    edge: 0.0,
                });
                g.vertices.len() as u32 - 1
            };
            let mut ids: HashMap<(usize, usize), [u32; 2]> = HashMap::new();
            for i in a[0]..=a[1] {
                for j in b[0]..=b[1] {
                    ids.insert(
                        (i, j),
                        [
                            put(rows[i][j], normal(i, j)),
                            put(rows[i][j] - DVec3::Y * deep, -DVec3::Y),
                        ],
                    );
                }
            }
            let mut faces: Vec<[u32; 3]> = Vec::new();
            let mut quad = |q: [u32; 4]| faces.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
            for i in a[0]..a[1] {
                for j in b[0]..b[1] {
                    let c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)].map(|k| ids[&k]);
                    quad(c.map(|v| v[0]));
                    quad([3, 2, 1, 0].map(|k| c[k][1]));
                }
            }
            let mut rim: Vec<(usize, usize)> = (b[0]..b[1]).map(|j| (a[0], j)).collect();
            rim.extend((a[0]..a[1]).map(|i| (i, b[1])));
            rim.extend((b[0] + 1..=b[1]).rev().map(|j| (a[1], j)));
            rim.extend((a[0] + 1..=a[1]).rev().map(|i| (i, b[0])));
            for k in 0..rim.len() {
                let (p, q) = (rim[k], rim[(k + 1) % rim.len()]);
                let (p, q) = (rows[p.0][p.1], rows[q.0][q.1]);
                let n = (DVec3::Y.cross(p - q) * twist.signum()).normalize_or(DVec3::X);
                let d = DVec3::Y * deep;
                let v = [p, p - d, q - d, q].map(|p| put(p, n));
                quad(v);
            }
            // points that fall together leave cells without area
            let at = |k: u32, g: &PieceMesh| g.vertices[k as usize].pos;
            faces.retain(|f| {
                at(f[0], &g) != at(f[1], &g)
                    && at(f[1], &g) != at(f[2], &g)
                    && at(f[2], &g) != at(f[0], &g)
            });
            if twist > 0.0 {
                g.indices = faces.into_iter().flatten().collect();
            } else {
                g.indices = faces.into_iter().flat_map(|f| [f[0], f[2], f[1]]).collect();
            }
            m.once(g, stuff);
        }
    }
}
