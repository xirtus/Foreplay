// SPDX-License-Identifier: MPL-2.0
//! Carved knotwork: endless cords that weave over and under (`foreplay-polyamour::knotwork`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A [`Knot`] is a plait on a grid with some of its crossings broken, which is how the interlace of
//! the Insular manuscripts and crosses is laid out. Where a crossing is broken, the two cords turn
//! back from each other instead of crossing, so a few breaks make a new figure. Cords alternate
//! over and under whatever the breaks are. [`Knot::carve`] lays the cords as solid straps on any
//! surface: a wall, a shaft, the face of an arch, a ring.

use std::f64::consts::{PI, TAU};

use bevy_math::{DVec2, DVec3};

use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::classical::v2;
use crate::roman_arch::volume6;

/// How a crossing is broken: the cords stay above and below it, or left and right of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Break {
    Level,
    Upright,
}

/// Crossings lie at the whole points `(i, j)` with `i + j` odd, `0 <= i <= 2 * wide` and
/// `0 <= j <= 2 * high`. Cords run on the diagonals between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Knot {
    pub wide: usize,
    pub high: usize,
    /// The right side joins the left one, as round a column.
    pub round: bool,
    pub breaks: Vec<(usize, usize, Break)>,
}

/// One step of a cord: from the middle of a diagonal by a crossing to the middle of the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub from: DVec2,
    pub node: DVec2,
    pub to: DVec2,
    /// 1 over the other cord, -1 under it, 0 where the cord turns back.
    pub over: f64,
}

/// The size of a strap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strap {
    /// Metres of one step of the grid.
    pub unit: f64,
    /// Width of the strap as a share of the room between neighbours, 0 to 1.
    pub width: f64,
    /// Height of the strap where it lies on top.
    pub relief: f64,
    /// Points along each step, at least 2.
    pub fine: usize,
}

impl Knot {
    pub fn plait(wide: usize, high: usize, round: bool) -> Self {
        Self {
            wide: wide.max(1),
            high: high.max(1),
            round,
            breaks: Vec::new(),
        }
    }

    /// A figure that repeats every `period` grid cells and mirrors itself left to right and top to
    /// bottom. `share` of the crossings are broken; each `seed` gives another figure.
    pub fn figure(
        wide: usize,
        high: usize,
        round: bool,
        period: usize,
        share: f64,
        seed: u32,
    ) -> Self {
        let mut k = Self::plait(wide, high, round);
        let p = 2 * period.max(1);
        for j in 1..2 * k.high {
            for i in 0..=2 * k.wide {
                let edge = !round && (i == 0 || i == 2 * k.wide);
                if (i + j) % 2 == 0 || edge || (round && i == 2 * k.wide) {
                    continue;
                }
                let x = i % p;
                let (x, y) = (x.min(p - x), j.min(2 * k.high - j));
                let r = noise(seed, x as u32, y as u32);
                if r < share {
                    let b = if noise(seed ^ 0x5bd1, x as u32, y as u32) < 0.5 {
                        Break::Level
                    } else {
                        Break::Upright
                    };
                    k.breaks.push((i, j, b));
                }
            }
        }
        k
    }

    fn wall(&self, i: usize, j: usize) -> Option<Break> {
        if j == 0 || j == 2 * self.high {
            return Some(Break::Level);
        }
        if !self.round && (i == 0 || i == 2 * self.wide) {
            return Some(Break::Upright);
        }
        let i = if self.round { i % (2 * self.wide) } else { i };
        self.breaks
            .iter()
            .find(|b| (b.0, b.1) == (i, j))
            .map(|b| b.2)
    }

    /// Every cord as a closed run of steps, in grid units. Round a column `x` runs on past the
    /// width, so that a cord has no jump.
    pub fn cords(&self) -> Vec<Vec<Step>> {
        let (w, h) = (2 * self.wide as i64, 2 * self.high as i64);
        let mut seen = vec![false; (w * h) as usize];
        let mut out = Vec::new();
        for y0 in 0..h {
            for x0 in 0..w {
                if seen[(y0 * w + x0) as usize] {
                    continue;
                }
                // each unit square holds one diagonal, between its two corners of odd sum
                let rising = (x0 + y0) % 2 != 0;
                let (mut x, mut y) = (x0 as f64 + 0.5, y0 as f64 + 0.5);
                let (mut dx, mut dy) = (0.5, if rising { 0.5 } else { -0.5 });
                let mut cord = Vec::new();
                loop {
                    let square = (y.floor() as i64 * w + (x.floor() as i64).rem_euclid(w)) as usize;
                    if seen[square] {
                        break;
                    }
                    seen[square] = true;
                    let node = v2(x + dx, y + dy);
                    let (i, j) = (
                        (node.x.round() as i64).rem_euclid(if self.round { w } else { w + 1 }),
                        node.y.round() as i64,
                    );
                    let from = v2(x, y);
                    let over = match self.wall(i as usize, j as usize) {
                        Some(Break::Level) => {
                            dy = -dy;
                            0.0
                        }
                        Some(Break::Upright) => {
                            dx = -dx;
                            0.0
                        }
                        None => {
                            if (i % 2 == 0) == (dx * dy > 0.0) {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                    };
                    (x, y) = (node.x + dx, node.y + dy);
                    cord.push(Step {
                        from,
                        node,
                        to: v2(x, y),
                        over,
                    });
                }
                out.push(cord);
            }
        }
        out
    }

    /// Size on the surface in metres.
    pub fn size(&self, unit: f64) -> DVec2 {
        v2(2.0 * self.wide as f64, 2.0 * self.high as f64) * unit
    }

    /// The cords as closed solid straps. `at(p, h)` is the place on the surface at `p` metres,
    /// `h` metres out of it. The `edge` of a vertex is 0 on the ground of the carving and 1 on top.
    pub fn carve(&self, s: &Strap, at: &dyn Fn(DVec2, f64) -> DVec3) -> PieceMesh {
        // across the strap: a pair of rolls with a groove between, and a foot sunk in the stone
        const SECTION: [[f64; 2]; 11] = [
            [-0.90, -0.15],
            [-1.0, 0.25],
            [-0.90, 0.72],
            [-0.62, 0.98],
            [-0.26, 0.90],
            [0.0, 0.62],
            [0.26, 0.90],
            [0.62, 0.98],
            [0.90, 0.72],
            [1.0, 0.25],
            [0.90, -0.15],
        ];
        const N: usize = SECTION.len();
        let half = s.unit * 0.5f64.sqrt() * s.width.clamp(0.1, 0.98);
        let fine = s.fine.max(2);
        let mut m = PieceMesh::default();
        for cord in self.cords() {
            let mut rows: Vec<[DVec3; N]> = Vec::with_capacity(cord.len() * fine);
            let mut tops: Vec<f64> = Vec::with_capacity(cord.len() * fine);
            for q in &cord {
                for k in 0..fine {
                    let t = k as f64 / fine as f64;
                    let p =
                        q.from * (1.0 - t).powi(2) + q.node * 2.0 * t * (1.0 - t) + q.to * t * t;
                    let d = ((q.node - q.from) * (1.0 - t) + (q.to - q.node) * t)
                        .normalize_or(DVec2::X);
                    let side = v2(-d.y, d.x) * half;
                    let bow = (PI * t).sin().powi(2);
                    let top = s.relief
                        * (0.74 + 0.26 * q.over.max(0.0) * bow - 0.34 * (-q.over).max(0.0) * bow);
                    rows.push(SECTION.map(|[u, z]| at(p * s.unit + side * u, z * top)));
                    tops.push(top / s.relief);
                }
            }
            let n = rows.len();
            // round a column `at` repeats, so the last row meets the first there too
            let base = m.vertices.len() as u32;
            for i in 0..n {
                let (a, b) = (&rows[(i + n - 1) % n], &rows[(i + 1) % n]);
                for j in 0..N {
                    let along = b[j] - a[j];
                    let across = rows[i][(j + 1).min(N - 1)] - rows[i][j.saturating_sub(1)];
                    let normal = along.cross(across).normalize_or(DVec3::Y);
                    m.vertices.push(PieceVertex {
                        pos: rows[i][j].as_vec3().to_array(),
                        normal: normal.as_vec3().to_array(),
                        uv: [(i as f64 / fine as f64) as f32, SECTION[j][0] as f32],
                        edge: (SECTION[j][1].max(0.0) * tops[i]) as f32,
                    });
                }
            }
            for i in 0..n {
                let (r, q) = ((i * N) as u32 + base, (((i + 1) % n) * N) as u32 + base);
                for j in 0..N as u32 {
                    let k = (j + 1) % N as u32;
                    m.indices.extend([r + j, q + j, q + k, r + j, q + k, r + k]);
                }
            }
        }
        // on a surface that mirrors the plane the straps come out inside out
        if volume6(&m) < 0.0 {
            m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            m.vertices
                .iter_mut()
                .for_each(|v| v.normal = v.normal.map(|x| -x));
        }
        m
    }
}

/// Places on a shaft of the radius `r` about the y axis, for a [`Knot`] with `round`: `turn` is the
/// width of the knot in metres, which goes once round.
pub fn on_shaft(r: f64, foot: f64, turn: f64) -> impl Fn(DVec2, f64) -> DVec3 {
    move |p, h| {
        let a = TAU * p.x / turn;
        DVec3::new((r + h) * a.cos(), foot + p.y, -(r + h) * a.sin())
    }
}

/// Places on a flat ring round the origin in the plane z = 0, facing z: `r` is the inner radius.
pub fn on_ring(r: f64, turn: f64) -> impl Fn(DVec2, f64) -> DVec3 {
    move |p, h| {
        let a = -TAU * p.x / turn;
        DVec3::new((r + p.y) * a.cos(), (r + p.y) * a.sin(), h)
    }
}

fn noise(seed: u32, x: u32, y: u32) -> f64 {
    let mut h =
        seed.wrapping_mul(0x9e37_79b1) ^ x.wrapping_mul(0x85eb_ca6b) ^ y.wrapping_mul(0xc2b2_ae35);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    f64::from(h ^ (h >> 15)) / f64::from(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knotwork_cords_close_and_alternate() {
        for seed in 0..40 {
            for round in [false, true] {
                let k = Knot::figure(12, 4, round, 6, 0.3, seed);
                let cords = k.cords();
                assert_eq!(cords.iter().map(Vec::len).sum::<usize>(), 24 * 8);
                let mut at = std::collections::HashMap::<(i64, i64), Vec<f64>>::new();
                for c in &cords {
                    for (i, s) in c.iter().enumerate() {
                        let n = c[(i + 1) % c.len()];
                        let gap = s.to - n.from;
                        assert!(
                            gap.y.abs() < 1e-9
                                && (gap.x.rem_euclid(24.0) < 1e-9 || !round && gap.x == 0.0),
                            "{gap}"
                        );
                    }
                    let turns: Vec<f64> = c.iter().map(|s| s.over).filter(|o| *o != 0.0).collect();
                    assert!(
                        (0..turns.len())
                            .all(|i| turns.len() < 2 || turns[i] != turns[(i + 1) % turns.len()]),
                        "over and under must alternate"
                    );
                    for s in c.iter().filter(|s| s.over != 0.0) {
                        at.entry((
                            (s.node.x.round() as i64).rem_euclid(24),
                            s.node.y.round() as i64,
                        ))
                        .or_default()
                        .push(s.over);
                    }
                }
                assert!(
                    at.values().all(|v| v.len() == 2 && v[0] + v[1] == 0.0),
                    "one cord over, one under"
                );
            }
        }
    }

    #[test]
    fn knotwork_straps_are_solid() {
        let s = Strap {
            unit: 0.1,
            width: 0.7,
            relief: 0.03,
            fine: 4,
        };
        let k = Knot::figure(16, 4, true, 8, 0.25, 3);
        let turn = k.size(s.unit).x;
        let flat = Knot::plait(6, 2, false);
        for (n, m) in [
            ("shaft", k.carve(&s, &on_shaft(turn / TAU, 0.0, turn))),
            ("ring", k.carve(&s, &on_ring(0.4, turn))),
            ("wall", flat.carve(&s, &|p, h| DVec3::new(p.x, p.y, h))),
        ] {
            assert!(volume6(&m) > 0.0, "{n} is inside out");
            assert!(
                m.vertices
                    .iter()
                    .all(|v| v.normal.iter().all(|x| x.is_finite()))
            );
        }
    }
}
