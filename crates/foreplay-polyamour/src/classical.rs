// SPDX-License-Identifier: MPL-2.0
//! The five classical orders and what is built from them (`foreplay-polyamour::classical`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Sizes follow the published canons, counted in lower column diameters `D`: Vignola (1562) for
//! Tuscan, Roman Doric, Ionic, Corinthian and Composite; the Parthenon for the Greek Doric.
//! Everything is Y-up. Mouldings are profiles `(out, up)` run along a [`Run`]; "out" is to the
//! right of the direction of travel, so a building is walked anticlockwise seen from above.

use crate::building_mesh::triangulate_region;
use crate::building_openings::inset_outline;
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::join;
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Why a recipe refused its numbers.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ClassicalError {
    #[error("{what} is {value}; set it between {min} and {max} metres")]
    Size {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error("{what} is {value}; set it between {min} and {max}")]
    Count {
        what: &'static str,
        value: u32,
        min: u32,
        max: u32,
    },
}

pub(crate) fn check_size(
    what: &'static str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<(), ClassicalError> {
    if value.is_finite() && (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(ClassicalError::Size {
            what,
            value,
            min,
            max,
        })
    }
}
pub(crate) fn check_count(
    what: &'static str,
    value: u32,
    min: u32,
    max: u32,
) -> Result<(), ClassicalError> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(ClassicalError::Count {
            what,
            value,
            min,
            max,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Surfaces

/// Skin over a grid of points, rows going up and columns going round. Edges sharper than about
/// 38 degrees stay sharp, the rest is smooth. `wrap` joins the last column to the first.
pub fn skin(rows: &[Vec<DVec3>], wrap: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (nr, nc) = (rows.len(), rows.first().map_or(0, Vec::len));
    if nr < 2 || nc < 2 || rows.iter().any(|r| r.len() != nc) {
        return m;
    }
    let quads = if wrap { nc } else { nc - 1 };
    let mut face = vec![DVec3::ZERO; (nr - 1) * quads];
    for i in 0..nr - 1 {
        for j in 0..quads {
            let k = (j + 1) % nc;
            let (a, b, c, d) = (rows[i][j], rows[i][k], rows[i + 1][k], rows[i + 1][j]);
            face[i * quads + j] = (c - a).cross(d - b);
        }
    }
    let mut run = vec![0.0; nr];
    for i in 1..nr {
        run[i] = run[i - 1] + rows[i][0].distance(rows[i - 1][0]);
    }
    let mut made: HashMap<(usize, usize, [i16; 3]), u32> = HashMap::new();
    for i in 0..nr - 1 {
        let mut along = 0.0;
        for j in 0..quads {
            let k = (j + 1) % nc;
            let own = face[i * quads + j].normalize_or_zero();
            let step = rows[i][j]
                .distance(rows[i][k])
                .max(rows[i + 1][j].distance(rows[i + 1][k]));
            if own == DVec3::ZERO {
                along += step;
                continue;
            }
            let mut ids = [0u32; 4];
            for (slot, (r, c, u)) in ids.iter_mut().zip([
                (i, j, along),
                (i, k, along + step),
                (i + 1, k, along + step),
                (i + 1, j, along),
            ]) {
                let (mut n, mut sharp) = (DVec3::ZERO, false);
                for fi in [r.wrapping_sub(1), r] {
                    for fj in [
                        if c == 0 && wrap {
                            quads - 1
                        } else {
                            c.wrapping_sub(1)
                        },
                        c,
                    ] {
                        if fi < nr - 1 && fj < quads {
                            let f = face[fi * quads + fj];
                            let g = f.normalize_or_zero();
                            if g.dot(own) > 0.79 {
                                n += f;
                            } else if g != DVec3::ZERO {
                                sharp = true;
                            }
                        }
                    }
                }
                let n = n.normalize_or(own);
                let key = (
                    r,
                    c + if c == 0 && j + 1 == quads && wrap {
                        nc
                    } else {
                        0
                    },
                    (n * 200.0).round().to_array().map(|v| v as i16),
                );
                *slot = *made.entry(key).or_insert_with(|| {
                    m.vertices.push(PieceVertex {
                        pos: rows[r][c].as_vec3().to_array(),
                        normal: n.as_vec3().to_array(),
                        uv: [u as f32, run[r] as f32],
                        edge: if sharp { 0.6 } else { 0.1 },
                    });
                    (m.vertices.len() - 1) as u32
                });
            }
            let p = ids.map(|v| DVec3::from(m.vertices[v as usize].pos.map(f64::from)));
            for t in [[0, 1, 2], [0, 2, 3]] {
                if (p[t[1]] - p[t[0]])
                    .cross(p[t[2]] - p[t[0]])
                    .length_squared()
                    > 1e-18
                {
                    m.indices.extend(t.map(|q| ids[q]));
                }
            }
            along += step;
        }
    }
    m
}

/// Flat lid over a ring of points, facing along `n`.
pub fn lid(ring: &[DVec3], n: DVec3) -> PieceMesh {
    let mut m = PieceMesh::default();
    let mut ring = ring.to_vec();
    ring.dedup_by(|a, b| a.distance(*b) < 1e-9);
    if ring.len() > 1 && ring[0].distance(ring[ring.len() - 1]) < 1e-9 {
        ring.pop();
    }
    if ring.len() < 3 {
        return m;
    }
    let x = n.any_orthonormal_vector();
    let y = n.cross(x);
    let mut flat: Vec<DVec2> = ring.iter().map(|p| v2(p.dot(x), p.dot(y))).collect();
    let twice: f64 = (0..flat.len())
        .map(|i| flat[i].perp_dot(flat[(i + 1) % flat.len()]))
        .sum();
    if twice < 0.0 {
        flat.reverse();
        ring.reverse();
    }
    for (p, q) in ring.iter().zip(&flat) {
        m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv: q.as_vec2().to_array(),
            edge: 0.4,
        });
    }
    m.indices = triangulate_region(&[flat]).into_iter().flatten().collect();
    m
}

/// Lid over a ring that can be seen whole from its middle, such as the end of a drum.
pub(crate) fn fan_lid(ring: &[DVec3], n: DVec3) -> PieceMesh {
    let mid = ring.iter().fold(DVec3::ZERO, |s, p| s + *p) / ring.len().max(1) as f64;
    let mut m = PieceMesh::default();
    for p in ring.iter().chain([&mid]) {
        m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv: [p.x as f32, p.z as f32],
            edge: 0.2,
        });
    }
    let k = ring.len() as u32;
    for i in 0..k {
        let j = (i + 1) % k;
        if ring[i as usize].distance_squared(ring[j as usize]) > 1e-16 {
            let c = (ring[i as usize] - mid).cross(ring[j as usize] - mid);
            m.indices
                .extend(if c.dot(n) > 0.0 { [k, i, j] } else { [k, j, i] });
        }
    }
    m
}

/// Solid of revolution about Y; profile points are (radius, height) going up on the outside.
pub fn turned(profile: &[DVec2], sides: usize) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = profile
        .iter()
        .map(|p| {
            (0..sides)
                .map(|s| {
                    let a = TAU * s as f64 / sides as f64;
                    v3(a.cos() * p.x, p.y, -a.sin() * p.x)
                })
                .collect()
        })
        .collect();
    skin(&rows, true)
}

/// Solid with the plan `outline`, anticlockwise as `(x, -z)`, whose sides follow `profile` as
/// `(out, up)`. Closed above and below.
pub fn plan_solid(outline: &[DVec2], profile: &[DVec2]) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = profile
        .iter()
        .map(|p| {
            inset_outline(outline, -p.x)
                .iter()
                .map(|q| v3(q.x, p.y, -q.y))
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    if let (Some(a), Some(b)) = (rows.first(), rows.last()) {
        join(&mut m, &lid(a, -DVec3::Y));
        join(&mut m, &lid(b, DVec3::Y));
    }
    m
}

/// Block edges for [`plan_solid`].
pub fn worn(y0: f64, y1: f64, b: f64) -> [DVec2; 4] {
    let b = b.min((y1 - y0) * 0.3);
    [v2(-b, y0), v2(0.0, y0 + b), v2(0.0, y1 - b), v2(-b, y1)]
}

pub(crate) fn rect(hx: f64, hz: f64) -> [DVec2; 4] {
    [v2(-hx, -hz), v2(hx, -hz), v2(hx, hz), v2(-hx, hz)]
}

/// Ring sector in plan about the origin; angle 0 looks along +Z and grows towards +X.
pub(crate) fn sector(r0: f64, r1: f64, a0: f64, a1: f64, n: usize) -> Vec<DVec2> {
    let at = |r: f64, t: f64| {
        let a = a0 + (a1 - a0) * t;
        v2(r * a.sin(), -r * a.cos())
    };
    let n = n.max(1);
    (0..=n)
        .map(|i| at(r1, i as f64 / n as f64))
        .chain((0..=n).rev().map(|i| at(r0, i as f64 / n as f64)))
        .collect()
}

/// One cut through a moulding: where it is and where `out` and `up` point there.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub at: DVec3,
    pub out: DVec3,
    pub up: DVec3,
}

/// Runs a closed profile through frames, with lids at both ends unless `ring`.
pub fn run_profile(profile: &[DVec2], frames: &[Frame], ring: bool) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = profile
        .iter()
        .chain(profile.first())
        .map(|p| {
            frames
                .iter()
                .map(|f| f.at + f.out * p.x + f.up * p.y)
                .collect()
        })
        .collect();
    let mut m = skin(&rows, ring);
    if !ring && frames.len() > 1 {
        let n = frames.len();
        for (e, k) in [(0, 1), (n - 1, n - 2)] {
            let loop_: Vec<DVec3> = profile
                .iter()
                .map(|p| frames[e].at + frames[e].out * p.x + frames[e].up * p.y)
                .collect();
            let away = frames[e].at - frames[k].at;
            let mut nor = frames[e].out.cross(frames[e].up).normalize_or(DVec3::X);
            if nor.dot(away) < 0.0 {
                nor = -nor;
            }
            join(&mut m, &lid(&loop_, nor));
        }
    }
    m
}

// ---------------------------------------------------------------------------------------------
// Profiles

pub(crate) fn s_curve(a: DVec2, b: DVec2, hollow_first: bool) -> Vec<DVec2> {
    (1..=7)
        .map(|i| {
            let t = f64::from(i) / 7.0;
            let k = (TAU * t).sin() / TAU * 0.8;
            let s = if hollow_first { t - k } else { t + k };
            // out grows slowly first for a hollow foot
            v2(a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * t)
        })
        .collect()
}
pub(crate) fn quarter(a: DVec2, b: DVec2, bulge: bool) -> Vec<DVec2> {
    (1..=6)
        .map(|i| {
            let t = f64::from(i) / 6.0 * PI * 0.5;
            let (x, y) = if bulge {
                (t.sin(), 1.0 - t.cos())
            } else {
                (1.0 - t.cos(), t.sin())
            };
            v2(a.x + (b.x - a.x) * x, a.y + (b.y - a.y) * y)
        })
        .collect()
}
/// Half-round moulding between two heights at `out`, standing proud by half its height.
pub(crate) fn round(out: f64, y0: f64, y1: f64) -> Vec<DVec2> {
    let r = (y1 - y0) * 0.5;
    (0..=8)
        .map(|i| {
            let a = PI * (f64::from(i) / 8.0 - 0.5);
            v2(out + r * a.cos(), y0 + r + r * a.sin())
        })
        .collect()
}

/// Takes the sharpness off corners that stand out.
pub fn soften(p: &[DVec2], b: f64) -> Vec<DVec2> {
    let mut out = Vec::with_capacity(p.len() * 2);
    for i in 0..p.len() {
        if i == 0 || i + 1 == p.len() {
            out.push(p[i]);
            continue;
        }
        let (a, c) = (p[i] - p[i - 1], p[i + 1] - p[i]);
        let (la, lc) = (a.length(), c.length());
        if la > 1e-9 && lc > 1e-9 && a.dot(c) < 0.6 * la * lc && a.perp_dot(c) > 0.0 {
            out.push(p[i] - a / la * b.min(la * 0.35));
            out.push(p[i] + c / lc * b.min(lc * 0.35));
        } else {
            out.push(p[i]);
        }
    }
    out
}

/// The orders of architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    Tuscan,
    /// Roman Doric with a base.
    Doric,
    /// Without base, 20 sharp flutes.
    GreekDoric,
    Ionic,
    Corinthian,
    Composite,
}

/// Sizes of an order in lower diameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canon {
    /// Column with base and capital.
    pub height: f64,
    pub base: f64,
    pub capital: f64,
    /// Upper diameter.
    pub top: f64,
    pub flutes: u32,
    pub architrave: f64,
    pub frieze: f64,
    pub cornice: f64,
    /// How far the cornice stands out from the frieze.
    pub projection: f64,
}

impl Canon {
    pub fn entablature(&self) -> f64 {
        self.architrave + self.frieze + self.cornice
    }
}

impl Order {
    /// Vignola's modules; the Parthenon (lower diameter 1.905 m) for the Greek Doric.
    pub fn canon(self) -> Canon {
        let c =
            |height, capital, flutes, [architrave, frieze, cornice, projection]: [f64; 4]| Canon {
                height,
                base: 0.5,
                capital,
                top: 5.0 / 6.0,
                flutes,
                architrave,
                frieze,
                cornice,
                projection,
            };
        match self {
            Self::Tuscan => c(7.0, 0.5, 0, [0.5, 7.0 / 12.0, 2.0 / 3.0, 0.75]),
            Self::Doric => c(8.0, 0.5, 20, [0.5, 0.75, 0.75, 1.0]),
            Self::GreekDoric => Canon {
                height: 10.43 / 1.905,
                base: 0.0,
                capital: 0.86 / 1.905,
                top: 1.481 / 1.905,
                flutes: 20,
                architrave: 1.35 / 1.905,
                frieze: 1.35 / 1.905,
                cornice: 0.60 / 1.905,
                projection: 0.72 / 1.905,
            },
            Self::Ionic => c(9.0, 0.5, 24, [0.625, 0.75, 0.875, 0.86]),
            Self::Corinthian => c(10.0, 7.0 / 6.0, 24, [0.75, 0.75, 1.0, 1.05]),
            Self::Composite => c(10.0, 7.0 / 6.0, 24, [0.75, 0.75, 1.0, 1.0]),
        }
    }
}
