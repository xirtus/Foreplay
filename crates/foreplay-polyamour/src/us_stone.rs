// SPDX-License-Identifier: MPL-2.0
//! Cut stones whose faces lean, and walls of them laid in courses (`us_landmarks::stone`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A battered wall (one that leans in as it rises, like an obelisk or a pylon) cannot be laid with
//! boxes: each course would stand out from the one above. Here every stone is lofted between its
//! plan at the bottom and its plan at the top, with worn edges all round, so the courses run into
//! one another without a step. Stones of the same size share one shape.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_openings::inset_outline;
use crate::building_pieces::PieceMesh;
use crate::building_trim::join;
use crate::classical::{lid, skin};
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Cuts the corners of a convex outline by `c` along each edge.
fn chamfer(q: &[DVec2], c: f64) -> Vec<DVec2> {
    let n = q.len();
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let (a, p, b) = (q[(i + n - 1) % n], q[i], q[(i + 1) % n]);
        let k = c.min(p.distance(a) * 0.3).min(p.distance(b) * 0.3);
        out.push(p + (a - p).normalize_or_zero() * k);
        out.push(p + (b - p).normalize_or_zero() * k);
    }
    out
}

/// Stone lofted from the plan `bottom` at `y0` to the plan `top` at `y1`. Plans are convex and
/// anticlockwise as `(x, -z)`, with the same number of corners. `edge` is the worn edge.
pub fn loft_stone(bottom: &[DVec2], top: &[DVec2], y0: f64, y1: f64, edge: f64) -> PieceMesh {
    let h = y1 - y0;
    let e = edge.min(h * 0.3).max(0.0);
    let at = |y: f64| -> Vec<DVec2> {
        let t = (y - y0) / h;
        bottom.iter().zip(top).map(|(a, b)| a.lerp(*b, t)).collect()
    };
    let ring = |p: Vec<DVec2>, y: f64| -> Vec<DVec3> { p.iter().map(|q| v3(q.x, y, -q.y)).collect() };
    let rows = if e > 1e-5 {
        vec![
            ring(inset_outline(&chamfer(&at(y0), e * 2.0), e), y0),
            ring(chamfer(&at(y0 + e), e), y0 + e),
            ring(chamfer(&at(y1 - e), e), y1 - e),
            ring(inset_outline(&chamfer(&at(y1), e * 2.0), e), y1),
        ]
    } else {
        vec![ring(at(y0), y0), ring(at(y1), y1)]
    };
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    m
}

/// A square tower whose four walls lean: half the outside width and half the inside width at a
/// height. Courses run round it with the corners bonded, long and short in turn.
#[allow(missing_debug_implementations)]
pub struct Tower<'a> {
    pub outer: &'a dyn Fn(f64) -> f64,
    pub inner: &'a dyn Fn(f64) -> f64,
    /// Length of the facing stones.
    pub stone: f64,
    /// Depth of the facing; a thicker wall gets a backing of its own stones behind it.
    pub facing: f64,
    pub edge: f64,
    pub joint: f64,
    pub stuff: Stuff,
    pub backing: Stuff,
}

/// Openings through one course of one face: from, to along the face (seen from outside).
#[derive(Clone, Debug, Default)]
pub struct CourseCuts {
    pub holes: Vec<[f64; 2]>,
    /// Spans laid as one stone (lintels).
    pub whole: Vec<[f64; 2]>,
}

/// Shape cache keyed by the stone's corners about its own middle.
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct StoneShapes(HashMap<Vec<i64>, u32>);

impl StoneShapes {
    /// Adds the stone with plans in the face's frame, where +Z looks out of the face, and places it
    /// turned by `yaw`.
    #[allow(clippy::too_many_arguments)]
    pub fn put(
        &mut self,
        m: &mut BuildingModel,
        bottom: &[DVec2],
        top: &[DVec2],
        y: [f64; 2],
        edge: f64,
        yaw: f64,
        stuff: Stuff,
    ) -> u32 {
        let n = (bottom.len() + top.len()) as f64;
        let mid = bottom.iter().chain(top).fold(DVec2::ZERO, |s, p| s + *p) / n;
        let b: Vec<DVec2> = bottom.iter().map(|p| *p - mid).collect();
        let t: Vec<DVec2> = top.iter().map(|p| *p - mid).collect();
        let h = y[1] - y[0];
        let q = |v: f64| (v * 1e4).round() as i64;
        let mut key: Vec<i64> = b.iter().chain(&t).flat_map(|p| [q(p.x), q(p.y)]).collect();
        key.extend([q(h), q(edge), stuff as i64]);
        let shape = *self
            .0
            .entry(key)
            .or_insert_with(|| m.shape(loft_stone(&b, &t, 0.0, h, edge), stuff));
        let at = bevy_math::DMat3::from_rotation_y(yaw) * v3(mid.x, y[0], -mid.y);
        m.stand(shape, at, yaw)
    }
}

impl Tower<'_> {
    /// Lays the course from `y0` to `y1`. `k` decides which walls run past the corners.
    /// `cuts[f]` are the openings of face `f` (0 looks along +Z, then +X, -Z, -X).
    pub fn course(
        &self,
        m: &mut BuildingModel,
        shapes: &mut StoneShapes,
        k: usize,
        y: [f64; 2],
        cuts: &[CourseCuts; 4],
    ) {
        let j = self.joint * 0.5;
        let (o0, o1) = ((self.outer)(y[0]), (self.outer)(y[1] - j));
        let (i0, i1) = ((self.inner)(y[0]), (self.inner)(y[1] - j));
        for f in 0..4 {
            let yaw = f as f64 * FRAC_PI_2;
            let long = (k + f) % 2 == 0;
            let thick = o0 - i0;
            let fc = self.facing;
            // (depth from outside at bottom, at top), ends of the run at bottom and top, stuff,
            // stone length. Long walls run past the corners; the facing of the short ones closes
            // the corner behind the long facing.
            let layers: Vec<([f64; 2], [f64; 2], [f64; 2], Stuff, f64)> = if thick > fc * 1.6 {
                let (fe, be) = if long {
                    ([o0, o1], [o0 - fc, o1 - fc])
                } else {
                    ([o0 - fc, o1 - fc], [i0, i1])
                };
                vec![
                    ([0.0, fc], [0.0, fc], fe, self.stuff, self.stone),
                    ([fc, o0 - i0], [fc, o1 - i1], be, self.backing, self.stone * 0.8),
                ]
            } else {
                let e = if long { [o0, o1] } else { [i0, i1] };
                vec![([0.0, o0 - i0], [0.0, o1 - i1], e, self.stuff, self.stone)]
            };
            for (li, (d0, d1, ends, stuff, len)) in layers.into_iter().enumerate() {
                let (end0, end1) = (ends[0] - j, ends[1] - j);
                // pieces of the run between holes
                let mut parts: Vec<[f64; 2]> = Vec::new();
                let mut holes = cuts[f].holes.clone();
                holes.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let mut at = -end0;
                for h in &holes {
                    if h[0] - at > 0.05 {
                        parts.push([at, h[0]]);
                    }
                    at = at.max(h[1]);
                }
                if end0 - at > 0.05 {
                    parts.push([at, end0]);
                }
                for [a, b] in parts {
                    // joints, staggered course by course and layer by layer
                    let l = b - a;
                    let n = (l / len).round().max(1.0) as usize;
                    let step = l / n as f64;
                    let mut cut = vec![a];
                    if (k + li) % 2 == 0 || n < 2 {
                        cut.extend((1..n).map(|i| a + step * i as f64));
                    } else {
                        cut.push(a + step * 0.5);
                        cut.extend((1..n).map(|i| a + step * (i as f64 + 0.5)));
                    }
                    cut.push(b);
                    // lintels: no joint inside a span laid whole
                    cut.retain(|c| {
                        *c == a
                            || *c == b
                            || !cuts[f].whole.iter().any(|w| *c > w[0] + 0.01 && *c < w[1] - 0.01)
                    });
                    for w in cut.windows(2) {
                        let (u0, u1) = (w[0] + j, w[1] - j);
                        // an end that is the corner of the run leans with the wall
                        let lean0 = (w[0] - -end0).abs() < 1e-9;
                        let lean1 = (w[1] - end0).abs() < 1e-9;
                        let plan = |o: f64, d: [f64; 2], e: f64| -> [DVec2; 4] {
                            let ua = if lean0 { -e } else { u0 };
                            let ub = if lean1 { e } else { u1 };
                            let (zo, zi) = (o - d[0] - if d[0] > 0.0 { j } else { 0.0 }, o - d[1]);
                            [v2(ua, -zo), v2(ub, -zo), v2(ub, -zi), v2(ua, -zi)]
                        };
                        let bottom = plan(o0, d0, end0);
                        let top = plan(o1, d1, end1);
                        shapes.put(m, &bottom, &top, [y[0], y[1] - self.joint], self.edge, yaw, stuff);
                    }
                }
            }
        }
    }
}

/// The four outer faces of a rectangle in plan with their lengths along: +Z, +X, -Z, -X.
pub fn rect_faces(hx: f64, hz: f64) -> [(crate::classical_wall::Face, f64); 4] {
    use crate::classical_wall::Face;
    [
        (Face::Flat { origin: v3(0.0, 0.0, hz), out: DVec3::Z }, hx),
        (Face::Flat { origin: v3(hx, 0.0, 0.0), out: DVec3::X }, hz),
        (Face::Flat { origin: v3(0.0, 0.0, -hz), out: DVec3::NEG_Z }, hx),
        (Face::Flat { origin: v3(-hx, 0.0, 0.0), out: DVec3::NEG_X }, hz),
    ]
}

/// Walls of ashlar round a rectangle, the walls along X running past the corners. `holes[f]`
/// are the openings of face `f` in the order of [`rect_faces`].
pub fn rect_walls(
    m: &mut BuildingModel,
    b: &mut crate::classical_wall::Blocks,
    h: DVec2,
    y: [f64; 2],
    holes: &[Vec<crate::classical_wall::Hole>; 4],
    s: &crate::classical_wall::AshlarSpec,
) {
    for (i, (f, e)) in rect_faces(h.x, h.y).into_iter().enumerate() {
        let e = if i % 2 == 0 { e } else { e - s.thick };
        crate::classical_wall::ashlar(m, b, &f, [-e, e], y, &holes[i], s);
    }
}

/// Level slabs over a rectangle, laid in a grid near `size`.
pub fn slabs(m: &mut BuildingModel, lo: DVec2, hi: DVec2, y: [f64; 2], size: f64, edge: f64, stuff: Stuff) {
    let n = ((hi - lo) / size).round().max(DVec2::ONE);
    let e = (hi - lo) / n;
    let s = m.shape(
        crate::building_trim::soft_box(
            -v3(e.x * 0.5 - 0.0015, (y[1] - y[0]) * 0.5, e.y * 0.5 - 0.0015),
            v3(e.x * 0.5 - 0.0015, (y[1] - y[0]) * 0.5, e.y * 0.5 - 0.0015),
            edge,
        ),
        stuff,
    );
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            m.stand(
                s,
                v3(lo.x + e.x * (i as f64 + 0.5), (y[0] + y[1]) * 0.5, lo.y + e.y * (j as f64 + 0.5)),
                0.0,
            );
        }
    }
}

/// Stations along a closed rectangle run starting at (-hx, +hz) and going round through +X, as
/// [`crate::temple`] lays them: `front` columns on the X sides and `flank` on the Z sides.
pub fn rect_axes(hx: f64, hz: f64, front: u32, flank: u32, contraction: f64) -> Vec<f64> {
    let mut axes = Vec::new();
    let mut from = 0.0;
    for (n, l) in [(front, 2.0 * hx), (flank, 2.0 * hz), (front, 2.0 * hx), (flank, 2.0 * hz)] {
        let a = crate::classical_run::column_axes(n, l, contraction);
        axes.extend(a[..a.len() - 1].iter().map(|x| x + from));
        from += l;
    }
    axes
}

/// Corners of a closed run round a rectangle at height `y`, as [`rect_axes`] counts it.
pub fn rect_run(hx: f64, hz: f64, y: f64) -> Vec<DVec3> {
    vec![v3(-hx, y, hz), v3(hx, y, hz), v3(hx, y, -hz), v3(-hx, y, -hz)]
}

/// Columns on the run through `pts` (on the floor) and a plain entablature over them, with a
/// frieze free for an inscription (no triglyphs whatever the order). Returns the top of the
/// cornice.
#[allow(clippy::too_many_arguments)]
pub fn columns_with_plain_frieze(
    m: &mut BuildingModel,
    pts: &[DVec3],
    closed: bool,
    axes: &[f64],
    column: &crate::classical_column::ColumnSpec,
    tall: f64,
    back: f64,
    stone: f64,
) -> f64 {
    use crate::classical_column::{column_shapes, stand_column};
    use crate::classical_run::{EntablatureSpec, entablature, press_stack, yaw_of};
    let run = crate::classical_run::Run::new(pts.to_vec(), closed);
    let shapes = column_shapes(m, column);
    let h = shapes.height;
    let mut y0 = 0.0;
    for &a in axes {
        let (p, o) = run.at(a);
        y0 = p.y;
        let ids = stand_column(m, &shapes, p, yaw_of(o), DVec3::ONE);
        press_stack(m, &ids);
    }
    let up = crate::classical_run::Run::new(pts.iter().map(|p| *p + DVec3::Y * h).collect(), closed);
    let st = up.stretches();
    let e = EntablatureSpec {
        order: column.order,
        diameter: column.diameter,
        tall,
        face: shapes.neck,
        back,
        stone,
        bearings: axes
            .iter()
            .copied()
            .filter(|a| !st.iter().any(|s| (s.from - a).abs() < 0.01 || (s.to - a).abs() < 0.01))
            .collect(),
        triglyphs: Vec::new(),
        crown: true,
        stuff: column.stuff,
    };
    entablature(m, &up, &e);
    y0 + h + e.height()
}
