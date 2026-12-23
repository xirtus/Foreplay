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
    let ring =
        |p: Vec<DVec2>, y: f64| -> Vec<DVec3> { p.iter().map(|q| v3(q.x, y, -q.y)).collect() };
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
                    (
                        [fc, o0 - i0],
                        [fc, o1 - i1],
                        be,
                        self.backing,
                        self.stone * 0.8,
                    ),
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
                            || !cuts[f]
                                .whole
                                .iter()
                                .any(|w| *c > w[0] + 0.01 && *c < w[1] - 0.01)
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
                        shapes.put(
                            m,
                            &bottom,
                            &top,
                            [y[0], y[1] - self.joint],
                            self.edge,
                            yaw,
                            stuff,
                        );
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
        (
            Face::Flat {
                origin: v3(0.0, 0.0, hz),
                out: DVec3::Z,
            },
            hx,
        ),
        (
            Face::Flat {
                origin: v3(hx, 0.0, 0.0),
                out: DVec3::X,
            },
            hz,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -hz),
                out: DVec3::NEG_Z,
            },
            hx,
        ),
        (
            Face::Flat {
                origin: v3(-hx, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            hz,
        ),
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
pub fn slabs(
    m: &mut BuildingModel,
    lo: DVec2,
    hi: DVec2,
    y: [f64; 2],
    size: f64,
    edge: f64,
    stuff: Stuff,
) {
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
                v3(
                    lo.x + e.x * (i as f64 + 0.5),
                    (y[0] + y[1]) * 0.5,
                    lo.y + e.y * (j as f64 + 0.5),
                ),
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
    for (n, l) in [
        (front, 2.0 * hx),
        (flank, 2.0 * hz),
        (front, 2.0 * hx),
        (flank, 2.0 * hz),
    ] {
        let a = crate::classical_run::column_axes(n, l, contraction);
        axes.extend(a[..a.len() - 1].iter().map(|x| x + from));
        from += l;
    }
    axes
}

/// Corners of a closed run round a rectangle at height `y`, as [`rect_axes`] counts it.
pub fn rect_run(hx: f64, hz: f64, y: f64) -> Vec<DVec3> {
    vec![
        v3(-hx, y, hz),
        v3(hx, y, hz),
        v3(hx, y, -hz),
        v3(-hx, y, -hz),
    ]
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
    let up =
        crate::classical_run::Run::new(pts.iter().map(|p| *p + DVec3::Y * h).collect(), closed);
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
            .filter(|a| {
                !st.iter()
                    .any(|s| (s.from - a).abs() < 0.01 || (s.to - a).abs() < 0.01)
            })
            .collect(),
        triglyphs: Vec::new(),
        crown: true,
        stuff: column.stuff,
    };
    entablature(m, &up, &e);
    y0 + h + e.height()
}

// ---------------------------------------------------------------------------------------------
// Closed solids, so a building can be taken apart piece by piece

type Key = [i64; 3];

fn key(p: [f32; 3]) -> Key {
    [
        (p[0] as f64 * 1e4).round() as i64,
        (p[1] as f64 * 1e4).round() as i64,
        (p[2] as f64 * 1e4).round() as i64,
    ]
}

/// Edges of `m` used by one triangle only, as (from, to) in the triangle's own order, with
/// vertices that share a place counted as one.
fn open_edges(m: &PieceMesh) -> Vec<(u32, u32)> {
    let k = |i: u32| key(m.vertices[i as usize].pos);
    let mut count: HashMap<(Key, Key), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        for e in 0..3 {
            let (a, b) = (k(t[e]), k(t[(e + 1) % 3]));
            if a != b {
                *count
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_default() += 1;
            }
        }
    }
    let mut out = Vec::new();
    for t in m.indices.chunks_exact(3) {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            let (ka, kb) = (k(a), k(b));
            if ka != kb && count[&if ka < kb { (ka, kb) } else { (kb, ka) }] == 1 {
                out.push((a, b));
            }
        }
    }
    out
}

/// True when `m` encloses its volume: every edge is crossed as often one way as the other, so
/// each part of it is a closed surface (two shells may touch along an edge).
pub fn is_closed(m: &PieceMesh) -> bool {
    let k = |i: u32| key(m.vertices[i as usize].pos);
    let mut count: HashMap<(Key, Key), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        for e in 0..3 {
            let (a, b) = (k(t[e]), k(t[(e + 1) % 3]));
            if a != b {
                *count
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_default() += if a < b { 1 } else { -1 };
            }
        }
    }
    count.values().all(|&c| c == 0)
}

/// Closes every open loop of `m` with a fan from its middle: the open ends of tubes and lathed
/// shapes, the seams where a hand meets a sleeve.
pub fn seal(m: &mut PieceMesh) {
    let open = open_edges(m);
    if open.is_empty() {
        return;
    }
    let k = |m: &PieceMesh, i: u32| key(m.vertices[i as usize].pos);
    // walk each loop backwards (to, from) so the lid faces the way the missing triangles would
    let mut next: HashMap<Key, u32> = HashMap::new();
    for &(a, b) in &open {
        next.insert(k(m, b), a);
    }
    let mut starts: Vec<(Key, u32)> = open.iter().map(|&(_, b)| (k(m, b), b)).collect();
    starts.sort_unstable();
    let mut seen = std::collections::HashSet::new();
    for (sk, s) in starts {
        if seen.contains(&sk) {
            continue;
        }
        let mut ring = vec![s];
        seen.insert(sk);
        let mut at = sk;
        while let Some(&n) = next.get(&at) {
            let nk = k(m, n);
            if nk == sk || !seen.insert(nk) || ring.len() > 100_000 {
                break;
            }
            ring.push(n);
            at = nk;
        }
        if ring.len() < 3 {
            continue;
        }
        let c = ring
            .iter()
            .map(|&i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)))
            .sum::<DVec3>()
            / ring.len() as f64;
        let ci = m.vertices.len() as u32;
        let mut v = m.vertices[ring[0] as usize];
        v.pos = c.as_vec3().to_array();
        v.edge = 0.0;
        m.vertices.push(v);
        for w in 0..ring.len() {
            m.indices.extend([ring[w], ring[(w + 1) % ring.len()], ci]);
        }
    }
}

/// A sheet given its thickness: the surface `m`, the same moved `thick` inwards against its
/// normals, and walls round its edges. Turns cast or beaten metal skins and carved grooves into
/// closed solids with the weight of the real sheet. Where more than two triangles meet on an edge
/// the sheet is split there, and each part is closed by itself.
pub fn solidify(m: &PieceMesh, thick: f64) -> PieceMesh {
    let k = |i: u32| key(m.vertices[i as usize].pos);
    let tris: Vec<[u32; 3]> = m
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .filter(|t| k(t[0]) != k(t[1]) && k(t[1]) != k(t[2]) && k(t[0]) != k(t[2]))
        .collect();
    let mut users: HashMap<(Key, Key), Vec<usize>> = HashMap::new();
    for (n, t) in tris.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (k(t[e]), k(t[(e + 1) % 3]));
            users
                .entry(if a < b { (a, b) } else { (b, a) })
                .or_default()
                .push(n);
        }
    }
    // parts: triangles joined across edges that exactly two of them share
    let mut root: Vec<usize> = (0..tris.len()).collect();
    fn find(r: &mut Vec<usize>, mut x: usize) -> usize {
        while r[x] != x {
            r[x] = r[r[x]];
            x = r[x];
        }
        x
    }
    let mut pairs: Vec<&Vec<usize>> = users.values().filter(|u| u.len() == 2).collect();
    pairs.sort_unstable();
    for u in pairs {
        let (a, b) = (find(&mut root, u[0]), find(&mut root, u[1]));
        if a != b {
            root[a.max(b)] = a.min(b);
        }
    }
    let mut parts: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for n in 0..tris.len() {
        let r = find(&mut root, n);
        parts.entry(r).or_default().push(n);
    }
    // one normal per place, so neighbouring sheets cut from one surface meet inside too
    let mut nrm: HashMap<Key, DVec3> = HashMap::new();
    let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    for t in &tris {
        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        for &i in t {
            *nrm.entry(k(i)).or_default() += n;
        }
    }
    let mut out = PieceMesh::default();
    for part in parts.values() {
        let mut map: HashMap<Key, u32> = HashMap::new();
        let base = out.vertices.len() as u32;
        let mut sub: Vec<[u32; 3]> = Vec::new();
        let mut verts = Vec::new();
        for &n in part {
            let t = tris[n];
            sub.push(t.map(|i| {
                *map.entry(k(i)).or_insert_with(|| {
                    verts.push(m.vertices[i as usize]);
                    (verts.len() - 1) as u32
                })
            }));
        }
        let nv = verts.len() as u32;
        out.vertices.extend(verts.iter().copied());
        for v in &verts {
            let n = nrm
                .get(&key(v.pos))
                .copied()
                .unwrap_or(DVec3::Y)
                .normalize_or_zero();
            let mut w = *v;
            w.pos = (DVec3::from(v.pos.map(f64::from)) - n * thick)
                .as_vec3()
                .to_array();
            w.normal = (-n).as_vec3().to_array();
            out.vertices.push(w);
        }
        let mut count: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &sub {
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        for t in &sub {
            out.indices.extend([base + t[0], base + t[1], base + t[2]]);
            out.indices
                .extend([base + nv + t[0], base + nv + t[2], base + nv + t[1]]);
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                if count[&(a.min(b), a.max(b))] == 1 {
                    let (a, b, ai, bi) = (base + a, base + b, base + nv + a, base + nv + b);
                    out.indices.extend([a, ai, b, b, ai, bi]);
                }
            }
        }
    }
    out
}

/// Turns the triangles of a closed but badly wound mesh so each edge is crossed once each way and
/// the surface faces out.
pub fn orient(m: &mut PieceMesh) {
    let k = |m: &PieceMesh, i: u32| key(m.vertices[i as usize].pos);
    let n = m.indices.len() / 3;
    let mut users: HashMap<(Key, Key), Vec<usize>> = HashMap::new();
    for t in 0..n {
        for e in 0..3 {
            let (a, b) = (
                k(m, m.indices[3 * t + e]),
                k(m, m.indices[3 * t + (e + 1) % 3]),
            );
            if a != b {
                users
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_default()
                    .push(t);
            }
        }
    }
    // does triangle t run from a to b?
    let runs = |m: &PieceMesh, t: usize, a: Key, b: Key| {
        (0..3).any(|e| k(m, m.indices[3 * t + e]) == a && k(m, m.indices[3 * t + (e + 1) % 3]) == b)
    };
    let mut done = vec![false; n];
    for start in 0..n {
        if done[start] {
            continue;
        }
        done[start] = true;
        let mut part = vec![start];
        let mut queue = vec![start];
        while let Some(t) = queue.pop() {
            for e in 0..3 {
                let (a, b) = (
                    k(m, m.indices[3 * t + e]),
                    k(m, m.indices[3 * t + (e + 1) % 3]),
                );
                let Some(u) = users.get(&if a < b { (a, b) } else { (b, a) }) else {
                    continue;
                };
                if u.len() != 2 {
                    continue;
                }
                let o = if u[0] == t { u[1] } else { u[0] };
                if done[o] {
                    continue;
                }
                if runs(m, o, a, b) {
                    m.indices.swap(3 * o + 1, 3 * o + 2);
                }
                done[o] = true;
                part.push(o);
                queue.push(o);
            }
        }
        let p = |m: &PieceMesh, i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
        let vol: f64 = part
            .iter()
            .map(|&t| {
                p(m, m.indices[3 * t])
                    .dot(p(m, m.indices[3 * t + 1]).cross(p(m, m.indices[3 * t + 2])))
            })
            .sum();
        if vol < 0.0 {
            for &t in &part {
                m.indices.swap(3 * t + 1, 3 * t + 2);
            }
        }
    }
}

/// Seals every shape of `m` that is still open, finest level and the rest.
pub fn seal_model(m: &mut BuildingModel) {
    for s in &mut m.shapes {
        for l in &mut s.lods {
            if !is_closed(&l.mesh) {
                seal(&mut l.mesh);
            }
            if !is_closed(&l.mesh) {
                orient(&mut l.mesh);
            }
            if !is_closed(&l.mesh) {
                // tangled kit surfaces: keep the look, make it a thin cast shell
                let span = (s.hi - s.lo).min_element().max(0.01);
                l.mesh = solidify(&l.mesh, (span * 0.08).clamp(0.003, 0.02));
            }
            if !is_closed(&l.mesh) {
                // still knotted (several sheets through one edge): its convex hull
                if let Some(h) = hull_mesh(&l.mesh) {
                    l.mesh = h;
                }
            }
        }
    }
}

/// A box laid as a grid of blocks no larger than `size` each way: fill, footings, platforms.
pub fn blocks(m: &mut BuildingModel, lo: DVec3, hi: DVec3, size: DVec3, bevel: f64, stuff: Stuff) {
    let n = ((hi - lo) / size).ceil().max(DVec3::ONE);
    let e = (hi - lo) / n;
    let (nx, ny, nz) = (n.x as usize, n.y as usize, n.z as usize);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let a = lo + e * DVec3::new(i as f64, j as f64, k as f64);
                m.block(a, a + e, bevel, stuff);
            }
        }
    }
}

/// The part of the polygon `poly` (plan x, z) inside the box `lo`..`hi`.
fn clip_rect(poly: &[DVec2], lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    let mut out = poly.to_vec();
    let edges: [(usize, f64, bool); 4] = [
        (0, lo.x, true),
        (0, hi.x, false),
        (1, lo.y, true),
        (1, hi.y, false),
    ];
    for (axis, at, keep_above) in edges {
        let inside = |p: DVec2| {
            if keep_above {
                p[axis] >= at
            } else {
                p[axis] <= at
            }
        };
        let input = std::mem::take(&mut out);
        for i in 0..input.len() {
            let (a, b) = (input[i], input[(i + 1) % input.len()]);
            let (ia, ib) = (inside(a), inside(b));
            if ia {
                out.push(a);
            }
            if ia != ib {
                let t = (at - a[axis]) / (b[axis] - a[axis]);
                out.push(a + (b - a) * t);
            }
        }
        if out.len() < 3 {
            return Vec::new();
        }
    }
    out
}

/// A body of fill or concrete with the plan `poly` (x, z, either winding) from `y[0]` to `y[1]`,
/// laid as upright blocks of a grid of `size`.
pub fn fill_cells(m: &mut BuildingModel, poly: &[DVec2], y: [f64; 2], size: f64, stuff: Stuff) {
    let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
    for p in poly {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let n = ((hi - lo) / size).ceil().max(DVec2::ONE);
    let e = (hi - lo) / n;
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            let a = lo + e * DVec2::new(i as f64, j as f64);
            let mut c = clip_rect(poly, a, a + e);
            if c.len() < 3 {
                continue;
            }
            let area: f64 = (0..c.len())
                .map(|k| {
                    let (p, q) = (c[k], c[(k + 1) % c.len()]);
                    p.x * q.y - q.x * p.y
                })
                .sum();
            if area.abs() < 1e-3 {
                continue;
            }
            // counter-clockwise seen from above (x, -z)
            if area > 0.0 {
                c.reverse();
            }
            let ring =
                |h: f64| -> Vec<DVec3> { c.iter().map(|p| DVec3::new(p.x, h, p.y)).collect() };
            let (r0, r1) = (ring(y[0]), ring(y[1]));
            let mut mesh = skin(&[r0.clone(), r1.clone()], true);
            join(&mut mesh, &lid(&r1, DVec3::Y));
            join(&mut mesh, &lid(&r0, -DVec3::Y));
            if !is_closed(&mesh) {
                orient(&mut mesh);
            }
            m.once(mesh, stuff);
        }
    }
}

/// The convex hull of a mesh as a closed piece, faceted.
fn hull_mesh(m: &PieceMesh) -> Option<PieceMesh> {
    let pts: Vec<DVec3> = m
        .vertices
        .iter()
        .map(|v| DVec3::from(v.pos.map(f64::from)))
        .collect();
    let h = crate::convex_hull::ConvexHull::build(&pts, 1e-4)?;
    let mut out = PieceMesh::default();
    for t in &h.tris {
        let [a, b, c] = t.map(|i| h.points[i as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        let base = out.vertices.len() as u32;
        for p in [a, b, c] {
            out.vertices.push(crate::building_pieces::PieceVertex {
                pos: p.as_vec3().to_array(),
                normal: n.as_vec3().to_array(),
                uv: [p.x as f32, p.y as f32],
                edge: 0.0,
            });
        }
        out.indices.extend([base, base + 1, base + 2]);
    }
    Some(out)
}

/// The floors and columns inside a block of building: over the plan `a`..`b`, a slab of `thick`
/// at each of `levels[1..]` laid in bays of about `bay`, a square column of `col` under the middle
/// of every bay on each storey, and footings from `ground` up to `levels[0]`. What carries the
/// floors of a masonry building whose rooms are not drawn. With `roofed` false the last slab is
/// left to the recipe; `stuff` is what the columns and slabs are made of. A round `hole` (centre,
/// radius) is left open above the first floor, for a rotunda whose own wall fills its edge.
#[allow(clippy::too_many_arguments)]
fn hole_bays(a: DVec2, e: DVec2, n: DVec2, c: DVec2, r: f64) -> [usize; 4] {
    let i0 = ((c.x - r - a.x) / e.x).floor().max(0.0) as usize;
    let i1 = (((c.x + r - a.x) / e.x).ceil() as usize).min(n.x as usize);
    let j0 = ((c.y - r - a.y) / e.y).floor().max(0.0) as usize;
    let j1 = (((c.y + r - a.y) / e.y).ceil() as usize).min(n.y as usize);
    [i0, i1, j0, j1]
}

/// Slabs over `a`..`b` in `n` bays, from `y[0]` to `y[1]`, with an optional round hole (centre,
/// radius) whose edge is laid as cut slabs to the circle.
pub fn slab_bays(
    m: &mut BuildingModel,
    a: DVec2,
    b: DVec2,
    n: DVec2,
    y: [f64; 2],
    stuff: Stuff,
    hole: Option<(DVec2, f64)>,
) {
    let e = (b - a) / n;
    let at = |i: usize, j: usize| a + e * DVec2::new(i as f64 + 0.5, j as f64 + 0.5);
    let cut = hole.map(|(c, r)| (c, r, hole_bays(a, e, n, c, r)));
    let skipped = |i: usize, j: usize| {
        cut.is_some_and(|(_, _, q)| (q[0]..q[1]).contains(&i) && (q[2]..q[3]).contains(&j))
    };
    let half = v3(e.x * 0.5 - 0.0015, (y[1] - y[0]) * 0.5, e.y * 0.5 - 0.0015);
    let sh = m.shape(crate::building_trim::soft_box(-half, half, 0.006), stuff);
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            if !skipped(i, j) {
                let p = at(i, j);
                m.stand(sh, v3(p.x, (y[0] + y[1]) * 0.5, p.y), 0.0);
            }
        }
    }
    // round the hole: the corners of the cut bays, laid to the circle
    if let Some((c, r, q)) = cut {
        let lo = a + e * DVec2::new(q[0] as f64, q[2] as f64);
        let hi = a + e * DVec2::new(q[1] as f64, q[3] as f64);
        for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
            let corner = DVec2::new(
                if sx > 0.0 { hi.x } else { lo.x },
                if sz > 0.0 { hi.y } else { lo.y },
            );
            let mut poly: Vec<DVec2> = (0..=12)
                .map(|t| {
                    let ang = FRAC_PI_2 * f64::from(t) / 12.0;
                    c + DVec2::new(sx * ang.cos(), sz * ang.sin()) * r
                })
                .collect();
            poly.extend([DVec2::new(c.x, corner.y), corner, DVec2::new(corner.x, c.y)]);
            fill_cells(m, &poly, y, e.max_element() * 1.0001, stuff);
        }
    }
}

pub fn frame(
    m: &mut BuildingModel,
    a: DVec2,
    b: DVec2,
    levels: &[f64],
    thick: f64,
    bay: f64,
    col: f64,
    ground: f64,
    stuff: Stuff,
    roofed: bool,
    hole: Option<(DVec2, f64)>,
) {
    let n = ((b - a) / bay).ceil().max(DVec2::ONE);
    let e = (b - a) / n;
    let at = |i: usize, j: usize| a + e * DVec2::new(i as f64 + 0.5, j as f64 + 0.5);
    let bears = m.bears;
    m.bears = true;
    if levels[0] > ground + 0.01 {
        for i in 0..n.x as usize {
            for j in 0..n.y as usize {
                let p = at(i, j);
                m.block(
                    v3(p.x - col, ground, p.y - col),
                    v3(p.x + col, levels[0], p.y + col),
                    0.01,
                    stuff,
                );
            }
        }
    }
    let last = levels.len() - 2;
    for (l, w) in levels.windows(2).enumerate() {
        let slab = l < last || roofed;
        let top = if slab { w[1] - thick } else { w[1] };
        let open = hole.filter(|_| l > 0);
        let cut = open.map(|(c, r)| (c, r, hole_bays(a, e, n, c, r)));
        for i in 0..n.x as usize {
            for j in 0..n.y as usize {
                let p = at(i, j);
                if cut.is_some_and(|(c, r, _)| p.distance(c) < r + col) {
                    continue;
                }
                m.block(
                    v3(p.x - col * 0.5, w[0], p.y - col * 0.5),
                    v3(p.x + col * 0.5, top, p.y + col * 0.5),
                    0.01,
                    stuff,
                );
            }
        }
        if slab {
            slab_bays(m, a, b, n, [top, w[1]], stuff, open);
        }
    }
    m.bears = bears;
}

/// One storey between each two of `inner` floor levels (the lowest and highest piece close the
/// list), on the model's whole plan, and every piece given the storey its middle stands in.
pub fn storeys(m: &mut BuildingModel, inner: &[f64]) {
    let Some((lo, hi)) = m.bounds() else { return };
    let mut levels = vec![lo.y];
    levels.extend(inner.iter().copied().filter(|&l| l > lo.y && l < hi.y));
    levels.push(hi.y);
    // (x, -z) anticlockwise
    let outline = vec![
        DVec2::new(lo.x, -hi.z),
        DVec2::new(hi.x, -hi.z),
        DVec2::new(hi.x, -lo.z),
        DVec2::new(lo.x, -lo.z),
    ];
    // a storey the recipe drew itself at that level keeps its own plan
    let drawn = std::mem::take(&mut m.storeys);
    for w in levels.windows(2) {
        let own = drawn.iter().find(|s| (s.elevation - w[0]).abs() < 0.05);
        m.storeys.push(crate::building_model::Storey {
            outline: own.map_or_else(|| outline.clone(), |s| s.outline.clone()),
            holes: own.map_or_else(Vec::new, |s| s.holes.clone()),
            elevation: w[0],
            height: w[1] - w[0],
        });
    }
    let boxes = m.boxes();
    for (p, b) in m.pieces.iter_mut().zip(&boxes) {
        p.storey = levels[1..levels.len() - 1]
            .iter()
            .filter(|&&l| b.center.y >= l)
            .count() as u16;
    }
}
