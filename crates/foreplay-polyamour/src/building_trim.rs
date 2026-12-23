// SPDX-License-Identifier: MPL-2.0
//! Joinery, mouldings and ironwork for buildings (`foreplay-polyamour::building_trim`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Small solids with softened edges, sizes in metres. Unlike the shell code these parts live in
//! a Y-up frame seen from outside: x to the right, y up, z out of the wall. The wall face is
//! `z = 0` and an opening stands on `y = 0` with its middle at `x = 0`.

use crate::building_mesh::triangulate_region;
use crate::building_openings::{OpeningHead, inset_outline, opening_outline};
use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::{DVec2, DVec3};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Material of a part of a window, door or dormer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrimPart {
    Joinery,
    DoorLeaf,
    Glass,
    Brass,
    Stone,
}

pub type TrimParts = Vec<(TrimPart, PieceMesh)>;

fn vert(m: &mut PieceMesh, p: DVec3, n: DVec3, uv: DVec2, edge: f64) -> u32 {
    m.vertices.push(PieceVertex {
        pos: p.as_vec3().to_array(),
        normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
        uv: uv.as_vec2().to_array(),
        edge: edge as f32,
    });
    (m.vertices.len() - 1) as u32
}

/// Adds triangles turned so that they face along their vertex normals.
fn tri(m: &mut PieceMesh, t: [u32; 3]) {
    let v = t.map(|i| m.vertices[i as usize]);
    let p = v.map(|v| DVec3::from(v.pos.map(f64::from)));
    let n = v
        .iter()
        .fold(DVec3::ZERO, |s, v| s + DVec3::from(v.normal.map(f64::from)));
    let c = (p[1] - p[0]).cross(p[2] - p[0]);
    if c.length_squared() < 1e-18 {
        return;
    }
    m.indices.extend(if c.dot(n) >= 0.0 {
        t
    } else {
        [t[0], t[2], t[1]]
    });
}

fn quad(m: &mut PieceMesh, q: [u32; 4]) {
    tri(m, [q[0], q[1], q[2]]);
    tri(m, [q[0], q[2], q[3]]);
}

/// Appends `b` to `a`.
pub fn join(a: &mut PieceMesh, b: &PieceMesh) {
    let k = a.vertices.len() as u32;
    a.vertices.extend_from_slice(&b.vertices);
    a.indices.extend(b.indices.iter().map(|i| i + k));
}

/// Moves a mesh.
pub fn shifted(mut m: PieceMesh, by: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
    }
    m
}

/// Box between two corners with rounded edges.
pub fn soft_box(lo: DVec3, hi: DVec3, bevel: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (c, h) = ((lo + hi) * 0.5, (hi - lo).abs() * 0.5);
    let b = bevel.min(h.min_element() * 0.45);
    // three corners' worth of points per corner, one on each face
    let mut id = [[0u32; 3]; 8];
    for (i, ids) in id.iter_mut().enumerate() {
        let s = DVec3::new(
            if i & 1 == 0 { -1.0 } else { 1.0 },
            if i & 2 == 0 { -1.0 } else { 1.0 },
            if i & 4 == 0 { -1.0 } else { 1.0 },
        );
        for (a, slot) in ids.iter_mut().enumerate() {
            let mut e = DVec3::splat(b);
            e[a] = 0.0;
            let mut n = DVec3::ZERO;
            n[a] = s[a];
            let p = c + s * (h - e);
            *slot = vert(&mut m, p, n, DVec2::new(p.x + p.z, p.y), 0.5);
        }
    }
    for a in 0..3 {
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        for s in 0..2usize {
            let k = |p: usize, q: usize| id[(s << a) | (p << u) | (q << v)][a];
            quad(&mut m, [k(0, 0), k(1, 0), k(1, 1), k(0, 1)]);
        }
        // four edges along axis a
        for p in 0..2usize {
            for q in 0..2usize {
                let k = |e: usize, f: usize| id[(e << a) | (p << u) | (q << v)][f];
                quad(&mut m, [k(0, u), k(1, u), k(1, v), k(0, v)]);
            }
        }
    }
    for ids in id {
        tri(&mut m, ids);
    }
    m
}

/// Sweeps a moulding along a path. The profile is `(out, up)`, listed so that the visible side is
/// to its left going up; "out" points to the right of the path seen from above for a path that runs
/// anticlockwise in plan. Corners are mitred, ends of an open path are closed.
pub fn sweep(profile: &[DVec2], path: &[DVec3], up: DVec3, closed: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = path.len();
    if profile.len() < 2 || n < 2 {
        return m;
    }
    // a profile that stops at the wall gets its back, so that the moulding is a solid
    let mut whole = profile.to_vec();
    if profile.len() > 2 && profile[0].distance(profile[profile.len() - 1]) > 1e-9 {
        whole.push(profile[0]);
    }
    let last = profile.len() - 1;
    let segs = if closed { n } else { n - 1 };
    let dir = |i: usize| (path[(i + 1) % n] - path[i % n]).normalize_or_zero();
    let outs: Vec<DVec3> = (0..n)
        .map(|i| {
            let a = if i > 0 || closed {
                dir((i + n - 1) % n)
            } else {
                dir(0)
            };
            let b = if i < n - 1 || closed { dir(i) } else { a };
            let (na, nb) = (
                a.cross(up).normalize_or_zero(),
                b.cross(up).normalize_or_zero(),
            );
            (na + nb) / (1.0 + na.dot(nb)).max(0.2)
        })
        .collect();
    let mut run = 0.0;
    for w in 0..segs {
        let (i, j) = (w, (w + 1) % n);
        let out = dir(i).cross(up).normalize_or_zero();
        let len = path[i].distance(path[j]);
        let mut along = 0.0;
        // normals are shared between profile segments that nearly line up
        let seg_n: Vec<DVec2> = whole
            .windows(2)
            .map(|p| {
                let d = (p[1] - p[0]).normalize_or_zero();
                DVec2::new(d.y, -d.x)
            })
            .collect();
        for (k, p) in whole.windows(2).enumerate() {
            let soft = |a: DVec2, b: DVec2| {
                if a.dot(b) > 0.7 {
                    (a + b).normalize_or(b)
                } else {
                    b
                }
            };
            let n0 = if k > 0 && k != last {
                soft(seg_n[k - 1], seg_n[k])
            } else {
                seg_n[k]
            };
            let n1 = if k + 1 < last {
                soft(seg_n[k + 1], seg_n[k])
            } else {
                seg_n[k]
            };
            let at = |c: usize, q: DVec2| path[c] + outs[c] * q.x + up * q.y;
            let nn = |q: DVec2| out * q.x + up * q.y;
            let l = p[0].distance(p[1]);
            let q = [
                vert(&mut m, at(i, p[0]), nn(n0), DVec2::new(run, along), 0.3),
                vert(
                    &mut m,
                    at(j, p[0]),
                    nn(n0),
                    DVec2::new(run + len, along),
                    0.3,
                ),
                vert(
                    &mut m,
                    at(j, p[1]),
                    nn(n1),
                    DVec2::new(run + len, along + l),
                    0.3,
                ),
                vert(&mut m, at(i, p[1]), nn(n1), DVec2::new(run, along + l), 0.3),
            ];
            quad(&mut m, q);
            along += l;
        }
        run += len;
    }
    if !closed {
        for (e, s) in [(0, -1.0), (n - 1, 1.0)] {
            let nor = dir(if e == 0 { 0 } else { n - 2 }) * s;
            let mut loop_: Vec<DVec2> = profile.to_vec();
            loop_.dedup_by(|a, b| a.distance(*b) < 1e-9);
            if loop_[0].distance(loop_[loop_.len() - 1]) < 1e-9 {
                loop_.pop();
            }
            if loop_.len() < 3 {
                continue;
            }
            let mut order: Vec<usize> = (0..loop_.len()).collect();
            let twice: f64 = (0..loop_.len())
                .map(|i| loop_[i].perp_dot(loop_[(i + 1) % loop_.len()]))
                .sum();
            if twice < 0.0 {
                order.reverse();
            }
            let ring: Vec<DVec2> = order.iter().map(|&i| loop_[i]).collect();
            let ids: Vec<u32> = ring
                .iter()
                .map(|q| vert(&mut m, path[e] + outs[e] * q.x + up * q.y, nor, *q, 0.4))
                .collect();
            for t in triangulate_region(&[ring]) {
                let t = t.map(|i| ids[i as usize]);
                let p = t.map(|i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)));
                if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() < 1e-18 {
                    m.indices.extend(t);
                } else {
                    tri(&mut m, t);
                }
            }
        }
    }
    m
}

/// Cuts the path of a moulding into the stones a mason would set: a stone at every corner that
/// turns it with an arm of half a stone either way, and stones of about `length` between them.
/// `joint` is the gap between neighbours. [`sweep`] each path to get the stones.
pub fn stone_paths(path: &[DVec3], length: f64, joint: f64) -> Vec<Vec<DVec3>> {
    let mut out = Vec::new();
    let legs = path.len().saturating_sub(1);
    let gap = joint * 0.5;
    let mut corner: Option<DVec3> = None;
    for w in 0..legs {
        let (a, b) = (path[w], path[w + 1]);
        let (len, d) = (a.distance(b), (b - a).normalize_or_zero());
        let turned = |arm: bool| {
            if arm {
                (length * 0.5).min(len / 3.0)
            } else {
                0.0
            }
        };
        let (from, to) = (turned(w > 0), len - turned(w + 1 < legs));
        if let Some(start) = corner.take() {
            out.push(vec![start, a, a + d * (from - gap)]);
        }
        let n = ((to - from) / length).round().max(1.0);
        for k in 0..n as usize {
            let at = |i: usize| from + (to - from) * i as f64 / n;
            let first = w == 0 && k == 0;
            let last = w + 1 == legs && k + 1 == n as usize;
            out.push(vec![
                a + d * (at(k) + if first { 0.0 } else { gap }),
                a + d * (at(k + 1) - if last { 0.0 } else { gap }),
            ]);
        }
        if w + 1 < legs {
            corner = Some(a + d * (to + gap));
        }
    }
    out
}

/// Cuts a mesh into the cells of a grid with this cell size, starting at the mesh's low corner.
/// Cuts are left open, so this suits thin sheets such as the mortar behind bricks.
pub fn cut_to_cells(m: &PieceMesh, cell: DVec3) -> Vec<PieceMesh> {
    let mut low = DVec3::INFINITY;
    for v in &m.vertices {
        low = low.min(v.pos.map(f64::from).into());
    }
    let mut cells: BTreeMap<[i64; 3], PieceMesh> = BTreeMap::new();
    for t in m.indices.chunks_exact(3) {
        let mut todo = vec![[0, 1, 2].map(|k| m.vertices[t[k] as usize]).to_vec()];
        for ax in 0..3 {
            todo = todo
                .into_iter()
                .flat_map(|poly| cut_across(poly, ax, low[ax], cell[ax]))
                .collect();
        }
        for poly in todo {
            let mid = |ax: usize| {
                poly.iter().map(|v| f64::from(v.pos[ax])).sum::<f64>() / poly.len() as f64
            };
            let key = [0, 1, 2].map(|k| ((mid(k) - low[k]) / cell[k]).floor() as i64);
            let out = cells.entry(key).or_default();
            let first = out.vertices.len() as u32;
            let n = poly.len() as u32;
            out.vertices.extend(poly);
            for k in 1..n - 1 {
                out.indices.extend([first, first + k, first + k + 1]);
            }
        }
    }
    cells.into_values().collect()
}

/// Splits a convex polygon at every multiple of `cell` above `low` along one axis.
fn cut_across(poly: Vec<PieceVertex>, ax: usize, low: f64, cell: f64) -> Vec<Vec<PieceVertex>> {
    let at = |v: &PieceVertex| f64::from(v.pos[ax]);
    let (lo, hi) = poly.iter().fold((f64::MAX, f64::MIN), |(a, b), v| {
        (a.min(at(v)), b.max(at(v)))
    });
    let (from, to) = ((lo - low + 1e-6) / cell, (hi - low - 1e-6) / cell);
    let mut rest = poly;
    let mut out = Vec::new();
    for k in from.floor() as i64 + 1..=to.floor() as i64 {
        let plane = low + k as f64 * cell;
        let (mut under, mut over) = (Vec::new(), Vec::new());
        for i in 0..rest.len() {
            let (a, b) = (rest[i], rest[(i + 1) % rest.len()]);
            let (da, db) = (at(&a) - plane, at(&b) - plane);
            if da <= 0.0 {
                under.push(a);
            }
            if da >= 0.0 {
                over.push(a);
            }
            if da * db < 0.0 {
                let f = (da / (da - db)) as f32;
                let mix = |x: f32, y: f32| x + (y - x) * f;
                let v = PieceVertex {
                    pos: [0, 1, 2].map(|c| mix(a.pos[c], b.pos[c])),
                    normal: [0, 1, 2].map(|c| mix(a.normal[c], b.normal[c])),
                    uv: [0, 1].map(|c| mix(a.uv[c], b.uv[c])),
                    edge: mix(a.edge, b.edge),
                };
                under.push(v);
                over.push(v);
            }
        }
        if under.len() > 2 {
            out.push(under);
        }
        rest = over;
    }
    if rest.len() > 2 {
        out.push(rest);
    }
    out
}

/// Round bar along a path.
pub fn tube(path: &[DVec3], radius: f64, sides: usize) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = path.len();
    if n < 2 {
        return m;
    }
    let dir = |i: usize| (path[(i + 1).min(n - 1)] - path[i.max(1) - 1]).normalize_or(DVec3::Y);
    let mut x = dir(0).any_orthonormal_vector();
    let mut rows: Vec<Vec<u32>> = Vec::new();
    let mut run = 0.0;
    for i in 0..n {
        let d = dir(i);
        x = (x - d * x.dot(d)).normalize_or_zero();
        let y = d.cross(x);
        if i > 0 {
            run += path[i].distance(path[i - 1]);
        }
        rows.push(
            (0..=sides)
                .map(|s| {
                    let a = TAU * s as f64 / sides as f64;
                    let o = x * a.cos() + y * a.sin();
                    vert(
                        &mut m,
                        path[i] + o * radius,
                        o,
                        DVec2::new(a * radius, run),
                        0.2,
                    )
                })
                .collect(),
        );
    }
    for w in rows.windows(2) {
        for s in 0..sides {
            quad(&mut m, [w[0][s], w[0][s + 1], w[1][s + 1], w[1][s]]);
        }
    }
    for (i, s) in [(0, -1.0), (n - 1, 1.0)] {
        let d = dir(i) * s;
        let c = vert(&mut m, path[i], d, DVec2::ZERO, 0.0);
        let ring: Vec<u32> = rows[i]
            .iter()
            .map(|&k| {
                let p = DVec3::from(m.vertices[k as usize].pos.map(f64::from));
                vert(&mut m, p, d, DVec2::ZERO, 0.5)
            })
            .collect();
        for w in ring.windows(2) {
            tri(&mut m, [w[0], w[1], c]);
        }
    }
    m
}

/// Turned shape about the Y axis through `at`; profile points are (radius, height), upwards on
/// the outside.
pub fn lathe(profile: &[DVec2], at: DVec3, sides: usize) -> PieceMesh {
    let mut m = PieceMesh::default();
    for p in profile.windows(2) {
        let d = (p[1] - p[0]).normalize_or_zero();
        let nor = DVec2::new(d.y, -d.x);
        let ring = |m: &mut PieceMesh, q: DVec2| -> Vec<u32> {
            (0..=sides)
                .map(|s| {
                    let a = TAU * s as f64 / sides as f64;
                    let o = DVec3::new(a.cos(), 0.0, a.sin());
                    vert(
                        m,
                        at + o * q.x + DVec3::Y * q.y,
                        o * nor.x + DVec3::Y * nor.y,
                        DVec2::new(a * q.x, q.y),
                        0.2,
                    )
                })
                .collect()
        };
        let (a, b) = (ring(&mut m, p[0]), ring(&mut m, p[1]));
        for s in 0..sides {
            quad(&mut m, [a[s], a[s + 1], b[s + 1], b[s]]);
        }
    }
    m
}

/// Closed plate with the outline `p` in the XY plane from `z0` to `z1`; the front has the bevel.
pub fn plate(p: &[DVec2], z0: f64, z1: f64, bevel: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = p.len();
    if n < 3 {
        return m;
    }
    let small = inset_outline(p, bevel);
    let ring = |m: &mut PieceMesh, q: &[DVec2], z: f64, k: DVec2| -> Vec<u32> {
        (0..n)
            .map(|i| {
                let a = (p[i] - p[(i + n - 1) % n]).normalize_or_zero();
                let b = (p[(i + 1) % n] - p[i]).normalize_or_zero();
                let o = -(a + b).perp().normalize_or_zero();
                vert(
                    m,
                    q[i].extend(z),
                    o.extend(0.0) * k.x + DVec3::Z * k.y,
                    q[i],
                    0.5,
                )
            })
            .collect()
    };
    let rows = [
        ring(&mut m, p, z0, DVec2::X),
        ring(&mut m, p, z1 - bevel, DVec2::X),
        ring(&mut m, &small, z1, DVec2::Y),
    ];
    for w in rows.windows(2) {
        for i in 0..n {
            let j = (i + 1) % n;
            quad(&mut m, [w[0][i], w[0][j], w[1][j], w[1][i]]);
        }
    }
    // flat triangles between points in a row stay, or the edges beside them would be open
    for t in triangulate_region(&[small]) {
        m.indices.extend(t.map(|i| rows[2][i as usize]));
    }
    let back = ring(&mut m, p, z0, -DVec2::Y);
    for t in triangulate_region(&[p.to_vec()]) {
        m.indices
            .extend([t[0], t[2], t[1]].map(|i| back[i as usize]));
    }
    m
}

/// Closed frame between `outer` and the same outline moved in by `width`, from `z0` to `z1`, with a
/// moulded inner edge `slope` wide.
pub fn frame_ring(outer: &[DVec2], width: f64, z0: f64, z1: f64, slope: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = outer.len();
    // outer edge, front, moulding, inner edge
    let rows: Vec<(Vec<DVec2>, f64)> = vec![
        (outer.to_vec(), z0),
        (outer.to_vec(), z1),
        (inset_outline(outer, width - slope), z1),
        (inset_outline(outer, width - slope * 0.7), z1 - slope * 0.35),
        (inset_outline(outer, width), z1 - slope),
        (inset_outline(outer, width), z0),
        // the back, against the wall
        (outer.to_vec(), z0),
    ];
    for i in 0..n {
        let j = (i + 1) % n;
        let e = (outer[j] - outer[i]).normalize_or_zero();
        let inn = e.perp().extend(0.0);
        for w in rows.windows(2) {
            let (a, b) = (w[0].0[i].extend(w[0].1), w[0].0[j].extend(w[0].1));
            let (c, d) = (w[1].0[j].extend(w[1].1), w[1].0[i].extend(w[1].1));
            let run = (d - a).dot(inn);
            let rise = w[1].1 - w[0].1;
            // faces out of the frame material
            let nor = -inn * rise + DVec3::Z * run;
            let q = [a, b, c, d]
                .map(|p| vert(&mut m, p, nor, DVec2::new(p.dot(e.extend(0.0)), p.z), 0.4));
            quad(&mut m, q);
        }
    }
    m
}

/// Height of a convex outline's top at `x`.
fn top_at(p: &[DVec2], x: f64) -> f64 {
    let n = p.len();
    (0..n)
        .filter_map(|i| {
            let (a, b) = (p[i], p[(i + 1) % n]);
            (a.x > b.x + 1e-9 && x <= a.x + 1e-9 && x >= b.x - 1e-9)
                .then(|| b.y + (a.y - b.y) * ((x - b.x) / (a.x - b.x)))
        })
        .fold(f64::MIN, f64::max)
}

/// Thickness of a pane.
const PANE: f64 = 0.004;

/// Sliding sash window filling an opening `w` by `h` from `z = back` inwards: box frame, two
/// sashes one behind the other, glazing bars and panes. `panes` is per sash.
pub fn sash_window(w: f64, h: f64, head: OpeningHead, panes: [u32; 2], back: f64) -> TrimParts {
    let mut wood = PieceMesh::default();
    let mut glass = PieceMesh::default();
    let o = opening_outline(0.0, 0.0, w, h, head, 20);
    join(&mut wood, &frame_ring(&o, 0.05, back - 0.17, back, 0.012));
    let inner = inset_outline(&o, 0.05);
    let (x0, x1, y0) = (inner[0].x, inner[1].x, inner[0].y);
    let spring = o[2].y.min(h);
    let mid = y0 + (spring - y0) * 0.52;
    let upper: Vec<DVec2> = [DVec2::new(x0, mid - 0.02), DVec2::new(x1, mid - 0.02)]
        .into_iter()
        .chain(inner[2..].iter().copied())
        .collect();
    let lower = vec![
        DVec2::new(x0, y0),
        DVec2::new(x1, y0),
        DVec2::new(x1, mid + 0.02),
        DVec2::new(x0, mid + 0.02),
    ];
    for (s, z, stile) in [(&upper, back - 0.035, 0.042), (&lower, back - 0.08, 0.05)] {
        join(&mut wood, &frame_ring(s, stile, z - 0.04, z, 0.012));
        let g = inset_outline(s, stile - 0.004);
        let (gx0, gx1, gy0) = (g[0].x, g[1].x, g[0].y);
        let gtop = g.iter().fold(f64::MIN, |a, p| a.max(p.y));
        let bar = |m: &mut PieceMesh, lo: DVec2, hi: DVec2| {
            join(
                m,
                &soft_box(lo.extend(z - 0.034), hi.extend(z - 0.004), 0.007),
            );
        };
        let nx = panes[0].max(1);
        for i in 1..nx {
            let x = gx0 + (gx1 - gx0) * f64::from(i) / f64::from(nx);
            bar(
                &mut wood,
                DVec2::new(x - 0.011, gy0),
                DVec2::new(x + 0.011, top_at(&g, x) + 0.006),
            );
        }
        let ny = panes[1].max(1);
        let side = top_at(&g, gx0 + 1e-6).min(gtop);
        for j in 1..ny {
            let y = gy0 + (side - gy0) * f64::from(j) / f64::from(ny);
            bar(
                &mut wood,
                DVec2::new(gx0, y - 0.011),
                DVec2::new(gx1, y + 0.011),
            );
        }
        join(&mut glass, &plate(&g, z - 0.02 - PANE, z - 0.02, 0.0));
    }
    // inner sill and the bottom of the box
    join(
        &mut wood,
        &soft_box(
            DVec3::new(-w * 0.5, -0.005, back - 0.17),
            DVec3::new(w * 0.5, 0.035, back + 0.012),
            0.006,
        ),
    );
    vec![(TrimPart::Joinery, wood), (TrimPart::Glass, glass)]
}

/// Six-panel door with frame, transom bar and fanlight filling an opening, `leaf` high.
pub fn panel_door(w: f64, h: f64, head: OpeningHead, leaf: f64, back: f64) -> TrimParts {
    let (mut wood, mut door) = (PieceMesh::default(), PieceMesh::default());
    let (mut glass, mut brass, mut stone) = (
        PieceMesh::default(),
        PieceMesh::default(),
        PieceMesh::default(),
    );
    let o = opening_outline(0.0, 0.0, w, h, head, 24);
    join(&mut wood, &frame_ring(&o, 0.085, back - 0.16, back, 0.02));
    let hw = w * 0.5 - 0.085;
    join(
        &mut wood,
        &sweep(
            &[
                DVec2::new(0.0, 0.0),
                DVec2::new(0.02, 0.0),
                DVec2::new(0.02, 0.03),
                DVec2::new(0.035, 0.04),
                DVec2::new(0.05, 0.065),
                DVec2::new(0.05, 0.085),
                DVec2::new(0.0, 0.095),
            ],
            &[
                DVec3::new(-hw - 0.02, leaf, back - 0.05),
                DVec3::new(hw + 0.02, leaf, back - 0.05),
            ],
            DVec3::Y,
            false,
        ),
    );
    join(
        &mut wood,
        &soft_box(
            DVec3::new(-hw, leaf, back - 0.13),
            DVec3::new(hw, leaf + 0.09, back - 0.045),
            0.006,
        ),
    );
    // fanlight: glass with spokes and a hub
    let light: Vec<DVec2> = {
        let i = inset_outline(&o, 0.082);
        [DVec2::new(-hw, leaf + 0.09), DVec2::new(hw, leaf + 0.09)]
            .into_iter()
            .chain(i[2..].iter().copied())
            .collect()
    };
    let gz = back - 0.09;
    join(&mut glass, &plate(&light, gz - PANE, gz, 0.0));
    let hub = DVec2::new(0.0, leaf + 0.09);
    for i in 1..6 {
        let a = PI * f64::from(i) / 6.0;
        let d = DVec2::new(a.cos(), a.sin());
        let mut r = 0.1;
        while r < 3.0 {
            let q = hub + d * r;
            if q.x.abs() > hw || q.y > top_at(&light, q.x) {
                break;
            }
            r += 0.005;
        }
        join(
            &mut wood,
            &tube(
                &[
                    (hub + d * 0.1).extend(gz + 0.012),
                    (hub + d * r).extend(gz + 0.012),
                ],
                0.011,
                6,
            ),
        );
    }
    for r in [0.105, 0.3] {
        let arc: Vec<DVec3> = (0..=16)
            .map(|i| {
                let a = PI * f64::from(i) / 16.0;
                (hub + DVec2::new(a.cos(), a.sin()) * r).extend(gz + 0.012)
            })
            .collect();
        join(&mut wood, &tube(&arc, 0.011, 6));
    }
    // the leaf: rails and stiles over recessed, raised panels
    let z = back - 0.07;
    let (l, r) = (-hw + 0.004, hw - 0.004);
    let stile = 0.115;
    let rows = [
        (0.0, 0.24),
        (0.78, 0.93),
        (1.52, 1.64),
        (leaf - 0.125, leaf - 0.004),
    ];
    let mut bx = |lo: DVec2, hi: DVec2, a: f64, b: f64, bev: f64| {
        join(&mut door, &soft_box(lo.extend(a), hi.extend(b), bev))
    };
    bx(
        DVec2::new(l, 0.004),
        DVec2::new(r, leaf - 0.004),
        z - 0.045,
        z - 0.022,
        0.001,
    );
    for x in [l, -stile * 0.5, r - stile] {
        bx(
            DVec2::new(x, 0.004),
            DVec2::new(x + stile, leaf - 0.004),
            z - 0.04,
            z,
            0.004,
        );
    }
    for (a, b) in rows {
        bx(
            DVec2::new(l + 0.01, a + 0.004),
            DVec2::new(r - 0.01, b),
            z - 0.04,
            z - 0.0006,
            0.004,
        );
    }
    for k in 0..3 {
        let (y0, y1) = (rows[k].1, rows[k + 1].0);
        for (x0, x1) in [(l + stile, -stile * 0.5), (stile * 0.5, r - stile)] {
            let p = vec![
                DVec2::new(x0, y0),
                DVec2::new(x1, y0),
                DVec2::new(x1, y1),
                DVec2::new(x0, y1),
            ];
            join(&mut door, &frame_ring(&p, 0.028, z - 0.03, z + 0.005, 0.02));
            join(
                &mut door,
                &plate(&inset_outline(&p, 0.05), z - 0.03, z - 0.005, 0.016),
            );
        }
    }
    // weather bar, letter plate, knocker, knob
    join(
        &mut door,
        &soft_box(DVec3::new(l, 0.01, z), DVec3::new(r, 0.07, z + 0.03), 0.012),
    );
    join(
        &mut brass,
        &soft_box(
            DVec3::new(-0.13, 0.83, z),
            DVec3::new(0.13, 0.885, z + 0.008),
            0.003,
        ),
    );
    join(
        &mut brass,
        &soft_box(
            DVec3::new(-0.105, 0.842, z + 0.006),
            DVec3::new(0.105, 0.873, z + 0.013),
            0.003,
        ),
    );
    let turned = |c: DVec3, s: f64| -> PieceMesh {
        // lathe about Y, laid over to point outwards
        let mut m = lathe(
            &[
                DVec2::ZERO,
                DVec2::new(0.034, 0.0),
                DVec2::new(0.034, 0.006),
                DVec2::new(0.014, 0.012),
                DVec2::new(0.012, 0.03),
                DVec2::new(0.028, 0.04),
                DVec2::new(0.034, 0.053),
                DVec2::new(0.028, 0.066),
                DVec2::new(0.012, 0.072),
                DVec2::new(0.0, 0.073),
            ]
            .map(|p| p * s),
            DVec3::ZERO,
            18,
        );
        for v in &mut m.vertices {
            v.pos = [
                v.pos[0] + c.x as f32,
                v.pos[2] * -1.0 + c.y as f32,
                v.pos[1] + c.z as f32,
            ];
            v.normal = [v.normal[0], -v.normal[2], v.normal[1]];
        }
        m
    };
    join(&mut brass, &turned(DVec3::new(0.0, 1.05, z), 1.15));
    join(
        &mut brass,
        &turned(DVec3::new(r - stile * 0.5, 1.08, z), 0.55),
    );
    let ring: Vec<DVec3> = (0..=18)
        .map(|i| {
            let a = TAU * f64::from(i) / 18.0;
            DVec3::new(0.05 * a.sin(), 1.53 + 0.062 * a.cos(), z + 0.03)
        })
        .collect();
    join(&mut brass, &tube(&ring, 0.0075, 8));
    join(&mut brass, &turned(DVec3::new(0.0, 1.59, z), 0.6));
    join(
        &mut stone,
        &soft_box(
            DVec3::new(-w * 0.5, -0.02, back - 0.2),
            DVec3::new(w * 0.5, 0.004, 0.03),
            0.01,
        ),
    );
    vec![
        (TrimPart::Joinery, wood),
        (TrimPart::DoorLeaf, door),
        (TrimPart::Glass, glass),
        (TrimPart::Brass, brass),
        (TrimPart::Stone, stone),
    ]
}

/// Window sill as one stone: sloped top, drip groove under the nose, stooled ends.
pub fn window_sill(w: f64, height: f64, project: f64, back: f64) -> PieceMesh {
    let p = project;
    let h = height;
    let profile = [
        DVec2::new(-back, 0.0),
        DVec2::new(p * 0.45, 0.0),
        DVec2::new(p * 0.5, 0.012),
        DVec2::new(p * 0.62, 0.012),
        DVec2::new(p * 0.67, 0.0),
        DVec2::new(p - 0.006, 0.0),
        DVec2::new(p, 0.006),
        DVec2::new(p, h - 0.03),
        DVec2::new(p - 0.008, h - 0.02),
        DVec2::new(-back, h),
    ];
    sweep(
        &profile,
        &[
            DVec3::new(-w * 0.5, 0.0, 0.0),
            DVec3::new(w * 0.5, 0.0, 0.0),
        ],
        DVec3::Y,
        false,
    )
}

/// Scroll bracket under a cornice or hood: `w` wide, `h` high, `d` deep at the top.
pub fn scroll_bracket(w: f64, h: f64, d: f64) -> PieceMesh {
    // side view (out, up), an S curve from the thin foot to the top
    let mut p = vec![DVec2::new(0.0, 0.0)];
    for i in 0..=14 {
        let t = f64::from(i) / 14.0;
        let bulge = 0.16 * (PI * (t * 1.25).min(1.0)).sin() + 0.84 * t * t * (3.0 - 2.0 * t);
        p.push(DVec2::new(
            d * (0.12 + 0.88 * bulge).min(1.0),
            h * (0.02 + 0.86 * t),
        ));
    }
    p.push(DVec2::new(d, h));
    p.push(DVec2::new(0.0, h));
    let mut m = sweep(
        &p,
        &[
            DVec3::new(-w * 0.5, 0.0, 0.0),
            DVec3::new(w * 0.5, 0.0, 0.0),
        ],
        DVec3::Y,
        false,
    );
    // raised rib down the front and a boss at each side
    let rib: Vec<DVec2> = p
        .iter()
        .map(|q| DVec2::new(q.x * 1.0 + if q.x > 0.0 { 0.012 } else { 0.0 }, q.y))
        .collect();
    join(
        &mut m,
        &sweep(
            &rib,
            &[
                DVec3::new(-w * 0.16, 0.0, 0.0),
                DVec3::new(w * 0.16, 0.0, 0.0),
            ],
            DVec3::Y,
            false,
        ),
    );
    let y = h * 0.74;
    join(
        &mut m,
        &tube(
            &[
                DVec3::new(-w * 0.5 - 0.012, y, d * 0.6),
                DVec3::new(w * 0.5 + 0.012, y, d * 0.6),
            ],
            h * 0.13,
            14,
        ),
    );
    m
}

/// Classical cornice profile, `(out, up)` from the wall face: bead, frieze, dentil band, soffit,
/// corona and cyma. `out` is the full projection and `h` the full height.
pub fn cornice_profile(out: f64, h: f64) -> Vec<DVec2> {
    let mut p: Vec<DVec2> = [
        (0.0, 0.0),
        (0.10, 0.0),
        (0.13, 0.02),
        (0.13, 0.055),
        (0.10, 0.075),
        (0.07, 0.085),
        (0.07, 0.42),
        (0.10, 0.435),
        (0.15, 0.46),
        (0.18, 0.49),
        (0.18, 0.64),
        (0.23, 0.655),
        (0.27, 0.685),
        (0.27, 0.70),
        (0.80, 0.70),
        (0.80, 0.69),
        (0.84, 0.69),
        (0.84, 0.82),
    ]
    .iter()
    .map(|q| DVec2::new(q.0 * out, q.1 * h))
    .collect();
    for i in 0..=8 {
        let t = f64::from(i) / 8.0;
        // hollow, then round
        let s = t - (TAU * t).sin() / TAU * 0.75;
        p.push(DVec2::new((0.85 + 0.15 * t) * out, (0.835 + 0.12 * s) * h));
    }
    p.extend([
        DVec2::new(out, h * 0.985),
        DVec2::new(out * 0.97, h),
        DVec2::new(0.0, h),
    ]);
    p
}

/// Half-round gutter profile of radius `r` with rolled front lip, centred on `(0, 0)`.
pub fn gutter_profile(r: f64) -> Vec<DVec2> {
    let t = 0.004;
    let mut p: Vec<DVec2> = (0..=14)
        .map(|i| {
            let a = PI + PI * f64::from(i) / 14.0;
            DVec2::new(a.cos(), a.sin()) * r
        })
        .collect();
    p.extend((0..=8).map(|i| {
        let a = -0.4 + 3.6 * f64::from(i) / 8.0;
        DVec2::new(r, 0.008) + DVec2::new(a.cos(), a.sin()) * 0.009
    }));
    p.extend((0..=14).rev().map(|i| {
        let a = PI + PI * f64::from(i) / 14.0;
        DVec2::new(a.cos(), a.sin()) * (r - t)
    }));
    p.push(DVec2::new(-r, 0.0));
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &PieceMesh) -> f64 {
        m.indices
            .chunks_exact(3)
            .map(|t| {
                let p =
                    [0, 1, 2].map(|i| DVec3::from(m.vertices[t[i] as usize].pos.map(f64::from)));
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum()
    }

    #[test]
    fn trim_solids_face_outwards() {
        let b = volume(&soft_box(DVec3::ZERO, DVec3::new(0.2, 0.3, 0.5), 0.005));
        assert!((b - 0.03).abs() < 2e-4, "{b}");
        let t = volume(&tube(&[DVec3::ZERO, DVec3::Y], 0.1, 48));
        assert!((t - PI * 0.01).abs() < 2e-4, "{t}");
        let l = volume(&lathe(
            &[
                DVec2::new(0.0, 0.0),
                DVec2::new(0.1, 0.0),
                DVec2::new(0.1, 1.0),
                DVec2::new(0.0, 1.0),
            ],
            DVec3::ZERO,
            48,
        ));
        assert!((l - PI * 0.01).abs() < 2e-4, "{l}");
        let sq = [
            DVec2::ZERO,
            DVec2::new(0.1, 0.0),
            DVec2::new(0.1, 0.1),
            DVec2::new(0.0, 0.1),
            DVec2::ZERO,
        ];
        let s = volume(&sweep(&sq, &[DVec3::ZERO, DVec3::X], DVec3::Y, false));
        assert!((s - 0.01).abs() < 1e-6, "{s}");
        assert!(volume(&scroll_bracket(0.1, 0.3, 0.25)) > 0.002);
        assert!(volume(&window_sill(1.3, 0.1, 0.07, 0.1)) > 0.01);
    }

    /// Every edge of a closed solid is used once each way.
    fn closed(m: &PieceMesh) -> bool {
        let mut edges = std::collections::HashMap::<_, i32>::new();
        for t in m.indices.chunks_exact(3) {
            let k = [0, 1, 2].map(|i| {
                m.vertices[t[i] as usize]
                    .pos
                    .map(|v| (v * 5000.0).round() as i64)
            });
            for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
                if a < b {
                    *edges.entry((a, b)).or_default() += 1;
                } else if b < a {
                    *edges.entry((b, a)).or_default() -= 1;
                }
            }
        }
        edges.values().all(|v| *v == 0)
    }

    #[test]
    fn trim_plates_and_frames_are_closed_solids() {
        for head in [OpeningHead::Flat, OpeningHead::Round] {
            let o = opening_outline(0.0, 0.0, 1.2, 2.2, head, 20);
            for bevel in [0.0, 0.01] {
                let m = plate(&o, 0.1, 0.15, bevel);
                assert!(closed(&m), "{head:?} {bevel}");
                assert!(volume(&m) > 0.0);
            }
            let f = frame_ring(&o, 0.08, -0.1, 0.02, 0.02);
            assert!(closed(&f) && volume(&f) > 0.0);
            for (part, m) in &sash_window(1.1, 2.1, head, [3, 2], -0.1) {
                assert!(closed(m) && volume(m) > 0.0, "{part:?}");
            }
        }
        for (part, m) in &panel_door(1.25, 3.0, OpeningHead::Round, 2.1, -0.1) {
            assert!(volume(m) > 0.0, "{part:?}");
        }
        let nose = [
            DVec2::ZERO,
            DVec2::new(0.1, 0.0),
            DVec2::new(0.1, 0.1),
            DVec2::new(0.0, 0.1),
        ];
        for path in [
            &[DVec3::ZERO, DVec3::X][..],
            &[DVec3::ZERO, DVec3::X, DVec3::new(1.0, 0.0, -1.0)],
        ] {
            assert!(closed(&sweep(&nose, path, DVec3::Y, false)));
        }
        let glass = &sash_window(1.0, 2.0, OpeningHead::Flat, [1, 1], 0.0)[1].1;
        assert!((volume(glass) - 0.006).abs() < 0.001, "{}", volume(glass));
    }

    #[test]
    fn trim_windows_and_doors_fit_the_opening() {
        for head in [
            OpeningHead::Flat,
            OpeningHead::Segmental { rise: 0.16 },
            OpeningHead::Round,
        ] {
            for (part, m) in sash_window(1.1, 2.1, head, [3, 2], -0.1)
                .iter()
                .chain(&panel_door(1.25, 3.0, OpeningHead::Round, 2.1, -0.1))
            {
                assert!(!m.indices.is_empty(), "{part:?}");
                for v in &m.vertices {
                    assert!(v.pos.iter().chain(&v.normal).all(|x| x.is_finite()));
                    assert!(v.pos[0].abs() < 0.64 && v.pos[1] < 3.001 && v.pos[1] > -0.03);
                }
            }
        }
    }
}
