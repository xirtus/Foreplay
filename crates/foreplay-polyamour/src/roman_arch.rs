// SPDX-License-Identifier: MPL-2.0
//! Arches, arcades, vaults and domes of the Roman kind (`foreplay-polyamour::roman_arch`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Everything is made for a [`Cell`]: a piece of wall between two joints, `u` along it to the
//! right seen from outside, `y` up and `z` out of the face. Cells follow a straight, round or oval
//! line and their sides point at the middle of the curve, so stones of neighbouring cells meet
//! face to face.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_openings::inset_outline;
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::join;
use crate::classical::{lid, skin, v2, v3};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Wall cell between the front corners `a` (left) and `b`, seen from outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub a: DVec3,
    pub b: DVec3,
    /// Side lines, scaled so that a step along them moves 1 m out of the face.
    pub na: DVec3,
    pub nb: DVec3,
}

impl Cell {
    /// Straight cell with square ends.
    pub fn flat(a: DVec3, b: DVec3) -> Self {
        let n = (b - a).cross(DVec3::Y).normalize_or(DVec3::Z);
        Self { a, b, na: n, nb: n }
    }
    pub fn width(&self) -> f64 {
        self.a.distance(self.b)
    }
    pub fn out(&self) -> DVec3 {
        (self.b - self.a).cross(DVec3::Y).normalize_or(DVec3::Z)
    }
    /// The same cell `d` further in and `up` higher.
    pub fn moved(&self, d: f64, up: f64) -> Self {
        Self {
            a: self.a - self.na * d + DVec3::Y * up,
            b: self.b - self.nb * d + DVec3::Y * up,
            ..*self
        }
    }
    /// The cell seen from its other side.
    pub fn back(&self) -> Self {
        Self {
            a: self.b,
            b: self.a,
            na: -self.nb,
            nb: -self.na,
        }
    }
    /// Part of the cell between two shares of its width.
    pub fn part(&self, t0: f64, t1: f64) -> Self {
        Self {
            a: self.a.lerp(self.b, t0),
            b: self.a.lerp(self.b, t1),
            na: self.na.lerp(self.nb, t0),
            nb: self.na.lerp(self.nb, t1),
        }
    }
    pub fn at(&self, u: f64, y: f64, z: f64) -> DVec3 {
        let t = u / self.width().max(1e-9);
        self.a.lerp(self.b, t) + self.na.lerp(self.nb, t) * z + DVec3::Y * y
    }
    pub fn dir(&self, d: DVec3) -> DVec3 {
        let along = (self.b - self.a).normalize_or(DVec3::X);
        along * d.x + DVec3::Y * d.y + self.out() * d.z
    }
    pub fn yaw(&self) -> f64 {
        let o = self.out();
        o.x.atan2(o.z)
    }
    /// Takes a mesh from `(u, y, z)` into place.
    pub fn bend(&self, mut m: PieceMesh) -> PieceMesh {
        for v in &mut m.vertices {
            let [x, y, z] = v.pos.map(f64::from);
            v.pos = self.at(x, y, z).as_vec3().to_array();
            v.normal = self
                .dir(DVec3::from(v.normal.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        m
    }
}

/// Cells between the points of a closed line, walked anticlockwise seen from above.
pub fn ring_cells(pts: &[DVec3]) -> Vec<Cell> {
    let n = pts.len();
    let out = |i: usize| {
        (pts[(i + 1) % n] - pts[i % n])
            .cross(DVec3::Y)
            .normalize_or(DVec3::Z)
    };
    let side = |i: usize| {
        let (p, q) = (out(i + n - 1), out(i));
        (p + q) / (1.0 + p.dot(q)).max(0.2)
    };
    (0..n)
        .map(|i| Cell {
            a: pts[i],
            b: pts[(i + 1) % n],
            na: side(i),
            nb: side((i + 1) % n),
        })
        .collect()
}

/// `n` cells of equal length on an ellipse with the half axes `rx` along X and `rz` along Z. The
/// middle of cell 0 lies on +Z, the cells go round towards +X.
pub fn ellipse_cells(rx: f64, rz: f64, n: u32) -> Vec<Cell> {
    let fine = 20_000usize;
    let at = |i: usize| {
        let t = std::f64::consts::TAU * i as f64 / fine as f64;
        v3(rx * t.sin(), 0.0, rz * t.cos())
    };
    let mut run = vec![0.0];
    for i in 0..fine {
        run.push(run[i] + at(i).distance(at(i + 1)));
    }
    let total = run[fine];
    let pts: Vec<DVec3> = (0..n)
        .map(|k| {
            let s = ((f64::from(k) - 0.5) / f64::from(n)).rem_euclid(1.0) * total;
            let i = run.partition_point(|r| *r <= s).clamp(1, fine) - 1;
            let f = (s - run[i]) / (run[i + 1] - run[i]);
            at(i).lerp(at(i + 1), f)
        })
        .collect();
    ring_cells(&pts)
}

/// Closed stone with the outline `p` (anticlockwise in XY) from `z0` to `z1` and worn edges.
pub fn prism(p: &[DVec2], z0: f64, z1: f64, wear: f64) -> PieceMesh {
    let small = inset_outline(p, wear);
    let row = |q: &[DVec2], z: f64| q.iter().map(|q| q.extend(z)).collect::<Vec<_>>();
    let rows = if wear > 0.0 {
        vec![
            row(&small, z0),
            row(p, z0 + wear),
            row(p, z1 - wear),
            row(&small, z1),
        ]
    } else {
        vec![row(p, z0), row(p, z1)]
    };
    let mut m = skin(&rows, true);
    // one set of triangles for both ends
    let caps = triangulate_region(&[small.clone()]);
    for (z, n) in [(z0, -DVec3::Z), (z1, DVec3::Z)] {
        let k = m.vertices.len() as u32;
        for q in &small {
            m.vertices.push(PieceVertex {
                pos: q.extend(z).as_vec3().to_array(),
                normal: n.as_vec3().to_array(),
                uv: q.as_vec2().to_array(),
                edge: 0.4,
            });
        }
        for t in &caps {
            let t = if n.z > 0.0 { *t } else { [t[0], t[2], t[1]] };
            m.indices.extend(t.map(|i| i + k));
        }
    }
    m
}

/// Adds a stone once, with a plainer mesh for the distance, about its own middle.
fn stone_lods(m: &mut BuildingModel, near: PieceMesh, far: PieceMesh, stuff: Stuff) -> Option<u32> {
    let id = m.once(near, stuff)?;
    let p = m.pieces[id as usize];
    let mid = [p.m[0][3], p.m[1][3], p.m[2][3]];
    let mut far = far;
    far.vertices
        .iter_mut()
        .for_each(|v| (0..3).for_each(|k| v.pos[k] -= mid[k]));
    let s = &mut m.shapes[p.shape as usize];
    s.lods[0].min_px = 45.0;
    s.lods.push(PieceLod {
        mesh: far,
        min_px: 0.0,
    });
    Some(id)
}

/// Lays a flat stone with worn edges in a cell.
pub fn stone(
    m: &mut BuildingModel,
    cell: &Cell,
    p: &[DVec2],
    z: [f64; 2],
    wear: f64,
    stuff: Stuff,
) -> Option<u32> {
    let near = cell.bend(prism(p, z[0], z[1], wear));
    if wear > 0.0 {
        stone_lods(m, near, cell.bend(prism(p, z[0], z[1], 0.0)), stuff)
    } else {
        m.once(near, stuff)
    }
}

/// How high an arch rises over its springing line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rise {
    Semicircle,
    /// Rise in metres, less than half the span.
    Segment(f64),
}

/// One arch of wedge stones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchRing {
    pub span: f64,
    pub rise: Rise,
    /// Depth of the ring from the soffit to its back.
    pub depth: f64,
    pub stones: u32,
    /// How far the key stands out in front and above; 0 for a plain ring.
    pub key: f64,
    /// Cuts bands and a moulding into the front.
    pub moulded: bool,
    pub wear: f64,
}

impl ArchRing {
    pub fn new(span: f64, depth: f64, stones: u32) -> Self {
        Self {
            span,
            rise: Rise::Semicircle,
            depth,
            stones: stones.max(3) | 1,
            key: 0.0,
            moulded: false,
            wear: 0.008,
        }
    }
    /// Radius of the soffit, how far its centre lies below the springing, half the angle.
    pub fn circle(&self) -> (f64, f64, f64) {
        let h = self.span * 0.5;
        match self.rise {
            Rise::Segment(r) if r > 1e-3 && r < h => {
                let rad = (h * h + r * r) / (2.0 * r);
                (rad, rad - r, (h / rad).asin())
            }
            _ => (h, 0.0, FRAC_PI_2),
        }
    }
    pub fn height(&self) -> f64 {
        let (r, low, _) = self.circle();
        r - low
    }
}

/// Lays the wedge stones of an arch in a cell: springing at the height `y`, middle at `u`,
/// between the depths `z[0]` and `z[1]`. Returns the stones from right to left.
pub fn arch_ring(
    m: &mut BuildingModel,
    cell: &Cell,
    u: f64,
    y: f64,
    z: [f64; 2],
    s: &ArchRing,
    stuff: Stuff,
) -> Vec<u32> {
    let (r, low, half) = s.circle();
    let (z0, z1) = (z[0], z[1]);
    let n = s.stones.max(3);
    let d = s.depth;
    let step = 2.0 * half / f64::from(n);
    let face: Vec<DVec2> = if s.moulded {
        // (radius, out): two bands and a hollow under a flat edge
        vec![
            v2(r, z0),
            v2(r, z1 + 0.02),
            v2(r + d * 0.36, z1 + 0.025),
            v2(r + d * 0.37, z1 + 0.05),
            v2(r + d * 0.72, z1 + 0.055),
            v2(r + d * 0.75, z1 + 0.075),
            v2(r + d * 0.84, z1 + 0.10),
            v2(r + d * 0.88, z1 + 0.13),
            v2(r + d, z1 + 0.135),
            v2(r + d, z0),
        ]
    } else {
        vec![v2(r, z0), v2(r, z1), v2(r + d, z1), v2(r + d, z0)]
    };
    let mut ids: Vec<u32> = Vec::new();
    for i in 0..n {
        let a0 = FRAC_PI_2 - half + step * f64::from(i);
        let a1 = a0 + step;
        let key = s.key > 0.0 && i == n / 2;
        let p: Vec<DVec2> = if key {
            let k = s.key;
            vec![
                v2(r - k * 0.3, z0),
                v2(r - k * 0.3, z1 + k),
                v2(r + d + k * 0.2, z1 + k * 1.6),
                v2(r + d + k * 0.2, z0),
            ]
        } else {
            face.clone()
        };
        let small = inset_outline(&p, -s.wear.min(d * 0.1));
        let small = if area(&small).abs() < area(&p).abs() {
            small
        } else {
            inset_outline(&p, s.wear.min(d * 0.1))
        };
        let w = s.wear / r;
        let parts = ((step * 180.0 / PI / 5.0).ceil() as usize).clamp(1, 6);
        let ring = |q: &[DVec2], a: f64| -> Vec<DVec3> {
            q.iter()
                .map(|q| v3(u + a.cos() * q.x, y - low + a.sin() * q.x, q.y))
                .collect()
        };
        let side = |a: f64| v3(-a.sin(), a.cos(), 0.0);
        let close = |rows: Vec<Vec<DVec3>>| {
            let mut mesh = skin(&rows, true);
            join(&mut mesh, &lid(&rows[0], -side(a0)));
            join(&mut mesh, &lid(&rows[rows.len() - 1], side(a1)));
            outward(cell.bend(mesh))
        };
        let mut rows = vec![ring(&small, a0)];
        for k in 0..=parts {
            rows.push(ring(
                &p,
                a0 + w + (step - 2.0 * w) * k as f64 / parts as f64,
            ));
        }
        rows.push(ring(&small, a1));
        let few = parts.div_ceil(2);
        let plain = (0..=few)
            .map(|k| ring(&p, a0 + step * k as f64 / few as f64))
            .collect();
        let Some(id) = stone_lods(m, close(rows), close(plain), stuff) else {
            continue;
        };
        if let Some(&prev) = ids.last() {
            let q = r + d * 0.5;
            m.contacts.push(Contact {
                a: prev,
                b: id,
                point: cell.at(u + a0.cos() * q, y - low + a0.sin() * q, (z0 + z1) * 0.5),
                normal: cell.dir(side(a0)),
                area: d * (z1 - z0),
            });
        }
        ids.push(id);
    }
    ids
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// Six times the volume a mesh encloses; negative when it is inside out.
pub fn volume6(m: &PieceMesh) -> f64 {
    let o = m
        .vertices
        .first()
        .map_or(DVec3::ZERO, |v| DVec3::from(v.pos.map(f64::from)));
    m.indices
        .chunks_exact(3)
        .map(|t| {
            let p =
                [0, 1, 2].map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)) - o);
            p[0].dot(p[1].cross(p[2]))
        })
        .sum()
}

/// Turns a closed mesh the right way out: winding and normals agree and point outwards.
pub fn outward(mut m: PieceMesh) -> PieceMesh {
    if volume6(&m) < 0.0 {
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    }
    let mut sum = vec![DVec3::ZERO; m.vertices.len()];
    for t in m.indices.chunks_exact(3) {
        let p = [0, 1, 2].map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)));
        let f = (p[1] - p[0]).cross(p[2] - p[0]);
        t.iter().for_each(|i| sum[*i as usize] += f);
    }
    for (v, s) in m.vertices.iter_mut().zip(sum) {
        if DVec3::from(v.normal.map(f64::from)).dot(s) < 0.0 {
            v.normal = v.normal.map(|x| -x);
        }
    }
    m
}

/// Outline of the block `x`, `y` left of an arch whose back is a circle about `c` with radius `r`;
/// nothing when the block lies wholly inside.
fn cut_block(x: [f64; 2], y: [f64; 2], c: DVec2, r: f64) -> Option<Vec<DVec2>> {
    let left = |y: f64| c.x - (r * r - (y - c.y).powi(2)).max(0.0).sqrt();
    let over = |x: f64| c.y + (r * r - (c.x - x).max(0.0).powi(2)).max(0.0).sqrt();
    let inside = |p: DVec2| p.distance(c) < r - 1e-6;
    if inside(v2(x[0], y[1])) || left(y[0]) - x[0] < 0.02 && y[1] - over(x[0]) < 0.02 {
        return None;
    }
    if !inside(v2(x[1], y[0])) {
        return Some(vec![
            v2(x[0], y[0]),
            v2(x[1], y[0]),
            v2(x[1], y[1]),
            v2(x[0], y[1]),
        ]);
    }
    let mut p = Vec::new();
    let from = if inside(v2(x[0], y[0])) {
        v2(x[0], over(x[0]))
    } else {
        p.push(v2(x[0], y[0]));
        v2(left(y[0]), y[0])
    };
    let whole = !inside(v2(x[1], y[1]));
    let to = if whole {
        v2(x[1], over(x[1]))
    } else {
        v2(left(y[1]), y[1])
    };
    let ang = |q: DVec2| (q.y - c.y).atan2(q.x - c.x);
    let (a0, a1) = (ang(from), ang(to));
    let n = (((a0 - a1).abs() * r / 0.25).ceil() as usize).clamp(1, 16);
    for i in 0..=n {
        let a = a0 + (a1 - a0) * i as f64 / n as f64;
        p.push(c + v2(a.cos(), a.sin()) * r);
    }
    if whole {
        p.push(v2(x[1], y[1]));
    }
    p.push(v2(x[0], y[1]));
    p.dedup_by(|a, b| a.distance(*b) < 0.004);
    (p.len() > 2 && area(&p) > 0.004).then_some(p)
}

/// Even courses of about `size` between two heights.
pub fn courses(a: f64, b: f64, size: f64) -> Vec<[f64; 2]> {
    let n = ((b - a) / size).round().max(1.0);
    let at = |i: usize| a + (b - a) * i as f64 / n;
    (0..n as usize).map(|i| [at(i), at(i + 1)]).collect()
}

/// Coursed wall of a cell from `y[0]` to `y[1]`, round an opening `(u, y)` if there is one. Joints
/// change from course to course.
#[allow(clippy::too_many_arguments)]
pub fn wall_bay(
    m: &mut BuildingModel,
    cell: &Cell,
    y: [f64; 2],
    thick: f64,
    size: DVec2,
    hole: Option<[DVec2; 2]>,
    wear: f64,
    stuff: Stuff,
    keep: &dyn Fn(DVec2) -> bool,
) {
    let w = cell.width();
    let mut rows = Vec::new();
    match hole {
        Some([lo, hi]) => {
            for (a, b, cut) in [
                (y[0], lo.y, None),
                (lo.y, hi.y, Some([lo.x, hi.x])),
                (hi.y, y[1], None),
            ] {
                if b - a > 0.01 {
                    rows.extend(courses(a, b, size.y).into_iter().map(|r| (r, cut)));
                }
            }
        }
        None => rows.extend(courses(y[0], y[1], size.y).into_iter().map(|r| (r, None))),
    }
    for (i, (r, cut)) in rows.into_iter().enumerate() {
        let spans = match cut {
            Some([a, b]) => vec![[0.0, a], [b, w]],
            None => vec![[0.0, w]],
        };
        for [a, b] in spans {
            let n = ((b - a) / size.x).round().max(1.0);
            let mut cuts = vec![a];
            let shift = if i % 2 == 0 { 0.0 } else { 0.5 };
            cuts.extend(
                (0..=n as usize)
                    .map(|k| a + (b - a) * (k as f64 + shift) / n)
                    .filter(|x| *x > a + 0.05 && *x < b - 0.05),
            );
            cuts.push(b);
            for x in cuts.windows(2) {
                if keep(v2((x[0] + x[1]) * 0.5, (r[0] + r[1]) * 0.5)) {
                    let p = [
                        v2(x[0], r[0]),
                        v2(x[1], r[0]),
                        v2(x[1], r[1]),
                        v2(x[0], r[1]),
                    ];
                    stone(m, cell, &p, [-thick, 0.0], wear, stuff);
                }
            }
        }
    }
}

/// One bay of an arcade: two half piers, imposts, the arch and the wall over it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcadeSpec {
    pub height: f64,
    /// Height of the springing line over the foot of the bay.
    pub spring: f64,
    pub ring: ArchRing,
    pub thick: f64,
    pub course: f64,
    /// Longest stone.
    pub length: f64,
    pub wear: f64,
    /// Height of the impost moulding under the springing; 0 for none.
    pub impost: f64,
    /// Rings of wedge stones side by side through the thickness.
    pub rings: u32,
    pub stuff: Stuff,
}

/// Builds a bay of an arcade in a cell. `keep` says which stones are still there, by their middle
/// `(u, y)`; the arch goes as a whole.
pub fn arcade_bay(
    m: &mut BuildingModel,
    cell: &Cell,
    s: &ArcadeSpec,
    keep: &dyn Fn(DVec2) -> bool,
) {
    let w = cell.width();
    let pier = (w - s.ring.span) * 0.5;
    let (r, low, _) = s.ring.circle();
    let (back, wear) = (-s.thick, s.wear);
    let (c, big) = (v2(w * 0.5, s.spring - low), r + s.ring.depth);
    let top = c.y + big;
    let foot = s.spring - s.impost;
    let mut levels = courses(0.0, foot, s.course);
    let below = levels.len();
    if top + 0.25 < s.height {
        levels.extend(courses(s.spring, top, s.course));
        levels.extend(courses(top, s.height, s.course));
    } else {
        levels.extend(courses(s.spring, s.height, s.course));
    }
    let lay = |m: &mut BuildingModel, p: &[DVec2]| {
        let mid = p.iter().fold(DVec2::ZERO, |a, b| a + *b) / p.len() as f64;
        for right in [false, true] {
            let q: Vec<DVec2> = if right {
                p.iter().rev().map(|q| v2(w - q.x, q.y)).collect()
            } else {
                p.to_vec()
            };
            if keep(if right { v2(w - mid.x, mid.y) } else { mid }) {
                stone(m, cell, &q, [back, 0.0], wear, s.stuff);
            }
        }
    };
    for (i, y) in levels.iter().enumerate() {
        if i < below {
            // piers: whole stones and split ones in turn
            let cuts = if i % 2 == 0 || pier < s.length * 0.7 {
                vec![0.0, pier]
            } else {
                vec![0.0, pier * 0.55, pier]
            };
            for x in cuts.windows(2) {
                lay(
                    m,
                    &[
                        v2(x[0], y[0]),
                        v2(x[1], y[0]),
                        v2(x[1], y[1]),
                        v2(x[0], y[1]),
                    ],
                );
            }
            continue;
        }
        let h = w * 0.5;
        let n = (h / s.length).ceil().max(1.0);
        let mut cuts = vec![0.0];
        cuts.extend(
            (0..n as usize)
                .map(|k| h * (k as f64 + if i % 2 == 0 { 0.5 } else { 1.0 }) / n)
                .filter(|x| *x < h - 0.01),
        );
        cuts.push(h);
        for x in cuts.windows(2) {
            if let Some(p) = cut_block([x[0], x[1]], *y, c, big) {
                lay(m, &p);
            }
        }
    }
    if s.impost > 0.0 {
        let h = s.impost;
        let o = h * 0.42;
        for right in [false, true] {
            let u = if right { [w - pier, w] } else { [0.0, pier] };
            if !keep(v2((u[0] + u[1]) * 0.5, s.spring)) {
                continue;
            }
            // the moulding goes round the front, the reveal and the back
            let side = |q: DVec2| {
                let e = q.x;
                let (l, r) = if right {
                    (u[0] - e, u[1])
                } else {
                    (u[0], u[1] + e)
                };
                vec![
                    v3(l, foot + q.y, back - e),
                    v3(l, foot + q.y, e),
                    v3(r, foot + q.y, e),
                    v3(r, foot + q.y, back - e),
                ]
            };
            let rows: Vec<Vec<DVec3>> = [
                v2(0.0, 0.0),
                v2(o * 0.25, h * 0.04),
                v2(o * 0.25, h * 0.32),
                v2(o * 0.45, h * 0.40),
                v2(o * 0.85, h * 0.62),
                v2(o, h * 0.68),
                v2(o, h * 0.97),
                v2(o * 0.96, h),
            ]
            .map(side)
            .into();
            let mut k = skin(&rows, true);
            join(&mut k, &lid(&rows[0], -DVec3::Y));
            join(&mut k, &lid(&rows[rows.len() - 1], DVec3::Y));
            m.once(outward(cell.bend(k)), s.stuff);
        }
    }
    if keep(v2(w * 0.5, top)) {
        let k = s.rings.max(1);
        for i in 0..k {
            let z = [i, i + 1].map(|i| back * (1.0 - f64::from(i) / f64::from(k)));
            arch_ring(m, cell, w * 0.5, s.spring, z, &s.ring, s.stuff);
        }
    }
}

/// Sunk panels in a vault stone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coffer {
    pub steps: u32,
    /// Width of the ribs round the panel, as a share of the smaller side.
    pub rib: f64,
    /// Depth of all steps together, in metres.
    pub deep: f64,
    /// Moves the inner steps along `v` as a share of the panel, so that they show from below.
    pub lean: f64,
}

/// Stone of a vault: `at(u, v, d)` is the point at the shares `u`, `v` of the soffit and `d` metres
/// behind it.
pub fn vault_panel(
    at: &dyn Fn(f64, f64, f64) -> DVec3,
    u: [f64; 2],
    v: [f64; 2],
    thick: f64,
    coffer: Option<Coffer>,
    fine: usize,
    wear: f64,
) -> PieceMesh {
    let n = fine.max(1);
    let (lu, lv) = (
        at(u[0], (v[0] + v[1]) * 0.5, 0.0).distance(at(u[1], (v[0] + v[1]) * 0.5, 0.0)),
        at((u[0] + u[1]) * 0.5, v[0], 0.0).distance(at((u[0] + u[1]) * 0.5, v[1], 0.0)),
    );
    let least = lu.min(lv).max(1e-6);
    // rectangle moved in by `e` metres and along v by `s` metres
    let rect = |e: f64, s: f64| {
        let (eu, ev, sv) = (e / lu.max(1e-6), e / lv.max(1e-6), s / lv.max(1e-6));
        let (du, dv) = (u[1] - u[0], v[1] - v[0]);
        (
            [u[0] + du * eu, u[1] - du * eu],
            [v[0] + dv * (ev + sv), v[1] - dv * (ev - sv)],
        )
    };
    let ring = |(u, v): ([f64; 2], [f64; 2]), d: f64| -> Vec<DVec3> {
        let mut r = Vec::with_capacity(4 * n);
        for i in 0..n {
            r.push((u[0] + (u[1] - u[0]) * i as f64 / n as f64, v[0]));
        }
        for i in 0..n {
            r.push((u[1], v[0] + (v[1] - v[0]) * i as f64 / n as f64));
        }
        for i in 0..n {
            r.push((u[1] - (u[1] - u[0]) * i as f64 / n as f64, v[1]));
        }
        for i in 0..n {
            r.push((u[0], v[1] - (v[1] - v[0]) * i as f64 / n as f64));
        }
        r.into_iter().map(|(u, v)| at(u, v, d)).collect()
    };
    let patch = |(u, v): ([f64; 2], [f64; 2]), d: f64| -> PieceMesh {
        let rows: Vec<Vec<DVec3>> = (0..=n)
            .map(|j| {
                (0..=n)
                    .map(|i| {
                        at(
                            u[0] + (u[1] - u[0]) * i as f64 / n as f64,
                            v[0] + (v[1] - v[0]) * j as f64 / n as f64,
                            d,
                        )
                    })
                    .collect()
            })
            .collect();
        skin(&rows, false)
    };
    let whole = rect(0.0, 0.0);
    let mut rows = vec![
        ring(whole, thick),
        ring(whole, wear),
        ring(rect(wear, 0.0), 0.0),
    ];
    let mut last = (rect(wear, 0.0), 0.0);
    if let Some(c) = coffer {
        let k = c.steps.max(1);
        let rib = c.rib * least;
        let room = (1.0 - 2.0 * c.rib) * least * 0.5;
        for i in 0..k {
            let e = rib + room * 0.62 * f64::from(i) / f64::from(k);
            let s = c.lean * least * f64::from(i) / f64::from(k);
            let (d0, d1) = (
                c.deep * f64::from(i) / f64::from(k),
                c.deep * f64::from(i + 1) / f64::from(k),
            );
            rows.push(ring(rect(e, s), d0));
            rows.push(ring(rect(e + 0.02 * least, s), d1));
            last = (rect(e + 0.02 * least, s), d1);
        }
    }
    let mut m = skin(&rows, true);
    let mut inner = patch(last.0, last.1);
    let mut outer = patch(whole, thick);
    // the skin tells which way round it goes: the patch over its last ring follows it
    let mid =
        |q: ([f64; 2], [f64; 2]), d: f64| at((q.0[0] + q.0[1]) * 0.5, (q.1[0] + q.1[1]) * 0.5, d);
    let away = mid(last.0, last.1) - mid(whole, thick);
    let towards = |p: &mut PieceMesh, d: DVec3| {
        let s: DVec3 = p
            .indices
            .chunks_exact(3)
            .map(|t| {
                let q =
                    [0, 1, 2].map(|k| DVec3::from(p.vertices[t[k] as usize].pos.map(f64::from)));
                (q[1] - q[0]).cross(q[2] - q[0])
            })
            .sum();
        if s.dot(d) < 0.0 {
            p.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            p.vertices
                .iter_mut()
                .for_each(|v| v.normal = v.normal.map(|x| -x));
        }
    };
    towards(&mut inner, away);
    towards(&mut outer, -away);
    // wall of the ring: its faces look away from the middle, taken all together, because a single
    // one of a twisted stone may not
    let middle = mid(whole, thick * 0.5);
    let side: f64 = m
        .indices
        .chunks_exact(3)
        .map(|t| {
            let q = [0, 1, 2].map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)));
            (q[1] - q[0])
                .cross(q[2] - q[0])
                .dot((q[0] + q[1] + q[2]) / 3.0 - middle)
        })
        .sum();
    if side < 0.0 {
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        m.vertices
            .iter_mut()
            .for_each(|v| v.normal = v.normal.map(|x| -x));
    }
    join(&mut m, &inner);
    join(&mut m, &outer);
    m
}

fn corner_of(at: &dyn Fn(f64, f64, f64) -> DVec3, u: f64, v: f64, thick: f64) -> DVec3 {
    at(u, v, thick * 0.5)
}

/// Lays `n[0]` by `n[1]` stones over the soffit `at` and notes where they press on each other.
/// `wrap` closes the ring along `u`.
#[allow(clippy::too_many_arguments)]
pub fn vault_web(
    m: &mut BuildingModel,
    at: &dyn Fn(f64, f64, f64) -> DVec3,
    n: [u32; 2],
    thick: f64,
    coffer: Option<Coffer>,
    fine: usize,
    wrap: bool,
    stuff: Stuff,
) -> Vec<u32> {
    let (nu, nv) = (n[0].max(1), n[1].max(1));
    let mut ids = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let u = [i, i + 1].map(|k| f64::from(k) / f64::from(nu));
            let v = [j, j + 1].map(|k| f64::from(k) / f64::from(nv));
            let mesh = vault_panel(at, u, v, thick, coffer, fine, 0.006);
            ids.extend(m.once(mesh, stuff));
        }
    }
    if ids.len() == (nu * nv) as usize {
        let id = |i: u32, j: u32| ids[(j * nu + i % nu) as usize];
        for j in 0..nv {
            for i in 0..nu {
                let (u0, u1) = (
                    f64::from(i) / f64::from(nu),
                    f64::from(i + 1) / f64::from(nu),
                );
                let (v0, v1) = (
                    f64::from(j) / f64::from(nv),
                    f64::from(j + 1) / f64::from(nv),
                );
                let (um, vm) = ((u0 + u1) * 0.5, (v0 + v1) * 0.5);
                let mut press = |a: u32, b: u32, p: [f64; 2], q: [f64; 2], from: [f64; 2]| {
                    let (p0, p1) = (
                        corner_of(at, p[0], p[1], thick),
                        corner_of(at, q[0], q[1], thick),
                    );
                    let mid = (p0 + p1) * 0.5;
                    let deep = at((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, thick)
                        - at((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, 0.0);
                    let mut normal = (p1 - p0).cross(deep).normalize_or(DVec3::Y);
                    if normal.dot(mid - corner_of(at, from[0], from[1], thick)) < 0.0 {
                        normal = -normal;
                    }
                    if p0.distance(p1) > 1e-3 {
                        m.contacts.push(Contact {
                            a,
                            b,
                            point: mid,
                            normal,
                            area: p0.distance(p1) * thick,
                        });
                    }
                };
                if i + 1 < nu || (wrap && nu > 2) {
                    press(id(i, j), id(i + 1, j), [u1, v0], [u1, v1], [um, vm]);
                }
                if j + 1 < nv {
                    press(id(i, j), id(i, j + 1), [u0, v1], [u1, v1], [um, vm]);
                }
            }
        }
    }
    ids
}

/// Barrel vault behind a cell between the depths `z[0] < z[1]`, springing at `y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrelSpec {
    /// Runs along the cell when true, out of its face when false.
    pub along: bool,
    pub thick: f64,
    /// Panels round the arch and along the vault.
    pub panels: [u32; 2],
    pub coffer: Option<Coffer>,
    pub stuff: Stuff,
}

pub fn barrel_vault(
    m: &mut BuildingModel,
    cell: &Cell,
    u: [f64; 2],
    z: [f64; 2],
    y: f64,
    s: &BarrelSpec,
) -> Vec<u32> {
    let round = |t: f64, lo: f64, hi: f64, d: f64| {
        let r = (hi - lo) * 0.5;
        let a = PI * (1.0 - t);
        (lo + r + (r + d) * a.cos(), (r + d) * a.sin())
    };
    let at = |p: f64, q: f64, d: f64| {
        if s.along {
            let (z, h) = round(p, z[0], z[1], d);
            cell.at(u[0] + (u[1] - u[0]) * q, y + h, z)
        } else {
            let (x, h) = round(p, u[0], u[1], d);
            cell.at(x, y + h, z[0] + (z[1] - z[0]) * q)
        }
    };
    let fine = (36 / s.panels[0].max(1)).clamp(2, 6) as usize;
    vault_web(m, &at, s.panels, s.thick, s.coffer, fine, false, s.stuff)
}

/// Groin vault over a square of the half side `half` about `mid` at the springing height: four webs
/// of `n` rows of `k` stones each.
pub fn groin_vault(
    m: &mut BuildingModel,
    mid: DVec3,
    half: f64,
    thick: f64,
    n: u32,
    k: u32,
    stuff: Stuff,
) -> Vec<u32> {
    let mut ids = Vec::new();
    for w in 0..4 {
        let turn = bevy_math::DMat3::from_rotation_y(FRAC_PI_2 * f64::from(w));
        let at = |t: f64, s: f64, d: f64| {
            let x = s * half;
            let z = (2.0 * t - 1.0) * x;
            let h = (half * half - z * z).max(0.0).sqrt();
            let n = v3(0.0, h, z) / half;
            // the back keeps to the diagonal planes
            let q = v3(x, h, z) + n * d;
            mid + turn * v3(q.x.max(q.z.abs()), q.y, q.z)
        };
        ids.extend(vault_web(m, &at, [k, n], thick, None, 4, false, stuff));
    }
    ids
}

/// Dome in rings of stones, optionally coffered, with a round opening on top.
#[derive(Clone, Debug, PartialEq)]
pub struct DomeSpec {
    pub radius: f64,
    /// Heights of the ring joints as angles over the springing, from the bottom up.
    pub rings: Vec<f64>,
    /// Stones in each ring.
    pub around: u32,
    /// One entry per ring.
    pub coffers: Vec<Option<Coffer>>,
    /// Thickness at the bottom and at the top.
    pub thick: [f64; 2],
    pub stuff: Stuff,
}

/// Lays a dome springing at `mid`. Returns the stones ring by ring from the bottom.
pub fn dome(m: &mut BuildingModel, mid: DVec3, s: &DomeSpec) -> Vec<Vec<u32>> {
    let mut all: Vec<Vec<u32>> = Vec::new();
    let top = s.rings.last().copied().unwrap_or(FRAC_PI_2).max(1e-6);
    for (j, w) in s.rings.windows(2).enumerate() {
        let thick = |e: f64| s.thick[0] + (s.thick[1] - s.thick[0]) * (e / top).clamp(0.0, 1.0);
        let t = (thick(w[0]) + thick(w[1])) * 0.5;
        let at = |u: f64, v: f64, d: f64| {
            let e = w[0] + (w[1] - w[0]) * v;
            let a = std::f64::consts::TAU * u;
            let r = s.radius + d / t * thick(e);
            mid + v3(e.cos() * a.sin(), e.sin(), e.cos() * a.cos()) * r
        };
        let c = s.coffers.get(j).copied().flatten();
        let ids = vault_web(m, &at, [s.around, 1], t, c, 4, true, s.stuff);
        if let Some(low) = all.last().filter(|l| l.len() == ids.len()) {
            for (i, (&a, &b)) in low.iter().zip(&ids).enumerate() {
                let u = (i as f64 + 0.5) / ids.len() as f64;
                let up = at(u, 0.0, t * 0.5);
                let r = up - mid;
                let flat = v3(r.x, 0.0, r.z).normalize_or(DVec3::X);
                m.contacts.push(Contact {
                    a,
                    b,
                    point: up,
                    normal: DVec3::Y * w[0].cos() - flat * w[0].sin(),
                    area: t * std::f64::consts::TAU * s.radius * w[0].cos() / f64::from(s.around),
                });
            }
        }
        all.push(ids);
    }
    all
}

/// Presses the back of a turned shape flat onto Z = 0, so that a round column becomes one engaged
/// in a wall. `sink` moves the axis into the wall.
pub fn engaged(mut m: PieceMesh, sink: f64) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos[2] = (v.pos[2] - sink as f32).max(0.0);
    }
    m
}
