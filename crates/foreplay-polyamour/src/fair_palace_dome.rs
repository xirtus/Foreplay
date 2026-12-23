// SPDX-License-Identifier: MPL-2.0
//! Inside of the rotunda of the Palace of Fine Arts (`foreplay-polyamour::fair_palace_dome`): the
//! ring cornice, the coffered dome, the inner columns and what stands on them.
//!
//! Licensed under `MPL-2.0`.
//!
//! Directions of the coffer corners (azimuth from the middle of a side, elevation from the middle
//! of the dome's springing) were read off the photographs from under the dome and rounded to a
//! degree or two; est. The ceiling is casting plaster (National Register nomination); of the eight
//! large fields Robert Reid painted in 1915 only plain cream plaster is left, and so they are here.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::soft_box;
use crate::classical::*;
use crate::classical_column::{ColumnShapes, stand_column};
use crate::classical_run::Run;
use crate::fair_palace_of_fine_arts::{Lines, flat_solid, moulding, mutule, tint};
use crate::fair_palace_ornament::*;
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::PI;

const H: f64 = PI / 8.0;

/// Corner of a coffer: azimuth and elevation in degrees.
type Node = (f64, f64);

fn dir(n: Node) -> DVec3 {
    let (a, e) = (n.0.to_radians(), n.1.to_radians());
    v3(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
}

/// A coffer in the plane that touches the unit sphere at its middle; great circles are straight
/// lines there, so borders of even width can be drawn as on paper.
struct Tile {
    c: DVec3,
    x: DVec3,
    y: DVec3,
    p: Vec<DVec2>,
}

impl Tile {
    fn new(nodes: &[Node]) -> Self {
        let c = nodes.iter().map(|&n| dir(n)).sum::<DVec3>().normalize();
        let x = DVec3::Y.cross(c).normalize_or(DVec3::X);
        let y = c.cross(x);
        let p: Vec<DVec2> = nodes
            .iter()
            .map(|&n| {
                let d = dir(n);
                let d = d / d.dot(c);
                v2(d.dot(x), d.dot(y))
            })
            .collect();
        let area: f64 = (0..p.len())
            .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
            .sum();
        Self {
            c,
            x,
            y,
            p: if area < 0.0 {
                p.into_iter().rev().collect()
            } else {
                p
            },
        }
    }
    /// The outline moved in by `d` (unit sphere).
    fn inset(&self, d: f64) -> Vec<DVec2> {
        let n = self.p.len();
        (0..n)
            .map(|i| {
                let (a, b, c) = (self.p[(i + n - 1) % n], self.p[i], self.p[(i + 1) % n]);
                let (u, v) = ((b - a).normalize(), (c - b).normalize());
                let (nu, nv) = (u.perp(), v.perp());
                let bis = (nu + nv).normalize();
                b + bis * (d / bis.dot(nu).max(0.35))
            })
            .collect()
    }
    /// Points along an outline, `k` to a side, on a sphere of radius `r`.
    fn ring(&self, d: f64, r: f64, k: usize) -> Vec<DVec3> {
        let p = self.inset(d);
        let n = p.len();
        (0..n)
            .flat_map(|i| {
                let (a, b) = (p[i], p[(i + 1) % n]);
                (0..k).map(move |j| a.lerp(b, j as f64 / k as f64))
            })
            .map(|q| self.on(q, r))
            .collect()
    }
    fn on(&self, q: DVec2, r: f64) -> DVec3 {
        (self.c + self.x * q.x + self.y * q.y).normalize() * r
    }
}

/// Turns a mesh inside out when it does not look at the middle of the dome.
fn inwards(mut m: PieceMesh) -> PieceMesh {
    let mut s = 0.0;
    for v in &m.vertices {
        s += DVec3::from(v.pos.map(f64::from))
            .normalize()
            .dot(DVec3::from(v.normal.map(f64::from)));
    }
    if s > 0.0 {
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        m.vertices
            .iter_mut()
            .for_each(|v| v.normal = v.normal.map(|x| -x));
    }
    m
}

/// One coffer: the rib round it, `steps` frames that go back `deep` in all, and its field.
#[allow(clippy::too_many_arguments)]
fn coffer(
    m: &mut BuildingModel,
    b: &mut Bands,
    nodes: &[Node],
    r: f64,
    rib: f64,
    steps: usize,
    frame: f64,
    deep: f64,
    at: DVec3,
) {
    let t = Tile::new(nodes);
    let k = 10;
    // widths are metres; the plane is a unit away
    let w = |x: f64| x / r;
    let mut rows = vec![
        t.ring(0.0, r + deep + 0.30, k),
        t.ring(0.0, r, k),
        t.ring(w(rib * 0.5), r, k),
    ];
    let (mut d, mut q) = (rib * 0.5, r);
    let step = deep / steps as f64;
    let mut edges = vec![];
    for _ in 0..steps {
        // down the side, a small roll in the corner, then the flat of the next frame
        q += step * 0.72;
        rows.push(t.ring(w(d + 0.02), q, k));
        rows.push(t.ring(w(d + 0.05), q, k));
        edges.push((d + 0.02, q));
        q += step * 0.28;
        rows.push(t.ring(w(d + 0.05), q, k));
        d += 0.05 + frame;
        rows.push(t.ring(w(d), q, k));
    }
    let ribs = {
        let mut a = skin(&rows, true);
        a = inwards(a);
        a
    };
    m.tint = tint::UMBER;
    m.once(turned_by(ribs, DMat3::IDENTITY, at), Stuff::Plaster);
    // the field, a bead's width behind the last frame
    m.tint = tint::CREAM;
    let mut rows = vec![
        t.ring(w(d - 0.01), q - 0.01, k),
        t.ring(w(d + 0.05), q + 0.05, k),
    ];
    let edge = t.inset(w(d + 0.05));
    let mid = edge.iter().sum::<DVec2>() / edge.len() as f64;
    for i in 1..=6 {
        let s = 1.0 - f64::from(i) / 6.0;
        rows.push(
            (0..edge.len())
                .flat_map(|e| {
                    let (a, z) = (edge[e], edge[(e + 1) % edge.len()]);
                    (0..k).map(move |j| a.lerp(z, j as f64 / k as f64))
                })
                .map(|p| t.on(mid + (p - mid) * s.max(0.002), q + 0.05))
                .collect(),
        );
    }
    m.once(
        turned_by(inwards(skin(&rows, true)), DMat3::IDENTITY, at),
        Stuff::Plaster,
    );
    // leaf rolls in the corners of the steps
    m.tint = tint::UMBER;
    for (i, (d, q)) in edges.into_iter().enumerate() {
        let kind = if i % 2 == 0 { Band::Egg } else { Band::Leaf };
        let p = t.inset(w(d));
        for e in 0..p.len() {
            let (a, z) = (p[e], p[(e + 1) % p.len()]);
            let l = a.distance(z) * r;
            let n = (l / 1.3).ceil().max(1.0) as usize;
            for j in 0..n {
                let g = |s: usize| t.on(a.lerp(z, s as f64 / n as f64), q - 0.01);
                let (p0, p1) = (g(j), g(j + 1));
                lay_on(m, b, kind, p0 + at, p1 + at, -((p0 + p1).normalize()), 0.15);
            }
        }
    }
    m.tint = tint::BUFF;
}

/// A length of band whose face looks along any direction `out`; its foot is the line a-b and it
/// grows to the left of a to b as seen from the front.
fn lay_on(
    m: &mut BuildingModel,
    b: &mut Bands,
    kind: Band,
    a: DVec3,
    z: DVec3,
    out: DVec3,
    h: f64,
) {
    let l = a.distance(z);
    if l < 0.12 {
        return;
    }
    let id = b.length(m, kind, l, h, 0.20, Stuff::Plaster);
    let x = (z - a) / l;
    // the outline runs anticlockwise seen from outside the dome, so from inside its inner side is
    // on the right
    let out = (out - x * out.dot(x)).normalize();
    let mut x = x;
    let mut up = out.cross(x);
    if up.dot(m_inner(a, z, out)) < 0.0 {
        x = -x;
        up = -up;
    }
    m.place(
        id.0,
        (a + z) * 0.5,
        DMat3::from_cols(x, up, out),
        v3(id.1, 1.0, 1.0),
    );
}
fn m_inner(a: DVec3, z: DVec3, out: DVec3) -> DVec3 {
    // Tile outlines are anticlockwise about +c, and `out` is about -c
    (-out).cross(z - a)
}

/// Adds the coffers of one eighth of the dome, middle of the side on +Z.
pub(crate) fn dome_sector(m: &mut BuildingModel, b: &mut Bands, l: &Lines) {
    let at = DVec3::Y * l.ceiling;
    let r = l.inner;
    let f = |n: Node| (-n.0, n.1);
    let turn = |n: Node| (45.0 - n.0, n.1);
    let (v1, bb, vv2, v0, u) = (
        (9.0, 40.0),
        (22.5, 37.0),
        (13.0, 50.0),
        (3.5, 59.0),
        (8.0, 69.0),
    );
    let g = (11.3, 11.5);
    // the large plain field over the arch
    coffer(
        m,
        b,
        &[(-12.0, 0.6), (12.0, 0.6), v1, f(v1)],
        r,
        0.60,
        2,
        0.26,
        0.55,
        at,
    );
    // over the piers: a tall field on a low one
    coffer(
        m,
        b,
        &[(12.0, 0.6), (33.0, 0.6), turn(g), g],
        r,
        0.44,
        1,
        0.16,
        0.25,
        at,
    );
    coffer(
        m,
        b,
        &[g, turn(g), turn(v1), bb, v1],
        r,
        0.50,
        3,
        0.26,
        0.62,
        at,
    );
    // the ring of large coffers
    coffer(
        m,
        b,
        &[f(v1), v1, vv2, v0, f(v0), f(vv2)],
        r,
        0.50,
        3,
        0.26,
        0.72,
        at,
    );
    coffer(
        m,
        b,
        &[v1, bb, turn(v1), turn(vv2), vv2],
        r,
        0.50,
        3,
        0.26,
        0.72,
        at,
    );
    coffer(
        m,
        b,
        &[vv2, turn(vv2), turn(v0), turn(u), u, v0],
        r,
        0.50,
        3,
        0.26,
        0.72,
        at,
    );
    coffer(m, b, &[f(v0), v0, u, f(u)], r, 0.40, 2, 0.15, 0.45, at);
    // border below the fields, down to the cornice
    let rows: Vec<Vec<DVec3>> = [-0.8, 0.6]
        .iter()
        .map(|e| {
            (0..=10)
                .map(|i| dir((-22.5 + 4.5 * f64::from(i), *e)) * r + at)
                .collect()
        })
        .collect();
    m.tint = tint::UMBER;
    let mut s = skin(&rows, false);
    let mid = v3(0.0, l.ceiling, 0.0);
    s.vertices.iter_mut().for_each(|v| {
        v.normal = (mid - DVec3::from(v.pos.map(f64::from)))
            .normalize()
            .as_vec3()
            .to_array()
    });
    if s.indices.len() >= 3 {
        let p = |i: usize| DVec3::from(s.vertices[s.indices[i] as usize].pos.map(f64::from));
        if (p(1) - p(0)).cross(p(2) - p(0)).z > 0.0 {
            s.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        }
    }
    m.once(s, Stuff::Plaster);
    m.tint = tint::BUFF;
}

/// The flat disc in the crown with its rose, one piece for the whole dome.
pub(crate) fn dome_crown(m: &mut BuildingModel, l: &Lines) {
    let r = l.inner;
    let e = 69.0f64.to_radians();
    let y = l.ceiling + r * e.sin();
    let ring = |k: f64| -> Vec<DVec2> {
        (0..16)
            .map(|i| {
                let a: f64 = (22.5 * f64::from(i / 2) * 2.0
                    + if i % 2 == 0 { -8.0 } else { 8.0 } as f64)
                    .to_radians();
                v2(a.sin(), -a.cos()) * k
            })
            .collect()
    };
    let q = r * e.cos();
    m.tint = tint::UMBER;
    m.once(
        outward(flat_solid(&ring(q + 0.25), y + 0.02, y + 0.35)),
        Stuff::Plaster,
    );
    m.tint = tint::CREAM;
    m.once(
        outward(turned(
            &[
                v2(0.0, y - 0.05),
                v2(q * 0.80, y - 0.05),
                v2(q * 0.82, y - 0.02),
                v2(q * 0.82, y + 0.05),
                v2(0.0, y + 0.05),
            ],
            64,
        )),
        Stuff::Plaster,
    );
    m.tint = tint::UMBER;
    for (k, w) in [(0.82, 0.16), (0.42, 0.12)] {
        let p = round(q * k + w, 0.0, w * 1.2);
        let mut p: Vec<DVec2> = p
            .into_iter()
            .map(|p| v2(p.x, y - 0.04 - w * 1.2 + p.y))
            .collect();
        p.insert(0, v2(q * k - w * 0.5, y - 0.04 - w * 1.2));
        p.push(v2(q * k - w * 0.5, y - 0.03));
        m.once(outward(turned(&p, 64)), Stuff::Plaster);
    }
    let petals = m.shape(
        tongue(q * 0.20, q * 0.38, 0.12, 0.10, 3.5, 2),
        Stuff::Plaster,
    );
    for i in 0..16 {
        let a = PI / 8.0 * f64::from(i);
        // lying under the ceiling, stem at the middle
        let (s, c) = a.sin_cos();
        let up = v3(s, 0.0, c);
        let out = -DVec3::Y;
        m.place(
            petals,
            v3(0.0, y - 0.05, 0.0) + up * q * 0.03,
            DMat3::from_cols(up.cross(out), up, out),
            DVec3::splat(if i % 2 == 0 { 1.0 } else { 0.85 }),
        );
    }
    m.tint = tint::BUFF;
}

/// The flat soffit and ring cornice between the eight arches and the round of the dome.
pub(crate) fn ring_cornice(m: &mut BuildingModel, b: &mut Bands, l: &Lines) {
    let st = Stuff::Concrete;
    let y = l.ceiling;
    let r = l.inner;
    // slab from the round to the corners of the octagon
    let n = 12;
    let mut q: Vec<DVec2> = (0..=n)
        .map(|i| {
            let a = -H + 2.0 * H * f64::from(i) / f64::from(n);
            v2(a.sin(), -a.cos()) * (r - 0.32)
        })
        .collect();
    q.push(v2(H.sin(), -H.cos()) * ((r + 0.3) / H.cos()));
    q.push(v2(-H.sin(), -H.cos()) * ((r + 0.3) / H.cos()));
    m.bears = true;
    m.once(outward(flat_solid(&q, y - 0.36, y - 0.02)), st);
    m.bears = false;
    // cornice that follows the octagon under the slab
    let c = |s: f64| v3(s * r * H.tan(), y - 1.05, r);
    let run = Run::new(vec![c(1.0), c(-1.0)], false);
    let mut p = vec![
        v2(0.0, 0.0),
        v2(0.04, 0.02),
        v2(0.04, 0.16),
        v2(0.09, 0.18),
        v2(0.09, 0.36),
        v2(0.30, 0.37),
        v2(0.30, 0.52),
    ];
    p.extend(s_curve(v2(0.31, 0.53), v2(0.42, 0.69), false));
    moulding(m, &run, &p, 0.1, 2.0, st);
    let o = -DVec3::Z;
    b.lay(
        m,
        Band::Egg,
        c(1.0) + v3(-0.1, 0.03, -0.045),
        c(-1.0) + v3(0.1, 0.03, -0.045),
        o,
        0.12,
        0.17,
        0.0,
        st,
    );
    b.lay(
        m,
        Band::Leaf,
        c(1.0) + v3(-0.2, 0.545, -0.31),
        c(-1.0) + v3(0.2, 0.545, -0.31),
        o,
        0.13,
        0.15,
        0.35,
        st,
    );
    let mu = m.shape(mutule(0.16, 0.15, 0.20), st);
    for (p, out, _) in run.spread(0.40, 0.09) {
        m.stand(mu, p + DVec3::Y * 0.36, crate::classical_run::yaw_of(out));
    }
}

/// The single column in front of one pier, on +Z: column, block, pedestal and the winged figure.
pub(crate) fn inner_column(
    m: &mut BuildingModel,
    b: &mut Bands,
    l: &Lines,
    shapes: &ColumnShapes,
    figure: Option<u32>,
    d: f64,
) {
    let st = Stuff::Concrete;
    let rho = l.inner / H.cos() - 0.35;
    let e = l.impost * 0.105;
    let y0 = l.impost - e;
    m.bears = true;
    let base = 0.55;
    m.tint = tint::BUFF;
    m.once(
        soft_box(
            v3(-d * 0.76, 0.0, rho - d * 0.76),
            v3(d * 0.76, base, rho + d * 0.76),
            0.02,
        ),
        st,
    );
    let ids = stand_column(m, shapes, v3(0.0, base, rho), PI, DVec3::ONE);
    m.pieces[ids[0] as usize].tint = tint::BUFF;
    m.pieces[ids[ids.len() - 1] as usize].tint = tint::BUFF;
    m.tint = tint::BUFF;
    // block of entablature, breaking forward over the column
    let w = d * 0.56;
    let sq = |g: f64, y: f64| {
        vec![
            v3(w + g, y, rho + 1.6),
            v3(w + g, y, rho - w - g),
            v3(-w - g, y, rho - w - g),
            v3(-w - g, y, rho + 1.6),
        ]
    };
    let core: Vec<DVec2> = sq(-0.05, 0.0).iter().map(|p| v2(p.x, -p.z)).collect();
    m.once(outward(flat_solid(&core, y0, y0 + e)), st);
    let run = Run::new(sq(0.0, y0), false);
    let mut p = vec![
        v2(0.0, 0.0),
        v2(0.0, e * 0.14),
        v2(0.03, e * 0.145),
        v2(0.03, e * 0.29),
        v2(0.08, e * 0.31),
        v2(0.08, e * 0.34),
        v2(0.0, e * 0.35),
        v2(0.0, e * 0.60),
        v2(0.08, e * 0.63),
        v2(0.08, e * 0.74),
        v2(0.42, e * 0.745),
        v2(0.42, e * 0.86),
    ];
    p.extend(s_curve(v2(0.44, e * 0.87), v2(0.54, e * 0.98), false));
    p.push(v2(0.54, e));
    moulding(m, &run, &p, 0.1, 2.4, st);
    for (a, z) in [(1, 2)] {
        let q = sq(0.0, y0);
        b.lay(
            m,
            Band::Rinceau,
            q[a] - DVec3::Z * 0.01 + DVec3::Y * e * 0.37,
            q[z] - DVec3::Z * 0.01 + DVec3::Y * e * 0.37,
            -DVec3::Z,
            e * 0.21,
            e * 0.21,
            0.0,
            st,
        );
        b.lay(
            m,
            Band::Leaf,
            q[a] + v3(0.45, e * 0.88, -0.455),
            q[z] + v3(-0.45, e * 0.88, -0.455),
            -DVec3::Z,
            e * 0.09,
            0.16,
            0.35,
            st,
        );
    }
    // pedestal with a moulded cap, against the arches' springing
    let top = l.impost;
    let k = w * 0.92;
    m.once(
        soft_box(v3(-k, top, rho - k), v3(k, top + 0.95, rho + 1.2), 0.02),
        st,
    );
    m.once(
        soft_box(
            v3(-k - 0.10, top + 0.95, rho - k - 0.10),
            v3(k + 0.10, top + 1.12, rho + 1.2),
            0.03,
        ),
        st,
    );
    // the wedge of masonry between the two vaults, up to the ring
    let deep = l.wall - l.inner - 0.9;
    let z0 = l.inner / H.cos() + 0.03;
    let q = [
        v2(0.0, -z0),
        v2(H.sin() * deep, -(z0 + H.cos() * deep)),
        v2(0.0, -(l.wall / H.cos() - 0.8)),
        v2(-H.sin() * deep, -(z0 + H.cos() * deep)),
    ];
    m.once(
        outward(flat_solid(&q, l.spring - 1.2, l.ceiling - 0.02)),
        st,
    );
    // the wall between the arches behind the figure
    m.once(
        soft_box(
            v3(-0.55, top + 1.12, rho + 0.42),
            v3(0.55, l.ceiling - 0.3, rho + 1.1),
            0.02,
        ),
        st,
    );
    m.bears = false;
    if let Some(f) = figure {
        m.place(
            f,
            v3(0.0, top + 1.12, rho - 0.10),
            DMat3::from_rotation_y(PI),
            DVec3::splat(4.6),
        );
    }
}
