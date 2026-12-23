// SPDX-License-Identifier: MPL-2.0
//! Parts that the ordinary street fronts of London, Paris and Berlin share
//! (`foreplay-polyamour::city_street`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Facades stand on `z = 0` and look along +Z, with `x` to the right seen from the street and Y up
//! from the pavement. Every function places separate pieces: a casement is a frame, two leaves,
//! glazing bars and panes; a moulding is cut into stones a mason could lift.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, soft_box, tube};
use crate::classical::{Frame, run_profile};
use bevy_math::{DMat3, DVec2, DVec3};

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers from a seed.
#[derive(Clone, Copy, Debug)]
pub struct Dice(pub u32);

impl Dice {
    pub fn next(&mut self) -> f64 {
        let x = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.0 = x;
        let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    }
    pub fn span(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    /// Index below `n`.
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n.saturating_sub(1))
    }
}

/// Straight moulding along X from `x0` to `x1` at height `y`, standing on the facade plane `z`,
/// cut into stones about `stone` long. The profile is `(out, up)`.
pub fn moulding(m: &mut BuildingModel, profile: &[DVec2], x: [f64; 2], y: f64, z: f64, stone: f64, stuff: Stuff) {
    let len = x[1] - x[0];
    if len < 0.02 {
        return;
    }
    let n = (len / stone).round().max(1.0);
    let l = len / n;
    let f = |x: f64| Frame { at: v3(x, 0.0, 0.0), out: DVec3::Z, up: DVec3::Y };
    let shape = m.shape(run_profile(profile, &[f(0.0005), f(l - 0.0005)], false), stuff);
    for i in 0..n as usize {
        m.stand(shape, v3(x[0] + l * i as f64, y, z), 0.0);
    }
}

/// Parts of a French casement window filling an opening `w` by `h`, standing on its sill line at
/// the origin and set `back` into the wall (negative `z`). Two leaves of `rows` panes each, a fixed
/// transom light over them when the opening is tall.
pub fn casement(w: f64, h: f64, rows: u32, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let (fr, z0, z1) = (0.06, back - 0.07, back);
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.004);
    // frame
    join(&mut wood, &bx(v3(-w * 0.5, 0.0, z0), v3(-w * 0.5 + fr, h, z1)));
    join(&mut wood, &bx(v3(w * 0.5 - fr, 0.0, z0), v3(w * 0.5, h, z1)));
    join(&mut wood, &bx(v3(-w * 0.5 + fr, h - fr, z0), v3(w * 0.5 - fr, h, z1)));
    join(&mut wood, &bx(v3(-w * 0.5 + fr, 0.0, z0 - 0.01), v3(w * 0.5 - fr, 0.05, z1 + 0.01)));
    let transom = if h > 2.2 { (h * 0.18).clamp(0.4, 0.7) } else { 0.0 };
    let top = h - fr - transom;
    if transom > 0.0 {
        join(&mut wood, &bx(v3(-w * 0.5 + fr, top - 0.03, z0 - 0.01), v3(w * 0.5 - fr, top + 0.04, z1 + 0.01)));
        join(&mut glass, &bx(v3(-w * 0.5 + fr, top + 0.04, z0 + 0.03), v3(w * 0.5 - fr, h - fr, z0 + 0.036)));
        join(&mut wood, &bx(v3(-0.016, top + 0.04, z0 + 0.02), v3(0.016, h - fr, z0 + 0.05)));
    }
    // two leaves, slightly proud of the frame, meeting on a moulded central post
    let (lw, st, rail) = ((w - 2.0 * fr) * 0.5, 0.055, 0.075);
    for side in [-1.0, 1.0] {
        let (xa, xb) = if side < 0.0 { (-w * 0.5 + fr, 0.0) } else { (0.0, w * 0.5 - fr) };
        let (ya, yb) = (0.05, top - 0.03);
        let zl = [z0 + 0.01, z0 + 0.055];
        join(&mut wood, &bx(v3(xa, ya, zl[0]), v3(xa + st, yb, zl[1])));
        join(&mut wood, &bx(v3(xb - st, ya, zl[0]), v3(xb, yb, zl[1])));
        // bottom rail with a small panel, top rail
        let panel = if h > 1.8 { 0.32 } else { 0.0 };
        join(&mut wood, &bx(v3(xa + st, ya, zl[0]), v3(xb - st, ya + rail + panel, zl[1] - 0.012)));
        join(&mut wood, &bx(v3(xa + st, yb - rail * 0.8, zl[0]), v3(xb - st, yb, zl[1])));
        let (gy0, gy1) = (ya + rail + panel, yb - rail * 0.8);
        let n = rows.max(1);
        for k in 1..n {
            let y = gy0 + (gy1 - gy0) * f64::from(k) / f64::from(n);
            join(&mut wood, &bx(v3(xa + st, y - 0.014, zl[0] + 0.008), v3(xb - st, y + 0.014, zl[1] - 0.008)));
        }
        join(&mut glass, &bx(v3(xa + st, gy0, zl[0] + 0.02), v3(xb - st, gy1, zl[0] + 0.026)));
        let _ = lw;
    }
    join(&mut wood, &bx(v3(-0.022, 0.05, z0 + 0.05), v3(0.022, top - 0.03, z0 + 0.075)));
    vec![(Stuff::PaintedWood, wood), (Stuff::Glass, glass)]
}

/// Shapes of one kind of window, ready to place many times.
#[derive(Clone, Debug, Default)]
pub struct Kit(pub Vec<(u32, DVec3)>);

impl Kit {
    pub fn add(&mut self, m: &mut BuildingModel, parts: Vec<(Stuff, PieceMesh)>, at: DVec3) {
        for (s, p) in parts {
            if !p.indices.is_empty() {
                self.0.push((m.shape(p, s), at));
            }
        }
    }
    /// Places the parts at `at` on a facade that looks along +Z; none of them bears load.
    pub fn put(&self, m: &mut BuildingModel, at: DVec3) {
        let b = m.bears;
        m.bears = false;
        for &(s, o) in &self.0 {
            m.place(s, at + o, DMat3::IDENTITY, DVec3::ONE);
        }
        m.bears = b;
    }
}

/// Chimney pot of fired clay, `h` high, standing on its foot at the origin.
pub fn chimney_pot(h: f64, r: f64) -> PieceMesh {
    let p = [
        v2(r * 1.05, 0.0),
        v2(r * 1.05, h * 0.08),
        v2(r * 0.88, h * 0.12),
        v2(r * 0.80, h * 0.70),
        v2(r * 0.86, h * 0.86),
        v2(r * 0.94, h * 0.90),
        v2(r * 0.94, h * 0.97),
        v2(r * 0.70, h),
        v2(r * 0.66, h * 0.9),
    ];
    lathe(&p, DVec3::ZERO, 14)
}

/// Rail of round bars between posts, with a flat handrail: a plain iron railing panel from
/// `x = 0` to `len`.
pub fn bar_railing(len: f64, h: f64, pitch: f64) -> PieceMesh {
    let mut m = soft_box(v3(0.0, h - 0.035, -0.022), v3(len, h, 0.022), 0.006);
    join(&mut m, &soft_box(v3(0.0, 0.04, -0.012), v3(len, 0.07, 0.012), 0.003));
    let n = (len / pitch).round().max(1.0) as usize;
    for i in 0..=n {
        let x = len * i as f64 / n as f64;
        join(&mut m, &tube(&[v3(x, 0.0, 0.0), v3(x, h - 0.035, 0.0)], 0.008, 6));
    }
    m
}

/// Shop front glass with a painted timber frame (`Stuff::Timber`) filling `w` by `h` set `back` into the wall: a stall
/// riser, two big lights and a fascia board on top.
pub fn shop_front(w: f64, h: f64, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let z = back;
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.006);
    join(&mut wood, &bx(v3(-w * 0.5, 0.0, z - 0.12), v3(w * 0.5, 0.55, z)));
    join(&mut wood, &bx(v3(-w * 0.5, h - 0.5, z - 0.12), v3(w * 0.5, h, z + 0.02)));
    join(&mut wood, &bx(v3(-w * 0.5, 0.55, z - 0.1), v3(-w * 0.5 + 0.09, h - 0.5, z)));
    join(&mut wood, &bx(v3(w * 0.5 - 0.09, 0.55, z - 0.1), v3(w * 0.5, h - 0.5, z)));
    join(&mut wood, &bx(v3(-0.04, 0.55, z - 0.1), v3(0.04, h - 0.5, z)));
    join(&mut wood, &bx(v3(-w * 0.5 + 0.09, h - 0.95, z - 0.1), v3(w * 0.5 - 0.09, h - 0.9, z)));
    join(&mut glass, &bx(v3(-w * 0.5 + 0.09, 0.55, z - 0.07), v3(w * 0.5 - 0.09, h - 0.5, z - 0.064)));
    vec![(Stuff::Timber, wood), (Stuff::Glass, glass)]
}

/// Flat outline in the XY plane turned into a slab `t` thick behind `z = 0`.
pub fn slab(outline: &[DVec2], t: f64, bevel: f64) -> PieceMesh {
    plate(outline, -t, 0.0, bevel)
}

/// How a slope is covered: pieces `width` across and `length` down the slope, laid in courses
/// `gauge` apart (a whole sheet when `gauge` is 0), with a standing seam on one edge when `seam`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    pub width: f64,
    pub length: f64,
    pub gauge: f64,
    pub thick: f64,
    pub seam: bool,
    pub stuff: Stuff,
}

/// Zinc in long sheets with standing seams, as on Paris roofs.
pub const ZINC: Cover = Cover { width: 0.55, length: 0.0, gauge: 0.0, thick: 0.008, seam: true, stuff: Stuff::Zinc };
/// Natural slates in courses.
pub const SLATES: Cover = Cover { width: 0.30, length: 0.50, gauge: 0.21, thick: 0.008, seam: false, stuff: Stuff::Slate };
/// Plain clay tiles in courses.
pub const TILES: Cover = Cover { width: 0.18, length: 0.38, gauge: 0.15, thick: 0.014, seam: false, stuff: Stuff::Terracotta };

/// Covers a plane slope from `a` to `b` (z, y in section; up the slope) between `x[0]` and `x[1]`,
/// leaving out the stretches `gaps` (x from, x to, up to y) for dormers. `back` slopes face -Z.
pub fn sheets(m: &mut BuildingModel, x: [f64; 2], a: DVec2, b: DVec2, gaps: &[(f64, f64, f64)], back: bool, c: &Cover) {
    let n = ((x[1] - x[0]) / c.width).round().max(1.0);
    let w = (x[1] - x[0]) / n;
    let d = b - a;
    let len = d.length();
    let up = v3(0.0, d.y, d.x).normalize();
    let normal = DVec3::X.cross(up).normalize();
    let normal = if normal.y < 0.0 { -normal } else { normal };
    let along = if back { DVec3::NEG_X } else { DVec3::X };
    let turn = DMat3::from_cols(along, up, normal);
    let mut cache: Vec<(i64, u32)> = Vec::new();
    let mut shape = |m: &mut BuildingModel, l: f64| -> u32 {
        let k = (l * 1000.0).round() as i64;
        if let Some(s) = cache.iter().find(|s| s.0 == k) {
            return s.1;
        }
        let mut mesh = soft_box(v3(0.002, 0.0, -c.thick), v3(w - 0.002, l, 0.0), (c.thick * 0.3).min(0.003));
        if c.seam {
            join(&mut mesh, &soft_box(v3(w - 0.012, 0.0, 0.0), v3(w + 0.002, l, 0.03), 0.004));
        }
        let id = m.shape(mesh, c.stuff);
        cache.push((k, id));
        id
    };
    let at = |x: f64, t: f64, lift: f64| {
        let q = a + d * t;
        let xx = if back { x + w } else { x };
        v3(xx, q.y, q.x) + normal * lift
    };
    let b0 = m.bears;
    m.bears = false;
    for i in 0..n as usize {
        let x0 = x[0] + w * i as f64;
        let top = gaps.iter().find(|g| x0 + w > g.0 + 0.01 && x0 < g.1 - 0.01).map(|g| g.2);
        // stretches of the slope to cover: below the dormer and above it
        let spans: Vec<(f64, f64)> = match top {
            None => vec![(0.0, 1.0)],
            Some(y) => {
                let t = ((y - a.y) / d.y).clamp(0.0, 1.0);
                vec![(0.0, (0.35 / len).min(t)), (t, 1.0)]
            }
        };
        for (t0, t1) in spans {
            if t1 - t0 < 1e-3 {
                continue;
            }
            if c.gauge <= 0.0 {
                let s = shape(m, len * (t1 - t0));
                m.place(s, at(x0, t0, 0.0), turn, DVec3::ONE);
            } else {
                // courses from the bottom, each lapping the one below; every second one shifted
                let span = len * (t1 - t0);
                let rows = (span / c.gauge).ceil().max(1.0) as usize;
                let s = shape(m, c.length.min(span + 0.05));
                for r in 0..rows {
                    let t = t0 + (r as f64 * c.gauge) / len;
                    let shift = if r % 2 == 1 { w * 0.5 } else { 0.0 };
                    let lift = c.thick * 0.6 * (r % 2) as f64;
                    if shift > 0.0 && i + 1 == n as usize {
                        continue;
                    }
                    m.place(s, at(x0 + shift, t, lift), turn, DVec3::ONE);
                }
            }
        }
    }
    m.bears = b0;
}

/// How one shape fails to be a single closed solid that can break off on its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolidFault {
    /// Edges used by one triangle only (holes in the skin), after welding points closer than 0.1 mm.
    pub open_edges: usize,
    /// Separate lumps of triangles in the one shape; more than 1 means several parts glued into a piece.
    pub lumps: usize,
}

/// Checks the finest level of a shape: is it one closed skin?
pub fn solid_fault(mesh: &PieceMesh) -> SolidFault {
    use std::collections::HashMap;
    let mut id: HashMap<[i64; 3], u32> = HashMap::new();
    let weld: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|v| {
            let k = v.pos.map(|c| (f64::from(c) * 1e4).round() as i64);
            let n = id.len() as u32;
            *id.entry(k).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    let mut parent: Vec<u32> = (0..id.len() as u32).collect();
    fn root(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for t in mesh.indices.chunks_exact(3) {
        let w = [weld[t[0] as usize], weld[t[1] as usize], weld[t[2] as usize]];
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            parent[ra as usize] = rb;
        }
    }
    let open_edges = edges.values().filter(|&&n| n == 1).count();
    let mut used: Vec<bool> = vec![false; id.len()];
    for &(a, _) in edges.keys() {
        used[a as usize] = true;
    }
    let mut roots = std::collections::HashSet::new();
    for v in 0..id.len() as u32 {
        if used[v as usize] {
            roots.insert(root(&mut parent, v));
        }
    }
    SolidFault { open_edges, lumps: roots.len() }
}

/// Splits a mesh into its lumps: sets of triangles that share points (welded at 0.1 mm).
pub fn lumps(mesh: &PieceMesh) -> Vec<PieceMesh> {
    use std::collections::HashMap;
    let mut id: HashMap<[i64; 3], u32> = HashMap::new();
    let weld: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|v| {
            let k = v.pos.map(|c| (f64::from(c) * 1e4).round() as i64);
            let n = id.len() as u32;
            *id.entry(k).or_insert(n)
        })
        .collect();
    let mut parent: Vec<u32> = (0..id.len() as u32).collect();
    fn root(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for t in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (root(&mut parent, weld[t[k] as usize]), root(&mut parent, weld[t[(k + 1) % 3] as usize]));
            parent[a as usize] = b;
        }
    }
    let mut group: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<(PieceMesh, HashMap<u32, u32>)> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let r = root(&mut parent, weld[t[0] as usize]);
        let g = *group.entry(r).or_insert_with(|| {
            out.push((PieceMesh::default(), HashMap::new()));
            out.len() - 1
        });
        let (m, map) = &mut out[g];
        for &i in t {
            let j = *map.entry(i).or_insert_with(|| {
                m.vertices.push(mesh.vertices[i as usize]);
                (m.vertices.len() - 1) as u32
            });
            m.indices.push(j);
        }
    }
    out.into_iter().map(|o| o.0).collect()
}

/// Rivet heads, bolts and other lumps less than 8 cm across stay on the biggest part of their
/// shape: they come away with the member they hold, not as pieces of their own.
fn keep_small_on_big(mut parts: Vec<PieceMesh>) -> Vec<PieceMesh> {
    let size = |m: &PieceMesh| {
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for v in &m.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        hi.distance(lo)
    };
    if parts.len() < 2 {
        return parts;
    }
    let sizes: Vec<f64> = parts.iter().map(size).collect();
    let big = (0..parts.len()).max_by(|&a, &b| sizes[a].total_cmp(&sizes[b])).unwrap_or(0);
    if sizes[big] < 0.08 {
        return parts;
    }
    let mut keep = Vec::new();
    let mut small = PieceMesh::default();
    for (i, p) in parts.drain(..).enumerate() {
        if i != big && sizes[i] < 0.08 {
            join(&mut small, &p);
        } else {
            keep.push((i == big, p));
        }
    }
    let mut out: Vec<PieceMesh> = Vec::new();
    for (is_big, mut p) in keep {
        if is_big {
            join(&mut p, &small);
        }
        out.push(p);
    }
    out
}

/// The same building taken apart: every shape that holds several separate parts glued into one
/// mesh (a lattice girder of flanges and lacing bars, a roof of zinc sheets) becomes one piece per
/// part, with the stuff, tint, load flag and storey of the piece it came from. Parts of the same
/// form share one shape. Only the finest level is kept: this is the near version, for breaking;
/// the far version stays the model as it was.
pub fn apart(m: &BuildingModel) -> BuildingModel {
    use std::collections::HashMap;
    let mut out = BuildingModel { storeys: m.storeys.clone(), ..Default::default() };
    // first new piece of each old piece, so contacts still name a piece of the same part
    let mut first = Vec::with_capacity(m.pieces.len());
    // per source shape: its parts, each as (shape in `out`, offset of the part from the shape's frame)
    let mut parts: Vec<Option<Vec<(u32, DVec3)>>> = vec![None; m.shapes.len()];
    let mut same: HashMap<(u8, Vec<[i32; 3]>), u32> = HashMap::new();
    for p in &m.pieces {
        let si = p.shape as usize;
        if parts[si].is_none() {
            let shape = &m.shapes[si];
            let mut list = Vec::new();
            for mut part in keep_small_on_big(lumps(&shape.lods[0].mesh)) {
                let at = part.vertices.first().map_or(DVec3::ZERO, |v| DVec3::from(v.pos.map(f64::from)));
                let key: Vec<[i32; 3]> = part
                    .vertices
                    .iter()
                    .map(|v| {
                        let d = DVec3::from(v.pos.map(f64::from)) - at;
                        [(d.x * 2e3).round() as i32, (d.y * 2e3).round() as i32, (d.z * 2e3).round() as i32]
                    })
                    .collect();
                for v in &mut part.vertices {
                    v.pos = (DVec3::from(v.pos.map(f64::from)) - at).as_vec3().to_array();
                }
                let stuff = shape.stuff as u8;
                let id = *same.entry((stuff, key)).or_insert_with(|| out.shape(part, shape.stuff));
                list.push((id, at));
            }
            parts[si] = Some(list);
        }
        let turn = DMat3::from_cols(
            DVec3::new(f64::from(p.m[0][0]), f64::from(p.m[1][0]), f64::from(p.m[2][0])),
            DVec3::new(f64::from(p.m[0][1]), f64::from(p.m[1][1]), f64::from(p.m[2][1])),
            DVec3::new(f64::from(p.m[0][2]), f64::from(p.m[1][2]), f64::from(p.m[2][2])),
        );
        let base = DVec3::new(f64::from(p.m[0][3]), f64::from(p.m[1][3]), f64::from(p.m[2][3]));
        first.push(out.pieces.len() as u32);
        for &(id, at) in parts[si].as_ref().into_iter().flatten() {
            (out.tint, out.bears, out.storey) = (p.tint, p.bears, p.storey);
            let k = out.place(id, base + turn * at, turn, DVec3::ONE);
            out.pieces[k as usize].seed = p.seed;
        }
    }
    out.contacts = m.contacts.iter().map(|c| crate::building_model::Contact { a: first[c.a as usize], b: first[c.b as usize], ..*c }).collect();
    out
}

#[cfg(test)]
mod solid_audit {
    use super::*;
    use crate::landmark_set::SETS;

    /// Lists, for each city building, how many pieces are open skins or glued lumps.
    #[test]
    #[ignore = "report: cargo test --release -p foreplay-polyamour solid_audit -- --ignored --nocapture"]
    fn report() {
        for (set, list) in SETS.iter().filter(|s| matches!(s.0, "London" | "Paris" | "Berlin")) {
            for l in *list {
                let light = (l.build)().expect(l.id);
                let m = apart(&light);
                let bearing = m.pieces.iter().filter(|p| p.bears).count();
                println!("{set} / {}: light {} pieces, apart {} pieces ({bearing} bearing), {} shapes", l.id, light.pieces.len(), m.pieces.len(), m.shapes.len());
                let faults: Vec<SolidFault> = m.shapes.iter().map(|s| solid_fault(&s.lods[0].mesh)).collect();
                let mut open = std::collections::BTreeMap::<String, (usize, usize, usize)>::new();
                for p in &m.pieces {
                    let f = faults[p.shape as usize];
                    let e = open.entry(format!("{:?}", m.shapes[p.shape as usize].stuff)).or_default();
                    e.0 += 1;
                    e.1 += usize::from(f.open_edges > 0);
                    e.2 += usize::from(f.lumps > 1);
                }
                for (s, (n, o, g)) in open {
                    if o + g > 0 {
                        println!("    {s:<12} {n:>6} pieces, {o:>6} open, {g:>6} glued");
                    }
                }
            }
        }
    }
}
