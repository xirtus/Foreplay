// SPDX-License-Identifier: MPL-2.0
//! Tower kit: setbacks, floors, window bays, crowns and spires (`foreplay-polyamour::skyline_kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A tall building is made the way the zoning towers of the 1920s were drawn: a stack of
//! [`Tier`]s, each an outline in plan that holds for a run of floors. Every floor of every outer
//! edge is cut into bays; each bay is a pier, a spandrel under the window, a lintel over it, a
//! window frame and a pane, all separate pieces that can come apart. Shapes that repeat (the unit
//! box, one window of a given size) are made once and laid many times, so a 77 storey tower stays
//! a few thousand shapes.
//!
//! Plan points are `(x, z)` in metres with y up. An outline runs so that the outside of each
//! edge `a -> b` is `(d.y, -d.x)` for `d = b - a`; [`rect`] gives that order.
//!
//! [`square_lathe`] turns a profile of (half width, height) about the vertical with square rings,
//! which gives stepped ziggurats, groin-vault crowns and tapering needles in one call.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{plate, soft_box};
use crate::iron_glass::{Part, part_one, put};
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

pub const FT: f64 = 0.3048;

// ---------------------------------------------------------------------------------------------
// Small mesh writer
// ---------------------------------------------------------------------------------------------

/// Builds a [`PieceMesh`] from points, flat or smooth.
#[derive(Debug, Default)]
pub struct Mesher {
    pub m: PieceMesh,
}

impl Mesher {
    pub fn v(&mut self, p: DVec3, n: DVec3, uv: DVec2, edge: f64) -> u32 {
        self.m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
            uv: uv.as_vec2().to_array(),
            edge: edge as f32,
        });
        (self.m.vertices.len() - 1) as u32
    }

    /// Triangle turned to face along its vertex normals.
    pub fn tri(&mut self, t: [u32; 3]) {
        let p = t.map(|i| DVec3::from(self.m.vertices[i as usize].pos.map(f64::from)));
        let n = t.iter().fold(DVec3::ZERO, |s, &i| {
            s + DVec3::from(self.m.vertices[i as usize].normal.map(f64::from))
        });
        let c = (p[1] - p[0]).cross(p[2] - p[0]);
        if c.length_squared() < 1e-18 {
            return;
        }
        self.m.indices.extend(if c.dot(n) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    }

    pub fn quad(&mut self, q: [u32; 4]) {
        self.tri([q[0], q[1], q[2]]);
        self.tri([q[0], q[2], q[3]]);
    }

    /// Flat polygon facing `n` (fan from the first point; convex only).
    pub fn flat(&mut self, p: &[DVec3], n: DVec3, edge: f64) {
        let t = n.any_orthonormal_vector();
        let b = n.cross(t);
        let ids: Vec<u32> = p
            .iter()
            .map(|&q| self.v(q, n, DVec2::new(q.dot(t), q.dot(b)), edge))
            .collect();
        for i in 1..ids.len().saturating_sub(1) {
            self.tri([ids[0], ids[i], ids[i + 1]]);
        }
    }

    /// Flat polygon with its normal from its winding (counter-clockwise seen from the front).
    pub fn face(&mut self, p: &[DVec3], edge: f64) {
        let mut n = DVec3::ZERO;
        for i in 0..p.len() {
            n += p[i].cross(p[(i + 1) % p.len()]);
        }
        self.flat(p, n.normalize_or(DVec3::Y), edge);
    }

    /// Closed prism from a convex or star-free outline `bottom` moved by `up`.
    pub fn prism(&mut self, bottom: &[DVec3], up: DVec3) {
        let n = bottom.len();
        for i in 0..n {
            let (a, b) = (bottom[i], bottom[(i + 1) % n]);
            self.face(&[a, b, b + up, a + up], 0.5);
        }
        let top: Vec<DVec3> = bottom.iter().map(|&p| p + up).collect();
        self.face(&top, 0.5);
        let rev: Vec<DVec3> = bottom.iter().rev().copied().collect();
        self.face(&rev, 0.5);
    }

    pub fn done(self) -> PieceMesh {
        self.m
    }
}

/// Plate from an outline in plan between two heights.
pub fn floor_plate(outline: &[DVec2], y0: f64, y1: f64, bevel: f64) -> PieceMesh {
    // `plate` wants a counter-clockwise outline in (x, -z) and extrudes along +z.
    let mut p: Vec<DVec2> = outline.iter().map(|q| DVec2::new(q.x, -q.y)).collect();
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    if bevel <= 0.0 {
        return extrude(outline, y0, y1);
    }
    let mut m = plate(&p, y0, y1, bevel);
    // `plate` leaves the underside open; close it so the slab is a solid
    let base = m.vertices.len() as u32;
    for q in &p {
        m.vertices.push(PieceVertex {
            pos: [q.x as f32, q.y as f32, y0 as f32],
            normal: [0.0, 0.0, -1.0],
            uv: q.as_vec2().to_array(),
            edge: 0.5,
        });
    }
    for t in triangulate_region(std::slice::from_ref(&p)) {
        m.indices.extend([base + t[0], base + t[2], base + t[1]]);
    }
    for v in &mut m.vertices {
        let [x, y, z] = v.pos;
        v.pos = [x, z, -y];
        let [nx, ny, nz] = v.normal;
        v.normal = [nx, nz, -ny];
    }
    m
}

/// Closed solid from an outline in plan (any winding, may be concave) between two heights,
/// with sharp edges.
pub fn extrude(outline: &[DVec2], y0: f64, y1: f64) -> PieceMesh {
    let mut p = outline.to_vec();
    // counter-clockwise in (x, -z) is clockwise in (x, z)
    if signed_area(&p) > 0.0 {
        p.reverse();
    }
    let n = p.len();
    let mut me = Mesher::default();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let out = DVec3::new(a.y - b.y, 0.0, b.x - a.x);
        let q = [
            DVec3::new(a.x, y0, a.y),
            DVec3::new(b.x, y0, b.y),
            DVec3::new(b.x, y1, b.y),
            DVec3::new(a.x, y1, a.y),
        ];
        let ids = q.map(|v| me.v(v, out, DVec2::new(v.x + v.z, v.y), 0.5));
        me.quad(ids);
    }
    let flat: Vec<DVec2> = p.iter().map(|q| DVec2::new(q.x, -q.y)).collect();
    let tris = triangulate_region(std::slice::from_ref(&flat));
    for (y, ny) in [(y0, -1.0), (y1, 1.0)] {
        let ids: Vec<u32> = p
            .iter()
            .map(|q| me.v(DVec3::new(q.x, y, q.y), DVec3::Y * ny, *q, 0.5))
            .collect();
        for t in &tris {
            me.tri(t.map(|k| ids[k as usize]));
        }
    }
    me.done()
}

/// Makes every shape of `m` a closed solid, so it has a weight and can be taken apart: a
/// sheet (no volume, such as a flat pane of glass) gets a back `t` behind it and edges round
/// it; a solid with holes (the open end of a tube, an uncapped spire) gets each hole capped.
pub fn seal(m: &mut BuildingModel, t: f64) {
    for s in &mut m.shapes {
        for l in &mut s.lods {
            if let Some(done) = sealed(&l.mesh, t) {
                l.mesh = done;
            }
        }
    }
}

/// [`seal`] for one mesh; `None` when it is closed already.
pub fn sealed(mesh: &PieceMesh, t: f64) -> Option<PieceMesh> {
    let key = |i: u32| mesh.vertices[i as usize].pos.map(|c| (f64::from(c) * 1e4).round() as i64);
    // directed edges by position; a boundary edge has no partner running the other way
    let mut net: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
    let mut first: HashMap<([i64; 3], [i64; 3]), (u32, u32)> = HashMap::new();
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            let (ka, kb) = (key(a), key(b));
            if ka == kb {
                continue;
            }
            *net.entry((ka, kb)).or_default() += 1;
            *net.entry((kb, ka)).or_default() -= 1;
            first.entry((ka, kb)).or_insert((a, b));
        }
    }
    let open: Vec<(u32, u32)> = net
        .iter()
        .filter(|(_, n)| **n > 0)
        .filter_map(|(e, _)| first.get(e).copied())
        .collect();
    if open.is_empty() {
        return None;
    }
    let mut out = mesh.clone();
    let pos = |i: u32| DVec3::from(mesh.vertices[i as usize].pos.map(f64::from));
    let volume: f64 = mesh
        .indices
        .chunks_exact(3)
        .map(|q| pos(q[0]).dot(pos(q[1]).cross(pos(q[2]))) / 6.0)
        .sum();
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for v in &mesh.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let size = (hi - lo).max_element().max(1e-6);
    let push = |out: &mut PieceMesh, p: DVec3, n: DVec3, uv: [f32; 2]| -> u32 {
        out.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
            uv,
            edge: 1.0,
        });
        (out.vertices.len() - 1) as u32
    };
    if volume.abs() < 1e-4 * size * size * size + 1e-9 {
        // a sheet: copy it `t` behind its face, turned round, and close the rim
        let n0 = mesh.vertices.len() as u32;
        // a normal per vertex from the faces round it
        // one normal per point, shared by the copies of a point on a crease, so the back closes
        let mut nor: HashMap<[i64; 3], DVec3> = HashMap::new();
        for q in mesh.indices.chunks_exact(3) {
            let f = (pos(q[1]) - pos(q[0])).cross(pos(q[2]) - pos(q[0]));
            for &i in q {
                *nor.entry(key(i)).or_default() += f.normalize_or_zero();
            }
        }
        for (i, v) in mesh.vertices.iter().enumerate() {
            let n = nor
                .get(&key(i as u32))
                .copied()
                .unwrap_or_default()
                .normalize_or(DVec3::from(v.normal.map(f64::from)));
            push(&mut out, pos(i as u32) - n * t, -n, v.uv);
        }
        for q in mesh.indices.chunks_exact(3) {
            out.indices.extend([q[0] + n0, q[2] + n0, q[1] + n0]);
        }
        for &(a, b) in &open {
            out.indices.extend([b, a, a + n0, b, a + n0, b + n0]);
        }
        return Some(out);
    }
    // a solid with holes: follow each hole round and fan it from its middle
    let mut next: HashMap<[i64; 3], (u32, u32)> = HashMap::new();
    for &(a, b) in &open {
        next.insert(key(a), (a, b));
    }
    let mut used = std::collections::HashSet::new();
    for &(a0, _) in &open {
        if used.contains(&key(a0)) {
            continue;
        }
        let mut ring = Vec::new();
        let mut at = key(a0);
        while let Some(&(a, b)) = next.get(&at) {
            if !used.insert(at) {
                break;
            }
            ring.push((a, b));
            at = key(b);
            if ring.len() > 100_000 {
                break;
            }
        }
        if ring.len() < 2 {
            continue;
        }
        let c = ring.iter().map(|&(a, _)| pos(a)).sum::<DVec3>() / ring.len() as f64;
        // the cap runs against the hole's edges
        let mut n = DVec3::ZERO;
        for &(a, b) in &ring {
            n += pos(b).cross(pos(a));
        }
        let ci = push(&mut out, c, n, [0.0, 0.0]);
        for &(a, b) in &ring {
            let (pa, pb) = (push(&mut out, pos(a), n, [0.0, 0.0]), push(&mut out, pos(b), n, [0.0, 0.0]));
            out.indices.extend([pb, pa, ci]);
        }
    }
    Some(out)
}

pub fn signed_area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// Rectangle centred on `c`, in kit order.
pub fn rect(c: DVec2, half: DVec2) -> Vec<DVec2> {
    vec![
        c + DVec2::new(-half.x, -half.y),
        c + DVec2::new(half.x, -half.y),
        c + DVec2::new(half.x, half.y),
        c + DVec2::new(-half.x, half.y),
    ]
}

/// Rectangle with each corner cut in by a square notch of side `notch` (the stepped corners
/// of Art Deco shafts). Kit order.
pub fn notched(c: DVec2, half: DVec2, notch: f64) -> Vec<DVec2> {
    let (x, z, k) = (half.x, half.y, notch);
    [
        (-x + k, -z),
        (x - k, -z),
        (x - k, -z + k),
        (x, -z + k),
        (x, z - k),
        (x - k, z - k),
        (x - k, z),
        (-x + k, z),
        (-x + k, z - k),
        (-x, z - k),
        (-x, -z + k),
        (-x + k, -z + k),
    ]
    .iter()
    .map(|&(a, b)| c + DVec2::new(a, b))
    .collect()
}

/// Outline moved outwards by `d` on every edge (inwards when negative). Works on outlines with
/// right-angle notches too.
pub fn grow(p: &[DVec2], d: f64) -> Vec<DVec2> {
    let n = p.len();
    (0..n)
        .map(|i| {
            let e0 = (p[i] - p[(i + n - 1) % n]).normalize_or_zero();
            let e1 = (p[(i + 1) % n] - p[i]).normalize_or_zero();
            let (n0, n1) = (DVec2::new(e0.y, -e0.x), DVec2::new(e1.y, -e1.x));
            p[i] + (n0 + n1) * (d / (1.0 + n0.dot(n1)).max(0.2))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Shared shapes
// ---------------------------------------------------------------------------------------------

/// Shapes made once and laid many times.
#[derive(Debug, Default)]
pub struct Kit {
    boxes: HashMap<Stuff, u32>,
    windows: HashMap<[i64; 4], (Part, Part)>,
    sections: HashMap<[i64; 4], u32>,
    /// Count of pieces laid by kind, for the facts.
    pub windows_laid: usize,
    /// The structure inside: when set, [`lay_tiers`] builds columns, beams, slabs cut per bay and
    /// a core, so the tower can be taken apart; when not, one slab a floor and a dark core.
    pub frame: Option<Frame>,
}

/// What a tower's structure is made of and how it is laid out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub column: Stuff,
    pub beam: Stuff,
    pub slab: Stuff,
    /// Walls round the lift and stair shafts.
    pub core: Stuff,
    /// Whether the core walls carry load (a concrete core) or only close the shafts (tile).
    pub core_bears: bool,
    /// Column lines: spacing, and where one line runs, shared by every tier so setbacks stack.
    pub grid: DVec2,
    pub origin: DVec2,
    /// Core as a share of the tier's length and depth (x, z).
    pub core_share: DVec2,
    /// Smallest and largest column section (square side of the H) from top floor to bottom.
    pub column_min: f64,
    pub column_max: f64,
    /// Slab thickness.
    pub slab_thick: f64,
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            column: Stuff::Steel,
            beam: Stuff::Steel,
            slab: Stuff::Concrete,
            core: Stuff::Concrete,
            core_bears: true,
            grid: DVec2::splat(8.5),
            origin: DVec2::ZERO,
            core_share: DVec2::new(0.4, 0.3),
            column_min: 0.3,
            column_max: 0.75,
            slab_thick: 0.3,
        }
    }
}

const UNIT_BEVEL: f64 = 0.006;

impl Kit {
    /// An I (or H) section `d` deep and `b` wide, one long along x, made once per size.
    pub fn section(&mut self, m: &mut BuildingModel, stuff: Stuff, d: f64, b: f64) -> u32 {
        let key = [
            stuff as i64,
            (d * 1000.0).round() as i64,
            (b * 1000.0).round() as i64,
            0,
        ];
        if let Some(&s) = self.sections.get(&key) {
            return s;
        }
        let tf = (d * 0.06).max(0.012);
        let tw = (d * 0.035).max(0.01);
        let (h, w) = (d * 0.5, b * 0.5);
        // outline in (y, z), counter-clockwise seen from +x
        let pts = [
            (-h, -w),
            (-h, w),
            (-h + tf, w),
            (-h + tf, tw * 0.5),
            (h - tf, tw * 0.5),
            (h - tf, w),
            (h, w),
            (h, -w),
            (h - tf, -w),
            (h - tf, -tw * 0.5),
            (-h + tf, -tw * 0.5),
            (-h + tf, -w),
        ];
        let mut bottom: Vec<DVec3> = pts.iter().map(|&(y, z)| DVec3::new(-0.5, y, z)).collect();
        // the bottom's winding must point along +x
        let n: DVec3 = (0..bottom.len())
            .map(|i| bottom[i].cross(bottom[(i + 1) % bottom.len()]))
            .sum();
        if n.x < 0.0 {
            bottom.reverse();
        }
        // sides flat, ends triangulated (the I is not convex)
        let mut me = Mesher::default();
        let k = bottom.len();
        for i in 0..k {
            let (a, b) = (bottom[i], bottom[(i + 1) % k]);
            me.face(&[a, b, b + DVec3::X, a + DVec3::X], 0.5);
        }
        let flat: Vec<DVec2> = bottom.iter().map(|q| DVec2::new(q.y, q.z)).collect();
        let flat = if signed_area(&flat) < 0.0 {
            flat.into_iter().rev().collect()
        } else {
            flat
        };
        let tris = triangulate_region(std::slice::from_ref(&flat));
        for (x, nx) in [(-0.5, -1.0), (0.5, 1.0)] {
            let ids: Vec<u32> = flat
                .iter()
                .map(|q| me.v(DVec3::new(x, q.x, q.y), DVec3::new(nx, 0.0, 0.0), *q, 0.5))
                .collect();
            for t in &tris {
                // (y, z) counter-clockwise faces +x
                if nx > 0.0 {
                    me.tri([ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]]);
                } else {
                    me.tri([ids[t[0] as usize], ids[t[2] as usize], ids[t[1] as usize]]);
                }
            }
        }
        let id = m.shape(me.done(), stuff);
        self.sections.insert(key, id);
        id
    }

    /// A block between two corners, as a scaled copy of one shared box.
    pub fn slab(&mut self, m: &mut BuildingModel, lo: DVec3, hi: DVec3, stuff: Stuff) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let (a, b) = (lo.min(hi), lo.max(hi));
        m.place(
            s,
            (a + b) * 0.5,
            DMat3::IDENTITY,
            (b - a).max(DVec3::splat(1e-3)),
        )
    }

    /// A block in a turned frame: `along`, up and `out` span it from `at`.
    /// Like [`Kit::slab_in`] on a face that leans in by `lean` radians as it rises from y = 0
    /// (a pyramid's sides): `d` is measured from the leaning face, `y` is height.
    #[allow(clippy::too_many_arguments)]
    pub fn leaning(
        &mut self,
        m: &mut BuildingModel,
        f: &EdgeFrame,
        u: [f64; 2],
        y: [f64; 2],
        d: [f64; 2],
        lean: f64,
        stuff: Stuff,
    ) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let yc = (y[0] + y[1]) * 0.5;
        let dc = (d[0] + d[1]) * 0.5 - yc * lean.tan();
        let at = f.at((u[0] + u[1]) * 0.5, yc, dc);
        let turn = f.window_turn() * DMat3::from_rotation_x(-lean);
        let scale = DVec3::new(
            (u[1] - u[0]).abs().max(1e-3),
            ((y[1] - y[0]) / lean.cos()).abs().max(1e-3),
            (d[1] - d[0]).abs().max(1e-3),
        );
        m.place(s, at, turn, scale)
    }

    pub fn slab_in(
        &mut self,
        m: &mut BuildingModel,
        f: &EdgeFrame,
        u: [f64; 2],
        y: [f64; 2],
        d: [f64; 2],
        stuff: Stuff,
    ) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let mid = f.at(
            (u[0] + u[1]) * 0.5,
            (y[0] + y[1]) * 0.5,
            (d[0] + d[1]) * 0.5,
        );
        let size = DVec3::new(
            (u[1] - u[0]).abs(),
            (y[1] - y[0]).abs(),
            (d[1] - d[0]).abs(),
        )
        .max(DVec3::splat(1e-3));
        m.place(s, mid, f.turn(), size)
    }

    /// A window of `w` by `h` with `lights` panes across and `rows` up: frame and glass, made
    /// once per size.
    pub fn window(
        &mut self,
        m: &mut BuildingModel,
        w: f64,
        h: f64,
        lights: u32,
        rows: u32,
        frame: Stuff,
    ) -> (Part, Part) {
        let key = [
            (w * 1000.0) as i64,
            (h * 1000.0) as i64,
            i64::from(lights * 16 + rows),
            frame as i64,
        ];
        if let Some(p) = self.windows.get(&key) {
            return *p;
        }
        let mut f = PieceMesh::default();
        let (t, d) = (0.06_f64.min(w * 0.1), 0.08);
        let bar = |f: &mut PieceMesh, lo: DVec3, hi: DVec3| {
            crate::building_trim::join(f, &soft_box(lo, hi, 0.006));
        };
        let x0 = -w * 0.5;
        bar(&mut f, DVec3::new(x0, 0.0, -d), DVec3::new(x0 + t, h, 0.0));
        bar(
            &mut f,
            DVec3::new(-x0 - t, 0.0, -d),
            DVec3::new(-x0, h, 0.0),
        );
        bar(
            &mut f,
            DVec3::new(x0, 0.0, -d),
            DVec3::new(-x0, t * 1.4, 0.0),
        );
        bar(&mut f, DVec3::new(x0, h - t, -d), DVec3::new(-x0, h, 0.0));
        for i in 1..lights {
            let x = x0 + w * f64::from(i) / f64::from(lights);
            bar(
                &mut f,
                DVec3::new(x - t * 0.35, 0.0, -d * 0.8),
                DVec3::new(x + t * 0.35, h, -0.01),
            );
        }
        for j in 1..rows {
            let y = h * f64::from(j) / f64::from(rows);
            bar(
                &mut f,
                DVec3::new(x0, y - t * 0.45, -d * 0.9),
                DVec3::new(-x0, y + t * 0.45, 0.0),
            );
        }
        let glass = soft_box(
            DVec3::new(x0 + t * 0.5, t * 0.5, -d * 0.62),
            DVec3::new(-x0 - t * 0.5, h - t * 0.5, -d * 0.55),
            0.001,
        );
        let pair = (part_one(m, f, frame), part_one(m, glass, Stuff::Glass));
        self.windows.insert(key, pair);
        pair
    }
}

/// Frame of one outer edge: `u` along it, `y` up, `d` outwards from the wall face.
#[derive(Clone, Copy, Debug)]
pub struct EdgeFrame {
    pub a: DVec2,
    pub along: DVec2,
    pub out: DVec2,
    pub len: f64,
}

impl EdgeFrame {
    pub fn new(a: DVec2, b: DVec2) -> Self {
        let d = b - a;
        let along = d.normalize_or(DVec2::X);
        Self {
            a,
            along,
            out: DVec2::new(along.y, -along.x),
            len: d.length(),
        }
    }

    pub fn at(&self, u: f64, y: f64, d: f64) -> DVec3 {
        let p = self.a + self.along * u + self.out * d;
        DVec3::new(p.x, y, p.y)
    }

    /// Local x along the edge, y up, z outwards; right-handed.
    pub fn turn(&self) -> DMat3 {
        let x = DVec3::new(self.along.x, 0.0, self.along.y);
        let z = DVec3::new(self.out.x, 0.0, self.out.y);
        // x cross y = z must hold; when it does not, the edge runs the other way round.
        let y = z.cross(x);
        DMat3::from_cols(x, y, z)
    }

    /// Turn for a window part, whose outside is +z and which is symmetric across.
    pub fn window_turn(&self) -> DMat3 {
        let z = DVec3::new(self.out.x, 0.0, self.out.y);
        let x = DVec3::Y.cross(z);
        DMat3::from_cols(x, DVec3::Y, z)
    }
}

// ---------------------------------------------------------------------------------------------
// Facades
// ---------------------------------------------------------------------------------------------

/// How one floor of one edge is cut into bays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bays {
    /// Bay width aimed at.
    pub bay: f64,
    pub window_w: f64,
    pub window_h: f64,
    /// Height of the sill above the floor.
    pub sill: f64,
    /// Solid wall kept at each end of the edge.
    pub end: f64,
    /// Wall thickness behind the face.
    pub depth: f64,
    /// How far the window frame sits in from the face.
    pub reveal: f64,
    pub lights: u32,
    pub rows: u32,
    pub pier: Stuff,
    pub pier_tint: f32,
    /// Under and over the windows.
    pub spandrel: Stuff,
    pub spandrel_tint: f32,
    /// Spandrels stand proud of (positive) or behind (negative) the piers.
    pub spandrel_out: f64,
    pub frame: Stuff,
}

impl Bays {
    pub fn brick(bay: f64, window_w: f64, window_h: f64, sill: f64) -> Self {
        Self {
            bay,
            window_w,
            window_h,
            sill,
            end: 0.6,
            depth: 0.42,
            reveal: 0.14,
            lights: 1,
            rows: 2,
            pier: Stuff::Brick,
            pier_tint: 0.0,
            spandrel: Stuff::Brick,
            spandrel_tint: 0.0,
            spandrel_out: 0.0,
            frame: Stuff::Steel,
        }
    }
}

/// What one floor of an edge gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Floor {
    Bays(Bays),
    /// Solid wall of one stuff and tint, as thick as given.
    Blank(Stuff, f32, f64),
    /// Nothing; another part fills it.
    Open,
}

/// Lays one floor of one edge. Returns the windows laid.
pub fn lay_edge_floor(
    m: &mut BuildingModel,
    kit: &mut Kit,
    f: &EdgeFrame,
    y0: f64,
    h: f64,
    floor: &Floor,
) -> usize {
    match *floor {
        Floor::Open => 0,
        Floor::Blank(stuff, tint, depth) => {
            let t = m.tint;
            m.tint = tint;
            kit.slab_in(m, f, [0.0, f.len], [y0, y0 + h], [-depth, 0.0], stuff);
            m.tint = t;
            0
        }
        Floor::Bays(b) => {
            let span = f.len - 2.0 * b.end;
            let n = if span > b.window_w + 0.2 {
                ((span / b.bay).round() as usize).max(1)
            } else {
                0
            };
            let t0 = m.tint;
            if n == 0 {
                m.tint = b.pier_tint;
                kit.slab_in(m, f, [0.0, f.len], [y0, y0 + h], [-b.depth, 0.0], b.pier);
                m.tint = t0;
                return 0;
            }
            let bay = span / n as f64;
            let ww = b.window_w.min(bay - 0.12);
            let wh = b.window_h.min(h - b.sill - 0.1);
            let (wp, gp) = kit.window(m, ww, wh, b.lights, b.rows, b.frame);
            let turn = f.window_turn();
            // piers: ends and between windows
            m.tint = b.pier_tint;
            let mut edge_u = 0.0;
            for i in 0..=n {
                let next = if i == n {
                    f.len
                } else {
                    b.end + bay * (i as f64 + 0.5) - ww * 0.5
                };
                kit.slab_in(m, f, [edge_u, next], [y0, y0 + h], [-b.depth, 0.0], b.pier);
                edge_u = next + ww;
            }
            m.tint = b.spandrel_tint;
            let so = b.spandrel_out;
            for i in 0..n {
                let c = b.end + bay * (i as f64 + 0.5);
                let u = [c - ww * 0.5, c + ww * 0.5];
                let (uu, front) = if so > 0.0 {
                    ([u[0] - 0.02, u[1] + 0.02], so)
                } else {
                    (u, so)
                };
                kit.slab_in(m, f, uu, [y0, y0 + b.sill], [-b.depth, front], b.spandrel);
                kit.slab_in(
                    m,
                    f,
                    uu,
                    [y0 + b.sill + wh, y0 + h],
                    [-b.depth, front],
                    b.spandrel,
                );
                let at = f.at(c, y0 + b.sill, -b.reveal);
                put(m, wp, at, turn);
                put(m, gp, at, turn);
            }
            m.tint = t0;
            kit.windows_laid += n;
            n
        }
    }
}

/// One run of floors with the same outline.
#[derive(Clone, Debug, PartialEq)]
pub struct Tier {
    pub outline: Vec<DVec2>,
    /// First floor and one past the last, as indices into the level list.
    pub floors: [usize; 2],
}

/// What [`lay_tiers`] counted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TowerFacts {
    pub floors: usize,
    pub windows: usize,
    pub top_floor: f64,
    /// Gross floor area in square metres.
    pub floor_area: f64,
}

/// Lays tiers: walls by `style(floor, edge)`, a slab per floor, a dark core so the windows do not
/// show daylight through, and a roof with a coping at each tier top. `levels[i]` is the
/// elevation of floor `i`; there is one more level than there are floors.
pub fn lay_tiers(
    m: &mut BuildingModel,
    kit: &mut Kit,
    tiers: &[Tier],
    levels: &[f64],
    style: &dyn Fn(usize, usize, &Tier) -> Floor,
    coping: Stuff,
) -> TowerFacts {
    let mut facts = TowerFacts::default();
    let (old_bears, old_storey) = (m.bears, m.storey);
    let framed = kit.frame.is_some();
    for (ti, t) in tiers.iter().enumerate() {
        let n = t.outline.len();
        let [f0, f1] = t.floors;
        let area = signed_area(&t.outline).abs();
        for fl in f0..f1 {
            let (y0, y1) = (levels[fl], levels[fl + 1]);
            note_storey(m, fl, &t.outline, y0, y1 - y0);
            m.storey = fl as u16;
            if framed {
                // the skin hangs on the frame
                m.bears = false;
            }
            for e in 0..n {
                let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
                facts.windows += lay_edge_floor(m, kit, &f, y0, y1 - y0, &style(fl, e, t));
            }
            facts.floor_area += area;
        }
        let inner = grow(&t.outline, -0.42);
        let (y0, y1) = (levels[f0], levels[f1]);
        let old = m.tint;
        m.tint = 0.0;
        if let Some(fr) = kit.frame {
            lay_frame(m, kit, &fr, tiers, ti, levels);
        } else {
            m.bears = old_bears;
            for fl in f0..f1 {
                m.storey = fl as u16;
                let y = levels[fl];
                m.once(
                    floor_plate(&inner, y - 0.05, y + 0.25, 0.0),
                    Stuff::Concrete,
                );
            }
            let core = grow(&t.outline, -4.5);
            if signed_area(&core).abs() > 4.0 {
                m.storey = f0 as u16;
                m.once(floor_plate(&core, y0 + 0.25, y1 - 0.05, 0.0), Stuff::Dark);
            }
            // roof of this tier, with a coping
            m.storey = (f1 - 1) as u16;
            m.once(
                floor_plate(&inner, y1 - 0.05, y1 + 0.35, 0.0),
                Stuff::Concrete,
            );
        }
        m.storey = (f1 - 1) as u16;
        if framed {
            m.bears = false;
        }
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(
                m,
                &f,
                [-0.08, f.len + 0.08],
                [y1, y1 + 1.1],
                [-0.45, 0.08],
                coping,
            );
            kit.slab_in(
                m,
                &f,
                [-0.12, f.len + 0.12],
                [y1 + 1.1, y1 + 1.25],
                [-0.5, 0.12],
                coping,
            );
        }
        m.tint = old;
        facts.floors = facts.floors.max(f1);
        facts.top_floor = facts.top_floor.max(levels[f1 - 1]);
    }
    m.bears = old_bears;
    m.storey = old_storey;
    facts
}

/// Records floor `fl` in the model's storeys, keeping the largest outline laid at that floor.
pub fn note_storey(
    m: &mut BuildingModel,
    fl: usize,
    outline: &[DVec2],
    elevation: f64,
    height: f64,
) {
    while m.storeys.len() <= fl {
        m.storeys.push(Storey {
            outline: Vec::new(),
            holes: Vec::new(),
            elevation,
            height,
        });
    }
    // inside face of the walls, counter-clockwise in (x, -z)
    let mut p: Vec<DVec2> = grow(outline, -0.45)
        .iter()
        .map(|q| DVec2::new(q.x, -q.y))
        .collect();
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    let s = &mut m.storeys[fl];
    if signed_area(&p).abs() > signed_area(&s.outline).abs() {
        s.outline = p;
        s.elevation = elevation;
        s.height = height;
    }
}

/// Whether `q` lies inside the outline.
pub fn inside(p: &[DVec2], q: DVec2) -> bool {
    let mut c = false;
    let n = p.len();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) / (b.y - a.y) * (b.x - a.x) {
            c = !c;
        }
    }
    c
}

/// The part of `p` inside the box `lo..hi` (Sutherland-Hodgman against the box's four sides).
pub fn clip_box(p: &[DVec2], lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    let mut out = p.to_vec();
    for (axis, bound, keep_below) in [
        (0, lo.x, false),
        (0, hi.x, true),
        (1, lo.y, false),
        (1, hi.y, true),
    ] {
        let inn = |q: DVec2| {
            let v = if axis == 0 { q.x } else { q.y };
            if keep_below { v <= bound } else { v >= bound }
        };
        let cut = |a: DVec2, b: DVec2| {
            let (va, vb) = if axis == 0 { (a.x, b.x) } else { (a.y, b.y) };
            a + (b - a) * ((bound - va) / (vb - va))
        };
        let src = std::mem::take(&mut out);
        let n = src.len();
        for i in 0..n {
            let (a, b) = (src[(i + n - 1) % n], src[i]);
            match (inn(a), inn(b)) {
                (true, true) => out.push(b),
                (true, false) => out.push(cut(a, b)),
                (false, true) => {
                    out.push(cut(a, b));
                    out.push(b);
                }
                (false, false) => {}
            }
        }
        if out.len() < 3 {
            return Vec::new();
        }
    }
    // drop repeated points and points on a straight run, which would leave slivers
    let mut keep: Vec<DVec2> = Vec::new();
    for q in out {
        if keep.last().is_none_or(|l| l.distance(q) > 1e-5) {
            keep.push(q);
        }
    }
    while keep.len() > 1 && keep[0].distance(keep[keep.len() - 1]) <= 1e-5 {
        keep.pop();
    }
    loop {
        let n = keep.len();
        if n < 3 {
            return Vec::new();
        }
        let bend = (0..n).position(|i| {
            let (a, b, c) = (keep[(i + n - 1) % n], keep[i], keep[(i + 1) % n]);
            (b - a).perp_dot(c - b).abs() < 1e-7 * (1.0 + (c - a).length_squared())
        });
        match bend {
            Some(i) => {
                keep.remove(i);
            }
            None => return keep,
        }
    }
}

/// Column lines of one tier along one axis: the shared grid inside, plus a line just inside each
/// face so the edges are carried.
fn frame_lines(lo: f64, hi: f64, grid: f64, origin: f64, inset: f64) -> Vec<f64> {
    let (a, b) = (lo + inset, hi - inset);
    let mut v = vec![a];
    let mut k = ((a - origin) / grid).floor() + 1.0;
    loop {
        let x = origin + k * grid;
        if x > b - grid * 0.3 {
            break;
        }
        if x > a + grid * 0.3 {
            v.push(x);
        }
        k += 1.0;
    }
    v.push(b);
    // no bay wider than the grid, so slabs stay within one bay
    let mut out = vec![v[0]];
    for w in v.windows(2) {
        let k = ((w[1] - w[0]) / (grid * 1.02)).ceil().max(1.0) as usize;
        for i in 1..=k {
            out.push(w[0] + (w[1] - w[0]) * i as f64 / k as f64);
        }
    }
    out
}

/// Columns, beams, slabs one a bay, and the core of tier `ti`, every piece on its storey. Columns
/// run two storeys between splices like the tiers of a real steel frame; beams run from column to
/// column under each slab; slabs are cut on the column lines.
pub fn lay_frame(
    m: &mut BuildingModel,
    kit: &mut Kit,
    fr: &Frame,
    tiers: &[Tier],
    ti: usize,
    levels: &[f64],
) {
    let t = &tiers[ti];
    let [f0, f1] = t.floors;
    let top = tiers.iter().map(|t| t.floors[1]).max().unwrap_or(f1);
    let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
    for q in &t.outline {
        lo = lo.min(*q);
        hi = hi.max(*q);
    }
    let inset = 0.45 + fr.column_max * 0.5 + 0.1;
    let xs = frame_lines(lo.x, hi.x, fr.grid.x, fr.origin.x, inset);
    let zs = frame_lines(lo.y, hi.y, fr.grid.y, fr.origin.y, inset);
    let inner = grow(&t.outline, -0.42);
    let held = grow(&t.outline, -0.3);
    // the core: on column lines round the middle, if it fits inside this tier
    let mid = (lo + hi) * 0.5;
    let near = |v: &[f64], x: f64| -> usize {
        let mut best = 0;
        for (i, &a) in v.iter().enumerate() {
            if (a - x).abs() < (v[best] - x).abs() {
                best = i;
            }
        }
        best
    };
    let half = (hi - lo) * fr.core_share * 0.5;
    let (cx0, cx1) = (near(&xs, mid.x - half.x), near(&xs, mid.x + half.x));
    let (cz0, cz1) = (near(&zs, mid.y - half.y), near(&zs, mid.y + half.y));
    let core = if cx1 > cx0 && cz1 > cz0 && xs.len() > 3 && zs.len() > 3 {
        let (a, b) = (DVec2::new(xs[cx0], zs[cz0]), DVec2::new(xs[cx1], zs[cz1]));
        let corners = [a, b, DVec2::new(a.x, b.y), DVec2::new(b.x, a.y)];
        corners.iter().all(|&c| inside(&held, c)).then_some((a, b))
    } else {
        None
    };
    let in_core = |q: DVec2| core.is_some_and(|(a, b)| q.cmpgt(a).all() && q.cmplt(b).all());
    // upper tiers that start where this one stops cover part of its roof with their own floor
    let covered = |q: DVec2| {
        tiers
            .iter()
            .any(|u| u.floors[0] == f1 && inside(&grow(&u.outline, -0.42), q))
    };
    let st = fr.slab_thick;
    let old_bears = m.bears;
    // slabs and beams for each floor of the tier and its roof
    for fl in f0..=f1 {
        let y = levels[fl];
        let roof = fl == f1;
        m.storey = fl.min(f1 - 1) as u16;
        m.bears = true;
        let slab_top = y + st - 0.05;
        let slab_bot = y - 0.05;
        // slab panels between column lines, the edge panels out to the skin
        for i in 0..xs.len() - 1 {
            for j in 0..zs.len() - 1 {
                let a = DVec2::new(
                    if i == 0 { lo.x } else { xs[i] },
                    if j == 0 { lo.y } else { zs[j] },
                );
                let b = DVec2::new(
                    if i + 2 == xs.len() { hi.x } else { xs[i + 1] },
                    if j + 2 == zs.len() { hi.y } else { zs[j + 1] },
                );
                let c = DVec2::new((xs[i] + xs[i + 1]) * 0.5, (zs[j] + zs[j + 1]) * 0.5);
                if in_core(c) && !roof && fl != 0 {
                    continue; // lift and stair shafts stay open
                }
                if roof && covered(c) {
                    continue;
                }
                let piece = clip_box(&inner, a, b);
                if piece.len() < 3 || signed_area(&piece).abs() < 0.3 {
                    continue;
                }
                m.once(floor_plate(&piece, slab_bot, slab_top, 0.0), fr.slab);
            }
        }
        if fl == 0 {
            continue; // the ground floor slab lies on the ground
        }
        // beams under the slab, column to column, where both ends are held
        for (along_x, lines, cross) in [(true, &xs, &zs), (false, &zs, &xs)] {
            for &c in cross.iter() {
                for w in lines.windows(2) {
                    let midp = if along_x {
                        DVec2::new((w[0] + w[1]) * 0.5, c)
                    } else {
                        DVec2::new(c, (w[0] + w[1]) * 0.5)
                    };
                    if !inside(&held, midp) || (roof && covered(midp)) {
                        continue;
                    }
                    let span = w[1] - w[0];
                    let (d, b) = if span > 6.0 {
                        (0.6, 0.23)
                    } else {
                        (0.45, 0.19)
                    };
                    let sec = kit.section(m, fr.beam, d, b);
                    let mid3 = DVec3::new(midp.x, slab_bot - d * 0.5, midp.y);
                    let turn = if along_x {
                        DMat3::IDENTITY
                    } else {
                        DMat3::from_cols(DVec3::Z, DVec3::Y, DVec3::NEG_X)
                    };
                    m.place(sec, mid3, turn, DVec3::new(span, 1.0, 1.0));
                }
            }
        }
    }
    // columns, two storeys a length, heavier lower down
    let mut fl = f0;
    while fl < f1 {
        let next = (fl + 2).min(f1);
        let (y0, y1) = (levels[fl] + st - 0.05, levels[next] - 0.05);
        let load = (top - fl) as f64 / top.max(1) as f64;
        let side = ((fr.column_min + (fr.column_max - fr.column_min) * load) * 20.0).round() / 20.0;
        let sec = kit.section(m, fr.column, side, side);
        m.storey = fl as u16;
        m.bears = true;
        for &x in &xs {
            for &z in &zs {
                let q = DVec2::new(x, z);
                if !inside(&held, q) {
                    continue;
                }
                m.place(
                    sec,
                    DVec3::new(x, (y0 + y1) * 0.5, z),
                    DMat3::from_cols(DVec3::Y, DVec3::X, DVec3::NEG_Z),
                    DVec3::new(y1 - y0, 1.0, 1.0),
                );
            }
        }
        fl = next;
    }
    // core walls in panels up to 3 m, between the slabs
    if let Some((a, b)) = core {
        let corners = [a, DVec2::new(b.x, a.y), b, DVec2::new(a.x, b.y)];
        m.bears = fr.core_bears;
        let wall = 0.25;
        for fl in f0..f1 {
            m.storey = fl as u16;
            let (y0, y1) = (levels[fl] + st - 0.05, levels[fl + 1] - 0.05);
            for e in 0..4 {
                let (p, q) = (corners[e], corners[(e + 1) % 4]);
                let len = (q - p).length();
                let k = (len / 3.0).ceil().max(1.0) as usize;
                let dir = (q - p) / len;
                let out = DVec2::new(dir.y, -dir.x);
                for s in 0..k {
                    // panels stop short of the columns at the corners
                    let u0 = len * s as f64 / k as f64 + if s == 0 { 0.3 } else { 0.0 };
                    let u1 = len * (s + 1) as f64 / k as f64 - if s + 1 == k { 0.3 } else { 0.0 };
                    let pa = p + dir * u0 - out * wall * 0.5;
                    let pb = p + dir * u1 + out * wall * 0.5;
                    kit.slab(
                        m,
                        DVec3::new(pa.x, y0, pa.y),
                        DVec3::new(pb.x, y1, pb.y),
                        fr.core,
                    );
                }
            }
        }
    }
    m.bears = old_bears;
}

/// Floor elevations: a ground floor of `ground`, then `n - 1` floors of `typical`.
pub fn levels(n: usize, ground: f64, typical: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                ground + typical * (i - 1) as f64
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Square lathe
// ---------------------------------------------------------------------------------------------

/// Turns `profile` (half width, height), listed bottom to top, about the vertical through `at`
/// with square rings whose corners are cut by `chamfer` times the half width. Each side is its own
/// smooth strip, so the hips stay sharp. The top is closed if the last half width is not zero.
pub fn square_lathe(profile: &[DVec2], at: DVec3, chamfer: f64) -> PieceMesh {
    let mut mm = Mesher::default();
    let ring = |r: f64| -> Vec<DVec2> {
        let k = r * chamfer;
        if chamfer > 1e-9 {
            vec![
                DVec2::new(r, -r + k),
                DVec2::new(r, r - k),
                DVec2::new(r - k, r),
                DVec2::new(-r + k, r),
                DVec2::new(-r, r - k),
                DVec2::new(-r, -r + k),
                DVec2::new(-r + k, -r),
                DVec2::new(r - k, -r),
            ]
        } else {
            vec![
                DVec2::new(r, -r),
                DVec2::new(r, r),
                DVec2::new(-r, r),
                DVec2::new(-r, -r),
            ]
        }
    };
    let sides = ring(1.0).len();
    let np = profile.len();
    for s in 0..sides {
        let mut rows: Vec<[u32; 2]> = Vec::new();
        for (i, q) in profile.iter().enumerate() {
            let r0 = ring(q.x.max(0.0));
            let (a, b) = (r0[s], r0[(s + 1) % sides]);
            let pa = at + DVec3::new(a.x, q.y, a.y);
            let pb = at + DVec3::new(b.x, q.y, b.y);
            // normal from neighbours along the profile
            let prev = profile[i.saturating_sub(1)];
            let next = profile[(i + 1).min(np - 1)];
            let d = next - prev;
            let mid = (r0[s] + r0[(s + 1) % sides]) * 0.5;
            let side_out = if mid.length() > 1e-9 {
                mid.normalize()
            } else {
                let u = ring(1.0);
                ((u[s] + u[(s + 1) % sides]) * 0.5).normalize()
            };
            // tangent along the profile in (out, up) is d; normal is (d.y, -d.x)
            let n2 = DVec2::new(d.y, -d.x).normalize_or(DVec2::X);
            let n = DVec3::new(side_out.x * n2.x, n2.y, side_out.y * n2.x);
            let uv_v = q.y;
            rows.push([
                mm.v(pa, n, DVec2::new(-q.x, uv_v), 0.1),
                mm.v(pb, n, DVec2::new(q.x, uv_v), 0.1),
            ]);
        }
        for w in rows.windows(2) {
            mm.quad([w[0][0], w[0][1], w[1][1], w[1][0]]);
        }
    }
    if let Some(top) = profile.last()
        && top.x > 1e-6
    {
        let r = ring(top.x);
        let p: Vec<DVec3> = r.iter().map(|q| at + DVec3::new(q.x, top.y, q.y)).collect();
        mm.flat(&p, DVec3::Y, 0.5);
    }
    if let Some(b) = profile.first()
        && b.x > 1e-6
    {
        let r = ring(b.x);
        let p: Vec<DVec3> = r.iter().map(|q| at + DVec3::new(q.x, b.y, q.y)).collect();
        mm.flat(&p, -DVec3::Y, 0.5);
    }
    mm.done()
}

/// Profile of a groin-vault crown tier: straight sides up to `spring`, then a round arch of
/// radius `half` on every face, closing at `spring + half`.
pub fn arch_profile(half: f64, base: f64, spring: f64, steps: usize) -> Vec<DVec2> {
    let mut p = vec![DVec2::new(half, base), DVec2::new(half, spring)];
    for i in 1..=steps {
        let a = std::f64::consts::FRAC_PI_2 * i as f64 / steps as f64;
        p.push(DVec2::new(half * a.cos(), spring + half * a.sin()));
    }
    p
}

/// Two barrel vaults of radius `half` crossing at right angles over a square of that half width,
/// centred on `at`: four vertical faces with round-arched tops (gables) springing at `spring`,
/// straight walls down to `base`, and valleys along the diagonals. The Art Deco crown tier.
pub fn cross_vault(half: f64, base: f64, spring: f64, at: DVec3, steps: usize) -> PieceMesh {
    let mut mm = Mesher::default();
    let w = half;
    let arch = |z: f64| spring + (w * w - z * z).max(0.0).sqrt();
    let zs: Vec<f64> = (0..=steps)
        .map(|i| -w * (std::f64::consts::PI * i as f64 / steps as f64).cos())
        .collect();
    for face in 0..4 {
        let turn = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2 * face as f64);
        let p = |x: f64, y: f64, z: f64| at + turn * DVec3::new(x, y, z);
        let n = |v: DVec3| turn * v;
        // barrel roof over the triangle from the diagonals to this face
        for win in zs.windows(2) {
            let (z0, z1) = (win[0], win[1]);
            let n0 = n(DVec3::new(0.0, arch(z0) - spring, z0).normalize_or(DVec3::Y));
            let n1 = n(DVec3::new(0.0, arch(z1) - spring, z1).normalize_or(DVec3::Y));
            let a = mm.v(p(z0.abs(), arch(z0), z0), n0, DVec2::new(z0, 0.0), 0.0);
            let b = mm.v(p(w, arch(z0), z0), n0, DVec2::new(z0, w), 0.4);
            let c = mm.v(p(w, arch(z1), z1), n1, DVec2::new(z1, w), 0.4);
            let d = mm.v(p(z1.abs(), arch(z1), z1), n1, DVec2::new(z1, 0.0), 0.0);
            mm.quad([a, b, c, d]);
        }
        // the gable: wall with an arched top
        let mut g = vec![p(w, base, w), p(w, base, -w)];
        g.extend(zs.iter().map(|&z| p(w, arch(z), z)));
        let nx = n(DVec3::X);
        let ids: Vec<u32> = g.iter().map(|&q| mm.v(q, nx, DVec2::ZERO, 0.3)).collect();
        let c = mm.v(p(w, base, 0.0), nx, DVec2::ZERO, 0.3);
        for i in 0..ids.len() {
            mm.tri([c, ids[i], ids[(i + 1) % ids.len()]]);
        }
    }
    mm.done()
}

// ---------------------------------------------------------------------------------------------
// A plain tower for streets
// ---------------------------------------------------------------------------------------------

/// A plain setback office tower for the blocks round a landmark.
#[derive(Clone, Debug, PartialEq)]
pub struct StreetTower {
    /// Lot centre and half size in plan.
    pub centre: DVec2,
    pub half: DVec2,
    pub floors: usize,
    pub seed: u32,
    /// Seen only from afar: each tier is one slab per side, and the renderer draws the windows
    /// on it (tint raised by 10 says so).
    pub far: bool,
}

/// Far form of [`lay_tiers`]: one slab per side and tier, tinted `tint + 10`, and a roof.
pub fn lay_tiers_far(
    m: &mut BuildingModel,
    kit: &mut Kit,
    tiers: &[Tier],
    levels: &[f64],
    wall: Stuff,
    tint: f32,
    coping: Stuff,
) -> TowerFacts {
    let mut facts = TowerFacts::default();
    let old = m.tint;
    for t in tiers {
        let n = t.outline.len();
        let (y0, y1) = (levels[t.floors[0]], levels[t.floors[1]]);
        m.tint = tint + 10.0;
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(m, &f, [0.0, f.len], [y0, y1], [-0.5, 0.0], wall);
        }
        m.tint = 0.0;
        m.once(
            floor_plate(&grow(&t.outline, -0.45), y1 - 0.3, y1 + 0.3, 0.0),
            Stuff::Concrete,
        );
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(
                m,
                &f,
                [-0.1, f.len + 0.1],
                [y1, y1 + 1.2],
                [-0.4, 0.1],
                coping,
            );
        }
        facts.floors = facts.floors.max(t.floors[1]);
        facts.floor_area += signed_area(&t.outline).abs() * (t.floors[1] - t.floors[0]) as f64;
    }
    m.tint = old;
    facts.top_floor = levels[facts.floors.max(1) - 1];
    facts
}

fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit(seed: u32, k: u32) -> f64 {
    f64::from(hash(seed.wrapping_mul(0x9e37_79b9).wrapping_add(k)) >> 8) / f64::from(1u32 << 24)
}

/// Lays a street tower: brick, limestone or glass-and-steel, with up to three setbacks.
pub fn street_tower(m: &mut BuildingModel, kit: &mut Kit, t: &StreetTower) -> TowerFacts {
    let r = |k| unit(t.seed, k);
    let lv = levels(t.floors, 4.6, 3.5 + r(1) * 0.4);
    let style = (r(2) * 3.0) as u32;
    let mut tiers = Vec::new();
    let steps = if t.floors > 14 {
        1 + (r(3) * 3.0) as usize
    } else {
        0
    };
    let mut f0 = 0;
    for s in 0..=steps {
        let f1 = if s == steps {
            t.floors
        } else {
            (t.floors as f64 * (0.45 + 0.17 * s as f64 + r(10 + s as u32) * 0.1)) as usize
        };
        if f1 <= f0 {
            continue;
        }
        let k = s as f64 * (2.0 + r(20 + s as u32) * 2.5);
        let h = (t.half - DVec2::splat(k)).max(DVec2::splat(4.0));
        tiers.push(Tier {
            outline: rect(t.centre, h),
            floors: [f0, f1],
        });
        f0 = f1;
    }
    let tint = r(5) as f32;
    let bays = match style {
        0 => Bays {
            pier_tint: tint,
            spandrel_tint: tint,
            ..Bays::brick(1.8 + r(6) * 0.5, 1.1, 1.7, 0.85)
        },
        1 => Bays {
            pier: Stuff::Limestone,
            spandrel: Stuff::Limestone,
            pier_tint: tint,
            spandrel_tint: tint,
            frame: Stuff::Bronze,
            ..Bays::brick(1.6 + r(6) * 0.4, 1.0, 1.9, 0.8)
        },
        _ => Bays {
            pier: Stuff::PaintedSteel,
            spandrel: Stuff::Glass,
            pier_tint: 0.6,
            spandrel_tint: 1.0,
            window_w: 1.45,
            window_h: 2.4,
            sill: 0.6,
            depth: 0.3,
            reveal: 0.04,
            lights: 1,
            rows: 1,
            bay: 1.55,
            end: 0.25,
            spandrel_out: -0.01,
            frame: Stuff::PaintedSteel,
        },
    };
    let base = Bays {
        window_w: 2.6,
        window_h: 3.2,
        sill: 0.35,
        bay: 3.6,
        pier: if style == 2 {
            Stuff::Granite
        } else {
            bays.pier
        },
        lights: 2,
        rows: 1,
        ..bays
    };
    if t.far {
        let wall = match style {
            0 => Stuff::Brick,
            1 => Stuff::Limestone,
            _ => Stuff::Glass,
        };
        dress_street_tower(m, kit, t, &tiers, &lv, style);
        return lay_tiers_far(
            m,
            kit,
            &tiers,
            &lv,
            wall,
            tint,
            if style == 2 {
                Stuff::Steel
            } else {
                Stuff::Limestone
            },
        );
    }
    dress_street_tower(m, kit, t, &tiers, &lv, style);
    let style_fn =
        move |fl: usize, _e: usize, _t: &Tier| Floor::Bays(if fl == 0 { base } else { bays });
    lay_tiers(
        m,
        kit,
        &tiers,
        &lv,
        &style_fn,
        if style == 2 {
            Stuff::Steel
        } else {
            Stuff::Limestone
        },
    )
}

/// What makes a street tower read as built rather than extruded, near or far: a podium band and
/// a cornice or parapet at every tier top that throw shadows, mullion fins on glass towers,
/// and roof plant: a penthouse, a water tank on legs for the older ones, cooling boxes.
fn dress_street_tower(
    m: &mut BuildingModel,
    kit: &mut Kit,
    t: &StreetTower,
    tiers: &[Tier],
    lv: &[f64],
    style: u32,
) {
    let r = |k| unit(t.seed, k);
    let old = m.tint;
    let (trim, trim_tint) = match style {
        0 => (Stuff::Limestone, 1.0),
        1 => (Stuff::Limestone, 0.0),
        _ => (Stuff::Aluminium, 0.0),
    };
    m.tint = trim_tint;
    for (ti, tier) in tiers.iter().enumerate() {
        let n = tier.outline.len();
        let top = lv[tier.floors[1]];
        for e in 0..n {
            let fr = EdgeFrame::new(tier.outline[e], tier.outline[(e + 1) % n]);
            if style == 2 {
                // a thin parapet and, near, deep mullion fins every bay
                kit.slab_in(
                    m,
                    &fr,
                    [-0.1, fr.len + 0.1],
                    [top - 0.2, top + 1.1],
                    [-0.2, 0.12],
                    trim,
                );
                if !t.far {
                    let fins = (fr.len / 3.0).round().max(1.0) as usize;
                    for k in 1..fins {
                        let u = fr.len * k as f64 / fins as f64;
                        kit.slab_in(
                            m,
                            &fr,
                            [u - 0.08, u + 0.08],
                            [lv[tier.floors[0]].max(4.6), top - 0.2],
                            [0.0, 0.32],
                            trim,
                        );
                    }
                }
            } else {
                // cornice: frieze, corona standing out, a cap; deeper on the main tier
                let out = if ti + 1 == tiers.len() { 0.75 } else { 0.45 };
                kit.slab_in(
                    m,
                    &fr,
                    [-0.05, fr.len + 0.05],
                    [top - 1.3, top - 0.6],
                    [-0.1, 0.12],
                    trim,
                );
                kit.slab_in(
                    m,
                    &fr,
                    [-out, fr.len + out],
                    [top - 0.6, top - 0.2],
                    [-0.1, out],
                    trim,
                );
                kit.slab_in(
                    m,
                    &fr,
                    [-out + 0.1, fr.len + out - 0.1],
                    [top - 0.2, top + 0.15],
                    [-0.1, out - 0.1],
                    trim,
                );
                // a belt course over the shop floors
                if ti == 0 {
                    kit.slab_in(
                        m,
                        &fr,
                        [-0.1, fr.len + 0.1],
                        [lv[1] - 0.5, lv[1]],
                        [-0.1, 0.3],
                        trim,
                    );
                }
            }
        }
    }
    // roof plant on the top tier
    if let Some(last) = tiers.last() {
        let top = lv[last.floors[1]];
        let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
        for p in &last.outline {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let c = (lo + hi) * 0.5;
        let h = (hi - lo) * 0.5;
        // a penthouse for the lifts, set back
        let ph = DVec2::new(h.x * (0.3 + r(40) * 0.25), h.y * (0.3 + r(41) * 0.25));
        let off = DVec2::new((r(42) - 0.5) * (h.x - ph.x), (r(43) - 0.5) * (h.y - ph.y));
        let pc = c + off;
        m.tint = trim_tint;
        let pen = if style == 2 { Stuff::Concrete } else { trim };
        m.block(
            DVec3::new(pc.x - ph.x, top, pc.y - ph.y),
            DVec3::new(pc.x + ph.x, top + 4.2 + r(44) * 2.0, pc.y + ph.y),
            0.05,
            pen,
        );
        if style == 0 && h.x > 6.0 && h.y > 6.0 {
            // a timber water tank on a steel stand
            let tc = DVec3::new(
                c.x - off.x.signum() * h.x * 0.45,
                top,
                c.y - off.y.signum() * h.y * 0.45,
            );
            for (dx, dz) in [(-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)] {
                m.once(
                    crate::building_trim::tube(
                        &[tc + DVec3::new(dx, 0.0, dz), tc + DVec3::new(dx, 3.2, dz)],
                        0.09,
                        6,
                    ),
                    Stuff::PaintedSteel,
                );
            }
            m.once(
                crate::building_trim::lathe(
                    &[
                        DVec2::new(0.0, 3.2),
                        DVec2::new(1.9, 3.2),
                        DVec2::new(1.75, 6.8),
                        DVec2::new(1.9, 6.9),
                        DVec2::new(0.0, 8.4),
                    ],
                    tc,
                    14,
                ),
                Stuff::Timber,
            );
        } else {
            // cooling boxes
            let k = 1 + (r(45) * 3.0) as usize;
            for i in 0..k {
                let bc = c - off * 0.8 + DVec2::new((i as f64 - 1.0) * 3.2, 0.0);
                if (bc - c).abs().cmpgt(h - DVec2::splat(2.0)).any() {
                    continue;
                }
                m.block(
                    DVec3::new(bc.x - 1.3, top, bc.y - 1.3),
                    DVec3::new(bc.x + 1.3, top + 2.4, bc.y + 1.3),
                    0.03,
                    Stuff::Aluminium,
                );
            }
        }
    }
    m.tint = old;
}

/// The skyline set: skyscrapers, Art Deco and modern museums.
pub const SET: &[crate::landmark_set::Landmark] = &[
    crate::landmark_set::Landmark {
        id: "chrysler_building",
        name: "Chrysler Building",
        place: "New York",
        year: 1930,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_chrysler::chrysler_building()),
    },
    crate::landmark_set::Landmark {
        id: "empire_state_building",
        name: "Empire State Building",
        place: "New York",
        year: 1931,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_empire::empire_state_building()),
    },
    crate::landmark_set::Landmark {
        id: "guggenheim_new_york",
        name: "Solomon R. Guggenheim Museum",
        place: "New York",
        year: 1959,
        style: "Modern",
        build: || crate::landmark_set::built(crate::skyline_guggenheim::guggenheim_museum()),
    },
    crate::landmark_set::Landmark {
        id: "seagram_building",
        name: "Seagram Building",
        place: "New York",
        year: 1958,
        style: "International Style",
        build: || crate::landmark_set::built(crate::skyline_seagram::seagram_building()),
    },
    crate::landmark_set::Landmark {
        id: "transamerica_pyramid",
        name: "Transamerica Pyramid",
        place: "San Francisco",
        year: 1972,
        style: "Modern",
        build: || crate::landmark_set::built(crate::skyline_transamerica::transamerica_pyramid()),
    },
    crate::landmark_set::Landmark {
        id: "sfmoma",
        name: "San Francisco Museum of Modern Art",
        place: "San Francisco",
        year: 1995,
        style: "Postmodern",
        build: || crate::landmark_set::built(crate::skyline_sfmoma::sfmoma_museum()),
    },
    crate::landmark_set::Landmark {
        id: "30_rockefeller_plaza",
        name: "30 Rockefeller Plaza",
        place: "New York",
        year: 1933,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_rockefeller::rockefeller_plaza()),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_lathe_closes_and_faces_out() {
        let m = square_lathe(&arch_profile(3.0, 0.0, 4.0, 8), DVec3::ZERO, 0.0);
        assert!(!m.indices.is_empty());
        for t in m.indices.chunks(3) {
            let p: Vec<DVec3> = t
                .iter()
                .map(|&i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)))
                .collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let c = (p[0] + p[1] + p[2]) / 3.0;
            let out = c - DVec3::new(0.0, 3.5, 0.0);
            assert!(n.dot(out) >= -1e-9, "face turned in at {c}");
        }
    }

    #[test]
    fn notched_and_grow_keep_order() {
        let p = notched(DVec2::ZERO, DVec2::splat(10.0), 2.0);
        assert_eq!(p.len(), 12);
        // kit order: outward of the first edge points to -z
        let f = EdgeFrame::new(p[0], p[1]);
        assert!(f.out.y < -0.99);
        let g = grow(&p, -1.0);
        assert!(signed_area(&g).abs() < signed_area(&p).abs());
        let t = f.turn();
        assert!((t.x_axis.cross(t.y_axis) - t.z_axis).length() < 1e-9);
    }

    #[test]
    fn a_street_tower_counts_its_windows() {
        let mut m = BuildingModel::default();
        let mut kit = Kit::default();
        let f = street_tower(
            &mut m,
            &mut kit,
            &StreetTower {
                centre: DVec2::ZERO,
                half: DVec2::new(15.0, 12.0),
                floors: 20,
                seed: 3,
                far: false,
            },
        );
        assert_eq!(f.floors, 20);
        assert!(f.windows > 20 * 20, "{}", f.windows);
        assert!(m.shapes.len() < 200, "{} shapes", m.shapes.len());
    }
}
