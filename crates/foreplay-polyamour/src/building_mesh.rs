// SPDX-License-Identifier: MPL-2.0
//! Closed-solid builder for building parts (`foreplay-polyamour::building_mesh`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Every part of a building is its own closed solid: inside one solid each edge is used once in
//! each direction, by construction. Parts may touch or sit inside each other but never share
//! points. Coordinates are `(x, y, up)` while building and turn into Y-up at the end.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind, PagedColumn,
};
use crate::offset_events::signed_area;
use bevy_math::{DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Material tag of a face. The number is written to `material_id`, the name to the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum BuildingMaterial {
    Wall,
    WallInner,
    Base,
    Trim,
    Frame,
    Glass,
    Door,
    Roof,
    RoofTrim,
    Gutter,
    Floor,
    Masonry,
    Fabric,
    Metal,
}

impl BuildingMaterial {
    pub const ALL: [Self; 14] = [
        Self::Wall,
        Self::WallInner,
        Self::Base,
        Self::Trim,
        Self::Frame,
        Self::Glass,
        Self::Door,
        Self::Roof,
        Self::RoofTrim,
        Self::Gutter,
        Self::Floor,
        Self::Masonry,
        Self::Fabric,
        Self::Metal,
    ];

    /// Group name on the output geometry.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Wall => "wall",
            Self::WallInner => "wall_inner",
            Self::Base => "base",
            Self::Trim => "trim",
            Self::Frame => "frame",
            Self::Glass => "glass",
            Self::Door => "door",
            Self::Roof => "roof",
            Self::RoofTrim => "roof_trim",
            Self::Gutter => "gutter",
            Self::Floor => "floor",
            Self::Masonry => "masonry",
            Self::Fabric => "fabric",
            Self::Metal => "metal",
        }
    }
}

/// What a face belongs to. Ids are `-1` where they do not apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartTag {
    pub material: BuildingMaterial,
    pub part: &'static str,
    /// Loop number * 1024 + the caller's edge number.
    pub wall: i32,
    pub storey: i32,
    pub opening: i32,
}

impl PartTag {
    pub fn new(material: BuildingMaterial, part: &'static str) -> Self {
        Self {
            material,
            part,
            wall: -1,
            storey: -1,
            opening: -1,
        }
    }
    pub fn wall(mut self, wall: i32) -> Self {
        self.wall = wall;
        self
    }
    pub fn storey(mut self, storey: i32) -> Self {
        self.storey = storey;
        self
    }
    pub fn opening(mut self, opening: i32) -> Self {
        self.opening = opening;
        self
    }
}

/// Polygon soup with shared points inside each solid.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartMesh {
    pub points: Vec<DVec3>,
    /// First corner of each face; `starts[face + 1]` is its end.
    pub starts: Vec<u32>,
    pub corners: Vec<u32>,
    pub uvs: Vec<[f32; 2]>,
    pub tags: Vec<PartTag>,
}

impl PartMesh {
    pub fn new() -> Self {
        Self {
            starts: vec![0],
            ..Default::default()
        }
    }

    pub fn face_count(&self) -> usize {
        self.tags.len()
    }

    pub fn face(&self, f: usize) -> &[u32] {
        &self.corners[self.starts[f] as usize..self.starts[f + 1] as usize]
    }

    pub fn point(&mut self, p: DVec3) -> u32 {
        self.points.push(p);
        (self.points.len() - 1) as u32
    }

    /// Adds a face, counter-clockwise seen from outside. UVs come from [`Self::finish_solid`].
    pub fn add(&mut self, ring: &[u32], tag: PartTag) {
        debug_assert!(ring.len() >= 3);
        self.corners.extend_from_slice(ring);
        self.starts.push(self.corners.len() as u32);
        self.tags.push(tag);
    }

    /// Unit normal times twice the area.
    pub fn area_vector(&self, f: usize) -> DVec3 {
        let r = self.face(f);
        let o = self.points[r[0] as usize];
        let mut n = DVec3::ZERO;
        for w in r[1..].windows(2) {
            n += (self.points[w[0] as usize] - o).cross(self.points[w[1] as usize] - o);
        }
        n
    }

    /// Closes the solid that started at face `first`: turns it inside out if its volume is
    /// negative, then lays planar UVs in metres (U level, V up the slope).
    pub fn finish_solid(&mut self, first: usize) {
        if first >= self.face_count() {
            return;
        }
        let o = self.points[self.face(first)[0] as usize];
        let volume: f64 = (first..self.face_count())
            .map(|f| (self.points[self.face(f)[0] as usize] - o).dot(self.area_vector(f)))
            .sum();
        if volume < 0.0 {
            for f in first..self.face_count() {
                let (a, b) = (self.starts[f] as usize, self.starts[f + 1] as usize);
                self.corners[a..b].reverse();
            }
        }
        for f in first..self.face_count() {
            let n = self.area_vector(f).normalize_or(DVec3::Z);
            let u = DVec3::Z.cross(n);
            let (u, v) = if u.length_squared() < 1e-6 {
                (DVec3::X, DVec3::Y * n.z.signum())
            } else {
                let u = u.normalize();
                (u, n.cross(u))
            };
            for k in self.starts[f] as usize..self.starts[f + 1] as usize {
                let p = self.points[self.corners[k] as usize];
                self.uvs.push([p.dot(u) as f32, p.dot(v) as f32]);
            }
        }
    }

    /// Edges that are not used exactly once in each direction.
    pub fn open_edges(&self) -> usize {
        let mut e: Vec<(u32, u32, i32)> = Vec::with_capacity(self.corners.len());
        for f in 0..self.face_count() {
            let r = self.face(f);
            for i in 0..r.len() {
                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                e.push((a.min(b), a.max(b), if a < b { 1 } else { -1 }));
            }
        }
        e.sort_unstable();
        e.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1))
            .filter(|c| c.len() != 2 || c[0].2 + c[1].2 != 0 || c[0].0 == c[0].1)
            .count()
    }

    // ---- solids --------------------------------------------------------------------------

    /// Box spanned from `o` by three edge vectors.
    pub fn block(&mut self, o: DVec3, x: DVec3, y: DVec3, z: DVec3, tag: PartTag) {
        let first = self.face_count();
        let b = self.points.len() as u32;
        for k in 0..8 {
            let pick = |bit: u32, v: DVec3| if k & bit != 0 { v } else { DVec3::ZERO };
            self.points.push(o + pick(1, x) + pick(2, y) + pick(4, z));
        }
        for q in [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ] {
            self.add(&q.map(|i| b + i), tag);
        }
        self.finish_solid(first);
    }

    /// Ring-shaped solid: `rings` are matching closed loops that go once round the section.
    pub fn torus(&mut self, rings: &[Vec<DVec3>], tag: PartTag) {
        let first = self.face_count();
        let n = rings[0].len() as u32;
        let b = self.points.len() as u32;
        let m = rings.len() as u32;
        for r in rings {
            self.points.extend_from_slice(r);
        }
        for r in 0..m {
            for i in 0..n {
                let (s, j) = ((r + 1) % m, (i + 1) % n);
                self.add(
                    &[b + r * n + i, b + r * n + j, b + s * n + j, b + s * n + i],
                    tag,
                );
            }
        }
        self.finish_solid(first);
    }

    /// Bar with a folded-strip section: `rows[k]` lists the section at end `k`, first the
    /// points of one side of the strip and then, in the same order, those of the other side.
    pub fn strip_bar(&mut self, rows: &[Vec<DVec3>], tag: PartTag) {
        let first = self.face_count();
        let n = rows[0].len();
        let half = n / 2;
        let b = self.points.len();
        for r in rows {
            self.points.extend_from_slice(r);
        }
        let ring: Vec<usize> = (0..half).chain((half..n).rev()).collect();
        for r in 0..rows.len() - 1 {
            for i in 0..n {
                let (p, q) = (ring[i], ring[(i + 1) % n]);
                let at = |row: usize, k: usize| (b + row * n + k) as u32;
                self.add(&[at(r, p), at(r, q), at(r + 1, q), at(r + 1, p)], tag);
            }
        }
        let last = b + (rows.len() - 1) * n;
        for i in 0..half - 1 {
            let q = [i, half + i, half + i + 1, i + 1];
            self.add(&q.map(|k| (b + k) as u32), tag);
            self.add(&[q[3], q[2], q[1], q[0]].map(|k| (last + k) as u32), tag);
        }
        self.finish_solid(first);
    }

    /// Slab over a region with holes (`loops` as for the footprint) between two mappings of it
    /// into space. Tags: far side (`hi`), near side (`lo`), rims.
    /// `tris` is [`triangulate_region`] of the same loops.
    pub fn slab(
        &mut self,
        loops: &[Vec<DVec2>],
        tris: &[[u32; 3]],
        lo: &dyn Fn(DVec2) -> DVec3,
        hi: &dyn Fn(DVec2) -> DVec3,
        tags: [PartTag; 3],
    ) {
        let first = self.face_count();
        let b = self.points.len() as u32;
        let n: u32 = loops.iter().map(|l| l.len() as u32).sum();
        for f in [lo, hi] {
            for p in loops.iter().flatten() {
                self.points.push(f(*p));
            }
        }
        for t in tris {
            self.add(&t.map(|i| b + n + i), tags[0]);
            self.add(&[t[2], t[1], t[0]].map(|i| b + i), tags[1]);
        }
        let mut at = b;
        for l in loops {
            let m = l.len() as u32;
            for i in 0..m {
                let (p, q) = (at + i, at + (i + 1) % m);
                self.add(&[p, q, q + n, p + n], tags[2]);
            }
            at += m;
        }
        self.finish_solid(first);
    }

    /// Prism over a planar outline given in 3D, pushed along `depth`.
    pub fn prism(&mut self, outline: &[DVec3], depth: DVec3, tag: PartTag) {
        let first = self.face_count();
        let n = outline.len() as u32;
        let b = self.points.len() as u32;
        self.points.extend_from_slice(outline);
        self.points.extend(outline.iter().map(|p| *p + depth));
        let front: Vec<u32> = (0..n).map(|i| b + i).collect();
        let back: Vec<u32> = (0..n).rev().map(|i| b + n + i).collect();
        self.add(&front, tag);
        self.add(&back, tag);
        for i in 0..n {
            let j = (i + 1) % n;
            self.add(&[b + j, b + i, b + n + i, b + n + j], tag);
        }
        self.finish_solid(first);
    }
}

// ---------------------------------------------------------------------------------------------
// Region triangulation
// ---------------------------------------------------------------------------------------------

/// Triangles over one or more counter-clockwise outlines with clockwise holes. Indices count
/// through all loops in order. The result uses every loop edge exactly once and every other
/// edge twice, also on degenerate input.
pub fn triangulate_region(loops: &[Vec<DVec2>]) -> Vec<[u32; 3]> {
    let pts: Vec<DVec2> = loops.iter().flatten().copied().collect();
    let mut rings: Vec<(Vec<u32>, f64)> = Vec::new();
    let mut holes: Vec<Vec<u32>> = Vec::new();
    let mut at = 0u32;
    for l in loops {
        let ids: Vec<u32> = (at..at + l.len() as u32).collect();
        at += l.len() as u32;
        let a = signed_area(l);
        if a >= 0.0 {
            rings.push((ids, a));
        } else {
            holes.push(ids);
        }
    }
    let mut out = Vec::new();
    // holes go to the smallest outline that contains them, rightmost hole first
    let max_x = |h: &Vec<u32>| {
        h.iter()
            .map(|&i| pts[i as usize].x)
            .fold(f64::MIN, f64::max)
    };
    holes.sort_by(|a, b| max_x(b).total_cmp(&max_x(a)).then(a[0].cmp(&b[0])));
    let mut groups: Vec<Vec<u32>> = rings.iter().map(|r| r.0.clone()).collect();
    for h in holes {
        let probe = pts[h[0] as usize];
        let host = (0..rings.len())
            .filter(|&r| point_inside(probe, rings[r].0.iter().map(|&i| pts[i as usize])))
            .min_by(|&a, &b| rings[a].1.total_cmp(&rings[b].1))
            .unwrap_or(0);
        let Some(ring) = groups.get_mut(host) else {
            continue;
        };
        bridge(ring, &h, &pts);
    }
    for g in groups {
        clip_ears(g, &pts, &mut out);
    }
    out
}

pub(crate) fn point_inside(p: DVec2, ring: impl Iterator<Item = DVec2>) -> bool {
    let r: Vec<DVec2> = ring.collect();
    let mut c = false;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            c = !c;
        }
    }
    c
}

/// Joins a hole to its outline by the shortest link that crosses nothing.
fn bridge(ring: &mut Vec<u32>, hole: &[u32], pts: &[DVec2]) {
    let at = |i: u32| pts[i as usize];
    let mut links: Vec<(f64, usize, usize)> = Vec::new();
    for (i, &a) in ring.iter().enumerate() {
        for (j, &b) in hole.iter().enumerate() {
            links.push((at(a).distance_squared(at(b)), i, j));
        }
    }
    links.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
    let crosses = |a: DVec2, b: DVec2, r: &[u32]| {
        (0..r.len()).any(|k| {
            let (c, d) = (at(r[k]), at(r[(k + 1) % r.len()]));
            let s = |p: DVec2, q: DVec2, z: DVec2| (q - p).perp_dot(z - p);
            s(a, b, c) * s(a, b, d) < 0.0 && s(c, d, a) * s(c, d, b) < 0.0
        })
    };
    let n = ring.len();
    let good = links.iter().find(|&&(_, i, j)| {
        let (a, b) = (at(ring[i]), at(hole[j]));
        // the link must leave the outline corner on the inside (repeated corners after an
        // earlier bridge differ only in this)
        let (p, q) = (at(ring[(i + n - 1) % n]), at(ring[(i + 1) % n]));
        let (l, r) = ((q - a).perp_dot(b - a), (p - a).perp_dot(b - a));
        let convex = (a - p).perp_dot(q - a) >= 0.0;
        let within = if convex {
            l >= 0.0 && r <= 0.0
        } else {
            l >= 0.0 || r <= 0.0
        };
        within && !crosses(a, b, ring) && !crosses(a, b, hole)
    });
    let Some(&(_, i, j)) = good.or(links.first()) else {
        return;
    };
    let mut ins: Vec<u32> = (0..=hole.len())
        .map(|k| hole[(j + k) % hole.len()])
        .collect();
    ins.push(ring[i]);
    ring.splice(i + 1..i + 1, ins);
}

fn clip_ears(mut r: Vec<u32>, pts: &[DVec2], out: &mut Vec<[u32; 3]>) {
    let at = |i: u32| pts[i as usize];
    while r.len() > 3 {
        let n = r.len();
        let mut best: Option<(f64, usize)> = None;
        for i in 0..n {
            let (a, b, c) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]);
            let (pa, pb, pc) = (at(a), at(b), at(c));
            let area = (pb - pa).perp_dot(pc - pa);
            if area <= 0.0 {
                continue;
            }
            let blocked = r.iter().any(|&k| {
                let p = at(k);
                k != a
                    && k != b
                    && k != c
                    && p != pa
                    && p != pb
                    && p != pc
                    && (pb - pa).perp_dot(p - pa) >= 0.0
                    && (pc - pb).perp_dot(p - pb) >= 0.0
                    && (pa - pc).perp_dot(p - pc) >= 0.0
            });
            if blocked {
                continue;
            }
            // prefer round triangles
            let long = pa
                .distance_squared(pb)
                .max(pb.distance_squared(pc))
                .max(pc.distance_squared(pa));
            let q = area / long;
            if best.is_none_or(|(x, _)| q > x) {
                best = Some((q, i));
            }
        }
        // no ear left (degenerate ring): cut the flattest corner so that the edge count holds
        let i = best.map_or_else(
            || {
                (0..n)
                    .min_by(|&x, &y| {
                        let f = |i: usize| {
                            let (a, b, c) = (at(r[(i + n - 1) % n]), at(r[i]), at(r[(i + 1) % n]));
                            (b - a).perp_dot(c - a).abs()
                        };
                        f(x).total_cmp(&f(y)).then(x.cmp(&y))
                    })
                    .unwrap_or(0)
            },
            |b| b.1,
        );
        out.push([r[(i + n - 1) % n], r[i], r[(i + 1) % n]]);
        r.remove(i);
    }
    if r.len() == 3 {
        out.push([r[0], r[1], r[2]]);
    }
}

// ---------------------------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------------------------

/// Writes several buildings into one geometry, Y up. `source` names the building of each mesh
/// and `origin` where its local zero lies.
pub fn to_geo(parts: &[(PartMesh, [f64; 3])]) -> GeoDetail {
    let mut geo = GeoDetail::new();
    let np: usize = parts.iter().map(|m| m.0.points.len()).sum();
    let nv: usize = parts.iter().map(|m| m.0.corners.len()).sum();
    let nf: usize = parts.iter().map(|m| m.0.face_count()).sum();
    let mut pos = Vec::with_capacity(np);
    let (mut refs, mut uvs, mut normals) = (
        Vec::with_capacity(nv),
        Vec::with_capacity(nv),
        Vec::with_capacity(nv),
    );
    let mut material = Vec::with_capacity(nf);
    let mut part = Vec::with_capacity(nf);
    let (mut wall, mut storey, mut opening, mut building) = (
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
    );
    let mut names: BTreeMap<&'static str, u32> = BTreeMap::new();
    for (bi, (m, o)) in parts.iter().enumerate() {
        let base = pos.len() as u32;
        pos.extend(m.points.iter().map(|p| {
            [
                (p.x + o[0]) as f32,
                (p.z + o[1]) as f32,
                (o[2] - p.y) as f32,
            ]
        }));
        uvs.extend_from_slice(&m.uvs);
        for f in 0..m.face_count() {
            let start = refs.len() as u32;
            let n = m.area_vector(f).normalize_or(DVec3::Z);
            let n = [n.x as f32, n.z as f32, -n.y as f32];
            for &c in m.face(f) {
                refs.push(base + c);
                normals.push(n);
            }
            geo.primitives.push(GeoPrimKind::Polygon {
                vert_start: start,
                vert_count: refs.len() as u32 - start,
            });
            let t = m.tags[f];
            material.push(t.material as u32);
            part.push(
                *names
                    .entry(t.part)
                    .or_insert_with(|| geo.interner.intern(t.part)),
            );
            wall.push(t.wall);
            storey.push(t.storey);
            opening.push(t.opening);
            building.push(bi as i32);
        }
    }
    for m in BuildingMaterial::ALL {
        for (f, &id) in material.iter().enumerate() {
            if id == m as u32 {
                geo.set_group_member(crate::geo_detail::GroupDomain::Prim, m.tag(), f, true);
            }
        }
    }
    (geo.point_count, geo.vertex_count, geo.prim_count) = (np, nv, nf);
    for (domain, len) in [
        (AttrDomain::Point, np),
        (AttrDomain::Vertex, nv),
        (AttrDomain::Primitive, nf),
    ] {
        for c in geo.domain_attrs_mut(domain).values_mut() {
            c.resize(len);
        }
    }
    for g in geo.prim_groups.values_mut() {
        g.resize(nf);
    }
    let i32s = |v: Vec<i32>| AttrColumn::I32(PagedColumn::from_vec(v, -1));
    geo.point_attrs.insert(
        "P".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(pos, [0.0; 3])),
    );
    let v = &mut geo.vertex_attrs;
    v.insert(
        "point_ref".into(),
        AttrColumn::U32(PagedColumn::from_vec(refs, 0)),
    );
    v.insert(
        "uv0".into(),
        AttrColumn::Vec2(PagedColumn::from_vec(uvs, [0.0; 2])),
    );
    v.insert(
        "N".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(normals, [0.0; 3])),
    );
    for (name, kind) in [
        ("part", AttrType::InternedStr),
        ("wall_id", AttrType::I32),
        ("storey", AttrType::I32),
        ("opening_id", AttrType::I32),
        ("building_id", AttrType::I32),
    ] {
        geo.ensure_attr(
            AttrDomain::Primitive,
            name,
            kind,
            AttrInterpRule::CopyParent,
        );
    }
    let p = &mut geo.prim_attrs;
    p.insert(
        "material_id".into(),
        AttrColumn::U32(PagedColumn::from_vec(material, 0)),
    );
    p.insert(
        "part".into(),
        AttrColumn::InternedStr(PagedColumn::from_vec(part, 0)),
    );
    p.insert("fracture_piece_id".into(), i32s(vec![-1; nf]));
    p.insert("wall_id".into(), i32s(wall));
    p.insert("storey".into(), i32s(storey));
    p.insert("opening_id".into(), i32s(opening));
    p.insert("building_id".into(), i32s(building));
    geo
}
