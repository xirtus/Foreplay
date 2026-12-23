// SPDX-License-Identifier: MPL-2.0
//! A building cut into the blocks it is laid from: stage two of [`crate::take_apart`].
//!
//! Licensed under `MPL-2.0`.
//!
//! Recipes draw a wall as one slab with its windows cut out, a dome as a painted skin. That is
//! cheap and right for a building that stands. [`cut`] makes the same building again from
//! what a mason would carry: stones in courses with broken joints, panels of brickwork, sheets of
//! lead, panels of tiles, patches of plaster. Faces that are seen keep their place, their normals
//! and the measure of their ornament, so both versions look the same.
//!
//! Every piece that comes out is a closed solid. Open skins get a thickness, mouldings a back.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::mosque_kit::DomeLine;
use bevy_math::{DMat3, DVec2, DVec3, Vec2, Vec3};
use std::collections::HashMap;

/// Largest piece of one material, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    /// Height of a course.
    pub course: f64,
    pub long: f64,
    /// Thickness given to an open skin of this material.
    pub skin: f64,
    /// Mean depth (volume by surface) over which a closed-up skin is taken for a hollow one.
    pub deep: f64,
}

/// How large the pieces get.
#[derive(Clone, Copy, Debug)]
pub struct Blocks {
    /// Pieces at the face, for each material.
    pub face: fn(Stuff) -> Block,
    /// Course and length of the blocks inside walls, piers and footings over 1.5 m thick.
    pub mass: [f64; 2],
}

impl Default for Blocks {
    /// As a mason lays them: for films and pictures from nearby.
    fn default() -> Self {
        Self {
            face: hand_sized,
            mass: [0.92, 1.9],
        }
    }
}

impl Blocks {
    /// About a third as many pieces, for a building that is going to be hit.
    pub fn coarse() -> Self {
        let face = |s| {
            let b = hand_sized(s);
            Block {
                course: b.course * 2.0,
                long: b.long * 2.0,
                ..b
            }
        };
        Self {
            face,
            mass: [2.4, 3.0],
        }
    }
}

fn hand_sized(stuff: Stuff) -> Block {
    let l = |course, long, skin, deep| Block {
        course,
        long,
        skin,
        deep,
    };
    match stuff {
        Stuff::Marble
        | Stuff::Limestone
        | Stuff::Travertine
        | Stuff::Sandstone
        | Stuff::Granite => l(0.46, 1.05, 0.06, 2.0),
        // ten courses of thin bricks, laid by one man in one go
        Stuff::Brick | Stuff::Adobe | Stuff::Concrete | Stuff::Mortar => l(0.52, 1.10, 0.10, 2.0),
        Stuff::GlazedTile | Stuff::Terracotta => l(0.94, 0.94, 0.03, 0.07),
        Stuff::Plaster | Stuff::Stucco => l(1.40, 1.40, 0.03, 0.09),
        Stuff::Lead | Stuff::Zinc | Stuff::Verdigris => l(1.80, 1.00, 0.008, 0.05),
        Stuff::Timber | Stuff::PaintedWood => l(4.0, 4.0, 0.02, 1.0),
        Stuff::Glass | Stuff::StainedGlass => l(1.0e3, 1.0e3, 0.008, 1.0),
        _ => l(1.0e3, 6.0, 0.01, 1.0),
    }
}

fn is_stone(stuff: Stuff) -> bool {
    matches!(
        stuff,
        Stuff::Marble | Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone | Stuff::Granite
    )
}

#[derive(Clone, Copy)]
struct Corner {
    /// Index of the place it stands on.
    at: u32,
    n: Vec3,
    uv: Vec2,
    edge: f32,
}

/// Triangles whose corners know which place they share.
#[derive(Clone, Default)]
struct Solid {
    places: Vec<DVec3>,
    tris: Vec<[Corner; 3]>,
}

impl Solid {
    fn new(mesh: &PieceMesh) -> Self {
        const CELL: f64 = 1.0e-3;
        const NEAR: f64 = 5.0e-5;
        let mut s = Self::default();
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        // the same place stays the same whatever else comes near it
        let mut exact: HashMap<[u32; 3], u32> = HashMap::new();
        let ids: Vec<u32> = mesh
            .vertices
            .iter()
            .map(|v| {
                let key = v.pos.map(|x| (x + 0.0).to_bits());
                if let Some(i) = exact.get(&key) {
                    return *i;
                }
                let p = DVec3::from(v.pos.map(f64::from));
                let c = |o: f64| (p / CELL + o).floor().to_array().map(|x| x as i64);
                let (lo, hi) = (c(-NEAR / CELL), c(NEAR / CELL));
                for x in lo[0]..=hi[0] {
                    for y in lo[1]..=hi[1] {
                        for z in lo[2]..=hi[2] {
                            let near = grid
                                .get(&[x, y, z])
                                .into_iter()
                                .flatten()
                                .find(|i| s.places[**i as usize].distance(p) < NEAR);
                            if let Some(i) = near {
                                exact.insert(key, *i);
                                return *i;
                            }
                        }
                    }
                }
                s.places.push(p);
                let i = s.places.len() as u32 - 1;
                grid.entry(c(0.0)).or_default().push(i);
                exact.insert(key, i);
                i
            })
            .collect();
        for t in mesh.indices.as_chunks::<3>().0 {
            let c = t.map(|i| {
                let v = &mesh.vertices[i as usize];
                Corner {
                    at: ids[i as usize],
                    n: v.normal.into(),
                    uv: v.uv.into(),
                    edge: v.edge,
                }
            });
            if c[0].at != c[1].at && c[1].at != c[2].at && c[2].at != c[0].at {
                s.tris.push(c);
            }
        }
        s
    }

    fn p(&self, c: &Corner) -> DVec3 {
        self.places[c.at as usize]
    }

    fn mesh(&self, mid: DVec3) -> PieceMesh {
        let mut m = PieceMesh::default();
        let mut seen: HashMap<(u32, [u32; 6]), u32> = HashMap::new();
        for t in &self.tris {
            for c in t {
                let key = [c.n.x, c.n.y, c.n.z, c.uv.x, c.uv.y, c.edge].map(f32::to_bits);
                let i = *seen.entry((c.at, key)).or_insert_with(|| {
                    m.vertices.push(PieceVertex {
                        pos: (self.p(c) - mid).as_vec3().to_array(),
                        normal: c.n.to_array(),
                        uv: c.uv.to_array(),
                        edge: c.edge,
                    });
                    m.vertices.len() as u32 - 1
                });
                m.indices.push(i);
            }
        }
        m
    }

    fn bounds(&self) -> (DVec3, DVec3) {
        self.tris
            .iter()
            .flatten()
            .fold((DVec3::MAX, DVec3::MIN), |(lo, hi), c| {
                (lo.min(self.p(c)), hi.max(self.p(c)))
            })
    }

    fn volume(&self) -> f64 {
        let o = self.tris.first().map_or(DVec3::ZERO, |t| self.p(&t[0]));
        self.tris
            .iter()
            .map(|t| (self.p(&t[0]) - o).dot((self.p(&t[1]) - o).cross(self.p(&t[2]) - o)) / 6.0)
            .sum()
    }

    fn area(&self) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                (self.p(&t[1]) - self.p(&t[0]))
                    .cross(self.p(&t[2]) - self.p(&t[0]))
                    .length()
                    * 0.5
            })
            .sum()
    }

    fn turn_over(&mut self) {
        self.tris.iter_mut().for_each(|t| t.swap(1, 2));
    }

    /// Parts that hang together.
    fn parts(self) -> Vec<Self> {
        let mut up: Vec<u32> = (0..self.places.len() as u32).collect();
        fn root(up: &mut [u32], mut i: u32) -> u32 {
            while up[i as usize] != i {
                up[i as usize] = up[up[i as usize] as usize];
                i = up[i as usize];
            }
            i
        }
        for t in &self.tris {
            let r = t.map(|c| root(&mut up, c.at));
            let low = r[0].min(r[1]).min(r[2]);
            r.iter().for_each(|i| up[*i as usize] = low);
        }
        let mut slot: HashMap<u32, usize> = HashMap::new();
        let mut out: Vec<Self> = Vec::new();
        let mut new_at = vec![u32::MAX; self.places.len()];
        for t in &self.tris {
            let r = root(&mut up, t[0].at);
            let k = *slot.entry(r).or_insert_with(|| {
                out.push(Self::default());
                out.len() - 1
            });
            let t = t.map(|mut c| {
                let n = &mut new_at[c.at as usize];
                if *n == u32::MAX {
                    *n = out[k].places.len() as u32;
                    out[k].places.push(self.places[c.at as usize]);
                }
                c.at = *n;
                c
            });
            out[k].tris.push(t);
        }
        out
    }

    /// Open edges as closed walks, each running the way a triangle that shuts it must run.
    fn rims(&self) -> Vec<Vec<u32>> {
        let mut count: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &self.tris {
            for i in 0..3 {
                let (a, b) = (t[i].at, t[(i + 1) % 3].at);
                *count.entry((a, b)).or_default() += 1;
                *count.entry((b, a)).or_default() -= 1;
            }
        }
        let mut open: Vec<(u32, u32)> = Vec::new();
        for ((a, b), n) in count {
            open.extend((0..n.max(0)).map(|_| (b, a)));
        }
        open.sort_unstable();
        walks(&open)
    }

    fn face(&mut self, t: [u32; 3], n: DVec3) {
        // measured in metres on the face
        let (u, v) = basis(n);
        self.tris.push(t.map(|at| {
            let p = self.places[at as usize];
            Corner {
                at,
                n: n.as_vec3(),
                uv: Vec2::new(p.dot(u) as f32, p.dot(v) as f32),
                edge: 0.0,
            }
        }));
    }

    fn plain(&mut self, t: [u32; 3]) {
        let [a, b, c] = t.map(|i| self.places[i as usize]);
        self.face(t, (b - a).cross(c - a).normalize_or(DVec3::Y));
    }

    /// Shuts an open mesh: a flat back, a back between two rims, a filled rim or, when that would
    /// make a lump out of a skin, a second skin behind the first.
    fn shut(self, l: &Block) -> Self {
        let rims = self.rims();
        if rims.is_empty() {
            return self;
        }
        let side = self.lean().signum();
        let good = |s: &Self| {
            // the side that is seen has to be the outside
            let d = s.volume() * side / s.area().max(1e-9);
            s.rims().is_empty() && d > 0.0015 && d < l.deep
        };
        for how in 0..3 {
            let mut s = self.clone();
            let done = match how {
                0 => s.flat_back(&rims),
                1 => s.back_between(&rims),
                _ => {
                    rims.iter().for_each(|r| {
                        if !s.flat_back(std::slice::from_ref(r)) {
                            s.fill(r);
                        }
                    });
                    true
                }
            };
            if done && good(&s) {
                return s;
            }
        }
        self.thick(&rims, l.skin)
    }

    /// Positive when the triangles run round the normals of their corners.
    fn lean(&self) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                (self.p(&t[1]) - self.p(&t[0]))
                    .cross(self.p(&t[2]) - self.p(&t[0]))
                    .dot(t[0].n.as_dvec3())
            })
            .sum()
    }

    fn flat_back(&mut self, rims: &[Vec<u32>]) -> bool {
        let pts: Vec<DVec3> = rims
            .iter()
            .flatten()
            .map(|i| self.places[*i as usize])
            .collect();
        let n: DVec3 = rims
            .iter()
            .map(|r| {
                (0..r.len())
                    .map(|i| {
                        self.places[r[i] as usize].cross(self.places[r[(i + 1) % r.len()] as usize])
                    })
                    .sum::<DVec3>()
            })
            .sum::<DVec3>()
            .normalize_or_zero();
        if n == DVec3::ZERO || pts.iter().any(|p| (*p - pts[0]).dot(n).abs() > 1e-3) {
            return false;
        }
        self.cover(rims, n);
        true
    }

    /// Covers closed walks in one plane.
    fn cover(&mut self, rims: &[Vec<u32>], n: DVec3) {
        let (u, v) = basis(n);
        let loops: Vec<Vec<DVec2>> = rims
            .iter()
            .map(|r| {
                r.iter()
                    .map(|i| self.places[*i as usize])
                    .map(|p| DVec2::new(p.dot(u), p.dot(v)))
                    .collect()
            })
            .collect();
        let ids: Vec<u32> = rims.iter().flatten().copied().collect();
        // mostly the middle of a cut sees its whole outline: a fan is quick and minds no straight runs
        if let ([rim], [line]) = (rims, loops.as_slice())
            && line.len() > 6
        {
            // not the very middle: that is where the next cut would go
            let mid = line.iter().sum::<DVec2>() / line.len() as f64;
            let mid = mid + (line[0] - mid) * 0.083 + (line[line.len() / 4] - mid) * 0.057;
            let count = line.len();
            if (0..count).all(|i| (line[i] - mid).perp_dot(line[(i + 1) % count] - mid) > 1e-9) {
                let c = self.places.len() as u32;
                let first = self.places[rim[0] as usize];
                self.places.push(u * mid.x + v * mid.y + n * first.dot(n));
                (0..count).for_each(|i| self.face([c, rim[i], rim[(i + 1) % count]], n));
                return;
            }
        }
        let sheet = triangulate_region(&loops);
        // an outline that crosses itself cannot be clipped; close each walk on its own then
        let holes = loops
            .iter()
            .filter(|l| {
                l.iter()
                    .zip(l.iter().cycle().skip(1))
                    .map(|(a, b)| a.perp_dot(*b))
                    .sum::<f64>()
                    < 0.0
            })
            .count();
        if sheet.len() + 2 * (loops.len() - holes) != ids.len() + 2 * holes {
            rims.iter().for_each(|r| self.fill(r));
            return;
        }
        for t in sheet {
            self.face(t.map(|i| ids[i as usize]), n);
        }
    }

    fn back_between(&mut self, rims: &[Vec<u32>]) -> bool {
        let [a, b] = rims else { return false };
        if a.len() != b.len() {
            return false;
        }
        let n = a.len();
        let at = |i: u32| self.places[i as usize];
        // the second rim runs the other way round
        let Some(k) = (0..n).min_by(|i, j| {
            at(a[0])
                .distance_squared(at(b[*i]))
                .total_cmp(&at(a[0]).distance_squared(at(b[*j])))
        }) else {
            return false;
        };
        for i in 0..n {
            let (p, q) = (a[i], a[(i + 1) % n]);
            let (r, s) = (b[(k + 2 * n - i) % n], b[(k + 2 * n - i - 1) % n]);
            self.plain([p, q, s]);
            self.plain([p, s, r]);
        }
        true
    }

    /// Fills one rim, always over the shortest link that is left.
    fn fill(&mut self, rim: &[u32]) {
        let mut r = rim.to_vec();
        while r.len() > 3 {
            let n = r.len();
            let at = |i: usize| self.places[r[i % n] as usize];
            let k = (0..n)
                .min_by(|a, b| {
                    at(a + n - 1)
                        .distance_squared(at(a + 1))
                        .total_cmp(&at(b + n - 1).distance_squared(at(b + 1)))
                })
                .unwrap_or(0);
            self.plain([r[(k + n - 1) % n], r[k], r[(k + 1) % n]]);
            r.remove(k);
        }
        if r.len() == 3 {
            self.plain([r[0], r[1], r[2]]);
        }
    }

    /// Puts a second skin `t` behind the first and joins their rims.
    fn thick(mut self, rims: &[Vec<u32>], t: f64) -> Self {
        let mut n = vec![DVec3::ZERO; self.places.len()];
        for tri in &self.tris {
            for c in tri {
                n[c.at as usize] += c.n.as_dvec3();
            }
        }
        // the seen side is the one the normals point to
        let turned = self.lean() < 0.0;
        let k = self.places.len() as u32;
        for i in 0..k as usize {
            self.places
                .push(self.places[i] - n[i].normalize_or(DVec3::Y) * t);
        }
        for i in 0..self.tris.len() {
            let c = self.tris[i].map(|c| Corner {
                at: c.at + k,
                n: -c.n,
                edge: 0.0,
                ..c
            });
            self.tris.push([c[0], c[2], c[1]]);
        }
        for r in rims {
            for i in 0..r.len() {
                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                self.plain([a, b, b + k]);
                self.plain([a, b + k, a + k]);
            }
        }
        if turned {
            self.turn_over();
        }
        self
    }

    /// Cuts a closed solid by a plane and shuts both halves: the part below it, the part above.
    fn cut(&self, n: DVec3, d: f64) -> (Self, Self) {
        // a plane that comes near no corner leaves no slivers
        let mut d = d;
        let h: Vec<f64> = self.places.iter().map(|p| p.dot(n)).collect();
        for k in 1..16 {
            if h.iter().all(|x| (x - d).abs() > 1.0e-4) {
                break;
            }
            d += 2.3e-4 * f64::from(k) * if k % 2 == 0 { 1.0 } else { -1.0 };
        }
        let mut out = [
            Self {
                places: self.places.clone(),
                tris: vec![],
            },
            Self {
                places: vec![],
                tris: vec![],
            },
        ];
        let mut made: HashMap<(u32, u32), u32> = HashMap::new();
        let mut places = self.places.clone();
        let mut open: Vec<(u32, u32)> = Vec::new();
        for t in &self.tris {
            let up = t.map(|c| h[c.at as usize] > d);
            let s = usize::from(up[0]);
            if up[0] == up[1] && up[1] == up[2] {
                out[s].tris.push(*t);
                continue;
            }
            // the corner that stands alone comes first
            let k = (0..3)
                .find(|k| up[*k] != up[(k + 1) % 3] && up[*k] != up[(k + 2) % 3])
                .unwrap_or(0);
            let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
            let mut on = |a: &Corner, b: &Corner| {
                let key = (a.at.min(b.at), a.at.max(b.at));
                let (lo, hi) = (h[key.0 as usize], h[key.1 as usize]);
                let at = *made.entry(key).or_insert_with(|| {
                    let (p, q) = (self.places[key.0 as usize], self.places[key.1 as usize]);
                    places.push(p.lerp(q, (d - lo) / (hi - lo)));
                    places.len() as u32 - 1
                });
                let w = ((d - h[a.at as usize]) / (h[b.at as usize] - h[a.at as usize])) as f32;
                Corner {
                    at,
                    n: a.n.lerp(b.n, w).normalize_or(a.n),
                    uv: a.uv.lerp(b.uv, w),
                    edge: a.edge + (b.edge - a.edge) * w,
                }
            };
            let (ab, ac) = (on(&a, &b), on(&a, &c));
            let s = usize::from(up[k]);
            out[s].tris.push([a, ab, ac]);
            out[1 - s].tris.push([ab, b, c]);
            out[1 - s].tris.push([ab, c, ac]);
            // the lid of the lower part runs against its edge
            open.push(if s == 0 {
                (ac.at, ab.at)
            } else {
                (ab.at, ac.at)
            });
        }
        out[0].places.clone_from(&places);
        out[1].places = places;
        open.sort_unstable();
        let rims: Vec<Vec<u32>> = walks(&open);
        out[0].cover(&rims, n);
        let back: Vec<Vec<u32>> = rims
            .into_iter()
            .map(|mut r| {
                r.reverse();
                r
            })
            .collect();
        out[1].cover(&back, -n);
        let [a, b] = out;
        (a.tidy().packed(), b.tidy().packed())
    }

    /// Takes out corners that shape nothing: in the middle of a flat face or along a straight
    /// edge, with ornament that runs straight on. Without it every cut would leave its trace in
    /// all later ones.
    fn tidy(mut self) -> Self {
        if self.tris.len() > 20_000 {
            return self;
        }
        let mut round: Vec<Vec<u32>> = vec![Vec::new(); self.places.len()];
        for (i, t) in self.tris.iter().enumerate() {
            t.iter().for_each(|c| round[c.at as usize].push(i as u32));
        }
        let mut gone = vec![false; self.tris.len()];
        for v in 0..self.places.len() as u32 {
            let own: Vec<u32> = round[v as usize]
                .iter()
                .copied()
                .filter(|t| !gone[*t as usize])
                .collect();
            if own.len() < 3 {
                continue;
            }
            let mut near: Vec<u32> = own
                .iter()
                .flat_map(|t| self.tris[*t as usize].map(|c| c.at))
                .filter(|a| *a != v)
                .collect();
            near.sort_unstable();
            near.dedup();
            // a plain fan of triangles, no pinched corner
            if near.len() != own.len() {
                continue;
            }
            let found = near
                .iter()
                .find_map(|w| self.slide(v, *w, &own, &round, &gone).map(|t| (*w, t)));
            let Some((w, moved)) = found else { continue };
            for t in &own {
                if self.tris[*t as usize].iter().any(|c| c.at == w) {
                    gone[*t as usize] = true;
                }
            }
            for (t, new) in moved {
                self.tris[t as usize] = new;
                round[w as usize].push(t);
            }
        }
        let mut k = 0;
        self.tris.retain(|_| {
            k += 1;
            !gone[k - 1]
        });
        self
    }

    /// The triangles round `v` with that corner moved to its neighbour `w`, if nothing changes by it.
    fn slide(
        &self,
        v: u32,
        w: u32,
        own: &[u32],
        round: &[Vec<u32>],
        gone: &[bool],
    ) -> Option<Vec<(u32, [Corner; 3])>> {
        let (from, to) = (self.places[v as usize], self.places[w as usize]);
        let has = |t: &u32, a: u32| self.tris[*t as usize].iter().any(|c| c.at == a);
        let shared: Vec<&[Corner; 3]> = own
            .iter()
            .filter(|t| has(t, w))
            .map(|t| &self.tris[*t as usize])
            .collect();
        if shared.len() != 2 {
            return None;
        }
        // neighbours of both must be the two corners of the triangles that go
        let ends: Vec<u32> = shared
            .iter()
            .flat_map(|t| t.iter().map(|c| c.at))
            .filter(|a| *a != v && *a != w)
            .collect();
        for t in round[w as usize].iter().filter(|t| !gone[**t as usize]) {
            for c in &self.tris[*t as usize] {
                if c.at != v
                    && c.at != w
                    && !ends.contains(&c.at)
                    && own.iter().any(|o| has(o, c.at))
                {
                    return None;
                }
            }
        }
        let mut out = Vec::with_capacity(own.len());
        for t in own.iter().filter(|t| !has(t, w)) {
            let tri = &self.tris[*t as usize];
            let k = tri.iter().position(|c| c.at == v)?;
            let (c, a, b) = (&tri[k], &tri[(k + 1) % 3], &tri[(k + 2) % 3]);
            let (pa, pb) = (self.p(a), self.p(b));
            let old = (pa - from).cross(pb - from);
            let new = (pa - to).cross(pb - to);
            let size = old.length();
            if size < 1e-12 {
                return None;
            }
            let n = old / size;
            if (to - from).dot(n).abs() > 3e-5 || new.dot(n) < 1e-9 {
                return None;
            }
            // where the new corner lies, measured by the three old ones
            let wa = (to - from).cross(pb - from).dot(n) / size;
            let wb = (pa - from).cross(to - from).dot(n) / size;
            let on = |f: &dyn Fn(&Corner) -> f64| f(c) + (f(a) - f(c)) * wa + (f(b) - f(c)) * wb;
            let (u, y, e) = (
                on(&|c| c.uv.x.into()),
                on(&|c| c.uv.y.into()),
                on(&|c| c.edge.into()),
            );
            let light =
                (c.n + (a.n - c.n) * wa as f32 + (b.n - c.n) * wb as f32).normalize_or_zero();
            let same = shared.iter().flat_map(|t| t.iter()).find(|q| {
                q.at == w
                    && (f64::from(q.uv.x) - u).abs() < 1e-3
                    && (f64::from(q.uv.y) - y).abs() < 1e-3
                    && (f64::from(q.edge) - e).abs() < 1e-3
                    && q.n.dot(light) > 0.9985
            })?;
            let mut new = *tri;
            new[k] = *same;
            out.push((*t, new));
        }
        Some(out)
    }

    /// Drops the places no triangle stands on.
    fn packed(mut self) -> Self {
        let mut to = vec![u32::MAX; self.places.len()];
        let mut kept = Vec::new();
        for c in self.tris.iter_mut().flatten() {
            let t = &mut to[c.at as usize];
            if *t == u32::MAX {
                *t = kept.len() as u32;
                kept.push(self.places[c.at as usize]);
            }
            c.at = *t;
        }
        self.places = kept;
        self
    }

    /// The level direction in which the part is longest, its middle and its reach there.
    fn longest(&self) -> (DVec3, f64, f64) {
        let pts: Vec<DVec3> = self.tris.iter().flatten().map(|c| self.p(c)).collect();
        let reach = |a: DVec3| {
            pts.iter()
                .map(|p| p.dot(a))
                .fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(x), h.max(x)))
        };
        // the best of 24 directions, and then around it
        let len = |t: f64| {
            let (l, h) = reach(DVec3::new(t.cos(), 0.0, t.sin()));
            h - l
        };
        let step = std::f64::consts::PI / 24.0;
        let (mut best, mut t) = (len(0.0), 0.0);
        for i in 1..24 {
            let a = step * f64::from(i);
            let l = len(a);
            if l > best * 1.002 {
                (best, t) = (l, a);
            }
        }
        // long pieces are cut square to their run, not to their diagonal
        let side = t + std::f64::consts::FRAC_PI_2;
        let mut thin = (len(side), side);
        for i in -12..=12 {
            let a = side + step * f64::from(i) * 0.5;
            let l = len(a);
            if l < thin.0 - 1e-6 {
                thin = (l, a);
            }
        }
        let a = thin.1 - std::f64::consts::FRAC_PI_2;
        let axis = DVec3::new(a.cos(), 0.0, a.sin());
        let (l, h) = reach(axis);
        (axis, (l + h) * 0.5, h - l)
    }
}

fn basis(n: DVec3) -> (DVec3, DVec3) {
    let u = if n.y.abs() > 0.9 {
        DVec3::X
    } else {
        DVec3::Y.cross(n)
    };
    let u = (u - n * n.dot(u)).normalize_or(DVec3::X);
    (u, n.cross(u))
}

/// Joins directed edges to closed walks. `open` must be sorted.
fn walks(open: &[(u32, u32)]) -> Vec<Vec<u32>> {
    let mut used = vec![false; open.len()];
    let mut out = Vec::new();
    for i in 0..open.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut walk = vec![open[i].0];
        let mut at = open[i].1;
        while at != walk[0] {
            // a place passed twice closes a walk of its own
            if let Some(k) = walk.iter().position(|w| *w == at) {
                let own = walk.split_off(k);
                if own.len() > 2 {
                    out.push(own);
                }
            }
            walk.push(at);
            let from = open.partition_point(|e| e.0 < at);
            let Some(j) = (from..open.len())
                .take_while(|j| open[*j].0 == at)
                .find(|j| !used[*j])
            else {
                break;
            };
            used[j] = true;
            at = open[j].1;
        }
        if walk.len() > 2 {
            out.push(walk);
        }
    }
    out
}

fn split(s: Solid, stuff: Stuff, l: &Block, mass: [f64; 2], y0: f64, out: &mut Vec<Solid>) {
    let (lo, hi) = s.bounds();
    let size = hi - lo;
    let small = size.max_element() < 1.9 && s.volume().abs() < 0.9;
    let slab = size.min_element() < 0.22 && size.max_element() < 3.0;
    // a shaft from one stone
    let shaft = size.y > 2.5 * size.x.max(size.z) && size.x.max(size.z) < 1.7;
    if is_stone(stuff) && (small || slab || shaft) {
        out.push(s);
        return;
    }
    // the mass inside walls, piers and footings: blocks of rubble and mortar as large as a man
    let least = size.min_element();
    let wide = size.x.min(size.z);
    let l = if size.y > 2.5 * wide && wide < 6.0 {
        // towers show their stones all round
        *l
    } else if least > 1.5 {
        Block {
            course: mass[0].max(l.course),
            long: mass[1].max(l.long),
            ..*l
        }
    } else if wide > 12.0 && size.y < 1.6 && wide * wide * 2.0 < s.area() * 1.2 {
        Block {
            course: mass[0].max(l.course),
            long: mass[1].max(l.long),
            ..*l
        }
    } else {
        *l
    };
    // courses first
    let mut rows = Vec::new();
    let mut rest = vec![s];
    if size.y > 1.5 * l.course {
        let first = ((lo.y + y0) / l.course + 0.3).ceil() as i64;
        let last = ((hi.y + y0) / l.course - 0.3).floor() as i64;
        for k in first..=last {
            let mut above = Vec::new();
            for s in rest {
                let y = k as f64 * l.course - y0;
                let (a, b) = s.cut(DVec3::Y, y);
                rows.push((k, a));
                above.push(b);
            }
            rest = above;
        }
        rows.extend(rest.into_iter().map(|s| (last + 1, s)));
    } else {
        rows.extend(rest.into_iter().map(|s| (0, s)));
    }
    for (k, row) in rows {
        for s in row.parts() {
            chop(s, l.long, k % 2 != 0, out);
        }
    }
}

/// Halves a part until its pieces are short enough. Every other course starts half a piece off.
fn chop(s: Solid, long: f64, odd: bool, out: &mut Vec<Solid>) {
    if s.tris.len() < 4 {
        return;
    }
    let (axis, mid, len) = s.longest();
    if len <= long * 1.25 {
        out.push(s);
        return;
    }
    let piece = len / 2f64.powi((len / (long * 1.25)).log2().ceil() as i32);
    let (a, b) = s.cut(
        axis,
        mid + if odd && len > 2.5 * long {
            piece * 0.5
        } else {
            0.0
        },
    );
    for s in a.parts().into_iter().chain(b.parts()) {
        chop(s, long, false, out);
    }
}

/// True when every edge of a mesh is shared by two triangles that run against each other.
pub fn is_closed(mesh: &PieceMesh) -> bool {
    let s = Solid::new(mesh);
    !s.tris.is_empty() && s.rims().is_empty()
}

/// The brickwork of a dome between its painted inside and the lead over it, in rings with broken
/// joints. `foot` is the height of the lead's foot over the springing and `below` the outer
/// radius under it; `a` as for [`crate::mosque_kit::shell`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shell<'a> {
    pub inner: &'a DomeLine,
    pub lead: &'a DomeLine,
    pub foot: f64,
    pub below: f64,
    pub a: [f64; 2],
    /// Size of the blocks against hand-sized ones.
    pub size: f64,
}

impl Shell<'_> {
    pub fn lay(&self, m: &mut BuildingModel, at: DVec3) {
        // the lead lies on a bed of clay
        const PLASTER: f64 = 0.030;
        const LEAD: f64 = 0.030;
        let skin: Vec<DVec2> = (0..=240)
            .map(|i| self.lead.at(f64::from(i) / 240.0) + DVec2::Y * self.foot)
            .collect();
        // the joint between two rings: where it starts inside, where it ends outside
        let joint = |v: f64| {
            let e = 1e-3;
            let q = self.inner.at(v);
            let t = (self.inner.at((v + e).min(1.0)) - self.inner.at((v - e).max(0.0)))
                .normalize_or(DVec2::Y);
            let n = DVec2::new(t.y, -t.x);
            let hit = skin.windows(2).find_map(|w| {
                let d = w[1] - w[0];
                let k = n.perp_dot(d);
                let (s, x) = ((w[0] - q).perp_dot(d) / k, (w[0] - q).perp_dot(n) / k);
                (s > 0.0 && (0.0..=1.0).contains(&x)).then_some(s)
            });
            let far = hit.unwrap_or_else(|| (self.below - q.x) / n.x.max(0.2));
            [q + n * PLASTER, q + n * (far - LEAD).max(PLASTER + 0.05)]
        };
        let sweep = self.a[1] - self.a[0];
        let whole = sweep > std::f64::consts::TAU - 1e-6;
        let r = self.inner.at(0.0).x;
        let run: f64 = (0..64)
            .map(|i| {
                self.inner
                    .at(f64::from(i) / 64.0)
                    .distance(self.inner.at(f64::from(i + 1) / 64.0))
            })
            .sum();
        let (tall, long) = if r > 8.0 {
            (0.36, 0.62)
        } else if r > 3.0 {
            (0.30, 0.50)
        } else {
            (0.26, 0.42)
        };
        let (tall, long) = (tall * self.size, long * self.size);
        // the crown is one round keystone
        let rings = (run / tall).round().max(4.0) as usize;
        let mut under: Vec<(f64, u32)> = Vec::new();
        for i in 0..rings {
            let (v0, v1) = (i as f64 / rings as f64, (i + 1) as f64 / rings as f64);
            let [p0, q0] = joint(v0);
            let [p1, q1] = joint(v1);
            let mid = (p0 + p1 + q0 + q1) * 0.25;
            if i + 1 == rings {
                // eight wedges that meet in the middle
                let n = (sweep / (std::f64::consts::TAU / 8.0)).round().max(1.0) as u32;
                let s = m.shape(
                    wedge(p0, p1.with_x(0.0), q0, q1.with_x(0.0), sweep / f64::from(n)),
                    Stuff::Brick,
                );
                for k in 0..n {
                    m.stand(s, at, self.a[0] + sweep * f64::from(k) / f64::from(n));
                }
                continue;
            }
            let n = (mid.x * sweep / long).round().max(3.0) as u32;
            let step = sweep / f64::from(n);
            let full = m.shape(wedge(p0, p1, q0, q1, step), Stuff::Brick);
            let mut row: Vec<(f64, u32)> = Vec::new();
            let shift = if i % 2 == 1 { 0.5 } else { 0.0 };
            if shift > 0.0 && !whole {
                let half = m.shape(wedge(p0, p1, q0, q1, step * 0.5), Stuff::Brick);
                row.push((step * 0.25, m.stand(half, at, self.a[0])));
                for k in 0..n - 1 {
                    let x = step * (f64::from(k) + 0.5);
                    row.push((x + step * 0.5, m.stand(full, at, self.a[0] + x)));
                }
                row.push((
                    sweep - step * 0.25,
                    m.stand(half, at, self.a[1] - step * 0.5),
                ));
            } else {
                for k in 0..n {
                    let x = step * (f64::from(k) + shift);
                    row.push((x + step * 0.5, m.stand(full, at, self.a[0] + x)));
                }
            }
            // stones lean on each other here, their boxes would not say where
            let on = |x: f64, q: DVec2| {
                let t = self.a[0] + x;
                at + DVec3::new(q.x * t.sin(), q.y, q.x * t.cos())
            };
            let deep = (p0 + p1).distance(q0 + q1) * 0.5;
            let high = (p1 + q1).distance(p0 + q0) * 0.5;
            for k in 0..row.len() {
                let (a, b) = (row[k], row[(k + 1) % row.len()]);
                if k + 1 == row.len() && !whole {
                    break;
                }
                let x = if k + 1 == row.len() {
                    (a.0 + b.0 + sweep) * 0.5
                } else {
                    (a.0 + b.0) * 0.5
                };
                let t = self.a[0] + x;
                m.contacts.push(Contact {
                    a: a.1,
                    b: b.1,
                    point: on(x, mid),
                    normal: DVec3::new(t.cos(), 0.0, -t.sin()),
                    area: deep * high,
                });
            }
            let up = (p1 + q1 - p0 - q0).normalize_or(DVec2::Y);
            let was = sweep / under.len().max(1) as f64;
            for a in &row {
                for b in &under {
                    let mut d = (a.0 - b.0).abs();
                    if whole {
                        d = d.min((d - sweep).abs());
                    }
                    let shared = (step + was) * 0.5 - d;
                    if shared > 0.1 * step {
                        let t = self.a[0] + a.0;
                        let area = shared.min(step) * (p0.x + q0.x) * 0.5 * deep;
                        m.contacts.push(Contact {
                            a: b.1,
                            b: a.1,
                            point: on(a.0, (p0 + q0) * 0.5),
                            normal: DVec3::new(up.x * t.sin(), up.y, up.x * t.cos()),
                            area,
                        });
                    }
                }
            }
            under = row;
        }
    }
}

/// One stone of a ring, from the angle 0 to `step`: `p` inside and `q` outside, below and above.
fn wedge(p0: DVec2, p1: DVec2, q0: DVec2, q1: DVec2, step: f64) -> PieceMesh {
    let at = |q: DVec2, t: f64| DVec3::new(q.x * t.sin(), q.y, q.x * t.cos());
    let c = [p0, q0, q1, p1];
    let (a, b) = (c.map(|q| at(q, 0.0)), c.map(|q| at(q, step)));
    let mid = (a.iter().sum::<DVec3>() + b.iter().sum::<DVec3>()) / 8.0;
    let mut m = PieceMesh::default();
    let mut side = |mut f: [DVec3; 4]| {
        let mut n = (f[2] - f[0]).cross(f[3] - f[1]).normalize_or(DVec3::Y);
        if n.dot(f.iter().sum::<DVec3>() * 0.25 - mid) < 0.0 {
            f.reverse();
            n = -n;
        }
        let (u, v) = basis(n);
        let k = m.vertices.len() as u32;
        m.vertices.extend(f.map(|p| PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv: [p.dot(u) as f32, p.dot(v) as f32],
            edge: 0.0,
        }));
        for t in [[0, 1, 2], [0, 2, 3]] {
            if f[t[0]].distance(f[t[1]]) > 1e-6
                && f[t[1]].distance(f[t[2]]) > 1e-6
                && f[t[2]].distance(f[t[0]]) > 1e-6
            {
                m.indices.extend(t.map(|i| k + i as u32));
            }
        }
    };
    side(a);
    side(b);
    for i in 0..4 {
        let j = (i + 1) % 4;
        side([a[i], a[j], b[j], b[i]]);
    }
    m
}

/// The same building from closed pieces no larger than `blocks` says. Every piece keeps the
/// material, tint, storey and `bears` of the one it was cut from. Meant for the building that is about to be touched or built; the light version
/// stays for all others.
pub fn cut(whole: &BuildingModel, blocks: &Blocks) -> BuildingModel {
    let mut m = BuildingModel {
        storeys: whole.storeys.clone(),
        ..Default::default()
    };
    // copies of a shape that stand upright share their pieces
    let mut uses = vec![0u32; whole.shapes.len()];
    whole
        .pieces
        .iter()
        .for_each(|p| uses[p.shape as usize] += 1);
    let frame = |p: &crate::building_model::ModelPiece| {
        let c = [0, 1, 2, 3].map(|k| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k]))));
        (DMat3::from_cols(c[0], c[1], c[2]), c[3])
    };
    type Key = (u32, [i64; 4]);
    let key = |p: &crate::building_model::ModelPiece| -> Key {
        let (t, at) = frame(p);
        let rigid = (t.x_axis.length() - 1.0).abs()
            + (t.y_axis.length() - 1.0).abs()
            + (t.z_axis.length() - 1.0).abs()
            < 1e-3;
        if !rigid {
            return (p.shape, [i64::MAX; 4]);
        }
        // which way is up in the frame of the shape
        let up = t.transpose() * DVec3::Y;
        let q = (up * 1.0e4).round().to_array().map(|x| x as i64);
        let y = if uses[p.shape as usize] == 1 {
            (at.y * 1.0e4).round() as i64
        } else {
            0
        };
        (p.shape, [q[0], q[1], q[2], y])
    };
    let mut jobs: Vec<Key> = Vec::new();
    let mut slot: HashMap<Key, usize> = HashMap::new();
    for p in &whole.pieces {
        let k = key(p);
        slot.entry(k).or_insert_with(|| {
            jobs.push(k);
            jobs.len() - 1
        });
    }
    let work = |k: &Key| -> Vec<(DVec3, DVec3, PieceMesh)> {
        let shape = &whole.shapes[k.0 as usize];
        let Some(l0) = shape.lods.first() else {
            return vec![];
        };
        let l = (blocks.face)(shape.stuff);
        let mut done = Vec::new();
        if k.1[0] == i64::MAX {
            // a stretched shape stays one piece; it only has to be shut
            for part in Solid::new(&l0.mesh).parts() {
                done.push(part.shut(&Block {
                    skin: 0.08,
                    deep: 2.0,
                    ..l
                }));
            }
            let mut one = Solid::default();
            for mut s in done {
                if s.volume() < 0.0 {
                    s.turn_over();
                }
                let k = one.places.len() as u32;
                one.places.extend_from_slice(&s.places);
                one.tris.extend(
                    s.tris
                        .iter()
                        .map(|t| t.map(|c| Corner { at: c.at + k, ..c })),
                );
            }
            return vec![(DVec3::ZERO, DVec3::Y, one.mesh(DVec3::ZERO))];
        }
        // stand it upright
        let up = DVec3::new(k.1[0] as f64, k.1[1] as f64, k.1[2] as f64).normalize_or(DVec3::Y);
        let turn = upright(up);
        let mut mesh = l0.mesh.clone();
        for v in &mut mesh.vertices {
            v.pos = (turn * DVec3::from(v.pos.map(f64::from)))
                .as_vec3()
                .to_array();
            v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        for part in Solid::new(&mesh).parts() {
            let mut s = part.shut(&l);
            if s.volume() < 0.0 {
                s.turn_over();
            }
            split(
                s,
                shape.stuff,
                &l,
                blocks.mass,
                k.1[3] as f64 * 1.0e-4,
                &mut done,
            );
        }
        done.iter()
            // a cut that grazes a face leaves a film a hundredth of a millimetre thick
            .filter(|s| s.volume() > 1.0e-7 && s.volume() > 5.0e-5 * s.area())
            .map(|s| {
                let (lo, hi) = s.bounds();
                let mid = (lo + hi) * 0.5;
                (mid, up, s.mesh(mid))
            })
            .collect()
    };
    // each core takes every n-th job; the order of the result does not depend on it
    let n = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let mut done: Vec<Vec<(DVec3, DVec3, PieceMesh)>> = vec![Vec::new(); jobs.len()];
    std::thread::scope(|sc| {
        let hands: Vec<_> = (0..n)
            .map(|h| {
                let (jobs, work) = (&jobs, &work);
                sc.spawn(move || {
                    (h..jobs.len())
                        .step_by(n)
                        .map(|i| (i, work(&jobs[i])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in hands {
            if let Ok(r) = h.join() {
                r.into_iter().for_each(|(i, v)| done[i] = v);
            }
        }
    });
    let mut first = Vec::with_capacity(done.len());
    let mut places = Vec::with_capacity(done.len());
    for (k, v) in jobs.iter().zip(done) {
        first.push(m.shapes.len() as u32);
        let stuff = whole.shapes[k.0 as usize].stuff;
        places.push(
            v.into_iter()
                .map(|(mid, up, mesh)| {
                    m.shape(mesh, stuff);
                    (mid, up)
                })
                .collect::<Vec<_>>(),
        );
    }
    let mut became: Vec<(u32, u32)> = Vec::with_capacity(whole.pieces.len());
    for p in &whole.pieces {
        let k = key(p);
        let j = slot[&k];
        let start = m.pieces.len() as u32;
        let (t, at) = frame(p);
        (m.tint, m.bears, m.storey) = (p.tint, p.bears, p.storey);
        for (i, (mid, up)) in places[j].iter().enumerate() {
            let own = if k.1[0] == i64::MAX {
                t
            } else {
                t * upright(*up).transpose()
            };
            m.place(first[j] + i as u32, at + own * *mid, own, DVec3::ONE);
        }
        became.push((start, m.pieces.len() as u32 - start));
    }
    // joints between pieces that were not cut
    m.contacts.extend(whole.contacts.iter().filter_map(|c| {
        let ((a, 1), (b, 1)) = (became[c.a as usize], became[c.b as usize]) else {
            return None;
        };
        Some(Contact { a, b, ..*c })
    }));
    (m.tint, m.bears, m.storey) = (whole.tint, whole.bears, whole.storey);
    m
}

/// Turns `up` upright.
fn upright(up: DVec3) -> DMat3 {
    if up.y > 1.0 - 1e-7 {
        return DMat3::IDENTITY;
    }
    let (x, z) = basis(up);
    // rows are the new axes: x, up, x cross up
    let z = if x.cross(up).dot(z) > 0.0 { z } else { -z };
    DMat3::from_cols(x, up, z).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_trim::soft_box;

    #[test]
    fn a_wall_becomes_courses_and_keeps_its_volume() {
        let mut w = BuildingModel::default();
        let hole = vec![
            DVec2::new(-1.0, 1.0),
            DVec2::new(1.0, 1.0),
            DVec2::new(1.0, 3.0),
            DVec2::new(-1.0, 3.0),
        ];
        let line = [
            DVec2::new(-5.0, 0.0),
            DVec2::new(5.0, 0.0),
            DVec2::new(5.0, 4.0),
            DVec2::new(-5.0, 4.0),
        ];
        w.once(
            crate::mosque_kit::pierced(&line, &[hole], -0.6, 0.0, DVec2::ZERO),
            Stuff::Limestone,
        );
        let m = cut(&w, &Blocks::default());
        assert!(m.pieces.len() > 60, "{}", m.pieces.len());
        let v: f64 = m
            .shapes
            .iter()
            .map(|s| Solid::new(&s.lods[0].mesh).volume())
            .sum();
        assert!((v - 36.0 * 0.6).abs() < 1e-3, "{v}");
        assert!(m.shapes.iter().all(|s| is_closed(&s.lods[0].mesh)));
        assert_eq!(m, cut(&w, &Blocks::default()));
    }

    #[test]
    fn copies_share_their_pieces() {
        let mut w = BuildingModel::default();
        let s = w.shape(
            soft_box(DVec3::ZERO, DVec3::new(4.0, 2.0, 0.5), 0.01),
            Stuff::Marble,
        );
        w.stand(s, DVec3::ZERO, 0.0);
        w.stand(s, DVec3::X * 9.0, 1.0);
        let m = cut(&w, &Blocks::default());
        assert_eq!(m.pieces.len(), 2 * m.shapes.len());
    }

    /// Every piece of `m` is a closed solid, and together they fill what `w` fills.
    fn check(w: &BuildingModel, m: &BuildingModel) {
        let bad = m
            .shapes
            .iter()
            .filter(|s| !is_closed(&s.lods[0].mesh))
            .count();
        assert_eq!(bad, 0, "open pieces of {}", m.shapes.len());
        let thin: Vec<_> = m
            .shapes
            .iter()
            .map(|s| (s.stuff, s.hi - s.lo, Solid::new(&s.lods[0].mesh).volume()))
            .filter(|s| s.2 <= 0.0)
            .take(8)
            .collect();
        assert!(thin.is_empty(), "no volume: {thin:?}");
        // `bounds` takes the corners of boxes that stand askew, so ask the corners of the pieces
        let reach = |m: &BuildingModel| {
            let at = |p: &crate::building_model::ModelPiece, v: [f32; 3]| {
                DVec3::from([0, 1, 2].map(|r| {
                    f64::from(p.m[r][0] * v[0] + p.m[r][1] * v[1] + p.m[r][2] * v[2] + p.m[r][3])
                }))
            };
            m.pieces
                .iter()
                .flat_map(|p| {
                    m.shapes[p.shape as usize].lods[0]
                        .mesh
                        .vertices
                        .iter()
                        .map(move |v| at(p, v.pos))
                })
                .fold((DVec3::MAX, DVec3::MIN), |(a, b), q| (a.min(q), b.max(q)))
        };
        let ((a, b), (c, d)) = (reach(w), reach(m));
        assert!(
            a.distance(c) < 0.05 && b.distance(d) < 0.05,
            "{a} {b} {c} {d}"
        );
        assert!(
            m.contacts
                .iter()
                .all(|c| c.a != c.b && (c.a.max(c.b) as usize) < m.pieces.len())
        );
    }

    #[test]
    fn a_minaret_comes_apart() {
        let mut w = BuildingModel {
            bears: true,
            ..Default::default()
        };
        crate::mosque_ottoman::minaret(&mut w, DVec3::ZERO, 56.0, 1.9, 2);
        check(&w, &cut(&w, &Blocks::default()));
    }

    #[test]
    fn what_is_seen_stays_outside() {
        // a spire that swings in, open at the foot
        let line = [
            DVec2::new(2.0, 0.0),
            DVec2::new(0.9, 5.0),
            DVec2::new(0.05, 12.0),
        ];
        let mut w = BuildingModel::default();
        w.once(crate::mosque_kit::turned(&line, 32), Stuff::Lead);
        let m = cut(&w, &Blocks::default());
        check(&w, &m);
        for s in &m.shapes {
            let s = Solid::new(&s.lods[0].mesh);
            assert!(s.lean() > 0.0);
        }
    }

    #[test]
    #[ignore = "ten seconds in a release build"]
    fn great_mosques_come_apart() {
        use crate::{mosque_ottoman::suleymaniye_masonry, mosque_persian::shah_mosque};
        for (blocks, size, most) in [
            (Blocks::default(), 1.0, 200_000),
            (Blocks::coarse(), 2.0, 60_000),
        ] {
            for w in [
                suleymaniye_masonry(&Default::default(), size).unwrap(),
                shah_mosque(&Default::default()).unwrap(),
            ] {
                let t = std::time::Instant::now();
                let m = cut(&w, &blocks);
                let mut kinds: std::collections::BTreeMap<String, u32> = Default::default();
                m.pieces.iter().for_each(|p| {
                    *kinds
                        .entry(format!("{:?}", m.shapes[p.shape as usize].stuff))
                        .or_default() += 1
                });
                println!(
                    "{} pieces ({} bear), {} shapes, {} triangles, {:?}: {kinds:?}",
                    m.pieces.len(),
                    m.pieces.iter().filter(|p| p.bears).count(),
                    m.shapes.len(),
                    m.triangles(0),
                    t.elapsed()
                );
                check(&w, &m);
                assert!(m.pieces.len() < most, "{}", m.pieces.len());
            }
        }
    }
}
