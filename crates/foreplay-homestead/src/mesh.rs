// SPDX-License-Identifier: MPL-2.0
//! The mesh a house is drawn with: closed pieces, each one real board, tile, pane or cushion.
//!
//! Every vertex keeps its position inside its own piece (long axis = X for wood), and every
//! piece its seed, so a solid material can run its grain through the board and no two boards
//! look the same. Because pieces are closed, [`HouseMesh::cut`] can saw a house open and show
//! what is inside each piece.

use crate::look::Look;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_hometown::model::Id;
use foreplay_hometown::parts::Owner;

/// One solid thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub look: Look,
    /// Linear RGB of paint, dye or stain; what it does depends on the look.
    pub color: Vec3,
    pub seed: u32,
    /// Room, wall or item a click on it selects.
    pub owner: Owner,
    /// Rubbed and chipped by use, 0 to 1.
    pub wear: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlantKind {
    StreetTree,
    GardenTree,
    /// Clipped evergreen in the front bed.
    Shrub,
    /// Clump of flowers or ferns between the shrubs.
    Flowers,
    /// In a pot, indoors: `size` is above the soil.
    Potted,
}

/// Place for a plant. Games fill these with Flora; [`crate::yard::simple_plant`] is a stand-in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantSpot {
    pub kind: PlantKind,
    /// Foot of the stem.
    pub at: Vec3,
    pub yaw: f32,
    pub height: f32,
    pub width: f32,
    pub seed: u32,
    pub owner: Owner,
}

/// Edge that rain drips from: dirt runs down the wall below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stain {
    pub a: Vec3,
    pub b: Vec3,
    /// How far down the streaks reach.
    pub long: f32,
}

/// Lettering painted straight on a wall: it colours the bricks and the joints it falls on.
#[derive(Clone, Debug, PartialEq)]
pub struct Mural {
    pub origin: Vec3,
    pub along: Vec3,
    /// Outlines, outer ones counter-clockwise, X along the wall and Y up.
    pub loops: Vec<Vec<P>>,
    /// Lower left and upper right corner of all of it.
    pub reach: [P; 2],
    pub color: [f32; 3],
    /// 0 fresh, 1 gone.
    pub worn: f32,
}

impl Mural {
    #[must_use]
    pub fn new(origin: Vec3, along: Vec3, loops: Vec<Vec<P>>, color: [f32; 3], worn: f32) -> Self {
        let reach = loops
            .iter()
            .flatten()
            .fold([[f32::MAX; 2], [f32::MIN; 2]], |r, q| {
                [
                    [r[0][0].min(q[0]), r[0][1].min(q[1])],
                    [r[1][0].max(q[0]), r[1][1].max(q[1])],
                ]
            });
        Self {
            origin,
            along,
            loops,
            reach,
            color,
            worn,
        }
    }

    /// Whether paint lies at `p` on a face that looks towards `n`.
    #[must_use]
    pub fn covers(&self, p: Vec3, n: Vec3) -> bool {
        if !p.is_finite() || !n.is_finite() || self.loops.is_empty() {
            return false;
        }
        let out = self.along.cross(Vec3::Z);
        let d = p - self.origin;
        let (u, v) = (d.dot(self.along), d.z);
        let [lo, hi] = self.reach;
        if d.dot(out).abs() > 0.06
            || n.dot(out) < 0.2
            || u < lo[0]
            || u > hi[0]
            || v < lo[1]
            || v > hi[1]
        {
            return false;
        }
        let mut inside = false;
        for l in &self.loops {
            if l.len() < 3 {
                continue;
            }
            let mut a = l[l.len() - 1];
            for &b in l {
                if (a[1] > v) != (b[1] > v) && u < a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
                {
                    inside = !inside;
                }
                a = b;
            }
        }
        inside
    }
}

#[derive(Clone, Debug, Default)]
pub struct HouseMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Position in the piece's own axes, metres.
    pub local: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Piece of each triangle.
    pub piece_of: Vec<u32>,
    pub pieces: Vec<Piece>,
    pub stains: Vec<Stain>,
    pub murals: Vec<Mural>,
    pub plants: Vec<PlantSpot>,
    /// How worn the finishes are, 0 to 1.
    pub age: f32,
    /// How uneven the bricklayer worked: 0 like a machine, 1 like a street front of 1890.
    pub by_hand: f32,
}

impl HouseMesh {
    /// Wears every piece by the age of the house: most where hands, shoes and weather reach,
    /// hardly at all near a ceiling. `floors` are the heights of the storeys.
    pub fn wear_down(&mut self, floors: &[f32]) {
        let mut range = vec![(f32::MAX, f32::MIN); self.pieces.len()];
        for (t, &p) in self.triangles.iter().zip(&self.piece_of) {
            for i in t {
                let z = self.positions[*i as usize].z;
                let r = &mut range[p as usize];
                *r = (r.0.min(z), r.1.max(z));
            }
        }
        for (k, (p, (low, _))) in self.pieces.iter_mut().zip(range).enumerate() {
            let floor = floors.get(p.owner.storey as usize).copied().unwrap_or(0.0);
            let reach = if p.owner.item != Id::NONE {
                // furniture is looked after
                0.35
            } else if p.owner.room == Id::NONE && p.owner.wall == Id::NONE {
                0.55
            } else {
                1.0 - 0.95 * ((low - floor - 1.1) / 0.8).clamp(0.0, 1.0)
            };
            // no two pieces wear alike
            let luck = (p.seed ^ k as u32).wrapping_mul(0x9e37_79b9) >> 16;
            p.wear = self.age * reach * (0.25 + 0.55 * luck as f32 / 65535.0);
        }
    }

    /// Saws everything off on the side of the plane that `normal` points to, and closes the
    /// pieces that were cut. `keep` names pieces that stay whole.
    #[must_use]
    pub fn cut(&self, point: Vec3, normal: Vec3, keep: &dyn Fn(&Piece) -> bool) -> Self {
        if !point.is_finite() || !normal.is_finite() || normal.length_squared() <= 1e-12 {
            return self.clone();
        }
        let normal = normal.normalize();
        let mut out = Self {
            pieces: self.pieces.clone(),
            stains: self.stains.clone(),
            murals: self.murals.clone(),
            plants: self.plants.clone(),
            age: self.age,
            ..Self::default()
        };
        let height = |p: Vec3| (p - point).dot(normal);
        let ax = normal.any_orthonormal_vector();
        let ay = normal.cross(ax);
        let mut new_index = vec![u32::MAX; self.positions.len()];
        // triangles of one piece are stored together
        let mut t = 0;
        while t < self.triangles.len() {
            let piece = self.piece_of[t];
            let end = t + self.piece_of[t..]
                .iter()
                .take_while(|&&p| p == piece)
                .count();
            let whole = keep(&self.pieces[piece as usize]);
            let mut seam: Vec<(Vec3, Vec3)> = Vec::new();
            for tri in &self.triangles[t..end] {
                let h = tri.map(|i| {
                    if whole {
                        -1.0
                    } else {
                        height(self.positions[i as usize])
                    }
                });
                if h.iter().any(|h| !h.is_finite()) || h.iter().all(|&h| h > 0.0) {
                    continue;
                }
                if h.iter().all(|&h| h <= 0.0) {
                    let ids = tri.map(|i| {
                        let n = &mut new_index[i as usize];
                        if *n == u32::MAX {
                            *n = out.vertex(
                                self.positions[i as usize],
                                self.normals[i as usize],
                                self.local[i as usize],
                            );
                        }
                        *n
                    });
                    out.triangles.push(ids);
                    out.piece_of.push(piece);
                    continue;
                }
                let mut ring: Vec<(Vec3, Vec3, Vec3)> = Vec::new();
                let mut on = Vec::new();
                for k in 0..3 {
                    let (i, j) = (tri[k] as usize, tri[(k + 1) % 3] as usize);
                    let (a, b) = (h[k], h[(k + 1) % 3]);
                    let v = |i: usize| (self.positions[i], self.normals[i], self.local[i]);
                    if a <= 0.0 {
                        ring.push(v(i));
                    }
                    if (a <= 0.0) != (b <= 0.0) {
                        let f = a / (a - b);
                        let (p, q) = (v(i), v(j));
                        let m = (
                            p.0.lerp(q.0, f),
                            p.1.lerp(q.1, f).normalize_or(p.1),
                            p.2.lerp(q.2, f),
                        );
                        on.push((m.0, a <= 0.0));
                        ring.push(m);
                    }
                }
                if ring.len() >= 3 {
                    let first = out.positions.len() as u32;
                    for r in &ring {
                        out.vertex(r.0, r.1, r.2);
                    }
                    for k in 1..(ring.len() as u32 - 1) {
                        out.triangles.push([first, first + k, first + k + 1]);
                        out.piece_of.push(piece);
                    }
                }
                if let [(p, p_leaves), (q, _)] = on[..] {
                    seam.push(if p_leaves { (q, p) } else { (p, q) });
                }
            }
            if !seam.is_empty() {
                out.cap(&seam, piece, point, normal, ax, ay);
            }
            t = end;
        }
        out
    }

    fn vertex(&mut self, p: Vec3, n: Vec3, l: Vec3) -> u32 {
        self.positions.push(p);
        self.normals.push(n);
        self.local.push(l);
        self.positions.len() as u32 - 1
    }

    /// Fills the loops of a saw cut.
    fn cap(
        &mut self,
        seam: &[(Vec3, Vec3)],
        piece: u32,
        point: Vec3,
        normal: Vec3,
        ax: Vec3,
        ay: Vec3,
    ) {
        use std::collections::HashMap;
        let key = |p: Vec3| {
            let q = p - point;
            (
                (q.dot(ax) * 2e4).round() as i64,
                (q.dot(ay) * 2e4).round() as i64,
            )
        };
        let mut next: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, s) in seam.iter().enumerate() {
            if key(s.0) != key(s.1) {
                next.entry(key(s.0)).or_default().push(i);
            }
        }
        let mut used = vec![false; seam.len()];
        let mut loops: Vec<Vec<Vec3>> = Vec::new();
        for start in 0..seam.len() {
            if used[start] || key(seam[start].0) == key(seam[start].1) {
                continue;
            }
            let mut ring = Vec::new();
            let mut at = start;
            loop {
                used[at] = true;
                ring.push(seam[at].0);
                let Some(n) = next
                    .get(&key(seam[at].1))
                    .and_then(|v| v.iter().copied().find(|&i| !used[i]))
                else {
                    break;
                };
                at = n;
            }
            if ring.len() > 2 && key(seam[at].1) == key(ring[0]) {
                loops.push(ring);
            }
        }
        let flat: Vec<Vec<bevy_math::DVec2>> = loops
            .iter()
            .map(|l| {
                l.iter()
                    .map(|p| {
                        bevy_math::DVec2::new(
                            f64::from((*p - point).dot(ax)),
                            f64::from((*p - point).dot(ay)),
                        )
                    })
                    .collect()
            })
            .collect();
        if flat.is_empty() {
            return;
        }
        let first = self.positions.len() as u32;
        for p in loops.iter().flatten() {
            // the sawn face shows the inside: use world position as local position
            self.vertex(*p, normal, *p);
        }
        for t in foreplay_polyamour::building_mesh::triangulate_region(&flat) {
            let mut t = t.map(|i| first + i);
            let p = t.map(|i| self.positions[i as usize]);
            if (p[1] - p[0]).cross(p[2] - p[0]).dot(normal) < 0.0 {
                t.swap(1, 2);
            }
            self.triangles.push(t);
            self.piece_of.push(piece);
        }
    }

    /// Adds everything of `other`.
    pub fn append(&mut self, other: &Self) {
        let (v, p) = (self.positions.len() as u32, self.pieces.len() as u32);
        self.positions.extend(&other.positions);
        self.normals.extend(&other.normals);
        self.local.extend(&other.local);
        self.triangles
            .extend(other.triangles.iter().map(|t| t.map(|i| i + v)));
        self.piece_of.extend(other.piece_of.iter().map(|i| i + p));
        self.pieces.extend(&other.pieces);
        self.stains.extend(&other.stains);
        self.murals.extend(other.murals.iter().cloned());
        self.plants.extend(&other.plants);
    }

    /// Edges that do not have exactly one partner, over all pieces. 0 means every piece is closed.
    #[must_use]
    pub fn open_edges(&self) -> usize {
        self.open_by_piece().len()
    }

    /// Pieces with a hole in their skin.
    #[must_use]
    pub fn open_pieces(&self) -> Vec<u32> {
        let mut v = self.open_by_piece();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn open_by_piece(&self) -> Vec<u32> {
        use std::collections::HashMap;
        // points closer than this are one point
        const NEAR: f32 = 2e-5;
        let mut out = Vec::new();
        let mut t = 0;
        while t < self.triangles.len() {
            let piece = self.piece_of[t];
            let end = t + self.piece_of[t..]
                .iter()
                .take_while(|&&p| p == piece)
                .count();
            let mut grid: HashMap<[i32; 3], Vec<(Vec3, u32)>> = HashMap::new();
            let mut ids: HashMap<u32, u32> = HashMap::new();
            let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
            for tri in &self.triangles[t..end] {
                let id = tri.map(|i| {
                    *ids.entry(i).or_insert_with(|| {
                        let p = self.positions[i as usize];
                        let cell = |o: Vec3| ((p + o) / (NEAR * 4.0)).floor().as_ivec3().to_array();
                        for k in 0..8 {
                            let o = Vec3::new(
                                if k & 1 == 0 { -NEAR } else { NEAR },
                                if k & 2 == 0 { -NEAR } else { NEAR },
                                if k & 4 == 0 { -NEAR } else { NEAR },
                            );
                            if let Some(q) = grid
                                .get(&cell(o))
                                .and_then(|v| v.iter().find(|q| q.0.distance(p) < NEAR))
                            {
                                return q.1;
                            }
                        }
                        grid.entry(cell(Vec3::ZERO)).or_default().push((p, i));
                        i
                    })
                });
                for k in 0..3 {
                    let (a, b) = (id[k], id[(k + 1) % 3]);
                    if a != b {
                        *edges.entry((a, b)).or_default() += 1;
                        *edges.entry((b, a)).or_default() -= 1;
                    }
                }
            }
            out.extend(edges.values().filter(|&&n| n > 0).map(|_| piece));
            t = end;
        }
        out
    }
}

/// Draws pieces in its own axes into a mesh.
#[derive(Debug)]
pub struct Pen<'a> {
    pub mesh: &'a mut HouseMesh,
    pub origin: Vec3,
    pub turn: Quat,
    pub owner: Owner,
    seed: u32,
}

/// A point of a moulding or turning.
pub type P = [f32; 2];

impl<'a> Pen<'a> {
    pub fn new(mesh: &'a mut HouseMesh, origin: Vec3, yaw: f32, owner: Owner, seed: u32) -> Self {
        Self {
            mesh,
            origin,
            turn: Quat::from_rotation_z(yaw),
            owner,
            seed,
        }
    }

    /// The same mesh with axes moved by `offset` and turned by `turn` inside these axes.
    pub fn within(&mut self, offset: Vec3, turn: Quat) -> Pen<'_> {
        self.seed = self
            .seed
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add(0x7f4a_7c15);
        Pen {
            origin: self.origin + self.turn * offset,
            turn: self.turn * turn,
            owner: self.owner,
            seed: self.seed ^ 0x5bd1_e995,
            mesh: self.mesh,
        }
    }

    /// Keeps a place free for a plant.
    pub fn plant(&mut self, kind: PlantKind, at: Vec3, height: f32, width: f32, salt: u32) {
        let spot = PlantSpot {
            kind,
            at: self.at(at),
            yaw: self.chance(salt) * std::f32::consts::TAU,
            height,
            width,
            seed: self.seed ^ salt.wrapping_mul(0x9e37),
            owner: self.owner,
        };
        self.mesh.plants.push(spot);
    }

    /// Where a point of this pen lies in the house.
    #[must_use]
    pub fn at(&self, p: Vec3) -> Vec3 {
        self.origin + self.turn * p
    }

    /// A number in 0..1 that is always the same for this pen and `k`.
    #[must_use]
    pub fn chance(&self, k: u32) -> f32 {
        let mut h = self.seed ^ k.wrapping_mul(0x85eb_ca6b);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        ((h ^ (h >> 15)) >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Starts a piece; the vertices and triangles that follow belong to it.
    pub fn begin(&mut self, look: Look, color: [f32; 3]) -> u32 {
        self.seed = self
            .seed
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add(0x6d2b_79f5);
        let seed = self.seed ^ (self.seed >> 15);
        self.mesh.pieces.push(Piece {
            wear: 0.0,
            look,
            color: Vec3::from(color),
            seed,
            owner: self.owner,
        });
        self.mesh.pieces.len() as u32 - 1
    }

    pub fn vertex(&mut self, p: Vec3, n: Vec3, local: Vec3) -> u32 {
        self.mesh
            .vertex(self.origin + self.turn * p, self.turn * n, local)
    }

    pub fn tri(&mut self, piece: u32, t: [u32; 3]) {
        let p = t.map(|i| self.mesh.positions[i as usize]);
        if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-16 {
            self.mesh.triangles.push(t);
            self.mesh.piece_of.push(piece);
        }
    }

    /// A triangle of a shape that is closed already: hair-thin ones along its
    /// cuts are part of what closes it, so they stay.
    pub fn tri_of_solid(&mut self, piece: u32, t: [u32; 3]) {
        let p = t.map(|i| self.mesh.positions[i as usize]);
        if p[0] != p[1] && p[1] != p[2] && p[2] != p[0] {
            self.mesh.triangles.push(t);
            self.mesh.piece_of.push(piece);
        }
    }

    /// Box between two corners with rounded-looking edges of width `soft`.
    pub fn block(&mut self, look: Look, color: [f32; 3], lo: [f32; 3], hi: [f32; 3], soft: f32) {
        let (a, b) = (
            Vec3::from(lo).min(Vec3::from(hi)),
            Vec3::from(lo).max(Vec3::from(hi)),
        );
        let size = b - a;
        if size.min_element() < 2e-4 {
            return;
        }
        let r = soft.min(size.min_element() * 0.45);
        let piece = self.begin(look, color);
        let c = (a + b) / 2.0;
        // grain runs along the longest side
        let local = |p: Vec3| {
            let q = p - c;
            if size.x >= size.y && size.x >= size.z {
                q
            } else if size.y >= size.z {
                Vec3::new(q.y, -q.x, q.z)
            } else {
                Vec3::new(q.z, q.y, -q.x)
            }
        };
        let h = size / 2.0;
        // three vertices per corner, one for each face
        let mut ids = [[0u32; 3]; 8];
        for (i, id) in ids.iter_mut().enumerate() {
            let s = Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            for (axis, slot) in id.iter_mut().enumerate() {
                let mut q = s * (h - Vec3::splat(r));
                q[axis] = s[axis] * h[axis];
                let mut n = Vec3::ZERO;
                n[axis] = s[axis];
                *slot = self.vertex(c + q, n, local(c + q));
            }
        }
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for side in 0..2 {
                let at = |i: usize, j: usize| ids[(side << axis) | (i << u) | (j << v)][axis];
                let q = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                self.quad(
                    piece,
                    if side == 1 {
                        q
                    } else {
                        [q[3], q[2], q[1], q[0]]
                    },
                );
            }
            if r > 0.0 {
                // edges that run along `axis`
                for i in 0..2 {
                    for j in 0..2 {
                        let at = |k: usize, f: usize| ids[(k << axis) | (i << u) | (j << v)][f];
                        let q = [at(0, u), at(1, u), at(1, v), at(0, v)];
                        self.quad(piece, if i == j { [q[3], q[2], q[1], q[0]] } else { q });
                    }
                }
            }
        }
        if r > 0.0 {
            for (i, id) in ids.iter().enumerate() {
                let odd = (i & 1) ^ ((i >> 1) & 1) ^ ((i >> 2) & 1);
                self.tri(piece, if odd == 1 { *id } else { [id[2], id[1], id[0]] });
            }
        }
    }

    pub fn quad(&mut self, piece: u32, q: [u32; 4]) {
        self.tri(piece, [q[0], q[1], q[2]]);
        self.tri(piece, [q[0], q[2], q[3]]);
    }

    /// A flat piece with the outline `poly` in X and Y, from height `z0` to `z1`.
    pub fn prism(&mut self, look: Look, color: [f32; 3], poly: &[P], z0: f32, z1: f32) {
        // points on top of each other or in the middle of a straight side leave gaps
        let mut poly = poly.to_vec();
        let mut i = 0;
        while poly.len() > 2 && i < poly.len() {
            let k = poly.len();
            let [a, b, c] = [poly[(i + k - 1) % k], poly[i], poly[(i + 1) % k]].map(Vec2::from);
            let (u, v) = (b - a, c - b);
            if u.length() < 1e-3 || u.perp_dot(v).abs() < 1e-5 * (c - a).length() && u.dot(v) > 0.0
            {
                poly.remove(i);
                i = i.saturating_sub(1);
            } else {
                i += 1;
            }
        }
        let n = poly.len();
        let area: f32 = (0..n)
            .map(|i| {
                let (a, b) = (poly[i], poly[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        if n < 3 || area.abs() < 1e-7 || z1 - z0 < 1e-5 {
            return;
        }
        let ring: Vec<P> = if area > 0.0 {
            poly.to_vec()
        } else {
            poly.iter().rev().copied().collect()
        };
        let (lo, hi) = ring
            .iter()
            .fold(([f32::MAX; 2], [f32::MIN; 2]), |(a, b), p| {
                (
                    [a[0].min(p[0]), a[1].min(p[1])],
                    [b[0].max(p[0]), b[1].max(p[1])],
                )
            });
        let c = Vec3::new(
            (lo[0] + hi[0]) / 2.0,
            (lo[1] + hi[1]) / 2.0,
            (z0 + z1) / 2.0,
        );
        // grain runs along the longer side
        let long = hi[0] - lo[0] >= hi[1] - lo[1];
        let local = |p: Vec3| {
            let q = p - c;
            if long { q } else { Vec3::new(q.y, -q.x, q.z) }
        };
        let piece = self.begin(look, color);
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            let m = Vec3::new(b[1] - a[1], a[0] - b[0], 0.0).normalize_or_zero();
            let v = [(a, z0), (b, z0), (b, z1), (a, z1)].map(|(p, z)| {
                let q = Vec3::new(p[0], p[1], z);
                self.vertex(q, m, local(q))
            });
            self.quad(piece, v);
        }
        let flat = vec![
            ring.iter()
                .map(|p| Vec2::from(*p).as_dvec2())
                .collect::<Vec<_>>(),
        ];
        let caps = foreplay_polyamour::building_mesh::triangulate_region(&flat);
        for (z, up) in [(z0, false), (z1, true)] {
            let first = self.mesh.positions.len() as u32;
            for p in &ring {
                let q = Vec3::new(p[0], p[1], z);
                self.vertex(q, if up { Vec3::Z } else { Vec3::NEG_Z }, local(q));
            }
            for t in &caps {
                let p = t.map(|i| Vec2::from(ring[i as usize]));
                let ccw = (p[1] - p[0]).perp_dot(p[2] - p[0]) > 0.0;
                let t = t.map(|i| first + i);
                self.tri(piece, if ccw == up { t } else { [t[0], t[2], t[1]] });
            }
        }
    }

    /// Pushes a closed profile along X from `x0` to `x1`. The profile is in (Y, Z), either way
    /// round. `cut` leans the two ends: x grows by `cut` for each metre of (Y, Z), which mitres
    /// a moulding.
    pub fn mould(
        &mut self,
        look: Look,
        color: [f32; 3],
        profile: &[P],
        x0: f32,
        x1: f32,
        cut: [P; 2],
    ) {
        let n = profile.len();
        if n < 3 || x1 - x0 < 1e-4 {
            return;
        }
        let piece = self.begin(look, color);
        let area: f32 = (0..n)
            .map(|i| {
                let (a, b) = (profile[i], profile[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        let ring: Vec<Vec2> = if area > 0.0 {
            profile.iter().map(|p| Vec2::from(*p)).collect()
        } else {
            profile.iter().rev().map(|p| Vec2::from(*p)).collect()
        };
        let mid = (x0 + x1) / 2.0;
        let at =
            |p: Vec2, end: usize| Vec3::new([x0, x1][end] + Vec2::from(cut[end]).dot(p), p.x, p.y);
        let normal = |i: usize| {
            let e = ring[(i + 1) % n] - ring[i];
            Vec2::new(e.y, -e.x).normalize_or_zero()
        };
        for i in 0..n {
            let j = (i + 1) % n;
            let (prev, here, next) = (normal((i + n - 1) % n), normal(i), normal(j));
            // smooth over gentle turns, sharp over corners
            let smooth = |a: Vec2, b: Vec2| {
                if a.dot(b) > 0.75 {
                    (a + b).normalize()
                } else {
                    b
                }
            };
            let (na, nb) = (smooth(prev, here), smooth(next, here));
            let v: Vec<u32> = [
                (ring[i], na, 0),
                (ring[i], na, 1),
                (ring[j], nb, 1),
                (ring[j], nb, 0),
            ]
            .into_iter()
            .map(|(p, m, e)| {
                let q = at(p, e);
                self.vertex(q, Vec3::new(0.0, m.x, m.y), q - Vec3::X * mid)
            })
            .collect();
            self.quad(piece, [v[3], v[2], v[1], v[0]]);
        }
        let flat: Vec<bevy_math::DVec2> = ring.iter().map(|p| p.as_dvec2()).collect();
        let caps = foreplay_polyamour::building_mesh::triangulate_region(&[flat]);
        for end in 0..2 {
            let nx = if end == 0 { -1.0 } else { 1.0 };
            let first = self.mesh.positions.len() as u32;
            for p in &ring {
                let q = at(*p, end);
                self.vertex(
                    q,
                    Vec3::new(nx, -nx * cut[end][0], -nx * cut[end][1]).normalize(),
                    q - Vec3::X * mid,
                );
            }
            for t in &caps {
                let p = t.map(|i| ring[i as usize]);
                let ccw = (p[1] - p[0]).perp_dot(p[2] - p[0]) > 0.0;
                let t = t.map(|i| first + i);
                self.tri(
                    piece,
                    if ccw == (end == 1) {
                        t
                    } else {
                        [t[0], t[2], t[1]]
                    },
                );
            }
        }
    }

    /// Turns a profile of (radius, height) points, bottom to top, around Z.
    pub fn lathe(&mut self, look: Look, color: [f32; 3], at: [f32; 3], profile: &[P], sides: u32) {
        let n = profile.len();
        if n < 2 || sides < 3 {
            return;
        }
        let c = Vec3::from(at);
        let piece = self.begin(look, color);
        let slope = |i: usize| {
            let (a, b) = (Vec2::from(profile[i]), Vec2::from(profile[i + 1]));
            let e = b - a;
            Vec2::new(e.y, -e.x).normalize_or(Vec2::X)
        };
        let ring = |pen: &mut Self, p: P, m: Vec2| -> u32 {
            let first = pen.mesh.positions.len() as u32;
            for k in 0..=sides {
                let a = (k % sides) as f32 / sides as f32 * std::f32::consts::TAU;
                let d = Vec3::new(a.cos(), a.sin(), 0.0);
                let q = d * p[0] + Vec3::Z * p[1];
                pen.vertex(c + q, d * m.x + Vec3::Z * m.y, Vec3::new(q.z, q.y, -q.x));
            }
            first
        };
        for i in 0..n - 1 {
            let here = slope(i);
            let smooth = |o: Vec2| {
                if o.dot(here) > 0.6 {
                    (o + here).normalize()
                } else {
                    here
                }
            };
            let na = if i > 0 { smooth(slope(i - 1)) } else { here };
            let nb = if i + 2 < n {
                smooth(slope(i + 1))
            } else {
                here
            };
            let (a, b) = (ring(self, profile[i], na), ring(self, profile[i + 1], nb));
            for k in 0..sides {
                self.quad(piece, [a + k, a + k + 1, b + k + 1, b + k]);
            }
        }
        for (p, up) in [(profile[0], -1.0), (profile[n - 1], 1.0)] {
            if p[0] > 1e-4 {
                let r = ring(self, p, Vec2::new(0.0, up));
                let m = self.vertex(c + Vec3::Z * p[1], Vec3::Z * up, Vec3::new(p[1], 0.0, 0.0));
                for k in 0..sides {
                    self.tri(
                        piece,
                        if up > 0.0 {
                            [m, r + k, r + k + 1]
                        } else {
                            [m, r + k + 1, r + k]
                        },
                    );
                }
            }
        }
    }

    /// Round bar between two points.
    pub fn bar(
        &mut self,
        look: Look,
        color: [f32; 3],
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        sides: u32,
    ) {
        let (a, b) = (Vec3::from(a), Vec3::from(b));
        let len = a.distance(b);
        if len < 1e-4 {
            return;
        }
        let turn = Quat::from_rotation_arc(Vec3::Z, (b - a) / len);
        self.within(a, turn).lathe(
            look,
            color,
            [0.0; 3],
            &[[radius, 0.0], [radius, len]],
            sides,
        );
    }

    /// Pillow-like block: a box blown up into a superellipsoid. `puff` 0 is nearly a box, 1 a ball.
    pub fn cushion(&mut self, look: Look, color: [f32; 3], lo: [f32; 3], hi: [f32; 3], puff: f32) {
        let (a, b) = (
            Vec3::from(lo).min(Vec3::from(hi)),
            Vec3::from(lo).max(Vec3::from(hi)),
        );
        let (c, h) = ((a + b) / 2.0, (b - a) / 2.0);
        let piece = self.begin(look, color);
        const N: usize = 9;
        let e = 2.0 + 10.0 * (1.0 - puff.clamp(0.0, 1.0)).powi(2);
        let point = |d: Vec3| {
            let k = (d.x.abs().powf(e) + d.y.abs().powf(e) + d.z.abs().powf(e)).powf(-1.0 / e);
            let q = d * k;
            let n = Vec3::new(
                q.x.signum() * q.x.abs().powf(e - 1.0) / h.x,
                q.y.signum() * q.y.abs().powf(e - 1.0) / h.y,
                q.z.signum() * q.z.abs().powf(e - 1.0) / h.z,
            );
            (q * h, n.normalize_or(d))
        };
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for side in [-1.0f32, 1.0] {
                let first = self.mesh.positions.len() as u32;
                for i in 0..=N {
                    for j in 0..=N {
                        // closer rows near the edge, where it bends
                        let s = |k: usize| {
                            let t = k as f32 / N as f32 * 2.0 - 1.0;
                            t.signum() * (1.0 - (1.0 - t.abs()).powf(1.35))
                        };
                        let mut d = Vec3::ZERO;
                        d[axis] = side;
                        d[u] = s(i);
                        d[v] = s(j);
                        let (q, n) = point(d);
                        self.vertex(c + q, n, q);
                    }
                }
                let w = N as u32 + 1;
                for i in 0..N as u32 {
                    for j in 0..N as u32 {
                        let q = [
                            first + i * w + j,
                            first + (i + 1) * w + j,
                            first + (i + 1) * w + j + 1,
                            first + i * w + j + 1,
                        ];
                        self.quad(
                            piece,
                            if side > 0.0 {
                                q
                            } else {
                                [q[3], q[2], q[1], q[0]]
                            },
                        );
                    }
                }
            }
        }
    }

    /// Block with a shaped top: `rows` run along X, each from front to back, over a flat bottom
    /// at height `low`.
    pub fn worn(&mut self, look: Look, color: [f32; 3], rows: &[Vec<Vec3>], low: f32) {
        let (n, m) = (rows.len(), rows[0].len());
        let piece = self.begin(look, color);
        let first = self.mesh.positions.len() as u32;
        for (i, row) in rows.iter().enumerate() {
            for (j, p) in row.iter().enumerate() {
                let du = rows[(i + 1).min(n - 1)][j] - rows[i.saturating_sub(1)][j];
                let dv = row[(j + 1).min(m - 1)] - row[j.saturating_sub(1)];
                self.vertex(*p, du.cross(dv).normalize_or(Vec3::Z), *p);
            }
        }
        let at = |i: usize, j: usize| first + (i * m + j) as u32;
        for i in 0..n - 1 {
            for j in 0..m - 1 {
                self.quad(
                    piece,
                    [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)],
                );
            }
        }
        // around the rim, down to the bottom
        let mut rim: Vec<Vec3> = (0..n).map(|i| rows[i][0]).collect();
        rim.extend(&rows[n - 1][1..]);
        rim.extend((0..n - 1).rev().map(|i| rows[i][m - 1]));
        rim.extend(rows[0][1..m - 1].iter().rev());
        let foot = |p: Vec3| Vec3::new(p.x, p.y, low);
        for (k, &a) in rim.iter().enumerate() {
            let b = rim[(k + 1) % rim.len()];
            let out = (b - a).cross(Vec3::Z).normalize_or(Vec3::NEG_Y);
            let v = self.mesh.positions.len() as u32;
            for p in [foot(a), foot(b), b, a] {
                self.vertex(p, out, p);
            }
            self.quad(piece, [v, v + 1, v + 2, v + 3]);
        }
        let v = self.mesh.positions.len() as u32;
        self.vertex(
            foot(rows[n / 2][m / 2]),
            Vec3::NEG_Z,
            foot(rows[n / 2][m / 2]),
        );
        for p in &rim {
            self.vertex(foot(*p), Vec3::NEG_Z, foot(*p));
        }
        let r = rim.len() as u32;
        for k in 0..r {
            self.tri(piece, [v, v + 1 + (k + 1) % r, v + 1 + k]);
        }
    }

    /// Curved sheet of thickness `t` over a grid of points (a curtain, a leaf). Row by row.
    pub fn cloth(&mut self, look: Look, color: [f32; 3], rows: &[Vec<Vec3>], t: f32) {
        let (n, m) = (rows.len(), rows[0].len());
        let piece = self.begin(look, color);
        let normal = |i: usize, j: usize| {
            let du = rows[(i + 1).min(n - 1)][j] - rows[i.saturating_sub(1)][j];
            let dv = rows[i][(j + 1).min(m - 1)] - rows[i][j.saturating_sub(1)];
            du.cross(dv).normalize_or(Vec3::Z)
        };
        let first = self.mesh.positions.len() as u32;
        for side in [0.5f32, -0.5] {
            for (i, row) in rows.iter().enumerate() {
                for (j, p) in row.iter().enumerate() {
                    let k = normal(i, j);
                    self.vertex(*p + k * t * side, k * side.signum(), *p);
                }
            }
        }
        let at = |s: usize, i: usize, j: usize| first + (s * n * m + i * m + j) as u32;
        for i in 0..n - 1 {
            for j in 0..m - 1 {
                self.quad(
                    piece,
                    [
                        at(0, i, j),
                        at(0, i + 1, j),
                        at(0, i + 1, j + 1),
                        at(0, i, j + 1),
                    ],
                );
                self.quad(
                    piece,
                    [
                        at(1, i, j + 1),
                        at(1, i + 1, j + 1),
                        at(1, i + 1, j),
                        at(1, i, j),
                    ],
                );
            }
        }
        for i in 0..n - 1 {
            self.quad(
                piece,
                [at(1, i, 0), at(1, i + 1, 0), at(0, i + 1, 0), at(0, i, 0)],
            );
            self.quad(
                piece,
                [
                    at(0, i, m - 1),
                    at(0, i + 1, m - 1),
                    at(1, i + 1, m - 1),
                    at(1, i, m - 1),
                ],
            );
        }
        for j in 0..m - 1 {
            self.quad(
                piece,
                [at(0, 0, j), at(0, 0, j + 1), at(1, 0, j + 1), at(1, 0, j)],
            );
            self.quad(
                piece,
                [
                    at(1, n - 1, j),
                    at(1, n - 1, j + 1),
                    at(0, n - 1, j + 1),
                    at(0, n - 1, j),
                ],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &HouseMesh) -> f32 {
        m.triangles
            .iter()
            .map(|t| {
                let p = t.map(|i| m.positions[i as usize]);
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum()
    }

    /// Every shape is closed, faces outwards, and stays closed after a saw cut.
    #[test]
    fn pieces_are_closed_solids() {
        let shapes: [(&str, fn(&mut Pen)); 7] = [
            ("block", |p| {
                p.block(Look::Paint, [1.0; 3], [0.0; 3], [1.0, 0.4, 0.2], 0.01)
            }),
            ("sharp block", |p| {
                p.block(Look::Paint, [1.0; 3], [0.0; 3], [1.0, 0.4, 0.2], 0.0)
            }),
            ("mould", |p| {
                p.mould(
                    Look::Paint,
                    [1.0; 3],
                    &[[0.0, 0.0], [0.3, 0.0], [0.25, 0.1], [0.1, 0.3], [0.0, 0.3]],
                    0.0,
                    1.0,
                    [[1.0, 0.0], [-1.0, 0.3]],
                );
            }),
            ("lathe", |p| {
                p.lathe(
                    Look::Paint,
                    [1.0; 3],
                    [0.0; 3],
                    &[[0.2, 0.0], [0.3, 0.3], [0.1, 0.6]],
                    12,
                )
            }),
            ("bar", |p| {
                p.bar(Look::Paint, [1.0; 3], [0.0; 3], [0.5, 0.5, 0.5], 0.05, 10)
            }),
            ("cushion", |p| {
                p.cushion(Look::Paint, [1.0; 3], [0.0; 3], [0.6, 0.6, 0.3], 0.5)
            }),
            ("cloth", |p| {
                let rows: Vec<Vec<Vec3>> = (0..5)
                    .map(|i| {
                        (0..4)
                            .map(|j| {
                                Vec3::new(i as f32 * 0.1, j as f32 * 0.1, (i as f32).sin() * 0.03)
                            })
                            .collect()
                    })
                    .collect();
                p.cloth(Look::Paint, [1.0; 3], &rows, 0.01);
            }),
        ];
        for (name, draw) in shapes {
            let mut m = HouseMesh::default();
            draw(&mut Pen::new(
                &mut m,
                Vec3::new(1.0, 2.0, 3.0),
                0.7,
                Owner::default(),
                1,
            ));
            assert_eq!(m.open_edges(), 0, "{name}");
            let v = volume(&m);
            assert!(v > 1e-5, "{name} faces inwards: {v}");
            let mid = m.positions.iter().sum::<Vec3>() / m.positions.len() as f32;
            let n = Vec3::new(0.3, 0.8, 0.5).normalize();
            let (a, b) = (m.cut(mid, n, &|_| false), m.cut(mid, -n, &|_| false));
            assert_eq!(a.open_edges() + b.open_edges(), 0, "{name} after the cut");
            assert!(
                (volume(&a) + volume(&b) - v).abs() < 1e-3 * v.max(0.01),
                "{name}: halves do not add up"
            );
        }
    }

    #[test]
    fn mural_empty_and_degenerate_loops_never_panic() {
        let origin = Vec3::ZERO;
        let along = Vec3::X;
        let p = Vec3::new(0.5, 0.0, 0.5);
        let n = along.cross(Vec3::Z);

        // Completely empty loops
        let empty = Mural::new(origin, along, vec![], [1.0; 3], 0.0);
        assert!(!empty.covers(p, n));

        // Explicit empty loop alongside a valid bounding reach (triggers l[l.len() - 1] before fix)
        let mut with_empty_loop = Mural::new(
            origin,
            along,
            vec![vec![], vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
            [1.0; 3],
            0.0,
        );
        assert!(with_empty_loop.covers(p, n));
        with_empty_loop.loops = vec![vec![], vec![[0.5, 0.5]], vec![[0.0, 0.0], [1.0, 1.0]]];
        assert!(!with_empty_loop.covers(p, n));
        assert!(!with_empty_loop.covers(Vec3::NAN, n));
    }

    #[test]
    fn cut_nan_and_degenerate_rings_never_panic() {
        let mut m = HouseMesh::default();
        Pen::new(&mut m, Vec3::ZERO, 0.0, Owner::default(), 1).block(
            Look::Paint,
            [1.0; 3],
            [0.0; 3],
            [1.0, 1.0, 1.0],
            0.0,
        );

        let a = m.cut(Vec3::NAN, Vec3::Z, &|_| false);
        assert_eq!(a.triangles.len(), m.triangles.len());
        let b = m.cut(Vec3::ZERO, Vec3::NAN, &|_| false);
        assert_eq!(b.triangles.len(), m.triangles.len());
        let c = m.cut(Vec3::ZERO, Vec3::ZERO, &|_| false);
        assert_eq!(c.triangles.len(), m.triangles.len());

        // Inject a NaN vertex directly into a mesh triangle (exercising ring.len() < 3 guard)
        let mut bad = m.clone();
        bad.positions[0] = Vec3::NAN;
        let cut_bad = bad.cut(Vec3::splat(0.5), Vec3::Z, &|_| false);
        assert!(cut_bad.positions.iter().all(|v| v.is_finite()));
    }
}
