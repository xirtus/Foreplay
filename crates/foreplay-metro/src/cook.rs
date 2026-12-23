// SPDX-License-Identifier: MPL-2.0
//! Turns the pieces of a level into tables for the graphics card: every shape in a few levels of
//! detail cut into short runs of triangles, and every piece in small groups that can be left out
//! together.

use crate::letters::{LAID, RAISED, READ};
use crate::level::{Level, Place, Tag, Zone};
use crate::solid::closed;
use crate::thin::thinned;
use crate::works::{Coat, Finish, Works};
use bevy_math::{DMat3, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};

/// Levels of detail of a shape.
pub const LODS: usize = 5;
/// How far each may be from the first, metres.
const FAR: [f64; LODS] = [0.0, 0.0018, 0.007, 0.028, 0.11];
/// Triangles in a run at most, by kind of run.
pub const RUNS: [u32; 3] = [12, 48, 128];
/// Corners of the triangles of a shape from which on even the finest level is thinned.
const HEAVY: usize = 9000;
/// Pieces in a group at most.
pub const GROUP: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Corner {
    pub pos: [f32; 3],
    /// Octahedral, two signed 16 bit numbers.
    pub normal: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Shape {
    /// Middle and radius of a ball round it.
    pub ball: [f32; 4],
    /// First run and number of runs of each level of detail.
    pub lods: [[u32; 2]; LODS],
    /// Distance from the finest, metres; the last ones repeat when there are fewer.
    pub off: [f32; LODS],
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Piece {
    pub m: [[f32; 4]; 3],
    pub shape: u32,
    /// Coat in the low 24 bits, mirror above.
    pub coat: u32,
    pub seed: u32,
    /// Outer and inner light volume, 12 bits each; [`FROM_CAR`] takes the outer from the mover.
    pub light: u32,
}

/// Outer volume of pieces whose surroundings change as they travel.
pub const FROM_CAR: u32 = 0xfff;

/// Pieces that are drawn or left out together.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Group {
    pub ball: [f32; 4],
    pub first: u32,
    pub count: u32,
    /// House it belongs to, 0 for none.
    pub house: u32,
    /// [`UNDER`], [`FAR_HOUSE`].
    pub flags: u32,
}

/// Station or tunnel.
pub const UNDER: u32 = 1;
/// Stand-in for a house a long way off.
pub const FAR_HOUSE: u32 = 2;
/// Marks in a piece's coat: glass, and a mirrored shape whose triangles turn the other way.
pub const GLASS: u32 = 1 << 23;
pub const FLIPPED: u32 = 1 << 22;
/// A shape that does not close, seen from behind too.
pub const OPEN: u32 = 1 << 21;

/// Finishes of stones and tiles that are only ever set in something: nobody sees behind them.
const BEDDED: [Finish; 14] = [Finish::Faience, Finish::Marble, Finish::Gilt, Finish::Jewel, Finish::Glass, Finish::OldGlass, Finish::Granite, Finish::Bluestone, Finish::Brick, Finish::Tile, Finish::Mosaic, Finish::Glazed, Finish::Grout, Finish::Ballast];

#[derive(Clone, Debug, Default)]
pub struct Cooked {
    pub corners: Vec<Corner>,
    pub index: Vec<u32>,
    pub shapes: Vec<Shape>,
    /// First index and triangles of each run.
    pub runs: Vec<[u32; 2]>,
    /// Colour, and the finish's number.
    pub coats: Vec<[f32; 4]>,
    pub pieces: Vec<Piece>,
    pub groups: Vec<Group>,
    /// Things that move: ranges of pieces for the car's body, its two kinds of leaves, a truck
    /// and an axle, in that order.
    pub moving: Vec<[u32; 2]>,
    coat_of: HashMap<[u32; 4], u32>,
    shape_of: HashMap<[u64; 2], u32>,
    /// Shapes that do not close.
    open: Vec<bool>,
}

fn oct(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-9);
    let (x, y) = if n.z >= 0.0 { (n.x, n.y) } else { ((1.0 - n.y.abs()) * n.x.signum(), (1.0 - n.x.abs()) * n.y.signum()) };
    let s = |v: f32| u32::from((v * 32767.0).round() as i16 as u16);
    s(x) | s(y) << 16
}

impl Cooked {
    #[must_use]
    pub fn new(l: &Level) -> Self {
        let mut c = Self::default();
        for b in &l.blocks {
            c.add(&b.works, b.at, |i| b.tags[i], true);
        }
        let car = &l.car;
        for w in [&car.body, &car.leaves[0], &car.leaves[1], &car.truck, &car.axle] {
            let first = c.pieces.len() as u32;
            let tag = Tag { outer: FROM_CAR as u16, inner: l.car_light.0, mirror: l.car_light.1, house: 0, far: false, zone: Zone::Under };
            c.add(w, Place::HOME, |_| tag, false);
            c.moving.push([first, c.pieces.len() as u32 - first]);
        }
        c
    }

    fn coat(&mut self, c: Coat) -> u32 {
        let row = [c.color.x, c.color.y, c.color.z, f32::from(c.finish as u8)];
        let all = &mut self.coats;
        *self.coat_of.entry(row.map(f32::to_bits)).or_insert_with(|| {
            all.push(row);
            all.len() as u32 - 1
        })
    }

    fn add(&mut self, w: &Works, at: Place, tag: impl Fn(usize) -> Tag, grouped: bool) {
        // the same thing may stand in both neighbourhoods: keep it once
        let keys: Vec<[u64; 2]> = w.model.shapes.par_iter().map(|s| {
            let m = &s.lods[0].mesh;
            let mut h = DefaultHasher::new();
            for v in &m.vertices {
                v.pos.iter().chain(&v.normal).for_each(|q| h.write_u32(q.to_bits()));
            }
            m.indices.iter().for_each(|i| h.write_u32(*i));
            [h.finish(), (m.vertices.len() as u64) << 32 | m.indices.len() as u64]
        }).collect();
        let mut fresh = Vec::new();
        let shape_of: Vec<u32> = keys.iter().enumerate().map(|(i, k)| {
            let next = (self.shapes.len() + fresh.len()) as u32;
            *self.shape_of.entry(*k).or_insert_with(|| {
                fresh.push(i);
                next
            })
        }).collect();
        // the heaviest shapes first, so that no core is left with one of them at the end
        let mut order = fresh;
        order.sort_by_key(|i| std::cmp::Reverse(w.model.shapes[*i].lods[0].mesh.indices.len()));
        let mut made: Vec<(usize, bool, [f32; 4], Vec<(f64, PieceMesh)>)> = order.into_par_iter().with_max_len(1).map(|i| {
            let s = &w.model.shapes[i];
            let mid = ((s.lo + s.hi) * 0.5).as_vec3();
            let fine = &s.lods[0].mesh;
            let r = fine.vertices.iter().map(|p| Vec3::from(p.pos).distance(mid)).fold(0.0, f32::max);
            // nobody sees what the heaviest lose here, not even with their nose on it
            let mark = fine.vertices.iter().map(|v| v.edge).fold(1.0, f32::min);
            // low carving loses its outline long before it loses its height
            let high = if (RAISED..READ).contains(&mark) { f64::from(mark - RAISED) } else { 1.0 };
            let start = if fine.indices.len() > HEAVY { thinned(fine, 0.0009_f64.min(high * 0.10)) } else { fine.clone() };
            let mut lods: Vec<(f64, PieceMesh)> = vec![(0.0, start)];
            // a stroke bent by a point of the picture is seen at once
            let hold = if fine.vertices.iter().any(|v| v.edge == READ) { 0.15 } else { 0.7 };
            for (k, far) in FAR.iter().enumerate().skip(1) {
                if mark == LAID && fine.indices.len() < 2400 || *far > f64::from(r) * 0.55 || lods[lods.len() - 1].1.indices.len() <= 36 {
                    break;
                }
                let m = thinned(&lods[lods.len() - 1].1, (*far * hold).min(high * [0.0, 0.18, 0.35, 0.8, 9.0][k]));
                if m.indices.is_empty() {
                    break;
                }
                if m.indices.len() * 10 < lods[lods.len() - 1].1.indices.len() * 8 {
                    lods.push((*far, m));
                }
            }
            (i, !closed(fine), [mid.x, mid.y, mid.z, r], lods)
        }).collect();
        made.sort_by_key(|m| m.0);
        for (_, open, ball, lods) in made {
            self.open.push(open);
            let mut row = Shape { ball, ..Shape::default() };
            for k in 0..LODS {
                if let Some((off, m)) = lods.get(k) {
                    row.lods[k] = self.mesh(m);
                    row.off[k] = *off as f32;
                } else {
                    row.lods[k] = row.lods[k - 1];
                    row.off[k] = 1e9;
                }
            }
            self.shapes.push(row);
        }
        // pieces near each other that are seen and lit alike go together
        let turn = at.turn;
        let mut rows: Vec<([i32; 3], Tag, bool, Piece, Vec3, f32)> = Vec::with_capacity(w.model.pieces.len());
        for (i, p) in w.model.pieces.iter().enumerate() {
            let t = tag(i);
            let c = [0, 1, 2, 3].map(|k| turn * DVec3::new(f64::from(p.m[0][k]), f64::from(p.m[1][k]), f64::from(p.m[2][k])));
            let o = c[3] + at.at;
            let m = [0, 1, 2].map(|r| [c[0][r] as f32, c[1][r] as f32, c[2][r] as f32, o[r] as f32]);
            let s = self.shapes[shape_of[p.shape as usize] as usize];
            let big = c[0].length().max(c[1].length()).max(c[2].length()) as f32;
            let mid = (DMat3::from_cols(c[0], c[1], c[2]) * Vec3::new(s.ball[0], s.ball[1], s.ball[2]).as_dvec3() + o).as_vec3();
            let flags = if matches!(w.coats[i].finish, Finish::Glass | Finish::OldGlass) { GLASS } else { 0 } | if c[0].cross(c[1]).dot(c[2]) < 0.0 { FLIPPED } else { 0 } | if self.open[shape_of[p.shape as usize] as usize] && !BEDDED.contains(&w.coats[i].finish) { OPEN } else { 0 };
            let coat = self.coat(w.coats[i]) | flags | u32::from(t.mirror) << 24;
            let piece = Piece { m, shape: shape_of[p.shape as usize], coat, seed: p.seed, light: u32::from(t.outer) | u32::from(t.inner) << 12 };
            let r = s.ball[3] * big;
            // big things on their own, so that they do not blow up a group of small ones
            let wide = r > 6.0;
            rows.push(((mid / if wide { 40.0 } else { 6.0 }).floor().as_ivec3().to_array(), t, wide, piece, mid, r));
        }
        if grouped {
            rows.sort_by_key(|a| (a.2, a.1.zone, a.1.house, a.1.far, a.0, a.3.shape));
        }
        let mut i = 0;
        while i < rows.len() {
            let a = (rows[i].2, rows[i].1.zone, rows[i].1.house, rows[i].1.far, rows[i].0);
            let mut n = 1;
            while n < GROUP && i + n < rows.len() && (rows[i + n].2, rows[i + n].1.zone, rows[i + n].1.house, rows[i + n].1.far, rows[i + n].0) == a {
                n += 1;
            }
            if grouped {
                let part = &rows[i..i + n];
                let (lo, hi) = part.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(q.4 - q.5), h.max(q.4 + q.5)));
                let mid = (lo + hi) * 0.5;
                let r = part.iter().map(|q| q.4.distance(mid) + q.5).fold(0.0, f32::max);
                self.groups.push(Group { ball: [mid.x, mid.y, mid.z, r], first: (self.pieces.len() + i) as u32, count: n as u32, house: u32::from(a.2), flags: if a.1 == Zone::Under { UNDER } else { 0 } | if a.3 { FAR_HOUSE } else { 0 } });
            }
            i += n;
        }
        self.pieces.extend(rows.into_iter().map(|r| r.3));
    }

    /// Stores a mesh as runs; gives the first and their number.
    fn mesh(&mut self, m: &PieceMesh) -> [u32; 2] {
        let base = self.corners.len() as u32;
        self.corners.extend(m.vertices.iter().map(|v| Corner { pos: v.pos, normal: oct(Vec3::from(v.normal)) }));
        let first = self.runs.len() as u32;
        let most = RUNS[2] as usize * 3;
        for run in m.indices.chunks(most) {
            self.runs.push([self.index.len() as u32, run.len() as u32 / 3]);
            self.index.extend(run.iter().map(|i| i + base));
        }
        [first, self.runs.len() as u32 - first]
    }
}
