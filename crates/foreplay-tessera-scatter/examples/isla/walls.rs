// SPDX-License-Identifier: MPL-2.0
//! What the feet stand on and what stops the body, read from the drawn triangles themselves,
//! one tile at a time as somebody walks into it.

use std::collections::HashMap;

use bevy_math::{Vec2, Vec3, Vec3Swizzles as _};
use foreplay_tessera_scatter::{ScatterInstance, ScatterPrototype};

use crate::land::LAND;

/// Side of a tile, in cells of one metre.
const TILE: i32 = 32;
/// Half the width of a body, metres.
const BODY: f32 = 0.28;
/// The highest step a foot takes.
const STEP: f32 = 0.55;

type Tri = [Vec3; 3];
/// A triangle, and how much grows on it, 0 to 1; less than nothing where it is no open ground.
type Face = (Tri, f32);
type Cell = (i32, i32);

fn cell(p: Vec2) -> Cell {
    (p.x.floor() as i32, p.y.floor() as i32)
}

fn tile(c: Cell) -> Cell {
    (c.0.div_euclid(TILE), c.1.div_euclid(TILE))
}

/// How much a triangle lies flat, 0 upright to 1 level.
fn level(t: &Tri) -> f32 {
    (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero().y.abs()
}

/// Height of a triangle over a place, if it covers it.
fn over(t: &Tri, p: Vec2) -> Option<f32> {
    let [a, b, c] = t.map(|q| q.xz() - p);
    let (u, v, w) = (b.perp_dot(c), c.perp_dot(a), a.perp_dot(b));
    let all = u + v + w;
    let inside = (u >= 0.0 && v >= 0.0 && w >= 0.0) || (u <= 0.0 && v <= 0.0 && w <= 0.0);
    (inside && all.abs() > 1e-9).then(|| (t[0].y * u + t[1].y * v + t[2].y * w) / all)
}

/// Where a level plane cuts a triangle.
fn cut(t: &Tri, y: f32) -> Option<[Vec2; 2]> {
    let mut ends = [Vec2::ZERO; 3];
    let mut n = 0;
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        if (a.y > y) != (b.y > y) {
            ends[n] = a.lerp(b, (y - a.y) / (b.y - a.y)).xz();
            n += 1;
        }
    }
    (n == 2).then_some([ends[0], ends[1]])
}

/// Whether the line from `from` along all of `way` goes through a triangle.
fn crosses(t: &Tri, from: Vec3, way: Vec3) -> bool {
    let (a, b) = (t[1] - t[0], t[2] - t[0]);
    let n = way.cross(b);
    let det = a.dot(n);
    let off = from - t[0];
    let (u, m) = (off.dot(n) / det, off.cross(a));
    let (v, k) = (way.dot(m) / det, b.dot(m) / det);
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&k)
}

pub struct Walls<'a> {
    protos: &'a [ScatterPrototype],
    instances: &'a [ScatterInstance],
    /// The pieces that reach into each tile.
    reach: HashMap<Cell, Vec<u32>>,
    near: HashMap<Cell, HashMap<Cell, Vec<Face>>>,
}

impl<'a> Walls<'a> {
    /// `leave_out` are the materials nobody bumps into.
    pub fn new(protos: &'a [ScatterPrototype], instances: &'a [ScatterInstance], leave_out: &[u32]) -> Self {
        let bounds: Vec<Option<(Vec3, Vec3)>> = protos
            .iter()
            .map(|p| {
                let l = p.lods.first().filter(|l| !l.vertices.is_empty() && !leave_out.contains(&p.material))?;
                let span = l.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())));
                Some(span)
            })
            .collect();
        let mut reach: HashMap<Cell, Vec<u32>> = HashMap::new();
        for (n, i) in (0..).zip(instances) {
            let Some((lo, hi)) = bounds[i.proto as usize] else { continue };
            let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
            let row = |r: usize| Vec3::new(i.m[r][0], i.m[r][1], i.m[r][2]);
            let at = Vec2::new(row(0).dot(mid) + i.m[0][3], row(2).dot(mid) + i.m[2][3]);
            let far = Vec2::new(row(0).abs().dot(half), row(2).abs().dot(half));
            let (a, b) = (tile(cell(at - far)), tile(cell(at + far)));
            for x in a.0..=b.0 {
                for z in a.1..=b.1 {
                    reach.entry((x, z)).or_default().push(n);
                }
            }
        }
        Self { protos, instances, reach, near: HashMap::new() }
    }

    fn read(&self, t: Cell) -> HashMap<Cell, Vec<Face>> {
        let (x0, z0) = (t.0 * TILE, t.1 * TILE);
        let mut out: HashMap<Cell, Vec<Face>> = HashMap::new();
        for i in self.reach.get(&t).into_iter().flatten().map(|n| &self.instances[*n as usize]) {
            let p = &self.protos[i.proto as usize];
            let l = &p.lods[0];
            let open = p.material == LAND;
            let to = |p: [f32; 3]| Vec3::from([0, 1, 2].map(|r| i.m[r][0] * p[0] + i.m[r][1] * p[1] + i.m[r][2] * p[2] + i.m[r][3]));
            let at: Vec<Vec3> = l.vertices.iter().map(|v| to(v.pos)).collect();
            for k in l.indices.chunks_exact(3) {
                let tri = [k[0], k[1], k[2]].map(|v| at[v as usize]);
                let grows = if open { k.iter().map(|&v| &l.vertices[v as usize]).map(|v| v.uv[0].clamp(0.0, 1.0) * (1.0 - v.uv[1].clamp(0.0, 1.0)) * (1.0 - v.aux.clamp(0.0, 1.0))).sum::<f32>() / 3.0 } else { -1.0 };
                let lo = cell(tri[0].min(tri[1]).min(tri[2]).xz());
                let hi = cell(tri[0].max(tri[1]).max(tri[2]).xz());
                for x in lo.0.max(x0)..=hi.0.min(x0 + TILE - 1) {
                    for z in lo.1.max(z0)..=hi.1.min(z0 + TILE - 1) {
                        out.entry((x, z)).or_default().push((tri, grows));
                    }
                }
            }
        }
        out
    }

    /// Reads the tiles within `r` metres and forgets those far behind.
    pub fn come(&mut self, p: Vec2, r: f32) {
        let here = tile(cell(p));
        self.near.retain(|t, _| (t.0 - here.0).abs().max((t.1 - here.1).abs()) <= 3);
        let (a, b) = (tile(cell(p - r)), tile(cell(p + r)));
        for t in (a.0..=b.0).flat_map(|x| (a.1..=b.1).map(move |z| (x, z))) {
            if !self.near.contains_key(&t) {
                let read = self.read(t);
                self.near.insert(t, read);
            }
        }
    }

    /// The same, but one tile at a time, the nearest first: for a view that must not stop.
    pub fn come_slowly(&mut self, p: Vec2, r: f32) {
        let (a, b) = (tile(cell(p - r)), tile(cell(p + r)));
        let off = |t: &Cell| (Vec2::new(t.0 as f32 + 0.5, t.1 as f32 + 0.5) * TILE as f32).distance_squared(p);
        let next = (a.0..=b.0).flat_map(|x| (a.1..=b.1).map(move |z| (x, z))).filter(|t| !self.near.contains_key(t)).min_by(|a, b| off(a).total_cmp(&off(b)));
        if let Some(t) = next {
            let read = self.read(t);
            self.near.insert(t, read);
        }
        let here = tile(cell(p));
        self.near.retain(|t, _| (t.0 - here.0).abs().max((t.1 - here.1).abs()) <= 3);
    }

    /// Whether all tiles within `r` metres have been read.
    pub fn ready(&self, p: Vec2, r: f32) -> bool {
        let (a, b) = (tile(cell(p - r)), tile(cell(p + r)));
        (a.0..=b.0).flat_map(|x| (a.1..=b.1).map(move |z| (x, z))).all(|t| self.near.contains_key(&t))
    }

    fn at(&self, c: Cell) -> &[Face] {
        self.near.get(&tile(c)).and_then(|t| t.get(&c)).map_or(&[], Vec::as_slice)
    }

    fn around(&self, p: Vec2, r: f32) -> impl Iterator<Item = &Tri> {
        let (a, b) = (cell(p - r), cell(p + r));
        (a.0..=b.0).flat_map(move |x| (a.1..=b.1).map(move |z| (x, z))).flat_map(|c| self.at(c)).map(|f| &f.0)
    }

    /// Height of open ground under the sky and how much grows there; none on roads, floors and
    /// what else covers it.
    pub fn green(&self, p: Vec2) -> Option<(f32, f32)> {
        let here = || self.at(cell(p)).iter().filter(|f| level(&f.0) > 0.5).filter_map(|f| Some((over(&f.0, p)?, f.1)));
        let (y, grows) = here().filter(|h| h.1 >= 0.0).max_by(|a, b| a.0.total_cmp(&b.0))?;
        // the leaves of a tree are no roof
        (!here().any(|h| h.1 < 0.0 && h.0 > y - 0.25 && h.0 < y + 1.2)).then_some((y, grows))
    }

    /// Whether nothing stands between two places.
    pub fn clear(&self, from: Vec3, to: Vec3) -> bool {
        let way = to - from;
        let steps = (way.xz().length() * 2.0).ceil().max(1.0) as usize;
        (0..=steps).map(|k| from + way * (k as f32 / steps as f32)).all(|p| !self.around(p.xz(), 0.5).any(|t| crosses(t, from, way)))
    }

    /// The highest thing to stand on that feet at height `feet` can step onto.
    pub fn floor(&self, p: Vec2, feet: f32) -> Option<f32> {
        self.at(cell(p)).iter().map(|f| &f.0).filter(|t| level(t) > 0.6).filter_map(|t| over(t, p)).filter(|y| *y <= feet + STEP).reduce(f32::max)
    }

    /// Where somebody ends up who wants to stand at `p`: out of the walls.
    pub fn stopped(&self, mut p: Vec2, feet: f32) -> Vec2 {
        for _ in 0..4 {
            let mut push = Vec2::ZERO;
            for t in self.around(p, BODY).filter(|t| level(t) < 0.75) {
                for up in [0.7, 1.15, 1.6] {
                    let Some([a, b]) = cut(t, feet + up) else { continue };
                    let on = a + (b - a) * ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let off = p - on;
                    let deep = BODY - off.length();
                    if deep > push.length() {
                        push = off.normalize_or(Vec2::X) * deep;
                    }
                }
            }
            if push == Vec2::ZERO {
                break;
            }
            p += push;
        }
        p
    }

    /// The nearest place under the open sky with room around it.
    pub fn outside(&mut self, p: Vec2, ground: impl Fn(Vec2) -> f32) -> Vec2 {
        for n in 0..900 {
            // a spiral that covers its area evenly, out to 45 m
            let q = p + Vec2::from_angle(n as f32 * 2.399_963) * (n as f32).sqrt() * 1.5;
            self.come(q, 2.0);
            let feet = ground(q);
            let covered = self.at(cell(q)).iter().filter_map(|t| over(&t.0, q)).any(|y| y > feet + 1.0);
            let tight = self.around(q, 1.5).any(|t| cut(t, feet + 1.0).is_some_and(|s| s.iter().any(|e| e.distance(q) < 1.5)));
            if !covered && !tight {
                return q;
            }
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_tessera_scatter::{ScatterLod, ScatterVertex};

    /// A room 4 m square and 3 m high with a roof, no floor.
    fn room() -> (Vec<ScatterPrototype>, Vec<ScatterInstance>) {
        let c: Vec<ScatterVertex> = (0..8)
            .map(|k| ScatterVertex { pos: [(k & 1) as f32 * 4.0, (k >> 2) as f32 * 3.0, (k >> 1 & 1) as f32 * 4.0], normal: [0.0; 3], uv: [0.0; 2], aux: 0.0 })
            .collect();
        let q = |a: u32, b: u32, c: u32, d: u32| [a, b, c, b, d, c];
        let indices = [q(0, 1, 4, 5), q(2, 3, 6, 7), q(0, 2, 4, 6), q(1, 3, 5, 7), q(4, 5, 6, 7)].concat();
        let p = ScatterPrototype { lods: vec![ScatterLod { vertices: c, indices, min_px: 0.0 }], material: 1, two_sided: false };
        let m = [[1.0, 0.0, 0.0, 10.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 20.0]];
        (vec![p], vec![ScatterInstance { m, proto: 0, seed: 0, a: 0.0, sat: 0.0 }])
    }

    #[test]
    fn a_wall_stops_a_body_and_a_roof_carries_one() {
        let (p, i) = room();
        let mut w = Walls::new(&p, &i, &[]);
        let front = Vec2::new(12.0, 19.9);
        w.come(front, 8.0);
        let stands = w.stopped(front, 0.0);
        assert!((stands - Vec2::new(12.0, 20.0 - BODY)).length() < 1e-3, "{stands}");
        let free = Vec2::new(12.0, 15.0);
        assert_eq!(w.stopped(free, 0.0), free);
        assert_eq!(w.floor(Vec2::new(12.0, 22.5), 3.2), Some(3.0));
        assert_eq!(w.floor(Vec2::new(12.0, 22.5), 0.0), None);
        let (out, inside) = (Vec3::new(12.1, 1.5, 17.0), Vec3::new(12.3, 1.6, 22.0));
        assert!(!w.clear(out, inside) && !w.clear(inside, out));
        assert!(w.clear(out, Vec3::new(15.0, 1.5, 19.0)) && w.clear(out, out + Vec3::Y * 9.0));
    }

    #[test]
    fn landing_in_a_room_puts_you_in_the_open() {
        let (p, i) = room();
        let mut w = Walls::new(&p, &i, &[]);
        let q = w.outside(Vec2::new(12.0, 22.0), |_| 0.0);
        assert!(q.x < 10.0 || q.x > 14.0 || q.y < 20.0 || q.y > 24.0, "{q}");
        // and materials left out are no walls
        let mut none = Walls::new(&p, &i, &[1]);
        assert_eq!(none.outside(Vec2::new(12.0, 22.0), |_| 0.0), Vec2::new(12.0, 22.0));
    }
}
