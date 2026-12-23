// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A small two-level ray caster: triangle trees that refit when a mesh moves,
//! and placed copies of them.

use bevy_math::{Quat, Vec3};

#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    /// First child, or first item of a leaf.
    first: u32,
    hi: Vec3,
    /// Items in a leaf, 0 for an inner node.
    count: u32,
}

/// Boxes in a tree; `order` maps leaf items to the caller's.
#[derive(Clone, Default)]
struct Tree {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

type Bounds = (Vec3, Vec3);

fn join(a: Bounds, b: Bounds) -> Bounds {
    (a.0.min(b.0), a.1.max(b.1))
}

const NOTHING: Bounds = (Vec3::INFINITY, Vec3::NEG_INFINITY);

fn area((lo, hi): Bounds) -> f32 {
    let d = (hi - lo).max(Vec3::ZERO);
    d.x * d.y + d.y * d.z + d.z * d.x
}

impl Tree {
    fn build(boxes: &[Bounds], leaf: usize) -> Self {
        let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
        let mid: Vec<Vec3> = boxes.iter().map(|b| (b.0 + b.1) * 0.5).collect();
        let mut nodes = vec![Node {
            lo: Vec3::ZERO,
            first: 0,
            hi: Vec3::ZERO,
            count: 0,
        }];
        let mut todo = vec![(0usize, 0usize, boxes.len())];
        while let Some((at, from, to)) = todo.pop() {
            let items = &mut order[from..to];
            let all = items
                .iter()
                .fold(NOTHING, |a, i| join(a, boxes[*i as usize]));
            nodes[at] = Node {
                lo: all.0,
                first: from as u32,
                hi: all.1,
                count: (to - from) as u32,
            };
            if to - from <= leaf {
                continue;
            }
            let span = items.iter().fold(NOTHING, |a, i| {
                join(a, (mid[*i as usize], mid[*i as usize]))
            });
            const BINS: usize = 16;
            let mut best = (f32::INFINITY, 0, 0);
            for axis in 0..3 {
                let (lo, wide) = (span.0[axis], span.1[axis] - span.0[axis]);
                if wide < 1e-7 {
                    continue;
                }
                let mut bins = [(NOTHING, 0u32); BINS];
                for i in items.iter() {
                    let k = (((mid[*i as usize][axis] - lo) / wide * BINS as f32) as usize)
                        .min(BINS - 1);
                    bins[k] = (join(bins[k].0, boxes[*i as usize]), bins[k].1 + 1);
                }
                let mut right = [(NOTHING, 0u32); BINS + 1];
                for k in (0..BINS).rev() {
                    right[k] = (join(right[k + 1].0, bins[k].0), right[k + 1].1 + bins[k].1);
                }
                let mut left = (NOTHING, 0u32);
                for k in 1..BINS {
                    left = (join(left.0, bins[k - 1].0), left.1 + bins[k - 1].1);
                    if left.1 == 0 || right[k].1 == 0 {
                        continue;
                    }
                    let cost = area(left.0) * left.1 as f32 + area(right[k].0) * right[k].1 as f32;
                    if cost < best.0 {
                        best = (cost, axis, k);
                    }
                }
            }
            let split = if best.0.is_finite() {
                let (_, axis, k) = best;
                let (lo, wide) = (span.0[axis], span.1[axis] - span.0[axis]);
                let mut s = 0;
                for i in 0..items.len() {
                    if (((mid[items[i] as usize][axis] - lo) / wide * BINS as f32) as usize)
                        .min(BINS - 1)
                        < k
                    {
                        items.swap(i, s);
                        s += 1;
                    }
                }
                s
            } else {
                items.len() / 2
            };
            let first = nodes.len();
            nodes.extend([nodes[at]; 2]);
            nodes[at].first = first as u32;
            nodes[at].count = 0;
            todo.push((first, from, from + split));
            todo.push((first + 1, from + split, to));
        }
        Self { nodes, order }
    }

    fn refit(&mut self, boxes: impl Fn(usize) -> Bounds) {
        for i in (0..self.nodes.len()).rev() {
            let n = self.nodes[i];
            let b = if n.count > 0 {
                (n.first..n.first + n.count).fold(NOTHING, |a, k| join(a, boxes(k as usize)))
            } else {
                let [a, b] = [n.first as usize, n.first as usize + 1]
                    .map(|k| (self.nodes[k].lo, self.nodes[k].hi));
                join(a, b)
            };
            (self.nodes[i].lo, self.nodes[i].hi) = b;
        }
    }

    /// Visits leaf items near first; `item` returns the new far end of the ray,
    /// a negative one to stop.
    #[inline]
    fn walk(&self, o: Vec3, d: Vec3, mut far: f32, mut item: impl FnMut(usize, f32) -> f32) {
        if self.nodes.is_empty() {
            return;
        }
        let inv = d.recip();
        let enter = |n: &Node, far: f32| {
            let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
            let near = a.min(b).max_element().max(0.0);
            if near <= a.max(b).min_element().min(far) {
                near
            } else {
                f32::INFINITY
            }
        };
        if enter(&self.nodes[0], far) == f32::INFINITY {
            return;
        }
        let mut stack = [(0u32, 0f32); 64];
        let (mut top, mut at) = (0, 0u32);
        loop {
            let n = &self.nodes[at as usize];
            if n.count > 0 {
                for k in n.first..n.first + n.count {
                    far = item(k as usize, far);
                    if far < 0.0 {
                        return;
                    }
                }
            } else {
                let (a, b) = (n.first, n.first + 1);
                let (ta, tb) = (
                    enter(&self.nodes[a as usize], far),
                    enter(&self.nodes[b as usize], far),
                );
                let ((n0, t0), (n1, t1)) = if ta <= tb {
                    ((a, ta), (b, tb))
                } else {
                    ((b, tb), (a, ta))
                };
                if t1 < f32::INFINITY {
                    stack[top] = (n1, t1);
                    top += 1;
                }
                if t0 < f32::INFINITY {
                    at = n0;
                    continue;
                }
            }
            loop {
                if top == 0 {
                    return;
                }
                top -= 1;
                if stack[top].1 <= far {
                    at = stack[top].0;
                    break;
                }
            }
        }
    }
}

/// Triangles ready for rays.
#[derive(Clone, Default)]
pub struct Solid {
    tree: Tree,
    /// Corner and two edges, in leaf order.
    tris: Vec<[Vec3; 3]>,
}

fn corners(p: &[Vec3], t: [u32; 3]) -> [Vec3; 3] {
    let [a, b, c] = t.map(|i| p[i as usize]);
    [a, b - a, c - a]
}

fn bounds(t: &[Vec3; 3]) -> Bounds {
    let (a, b, c) = (t[0], t[0] + t[1], t[0] + t[2]);
    (a.min(b).min(c), a.max(b).max(c))
}

impl Solid {
    pub fn new(p: &[Vec3], tris: &[[u32; 3]]) -> Self {
        let boxes: Vec<Bounds> = tris.iter().map(|t| bounds(&corners(p, *t))).collect();
        let tree = Tree::build(&boxes, 3);
        Self {
            tris: tree
                .order
                .iter()
                .map(|i| corners(p, tris[*i as usize]))
                .collect(),
            tree,
        }
    }

    /// The same triangles with moved points.
    pub fn moved(&mut self, p: &[Vec3], tris: &[[u32; 3]]) {
        for (t, i) in self.tris.iter_mut().zip(&self.tree.order) {
            *t = corners(p, tris[*i as usize]);
        }
        let all = &self.tris;
        self.tree.refit(|k| bounds(&all[k]));
    }

    fn hit(&self, o: Vec3, d: Vec3, far: f32, any: bool) -> Option<(f32, f32, f32, u32)> {
        let mut best = None;
        self.tree.walk(o, d, far, |k, far| {
            let [a, e, f] = self.tris[k];
            let p = d.cross(f);
            let det = e.dot(p);
            if det.abs() < 1e-14 {
                return far;
            }
            let inv = 1.0 / det;
            let s = o - a;
            let u = s.dot(p) * inv;
            if !(0.0..=1.0).contains(&u) {
                return far;
            }
            let q = s.cross(e);
            let v = d.dot(q) * inv;
            if v < 0.0 || u + v > 1.0 {
                return far;
            }
            let t = f.dot(q) * inv;
            if t <= 1e-5 || t >= far {
                return far;
            }
            best = Some((t, u, v, self.tree.order[k]));
            if any { -1.0 } else { t }
        });
        best
    }
}

/// A copy of a solid somewhere: `scale`, then `turn`, then `at`.
#[derive(Clone, Copy)]
pub struct Placed {
    pub solid: usize,
    pub at: Vec3,
    pub turn: Quat,
    pub scale: f32,
}

#[derive(Clone, Copy)]
pub struct Hit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri: u32,
    /// Index into the scene's placed solids.
    pub placed: u32,
}

/// Solids and where they stand.
#[derive(Clone, Default)]
pub struct Scene {
    tree: Tree,
    pub placed: Vec<Placed>,
}

impl Scene {
    pub fn new(solids: &[&Solid], placed: Vec<Placed>) -> Self {
        let boxes: Vec<Bounds> = placed
            .iter()
            .map(|p| {
                let n = solids[p.solid].tree.nodes[0];
                (0..8).fold(NOTHING, |b, k| {
                    let c = Vec3::new(
                        if k & 1 == 0 { n.lo.x } else { n.hi.x },
                        if k & 2 == 0 { n.lo.y } else { n.hi.y },
                        if k & 4 == 0 { n.lo.z } else { n.hi.z },
                    );
                    let c = p.at + p.turn * (c * p.scale);
                    join(b, (c, c))
                })
            })
            .collect();
        Self {
            tree: Tree::build(&boxes, 1),
            placed,
        }
    }

    pub fn hit(&self, solids: &[&Solid], o: Vec3, d: Vec3, far: f32, any: bool) -> Option<Hit> {
        let mut best = None;
        self.tree.walk(o, d, far, |k, far| {
            let id = self.tree.order[k];
            let p = &self.placed[id as usize];
            let back = p.turn.inverse();
            let (o, d) = (back * (o - p.at) / p.scale, back * d / p.scale);
            match solids[p.solid].hit(o, d, far, any) {
                Some((t, u, v, tri)) => {
                    best = Some(Hit {
                        t,
                        u,
                        v,
                        tri,
                        placed: id,
                    });
                    if any { -1.0 } else { t }
                }
                None => far,
            }
        });
        best
    }
}
