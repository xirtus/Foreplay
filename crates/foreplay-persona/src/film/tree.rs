// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finding what a ray meets, among millions of triangles or hairs.

use bevy_math::{Vec3, Vec3A};

/// A ray: `d` is a unit vector.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ray {
    pub o: Vec3,
    pub d: Vec3,
}

/// The nearest thing met so far.
#[derive(Debug, Clone, Copy)]
pub(super) struct Hit {
    pub t: f32,
    pub id: u32,
    /// Triangles: the weights of the second and third corner. Hairs: place
    /// along the piece, and offset across it from -1 to 1.
    pub u: f32,
    pub v: f32,
}

pub(super) trait Shape: Copy + Send + Sync {
    fn bounds(&self) -> (Vec3, Vec3);
    fn hit(&self, r: &Ray, far: f32) -> Option<(f32, f32, f32)>;
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Tri(pub [Vec3; 3]);

impl Shape for Tri {
    fn bounds(&self) -> (Vec3, Vec3) {
        let [a, b, c] = self.0;
        (a.min(b).min(c), a.max(b).max(c))
    }
    fn hit(&self, r: &Ray, far: f32) -> Option<(f32, f32, f32)> {
        let (e1, e2) = (self.0[1] - self.0[0], self.0[2] - self.0[0]);
        let p = r.d.cross(e2);
        let det = e1.dot(p);
        if det == 0.0 {
            return None;
        }
        let inv = 1.0 / det;
        let s = r.o - self.0[0];
        let u = s.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = r.d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(q) * inv;
        (t > 1e-6 && t < far).then_some((t, u, v))
    }
}

/// A straight piece of hair, drawn as a ribbon that faces every ray.
#[derive(Debug, Clone, Copy)]
pub(super) struct Piece {
    pub a: Vec3,
    pub ra: f32,
    pub b: Vec3,
    pub rb: f32,
}

impl Shape for Piece {
    fn bounds(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.ra.max(self.rb));
        (self.a.min(self.b) - r, self.a.max(self.b) + r)
    }
    fn hit(&self, r: &Ray, far: f32) -> Option<(f32, f32, f32)> {
        let e = self.b - self.a;
        let w = self.a - r.o;
        // The nearest points of two lines, with the ray's direction a unit.
        let (ed, ee) = (e.dot(r.d), e.length_squared());
        let den = ee - ed * ed;
        if den < 1e-16 {
            return None;
        }
        let (wd, we) = (w.dot(r.d), w.dot(e));
        let s = ((wd * ed - we) / den).clamp(0.0, 1.0);
        let q = w + e * s;
        let t = q.dot(r.d);
        if t < 1e-6 || t >= far {
            return None;
        }
        let off = q - r.d * t;
        let rad = self.ra + (self.rb - self.ra) * s;
        let d2 = off.length_squared();
        if d2 > rad * rad {
            return None;
        }
        let across = r.d.cross(e);
        let h = d2.sqrt() / rad * across.dot(off).signum();
        Some((t, s, h.clamp(-0.999, 0.999)))
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    lo: Vec3A,
    hi: Vec3A,
    /// Leaf: first shape. Branch: right child; the left one is next in line.
    at: u32,
    /// Shapes in a leaf, 0 in a branch.
    n: u32,
}

pub(super) struct Bvh<S> {
    nodes: Vec<Node>,
    shapes: Vec<S>,
    ids: Vec<u32>,
}

const LEAF: usize = 4;
const BINS: usize = 12;

type Item = (Vec3A, Vec3A, u32);

fn build(items: &mut [Item], first: usize, threads: usize) -> Vec<Node> {
    let (mut lo, mut hi) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
    let (mut clo, mut chi) = (lo, hi);
    for (a, b, _) in items.iter() {
        lo = lo.min(*a);
        hi = hi.max(*b);
        let c = *a + *b;
        clo = clo.min(c);
        chi = chi.max(c);
    }
    let leaf = |n: usize| vec![Node { lo, hi, at: first as u32, n: n as u32 }];
    let size = chi - clo;
    if items.len() <= LEAF || size.max_element() <= 0.0 {
        return leaf(items.len());
    }
    let area = |a: Vec3A, b: Vec3A| {
        let d = (b - a).max(Vec3A::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let mut best = (f32::MAX, 0, 0);
    for ax in 0..3 {
        if size[ax] <= 0.0 {
            continue;
        }
        let scale = BINS as f32 * 0.9999 / size[ax];
        let mut bins = [(Vec3A::INFINITY, Vec3A::NEG_INFINITY, 0usize); BINS];
        for (a, b, _) in items.iter() {
            let bin = &mut bins[((a[ax] + b[ax] - clo[ax]) * scale) as usize];
            *bin = (bin.0.min(*a), bin.1.max(*b), bin.2 + 1);
        }
        let join = |x: (Vec3A, Vec3A, usize), y: &(Vec3A, Vec3A, usize)| (x.0.min(y.0), x.1.max(y.1), x.2 + y.2);
        let none = (Vec3A::INFINITY, Vec3A::NEG_INFINITY, 0);
        let mut right = [none; BINS];
        for k in (0..BINS - 1).rev() {
            right[k] = join(right[k + 1], &bins[k + 1]);
        }
        let mut left = none;
        for k in 0..BINS - 1 {
            left = join(left, &bins[k]);
            if left.2 == 0 || right[k].2 == 0 {
                continue;
            }
            let cost = area(left.0, left.1) * left.2 as f32 + area(right[k].0, right[k].1) * right[k].2 as f32;
            if cost < best.0 {
                best = (cost, ax, k);
            }
        }
    }
    let (_, ax, k) = best;
    let scale = BINS as f32 * 0.9999 / size[ax];
    let mut mid = 0;
    for i in 0..items.len() {
        if ((items[i].0[ax] + items[i].1[ax] - clo[ax]) * scale) as usize <= k {
            items.swap(i, mid);
            mid += 1;
        }
    }
    if mid == 0 || mid == items.len() {
        mid = items.len() / 2;
    }
    let (l, r) = items.split_at_mut(mid);
    let (l, r) = if threads > 1 {
        std::thread::scope(|s| {
            let l = s.spawn(|| build(l, first, threads / 2));
            let r = build(r, first + mid, threads / 2);
            (l.join().expect("building a tree"), r)
        })
    } else {
        (build(l, first, 1), build(r, first + mid, 1))
    };
    // Children count from their own start; move them to where they land.
    let mut out = Vec::with_capacity(1 + l.len() + r.len());
    out.push(Node { lo, hi, at: 1 + l.len() as u32, n: 0 });
    for (part, by) in [(l, 1), (r, 0)] {
        let by = if by == 1 { 1 } else { out.len() as u32 };
        out.extend(part.into_iter().map(|mut n| {
            if n.n == 0 {
                n.at += by;
            }
            n
        }));
    }
    out
}

impl<S: Shape> Bvh<S> {
    pub fn new(shapes: &[S]) -> Self {
        let mut items: Vec<Item> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let (lo, hi) = s.bounds();
                (lo.into(), hi.into(), i as u32)
            })
            .collect();
        let nodes = if items.is_empty() { Vec::new() } else { build(&mut items, 0, 8) };
        let ids: Vec<u32> = items.iter().map(|i| i.2).collect();
        Self { nodes, shapes: ids.iter().map(|&i| shapes[i as usize]).collect(), ids }
    }

    /// The nearest shape before `far`; with `any`, the first one found.
    pub fn hit(&self, r: &Ray, mut far: f32, any: bool) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let o = Vec3A::from(r.o);
        let inv = Vec3A::from(r.d).recip();
        let enter = |n: &Node, far: f32| {
            let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
            let t0 = a.min(b).max_element().max(0.0);
            // A hair's breadth of slack against rounding.
            let t1 = a.max(b).min_element() * 1.000_001;
            if t0 <= t1.min(far) { t0 } else { f32::INFINITY }
        };
        let mut best = None;
        let mut stack = [(0u32, 0.0f32); 96];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (i, t) = stack[top];
            if t >= far {
                continue;
            }
            let n = &self.nodes[i as usize];
            if n.n > 0 {
                for k in n.at..n.at + n.n {
                    if let Some((t, u, v)) = self.shapes[k as usize].hit(r, far) {
                        far = t;
                        best = Some(Hit { t, id: self.ids[k as usize], u, v });
                        if any {
                            return best;
                        }
                    }
                }
                continue;
            }
            let (a, b) = (i + 1, n.at);
            let (ta, tb) = (enter(&self.nodes[a as usize], far), enter(&self.nodes[b as usize], far));
            let (near, late) = if ta <= tb { ((a, ta), (b, tb)) } else { ((b, tb), (a, ta)) };
            for c in [late, near] {
                if c.1.is_finite() {
                    stack[top] = c;
                    top += 1;
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_finds_what_trying_every_shape_finds() {
        let mut r = crate::film::Dice::new(3);
        let mut at = || Vec3::new(3.0 * r.f() - 1.5, 3.0 * r.f() - 1.5, 3.0 * r.f() - 1.5);
        let tris: Vec<Tri> = (0..300)
            .map(|_| {
                let c = at();
                Tri([c, c + 0.2 * at(), c + 0.2 * at()])
            })
            .collect();
        let hairs: Vec<Piece> = (0..300)
            .map(|_| {
                let a = at();
                Piece { a, ra: 0.02, b: a + 0.3 * at(), rb: 0.01 }
            })
            .collect();
        let (t, h) = (Bvh::new(&tris), Bvh::new(&hairs));
        fn slow<S: Shape>(s: &[S], r: &Ray) -> Option<u32> {
            let mut far = f32::MAX;
            let mut best = None;
            for (i, s) in s.iter().enumerate() {
                if let Some((t, ..)) = s.hit(r, far) {
                    (far, best) = (t, Some(i as u32));
                }
            }
            best
        }
        let mut met = 0;
        for _ in 0..2000 {
            let ray = Ray { o: 3.0 * at(), d: Vec3::ZERO };
            let ray = Ray { d: (at() - ray.o).normalize(), ..ray };
            let (a, b) = (t.hit(&ray, f32::MAX, false).map(|h| h.id), h.hit(&ray, f32::MAX, false).map(|h| h.id));
            assert_eq!(a, slow(&tris, &ray));
            assert_eq!(b, slow(&hairs, &ray));
            assert_eq!(a.is_some(), t.hit(&ray, f32::MAX, true).is_some());
            met += usize::from(a.is_some()) + usize::from(b.is_some());
        }
        assert!(met > 300, "{met}");
    }
}
