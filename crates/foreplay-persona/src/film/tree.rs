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

#[inline]
fn bin_index(val: f32, clo: f32, scale: f32) -> usize {
    let t = (val - clo) * scale;
    if t.is_nan() || t <= 0.0 {
        0
    } else if t >= (BINS - 1) as f32 {
        BINS - 1
    } else {
        (t as usize).min(BINS - 1)
    }
}

fn partition_items(items: &mut [Item], clo: Vec3A, size: Vec3A) -> usize {
    let area = |a: Vec3A, b: Vec3A| {
        let d = (b - a).max(Vec3A::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let mut best = (f32::MAX, 0usize, 0usize);
    for ax in 0..3 {
        if !size[ax].is_finite() || size[ax] <= 0.0 {
            continue;
        }
        let scale = BINS as f32 * 0.9999 / size[ax];
        if !scale.is_finite() {
            continue;
        }
        let mut bins = [(Vec3A::INFINITY, Vec3A::NEG_INFINITY, 0usize); BINS];
        for (a, b, _) in items.iter() {
            let bin = &mut bins[bin_index(a[ax] + b[ax], clo[ax], scale)];
            *bin = (bin.0.min(*a), bin.1.max(*b), bin.2 + 1);
        }
        let join = |x: (Vec3A, Vec3A, usize), y: &(Vec3A, Vec3A, usize)| {
            (x.0.min(y.0), x.1.max(y.1), x.2 + y.2)
        };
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
            let cost = area(left.0, left.1) * left.2 as f32
                + area(right[k].0, right[k].1) * right[k].2 as f32;
            if cost < best.0 {
                best = (cost, ax, k);
            }
        }
    }
    if best.0 == f32::MAX || !best.0.is_finite() {
        return items.len() / 2;
    }
    let (_, ax, k) = best;
    let scale = BINS as f32 * 0.9999 / size[ax];
    if !scale.is_finite() {
        return items.len() / 2;
    }
    let mut mid = 0;
    for i in 0..items.len() {
        if bin_index(items[i].0[ax] + items[i].1[ax], clo[ax], scale) <= k {
            items.swap(i, mid);
            mid += 1;
        }
    }
    if mid == 0 || mid == items.len() {
        items.len() / 2
    } else {
        mid
    }
}

fn bounds_of(items: &[Item]) -> (Vec3A, Vec3A, Vec3A, Vec3A) {
    let (mut lo, mut hi) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
    let (mut clo, mut chi) = (lo, hi);
    for (a, b, _) in items.iter() {
        lo = lo.min(*a);
        hi = hi.max(*b);
        let c = *a + *b;
        clo = clo.min(c);
        chi = chi.max(c);
    }
    (lo, hi, clo, chi)
}

fn build_into(items: &mut [Item], first: usize, nodes: &mut Vec<Node>) {
    let (lo, hi, clo, chi) = bounds_of(items);
    let size = chi - clo;
    let max_ext = size.max_element();
    if items.len() <= LEAF || !max_ext.is_finite() || max_ext <= 0.0 {
        nodes.push(Node {
            lo,
            hi,
            at: first as u32,
            n: items.len() as u32,
        });
        return;
    }
    let mid = partition_items(items, clo, size);
    let idx = nodes.len();
    nodes.push(Node { lo, hi, at: 0, n: 0 });
    let (l, r) = items.split_at_mut(mid);
    build_into(l, first, nodes);
    let right = nodes.len() as u32;
    nodes[idx].at = right;
    build_into(r, first + mid, nodes);
}

fn build(items: &mut [Item], first: usize, threads: usize) -> Vec<Node> {
    if threads <= 1 || items.len() < 1024 {
        let mut nodes = Vec::with_capacity(items.len().saturating_mul(2).max(1));
        build_into(items, first, &mut nodes);
        return nodes;
    }
    let (lo, hi, clo, chi) = bounds_of(items);
    let size = chi - clo;
    let max_ext = size.max_element();
    if items.len() <= LEAF || !max_ext.is_finite() || max_ext <= 0.0 {
        return vec![Node {
            lo,
            hi,
            at: first as u32,
            n: items.len() as u32,
        }];
    }
    let mid = partition_items(items, clo, size);
    let (l, r) = items.split_at_mut(mid);
    let (l, r) = std::thread::scope(|s| {
        let l = s.spawn(|| build(l, first, threads / 2));
        let r = build(r, first + mid, threads / 2);
        (l.join().expect("building a tree"), r)
    });
    // Children count from their own start; move them to where they land.
    let mut out = Vec::with_capacity(1 + l.len() + r.len());
    out.push(Node {
        lo,
        hi,
        at: 1 + l.len() as u32,
        n: 0,
    });
    out.extend(l.into_iter().map(|mut n| {
        if n.n == 0 {
            n.at += 1;
        }
        n
    }));
    let right_off = out.len() as u32;
    out.extend(r.into_iter().map(|mut n| {
        if n.n == 0 {
            n.at += right_off;
        }
        n
    }));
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
        let mut overflow = Vec::new();
        let mut top = 1usize;
        while top > 0 || !overflow.is_empty() {
            let (i, t) = if let Some(entry) = overflow.pop() {
                entry
            } else {
                top -= 1;
                stack[top]
            };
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
                    if overflow.is_empty() && top < stack.len() {
                        stack[top] = c;
                        top += 1;
                    } else {
                        overflow.push(c);
                    }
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

    #[test]
    fn bvh_handles_extreme_coords_subnormal_extents_and_all_bin_fallback() {
        // Case 1: tiny/subnormal extent where BINS / size overflows to Inf (previously OOB bin panic).
        let tiny_tris: Vec<Tri> = (0..16)
            .map(|i| {
                let d = i as f32 * 1.0e-40_f32;
                Tri([
                    Vec3::new(0.0, d, 0.0),
                    Vec3::new(0.0, d + 1.0e-40, 0.0),
                    Vec3::new(0.0, d, 1.0e-40),
                ])
            })
            .collect();
        let tiny_bvh = Bvh::new(&tiny_tris);
        let ray = Ray {
            o: Vec3::new(0.0, 0.0, -1.0),
            d: Vec3::Z,
        };
        let _ = tiny_bvh.hit(&ray, f32::MAX, false);

        // Case 2: huge coordinates where surface area overflows to Inf so best.0 stays f32::MAX
        // (and size[0] == 0.0 on the YZ plane) -> must fall back cleanly to midpoint split.
        let huge_tris: Vec<Tri> = (0..24)
            .map(|i| {
                let y = i as f32 * 1.0e20_f32;
                Tri([
                    Vec3::new(0.0, y, 0.0),
                    Vec3::new(0.0, y + 1.0e20, 0.0),
                    Vec3::new(0.0, y, 1.0e20),
                ])
            })
            .collect();
        let huge_bvh = Bvh::new(&huge_tris);
        assert!(!huge_bvh.nodes.is_empty());

        // Case 3: direct bin_index clamping on negative, >= BINS, Inf, and NaN.
        assert_eq!(bin_index(-10.0, 0.0, 1.0), 0);
        assert_eq!(bin_index(100.0, 0.0, 1.0), BINS - 1);
        assert_eq!(bin_index(f32::INFINITY, 0.0, 1.0), BINS - 1);
        assert_eq!(bin_index(f32::NEG_INFINITY, 0.0, 1.0), 0);
        assert_eq!(bin_index(f32::NAN, 0.0, 1.0), 0);

        // Case 4: >1024 shapes exercises parallel top-level build + in-place subtrees.
        let mut r = crate::film::Dice::new(9);
        let mut at = || Vec3::new(4.0 * r.f() - 2.0, 4.0 * r.f() - 2.0, 4.0 * r.f() - 2.0);
        let many: Vec<Tri> = (0..1500)
            .map(|_| {
                let c = at();
                Tri([c, c + 0.1 * at(), c + 0.1 * at()])
            })
            .collect();
        let big = Bvh::new(&many);
        for _ in 0..200 {
            let o = 3.0 * at();
            let d = (at() - o).normalize_or(Vec3::Z);
            let r = Ray { o, d };
            let got = big.hit(&r, f32::MAX, false).map(|h| h.id);
            let mut far = f32::MAX;
            let mut want = None;
            for (i, tri) in many.iter().enumerate() {
                if let Some((t, ..)) = tri.hit(&r, far) {
                    far = t;
                    want = Some(i as u32);
                }
            }
            assert_eq!(got, want);
        }
    }
}
