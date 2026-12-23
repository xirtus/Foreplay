// SPDX-License-Identifier: MPL-2.0
//! Shapes of pitched roofs over any convex outline: hips, gables, tower caps and porch roofs,
//! cut where they run into each other or against a higher wall.
//!
//! Every sloped side of an outline rises inward at the roof's pitch, and the lowest slope wins,
//! which gives hips, valleys and ridges without special cases.

use crate::model::*;

/// What a side of a roof face is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rim {
    /// Low edge with the gutter.
    Eave,
    /// Meets the face over this side of the outline.
    Hip(usize),
    /// Open end over a gable.
    Rake,
    /// Stops at a wall.
    Flush,
}

/// One slope of a roof. In its own axes U runs along the eave with the house on the left and V
/// up the slope, from the wall plate at the start of the side.
#[derive(Clone, Debug)]
pub struct Face {
    /// Side of the outline it stands on.
    pub side: usize,
    pub origin: [f64; 3],
    pub along: P2,
    /// Radians.
    pub slope: f64,
    /// Whole face, counter-clockwise, before other roofs and walls cut it.
    pub poly: Vec<P2>,
    /// What the edge from `poly[k]` to the next point is.
    pub rims: Vec<Rim>,
    /// What is left, in convex pieces.
    pub pieces: Vec<Vec<P2>>,
}

/// Upright end of a gabled roof, in metres along the side and above the plate.
#[derive(Clone, Debug)]
pub struct GableWall {
    pub a: P2,
    pub b: P2,
    pub base: f64,
    pub poly: Vec<P2>,
}

#[derive(Clone, Debug, Default)]
pub struct RoofShapeOf {
    pub faces: Vec<Face>,
    pub gables: Vec<GableWall>,
}

/// Keeps the points where `c[0] + c[1] x + c[2] y >= 0`.
type Side = [f64; 3];

fn value(c: Side, p: P2) -> f64 {
    c[0] + c[1] * p[0] + c[2] * p[1]
}

/// Cuts a convex polygon; the new edge gets `tag`.
fn clip_tagged<T: Copy>(poly: &[(P2, T)], c: Side, tag: T) -> Vec<(P2, T)> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let (p, t) = poly[i];
        let q = poly[(i + 1) % poly.len()].0;
        let (vp, vq) = (value(c, p), value(c, q));
        let cross = || {
            let k = vp / (vp - vq);
            [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]
        };
        if vp >= 0.0 {
            out.push((p, t));
            if vq < 0.0 {
                out.push((cross(), tag));
            }
        } else if vq >= 0.0 {
            out.push((cross(), t));
        }
    }
    // drop points that fell together
    let n = out.len();
    let far = |a: P2, b: P2| (a[0] - b[0]).hypot(a[1] - b[1]) > 1e-7;
    let keep: Vec<_> = (0..n).filter(|&i| far(out[i].0, out[(i + 1) % n].0)).map(|i| out[i]).collect();
    if keep.len() < 3 { Vec::new() } else { keep }
}

/// The part of a convex polygon where `c[0] + c[1] x + c[2] y >= 0`.
#[must_use]
pub fn clip(poly: &[P2], c: [f64; 3]) -> Vec<P2> {
    let t: Vec<(P2, ())> = poly.iter().map(|p| (*p, ())).collect();
    clip_tagged(&t, c, ()).into_iter().map(|p| p.0).collect()
}

/// The sides of a counter-clockwise convex polygon as cuts that keep its inside, moved out by
/// `grow`.
#[must_use]
pub fn sides(poly: &[P2], grow: f64) -> Vec<[f64; 3]> {
    (0..poly.len())
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-12);
            let n = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l];
            [grow - a[0] * n[0] - a[1] * n[1], n[0], n[1]]
        })
        .collect()
}

/// What two convex polygons share.
#[must_use]
pub fn common(a: &[P2], b: &[P2]) -> Vec<P2> {
    sides(b, 0.0).into_iter().fold(a.to_vec(), |p, c| clip(&p, c))
}

/// Takes the convex region inside all `hole` cuts out of convex pieces.
#[must_use]
pub fn without(pieces: Vec<Vec<P2>>, hole: &[[f64; 3]]) -> Vec<Vec<P2>> {
    let mut out = Vec::new();
    for p in pieces {
        let inner = hole.iter().fold(p.clone(), |q, &c| clip(&q, c));
        if signed_area(&inner).abs() < 1e-6 {
            out.push(p);
            continue;
        }
        let mut rest = p;
        for &c in hole {
            let off = clip(&rest, c.map(|v| -v));
            if signed_area(&off).abs() > 1e-6 {
                out.push(off);
            }
            rest = clip(&rest, c);
        }
    }
    out
}

/// Cuts any simple counter-clockwise polygon into convex ones.
#[must_use]
pub fn convex_parts(poly: &[P2]) -> Vec<Vec<P2>> {
    let n = poly.len();
    let turn = |a: P2, b: P2, c: P2| (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    let notch = (0..n).find(|&i| turn(poly[(i + n - 1) % n], poly[i], poly[(i + 1) % n]) < -1e-7);
    let Some(i) = notch else { return vec![poly.to_vec()] };
    // carry the edge that ends in the notch on until it meets the other side
    let (a, p) = (poly[(i + n - 1) % n], poly[i]);
    let l = (p[0] - a[0]).hypot(p[1] - a[1]);
    let d = [(p[0] - a[0]) / l, (p[1] - a[1]) / l];
    let mut best: Option<(f64, usize, P2)> = None;
    for k in 0..n {
        let j = (k + 1) % n;
        if k == i || j == i {
            continue;
        }
        let (q, r) = (poly[k], poly[j]);
        let side = |c: P2| d[0] * (c[1] - p[1]) - d[1] * (c[0] - p[0]);
        let (sq, sr) = (side(q), side(r));
        if (sq > 1e-9) == (sr > 1e-9) {
            continue;
        }
        let t = sq / (sq - sr);
        let x = [q[0] + (r[0] - q[0]) * t, q[1] + (r[1] - q[1]) * t];
        let along = (x[0] - p[0]) * d[0] + (x[1] - p[1]) * d[1];
        if along > 1e-7 && best.is_none_or(|b| along < b.0) {
            best = Some((along, k, x));
        }
    }
    let Some((_, k, x)) = best else { return vec![poly.to_vec()] };
    let ring = |from: usize, to: usize| {
        let mut v = vec![poly[from]];
        let mut j = from;
        while j != to {
            j = (j + 1) % n;
            v.push(poly[j]);
        }
        v
    };
    let mut one = ring(i, k);
    one.push(x);
    let mut two = ring((k + 1) % n, i);
    two.push(x);
    let clean = |v: Vec<P2>| -> Vec<P2> {
        let m = v.len();
        (0..m).filter(|&i| (v[i][0] - v[(i + 1) % m][0]).hypot(v[i][1] - v[(i + 1) % m][1]) > 1e-7).map(|i| v[i]).collect()
    };
    [clean(one), clean(two)].iter().filter(|v| v.len() > 2 && signed_area(v).abs() > 1e-9).flat_map(|v| convex_parts(v)).collect()
}

/// Spans inside a polygon along the line `x = at` (axis 0) or `y = at` (axis 1).
#[must_use]
pub fn chords(poly: &[P2], axis: usize, at: f64) -> Vec<(f64, f64)> {
    let mut v: Vec<f64> = Vec::new();
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a[axis] > at) != (b[axis] > at) {
            let t = (at - a[axis]) / (b[axis] - a[axis]);
            v.push(a[1 - axis] + (b[1 - axis] - a[1 - axis]) * t);
        }
    }
    v.sort_by(f64::total_cmp);
    v.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}

/// Joins spans that touch.
#[must_use]
pub fn merged(mut v: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for s in v {
        match out.last_mut() {
            Some(l) if s.0 <= l.1 + 1e-4 => l.1 = l.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

impl Face {
    /// Where a point of the face lies in the building.
    #[must_use]
    pub fn at(&self, u: f64, v: f64) -> [f64; 3] {
        let (sn, cs) = self.slope.sin_cos();
        let n = [-self.along[1], self.along[0]];
        [
            self.origin[0] + self.along[0] * u + n[0] * v * cs,
            self.origin[1] + self.along[1] * u + n[1] * v * cs,
            self.origin[2] + v * sn,
        ]
    }

    /// Turn about Z of the eave.
    #[must_use]
    pub fn yaw(&self) -> f64 {
        self.along[1].atan2(self.along[0])
    }

    /// Stretches of edge `k` that are left, in metres from `poly[k]`.
    #[must_use]
    pub fn rim(&self, k: usize) -> Vec<(f64, f64)> {
        let (a, b) = (self.poly[k], self.poly[(k + 1) % self.poly.len()]);
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        let d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
        let on = |p: P2| {
            let v = [p[0] - a[0], p[1] - a[1]];
            ((v[0] * d[1] - v[1] * d[0]).abs() < 1e-4).then_some(v[0] * d[0] + v[1] * d[1])
        };
        let mut v = Vec::new();
        for p in &self.pieces {
            for i in 0..p.len() {
                if let (Some(s), Some(t)) = (on(p[i]), on(p[(i + 1) % p.len()])) {
                    if t - s > 1e-3 {
                        v.push((s, t));
                    }
                }
            }
        }
        merged(v)
    }

    /// Spans of the face along U that stay inside from `v0` to `v1`.
    #[must_use]
    pub fn row(&self, v0: f64, v1: f64) -> Vec<(f64, f64)> {
        let e = 1e-6;
        let mut out = Vec::new();
        for p in &self.pieces {
            let (a, b) = (chords(p, 1, v0 + e), chords(p, 1, v1 - e));
            if let (Some(a), Some(b)) = (a.first(), b.first()) {
                let s = (a.0.max(b.0), a.1.min(b.1));
                if s.1 - s.0 > 0.01 {
                    out.push(s);
                }
            }
        }
        merged(out)
    }
}

/// How a side of the outline ends the roof.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Slope,
    Rake,
    Flush,
}

struct Edge {
    a: P2,
    d: P2,
    n: P2,
    len: f64,
    end: End,
}

/// Storeys whose walls stand higher than the plate of this roof.
fn taller<'a>(b: &'a Building, r: &Roof) -> impl Iterator<Item = &'a Storey> {
    let base = r.base;
    b.storeys.iter().filter(move |s| s.elevation + s.height > base + 0.6)
}

fn edges(b: &Building, r: &Roof) -> Vec<Edge> {
    let (lo, hi) = bounds(&r.outline);
    let ridge = usize::from(hi[0] - lo[0] < hi[1] - lo[1]);
    let n = r.outline.len();
    (0..n)
        .map(|i| {
            let (a, z) = (r.outline[i], r.outline[(i + 1) % n]);
            let len = (z[0] - a[0]).hypot(z[1] - a[1]);
            let d = [(z[0] - a[0]) / len, (z[1] - a[1]) / len];
            let n = [-d[1], d[0]];
            let hidden = |p: P2| {
                taller(b, r).any(|s| s.outlines.iter().any(|o| inside(o, p)))
                    || b.roofs.iter().any(|o| o.id != r.id && (o.base - r.base).abs() < 0.6 && inside(&o.outline, p))
            };
            let open = (0..20).any(|k| {
                let t = len * (f64::from(k) + 0.5) / 20.0;
                !hidden([a[0] + d[0] * t - n[0] * 0.12, a[1] + d[1] * t - n[1] * 0.12])
            });
            let end = if r.shape == RoofShape::Gable && d[ridge].abs() < 0.5 {
                if open { End::Rake } else { End::Flush }
            } else if open || r.shape == RoofShape::Gable {
                End::Slope
            } else {
                End::Flush
            };
            Edge { a, d, n, len, end }
        })
        .collect()
}

/// Roofs stop this far outside the middle of a wall.
const WALL: f64 = 0.095;

/// Faces and gable walls of a pitched roof.
#[must_use]
pub fn shape(b: &Building, r: &Roof) -> RoofShapeOf {
    let mut out = RoofShapeOf::default();
    if matches!(r.shape, RoofShape::Flat { .. }) || r.outline.len() < 3 {
        return out;
    }
    let es = edges(b, r);
    let slope = r.pitch.atan();
    let cs = slope.cos();
    let order = b.roofs.iter().position(|o| o.id == r.id).unwrap_or(0);
    for (i, e) in es.iter().enumerate() {
        if e.end == End::Rake {
            let mut poly = vec![[0.0, 0.0], [e.len, 0.0], [e.len, 100.0], [0.0, 100.0]];
            for o in es.iter().filter(|o| o.end == End::Slope) {
                let d0 = (e.a[0] - o.a[0]) * o.n[0] + (e.a[1] - o.a[1]) * o.n[1];
                let dt = e.d[0] * o.n[0] + e.d[1] * o.n[1];
                poly = clip(&poly, [d0 * r.pitch, dt * r.pitch, -1.0]);
            }
            if poly.len() > 2 {
                let z = [e.a[0] + e.d[0] * e.len, e.a[1] + e.d[1] * e.len];
                out.gables.push(GableWall { a: e.a, b: z, base: r.base, poly });
            }
        }
        if e.end != End::Slope {
            continue;
        }
        // distances to the other sides as cuts in (along the eave, level distance inward)
        let far = |a: P2, n: P2| -> Side {
            [
                (e.a[0] - a[0]) * n[0] + (e.a[1] - a[1]) * n[1],
                e.d[0] * n[0] + e.d[1] * n[1],
                e.n[0] * n[0] + e.n[1] * n[1],
            ]
        };
        let w = 200.0;
        let mut poly = vec![([-w, -r.eaves], Rim::Eave), ([w, -r.eaves], Rim::Flush), ([w, w], Rim::Flush), ([-w, w], Rim::Flush)];
        for (j, o) in es.iter().enumerate().filter(|(j, _)| *j != i) {
            let c = far(o.a, o.n);
            poly = match o.end {
                End::Slope => clip_tagged(&poly, [c[0], c[1], c[2] - 1.0], Rim::Hip(j)),
                End::Rake => clip_tagged(&poly, [c[0] + r.eaves * 0.8, c[1], c[2]], Rim::Rake),
                End::Flush => clip_tagged(&poly, c, Rim::Flush),
            };
        }
        if poly.len() < 3 {
            continue;
        }
        let flat: Vec<P2> = poly.iter().map(|p| p.0).collect();
        let mut pieces = vec![flat.clone()];
        for (k, o) in b.roofs.iter().enumerate() {
            if o.id == r.id || (o.base - r.base).abs() > 0.6 || matches!(o.shape, RoofShape::Flat { .. }) {
                continue;
            }
            // where slopes lie in one plane the roof named first is laid
            let tie = if k < order { 1e-3 } else { -1e-3 };
            let mut hole = Vec::new();
            for q in edges(b, o) {
                let c = far(q.a, q.n);
                let over = match q.end {
                    End::Slope => o.eaves,
                    End::Rake => o.eaves * 0.8,
                    End::Flush => 0.0,
                };
                hole.push([c[0] + over, c[1], c[2]]);
                if q.end == End::Slope {
                    hole.push([o.base - r.base + o.pitch * c[0] + tie, o.pitch * c[1], o.pitch * c[2] - r.pitch]);
                }
            }
            pieces = without(pieces, &hole);
        }
        for s in taller(b, r) {
            for part in s.outlines.iter().flat_map(|o| convex_parts(o)) {
                let hole: Vec<Side> = sides(&part, WALL)
                    .into_iter()
                    .map(|c| {
                        [
                            c[0] + c[1] * e.a[0] + c[2] * e.a[1],
                            c[1] * e.d[0] + c[2] * e.d[1],
                            c[1] * e.n[0] + c[2] * e.n[1],
                        ]
                    })
                    .collect();
                pieces = without(pieces, &hole);
            }
        }
        let up = |v: &[P2]| v.iter().map(|p| [p[0], p[1] / cs]).collect::<Vec<P2>>();
        out.faces.push(Face {
            side: i,
            origin: [e.a[0], e.a[1], r.base],
            along: e.d,
            slope,
            poly: up(&flat),
            rims: poly.iter().map(|p| p.1).collect(),
            pieces: pieces.iter().map(|p| up(p)).collect(),
        });
    }
    out
}

/// Height of the highest point of a roof above its plate.
#[must_use]
pub fn rise(b: &Building, r: &Roof) -> f64 {
    shape(b, r)
        .faces
        .iter()
        .flat_map(|f| f.poly.iter().map(|p| p[1] * f.slope.sin()).collect::<Vec<_>>())
        .fold(0.0, f64::max)
}

/// Old houses with hipped roofs take all their roofs from here.
#[must_use]
pub fn general(b: &Building) -> bool {
    b.roofs.iter().any(|r| r.shape == RoofShape::Hip)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(v: &[Vec<P2>]) -> f64 {
        v.iter().map(|p| signed_area(p)).sum()
    }

    #[test]
    fn an_l_shape_falls_into_convex_parts() {
        let l = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]];
        let v = convex_parts(&l);
        assert!((area(&v) - 6.0).abs() < 1e-9 && v.len() == 2, "{v:?}");
        let left = without(vec![rect(-1.0, -1.0, 5.0, 4.0)], &sides(&rect(0.0, 0.0, 2.0, 2.0), 0.0));
        assert!((area(&left) - 26.0).abs() < 1e-9);
    }

    #[test]
    fn a_hipped_roof_covers_its_outline_once() {
        let r = |id: u64, outline, shape| Roof { id: Id::of(&[id]), outline, base: 3.0, shape, pitch: 1.0, eaves: 0.4 };
        let mut b = Building { roofs: vec![r(1, rect(0.0, 0.0, 8.0, 10.0), RoofShape::Hip)], ..Default::default() };
        let plan = |b: &Building| -> f64 {
            b.roofs.iter().flat_map(|r| shape(b, r).faces).map(|f| area(&f.pieces) * f.slope.cos()).sum()
        };
        assert!((plan(&b) - 8.8 * 10.8).abs() < 1e-6);
        assert!((rise(&b, &b.roofs[0]) - 4.0).abs() < 1e-9);
        // a wing with a gable adds only what stands in front
        b.roofs.push(r(2, rect(4.0, -2.0, 8.0, 5.0), RoofShape::Gable));
        let wing = 2.0 * 4.8 + 0.8 * 0.4 * 4.8 - 0.4 * 4.8;
        assert!((plan(&b) - 8.8 * 10.8 - wing).abs() < 0.03, "{} {}", plan(&b) - 8.8 * 10.8, wing);
        assert_eq!(shape(&b, &b.roofs[1]).gables.len(), 1);
    }
}
