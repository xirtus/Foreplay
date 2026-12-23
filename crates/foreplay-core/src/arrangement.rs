//! Exact solid booleans by triangle arrangement (`foreplay-core::arrangement`).
//!
//! Licensed under `MPL-2.0`.
//!
//! 1. Input corners go to an integer grid 2^-32 of the largest coordinate. That is 256 times
//!    finer than `f32` there, so only values far smaller than the object move at all.
//! 2. A bounding box tree finds every pair of triangles that can touch, also inside one input.
//! 3. Crossings are kept as exact homogeneous integer points. Orientation tests run in `f64`
//!    with an error bound first and in wide integers when the bound cannot decide, which is the
//!    adaptive scheme of Shewchuk (1997) with integers as the exact stage.
//! 4. Each touched triangle is split by a constrained triangulation, so that both sides of
//!    every crossing get the same points and edges.
//! 5. Connected patches are classified by the winding number of every input in front of and
//!    behind them, after Zhou, Grinspun, Zorin and Jacobson (2016), with exact rays.
//! 6. Sub-triangles go back to source polygons, and points or edges where a solid only touches
//!    itself are split, so the result is a closed 2-manifold.
//!
//! Coordinates are rounded once, at the end.

use bevy_math::DVec3;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

const GRID_BITS: i32 = 32;
/// Bound on the error of the `f64` copy of a computed point, in grid units.
const APPROX_ERR: f64 = 1.0 / 262_144.0;
const NONE: u32 = u32::MAX;

/// One closed surface for [`Arrangement::new`].
#[derive(Clone, Debug, Default)]
pub struct SolidInput {
    pub positions: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Source polygon of each triangle. Triangles of one polygon must be neighbours in the list.
    pub polygons: Vec<u32>,
}

/// Why no exact result exists.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ArrangementError {
    #[error(
        "input {input} is not a closed solid: {count} open edges, first between points {first:?}; \
         fill its holes first, or use the BSP solver"
    )]
    OpenInput {
        input: usize,
        count: usize,
        /// Up to 64 open edges as pairs of input point numbers.
        first: Vec<[u32; 2]>,
    },
    #[error("input {input} has a corner that is not a finite number; clean the geometry first")]
    NotFinite { input: usize },
    #[error("input {input} has a triangle that names a missing point; clean the geometry first")]
    BadIndex { input: usize },
    #[error("internal error in the exact boolean ({0}); use the BSP solver and report the input")]
    Internal(&'static str),
}

/// One face of a [`SolidMesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct SolidFace {
    pub points: Vec<u32>,
    pub input: u32,
    /// Value of [`SolidInput::polygons`] of the source.
    pub polygon: u32,
    /// The face is turned over against its source.
    pub flipped: bool,
}

/// Closed manifold result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolidMesh {
    pub positions: Vec<DVec3>,
    pub faces: Vec<SolidFace>,
}

// ---------------------------------------------------------------------------------------------
// Fixed-size signed integers
// ---------------------------------------------------------------------------------------------

const LIMBS: usize = 12;

/// Signed 768-bit integer. The largest value that can occur here has 683 bits.
#[derive(Clone, Copy, Debug)]
struct Big {
    neg: bool,
    len: u8,
    limb: [u64; LIMBS],
}

impl Big {
    const ZERO: Self = Self {
        neg: false,
        len: 0,
        limb: [0; LIMBS],
    };

    fn new(v: i128) -> Self {
        let m = v.unsigned_abs();
        let mut b = Self::ZERO;
        b.limb[0] = m as u64;
        b.limb[1] = (m >> 64) as u64;
        b.neg = v < 0;
        b.trim(2);
        b
    }

    fn trim(&mut self, mut len: usize) {
        while len > 0 && self.limb[len - 1] == 0 {
            len -= 1;
        }
        self.len = len as u8;
        if len == 0 {
            self.neg = false;
        }
    }

    fn sign(&self) -> i32 {
        match (self.len, self.neg) {
            (0, _) => 0,
            (_, true) => -1,
            _ => 1,
        }
    }

    fn neg(mut self) -> Self {
        self.neg = self.len > 0 && !self.neg;
        self
    }

    fn mul(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let (n, m) = (self.len as usize, o.len as usize);
        for i in 0..n {
            let mut carry = 0u128;
            for j in 0..m {
                if i + j >= LIMBS {
                    break;
                }
                let t = u128::from(self.limb[i]) * u128::from(o.limb[j])
                    + u128::from(r.limb[i + j])
                    + carry;
                r.limb[i + j] = t as u64;
                carry = t >> 64;
            }
            if i + m < LIMBS {
                r.limb[i + m] = carry as u64;
            } else {
                debug_assert_eq!(carry, 0, "wide integer overflow");
            }
        }
        r.neg = self.neg != o.neg;
        r.trim((n + m).min(LIMBS));
        r
    }

    fn cmp_abs(&self, o: &Self) -> Ordering {
        self.len.cmp(&o.len).then_with(|| {
            (0..self.len as usize)
                .rev()
                .map(|i| self.limb[i].cmp(&o.limb[i]))
                .find(|c| c.is_ne())
                .unwrap_or(Ordering::Equal)
        })
    }

    fn add(&self, o: &Self) -> Self {
        let n = self.len.max(o.len) as usize;
        let mut r = Self::ZERO;
        if self.neg == o.neg {
            let mut carry = false;
            for i in 0..n {
                let (a, c0) = self.limb[i].overflowing_add(o.limb[i]);
                let (b, c1) = a.overflowing_add(u64::from(carry));
                r.limb[i] = b;
                carry = c0 | c1;
            }
            if n < LIMBS {
                r.limb[n] = u64::from(carry);
            }
            r.neg = self.neg;
            r.trim((n + 1).min(LIMBS));
            return r;
        }
        let (big, small) = match self.cmp_abs(o) {
            Ordering::Equal => return r,
            Ordering::Greater => (self, o),
            Ordering::Less => (o, self),
        };
        let mut borrow = false;
        for i in 0..n {
            let (a, c0) = big.limb[i].overflowing_sub(small.limb[i]);
            let (b, c1) = a.overflowing_sub(u64::from(borrow));
            r.limb[i] = b;
            borrow = c0 | c1;
        }
        r.neg = big.neg;
        r.trim(n);
        r
    }

    fn sub(&self, o: &Self) -> Self {
        self.add(&o.neg())
    }

    fn bits(&self) -> u32 {
        let n = u32::from(self.len);
        if n == 0 {
            0
        } else {
            n * 64 - self.limb[n as usize - 1].leading_zeros()
        }
    }

    fn shl(&self, by: u32) -> Self {
        if self.len == 0 {
            return *self;
        }
        let (words, bits) = ((by / 64) as usize, by % 64);
        let mut r = Self::ZERO;
        for i in 0..self.len as usize {
            if i + words < LIMBS {
                r.limb[i + words] |= self.limb[i] << bits;
            }
            if bits > 0 && i + words + 1 < LIMBS {
                r.limb[i + words + 1] |= self.limb[i] >> (64 - bits);
            }
        }
        r.neg = self.neg;
        r.trim(LIMBS);
        r
    }

    fn to_f64(self) -> f64 {
        const W: f64 = 18_446_744_073_709_551_616.0;
        let n = self.len as usize;
        let mut v = 0.0;
        for i in (n.saturating_sub(3)..n).rev() {
            v = v * W + self.limb[i] as f64;
        }
        v *= W.powi(n.saturating_sub(3) as i32);
        if self.neg { -v } else { v }
    }
}

// ---------------------------------------------------------------------------------------------
// Points and predicates
// ---------------------------------------------------------------------------------------------

type Grid = [i64; 3];

/// `x y z w` with `w > 0`.
type Hom = [Big; 4];

#[derive(Clone, Debug)]
enum Exact {
    Corner(Grid),
    Made(Box<Hom>),
}

#[derive(Clone, Debug)]
struct Pt {
    near: [f64; 3],
    err: f64,
    exact: Exact,
}

impl Pt {
    fn corner(g: Grid) -> Self {
        Self {
            near: g.map(|c| c as f64),
            err: 0.0,
            exact: Exact::Corner(g),
        }
    }

    fn made(mut h: Hom) -> Self {
        if h[3].neg {
            h = h.map(Big::neg);
        }
        let w = h[3].to_f64();
        Self {
            near: [0, 1, 2].map(|i| h[i].to_f64() / w),
            err: APPROX_ERR,
            exact: Exact::Made(Box::new(h)),
        }
    }

    fn hom(&self) -> Hom {
        match &self.exact {
            Exact::Corner(g) => [
                Big::new(g[0].into()),
                Big::new(g[1].into()),
                Big::new(g[2].into()),
                Big::new(1),
            ],
            Exact::Made(h) => **h,
        }
    }

    fn cmp_axis(&self, o: &Self, k: usize) -> Ordering {
        let d = self.near[k] - o.near[k];
        if d.abs() > self.err + o.err {
            return d.total_cmp(&0.0);
        }
        if let (Exact::Corner(a), Exact::Corner(b)) = (&self.exact, &o.exact) {
            return a[k].cmp(&b[k]);
        }
        let (a, b) = (self.hom(), o.hom());
        a[k].mul(&b[3]).sub(&b[k].mul(&a[3])).sign().cmp(&0)
    }

    /// Order by x, then y, then z. Along any line this is the order of the points on it.
    fn cmp_lex(&self, o: &Self) -> Ordering {
        self.cmp_axis(o, 0)
            .then_with(|| self.cmp_axis(o, 1))
            .then_with(|| self.cmp_axis(o, 2))
    }
}

#[derive(Clone, Copy, Debug)]
struct Plane {
    n: [i128; 3],
    d: i128,
    /// Projection in which the triangle turns to the left, and the dropped axis.
    u: usize,
    v: usize,
    k: usize,
}

impl Plane {
    fn new(p: [Grid; 3]) -> Option<Self> {
        let e = |i: usize, k: usize| i128::from(p[i][k]) - i128::from(p[0][k]);
        let n = [0, 1, 2].map(|k| {
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            e(1, a) * e(2, b) - e(1, b) * e(2, a)
        });
        let k = (0..3).max_by_key(|&k| n[k].abs())?;
        if n[k] == 0 {
            return None;
        }
        let (mut u, mut v) = ((k + 1) % 3, (k + 2) % 3);
        if n[k] < 0 {
            std::mem::swap(&mut u, &mut v);
        }
        let d = (0..3).map(|i| n[i] * i128::from(p[0][i])).sum();
        Some(Self { n, d, u, v, k })
    }

    fn side(&self, p: Grid) -> i128 {
        (0..3).map(|i| self.n[i] * i128::from(p[i])).sum::<i128>() - self.d
    }

    fn side_hom(&self, h: &Hom) -> i32 {
        let mut s = Big::new(-self.d).mul(&h[3]);
        for i in 0..3 {
            s = s.add(&Big::new(self.n[i]).mul(&h[i]));
        }
        s.sign()
    }

    fn unit(&self) -> DVec3 {
        DVec3::from_array(self.n.map(|c| c as f64)).normalize_or_zero()
    }
}

fn orient_grid(a: Grid, b: Grid, c: Grid, u: usize, v: usize) -> i128 {
    let d = |p: Grid, k: usize| i128::from(p[k]) - i128::from(a[k]);
    d(b, u) * d(c, v) - d(b, v) * d(c, u)
}

/// Sign of the turn a, b, c seen in the axes `u`, `v`.
fn orient(a: &Pt, b: &Pt, c: &Pt, u: usize, v: usize) -> i32 {
    let (bu, bv) = (b.near[u] - a.near[u], b.near[v] - a.near[v]);
    let (cu, cv) = (c.near[u] - a.near[u], c.near[v] - a.near[v]);
    let (l, r) = (bu * cv, bv * cu);
    let e = 2.0 * a.err.max(b.err).max(c.err);
    let sum = bu.abs() + bv.abs() + cu.abs() + cv.abs();
    // Error of the four differences, then of the two products and their difference.
    let bound = 1.01 * e * sum + 2.0 * e * e + 1.0e-15 * (l.abs() + r.abs() + e * sum);
    let det = l - r;
    if det.abs() > bound {
        return if det > 0.0 { 1 } else { -1 };
    }
    if let (Exact::Corner(a), Exact::Corner(b), Exact::Corner(c)) = (&a.exact, &b.exact, &c.exact) {
        return orient_grid(*a, *b, *c, u, v).signum() as i32;
    }
    let (a, b, c) = (a.hom(), b.hom(), c.hom());
    let minor = |i: usize, j: usize| b[i].mul(&c[j]).sub(&b[j].mul(&c[i]));
    a[u].mul(&minor(v, 3))
        .sub(&a[v].mul(&minor(u, 3)))
        .add(&a[3].mul(&minor(u, v)))
        .sign()
}

/// Point of the line p q where a value that is linear along it, `sp` at p and `sq` at q, is zero.
fn between(p: Grid, q: Grid, sp: i128, sq: i128) -> Pt {
    let (sp, sq) = (Big::new(sp), Big::new(sq));
    let c = |k: usize| {
        sp.mul(&Big::new(q[k].into()))
            .sub(&sq.mul(&Big::new(p[k].into())))
    };
    Pt::made([c(0), c(1), c(2), sp.sub(&sq)])
}

fn three_planes(a: &Plane, b: &Plane, c: &Plane) -> Option<Pt> {
    let cross = |p: &Plane, q: &Plane| {
        [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            Big::new(p.n[i])
                .mul(&Big::new(q.n[j]))
                .sub(&Big::new(p.n[j]).mul(&Big::new(q.n[i])))
        })
    };
    let (bc, ca, ab) = (cross(b, c), cross(c, a), cross(a, b));
    let mut w = Big::ZERO;
    for k in 0..3 {
        w = w.add(&Big::new(a.n[k]).mul(&bc[k]));
    }
    if w.sign() == 0 {
        return None;
    }
    let (da, db, dc) = (Big::new(a.d), Big::new(b.d), Big::new(c.d));
    let x = |k: usize| da.mul(&bc[k]).add(&db.mul(&ca[k])).add(&dc.mul(&ab[k]));
    Some(Pt::made([x(0), x(1), x(2), w]))
}

/// All points, each stored once.
#[derive(Debug, Default)]
struct Pool {
    pts: Vec<Pt>,
    cells: HashMap<[i64; 3], Vec<u32>>,
}

impl Pool {
    fn add(&mut self, p: Pt) -> u32 {
        // Corners are whole numbers; the half shift keeps them away from cell borders.
        let cell = |d: f64| p.near.map(|c| (c + 0.5 + d).floor() as i64);
        let (lo, hi) = (cell(-2.0 * APPROX_ERR), cell(2.0 * APPROX_ERR));
        for m in 0..8usize {
            if (0..3).any(|k| m >> k & 1 == 1 && lo[k] == hi[k]) {
                continue;
            }
            let key = [0, 1, 2].map(|k| if m >> k & 1 == 1 { hi[k] } else { lo[k] });
            for &i in self.cells.get(&key).into_iter().flatten() {
                if self.pts[i as usize].cmp_lex(&p).is_eq() {
                    return i;
                }
            }
        }
        let id = self.pts.len() as u32;
        self.cells.entry(cell(0.0)).or_default().push(id);
        self.pts.push(p);
        id
    }
}

// ---------------------------------------------------------------------------------------------
// Bounding box tree
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Aabb {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Aabb {
    fn hits(&self, o: &Self) -> bool {
        (0..3).all(|k| self.lo[k] <= o.hi[k] && o.lo[k] <= self.hi[k])
    }

    fn join(&self, o: &Self) -> Self {
        Self {
            lo: [0, 1, 2].map(|k| self.lo[k].min(o.lo[k])),
            hi: [0, 1, 2].map(|k| self.hi[k].max(o.hi[k])),
        }
    }
}

struct Bvh {
    /// Box, first item or left child, item count or 0. The right child follows the left one.
    nodes: Vec<(Aabb, u32, u32)>,
    items: Vec<u32>,
}

impl Bvh {
    fn new(boxes: &[Aabb]) -> Self {
        let mut t = Self {
            nodes: Vec::new(),
            items: (0..boxes.len() as u32).collect(),
        };
        if boxes.is_empty() {
            return t;
        }
        t.nodes.push((boxes[0], 0, 0));
        let mut stack = vec![(0usize, 0usize, boxes.len())];
        while let Some((node, from, to)) = stack.pop() {
            let whole = t.items[from..to]
                .iter()
                .map(|&i| boxes[i as usize])
                .reduce(|a, b| a.join(&b))
                .unwrap_or(boxes[0]);
            if to - from <= 4 {
                t.nodes[node] = (whole, from as u32, (to - from) as u32);
                continue;
            }
            let k = (0..3)
                .max_by(|&a, &b| {
                    (whole.hi[a] - whole.lo[a]).total_cmp(&(whole.hi[b] - whole.lo[b]))
                })
                .unwrap_or(0);
            let mid = (to - from) / 2;
            t.items[from..to].select_nth_unstable_by(mid, |&a, &b| {
                let c = |i: u32| boxes[i as usize].lo[k] + boxes[i as usize].hi[k];
                c(a).total_cmp(&c(b)).then(a.cmp(&b))
            });
            let left = t.nodes.len();
            t.nodes[node] = (whole, left as u32, 0);
            t.nodes.extend([(whole, 0, 0); 2]);
            stack.push((left, from, from + mid));
            stack.push((left + 1, from + mid, to));
        }
        t
    }

    fn query(&self, q: &Aabb, stack: &mut Vec<u32>, mut hit: impl FnMut(u32)) {
        stack.clear();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(i) = stack.pop() {
            let (b, first, count) = &self.nodes[i as usize];
            if !b.hits(q) {
                continue;
            }
            if *count == 0 {
                stack.extend([*first, *first + 1]);
            } else {
                for &t in &self.items[*first as usize..(*first + *count) as usize] {
                    hit(t);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Triangle against triangle
// ---------------------------------------------------------------------------------------------

/// The line a cut lies on, for making crossings from input values only.
#[derive(Clone, Copy, Debug)]
enum Line {
    Plane(u32),
    Edge(Grid, Grid),
}

#[derive(Clone, Copy, Debug)]
struct Cut<P> {
    a: P,
    b: P,
    line: Line,
}

#[derive(Debug)]
struct Tri {
    ids: [u32; 3],
    g: [Grid; 3],
    plane: Plane,
    input: u32,
    polygon: u32,
}

/// Where the outline of `t` meets the plane for which its corners have the values `s`.
fn outline_on_plane(t: &Tri, s: [i128; 3]) -> Option<(Pt, Pt)> {
    let mut found: Vec<Pt> = Vec::with_capacity(2);
    for i in 0..3 {
        let j = (i + 1) % 3;
        if s[i] == 0 {
            found.push(Pt::corner(t.g[i]));
        }
        if s[i].signum() * s[j].signum() < 0 {
            found.push(between(t.g[i], t.g[j], s[i], s[j]));
        }
    }
    let b = found.pop()?;
    let a = found.pop().unwrap_or_else(|| b.clone());
    Some(if a.cmp_lex(&b).is_gt() {
        (b, a)
    } else {
        (a, b)
    })
}

/// The part of the edge p q that lies in the coplanar triangle `t`.
fn clip_to_triangle(p: Grid, q: Grid, t: &Tri) -> Option<Cut<Pt>> {
    let (u, v) = (t.plane.u, t.plane.v);
    let o = |a, b, c| orient_grid(a, b, c, u, v).signum();
    let mut on: Vec<Pt> = Vec::new();
    for x in [p, q] {
        if (0..3).all(|i| o(t.g[i], t.g[(i + 1) % 3], x) >= 0) {
            on.push(Pt::corner(x));
        }
    }
    for i in 0..3 {
        let (a, b) = (t.g[i], t.g[(i + 1) % 3]);
        let (sa, sb) = (o(p, q, a), o(p, q, b));
        if sa == 0 && within(p, q, a) {
            on.push(Pt::corner(a));
        }
        let (sp, sq) = (orient_grid(a, b, p, u, v), orient_grid(a, b, q, u, v));
        if sa * sb < 0 && sp.signum() * sq.signum() < 0 {
            on.push(between(p, q, sp, sq));
        }
    }
    let a = on.iter().min_by(|a, b| a.cmp_lex(b))?.clone();
    let b = on.iter().max_by(|a, b| a.cmp_lex(b))?.clone();
    Some(Cut {
        a,
        b,
        line: Line::Edge(p, q),
    })
}

/// `x`, known to be on the line p q, lies between p and q.
fn within(p: Grid, q: Grid, x: Grid) -> bool {
    p.min(q) <= x && x <= p.max(q)
}

/// Cuts that `s` and `t` make in each other: pairs of a triangle (0 or 1) and a cut in it.
fn cross_triangles(tris: &[Tri], si: u32, ti: u32, out: &mut Vec<(u32, Cut<Pt>)>) {
    let (s, t) = (&tris[si as usize], &tris[ti as usize]);
    let shared = s.ids.iter().filter(|i| t.ids.contains(i)).count();
    let ts = t.g.map(|p| s.plane.side(p));
    let one_side = |v: [i128; 3]| v.iter().all(|&c| c > 0) || v.iter().all(|&c| c < 0);
    if one_side(ts) {
        return;
    }
    if ts == [0; 3] {
        if shared == 2 {
            let far = |a: &Tri, b: &Tri| (0..3).find(|&i| !b.ids.contains(&a.ids[i]));
            if let (Some(i), Some(j)) = (far(s, t), far(t, s)) {
                let (a, b) = (s.g[(i + 1) % 3], s.g[(i + 2) % 3]);
                if orient_grid(a, b, t.g[j], s.plane.u, s.plane.v) < 0 {
                    return;
                }
            }
        }
        for i in 0..3 {
            let j = (i + 1) % 3;
            out.extend(clip_to_triangle(t.g[i], t.g[j], s).map(|c| (si, c)));
            out.extend(clip_to_triangle(s.g[i], s.g[j], t).map(|c| (ti, c)));
        }
        return;
    }
    if shared == 2 {
        return;
    }
    let ss = s.g.map(|p| t.plane.side(p));
    if one_side(ss) {
        return;
    }
    if shared == 1 {
        // Neighbours round a corner that only meet there.
        let only_corner = |a: &Tri, b: &Tri, v: [i128; 3]| {
            let rest: Vec<i128> = (0..3)
                .filter(|&i| !b.ids.contains(&a.ids[i]))
                .map(|i| v[i].signum())
                .collect();
            rest.len() == 2 && rest[0] * rest[1] > 0
        };
        if only_corner(t, s, ts) || only_corner(s, t, ss) {
            return;
        }
    }
    let (Some((a0, a1)), Some((b0, b1))) = (outline_on_plane(s, ss), outline_on_plane(t, ts))
    else {
        return;
    };
    let a = if a0.cmp_lex(&b0).is_ge() { a0 } else { b0 };
    let b = if a1.cmp_lex(&b1).is_le() { a1 } else { b1 };
    if a.cmp_lex(&b).is_gt() {
        return;
    }
    let cut = |other| Cut {
        a: a.clone(),
        b: b.clone(),
        line: Line::Plane(other),
    };
    out.push((si, cut(ti)));
    out.push((ti, cut(si)));
}

// ---------------------------------------------------------------------------------------------
// Constrained triangulation of one face
// ---------------------------------------------------------------------------------------------

struct Mesher<'a> {
    pts: &'a [Pt],
    u: usize,
    v: usize,
    /// Pool number of each local point; the first three are the corners.
    ids: Vec<u32>,
    tris: Vec<[u32; 3]>,
    /// Neighbour across the edge opposite to each corner.
    adj: Vec<[u32; 3]>,
    /// One triangle at each point.
    at: Vec<u32>,
    last: u32,
}

impl Mesher<'_> {
    fn p(&self, i: u32) -> &Pt {
        &self.pts[self.ids[i as usize] as usize]
    }

    fn turn(&self, a: u32, b: u32, c: u32) -> i32 {
        orient(self.p(a), self.p(b), self.p(c), self.u, self.v)
    }

    fn set(&mut self, t: u32, v: [u32; 3], n: [u32; 3]) {
        self.tris[t as usize] = v;
        self.adj[t as usize] = n;
        for i in v {
            self.at[i as usize] = t;
        }
    }

    fn relink(&mut self, t: u32, old: u32, new: u32) {
        if t != NONE {
            for n in &mut self.adj[t as usize] {
                if *n == old {
                    *n = new;
                    return;
                }
            }
        }
    }

    fn push(&mut self) -> u32 {
        self.tris.push([0; 3]);
        self.adj.push([NONE; 3]);
        self.tris.len() as u32 - 1
    }

    /// Triangle that holds `p` and the edge it is on, if any.
    fn locate(&self, p: u32) -> Option<(u32, Option<usize>)> {
        let look = |t: u32| {
            let v = self.tris[t as usize];
            let mut on = None;
            for i in 0..3 {
                match self.turn(v[(i + 1) % 3], v[(i + 2) % 3], p) {
                    -1 => return Err(i),
                    0 => on = Some(i),
                    _ => {}
                }
            }
            Ok(on)
        };
        let mut t = self.last;
        for _ in 0..4 * self.tris.len() + 8 {
            match look(t) {
                Ok(on) => return Some((t, on)),
                Err(i) => t = self.adj[t as usize][i],
            }
            if t == NONE {
                break;
            }
        }
        (0..self.tris.len() as u32).find_map(|t| look(t).ok().map(|on| (t, on)))
    }

    fn insert(&mut self, p: u32) -> bool {
        let Some((t, on)) = self.locate(p) else {
            return false;
        };
        let mut edges = Vec::with_capacity(4);
        if let Some(i) = on {
            let v = self.tris[t as usize];
            let n = self.adj[t as usize];
            let (a, b, c) = (v[i], v[(i + 1) % 3], v[(i + 2) % 3]);
            let (nb, nc, o) = (n[(i + 1) % 3], n[(i + 2) % 3], n[i]);
            let t2 = self.push();
            // a b p and a p c
            if o == NONE {
                self.set(t, [a, b, p], [NONE, t2, nc]);
                self.set(t2, [a, p, c], [NONE, nb, t]);
            } else {
                let ov = self.tris[o as usize];
                let on = self.adj[o as usize];
                let Some(j) = (0..3).find(|&j| ov[j] != b && ov[j] != c) else {
                    return false;
                };
                let d = ov[j]; // o is d c b
                let (o_c, o_b) = (on[(j + 1) % 3], on[(j + 2) % 3]); // opposite c, opposite b
                let o2 = self.push();
                self.set(t, [a, b, p], [o, t2, nc]);
                self.set(t2, [a, p, c], [o2, nb, t]);
                self.set(o, [d, p, b], [t, o_c, o2]);
                self.set(o2, [d, c, p], [t2, o, o_b]);
                self.relink(o_b, o, o2);
                edges.extend([o, o2]);
            }
            self.relink(nb, t, t2);
            edges.extend([t, t2]);
        } else {
            let [a, b, c] = self.tris[t as usize];
            let [na, nb, nc] = self.adj[t as usize];
            let (t2, t3) = (self.push(), self.push());
            self.set(t, [p, a, b], [nc, t2, t3]);
            self.set(t2, [p, b, c], [na, t3, t]);
            self.set(t3, [p, c, a], [nb, t, t2]);
            self.relink(na, t, t2);
            self.relink(nb, t, t3);
            edges.extend([t, t2, t3]);
        }
        self.last = t;
        while let Some(t) = edges.pop() {
            let Some(i) = self.tris[t as usize].iter().position(|&x| x == p) else {
                continue;
            };
            let o = self.adj[t as usize][i];
            if o == NONE || !self.want_flip(t, i) {
                continue;
            }
            if self.flip(t, i) {
                edges.extend([t, o]);
            }
        }
        true
    }

    /// In-circle test in `f64`. It only picks the nicer diagonal, so it need not be exact.
    fn want_flip(&self, t: u32, i: usize) -> bool {
        let v = self.tris[t as usize];
        let o = self.adj[t as usize][i];
        let Some(d) = self.tris[o as usize].iter().find(|x| !v.contains(x)) else {
            return false;
        };
        let q = self.p(*d).near;
        let r = v.map(|x| {
            let p = self.p(x).near;
            [p[self.u] - q[self.u], p[self.v] - q[self.v]]
        });
        let l = r.map(|r| r[0] * r[0] + r[1] * r[1]);
        let c = |a: usize, b: usize| r[a][0] * r[b][1] - r[a][1] * r[b][0];
        let det = l[0] * c(1, 2) + l[1] * c(2, 0) + l[2] * c(0, 1);
        det > 1e-10 * l[0].max(l[1]).max(l[2]).powi(2)
    }

    /// Swaps the diagonal opposite corner `i` of `t`, if the two triangles form a convex quad.
    fn flip(&mut self, t: u32, i: usize) -> bool {
        let v = self.tris[t as usize];
        let n = self.adj[t as usize];
        let (a, b, c) = (v[i], v[(i + 1) % 3], v[(i + 2) % 3]);
        let o = n[i];
        let ov = self.tris[o as usize];
        let on = self.adj[o as usize];
        let Some(j) = (0..3).find(|&j| ov[j] != b && ov[j] != c) else {
            return false;
        };
        let d = ov[j];
        if self.turn(a, b, d) <= 0 || self.turn(a, d, c) <= 0 {
            return false;
        }
        let (nb, nc) = (n[(i + 1) % 3], n[(i + 2) % 3]);
        let (o_c, o_b) = (on[(j + 1) % 3], on[(j + 2) % 3]);
        self.set(t, [a, b, d], [o_c, o, nc]);
        self.set(o, [a, d, c], [o_b, nb, t]);
        self.relink(o_c, o, t);
        self.relink(nb, t, o);
        true
    }

    /// Calls `f` with every triangle at `a` and the place of `a` in it until it answers.
    fn around<T>(&self, a: u32, mut f: impl FnMut(u32, usize) -> Option<T>) -> Option<T> {
        let start = self.at[a as usize];
        for back in [false, true] {
            let mut t = start;
            loop {
                let i = self.tris[t as usize].iter().position(|&x| x == a)?;
                if !(back && t == start)
                    && let Some(r) = f(t, i)
                {
                    return Some(r);
                }
                t = self.adj[t as usize][(i + if back { 2 } else { 1 }) % 3];
                if t == NONE {
                    break;
                }
                if t == start {
                    return None;
                }
            }
        }
        None
    }

    /// Triangle with the edge a b, and the corner opposite to that edge.
    fn edge(&self, a: u32, b: u32) -> Option<(u32, usize)> {
        self.around(a, |t, i| {
            let v = self.tris[t as usize];
            (1..3)
                .find(|k| v[(i + k) % 3] == b)
                .map(|k| (t, (i + 3 - k) % 3))
        })
    }

    /// Makes a b an edge by swapping diagonals (Sloan 1993).
    fn constrain(&mut self, a: u32, b: u32) -> bool {
        if self.edge(a, b).is_some() {
            return true;
        }
        let first = self.around(a, |t, i| {
            let v = self.tris[t as usize];
            let (p, q) = (v[(i + 1) % 3], v[(i + 2) % 3]);
            (self.turn(a, b, p) < 0 && self.turn(a, b, q) > 0).then_some((t, i))
        });
        let Some((mut t, mut i)) = first else {
            return false;
        };
        let mut queue = std::collections::VecDeque::new();
        loop {
            let v = self.tris[t as usize];
            queue.push_back((v[(i + 1) % 3], v[(i + 2) % 3]));
            let o = self.adj[t as usize][i];
            if o == NONE {
                return false;
            }
            let ov = self.tris[o as usize];
            let Some(j) = (0..3).find(|&j| !v.contains(&ov[j])) else {
                return false;
            };
            if ov[j] == b {
                break;
            }
            let s = self.turn(a, b, ov[j]);
            if s == 0 {
                return false;
            }
            // Leave through the edge that joins the new point to the corner on its other side.
            let next = |k: usize| {
                let (p, q) = (ov[(k + 1) % 3], ov[(k + 2) % 3]);
                k != j && self.turn(a, b, p) < 0 && self.turn(a, b, q) > 0
            };
            let Some(k) = (0..3).find(|&k| next(k)) else {
                return false;
            };
            (t, i) = (o, k);
            if queue.len() > 2 * self.tris.len() {
                return false;
            }
        }
        let mut left = 64 + queue.len() * queue.len() * 4;
        while let Some((p, q)) = queue.pop_front() {
            left -= 1;
            if left == 0 {
                return false;
            }
            let Some((t, i)) = self.edge(p, q) else {
                return false;
            };
            let o = self.adj[t as usize][i];
            if !self.flip(t, i) {
                queue.push_back((p, q));
                continue;
            }
            // The new diagonal joins corner 0 of both triangles to corner 2 of the first.
            let (c, d) = (self.tris[t as usize][0], self.tris[t as usize][2]);
            debug_assert_eq!(self.tris[o as usize][0], c);
            let ends = [c, d];
            if !ends.contains(&a)
                && !ends.contains(&b)
                && self.turn(a, b, c) * self.turn(a, b, d) < 0
            {
                queue.push_back((c, d));
            }
        }
        true
    }
}

/// Splits one triangle along its cuts. Returns the pieces and the cut edges in it.
type Pieces = (Vec<[u32; 3]>, Vec<[u32; 2]>);

fn split_triangle(t: &Tri, pts: &[Pt], points: &[u32], edges: &[[u32; 2]]) -> Option<Pieces> {
    let mut ids = t.ids.to_vec();
    let mut local: HashMap<u32, u32> = (0..3).map(|i| (t.ids[i], i as u32)).collect();
    for &p in points {
        local.entry(p).or_insert_with(|| {
            ids.push(p);
            ids.len() as u32 - 1
        });
    }
    let n = ids.len();
    let mut m = Mesher {
        pts,
        u: t.plane.u,
        v: t.plane.v,
        ids,
        tris: vec![[0, 1, 2]],
        adj: vec![[NONE; 3]],
        at: vec![0; n],
        last: 0,
    };
    for p in 3..n as u32 {
        if !m.insert(p) {
            return None;
        }
    }
    for [a, b] in edges {
        if !m.constrain(*local.get(a)?, *local.get(b)?) {
            return None;
        }
    }
    let tris = m.tris.iter().map(|v| v.map(|i| m.ids[i as usize]));
    Some((tris.collect(), edges.to_vec()))
}

/// Points of a triangle and its cut pieces, before the crossings between cuts are known.
type Local = (Vec<Cut<u32>>, Vec<u32>);

/// Crossings of the cuts of one triangle: (cut, cut, new point) and (cut, point on it).
#[derive(Default)]
struct Crossings {
    made: Vec<(u32, u32, Pt)>,
    on: Vec<(u32, u32)>,
}

fn cross_cuts(ti: usize, tris: &[Tri], pts: &[Pt], (cuts, loose): &Local) -> Option<Crossings> {
    let (u, v) = (tris[ti].plane.u, tris[ti].plane.v);
    let mut out = Crossings::default();
    // Loose points take part as cuts of length zero.
    let ends: Vec<[u32; 2]> = cuts
        .iter()
        .map(|c| [c.a, c.b])
        .chain(loose.iter().map(|&p| [p, p]))
        .collect();
    let span = |i: usize, k: usize| {
        let [a, b] = ends[i].map(|p| pts[p as usize].near[k]);
        (a.min(b) - 1e-3, a.max(b) + 1e-3)
    };
    let mut order: Vec<(f64, f64, f64, f64, u32)> = (0..ends.len())
        .map(|i| {
            let ((a, b), (c, d)) = (span(i, u), span(i, v));
            (a, b, c, d, i as u32)
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.4.cmp(&b.4)));
    let p = |i: u32| &pts[i as usize];
    let turn = |a: u32, b: u32, c: u32| orient(p(a), p(b), p(c), u, v);
    let inside =
        |[a, b]: [u32; 2], x: u32| p(a).cmp_lex(p(x)) != p(b).cmp_lex(p(x)) && x != a && x != b;
    let mut active: Vec<usize> = Vec::new();
    for now in 0..order.len() {
        let (lo, _, c, d, j) = order[now];
        active.retain(|&i| order[i].1 >= lo);
        for &i in &active {
            let (.., c2, d2, i) = order[i];
            if c > d2 || c2 > d {
                continue;
            }
            let (s, t) = (ends[i as usize], ends[j as usize]);
            let same = s.contains(&t[0]) || s.contains(&t[1]);
            let (point_s, point_t) = (s[0] == s[1], t[0] == t[1]);
            let mut signs = [1i32; 4];
            if !point_s {
                for k in 0..2 {
                    signs[k] = if s.contains(&t[k]) {
                        0
                    } else {
                        turn(s[0], s[1], t[k])
                    };
                    if signs[k] == 0 && inside(s, t[k]) {
                        out.on.push((i, t[k]));
                    }
                }
            }
            if !point_t && !(same && signs[0] != signs[1]) {
                for k in 0..2 {
                    signs[k + 2] = if t.contains(&s[k]) {
                        0
                    } else {
                        turn(t[0], t[1], s[k])
                    };
                    if signs[k + 2] == 0 && inside(t, s[k]) {
                        out.on.push((j, s[k]));
                    }
                }
            }
            if same || point_s || point_t || signs[0] * signs[1] >= 0 || signs[2] * signs[3] >= 0 {
                continue;
            }
            let plane = |i: u32| &tris[i as usize].plane;
            let made = match (cuts[i as usize].line, cuts[j as usize].line) {
                (Line::Plane(a), Line::Plane(b)) => {
                    three_planes(&tris[ti].plane, plane(a), plane(b))?
                }
                (Line::Plane(a), Line::Edge(q, r)) | (Line::Edge(q, r), Line::Plane(a)) => {
                    between(q, r, plane(a).side(q), plane(a).side(r))
                }
                (Line::Edge(a, b), Line::Edge(q, r)) => {
                    between(q, r, orient_grid(a, b, q, u, v), orient_grid(a, b, r, u, v))
                }
            };
            out.made.push((i, j, made));
        }
        active.push(now);
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------
// Arrangement
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
struct Piece {
    v: [u32; 3],
    tri: u32,
    patch: u32,
}

/// Which inputs hold the space on both sides of a patch.
#[derive(Debug)]
struct Sides {
    front: Vec<bool>,
    back: Vec<bool>,
    /// The patch is the first of the coplanar ones that cover the same place.
    owner: bool,
}

/// All input surfaces cut along each other. One arrangement answers any number of booleans.
#[derive(Debug)]
pub struct Arrangement {
    pool: Pool,
    tris: Vec<Tri>,
    pieces: Vec<Piece>,
    sides: Vec<Sides>,
    unit: f64,
    /// Input corner of each of the first points.
    corners: Vec<DVec3>,
}

/// Corners, source triangle, and if the face is turned over.
type Kept = ([u32; 3], u32, bool);
type Outline = (Vec<u32>, u32, bool);

/// Says if the caller can use a merged polygon with these corners and this normal.
pub type PolygonTest<'a> = dyn Fn(&[DVec3], DVec3) -> bool + Sync + 'a;

/// Longest outline that merging makes. Source polygons that were not cut keep any length.
const MAX_CORNERS: usize = 64;

/// Result of [`Arrangement::shatter`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shattered {
    pub parts: Vec<SolidMesh>,
    pub contacts: Vec<Contact>,
}

/// Two parts that share a wall, and the area of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Contact {
    pub parts: [u32; 2],
    pub area: f64,
}

struct Shell {
    pieces: Vec<(u32, bool)>,
    volume: f64,
    lo: DVec3,
    hi: DVec3,
}

impl Default for Shell {
    fn default() -> Self {
        Self {
            pieces: Vec::new(),
            volume: 0.0,
            lo: DVec3::INFINITY,
            hi: DVec3::NEG_INFINITY,
        }
    }
}

fn turned(v: [u32; 3], flip: bool) -> [u32; 3] {
    if flip { [v[0], v[2], v[1]] } else { v }
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

fn unite(parent: &mut [u32], a: u32, b: u32) {
    let (a, b) = (find(parent, a), find(parent, b));
    parent[a.max(b) as usize] = a.min(b);
}

fn edge_key(a: u32, b: u32) -> u64 {
    u64::from(a.min(b)) << 32 | u64::from(a.max(b))
}

/// Edges whose number of faces is odd, and if any edge is used unevenly in its two directions.
fn check_closed(tris: &[[u32; 3]]) -> (Vec<u64>, bool) {
    let mut uses: Vec<(u64, i32)> = tris
        .iter()
        .flat_map(|t| (0..3).map(|i| (t[i], t[(i + 1) % 3])))
        .filter(|(a, b)| a != b)
        .map(|(a, b)| (edge_key(a, b), if a < b { 1 } else { -1 }))
        .collect();
    uses.par_sort_unstable();
    let mut open = Vec::new();
    let mut uneven = false;
    for run in uses.chunk_by(|a, b| a.0 == b.0) {
        if run.len() % 2 == 1 {
            open.push(run[0].0);
        }
        uneven |= run.iter().map(|r| r.1).sum::<i32>() != 0;
    }
    (open, uneven)
}

impl Arrangement {
    /// Cuts all surfaces along each other and finds what is inside what.
    ///
    /// Overlapping shells inside one input count as one solid, and an input that is inside out
    /// is read as if it were not. An open input is an error.
    pub fn new(inputs: &[SolidInput]) -> Result<Self, ArrangementError> {
        let mut top = 0.0f64;
        for (i, s) in inputs.iter().enumerate() {
            let n = s.positions.len() as u32;
            if s.triangles.iter().flatten().any(|&v| v >= n) {
                return Err(ArrangementError::BadIndex { input: i });
            }
            for &v in s.triangles.iter().flatten() {
                let p = s.positions[v as usize];
                if !p.is_finite() {
                    return Err(ArrangementError::NotFinite { input: i });
                }
                top = top.max(p.abs().max_element());
            }
        }
        // Power of two, so that scaling is exact.
        let exponent = if top > 0.0 {
            top.log2().ceil() as i32
        } else {
            0
        };
        let unit = 2.0f64.powi(exponent.clamp(-900, 900) - GRID_BITS);

        let mut pool = Pool::default();
        let mut corners = Vec::new();
        let mut tris: Vec<Tri> = Vec::new();
        let mut parity = vec![false; inputs.len()];
        for (input, s) in inputs.iter().enumerate() {
            let mut weld = vec![NONE; s.positions.len()];
            let mut name: HashMap<u32, u32> = HashMap::new();
            for &v in s.triangles.iter().flatten() {
                if weld[v as usize] == NONE {
                    let p = s.positions[v as usize];
                    let id = pool.add(Pt::corner((p / unit).to_array().map(|c| c.round() as i64)));
                    if id as usize == corners.len() {
                        corners.push(p);
                    }
                    weld[v as usize] = id;
                    name.entry(id).or_insert(v);
                }
            }
            let welded = |weld: &[u32]| -> Vec<[u32; 3]> {
                s.triangles
                    .iter()
                    .map(|t| t.map(|v| weld[v as usize]))
                    .collect()
            };
            let mut list = welded(&weld);
            let (mut open, mut uneven) = check_closed(&list);
            if !open.is_empty() {
                // Seams that nearly meet: join the points of open edges within 1e-6 of the size.
                let ends: Vec<u32> = open
                    .iter()
                    .flat_map(|e| [(e >> 32) as u32, *e as u32])
                    .collect();
                close_seams(&ends, &pool.pts, &mut weld);
                list = welded(&weld);
                (open, uneven) = check_closed(&list);
            }
            if !open.is_empty() {
                let named = |id: u32| name.get(&id).copied().unwrap_or(id);
                return Err(ArrangementError::OpenInput {
                    input,
                    count: open.len(),
                    first: open
                        .iter()
                        .take(64)
                        .map(|&e| [named((e >> 32) as u32), named(e as u32)])
                        .collect(),
                });
            }
            parity[input] = uneven;
            for (i, ids) in list.into_iter().enumerate() {
                let g = ids.map(|v| match pool.pts[v as usize].exact {
                    Exact::Corner(g) => g,
                    Exact::Made(_) => [0; 3],
                });
                // Flat triangles bound nothing; the triangles round them meet exactly.
                if let Some(plane) = Plane::new(g) {
                    let polygon = s.polygons.get(i).copied().unwrap_or(i as u32);
                    let input = input as u32;
                    tris.push(Tri {
                        ids,
                        g,
                        plane,
                        input,
                        polygon,
                    });
                }
            }
        }

        // ---- pairs ----
        let boxes: Vec<Aabb> = tris
            .iter()
            .map(|t| Aabb {
                lo: [0, 1, 2].map(|k| t.g.iter().map(|g| g[k]).min().unwrap_or(0) as f64),
                hi: [0, 1, 2].map(|k| t.g.iter().map(|g| g[k]).max().unwrap_or(0) as f64),
            })
            .collect();
        let bvh = Bvh::new(&boxes);
        let found: Vec<Vec<(u32, Cut<Pt>)>> = (0..tris.len() as u32)
            .into_par_iter()
            .with_min_len(256)
            .map_init(
                || (Vec::new(), Vec::new()),
                |(stack, near), i| {
                    near.clear();
                    bvh.query(&boxes[i as usize], stack, |j| {
                        if j > i && boxes[i as usize].hits(&boxes[j as usize]) {
                            near.push(j);
                        }
                    });
                    near.sort_unstable();
                    let mut out = Vec::new();
                    for &j in near.iter() {
                        cross_triangles(&tris, i, j, &mut out);
                    }
                    out
                },
            )
            .collect();
        let mut local: HashMap<u32, Local> = HashMap::new();
        for (t, cut) in found.into_iter().flatten() {
            let ids = tris[t as usize].ids;
            let (a, b) = (pool.add(cut.a), pool.add(cut.b));
            if ids.contains(&a) && ids.contains(&b) {
                continue;
            }
            let (cuts, loose) = local.entry(t).or_default();
            if a == b {
                loose.push(a);
            } else {
                let line = cut.line;
                cuts.push(Cut { a, b, line });
            }
        }

        // ---- crossings inside each triangle ----
        let mut touched: Vec<(u32, Local)> = local.into_iter().collect();
        touched.sort_unstable_by_key(|t| t.0);
        for (t, (cuts, loose)) in &mut touched {
            let t = &tris[*t as usize];
            loose.sort_unstable();
            loose.dedup();
            let mut seen = HashSet::new();
            for i in 0..3 {
                let j = (i + 1) % 3;
                let line = Line::Edge(t.g[i], t.g[j]);
                cuts.push(Cut {
                    a: t.ids[i],
                    b: t.ids[j],
                    line,
                });
            }
            cuts.retain(|c| seen.insert(edge_key(c.a, c.b)));
        }
        let crossed: Option<Vec<Crossings>> = touched
            .par_iter()
            .map(|(t, l)| cross_cuts(*t as usize, &tris, &pool.pts, l))
            .collect();
        let crossed = crossed.ok_or(ArrangementError::Internal("parallel cuts that cross"))?;
        let mut jobs: Vec<(u32, Vec<u32>, Vec<Vec<u32>>)> = Vec::with_capacity(touched.len());
        for ((t, (cuts, loose)), x) in touched.into_iter().zip(crossed) {
            let mut on: Vec<Vec<u32>> = cuts.iter().map(|c| vec![c.a, c.b]).collect();
            for (c, p) in x.on {
                on[c as usize].push(p);
            }
            for (c, d, p) in x.made {
                let p = pool.add(p);
                on[c as usize].push(p);
                on[d as usize].push(p);
            }
            jobs.push((t, loose, on));
        }

        // ---- split ----
        let pts = &pool.pts;
        let split: Option<Vec<(u32, Pieces)>> = jobs
            .into_par_iter()
            .map(|(t, mut points, on)| {
                let mut edges = Vec::new();
                let mut seen = HashSet::new();
                for mut line in on {
                    line.sort_by(|&a, &b| pts[a as usize].cmp_lex(&pts[b as usize]));
                    line.dedup();
                    points.extend(&line);
                    for w in line.windows(2) {
                        if seen.insert(edge_key(w[0], w[1])) {
                            edges.push([w[0], w[1]]);
                        }
                    }
                }
                split_triangle(&tris[t as usize], pts, &points, &edges).map(|p| (t, p))
            })
            .collect();
        let split = split.ok_or(ArrangementError::Internal("face triangulation"))?;
        let mut pieces = Vec::with_capacity(tris.len() + split.len() * 4);
        let mut fixed: HashSet<(u32, u64)> = HashSet::new();
        let mut next = split.into_iter().peekable();
        for (i, t) in tris.iter().enumerate() {
            let tri = i as u32;
            let mut push = |v| pieces.push(Piece { v, tri, patch: 0 });
            if next.peek().is_some_and(|n| n.0 == tri)
                && let Some((_, (parts, edges))) = next.next()
            {
                parts.into_iter().for_each(&mut push);
                fixed.extend(edges.iter().map(|e| (tri, edge_key(e[0], e[1]))));
            } else {
                push(t.ids);
            }
        }

        // ---- patches: the inside of every input is the same all over one patch ----
        let mut sides_of: Vec<(u64, u32, bool)> = pieces
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                (0..3).map(move |k| {
                    let (a, b) = (p.v[k], p.v[(k + 1) % 3]);
                    (edge_key(a, b), i as u32, a < b)
                })
            })
            .collect();
        sides_of.par_sort_unstable();
        let mut parent: Vec<u32> = (0..pieces.len() as u32).collect();
        for run in sides_of.chunk_by(|a, b| a.0 == b.0) {
            if let [a, b] = run
                && a.2 != b.2
            {
                unite(&mut parent, a.1, b.1);
                continue;
            }
            for (i, a) in run.iter().enumerate() {
                let t = pieces[a.1 as usize].tri;
                for b in &run[i + 1..] {
                    if pieces[b.1 as usize].tri == t && !fixed.contains(&(t, a.0)) {
                        unite(&mut parent, a.1, b.1);
                    }
                }
            }
        }
        // The largest piece of each patch speaks for it.
        let size = |p: &Piece| {
            let [a, b, c] = p.v.map(|i| DVec3::from_array(pool.pts[i as usize].near));
            (b - a).cross(c - a).length_squared()
        };
        let mut number = vec![NONE; pieces.len()];
        let mut best: Vec<(f64, u32)> = Vec::new();
        for i in 0..pieces.len() {
            let root = find(&mut parent, i as u32) as usize;
            if number[root] == NONE {
                number[root] = best.len() as u32;
                best.push((-1.0, 0));
            }
            pieces[i].patch = number[root];
            let s = size(&pieces[i]);
            if s > best[number[root] as usize].0 {
                best[number[root] as usize] = (s, i as u32);
            }
        }
        let sides = best
            .par_iter()
            .map(|&(_, i)| classify(&pieces[i as usize], &pool.pts, &tris, &bvh, &parity))
            .collect();
        Ok(Self {
            pool,
            tris,
            pieces,
            sides,
            unit,
            corners,
        })
    }

    /// Surface of the space where `rule` holds. `rule` gets, for each input, if the place is in it.
    ///
    /// `polygon_ok` says if the caller can use the merged polygon with these corners and normal;
    /// if not, its triangles are given instead. `None` always gives triangles.
    pub fn extract(
        &self,
        rule: impl Fn(&[bool]) -> bool,
        polygon_ok: Option<&PolygonTest<'_>>,
    ) -> Result<SolidMesh, ArrangementError> {
        let verdict: Vec<Option<bool>> = self
            .sides
            .iter()
            .map(|s| match (rule(&s.front), rule(&s.back)) {
                (false, true) if s.owner => Some(false),
                (true, false) if s.owner => Some(true),
                _ => None,
            })
            .collect();
        let all = 0..self.pieces.len() as u32;
        self.surface(all, |p| verdict[p as usize], polygon_ok)
    }

    /// Closed surface of the pieces for which `verdict` of their patch says if they turn over.
    fn surface(
        &self,
        pieces: impl Iterator<Item = u32>,
        verdict: impl Fn(u32) -> Option<bool>,
        polygon_ok: Option<&PolygonTest<'_>>,
    ) -> Result<SolidMesh, ArrangementError> {
        let mut kept: Vec<Kept> = Vec::new();
        for i in pieces {
            let p = &self.pieces[i as usize];
            if let Some(flip) = verdict(p.patch) {
                kept.push((turned(p.v, flip), p.tri, flip));
            }
        }
        self.drop_straight_points(&mut kept);
        self.finish(match polygon_ok {
            Some(ok) => self.merge(&kept, ok),
            None => kept.iter().map(|k| (k.0.to_vec(), k.1, k.2)).collect(),
        })
    }

    /// Every connected region that the inputs cut space into and that `rule` keeps, as closed
    /// solids, and which of them share a wall. The two faces of a wall come from the same cut,
    /// so finding contacts needs no search and no tolerance.
    pub fn shatter(
        &self,
        rule: impl Fn(&[bool]) -> bool,
        polygon_ok: Option<&PolygonTest<'_>>,
    ) -> Result<Shattered, ArrangementError> {
        // Regions with the same membership first, then their connected parts.
        let mut class_of: HashMap<&[bool], u32> = HashMap::new();
        let mut patch_class: Vec<[u32; 2]> = Vec::with_capacity(self.sides.len());
        for s in &self.sides {
            patch_class.push([&s.front, &s.back].map(|m| {
                if !s.owner || !rule(m) {
                    return NONE;
                }
                let next = class_of.len() as u32;
                *class_of.entry(m).or_insert(next)
            }));
        }
        let mut of_class: Vec<Vec<(u32, bool)>> = vec![Vec::new(); class_of.len()];
        for (i, p) in self.pieces.iter().enumerate() {
            let [front, back] = patch_class[p.patch as usize];
            for (c, flip) in [(back, false), (front, true)] {
                if c != NONE && front != back {
                    of_class[c as usize].push((i as u32, flip));
                }
            }
        }
        let mut out = Shattered::default();
        // Part on the front and back of each patch.
        let mut part_of = vec![[NONE; 2]; self.sides.len()];
        for list in &of_class {
            let faces: Vec<Outline> = list
                .iter()
                .map(|&(i, flip)| {
                    let p = &self.pieces[i as usize];
                    (turned(p.v, flip).to_vec(), p.tri, flip)
                })
                .collect();
            let mesh = self.finish(faces)?;
            let mut parent: Vec<u32> = (0..mesh.positions.len() as u32).collect();
            for f in &mesh.faces {
                for &q in &f.points[1..] {
                    unite(&mut parent, f.points[0], q);
                }
            }
            let mut shells: Vec<Shell> = Vec::new();
            let mut shell_at = vec![NONE; parent.len()];
            for (f, &(i, flip)) in mesh.faces.iter().zip(list) {
                let root = find(&mut parent, f.points[0]) as usize;
                if shell_at[root] == NONE {
                    shell_at[root] = shells.len() as u32;
                    shells.push(Shell::default());
                }
                let shell = &mut shells[shell_at[root] as usize];
                shell.pieces.push((i, flip));
                let p: Vec<DVec3> = f
                    .points
                    .iter()
                    .map(|&q| mesh.positions[q as usize])
                    .collect();
                for w in p[1..].windows(2) {
                    shell.volume += p[0].dot(w[0].cross(w[1])) / 6.0;
                }
                for q in p {
                    shell.lo = shell.lo.min(q);
                    shell.hi = shell.hi.max(q);
                }
            }
            // A shell with negative volume is the wall of a hollow in the smallest part round it.
            let mut hollow = Vec::new();
            let mut parts: Vec<Shell> = Vec::new();
            for s in shells {
                if s.volume < 0.0 {
                    hollow.push(s)
                } else {
                    parts.push(s)
                }
            }
            for h in hollow {
                let round = parts
                    .iter_mut()
                    .filter(|p| p.lo.cmple(h.lo).all() && p.hi.cmpge(h.hi).all())
                    .min_by(|a, b| a.volume.total_cmp(&b.volume));
                match round {
                    Some(p) => p.pieces.extend(h.pieces),
                    None => parts.push(h),
                }
            }
            for mut part in parts {
                part.pieces.sort_unstable();
                let number = out.parts.len() as u32;
                for &(i, flip) in &part.pieces {
                    let patch = self.pieces[i as usize].patch as usize;
                    part_of[patch][usize::from(!flip)] = number;
                }
                let mine = |p: u32| {
                    let [front, back] = part_of[p as usize];
                    match (front == number, back == number) {
                        (false, true) => Some(false),
                        (true, false) => Some(true),
                        _ => None,
                    }
                };
                let pieces = part.pieces.iter().map(|p| p.0);
                out.parts.push(self.surface(pieces, mine, polygon_ok)?);
            }
        }
        let mut area: HashMap<[u32; 2], f64> = HashMap::new();
        for p in &self.pieces {
            let [a, b] = part_of[p.patch as usize];
            if a != NONE && b != NONE && a != b {
                let [x, y, z] = p.v.map(|i| self.place(i));
                *area.entry([a.min(b), a.max(b)]).or_default() +=
                    (y - x).cross(z - x).length() / 2.0;
            }
        }
        out.contacts = area
            .into_iter()
            .map(|(parts, area)| Contact { parts, area })
            .collect();
        out.contacts.sort_unstable_by_key(|c| c.parts);
        Ok(out)
    }

    fn place(&self, p: u32) -> DVec3 {
        self.corners
            .get(p as usize)
            .copied()
            .unwrap_or_else(|| DVec3::from_array(self.pool.pts[p as usize].near) * self.unit)
    }

    /// Cut points in the middle of a straight border between two source polygons. They can go if
    /// no inner edge of a merged polygon ends on them.
    fn straight_points(&self, kept: &[Kept]) -> HashSet<u32> {
        let given = self.corners.len() as u32;
        let mut sides: Vec<(u64, u32, u32, bool, u32)> = Vec::new();
        for (v, t, flip) in kept {
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                if a >= given || b >= given {
                    let tri = &self.tris[*t as usize];
                    sides.push((edge_key(a, b), tri.input, tri.polygon, *flip, *t));
                }
            }
        }
        sides.par_sort_unstable();
        // Neighbours along borders: how many, the first two, and a face to look at them in.
        let mut ends: HashMap<u32, (u32, [u32; 2], u32)> = HashMap::new();
        for run in sides.chunk_by(|a, b| a.0 == b.0) {
            if run.len() == 2 && (run[0].1, run[0].2, run[0].3) == (run[1].1, run[1].2, run[1].3) {
                continue;
            }
            let (a, b) = ((run[0].0 >> 32) as u32, run[0].0 as u32);
            for (p, q) in [(a, b), (b, a)] {
                if p >= given {
                    let e = ends.entry(p).or_insert((0, [NONE; 2], run[0].4));
                    if e.0 < 2 {
                        e.1[e.0 as usize] = q;
                    }
                    e.0 += 1;
                }
            }
        }
        let p = |i: u32| &self.pool.pts[i as usize];
        ends.into_iter()
            .filter(|&(m, (n, [a, b], t))| {
                let plane = &self.tris[t as usize].plane;
                n == 2 && orient(p(a), p(m), p(b), plane.u, plane.v) == 0
            })
            .map(|(m, _)| m)
            .collect()
    }

    /// Joins the pieces of each source polygon to a few large faces.
    ///
    /// The first try takes any simple outline. If the caller cannot use that from any corner,
    /// the polygon is joined to convex faces. An untouched source polygon stays as it was.
    fn merge(&self, kept: &[Kept], ok: &PolygonTest<'_>) -> Vec<Outline> {
        let source = |t: u32| (self.tris[t as usize].input, self.tris[t as usize].polygon);
        // `kept` is in source order, so each polygon is one run.
        let runs: Vec<&[Kept]> = kept
            .chunk_by(|a, b| source(a.1) == source(b.1) && a.2 == b.2)
            .collect();
        let parts: Vec<Vec<Outline>> = runs
            .par_iter()
            .with_min_len(64)
            .map(|run| {
                if run.len() == 1 {
                    return vec![(run[0].0.to_vec(), run[0].1, run[0].2)];
                }
                let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
                for (i, r) in run.iter().enumerate() {
                    for k in 0..3 {
                        edges.insert((r.0[k], r.0[(k + 1) % 3]), i as u32);
                    }
                }
                let flip = run[0].2;
                let given = self.corners.len() as u32;
                let cut = run.iter().any(|r| r.0.iter().any(|&p| p >= given));
                let (first, id) = (run[0].1 as usize, source(run[0].1));
                let same = |t: &&Tri| (t.input, t.polygon) == id;
                let whole = self.tris[first..].iter().take_while(same).count()
                    + self.tris[..first].iter().rev().take_while(same).count();
                for convex in [false, true] {
                    let mut used = vec![false; run.len()];
                    let mut out = Vec::new();
                    let mut all_fit = true;
                    for start in 0..run.len() {
                        if used[start] {
                            continue;
                        }
                        let cap = if cut { MAX_CORNERS } else { usize::MAX };
                        let (mut points, members) =
                            self.grow(run, &edges, &mut used, start, cap, convex);
                        let t = run[start].1;
                        let untouched = !cut && members.len() == whole;
                        if members.len() > 1 && !untouched {
                            let n =
                                self.tris[t as usize].plane.unit() * if flip { -1.0 } else { 1.0 };
                            let fits = (0..points.len().min(MAX_CORNERS)).any(|_| {
                                points.rotate_left(1);
                                let at: Vec<DVec3> =
                                    points.iter().map(|&p| self.place(p)).collect();
                                ok(&at, n)
                            });
                            if !fits {
                                all_fit = false;
                                if !convex {
                                    break;
                                }
                                out.extend(
                                    members.iter().map(|&m| (run[m].0.to_vec(), run[m].1, flip)),
                                );
                                continue;
                            }
                        }
                        out.push((points, t, flip));
                    }
                    if all_fit || convex {
                        return out;
                    }
                }
                Vec::new()
            })
            .collect();
        parts.into_iter().flatten().collect()
    }

    /// Adds neighbours to one piece while the outline stays simple. Gives outline and pieces.
    fn grow(
        &self,
        run: &[Kept],
        edges: &HashMap<(u32, u32), u32>,
        used: &mut [bool],
        start: usize,
        cap: usize,
        convex: bool,
    ) -> (Vec<u32>, Vec<usize>) {
        let normal = |t: u32| self.tris[t as usize].plane.unit();
        let n0 = normal(run[start].1);
        let plane = &self.tris[run[start].1 as usize].plane;
        let turn = |a: u32, b: u32, c: u32| {
            let q = [a, b, c].map(|i| &self.pool.pts[i as usize]);
            orient(q[0], q[1], q[2], plane.u, plane.v) * if run[start].2 { -1 } else { 1 }
        };
        used[start] = true;
        let [a, b, c] = run[start].0;
        let mut next: HashMap<u32, u32> = HashMap::from([(a, b), (b, c), (c, a)]);
        let mut prev: HashMap<u32, u32> = HashMap::from([(b, a), (c, b), (a, c)]);
        let mut members = vec![start];
        let mut todo = std::collections::VecDeque::from([(a, b), (b, c), (c, a)]);
        while let Some((u, v)) = todo.pop_front() {
            if next.get(&u) != Some(&v) {
                continue;
            }
            let Some(&i) = edges.get(&(v, u)) else {
                continue;
            };
            let r = &run[i as usize];
            // Faces a little out of plane stay together, as in the source.
            if used[i as usize] || normal(r.1).dot(n0) < 1.0 - 1e-6 {
                continue;
            }
            let Some(&x) = r.0.iter().find(|&&x| x != u && x != v) else {
                continue;
            };
            let after = next.get(&v) == Some(&x);
            let before = next.get(&x) == Some(&u);
            let mut link = |p: u32, q: u32| {
                next.insert(p, q);
                prev.insert(q, p);
                todo.push_back((p, q));
            };
            if after && before {
                continue;
            } else if after {
                link(u, x);
                next.remove(&v);
                prev.remove(&v);
            } else if before {
                link(x, v);
                next.remove(&u);
                prev.remove(&u);
            } else {
                if next.contains_key(&x) || next.len() >= cap {
                    continue;
                }
                if convex && (turn(prev[&u], u, x) < 0 || turn(x, v, next[&v]) < 0) {
                    continue;
                }
                let mut link = |p: u32, q: u32| {
                    next.insert(p, q);
                    prev.insert(q, p);
                    todo.push_back((p, q));
                };
                link(u, x);
                link(x, v);
            }
            used[i as usize] = true;
            members.push(i as usize);
        }
        let first = if next.contains_key(&a) {
            a
        } else {
            next.keys().copied().min().unwrap_or(a)
        };
        let mut points = vec![first];
        while let Some(&p) = points.last().and_then(|p| next.get(p)) {
            if p == first || points.len() > next.len() {
                break;
            }
            points.push(p);
        }
        (points, members)
    }

    /// Takes out cut points in the middle of straight borders and refills the faces round them.
    fn drop_straight_points(&self, kept: &mut Vec<Kept>) {
        let straight = self.straight_points(kept);
        if straight.is_empty() {
            return;
        }
        let mut at: HashMap<u32, Vec<u32>> = HashMap::new();
        for (i, k) in kept.iter().enumerate() {
            for p in k.0.iter().filter(|p| straight.contains(p)) {
                at.entry(*p).or_default().push(i as u32);
            }
        }
        let mut order: Vec<u32> = straight.iter().copied().collect();
        order.sort_unstable();
        let mut gone = vec![false; kept.len()];
        let source = |&(_, t, flip): &Kept| {
            let t = &self.tris[t as usize];
            (t.input, t.polygon, flip)
        };
        for p in order {
            let mut here = at.remove(&p).unwrap_or_default();
            here.retain(|&i| !gone[i as usize] && kept[i as usize].0.contains(&p));
            here.sort_unstable_by_key(|&i| (source(&kept[i as usize]), i));
            let fans: Vec<&[u32]> = here
                .chunk_by(|&a, &b| source(&kept[a as usize]) == source(&kept[b as usize]))
                .collect();
            let filled: Option<Vec<_>> = fans.iter().map(|f| self.refill(p, f, kept)).collect();
            let Some(filled) = filled.filter(|f| f.len() == 2) else {
                continue;
            };
            for (fan, tris) in fans.iter().zip(filled) {
                let (_, t, flip) = kept[fan[0] as usize];
                for &i in *fan {
                    gone[i as usize] = true;
                }
                // One triangle fewer than before, so the old places are enough.
                for (&i, v) in fan.iter().zip(tris) {
                    kept[i as usize] = (v, t, flip);
                    gone[i as usize] = false;
                    for q in v.iter().filter(|q| straight.contains(q)) {
                        let list = at.entry(*q).or_default();
                        if !list.contains(&i) {
                            list.push(i);
                        }
                    }
                }
            }
        }
        let mut i = 0;
        kept.retain(|_| {
            i += 1;
            !gone[i - 1]
        });
    }

    /// Triangles for the place of the half fan round `p`, without `p`.
    fn refill(&self, p: u32, fan: &[u32], kept: &[Kept]) -> Option<Vec<[u32; 3]>> {
        let mut next: HashMap<u32, u32> = HashMap::new();
        for &i in fan {
            let v = kept[i as usize].0;
            let k = v.iter().position(|&x| x == p)?;
            next.insert(v[(k + 1) % 3], v[(k + 2) % 3]);
        }
        let first = *next.keys().find(|k| !next.values().any(|v| v == *k))?;
        let mut ring = vec![first];
        while let Some(&q) = next.get(ring.last()?) {
            ring.push(q);
            if ring.len() > fan.len() + 1 {
                return None;
            }
        }
        if ring.len() != fan.len() + 1 {
            return None;
        }
        let (_, t, flip) = kept[fan[0] as usize];
        let plane = &self.tris[t as usize].plane;
        let turn = |a: u32, b: u32, c: u32| {
            let q = [a, b, c].map(|i| &self.pool.pts[i as usize]);
            orient(q[0], q[1], q[2], plane.u, plane.v) * if flip { -1 } else { 1 }
        };
        let mut out = Vec::with_capacity(ring.len() - 2);
        while ring.len() >= 3 {
            let n = ring.len();
            let ear = (0..n).find(|&i| {
                let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
                turn(a, b, c) > 0
                    && !ring.iter().any(|&q| {
                        ![a, b, c].contains(&q)
                            && turn(a, b, q) >= 0
                            && turn(b, c, q) >= 0
                            && turn(c, a, q) >= 0
                    })
            })?;
            out.push([ring[(ear + n - 1) % n], ring[ear], ring[(ear + 1) % n]]);
            ring.remove(ear);
        }
        Some(out)
    }

    /// Pairs the faces at every edge and gives each fan of faces its own point.
    fn finish(&self, faces: Vec<Outline>) -> Result<SolidMesh, ArrangementError> {
        let mut start = Vec::with_capacity(faces.len());
        let mut face_of = Vec::new();
        let mut at = Vec::new();
        for (f, face) in faces.iter().enumerate() {
            start.push(at.len() as u32);
            at.extend(&face.0);
            face_of.resize(at.len(), f as u32);
        }
        let step = |c: u32| {
            let f = face_of[c as usize] as usize;
            let i = c - start[f];
            start[f] + (i + 1) % faces[f].0.len() as u32
        };
        let mut sides: Vec<(u64, bool, u32)> = (0..at.len() as u32)
            .map(|c| {
                let (a, b) = (at[c as usize], at[step(c) as usize]);
                (edge_key(a, b), a < b, c)
            })
            .collect();
        sides.par_sort_unstable();
        let mut parent: Vec<u32> = (0..at.len() as u32).collect();
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(sides.len() / 2);
        for run in sides.chunk_by(|a, b| a.0 == b.0) {
            let first = pairs.len();
            if let [a, b] = run
                && a.1 != b.1
            {
                pairs.push((a.2, b.2));
            } else {
                let p = |i: u32| DVec3::from_array(self.pool.pts[i as usize].near);
                let d = (p(run[0].0 as u32) - p((run[0].0 >> 32) as u32)).normalize_or_zero();
                let x = d.any_orthonormal_vector();
                let y = d.cross(x);
                // Angle of each face round the edge. Turning down from a face goes into the solid.
                let angle = |c: u32| {
                    let (_, t, flip) = &faces[face_of[c as usize] as usize];
                    let n = self.tris[*t as usize].plane.unit();
                    let into = n.cross(d) * if *flip { -1.0 } else { 1.0 };
                    (into.dot(y)).atan2(into.dot(x))
                };
                let (up, mut down): (Vec<_>, Vec<_>) = run
                    .iter()
                    .map(|r| {
                        let a = angle(r.2);
                        // The face inside of a side that runs against d is on its other hand.
                        (r.1, if r.1 { a } else { a + std::f64::consts::PI }, r.2)
                    })
                    .partition(|r| r.0);
                if up.len() != down.len() {
                    return Err(ArrangementError::Internal("result is not closed"));
                }
                for u in up {
                    let gap = |a: f64| (u.1 - a).rem_euclid(std::f64::consts::TAU);
                    let Some(i) =
                        (0..down.len()).min_by(|&i, &j| gap(down[i].1).total_cmp(&gap(down[j].1)))
                    else {
                        break;
                    };
                    pairs.push((u.2, down.swap_remove(i).2));
                }
            }
            for &(a, b) in &pairs[first..] {
                unite(&mut parent, a, step(b));
                unite(&mut parent, step(a), b);
            }
        }
        let mut out = SolidMesh::default();
        let mut number = vec![NONE; at.len()];
        let mut points = Vec::with_capacity(at.len());
        for c in 0..at.len() {
            let root = find(&mut parent, c as u32) as usize;
            if number[root] == NONE {
                number[root] = out.positions.len() as u32;
                out.positions.push(self.place(at[c]));
            }
            points.push(number[root]);
        }
        // An edge that two walls of the same solid share at both ends needs a point of its own.
        let mut seen = HashSet::new();
        let mut extra: Vec<(u32, u32)> = Vec::new();
        for &(a, b) in &pairs {
            let (p, q) = (points[a as usize], points[step(a) as usize]);
            if !seen.insert(edge_key(p, q)) {
                let mid = out.positions.len() as u32;
                let m = (out.positions[p as usize] + out.positions[q as usize]) * 0.5;
                out.positions.push(m);
                extra.extend([(a, mid), (b, mid)]);
            }
        }
        extra.sort_unstable();
        let mut extra = extra.into_iter().peekable();
        for (f, (v, t, flipped)) in faces.iter().enumerate() {
            let mut loop_points = Vec::with_capacity(v.len());
            for c in start[f]..start[f] + v.len() as u32 {
                loop_points.push(points[c as usize]);
                if extra.peek().is_some_and(|e| e.0 == c)
                    && let Some((_, mid)) = extra.next()
                {
                    loop_points.push(mid);
                }
            }
            let t = &self.tris[*t as usize];
            out.faces.push(SolidFace {
                points: loop_points,
                input: t.input,
                polygon: t.polygon,
                flipped: *flipped,
            });
        }
        Ok(out)
    }
}

/// Points `weld` at the first of the open ends that lie within 1e-6 of the object size.
fn close_seams(ends: &[u32], pts: &[Pt], weld: &mut [u32]) {
    let near = |i: u32| DVec3::from_array(pts[i as usize].near);
    let (lo, hi) = ends
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &e| {
            (l.min(near(e)), h.max(near(e)))
        });
    let reach = ((hi - lo).max_element() * 1e-6).max(2.0);
    let mut ends = ends.to_vec();
    ends.sort_unstable();
    ends.dedup();
    let mut cells: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut to: HashMap<u32, u32> = HashMap::new();
    for e in ends {
        let p = near(e);
        let c = (p / (2.0 * reach)).floor().to_array().map(|v| v as i64);
        let hit = (0..27).find_map(|m| {
            let key = [c[0] + m % 3 - 1, c[1] + m / 3 % 3 - 1, c[2] + m / 9 - 1];
            let list = cells.get(&key)?;
            list.iter().copied().find(|&o| near(o).distance(p) <= reach)
        });
        match hit {
            Some(o) => {
                to.insert(e, o);
            }
            None => cells.entry(c).or_default().push(e),
        }
    }
    for w in weld {
        *w = to.get(w).copied().unwrap_or(*w);
    }
}

/// Counts signed surface crossings on an axis ray from the middle of `piece`.
fn classify(piece: &Piece, pts: &[Pt], tris: &[Tri], bvh: &Bvh, parity: &[bool]) -> Sides {
    let own = &tris[piece.tri as usize].plane;
    // The sum of homogeneous points is a positive mean of them, so it is strictly inside.
    // Equal weights keep it away from the corners.
    let mut hs = piece.v.map(|i| pts[i as usize].hom());
    let top = hs.iter().map(|h| h[3].bits()).max().unwrap_or(0);
    for h in &mut hs {
        let by = top - h[3].bits();
        *h = h.map(|c| c.shl(by));
    }
    let mid = Pt::made([0, 1, 2, 3].map(|k| hs[0][k].add(&hs[1][k]).add(&hs[2][k])));
    let hom = mid.hom();
    let k = own.k;
    let (u, v) = ((k + 1) % 3, (k + 2) % 3);
    let mut q = Aabb {
        lo: mid.near.map(|c| c - 1e-3),
        hi: mid.near.map(|c| c + 1e-3),
    };
    q.hi[k] = f64::INFINITY;
    let mut above = vec![0i32; parity.len()];
    let mut here = vec![0i32; parity.len()];
    let mut owner = true;
    let mut stack = Vec::new();
    bvh.query(&q, &mut stack, |ti| {
        let t = &tris[ti as usize];
        let up = t.plane.n[k].signum() as i32;
        if up == 0 {
            return;
        }
        let corner = t.g.map(Pt::corner);
        for i in 0..3 {
            let (a, b) = (&corner[i], &corner[(i + 1) % 3]);
            let mut s = orient(a, b, &mid, u, v);
            if s == 0 {
                // Move the ray by a tiny step in u and a much smaller one in v.
                let (ga, gb) = (t.g[i], t.g[(i + 1) % 3]);
                s = (ga[v] - gb[v]).signum() as i32;
                if s == 0 {
                    s = (gb[u] - ga[u]).signum() as i32;
                }
            }
            if s != up {
                return;
            }
        }
        match t.plane.side_hom(&hom) * up {
            0 => {
                here[t.input as usize] += up;
                owner &= ti >= piece.tri;
            }
            s if s < 0 => above[t.input as usize] += up,
            _ => {}
        }
    });
    let inside = |w: i32, i: usize| if parity[i] { w % 2 != 0 } else { w != 0 };
    let top: Vec<bool> = (0..parity.len()).map(|i| inside(above[i], i)).collect();
    let bottom: Vec<bool> = (0..parity.len())
        .map(|i| inside(above[i] + here[i], i))
        .collect();
    let (front, back) = if own.n[k] > 0 {
        (top, bottom)
    } else {
        (bottom, top)
    };
    Sides { front, back, owner }
}

#[cfg(test)]
#[path = "arrangement_tests.rs"]
mod tests;
