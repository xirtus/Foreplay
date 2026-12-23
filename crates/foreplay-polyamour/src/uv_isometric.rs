// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Flattening of one chart with as little stretch as possible.
//!
//! Steps, first success wins:
//! 1. **Hinge unfolding.** Triangles are laid out one after the other across
//!    shared edges. If every vertex lands in one place, the chart is
//!    developable (flat, cylinder, cone, chamfer strip) and the result is an
//!    exact isometry, whatever its topology.
//! 2. **Start map without flips**: projection on the mean plane, else the
//!    Tutte embedding on a circle (Tutte 1963; Floater 1997), which is flip
//!    free for a disc.
//! 3. **Symmetric Dirichlet descent** with the reweighted local/global scheme
//!    of Rabinovich, Poranne, Panozzo, Sorkine-Hornung, *Scalable Locally
//!    Injective Mappings* (2017). The line search never crosses zero area, so
//!    a flip-free start stays flip-free.

use std::collections::VecDeque;

use rayon::prelude::*;

type V2 = [f64; 2];

/// A chart with cut vertices: `tris` index `vertex_count` UV vertices.
pub(crate) struct IsoChart<'a> {
    /// 3D corner positions, 3 per triangle.
    pub corners: &'a [[f64; 3]],
    pub tris: &'a [[usize; 3]],
    pub vertex_count: usize,
}

pub(crate) struct IsoResult {
    /// One UV per cut vertex, in metres.
    pub uv: Vec<V2>,
}

/// Triangle in its own plane: edges `p1 = (l, 0)`, `p2 = (x, y)`, `y > 0`.
#[derive(Clone, Copy)]
struct Rest {
    l: f64,
    x: f64,
    y: f64,
    area: f64,
    /// Gradient of each corner's hat function.
    g: [V2; 3],
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn area2(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
}

/// Rest shape. Zero-area triangles get a thin positive one, so they stay
/// connected without breaking the solver; their weight is negligible.
fn rest(p: &[[f64; 3]], tiny: f64) -> Rest {
    let e1 = sub3(p[1], p[0]);
    let e2 = sub3(p[2], p[0]);
    let l = dot3(e1, e1).sqrt().max(tiny);
    let x = dot3(e1, e2) / l;
    let n = cross3(e1, e2);
    let long = l.max(dot3(e2, e2).sqrt());
    let y = (dot3(n, n).sqrt() / l).max(1e-3 * long).max(tiny * 1e-3);
    let g1 = [1.0 / l, -x / (l * y)];
    let g2 = [0.0, 1.0 / y];
    Rest {
        l,
        x,
        y,
        area: 0.5 * l * y,
        g: [[-g1[0] - g2[0], -g1[1] - g2[1]], g1, g2],
    }
}

/// Flattens the chart, or `None` if no flip-free start exists (the caller
/// then uses another solver or cuts the chart).
pub(crate) fn flatten_isometric(c: &IsoChart, iterations: u32) -> Option<IsoResult> {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in c.corners {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let size = dot3(sub3(hi, lo), sub3(hi, lo)).sqrt();
    if !size.is_finite() || size <= 0.0 || c.tris.is_empty() {
        return None;
    }
    let rests: Vec<Rest> = c
        .corners
        .chunks_exact(3)
        .map(|p| rest(p, 1e-7 * size))
        .collect();
    let twins = twin_edges(c.tris);
    if let Some(uv) = unfold(c, &rests, &twins, 2e-5 * size) {
        return Some(IsoResult { uv });
    }
    let mut clock = crate::phase_clock::Phases::start("isometric");
    let mut uv = project(c, &rests).or_else(|| tutte(c, &rests, &twins))?;
    clock.lap("start map");
    descend(c, &rests, &mut uv, iterations);
    clock.lap("descend");
    let ok = uv.iter().flatten().all(|x| x.is_finite());
    ok.then_some(IsoResult { uv })
}

/// Per half-edge `3 * t + k` the opposite half-edge, or `usize::MAX`.
fn twin_edges(tris: &[[usize; 3]]) -> Vec<usize> {
    let mut keys: Vec<([usize; 2], usize)> = Vec::with_capacity(tris.len() * 3);
    for (t, tri) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            keys.push(([a.min(b), a.max(b)], 3 * t + k));
        }
    }
    keys.sort_unstable();
    let mut twins = vec![usize::MAX; tris.len() * 3];
    let mut i = 0;
    while i < keys.len() {
        let mut j = i + 1;
        while j < keys.len() && keys[j].0 == keys[i].0 {
            j += 1;
        }
        if j - i == 2 {
            twins[keys[i].1] = keys[i + 1].1;
            twins[keys[i + 1].1] = keys[i].1;
        }
        i = j;
    }
    twins
}

fn unfold(c: &IsoChart, rests: &[Rest], twins: &[usize], tol: f64) -> Option<Vec<V2>> {
    let mut uv = vec![[f64::NAN; 2]; c.vertex_count];
    let mut seen = vec![false; c.tris.len()];
    // Start on the largest triangle: the least round-off.
    let start =
        (0..rests.len()).reduce(|a, b| if rests[b].area > rests[a].area { b } else { a })?;
    let t = c.tris[start];
    uv[t[0]] = [0.0, 0.0];
    uv[t[1]] = [rests[start].l, 0.0];
    uv[t[2]] = [rests[start].x, rests[start].y];
    seen[start] = true;
    let mut queue = VecDeque::from([start]);
    while let Some(t) = queue.pop_front() {
        for k in 0..3 {
            let h = twins[3 * t + k];
            if h == usize::MAX || seen[h / 3] {
                continue;
            }
            let (o, ok) = (h / 3, h % 3);
            seen[o] = true;
            let p = |i: usize| c.corners[3 * o + (ok + i) % 3];
            let tri = c.tris[o];
            let (a, b, v) = (tri[ok], tri[(ok + 1) % 3], tri[(ok + 2) % 3]);
            let (ua, ub) = (uv[a], uv[b]);
            let e = sub3(p(1), p(0));
            let f = sub3(p(2), p(0));
            let l = dot3(e, e).sqrt();
            let lu = ((ub[0] - ua[0]).powi(2) + (ub[1] - ua[1]).powi(2)).sqrt();
            if l <= tol * 1e-2 || lu <= 0.0 {
                return None;
            }
            let x = dot3(e, f) / l;
            let n = cross3(e, f);
            let y = dot3(n, n).sqrt() / l;
            let d = [(ub[0] - ua[0]) / lu, (ub[1] - ua[1]) / lu];
            let q = [ua[0] + d[0] * x - d[1] * y, ua[1] + d[1] * x + d[0] * y];
            if uv[v][0].is_nan() {
                uv[v] = q;
            } else if (uv[v][0] - q[0]).abs() > tol || (uv[v][1] - q[1]).abs() > tol {
                return None;
            }
            queue.push_back(o);
        }
    }
    // A vertex reached by two fans, or a second component, is not a chart.
    (seen.iter().all(|s| *s) && uv.iter().all(|p| p[0].is_finite())).then_some(uv)
}

fn project(c: &IsoChart, rests: &[Rest]) -> Option<Vec<V2>> {
    let mut n = [0.0; 3];
    for p in c.corners.chunks_exact(3) {
        let m = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
        for k in 0..3 {
            n[k] += m[k];
        }
    }
    let l = dot3(n, n).sqrt();
    if l <= 0.0 {
        return None;
    }
    let n = n.map(|x| x / l);
    let t = if n[0].abs() < 0.6 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let x = cross3(t, n);
    let xl = dot3(x, x).sqrt();
    let x = x.map(|v| v / xl);
    let y = cross3(n, x);
    let mut uv = vec![[0.0; 2]; c.vertex_count];
    for (t, p) in c.tris.iter().zip(c.corners.chunks_exact(3)) {
        for k in 0..3 {
            uv[t[k]] = [dot3(p[k], x), dot3(p[k], y)];
        }
    }
    c.tris
        .iter()
        .zip(rests)
        .all(|(t, r)| area2(uv[t[0]], uv[t[1]], uv[t[2]]) > 0.3 * r.area)
        .then_some(uv)
}

/// Tutte embedding; `None` unless the chart is a disc.
fn tutte(c: &IsoChart, rests: &[Rest], twins: &[usize]) -> Option<Vec<V2>> {
    // Boundary loop: next boundary vertex after each.
    let mut next = vec![(usize::MAX, 0.0); c.vertex_count];
    let mut border = 0;
    let mut start = usize::MAX;
    for (h, twin) in twins.iter().enumerate() {
        if *twin != usize::MAX {
            continue;
        }
        let (t, k) = (h / 3, h % 3);
        let (a, b) = (c.tris[t][k], c.tris[t][(k + 1) % 3]);
        if next[a].0 != usize::MAX {
            return None;
        }
        let e = sub3(c.corners[3 * t + (k + 1) % 3], c.corners[h]);
        next[a] = (b, dot3(e, e).sqrt().max(1e-12));
        border += 1;
        start = start.min(a);
    }
    let edges = (3 * c.tris.len() + border) / 2;
    if border < 3 || c.vertex_count + c.tris.len() != edges + 1 {
        return None;
    }
    let mut ring = Vec::with_capacity(border);
    let mut v = start;
    let mut total = 0.0;
    loop {
        ring.push((v, total));
        let (n, l) = next[v];
        if n == usize::MAX || ring.len() > border {
            return None;
        }
        total += l;
        v = n;
        if v == start {
            break;
        }
    }
    if ring.len() != border {
        return None;
    }
    let world: f64 = rests.iter().map(|r| r.area).sum();
    let radius = (world / std::f64::consts::PI).sqrt();
    let mut uv = vec![[0.0; 2]; c.vertex_count];
    let mut fixed = vec![false; c.vertex_count];
    // Half arc length, half even spacing: no boundary edge gets too short.
    for (i, (v, s)) in ring.iter().enumerate() {
        let f = 0.5 * s / total + 0.5 * i as f64 / border as f64;
        let (sin, cos) = (f * std::f64::consts::TAU).sin_cos();
        uv[*v] = [radius * cos, radius * sin];
        fixed[*v] = true;
    }
    // Uniform weights: convex combination, hence no flips.
    let g = Graph::new(c);
    let deg: Vec<f64> = (0..c.vertex_count)
        .map(|v| (g.start[v + 1] - g.start[v]) as f64)
        .collect();
    let row = |v: usize, x: &[V2]| {
        if fixed[v] {
            return [0.0; 2];
        }
        let mut s = [deg[v] * x[v][0], deg[v] * x[v][1]];
        // Fixed vertices are 0 in every vector of the solve.
        for &n in &g.nbr[g.start[v]..g.start[v + 1]] {
            s[0] -= x[n as usize][0];
            s[1] -= x[n as usize][1];
        }
        s
    };
    let rhs: Vec<V2> = (0..c.vertex_count)
        .map(|v| {
            let mut s = [0.0; 2];
            if !fixed[v] {
                for &n in &g.nbr[g.start[v]..g.start[v + 1]] {
                    if fixed[n as usize] {
                        s[0] += uv[n as usize][0];
                        s[1] += uv[n as usize][1];
                    }
                }
            }
            s
        })
        .collect();
    let mut x = vec![[0.0; 2]; c.vertex_count];
    let pre = |v: usize, r: V2| [r[0] / deg[v].max(1.0), r[1] / deg[v].max(1.0)];
    conjugate_gradient(row, pre, &rhs, &mut x, 1e-10, 4 * c.vertex_count + 50);
    for v in 0..c.vertex_count {
        if !fixed[v] {
            uv[v] = x[v];
        }
    }
    c.tris
        .iter()
        .all(|t| area2(uv[t[0]], uv[t[1]], uv[t[2]]) > 0.0)
        .then_some(uv)
}

/// Vertex adjacency in compressed rows.
struct Graph {
    start: Vec<usize>,
    nbr: Vec<u32>,
}

impl Graph {
    fn new(c: &IsoChart) -> Self {
        let n = c.vertex_count;
        let mut fill = vec![0usize; n + 1];
        for v in c.tris.iter().flatten() {
            fill[v + 1] += 2;
        }
        for v in 0..n {
            fill[v + 1] += fill[v];
        }
        let mut at = fill.clone();
        let mut all = vec![0u32; fill[n]];
        for t in c.tris {
            for k in 0..3 {
                for o in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    all[at[t[k]]] = o as u32;
                    at[t[k]] += 1;
                }
            }
        }
        let mut start = Vec::with_capacity(n + 1);
        let mut nbr: Vec<u32> = Vec::with_capacity(all.len() / 2 + n);
        for v in 0..n {
            start.push(nbr.len());
            let row = &mut all[fill[v]..fill[v + 1]];
            row.sort_unstable();
            for k in 0..row.len() {
                if k == 0 || row[k] != row[k - 1] {
                    nbr.push(row[k]);
                }
            }
        }
        start.push(nbr.len());
        Self { start, nbr }
    }
    fn slot(&self, a: usize, b: usize) -> usize {
        let row = &self.nbr[self.start[a]..self.start[a + 1]];
        self.start[a] + row.partition_point(|n| (*n as usize) < b)
    }
}

/// Charts with fewer vertices or triangles than two blocks run on one thread.
const BLOCK: usize = 4096;

/// `f(i)` for every `i`, in parallel when it pays.
fn table<T: Send + Clone + Default>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n < 2 * BLOCK {
        return (0..n).map(f).collect();
    }
    (0..n)
        .into_par_iter()
        .with_min_len(BLOCK / 2)
        .map(&f)
        .collect()
}

/// Solves `A x = rhs`. `row(v, x)` is row `v` of `A x`. Sums always run in index order on one
/// thread, so the result does not depend on the thread count.
fn conjugate_gradient(
    row: impl Fn(usize, &[V2]) -> V2 + Sync,
    pre: impl Fn(usize, V2) -> V2,
    rhs: &[V2],
    x: &mut [V2],
    tol: f64,
    max_iter: usize,
) {
    let n = x.len();
    let dot = |a: &[V2], b: &[V2]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(p, q)| p[0] * q[0] + p[1] * q[1])
            .sum()
    };
    // `out = A x`, returns `x . out`
    let apply = |x: &[V2], out: &mut [V2]| -> f64 {
        if n < 2 * BLOCK {
            let mut sum = 0.0;
            for (v, o) in out.iter_mut().enumerate() {
                *o = row(v, x);
                sum += x[v][0] * o[0] + x[v][1] * o[1];
            }
            return sum;
        }
        out.par_chunks_mut(BLOCK).enumerate().for_each(|(k, part)| {
            for (i, o) in part.iter_mut().enumerate() {
                *o = row(k * BLOCK + i, x);
            }
        });
        dot(x, out)
    };
    let mut ax = vec![[0.0; 2]; n];
    apply(x, &mut ax);
    let mut r: Vec<V2> = (0..n)
        .map(|i| [rhs[i][0] - ax[i][0], rhs[i][1] - ax[i][1]])
        .collect();
    let mut z: Vec<V2> = (0..n).map(|i| pre(i, r[i])).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut rr = dot(&r, &r);
    let stop = tol * tol * dot(rhs, rhs).max(1e-300);
    for _ in 0..max_iter {
        if rr <= stop {
            break;
        }
        let pap = apply(&p, &mut ax);
        if !(pap > 0.0) {
            break;
        }
        let a = rz / pap;
        let mut next = 0.0;
        rr = 0.0;
        for (i, ((x, r), (z, (p, ax)))) in x
            .iter_mut()
            .zip(&mut r)
            .zip(z.iter_mut().zip(p.iter().zip(&ax)))
            .enumerate()
        {
            for k in 0..2 {
                x[k] += a * p[k];
                r[k] -= a * ax[k];
            }
            *z = pre(i, *r);
            rr += r[0] * r[0] + r[1] * r[1];
            next += r[0] * z[0] + r[1] * z[1];
        }
        let b = next / rz;
        rz = next;
        for (p, z) in p.iter_mut().zip(&z) {
            *p = [z[0] + b * p[0], z[1] + b * p[1]];
        }
    }
}

/// `(j00, j01, j10, j11)` of the map on one triangle.
fn jacobian(uv: &[V2], t: &[usize; 3], r: &Rest) -> [f64; 4] {
    let mut j = [0.0; 4];
    for k in 0..3 {
        let p = uv[t[k]];
        j[0] += p[0] * r.g[k][0];
        j[1] += p[0] * r.g[k][1];
        j[2] += p[1] * r.g[k][0];
        j[3] += p[1] * r.g[k][1];
    }
    j
}

fn energy(c: &IsoChart, rests: &[Rest], uv: &[V2]) -> f64 {
    let term = |i: usize| {
        let r = &rests[i];
        let j = jacobian(uv, &c.tris[i], r);
        let det = j[0] * j[3] - j[1] * j[2];
        if !(det > 0.0) {
            return f64::INFINITY;
        }
        let f = j.iter().map(|x| x * x).sum::<f64>();
        r.area * f * (1.0 + 1.0 / (det * det))
    };
    let mut e = 0.0;
    if rests.len() < 2 * BLOCK {
        for i in 0..rests.len() {
            let t = term(i);
            if t == f64::INFINITY {
                return t;
            }
            e += t;
        }
        return e;
    }
    for t in table(rests.len(), term) {
        e += t;
    }
    e
}

/// Smallest positive step at which triangle `t` loses its area.
fn flip_step(uv: &[V2], d: &[V2], t: &[usize; 3]) -> f64 {
    let s = |v: &[V2], a: usize, b: usize| [v[b][0] - v[a][0], v[b][1] - v[a][1]];
    let (e, f) = (s(uv, t[0], t[1]), s(uv, t[0], t[2]));
    let (de, df) = (s(d, t[0], t[1]), s(d, t[0], t[2]));
    let x = |a: V2, b: V2| a[0] * b[1] - a[1] * b[0];
    let (c0, c1, c2) = (x(e, f), x(e, df) + x(de, f), x(de, df));
    // c0 + c1 s + c2 s^2 = 0, stable form.
    let disc = c1 * c1 - 4.0 * c2 * c0;
    if disc < 0.0 {
        return f64::INFINITY;
    }
    let q = -0.5 * (c1 + c1.signum() * disc.sqrt());
    let mut best = f64::INFINITY;
    for root in [q / c2, c0 / q] {
        if root.is_finite() && root > 0.0 {
            best = best.min(root);
        }
    }
    best
}

fn descend(c: &IsoChart, rests: &[Rest], uv: &mut Vec<V2>, iterations: u32) {
    let n = c.vertex_count;
    let g = Graph::new(c);
    // Where each triangle's pair lands in the rows.
    let slots: Vec<[usize; 9]> = c
        .tris
        .iter()
        .map(|t| {
            let mut s = [0; 9];
            for i in 0..3 {
                for k in 0..3 {
                    if i != k {
                        s[3 * i + k] = g.slot(t[i], t[k]);
                    }
                }
            }
            s
        })
        .collect();
    let mut e = energy(c, rests, uv);
    if !e.is_finite() {
        return;
    }
    let total: f64 = rests.iter().map(|r| r.area).sum();
    for _ in 0..iterations {
        let mut off = vec![[0.0f64; 3]; g.nbr.len()];
        let mut diag = vec![[0.0f64; 3]; n];
        let mut rhs = vec![[0.0f64; 2]; n];
        // Weight matrix and rotation of every triangle.
        let local = table(rests.len(), |i| {
            let r = &rests[i];
            let j = jacobian(uv, &c.tris[i], r);
            // Closest rotation and left singular frame of a 2x2 with det > 0.
            let (cx, cy) = (j[0] + j[3], j[2] - j[1]);
            let h = cx.hypot(cy);
            let (cs, sn) = if h > 0.0 {
                (cx / h, cy / h)
            } else {
                (1.0, 0.0)
            };
            let (dx, dy) = (j[0] - j[3], j[2] + j[1]);
            let q = dx.hypot(dy);
            let (s1, s2) = (0.5 * (h + q), (0.5 * (h - q)).max(1e-12));
            // J = U S V^T: angle(U) = (a + b) / 2 with a = atan2(cy, cx).
            let u = 0.5 * (cy.atan2(cx) + if q > 0.0 { dy.atan2(dx) } else { 0.0 });
            let (us, uc) = u.sin_cos();
            let w2 = |x: f64| {
                if (x - 1.0).abs() < 1e-6 {
                    4.0
                } else {
                    ((x - 1.0 / (x * x * x)) / (x - 1.0)).clamp(1e-8, 1e12)
                }
            };
            let (w1, w2) = (w2(s1), w2(s2));
            let m = [
                uc * uc * w1 + us * us * w2,
                uc * us * (w1 - w2),
                us * us * w1 + uc * uc * w2,
            ];
            (m, cs, sn)
        });
        for (((t, r), s), &(m, cs, sn)) in c.tris.iter().zip(rests).zip(&slots).zip(&local) {
            for i in 0..3 {
                let gi = r.g[i];
                let rg = [cs * gi[0] - sn * gi[1], sn * gi[0] + cs * gi[1]];
                rhs[t[i]][0] += r.area * (m[0] * rg[0] + m[1] * rg[1]);
                rhs[t[i]][1] += r.area * (m[1] * rg[0] + m[2] * rg[1]);
                for k in 0..3 {
                    let w = r.area * (gi[0] * r.g[k][0] + gi[1] * r.g[k][1]);
                    let b = if i == k {
                        &mut diag[t[i]]
                    } else {
                        &mut off[s[3 * i + k]]
                    };
                    for q in 0..3 {
                        b[q] += w * m[q];
                    }
                }
            }
        }
        // Small pull to the current map: removes the free translation.
        let eps = 1e-5 * diag.iter().map(|d| d[0] + d[2]).sum::<f64>() / n as f64;
        let inv: Vec<[f64; 3]> = diag
            .iter_mut()
            .enumerate()
            .map(|(v, d)| {
                d[0] += eps;
                d[2] += eps;
                rhs[v][0] += eps * uv[v][0];
                rhs[v][1] += eps * uv[v][1];
                let det = (d[0] * d[2] - d[1] * d[1]).max(1e-300);
                [d[2] / det, -d[1] / det, d[0] / det]
            })
            .collect();
        let sym = |m: &[f64; 3], x: V2| [m[0] * x[0] + m[1] * x[1], m[1] * x[0] + m[2] * x[1]];
        let links: Vec<([f64; 3], u32)> = off.iter().copied().zip(g.nbr.iter().copied()).collect();
        let row = |v: usize, x: &[V2]| {
            let mut s = sym(&diag[v], x[v]);
            for (m, n) in &links[g.start[v]..g.start[v + 1]] {
                let y = sym(m, x[*n as usize]);
                s[0] += y[0];
                s[1] += y[1];
            }
            s
        };
        let mut target = uv.clone();
        conjugate_gradient(row, |v, r| sym(&inv[v], r), &rhs, &mut target, 1e-4, 400);
        let step: Vec<V2> = target
            .iter()
            .zip(uv.iter())
            .map(|(a, b)| [a[0] - b[0], a[1] - b[1]])
            .collect();
        let limit = table(c.tris.len(), |i| flip_step(uv, &step, &c.tris[i]))
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let mut a = (0.9 * limit).min(1.0);
        let mut moved = None;
        for _ in 0..24 {
            let trial: Vec<V2> = uv
                .iter()
                .zip(&step)
                .map(|(p, d)| [p[0] + a * d[0], p[1] + a * d[1]])
                .collect();
            let t = energy(c, rests, &trial);
            if t < e {
                moved = Some((trial, t));
                break;
            }
            a *= 0.5;
        }
        let Some((trial, t)) = moved else { break };
        let gain = (e - t) / total;
        *uv = trial;
        e = t;
        // 4 is the energy of an isometry per unit area.
        if gain < 1e-4 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(n: usize, theta: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, usize) {
        let p = |i: usize, j: usize| {
            let a = theta * (2.0 * i as f64 / n as f64 - 1.0);
            let b = theta * (2.0 * j as f64 / n as f64 - 1.0);
            let l = (1.0 + a.tan().powi(2) + b.tan().powi(2)).sqrt();
            [a.tan() / l, b.tan() / l, 1.0 / l]
        };
        let (mut corners, mut tris) = (Vec::new(), Vec::new());
        for i in 0..n {
            for j in 0..n {
                let q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                for t in [[0, 1, 2], [0, 2, 3]] {
                    tris.push(t.map(|k| q[k].0 * (n + 1) + q[k].1));
                    corners.extend(t.map(|k| p(q[k].0, q[k].1)));
                }
            }
        }
        (corners, tris, (n + 1) * (n + 1))
    }

    fn ratios(corners: &[[f64; 3]], tris: &[[usize; 3]], uv: &[V2]) -> Vec<f64> {
        tris.iter()
            .zip(corners.chunks_exact(3))
            .map(|(t, p)| {
                let n = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
                area2(uv[t[0]], uv[t[1]], uv[t[2]]) / dot3(n, n).sqrt()
            })
            .collect()
    }

    #[test]
    fn uv_isometric_sixth_of_a_sphere_keeps_area_within_a_quarter() {
        let (corners, tris, n) = cap(16, std::f64::consts::FRAC_PI_4);
        let chart = IsoChart {
            corners: &corners,
            tris: &tris,
            vertex_count: n,
        };
        let r = flatten_isometric(&chart, 30).unwrap();
        let a = ratios(&corners, &tris, &r.uv);
        let ok = a.iter().filter(|r| (0.8..=1.25).contains(*r)).count();
        assert!(a.iter().all(|r| *r > 0.0));
        assert!(ok as f64 >= 0.99 * a.len() as f64, "{ok} of {}", a.len());
    }

    #[test]
    fn uv_isometric_tutte_start_recovers_from_a_steep_dome() {
        // 80 degrees each way: projection folds, so the circle start is used.
        let (corners, tris, n) = cap(12, 80f64.to_radians());
        let chart = IsoChart {
            corners: &corners,
            tris: &tris,
            vertex_count: n,
        };
        let r = flatten_isometric(&chart, 40).unwrap();
        assert!(ratios(&corners, &tris, &r.uv).iter().all(|r| *r > 0.0));
    }

    #[test]
    fn uv_isometric_unrolls_a_cylinder_exactly() {
        let n = 24;
        let p = |i: usize, j: usize| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            [a.cos(), j as f64, a.sin()]
        };
        let (mut corners, mut tris) = (Vec::new(), Vec::new());
        for i in 0..n {
            let q = [(i, 0), (i, 1), (i + 1, 1), (i + 1, 0)];
            for t in [[0, 1, 2], [0, 2, 3]] {
                tris.push(t.map(|k: usize| 2 * q[k].0 + q[k].1));
                corners.extend(t.map(|k: usize| p(q[k].0, q[k].1)));
            }
        }
        let chart = IsoChart {
            corners: &corners,
            tris: &tris,
            vertex_count: 2 * (n + 1),
        };
        let r = flatten_isometric(&chart, 0).unwrap();
        for a in ratios(&corners, &tris, &r.uv) {
            assert!((a - 1.0).abs() < 1e-9);
        }
    }
}
