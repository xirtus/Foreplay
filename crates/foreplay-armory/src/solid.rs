// SPDX-License-Identifier: MPL-2.0
//! Milled, turned and moulded shapes. Metres; +Z along the barrel, +Y up, the gun's right is -X.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use std::f64::consts::{PI, TAU};

/// Which way an outline is drawn out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// The outline is (z, y), drawn out along x.
    Across,
    /// The outline is (x, y), drawn out along z.
    Along,
    /// The outline is (x, z), drawn out along y.
    Up,
}

/// How bright an edge is rubbed: 1 for a broken edge, 0 for a face.
const RUBBED: f32 = 1.0;

pub fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

pub fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

fn put(m: &mut PieceMesh, p: DVec3, n: DVec3, uv: DVec2, edge: f32) -> u32 {
    m.vertices.push(PieceVertex { pos: p.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: uv.as_vec2().to_array(), edge });
    m.vertices.len() as u32 - 1
}

fn cross(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b - a).perp_dot(c - a)
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

/// Cuts a simple outline that runs against the clock into triangles.
fn ears(p: &[DVec2]) -> Vec<[usize; 3]> {
    let n = p.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut alive = vec![true; n];
    let mut is_reflex = vec![false; n];
    let mut reflex = Vec::new();
    for i in 0..n {
        if cross(p[prev[i]], p[i], p[next[i]]) <= 1e-14 {
            is_reflex[i] = true;
            reflex.push(i);
        }
    }
    let check_ear = |i: usize, prev: &[usize], next: &[usize], alive: &[bool], is_reflex: &[bool], reflex: &[usize]| -> bool {
        let (a, c) = (prev[i], next[i]);
        let (pa, pb, pc) = (p[a], p[i], p[c]);
        if cross(pa, pb, pc) <= 1e-14 {
            return false;
        }
        !reflex.iter().any(|&q| {
            alive[q]
                && is_reflex[q]
                && q != a
                && q != i
                && q != c
                && cross(pa, pb, p[q]) >= 0.0
                && cross(pb, pc, p[q]) >= 0.0
                && cross(pc, pa, p[q]) >= 0.0
        })
    };
    let mut is_ear = vec![false; n];
    let mut cut_sq = vec![0.0f64; n];
    for i in 0..n {
        is_ear[i] = check_ear(i, &prev, &next, &alive, &is_reflex, &reflex);
        if is_ear[i] {
            cut_sq[i] = p[prev[i]].distance_squared(p[next[i]]);
        }
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut head = 0usize;
    let mut rem = n;
    while rem > 3 {
        let mut best: Option<usize> = None;
        let mut best_d = f64::INFINITY;
        let mut cur = head;
        for _ in 0..rem {
            if is_ear[cur] && cut_sq[cur] < best_d {
                best_d = cut_sq[cur];
                best = Some(cur);
            }
            cur = next[cur];
        }
        let (chosen, fell_back) = match best {
            Some(i) => (i, false),
            None => {
                reflex.retain(|&q| alive[q] && is_reflex[q]);
                let mut cur = head;
                for _ in 0..rem {
                    is_ear[cur] = check_ear(cur, &prev, &next, &alive, &is_reflex, &reflex);
                    if is_ear[cur] {
                        cut_sq[cur] = p[prev[cur]].distance_squared(p[next[cur]]);
                        if cut_sq[cur] < best_d {
                            best_d = cut_sq[cur];
                            best = Some(cur);
                        }
                    }
                    cur = next[cur];
                }
                match best {
                    Some(i) => (i, false),
                    None => (head, true),
                }
            }
        };
        let (a, c) = (prev[chosen], next[chosen]);
        out.push([a, chosen, c]);
        alive[chosen] = false;
        is_ear[chosen] = false;
        next[a] = c;
        prev[c] = a;
        if head == chosen {
            head = c;
        }
        rem -= 1;
        if rem <= 3 {
            break;
        }
        for nb in [a, c] {
            let was_reflex = is_reflex[nb];
            let now_reflex = cross(p[prev[nb]], p[nb], p[next[nb]]) <= 1e-14;
            is_reflex[nb] = now_reflex;
            if !was_reflex && now_reflex {
                reflex.push(nb);
            }
        }
        if fell_back {
            reflex.retain(|&q| alive[q] && is_reflex[q]);
            let mut cur = head;
            for _ in 0..rem {
                is_ear[cur] = check_ear(cur, &prev, &next, &alive, &is_reflex, &reflex);
                if is_ear[cur] {
                    cut_sq[cur] = p[prev[cur]].distance_squared(p[next[cur]]);
                }
                cur = next[cur];
            }
        } else {
            for nb in [a, c] {
                is_ear[nb] = check_ear(nb, &prev, &next, &alive, &is_reflex, &reflex);
                if is_ear[nb] {
                    cut_sq[nb] = p[prev[nb]].distance_squared(p[next[nb]]);
                }
            }
        }
    }
    out.push([prev[head], head, next[head]]);
    out
}

/// Rounds every corner of an outline by up to `r`.
#[must_use]
pub fn soft(p: &[[f64; 2]], r: f64) -> Vec<DVec2> {
    let q: Vec<DVec2> = p.iter().map(|a| v2(a[0], a[1])).collect();
    let n = q.len();
    if n < 3 {
        return q;
    }
    let mut out = Vec::with_capacity(n * 5);
    for i in 0..n {
        let (a, b, c) = (q[(i + n - 1) % n], q[i], q[(i + 1) % n]);
        let (da, dc) = (a.distance(b), c.distance(b));
        if da < 1e-12 || dc < 1e-12 {
            out.push(b);
            continue;
        }
        let (u, w) = ((a - b).normalize_or(DVec2::X), (c - b).normalize_or(DVec2::X));
        let turn = u.dot(w).clamp(-1.0, 1.0).acos();
        if !(1e-9..=PI - 0.15).contains(&turn) {
            out.push(b);
            continue;
        }
        let back = (r / (turn * 0.5).tan()).min(da * 0.45).min(dc * 0.45);
        if !back.is_finite() || back <= 0.0 {
            out.push(b);
            continue;
        }
        for k in 0..=4 {
            let t = f64::from(k) / 4.0;
            // a curve that leaves both sides evenly
            out.push((b + u * back) * (1.0 - t) * (1.0 - t) + b * 2.0 * t * (1.0 - t) + (b + w * back) * t * t);
        }
    }
    out
}

/// An outline drawn out from `lo` to `hi` with its edges broken by `cut`.
#[must_use]
pub fn milled(outline: &[DVec2], way: Way, lo: f64, hi: f64, cut: f64) -> PieceMesh {
    if outline.len() < 3 {
        return PieceMesh::default();
    }
    let mut p = outline.to_vec();
    if area(&p) < 0.0 {
        p.reverse();
    }
    let n = p.len();
    // outward at every side and, mitred, at every corner
    let side: Vec<DVec2> = (0..n).map(|i| { let d = (p[(i + 1) % n] - p[i]).normalize_or(DVec2::X); v2(d.y, -d.x) }).collect();
    let inner: Vec<DVec2> = (0..n).map(|i| { let (a, b) = (side[(i + n - 1) % n], side[i]); let m = (a + b).normalize_or(b); p[i] - m * (cut / m.dot(b).max(0.4)) }).collect();
    let at = |q: DVec2, h: f64| match way { Way::Across => v3(h, q.y, q.x), Way::Along => v3(q.x, q.y, h), Way::Up => v3(q.x, h, q.y) };
    let to = |q: DVec2, h: f64| at(q, h);
    // the first two mirror the outline
    let flip = way != Way::Along;
    let mut m = PieceMesh::default();
    let tri = |m: &mut PieceMesh, a: u32, b: u32, c: u32| m.indices.extend(if flip { [a, c, b] } else { [a, b, c] });
    let mut run = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        let long = p[i].distance(p[j]);
        // round where the outline turns gently
        let near = |a: DVec2, b: DVec2| if a.dot(b) > 0.80 { (a + b).normalize() } else { b };
        let (ni, nj) = (near(side[(i + n - 1) % n], side[i]), near(side[j], side[i]));
        for (h0, h1, q0, q1, up, edge) in [(lo + cut, hi - cut, &p, &p, 0.0, 0.0), (hi - cut, hi, &p, &inner, 1.0, RUBBED), (lo, lo + cut, &inner, &p, -1.0, RUBBED)] {
            if h1 - h0 < 1e-9 {
                continue;
            }
            let tilt = |s: DVec2| to(s, up).normalize();
            let a = put(&mut m, at(q0[i], h0), tilt(ni), v2(run, h0), edge);
            let b = put(&mut m, at(q0[j], h0), tilt(nj), v2(run + long, h0), edge);
            let c = put(&mut m, at(q1[j], h1), tilt(nj), v2(run + long, h1), edge);
            let d = put(&mut m, at(q1[i], h1), tilt(ni), v2(run, h1), edge);
            tri(&mut m, a, b, c);
            tri(&mut m, a, c, d);
        }
        run += long;
    }
    let cuts = ears(&inner);
    for (h, up) in [(hi, 1.0), (lo, -1.0)] {
        let base = m.vertices.len() as u32;
        for q in &inner {
            put(&mut m, at(*q, h), to(DVec2::ZERO, up), *q, 0.0);
        }
        for [a, b, c] in &cuts {
            let t = [*a, *b, *c].map(|i| i as u32 + base);
            if up > 0.0 { tri(&mut m, t[0], t[1], t[2]) } else { tri(&mut m, t[0], t[2], t[1]) }
        }
    }
    m
}

/// A box with broken edges.
#[must_use]
pub fn block(lo: DVec3, hi: DVec3, cut: f64) -> PieceMesh {
    milled(&[v2(lo.z, lo.y), v2(hi.z, lo.y), v2(hi.z, hi.y), v2(lo.z, hi.y)], Way::Across, lo.x, hi.x, cut)
}

/// A line of (along, radius) turned round an axis from `at` along `d`; corners stay sharp.
#[must_use]
pub fn turned(line: &[[f64; 2]], at: DVec3, d: DVec3, sides: usize) -> PieceMesh {
    let d = d.normalize();
    let x = d.cross(if d.y.abs() > 0.9 { DVec3::X } else { DVec3::Y }).normalize();
    let y = d.cross(x);
    let mut m = PieceMesh::default();
    let out: Vec<DVec2> = line.windows(2).map(|w| { let t = v2(w[1][0] - w[0][0], w[1][1] - w[0][1]).normalize_or(DVec2::X); v2(-t.y, t.x) }).collect();
    let mut run = 0.0;
    for (i, w) in line.windows(2).enumerate() {
        let near = |k: Option<&DVec2>| k.filter(|a| a.dot(out[i]) > 0.80).map_or(out[i], |a| (*a + out[i]).normalize());
        let (n0, n1) = (near(i.checked_sub(1).and_then(|k| out.get(k))), near(out.get(i + 1)));
        let long = v2(w[1][0] - w[0][0], w[1][1] - w[0][1]).length();
        // short slanted bits are broken edges
        let edge = if long < 0.0022 && out[i].x.abs() > 0.25 && out[i].y.abs() > 0.25 { RUBBED } else { 0.0 };
        let base = m.vertices.len() as u32;
        for k in 0..=sides {
            let a = TAU * k as f64 / sides as f64;
            let r = x * a.cos() + y * a.sin();
            for (q, n, v) in [(w[0], n0, run), (w[1], n1, run + long)] {
                put(&mut m, at + d * q[0] + r * q[1], (d * n.x + r * n.y).normalize_or(d), v2(a * q[1].max(0.004), v), edge);
            }
        }
        for k in 0..sides as u32 {
            let q = [0, 1, 3, 2].map(|o| base + k * 2 + o);
            m.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
        }
        run += long;
    }
    m
}

/// A smooth skin over closed rings, with flat ends.
#[must_use]
pub fn lofted(rings: &[Vec<DVec3>]) -> PieceMesh {
    skinned(rings, true)
}

/// A smooth skin over closed rings, open at both ends, as cloth is.
#[must_use]
pub fn sleeve(rings: &[Vec<DVec3>]) -> PieceMesh {
    skinned(rings, false)
}

fn skinned(rings: &[Vec<DVec3>], ends: bool) -> PieceMesh {
    if rings.len() < 2 || rings[0].len() < 3 || rings.iter().any(|r| r.len() != rings[0].len()) {
        return PieceMesh::default();
    }
    let (nr, nc) = (rings.len(), rings[0].len());
    let mut m = PieceMesh::default();
    let mid = |r: &[DVec3]| r.iter().sum::<DVec3>() / r.len() as f64;
    let mut run = 0.0;
    let slope = |i: usize, k: usize| {
        let across = rings[i][(k + 1) % nc] - rings[i][(k + nc - 1) % nc];
        across.cross(rings[(i + 1).min(nr - 1)][k] - rings[i.saturating_sub(1)][k])
    };
    // the rings all run one way round, so the whole skin says which side is out; a flat one could not
    // say it corner by corner
    let out: f64 = (0..nr).flat_map(|i| (0..nc).map(move |k| (i, k))).map(|(i, k)| slope(i, k).dot(rings[i][k] - mid(&rings[i]))).sum();
    for i in 0..nr {
        if i > 0 {
            run += mid(&rings[i]).distance(mid(&rings[i - 1]));
        }
        let mut round = 0.0;
        for j in 0..=nc {
            let k = j % nc;
            if j > 0 {
                round += rings[i][k].distance(rings[i][j - 1]);
            }
            let n = (slope(i, k) * out.signum()).normalize_or(DVec3::Y);
            put(&mut m, rings[i][k], n, v2(round, run), 0.0);
        }
    }
    let w = nc as u32 + 1;
    let faces_out = |m: &PieceMesh, a: u32, b: u32, c: u32| {
        let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
        let n = |i: u32| DVec3::from(m.vertices[i as usize].normal.map(f64::from));
        (p(b) - p(a)).cross(p(c) - p(a)).dot(n(a) + n(b) + n(c)) > 0.0
    };
    for i in 0..nr as u32 - 1 {
        for j in 0..nc as u32 {
            let (a, b, c, d) = (i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j);
            for [a, b, c] in [[a, b, c], [a, c, d]] {
                let t = if faces_out(&m, a, b, c) { [a, b, c] } else { [a, c, b] };
                m.indices.extend(t);
            }
        }
    }
    for (r, next) in [(0, 1), (nr - 1, nr - 2)].into_iter().filter(|_| ends) {
        let c = mid(&rings[r]);
        let face: DVec3 = (0..nc).map(|k| (rings[r][k] - c).cross(rings[r][(k + 1) % nc] - c)).sum();
        let n = (face * out.signum() * if r == 0 { -1.0 } else { 1.0 }).try_normalize().unwrap_or_else(|| (c - mid(&rings[next])).normalize_or(DVec3::Y));
        let c = put(&mut m, mid(&rings[r]), n, DVec2::ZERO, 0.0);
        for q in &rings[r] {
            put(&mut m, *q, n, v2(q.x, q.z), 0.0);
        }
        for j in 0..nc as u32 {
            let (a, b) = (c + 1 + j, c + 1 + (j + 1) % nc as u32);
            let t = if faces_out(&m, c, a, b) { [c, a, b] } else { [c, b, a] };
            m.indices.extend(t);
        }
    }
    m
}

/// A ring of a rounded box: `w` and `h` half its size along `x` and `y`, `e` how square (2 is an
/// ellipse).
#[must_use]
pub fn ring(at: DVec3, x: DVec3, y: DVec3, w: f64, h: f64, e: f64, n: usize) -> Vec<DVec3> {
    (0..n)
        .map(|k| {
            let (s, c) = (TAU * (k as f64 + 0.5) / n as f64).sin_cos();
            let p = 2.0 / e;
            at + x * (w * c.signum() * c.abs().powf(p)) + y * (h * s.signum() * s.abs().powf(p))
        })
        .collect()
}

/// A bar as wide as `x` and `t` thick, its edges round, bent along a line of (z, y).
#[must_use]
pub fn bent(line: &[DVec2], x: [f64; 2], t: f64) -> PieceMesh {
    let n = line.len();
    if n < 2 {
        return PieceMesh::default();
    }
    let rings: Vec<Vec<DVec3>> = (0..n)
        .map(|i| {
            let d = (line[(i + 1).min(n - 1)] - line[i.saturating_sub(1)]).normalize_or(DVec2::X);
            ring(v3((x[0] + x[1]) * 0.5, line[i].y, line[i].x), DVec3::X, v3(0.0, d.x, -d.y), (x[1] - x[0]) * 0.5, t * 0.5, 4.0, 16)
        })
        .collect();
    lofted(&rings)
}

/// The outline of an arc or a line through a few points, eased.
#[must_use]
pub fn eased(p: &[[f64; 2]], each: usize) -> Vec<DVec2> {
    if p.is_empty() {
        return Vec::new();
    }
    let q: Vec<DVec2> = p.iter().map(|a| v2(a[0], a[1])).collect();
    if q.len() == 1 || each == 0 {
        return q;
    }
    let g = |i: isize| q[i.clamp(0, q.len() as isize - 1) as usize];
    let mut out = Vec::with_capacity((q.len() - 1) * each + 1);
    for i in 0..q.len() as isize - 1 {
        let (a, b, c, d) = (g(i - 1), g(i), g(i + 1), g(i + 2));
        for k in 0..each {
            let t = k as f64 / each as f64;
            out.push(0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t));
        }
    }
    out.push(q[q.len() - 1]);
    out
}

/// A skin over closed outlines of (x, y) at heights z whose lengthwise ridges stay sharp, with
/// flat ends. The outlines run against the clock seen from +Z; `edge` tells for each point
/// whether it lies on a ground edge.
#[must_use]
pub fn ridged(rings: &[(f64, Vec<DVec2>)], edge: &[f64]) -> PieceMesh {
    if rings.len() < 2 || rings[0].1.len() < 3 {
        return PieceMesh::default();
    }
    let nc = rings[0].1.len();
    let mut m = PieceMesh::default();
    for k in 0..nc {
        let j = (k + 1) % nc;
        let first = m.vertices.len() as u32;
        for (i, (z, r)) in rings.iter().enumerate() {
            let (a, b) = (&rings[i.saturating_sub(1)], &rings[(i + 1).min(rings.len() - 1)]);
            let d = r[j] - r[k];
            // where a strip ends in a point it keeps the way it faced
            let d = if d.length() < 1e-5 { a.1[j] - a.1[k] } else { d };
            for q in [k, j] {
                let along = v3(b.1[q].x - a.1[q].x, b.1[q].y - a.1[q].y, b.0 - a.0);
                let n = v3(d.x, d.y, 0.0).cross(along).normalize_or(DVec3::Y);
                put(&mut m, v3(r[q].x, r[q].y, *z), n, v2(if q == k { 0.0 } else { d.length() }, *z), edge[q] as f32);
            }
        }
        for i in 0..rings.len() as u32 - 1 {
            let (a, b, c, d) = (first + i * 2, first + i * 2 + 1, first + i * 2 + 3, first + i * 2 + 2);
            m.indices.extend([a, b, c, a, c, d]);
        }
    }
    for (end, up) in [(0, -1.0), (rings.len() - 1, 1.0)] {
        let (z, r) = &rings[end];
        if area(r) < 1e-8 {
            continue;
        }
        let first = m.vertices.len() as u32;
        for p in r {
            put(&mut m, v3(p.x, p.y, *z), DVec3::Z * up, *p, 0.0);
        }
        for t in ears(r) {
            let [a, b, c] = t.map(|i| first + i as u32);
            m.indices.extend(if up > 0.0 { [a, b, c] } else { [a, c, b] });
        }
    }
    m
}

/// Turned over at x = 0.
#[must_use]
pub fn mirrored(mut m: PieceMesh) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos[0] = -v.pos[0];
        v.normal[0] = -v.normal[0];
    }
    m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six times its volume, positive when it faces out.
    fn volume(m: &PieceMesh) -> f64 {
        let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
        m.indices.chunks_exact(3).map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2])))).sum::<f64>()
    }

    #[test]
    fn shapes_face_out_and_hold_their_volume() {
        let l = [v2(0.0, 0.0), v2(2.0, 0.0), v2(2.0, 1.0), v2(1.0, 1.0), v2(1.0, 2.0), v2(0.0, 2.0)];
        for way in [Way::Across, Way::Along, Way::Up] {
            let v = volume(&milled(&l, way, -0.5, 0.5, 0.0)) / 6.0;
            assert!((v - 3.0).abs() < 1e-4, "{way:?} {v}");
            assert!(volume(&milled(&l, way, -0.5, 0.5, 0.05)) / 6.0 > 2.8);
        }
        let c = volume(&turned(&[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], DVec3::ZERO, DVec3::Z, 64)) / 6.0;
        assert!((c - PI).abs() < 0.02, "{c}");
        let r: Vec<Vec<DVec3>> = (0..4).map(|i| ring(v3(0.0, 0.0, f64::from(i)), DVec3::X, DVec3::Y, 1.0, 1.0, 2.0, 32)).collect();
        let e = volume(&lofted(&r)) / 6.0;
        assert!((e - 3.0 * PI).abs() < 0.1, "{e}");
        for m in [milled(&l, Way::Across, 0.0, 1.0, 0.02), turned(&[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], DVec3::ZERO, DVec3::Z, 12), lofted(&r), mirrored(lofted(&r))] {
            for t in m.indices.chunks_exact(3) {
                let p = [t[0], t[1], t[2]].map(|i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)));
                let n = (p[1] - p[0]).cross(p[2] - p[0]);
                assert!(n.length() < 1e-9 || n.normalize().dot(DVec3::from(m.vertices[t[0] as usize].normal.map(f64::from))) > 0.2);
            }
        }
    }

    #[test]
    fn guards_handle_degenerate_and_large_nonconvex_inputs() {
        assert!(ears(&[]).is_empty());
        assert!(ears(&[v2(0.0, 0.0), v2(1.0, 0.0)]).is_empty());
        assert_eq!(ears(&[v2(0.0, 0.0), v2(1.0, 0.0), v2(0.0, 1.0)]).len(), 1);
        assert!(lofted(&[]).indices.is_empty());
        assert!(sleeve(&[vec![DVec3::ZERO; 4]]).indices.is_empty());
        assert!(eased(&[], 5).is_empty());
        assert_eq!(eased(&[[1.0, 2.0]], 5), vec![v2(1.0, 2.0)]);
        assert_eq!(eased(&[[0.0, 0.0], [1.0, 1.0]], 0).len(), 2);
        // Duplicate vertices in soft() must never produce NaNs.
        let s = soft(&[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 0.1);
        assert!(!s.is_empty() && s.iter().all(|p| p.is_finite()));
        // 400-vertex concave star polygon triangulates with exact area parity.
        let n = 400usize;
        let star: Vec<DVec2> = (0..n)
            .map(|i| {
                let a = TAU * i as f64 / n as f64;
                let r = if i % 2 == 0 { 2.0 } else { 1.1 };
                v2(r * a.cos(), r * a.sin())
            })
            .collect();
        let t0 = std::time::Instant::now();
        let tris = ears(&star);
        let dt = t0.elapsed();
        println!("ears({n}): {:.3} ms ({} tris)", dt.as_secs_f64() * 1e3, tris.len());
        assert_eq!(tris.len(), n - 2);
        let tri_area: f64 = tris.iter().map(|&[a, b, c]| cross(star[a], star[b], star[c]) * 0.5).sum();
        assert!((tri_area - area(&star)).abs() < 1e-9, "{tri_area} vs {}", area(&star));
    }
}
