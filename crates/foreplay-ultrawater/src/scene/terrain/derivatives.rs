//! Port of Gelatin's `computeSurfaceDerivatives` (`@gelatin/engine/geom`,
//! `src/geom/derivatives.mjs`, MIT (c) 2026 Ian Cadle) and the helpers it
//! needs (`weldVertices` from `src/geom/util.mjs`, `computeBounds` from
//! `src/core/math.mjs`). Curvature (attr 0, bright on convex edges) and cavity
//! AO (attr 1, dark in crevices) from Meyer et al. (2003) cotangent mean
//! curvature, dihedral extrema and a two-ring horizon probe.
//!
//! This is the deterministic JS path. In the browser `main.js` loads
//! `meshlet.wasm`, which registers a WASM runner for the same function; its
//! output is not guaranteed bit-identical (our parity fixtures are dumped with
//! the JS path, as node runs it).

use super::js;

/// `clamp(v, lo, hi)` from `@gelatin/engine/core`.
#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    js::min(js::max(v, lo), hi)
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// JS `x | 0` of a finite double (ToInt32).
#[inline]
fn to_i32(x: f64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let t = x.trunc();
    if t.abs() < 2147483648.0 { t as i32 } else { (t.rem_euclid(4294967296.0) as u32) as i32 }
}

/// `computeBounds(positions)`: centre and radius (only what `weldVertices` reads).
fn compute_bounds(positions: &[f32]) -> ([f64; 3], f64) {
    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let finite = |p: &[f32]| p.iter().all(|v| v.is_finite());
    for p in positions.chunks_exact(3) {
        if !finite(p) {
            continue;
        }
        for k in 0..3 {
            let v = p[k] as f64;
            if v < mn[k] {
                mn[k] = v;
            }
            if v > mx[k] {
                mx[k] = v;
            }
        }
    }
    if !mn[0].is_finite() {
        return ([0.0; 3], 0.0);
    }
    let c = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
    let mut r2 = 0.0f64;
    for p in positions.chunks_exact(3) {
        if !finite(p) {
            continue;
        }
        let (dx, dy, dz) = (p[0] as f64 - c[0], p[1] as f64 - c[1], p[2] as f64 - c[2]);
        let d = dx * dx + dy * dy + dz * dz;
        if d > r2 {
            r2 = d;
        }
    }
    (c, r2.sqrt())
}

/// `weldVertices(positions, tolScale = 2e-5)`: spatial-hash weld. Returns
/// `(vToWeld, wPos, wCount)`.
pub fn weld_vertices(positions: &[f32]) -> (Vec<i32>, Vec<f64>, usize) {
    let v_count = positions.len() / 3;
    let (center, radius) = compute_bounds(positions);
    let scale = js::max(radius, 1e-4);
    let eps = js::max(scale * 2e-5, 1e-7);
    let eps2 = eps * eps;
    let inv_cell = if eps > 0.0 { 1.0 / eps } else { 1e7 };
    let mut cap = 16usize;
    while cap < v_count * 2 {
        cap <<= 1;
    }
    let mask = (cap - 1) as i32;
    let mut head = vec![-1i32; cap];
    let mut next = vec![0i32; v_count];
    let mut wq = vec![[0i32; 3]; v_count];
    let mut w_pos = vec![0.0f64; v_count * 3];
    let mut v_to_weld = vec![0i32; v_count];
    let mut w_count = 0usize;
    let hash = |q: [i32; 3]| (q[0].wrapping_mul(73856093) ^ q[1].wrapping_mul(19349663) ^ q[2].wrapping_mul(83492791)) & mask;
    for v in 0..v_count {
        let (x, y, z) = (positions[v * 3] as f64, positions[v * 3 + 1] as f64, positions[v * 3 + 2] as f64);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            v_to_weld[v] = -1;
            continue;
        }
        let g = [to_i32(((x - center[0]) * inv_cell).floor()), to_i32(((y - center[1]) * inv_cell).floor()), to_i32(((z - center[2]) * inv_cell).floor())];
        let find = |q: [i32; 3], head: &[i32], next: &[i32], wq: &[[i32; 3]], w_pos: &[f64]| -> i32 {
            let mut wid = head[hash(q) as usize];
            while wid >= 0 {
                let w = wid as usize;
                if wq[w] == q {
                    let o = w * 3;
                    let (dx, dy, dz) = (w_pos[o] - x, w_pos[o + 1] - y, w_pos[o + 2] - z);
                    if dx * dx + dy * dy + dz * dz <= eps2 {
                        return wid;
                    }
                }
                wid = next[w];
            }
            -1
        };
        let mut wid = find(g, &head, &next, &wq, &w_pos);
        if wid < 0 && eps > 0.0 {
            'outer: for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        wid = find([g[0].wrapping_add(dx), g[1].wrapping_add(dy), g[2].wrapping_add(dz)], &head, &next, &wq, &w_pos);
                        if wid >= 0 {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if wid < 0 {
            let h = hash(g) as usize;
            let w = w_count;
            w_count += 1;
            wq[w] = g;
            w_pos[w * 3] = x;
            w_pos[w * 3 + 1] = y;
            w_pos[w * 3 + 2] = z;
            next[w] = head[h];
            head[h] = w as i32;
            wid = w as i32;
        }
        v_to_weld[v] = wid;
    }
    (v_to_weld, w_pos, w_count)
}

/// `analyzeSurface(positions, indices)` result (the fields the derivatives read).
struct Analysis {
    v_to_weld: Vec<i32>,
    w_pos: Vec<f64>,
    w_count: usize,
    w_norm: Vec<f64>,
    row_ptr: Vec<i32>,
    col_idx: Vec<i32>,
    a_mixed: Vec<f64>,
    mean_curv: Vec<f64>,
    max_convex: Vec<f32>,
    max_concave: Vec<f32>,
}

/// `analyzeSurface(positions, indices)`: welded CSR 1-rings, angle-weighted
/// normals, cotangent Laplacian, mixed Voronoi areas and dihedral extrema.
fn analyze_surface(positions: &[f32], indices: &[u32]) -> Analysis {
    let (v_to_weld, w_pos, w_count) = weld_vertices(positions);
    let t_count = indices.len() / 3;
    let max_e = (t_count * 3).max(1);
    let mut e_cap = 16usize;
    while e_cap < max_e * 2 {
        e_cap <<= 1;
    }
    let e_mask = (e_cap - 1) as i32;
    let mut e_head = vec![-1i32; e_cap];
    let mut e_lo = vec![0i32; max_e];
    let mut e_hi = vec![0i32; max_e];
    let mut e_next = vec![0i32; max_e];
    let mut e_count = vec![0u8; max_e];
    let mut e_n = vec![[0.0f32; 3]; max_e];
    let mut e_a = vec![0i32; max_e];
    let mut num_edges = 0usize;
    let mut deg = vec![0i32; w_count];
    let mut w_norm = vec![0.0f64; w_count * 3];
    let mut cot_lap = vec![0.0f64; w_count * 3];
    let mut a_mixed = vec![0.0f64; w_count];
    let mut angle_sum = vec![0.0f64; w_count];
    let mut max_convex = vec![0.0f32; w_count];
    let mut max_concave = vec![0.0f32; w_count];

    let pi = std::f64::consts::PI;
    for t in indices.chunks_exact(3) {
        let (w0, w1, w2) = (v_to_weld[t[0] as usize], v_to_weld[t[1] as usize], v_to_weld[t[2] as usize]);
        if w0 == w1 || w1 == w2 || w2 == w0 {
            continue;
        }
        let (w0, w1, w2) = (w0 as usize, w1 as usize, w2 as usize);
        let (p0, p1, p2) = (w0 * 3, w1 * 3, w2 * 3);
        let (ax, ay, az) = (w_pos[p0], w_pos[p0 + 1], w_pos[p0 + 2]);
        let (bx, by, bz) = (w_pos[p1], w_pos[p1 + 1], w_pos[p1 + 2]);
        let (cx, cy, cz) = (w_pos[p2], w_pos[p2 + 1], w_pos[p2 + 2]);
        let (e01x, e01y, e01z) = (bx - ax, by - ay, bz - az);
        let (e02x, e02y, e02z) = (cx - ax, cy - ay, cz - az);
        let fnx = e01y * e02z - e01z * e02y;
        let fny = e01z * e02x - e01x * e02z;
        let fnz = e01x * e02y - e01y * e02x;
        let two_a = js::hypot3(fnx, fny, fnz);
        if !(two_a > 1e-20) {
            continue;
        }
        let inv = 1.0 / two_a;
        let (ux, uy, uz) = (fnx * inv, fny * inv, fnz * inv);
        let (e12x, e12y, e12z) = (cx - bx, cy - by, cz - bz);
        let l01sq = e01x * e01x + e01y * e01y + e01z * e01z;
        let l02sq = e02x * e02x + e02y * e02y + e02z * e02z;
        let l12sq = e12x * e12x + e12y * e12y + e12z * e12z;
        let (l01, l02, l12) = (l01sq.sqrt(), l02sq.sqrt(), l12sq.sqrt());
        let dot0 = e01x * e02x + e01y * e02y + e01z * e02z;
        let dot1 = -(e01x * e12x + e01y * e12y + e01z * e12z);
        let dot2 = e02x * e12x + e02y * e12y + e02z * e12z;
        let ang0 = clamp(dot0 / (l01 * l02), -1.0, 1.0).acos();
        let ang1 = clamp(dot1 / (l01 * l12), -1.0, 1.0).acos();
        let ang2 = js::max(0.0, pi - ang0 - ang1);
        angle_sum[w0] += ang0;
        angle_sum[w1] += ang1;
        angle_sum[w2] += ang2;
        for (p, a) in [(p0, ang0), (p1, ang1), (p2, ang2)] {
            w_norm[p] += ux * a;
            w_norm[p + 1] += uy * a;
            w_norm[p + 2] += uz * a;
        }
        let cot0 = clamp(dot0 * inv, -1e4, 1e4);
        let cot1 = clamp(dot1 * inv, -1e4, 1e4);
        let cot2 = clamp(dot2 * inv, -1e4, 1e4);
        if dot0 >= 0.0 && dot1 >= 0.0 && dot2 >= 0.0 {
            a_mixed[w0] += 0.125 * (l01sq * cot2 + l02sq * cot1);
            a_mixed[w1] += 0.125 * (l12sq * cot0 + l01sq * cot2);
            a_mixed[w2] += 0.125 * (l02sq * cot1 + l12sq * cot0);
        } else {
            let area = two_a * 0.5;
            if dot0 < 0.0 {
                a_mixed[w0] += area * 0.5;
                a_mixed[w1] += area * 0.25;
                a_mixed[w2] += area * 0.25;
            } else if dot1 < 0.0 {
                a_mixed[w1] += area * 0.5;
                a_mixed[w0] += area * 0.25;
                a_mixed[w2] += area * 0.25;
            } else {
                a_mixed[w2] += area * 0.5;
                a_mixed[w0] += area * 0.25;
                a_mixed[w1] += area * 0.25;
            }
        }
        let e12 = [e12x, e12y, e12z];
        let e02 = [e02x, e02y, e02z];
        let e01 = [e01x, e01y, e01z];
        for k in 0..3 {
            cot_lap[p1 + k] -= cot0 * e12[k];
            cot_lap[p2 + k] += cot0 * e12[k];
        }
        for k in 0..3 {
            cot_lap[p0 + k] -= cot1 * e02[k];
            cot_lap[p2 + k] += cot1 * e02[k];
        }
        for k in 0..3 {
            cot_lap[p0 + k] -= cot2 * e01[k];
            cot_lap[p1 + k] += cot2 * e01[k];
        }

        let mut add_edge = |a: usize, b: usize, opp: usize| {
            let (lo, hi) = if a < b { (a as i32, b as i32) } else { (b as i32, a as i32) };
            let eh = (lo.wrapping_mul(73856093) ^ hi.wrapping_mul(19349663)) & e_mask;
            let mut eid = e_head[eh as usize];
            while eid >= 0 && (e_lo[eid as usize] != lo || e_hi[eid as usize] != hi) {
                eid = e_next[eid as usize];
            }
            if eid < 0 {
                let e = num_edges;
                num_edges += 1;
                e_lo[e] = lo;
                e_hi[e] = hi;
                e_next[e] = e_head[eh as usize];
                e_head[eh as usize] = e as i32;
                e_count[e] = 1;
                e_n[e] = [ux as f32, uy as f32, uz as f32];
                e_a[e] = a as i32;
                deg[lo as usize] += 1;
                deg[hi as usize] += 1;
            } else {
                let e = eid as usize;
                e_count[e] = e_count[e].saturating_add(1);
                let (pnx, pny, pnz) = (e_n[e][0] as f64, e_n[e][1] as f64, e_n[e][2] as f64);
                let angle = clamp(pnx * ux + pny * uy + pnz * uz, -1.0, 1.0).acos();
                if angle > 1e-4 {
                    let pa = e_a[e] as usize * 3;
                    let po = opp * 3;
                    let side = (w_pos[po] - w_pos[pa]) * pnx + (w_pos[po + 1] - w_pos[pa + 1]) * pny + (w_pos[po + 2] - w_pos[pa + 2]) * pnz;
                    let target = if side <= 0.0 { &mut max_convex } else { &mut max_concave };
                    if angle > target[a] as f64 {
                        target[a] = angle as f32;
                    }
                    if angle > target[b] as f64 {
                        target[b] = angle as f32;
                    }
                }
            }
        };
        add_edge(w0, w1, w2);
        add_edge(w1, w2, w0);
        add_edge(w2, w0, w1);
    }

    let mut row_ptr = vec![0i32; w_count + 1];
    for w in 0..w_count {
        row_ptr[w + 1] = row_ptr[w] + deg[w];
    }
    let mut col_idx = vec![0i32; row_ptr[w_count] as usize];
    let mut cursor: Vec<i32> = row_ptr[..w_count].to_vec();
    let mut boundary = vec![0u8; w_count];
    for e in 0..num_edges {
        let (lo, hi) = (e_lo[e] as usize, e_hi[e] as usize);
        col_idx[cursor[lo] as usize] = hi as i32;
        cursor[lo] += 1;
        col_idx[cursor[hi] as usize] = lo as i32;
        cursor[hi] += 1;
        if e_count[e] == 1 {
            boundary[lo] = 1;
            boundary[hi] = 1;
        }
    }

    let mut mean_curv = vec![0.0f64; w_count];
    for w in 0..w_count {
        let o = w * 3;
        let len = js::hypot3(w_norm[o], w_norm[o + 1], w_norm[o + 2]);
        if len > 0.0 {
            let inv = 1.0 / len;
            w_norm[o] *= inv;
            w_norm[o + 1] *= inv;
            w_norm[o + 2] *= inv;
        } else {
            w_norm[o] = 0.0;
            w_norm[o + 1] = 1.0;
            w_norm[o + 2] = 0.0;
        }
        let am = a_mixed[w];
        if am > 1e-24 {
            mean_curv[w] = (cot_lap[o] * w_norm[o] + cot_lap[o + 1] * w_norm[o + 1] + cot_lap[o + 2] * w_norm[o + 2]) / (4.0 * am);
        }
    }
    Analysis { v_to_weld, w_pos, w_count, w_norm, row_ptr, col_idx, a_mixed, mean_curv, max_convex, max_concave }
}

/// `computeSurfaceDerivatives(positions, normals, indices)` (no existing
/// attributes, default options): `vCount x [curvature, cavityAO, wind = 0, thickness = 1]`.
pub fn compute_surface_derivatives(positions: &[f32], normals: Option<&[f32]>, indices: &[u32]) -> Vec<f32> {
    let v_count = positions.len() / 3;
    let mut out = vec![0.0f32; v_count * 4];
    if v_count == 0 {
        return out;
    }
    let a = analyze_surface(positions, indices);
    let pi = std::f64::consts::PI;
    let mut w_curv = vec![0.0f32; a.w_count];
    let mut w_ao = vec![0.0f32; a.w_count];
    let mut stamp = vec![0i32; a.w_count];
    for w in 0..a.w_count {
        let (start, end) = (a.row_ptr[w] as usize, a.row_ptr[w + 1] as usize);
        let deg = end - start;
        if deg == 0 {
            w_curv[w] = 0.0;
            w_ao[w] = 1.0;
            continue;
        }
        let o = w * 3;
        let (px, py, pz) = (a.w_pos[o], a.w_pos[o + 1], a.w_pos[o + 2]);
        let (nx, ny, nz) = (a.w_norm[o], a.w_norm[o + 1], a.w_norm[o + 2]);
        let tag = w as i32 + 1;
        stamp[w] = tag;
        let (mut horizon_occ, mut horizon_samples, mut convex_dot_sum) = (0.0f64, 0u32, 0.0f64);
        for idx in start..end {
            let nb = a.col_idx[idx] as usize;
            stamp[nb] = tag;
            let no = nb * 3;
            let (dx, dy, dz) = (a.w_pos[no] - px, a.w_pos[no + 1] - py, a.w_pos[no + 2] - pz);
            let dist = js::hypot3(dx, dy, dz);
            if dist < 1e-9 {
                continue;
            }
            let proj = (dx * nx + dy * ny + dz * nz) / dist;
            if proj > 0.0 {
                horizon_occ += proj;
            } else {
                convex_dot_sum += -proj;
            }
            horizon_samples += 1;
        }
        let (mut occ2, mut samples2) = (0.0f64, 0u32);
        if deg <= 16 {
            for idx in start..end {
                let nb = a.col_idx[idx] as usize;
                let (s2, e2) = (a.row_ptr[nb] as usize, a.row_ptr[nb + 1] as usize);
                let mut count = 0;
                for j in s2..e2 {
                    let nb2 = a.col_idx[j] as usize;
                    if stamp[nb2] == tag {
                        continue;
                    }
                    stamp[nb2] = tag;
                    let no = nb2 * 3;
                    let (dx, dy, dz) = (a.w_pos[no] - px, a.w_pos[no + 1] - py, a.w_pos[no + 2] - pz);
                    let dist = js::hypot3(dx, dy, dz);
                    if dist < 1e-9 {
                        continue;
                    }
                    let proj = (dx * nx + dy * ny + dz * nz) / dist;
                    if proj > 0.0 {
                        occ2 += proj;
                    }
                    samples2 += 1;
                    count += 1;
                    if count >= 6 {
                        break;
                    }
                }
            }
        }
        let inv_n = if horizon_samples > 0 { 1.0 / horizon_samples as f64 } else { 0.0 };
        let cot_proj = a.mean_curv[w] * js::max(a.a_mixed[w], 1e-24).sqrt();
        let dihedral_convex = a.max_convex[w] as f64 / (pi * 0.65);
        let dihedral_concave = a.max_concave[w] as f64 / (pi * 0.65);
        let lap_convex = js::max(0.0, cot_proj) * 1.45;
        let mean_convex = (convex_dot_sum * inv_n) * 1.15;
        let raw_curv = js::max_of(&[dihedral_convex, lap_convex, mean_convex * 0.85]);
        w_curv[w] = clamp01(raw_curv / (0.55 + raw_curv * 0.55)) as f32;
        let occ1 = if horizon_samples > 0 { horizon_occ / horizon_samples as f64 } else { 0.0 };
        let occ2n = if samples2 > 0 { occ2 / samples2 as f64 } else { occ1 };
        let lap_concave = js::max(0.0, -cot_proj);
        let total = js::max(dihedral_concave * 0.72, occ1 * 1.35 + occ2n * 0.55 + lap_concave * 0.45);
        w_ao[w] = clamp01(1.0 - js::min(0.92, total * 0.85)) as f32;
    }
    for v in 0..v_count {
        let wid = a.v_to_weld[v];
        let o = v * 4;
        if wid < 0 {
            // JS reads `wCurvature[-1]` (undefined -> NaN); non-finite input only.
            out[o] = f32::NAN;
            out[o + 1] = f32::NAN;
            out[o + 3] = 1.0;
            continue;
        }
        let wid = wid as usize;
        let mut curv = w_curv[wid] as f64;
        let ao = w_ao[wid] as f64;
        if let Some(n) = normals {
            if n.len() >= (v + 1) * 3 {
                let wo = wid * 3;
                let dot = n[v * 3] as f64 * a.w_norm[wo] + n[v * 3 + 1] as f64 * a.w_norm[wo + 1] + n[v * 3 + 2] as f64 * a.w_norm[wo + 2];
                if dot < 0.96 && a.max_convex[wid] >= a.max_concave[wid] {
                    curv = js::max(curv, clamp01((1.0 - dot) * 2.4));
                }
            }
        }
        out[o] = clamp01(curv) as f32;
        out[o + 1] = clamp01(ao) as f32;
        out[o + 2] = 0.0;
        out[o + 3] = 1.0;
    }
    out
}
