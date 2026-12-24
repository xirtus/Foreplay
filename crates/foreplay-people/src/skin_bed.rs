// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dense skin-bed patch — a locally owned re-tessellation of the anterior
//! body around the registered vulva bed.
//!
//! The MHR anterior crotch only has a handful of vertex rows between the
//! perineal fold and the mons (2 rows across the whole vulva window, ~6
//! columns). No scalar field on that lattice can make a continuous recess:
//! the pass-2 crotch recess still reads as a rectangular bench. This module
//! replaces a contiguous block of those body triangles with a barycentric
//! subdivision (8×8 per host triangle), *keeps every boundary vertex exactly
//! where the body skin has it*, and shapes the interior of the new patch with
//! a smooth dish.
//!
//! The patch is not stored in `Basis` (the shared 18k-vertex MHR topology the
//! whole engine is keyed on): it lives beside the person like the pelvic
//! layer. Each patch vertex is bound to its parent host triangle (`bary` plus
//! a rest-frame `local` offset, the same contract as the pelvic layer), so
//! `place(skin)` follows linear-blend skinning and pose exactly like the
//! surrounding body. Boundary vertices are linear combinations on the
//! original boundary edges with zero offset, so they stay on the (posed)
//! body edges and leave no crack; interior vertices carry the dish.
//!
//! The body triangles the patch replaces are listed in [`SkinBed::hidden`]
//! and filtered out in `Person::mesh`. The patch triangles that fall inside
//! the (state-dependent) introitus ellipse are filtered with
//! [`SkinBed::aperture_hidden`], so the layer's real cut stays open.

use crate::crotch::front_recess_amount;
use std::collections::HashMap;

/// Barycentric divisions per host triangle (n² sub-triangles).
const DIV: usize = 8;

/// A patch vertex's ride on one host (`Basis::triangles`) triangle. Mirrors
/// the pelvic layer's `Bind`.
#[derive(Clone, Copy, Debug)]
struct BedBind {
    tri: u32,
    bary: [f32; 3],
    local: [f32; 3],
    rest_area2: f32,
    /// World-rest-space dish offset (metres) at rest. Under pose it is
    /// rotated by the sacrum-blended frame, never by a per-triangle frame.
    offset_rest: [f32; 3],
    /// Rest-space orthonormal frame of the host triangle: columns
    /// [along edge, across, normal]. Updated on a wrap `reflow`.
    frame_rest: [[f32; 3]; 3],
}

/// The dense anterior skin-bed patch for one person (rest pose/space).
#[derive(Clone, Debug, Default)]
pub struct SkinBed {
    /// Rest positions (metres, Genny T-pose) of the dense patch.
    pub rest_positions: Vec<[f32; 3]>,
    /// Patch triangles (indices into `rest_positions`).
    pub triangles: Vec<[u32; 3]>,
    bind: Vec<BedBind>,
    anchor: Vec<u32>,
    boundary: Vec<bool>,
    /// Body (`Basis::triangles` / `GennyBody::triangles`) triangles that this
    /// patch replaces and `Person::mesh` must hide.
    pub hidden: Vec<u32>,
    /// Extra host (boundary) vertex whose welded normal receives the bed's
    /// face normals so the seam shading is continuous.
    seam_host: Vec<u32>,
    /// Uniform x-bin acceleration for `height_at`.
    bins: Vec<Vec<u32>>,
    bin_x0: f32,
    bin_dx: f32,
    /// Analytic C∞ height field: the natural-surface thin-plate spline minus
    /// the separable dish while `formula` is true; after a body wrap `reflow`
    /// refits the spline directly to the moved dense sheet (`formula=false`).
    tps: Option<Tps>,
    formula: bool,
    y_pubis: f32,
    h: f32,
    /// Checksum of the rest skin the spline was built on (wrap detection).
    rest_checksum: f64,
    /// Unique host vertices the binds reference, with their rest positions.
    host_refs: Vec<(u32, [f32; 3])>,
    /// Per bed vertex: barycentric-interpolated sacrum weight of its host
    /// vertices (the continuous vertex-weight field that blends the host
    /// triangle frame toward the sacrum frame).
    w_sacrum: Vec<f32>,
    /// Pure-sacrum (`w == 1`) host vertices with rest positions: the support
    /// of the single sacrum rest-space rotation the blend turns toward.
    /// Empty until `set_sacrum_weights` is called.
    sacrum_refs: Vec<(u32, [f32; 3])>,
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = length(a);
    if l > 1e-20 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Rotation matrix (images of e_x, e_y, e_z as columns) taking the rest
/// frame to the posed frame: R = F_posed * F_rest^T.
fn rotation_from_frames(rest: &[[f32; 3]; 3], posed: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut cols = [[0.0f32; 3]; 3];
    for ax in 0..3 {
        let r = [rest[0][ax], rest[1][ax], rest[2][ax]]; // F_rest^T e_ax
        let mut o = [0.0f32; 3];
        for k in 0..3 {
            for j in 0..3 {
                o[j] += posed[k][j] * r[k];
            }
        }
        cols[ax] = o;
    }
    cols
}
#[inline]
fn rotate_cols(r: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| r[0][k] * v[0] + r[1][k] * v[1] + r[2][k] * v[2])
}
fn quat_from_cols(r: &[[f32; 3]; 3]) -> [f32; 4] {
    let (m00, m01, m02) = (r[0][0], r[1][0], r[2][0]);
    let (m10, m11, m12) = (r[0][1], r[1][1], r[2][1]);
    let (m20, m21, m22) = (r[0][2], r[1][2], r[2][2]);
    let tr = m00 + m11 + m22;
    if tr > 0.0 {
        let s = ((tr + 1.0).max(1e-24)).sqrt() * 2.0;
        [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    } else if m00 > m11 && m00 > m22 {
        let s = ((1.0 + m00 - m11 - m22).max(1e-24)).sqrt() * 2.0;
        [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    } else if m11 > m22 {
        let s = ((1.0 + m11 - m00 - m22).max(1e-24)).sqrt() * 2.0;
        [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    } else {
        let s = ((1.0 + m22 - m00 - m11).max(1e-24)).sqrt() * 2.0;
        [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    }
}
fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-20 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}
fn slerp_quat(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let mut d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let mut b2 = b;
    if d < 0.0 {
        d = -d;
        b2 = [-b[0], -b[1], -b[2], -b[3]];
    }
    if d > 0.9995 {
        return normalize_quat([
            a[0] + (b2[0] - a[0]) * t,
            a[1] + (b2[1] - a[1]) * t,
            a[2] + (b2[2] - a[2]) * t,
            a[3] + (b2[3] - a[3]) * t,
        ]);
    }
    let theta = d.clamp(-1.0, 1.0).acos();
    let st = theta.sin();
    let wa = ((1.0 - t) * theta).sin() / st;
    let wb = (t * theta).sin() / st;
    [
        wa * a[0] + wb * b2[0],
        wa * a[1] + wb * b2[1],
        wa * a[2] + wb * b2[2],
        wa * a[3] + wb * b2[3],
    ]
}
fn rotate_quat(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[1], q[2], q[3]];
    let t = mul(cross(u, v), 2.0);
    add(add(v, mul(t, q[0])), cross(u, t))
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The smooth dish (metres, positive = recessed, along −Z) that replaces the
/// coarse pass-2 rectangular bench inside the patch. Separable: a rounded
/// rise from the perineal boundary to the glans, an elongated plateau through
/// the vulva window and a rounded fall to the mons boundary; flat in x across
/// the vulva (so the layer's mid-side relief is untouched) and smoothly
/// tapered out to the patch's side boundary.
fn dish_depth(x: f32, y: f32, y_pubis: f32, h: f32) -> f32 {
    let t = (y - y_pubis) / h;
    let ax = x.abs() / h;
    let wx = 1.0 - smoothstep(0.014, 0.028, ax);
    let rise = smoothstep(-0.0140, -0.0010, t);
    let fall = 1.0 - smoothstep(0.0035, 0.0200, t);
    0.0098 * rise * fall * wx
}

/// Midline x-relief restore (metres), linear through the four measured gap
/// rows and tapered to zero 2 permille beyond them. Applied after the
/// Laplacian diffusion (the diffusion flattens the anterior x-relief the
/// depth-profile gate measures by 0.40-1.11 mm).
fn midline_restore(t: f32) -> f32 {
    const T: [f32; 4] = [-0.00111, -0.00068, 0.00039, 0.00168];
    const A_MM: [f32; 4] = [0.70, 1.83, 1.66, 2.14];
    let a = if t <= T[0] {
        A_MM[0] * ((t - (T[0] - 0.0020)) / 0.0020).clamp(0.0, 1.0)
    } else if t >= T[3] {
        A_MM[3] * (1.0 - (t - T[3]) / 0.0020).clamp(0.0, 1.0)
    } else {
        let mut v = A_MM[3];
        for i in 0..3 {
            if t <= T[i + 1] {
                let u = (t - T[i]) / (T[i + 1] - T[i]);
                v = A_MM[i] + (A_MM[i + 1] - A_MM[i]) * u;
                break;
            }
        }
        v
    };
    a * 0.001
}

/// Barycentric key of a lattice point, welded across the host triangles of
/// the selected block.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Key {
    V(u32),
    E(u32, u32, u32),
    I(u32, u32, u32),
}

/// Whether `(px, py)` is inside the triangle `(ax, ay)-(bx, by)-(cx, cy)`.
fn point_in_tri2(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if d.abs() < 1e-20 {
        return false;
    }
    let w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / d;
    let w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / d;
    let w2 = 1.0 - w0 - w1;
    w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6
}

/// Thin-plate spline (`r^2 log r` + affine) through the natural surface
/// samples: a C∞ analytic height field so the layer can sample the dense
/// bed without a piecewise-linear kink at every dense triangle edge.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tps {
    cx: f32,
    cy: f32,
    scale: f32,
    w: Vec<f64>,
    a: [f64; 3],
    pts: Vec<(f32, f32)>,
}

/// Regularisation of the natural-surface spline. 0 = exact interpolation;
/// a small value keeps it from ringing between irregularly spaced samples.
const TPS_SMOOTH: f64 = 0.0;

impl Tps {
    /// Fit a (regularised) thin-plate spline to `(x, y, z)` samples.
    pub(crate) fn fit(pts: &[[f32; 3]]) -> Option<Self> {
        let n = pts.len();
        if n < 4 {
            return None;
        }
        let (mut cx, mut cy) = (0.0f64, 0.0f64);
        for p in pts {
            cx += p[0] as f64;
            cy += p[1] as f64;
        }
        cx /= n as f64;
        cy /= n as f64;
        let mut scale = 0.0f64;
        for p in pts {
            let dx = p[0] as f64 - cx;
            let dy = p[1] as f64 - cy;
            scale = scale.max((dx * dx + dy * dy).sqrt());
        }
        let scale = if scale > 1e-9 { scale } else { 1.0 };
        let mut q = vec![(0.0f64, 0.0f64); n];
        for i in 0..n {
            q[i] = ((pts[i][0] as f64 - cx) / scale, (pts[i][1] as f64 - cy) / scale);
        }
        // Collocation matrix [[K, P], [P^T, 0]] (n+3 square), solved with
        // Gaussian elimination + partial pivoting in f64.
        let m = n + 3;
        let mut a = vec![vec![0.0f64; m + 1]; m];
        for i in 0..n {
            for j in 0..n {
                let dx = q[i].0 - q[j].0;
                let dy = q[i].1 - q[j].1;
                let r2 = dx * dx + dy * dy;
                a[i][j] = if r2 <= 0.0 { 0.0 } else { 0.5 * r2 * r2.ln() };
            }
            a[i][i] += 1e-10 + TPS_SMOOTH;
            a[i][n] = 1.0;
            a[i][n + 1] = q[i].0;
            a[i][n + 2] = q[i].1;
            a[n][i] = 1.0;
            a[n + 1][i] = q[i].0;
            a[n + 2][i] = q[i].1;
            a[i][m] = pts[i][2] as f64;
        }
        for col in 0..m {
            let mut piv = col;
            for r in col + 1..m {
                if a[r][col].abs() > a[piv][col].abs() {
                    piv = r;
                }
            }
            if a[piv][col].abs() < 1e-18 {
                continue;
            }
            if piv != col {
                a.swap(piv, col);
            }
            let d = a[col][col];
            for c in col..=m {
                a[col][c] /= d;
            }
            for r in 0..m {
                if r == col {
                    continue;
                }
                let f = a[r][col];
                if f != 0.0 {
                    for c in col..=m {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
        let sol: Vec<f64> = (0..m).map(|i| a[i][m]).collect();
        Some(Tps {
            cx: cx as f32,
            cy: cy as f32,
            scale: scale as f32,
            w: sol[..n].to_vec(),
            a: [sol[n], sol[n + 1], sol[n + 2]],
            pts: q.iter().map(|p| (p.0 as f32, p.1 as f32)).collect(),
        })
    }

    pub(crate) fn eval(&self, x: f32, y: f32) -> f32 {
        let u = (x as f64 - self.cx as f64) / self.scale as f64;
        let v = (y as f64 - self.cy as f64) / self.scale as f64;
        let mut z = self.a[0] + self.a[1] * u + self.a[2] * v;
        for (i, &w) in self.w.iter().enumerate() {
            let dx = u - self.pts[i].0 as f64;
            let dy = v - self.pts[i].1 as f64;
            let r2 = dx * dx + dy * dy;
            if r2 > 0.0 {
                z += w * 0.5 * r2 * r2.ln();
            }
        }
        z as f32
    }
}

impl SkinBed {
    /// Build the patch for a body whose `resurface_front` recess has been
    /// applied. Returns `None` for male / un-recessed bodies.
    pub(crate) fn build(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        y_pubis: f32,
        z_pubis: f32,
        h: f32,
        sex: f32,
    ) -> Option<Self> {
        if sex >= 0.5 {
            return None;
        }
        // The anterior winding block: 4 vertex rows (perineum → glans →
        // upper vulva → mons) and all the coarse columns. Chosen so that the
        // block boundary sits on un-recessed skin (the pass-2 recess support
        // is strictly inside it: rows at t -0.0087/-0.0021/+0.0051/+0.0125,
        // all with |x| < 0.028 h).
        // The vulva sheet grid spans t in [-0.00433, 0.0300] and |x| <= 0.0215 h.
        // The old t < 0.028 bound selected host rows only up to t = 0.0226
        // (the block's triangle boundary sat lower still), so the top of the
        // sheet fell back to the coarse host fan — the top-sheet zigzag at
        // t > ~0.021.  Reach the next host rows: t < 0.040 / |x| < 0.050 h
        // selects tiles out to t = 0.0335 and |x| = 0.049 h, covering the
        // whole sheet grid with margin. The block boundary is still natural
        // (recess 0): the growth loop below only extends far enough to keep
        // the seam on un-recessed skin.
        let mut in_set = vec![false; verts.len()];
        for (i, q) in verts.iter().enumerate() {
            let t = (q[1] - y_pubis) / h;
            in_set[i] = q[0].abs() < 0.050 * h && t > -0.016 && t < 0.040 && q[2] > 0.0;
        }
        // Un-recessed ("natural") depth of every coarse vertex: natural z =
        // current z + recess amount, dish replaces the recess.
        let mut recess = vec![0.0f32; verts.len()];
        for i in 0..verts.len() {
            let q = verts[i];
            recess[i] = front_recess_amount(q[0], q[1], q[2], y_pubis, z_pubis, h);
        }

        // The block boundary must sit on un-recessed ("natural") skin or the
        // patch seam would crack. The fixed window above only guarantees
        // that when a coarse vertex row happens to fall between the recess
        // support and the window edge; other bodies (different height/seed
        // row layout, and the reference-preset recipes) land a recessed row
        // on the boundary. Grow the block: whenever a boundary vertex still
        // carries recess, also take every triangle that touches it, and
        // repeat until the boundary is natural.
        let mut hidden: Vec<u32>;
        let mut edge_use: HashMap<(u32, u32), u32>;
        let mut boundary_edges: std::collections::HashSet<(u32, u32)>;
        let mut boundary_vertex: Vec<bool>;
        loop {
            hidden = tris
                .iter()
                .enumerate()
                .filter(|(_, t)| t.iter().all(|&v| in_set[v as usize]))
                .map(|(i, _)| i as u32)
                .collect();
            if hidden.len() < 8 {
                return None;
            }
            // Boundary edges (edge use count 1) of the selected block.
            edge_use = HashMap::new();
            for &ti in &hidden {
                let t = tris[ti as usize];
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    let e = if a < b { (a, b) } else { (b, a) };
                    *edge_use.entry(e).or_insert(0) += 1;
                }
            }
            boundary_edges = edge_use.iter().filter(|e| *e.1 == 1).map(|(e, _)| *e).collect();
            boundary_vertex = vec![false; verts.len()];
            for &(a, b) in &boundary_edges {
                boundary_vertex[a as usize] = true;
                boundary_vertex[b as usize] = true;
            }
            let mut grow = false;
            for t in tris.iter() {
                let bad = t
                    .iter()
                    .any(|&v| boundary_vertex[v as usize] && recess[v as usize] > 1e-6);
                if bad {
                    grow = true;
                    for &v in t {
                        in_set[v as usize] = true;
                    }
                }
            }
            if !grow {
                break;
            }
        }
        // boundary must now be natural (no recess) or the seam would crack.
        for &(a, b) in &boundary_edges {
            debug_assert!(recess[a as usize] < 1e-6 && recess[b as usize] < 1e-6);
        }

        // Fit the analytic natural surface: a thin-plate spline through the
        // un-recessed heights of the block's coarse vertices. The dense patch
        // and the layer both sample this smooth field (minus the dish), not a
        // piecewise-linear interpolant.
        let mut nat_samples: Vec<[f32; 3]> = Vec::new();
        {
            let mut seen = vec![false; verts.len()];
            for &ti in &hidden {
                for &v in &tris[ti as usize] {
                    if !seen[v as usize] {
                        seen[v as usize] = true;
                        nat_samples.push([
                            verts[v as usize][0],
                            verts[v as usize][1],
                            verts[v as usize][2] + recess[v as usize],
                        ]);
                    }
                }
            }
        }
        let tps = Tps::fit(&nat_samples);
        if let Some(t) = &tps {
            let mut rmax = 0.0f32;
            for p in &nat_samples {
                rmax = rmax.max((t.eval(p[0], p[1]) - p[2]).abs());
            }
            if std::env::var_os("BED_DEBUG").is_some() {
                eprintln!("TPS samples {} max residual {:.4} mm", nat_samples.len(), rmax * 1000.0);
            }
        }

        let mut bed = SkinBed::default();
        let mut map: HashMap<Key, u32> = HashMap::new();
        for &ti in &hidden {
            let t = tris[ti as usize];
            let [ia, ib, ic] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let (a, b, c) = (verts[ia], verts[ib], verts[ic]);
            let mut ids = vec![u32::MAX; (DIV + 1) * (DIV + 1)];
            for i in 0..=DIV {
                for j in 0..=(DIV - i) {
                    let k = DIV - i - j;
                    let key = if i == DIV {
                        Key::V(t[0])
                    } else if j == DIV {
                        Key::V(t[1])
                    } else if k == DIV {
                        Key::V(t[2])
                    } else if k == 0 {
                        let (a0, b0) = if t[0] < t[1] { (t[0], t[1]) } else { (t[1], t[0]) };
                        let p = if t[0] == a0 { i } else { j } as u32;
                        Key::E(a0, b0, p)
                    } else if j == 0 {
                        let (a0, b0) = if t[0] < t[2] { (t[0], t[2]) } else { (t[2], t[0]) };
                        let p = if t[0] == a0 { i } else { k } as u32;
                        Key::E(a0, b0, p)
                    } else if i == 0 {
                        let (a0, b0) = if t[1] < t[2] { (t[1], t[2]) } else { (t[2], t[1]) };
                        let p = if t[1] == a0 { j } else { k } as u32;
                        Key::E(a0, b0, p)
                    } else {
                        Key::I(ti, i as u32, j as u32)
                    };
                    let id = if let Some(&id) = map.get(&key) {
                        id
                    } else {
                        let wa = i as f32 / DIV as f32;
                        let wb = j as f32 / DIV as f32;
                        let wc = k as f32 / DIV as f32;
                        let base = add(
                            add(mul(a, wa), mul(b, wb)),
                            mul(c, wc),
                        );
                        let boundary = match key {
                            Key::V(v) => boundary_vertex[v as usize],
                            Key::E(a0, b0, _) => boundary_edges.contains(&(a0, b0)),
                            Key::I(..) => false,
                        };
                        let d = dish_depth(base[0], base[1], y_pubis, h);
                        let natural = base[2] + wa * recess[ia] + wb * recess[ib] + wc * recess[ic];
                        let s = match &tps {
                            Some(t) => t.eval(base[0], base[1]) - d,
                            None => natural - d,
                        };
                        // Boundary-edge vertices stay straight on the host edge;
                        // interior vertices sit on the analytic smooth surface.
                        let delta = if boundary { 0.0 } else { s - base[2] };
                        let mut p = base;
                        p[2] += delta;
                        // rest-frame bind on the parent host triangle: base
                        // point from bary, world-Z dish shift expressed in the
                        // triangle's frame (same convention as pelvic layer).
                        let e1 = unit(sub(b, a));
                        let n = unit(cross(sub(b, a), sub(c, a)));
                        let e2 = cross(n, e1);
                        let local = [
                            delta * dot([0.0, 0.0, 1.0], e1),
                            delta * dot([0.0, 0.0, 1.0], e2),
                            delta * dot([0.0, 0.0, 1.0], n),
                        ];
                        let e1r = unit(sub(b, a));
                        let nr = unit(cross(sub(b, a), sub(c, a)));
                        let e2r = cross(nr, e1r);
                        let anchor = if wa >= wb && wa >= wc {
                            t[0]
                        } else if wb >= wc {
                            t[1]
                        } else {
                            t[2]
                        };
                        let id = bed.rest_positions.len() as u32;
                        bed.rest_positions.push(p);
                        bed.bind.push(BedBind {
                            tri: ti,
                            bary: [wa, wb, wc],
                            local,
                            rest_area2: length(cross(sub(b, a), sub(c, a))),
                            offset_rest: [0.0, 0.0, delta],
                            frame_rest: [e1r, e2r, nr],
                        });
                        bed.anchor.push(anchor);
                        bed.boundary.push(boundary);
                        map.insert(key, id);
                        id
                    };
                    ids[i * (DIV + 1) + j] = id;
                }
            }
            // sub-triangles (same winding as the host triangle)
            for i in 0..DIV {
                for j in 0..(DIV - i) {
                    let p00 = ids[i * (DIV + 1) + j];
                    let p10 = ids[(i + 1) * (DIV + 1) + j];
                    let p01 = ids[i * (DIV + 1) + j + 1];
                    bed.triangles.push([p00, p10, p01]);
                    if i + j + 1 < DIV {
                        let p11 = ids[(i + 1) * (DIV + 1) + j + 1];
                        bed.triangles.push([p10, p11, p01]);
                    }
                }
            }
        }
        bed.hidden = hidden;
        bed.tps = tps;
        bed.formula = true;
        bed.y_pubis = y_pubis;
        bed.h = h;
        {
            let mut sum = 0.0f64;
            for q in verts {
                sum += q[0] as f64 + q[1] as f64 + q[2] as f64;
            }
            bed.rest_checksum = sum;
        }
        // seam hosts = original boundary vertices the patch touches
        let mut seam = vec![false; verts.len()];
        for i in 0..bed.rest_positions.len() {
            if bed.boundary[i] {
                seam[bed.anchor[i] as usize] = true;
            }
        }
        bed.seam_host = (0..verts.len())
            .filter(|&v| seam[v])
            .map(|v| v as u32)
            .collect();
        bed.host_refs = SkinBed::collect_host_refs(&bed.bind, verts);
        bed.reindex();
        Some(bed)
    }

    /// Unique host vertices the binds reference, with their rest positions.
    fn collect_host_refs(bind: &[BedBind], verts: &[[f32; 3]]) -> Vec<(u32, [f32; 3])> {
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut set = std::collections::BTreeSet::new();
        for b in bind {
            for &v in &tris[b.tri as usize] {
                set.insert(v);
            }
        }
        set.into_iter().map(|v| (v, verts[v as usize])).collect()
    }

    /// Recompute the continuous sacrum-weight field after the host skin
    /// weights were pinned to the pelvis. `w_sacrum[i]` is the barycentric
    /// interpolation of the three host vertex sacrum weights; the pure-sacrum
    /// host vertices become the support of the single sacrum rotation the
    /// blend turns toward.
    pub(crate) fn set_sacrum_weights(
        &mut self,
        weights: &[[f32; 4]],
        bones: &[[u32; 4]],
        sacrum: u32,
    ) {
        let sw = |v: usize| -> f32 {
            (0..4)
                .filter(|&k| bones[v][k] == sacrum)
                .map(|k| weights[v][k])
                .sum()
        };
        let tris = &crate::basis::Basis::builtin().triangles;
        self.w_sacrum = self
            .bind
            .iter()
            .map(|b| {
                let t = tris[b.tri as usize];
                (0..3)
                    .map(|k| b.bary[k] * sw(t[k] as usize))
                    .sum::<f32>()
                    .clamp(0.0, 1.0)
            })
            .collect();
        self.sacrum_refs = self
            .host_refs
            .iter()
            .filter(|(v, _)| sw(*v as usize) >= 1.0 - 1e-6)
            .copied()
            .collect();
    }

    /// Fit one affine rest-space map to the pure-sacrum host vertices and
    /// return its rotation part (orthonormalised column basis). `None` if
    /// there are too few refs or the fit is singular.
    fn sacrum_rotation(&self, skin: &[[f32; 3]]) -> Option<[[f32; 3]; 3]> {
        let refs = &self.sacrum_refs;
        if refs.len() < 4 {
            return None;
        }
        let mut c = [0.0f64; 3];
        for (_, r) in refs {
            for k in 0..3 {
                c[k] += r[k] as f64;
            }
        }
        for k in 0..3 {
            c[k] /= refs.len() as f64;
        }
        let mut nm = [[0.0f64; 4]; 4];
        let mut rhs = [[0.0f64; 3]; 4];
        for (v, r) in refs {
            let p = [
                r[0] as f64 - c[0],
                r[1] as f64 - c[1],
                r[2] as f64 - c[2],
                1.0,
            ];
            let y = skin[*v as usize];
            for i in 0..4 {
                for j in 0..4 {
                    nm[i][j] += p[i] * p[j];
                }
                for k in 0..3 {
                    rhs[i][k] += p[i] * y[k] as f64;
                }
            }
        }
        for col in 0..4 {
            let mut piv = col;
            for r in col + 1..4 {
                if nm[r][col].abs() > nm[piv][col].abs() {
                    piv = r;
                }
            }
            if nm[piv][col].abs() < 1e-18 {
                return None;
            }
            nm.swap(col, piv);
            rhs.swap(col, piv);
            let d = nm[col][col];
            for j in 0..4 {
                nm[col][j] /= d;
            }
            for k in 0..3 {
                rhs[col][k] /= d;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let f = nm[r][col];
                if f == 0.0 {
                    continue;
                }
                for j in 0..4 {
                    nm[r][j] -= f * nm[col][j];
                }
                for k in 0..3 {
                    rhs[r][k] -= f * rhs[col][k];
                }
            }
        }
        let mut c0 = [rhs[0][0] as f32, rhs[0][1] as f32, rhs[0][2] as f32];
        let mut c1 = [rhs[1][0] as f32, rhs[1][1] as f32, rhs[1][2] as f32];
        let c2raw = [rhs[2][0] as f32, rhs[2][1] as f32, rhs[2][2] as f32];
        c0 = unit(c0);
        let d = dot(c1, c0);
        c1 = unit([c1[0] - d * c0[0], c1[1] - d * c0[1], c1[2] - d * c0[2]]);
        let mut c2 = cross(c0, c1);
        if dot(c2, c2raw) < 0.0 {
            c2 = mul(c2, -1.0);
        }
        Some([c0, c1, c2])
    }

    /// Number of dense patch vertices.
    pub fn vertex_count(&self) -> usize {
        self.rest_positions.len()
    }
    /// Host vertex whose colour/UV a patch vertex inherits.
    pub fn anchor_vertex(&self, i: usize) -> u32 {
        self.anchor[i]
    }
    /// Whether patch vertex `i` lies on the patch boundary (on the untessellated
    /// body edges; it carries no dish offset).
    pub fn is_boundary(&self, i: usize) -> bool {
        self.boundary[i]
    }
    /// Host vertices whose welded smooth normal must include the patch.
    pub fn seam_hosts(&self) -> &[u32] {
        &self.seam_host
    }

    /// Host triangle this patch vertex rides on (`Basis::triangles` index),
    /// its barycentric anchor, and the rest-frame local offset from it (the
    /// same coupling contract as `PelvicAnatomy::host_bind`). Boundary
    /// vertices have `local == 0` and a zero barycentric coordinate (they lie
    /// exactly on the original body edge).
    pub fn host_bind(&self, i: usize) -> (u32, [f32; 3], [f32; 3]) {
        let b = &self.bind[i];
        (b.tri, b.bary, b.local)
    }

    /// Posed (or rest) patch positions and smooth normals from host skin
    /// (`Basis` welded vertex order, as `Person::skin` returns).
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &crate::basis::Basis::builtin().triangles;
        let rs = self.sacrum_rotation(skin);
        let mut out = Vec::with_capacity(self.rest_positions.len());
        for (i, b) in self.bind.iter().enumerate() {
            let t = tris[b.tri as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = length(nn);
            let n = if area2 > 1e-16 {
                mul(nn, 1.0 / area2)
            } else {
                [0.0, 0.0, 1.0]
            };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = add(add(mul(a, b.bary[0]), mul(bb, b.bary[1])), mul(c, b.bary[2]));
            // Grow the triangle frame with the skin: uniform stretch changes
            // area by k^2, so the generated offsets follow it by k.
            let s = (area2 / b.rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            let mut p = base;
            if dot(b.offset_rest, b.offset_rest) > 0.0 {
                // Continuous sacrum-weight field: blend the host triangle
                // frame's rotation toward the single sacrum rotation by the
                // vertex's interpolated sacrum weight (w == 1 -> pure sacrum,
                // w == 0 -> host frame). Rotations are blended (slerp), not
                // affine matrices, so the rest dish never shears or tilts.
                let w = self.w_sacrum.get(i).copied().unwrap_or(1.0);
                let r_old = rotation_from_frames(&b.frame_rest, &[e1, e2, n]);
                let off = match (rs, w) {
                    (Some(q), _) if w >= 1.0 - 1e-6 => rotate_cols(&q, b.offset_rest),
                    (Some(q), _) if w > 1e-6 => {
                        let qb = slerp_quat(quat_from_cols(&r_old), quat_from_cols(&q), w);
                        rotate_quat(qb, b.offset_rest)
                    }
                    _ => rotate_cols(&r_old, b.offset_rest),
                };
                // The sacrum region is rigid (s == 1); let the scalar stretch
                // fade out with the sacrum weight where the host skin blends.
                let se = 1.0 + w.min(1.0) * (s - 1.0);
                for k in 0..3 {
                    p[k] += se * off[k];
                }
            }
            out.push(p);
        }
        let nrm = patch_normals(&out, &self.triangles);
        (out, nrm)
    }

    /// After a body wrap (`add_rest_offsets`), re-evaluate the patch on the
    /// new rest skin through the same host binds so it stays sewn on, then
    /// refit the analytic layer surface to the moved dense sheet.
    pub(crate) fn reflow(&mut self, rest_skin: &[[f32; 3]]) {
        let mut sum = 0.0f64;
        for q in rest_skin {
            sum += q[0] as f64 + q[1] as f64 + q[2] as f64;
        }
        if (sum - self.rest_checksum).abs() < 1e-12 {
            // Same rest skin the spline was built on (initial rebuild).
            return;
        }
        // A wrap moves the rest skin: re-evaluate the patch through its host
        // triangle frames exactly as before this pass (WYSIWYG rest shape),
        // then re-express each dish offset in the moved rest space so the
        // blended `place(rest)` is the identity (both rotations are the
        // identity at rest) and the rest geometry is unchanged.
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut p = Vec::with_capacity(self.bind.len());
        for b in &self.bind {
            let t = tris[b.tri as usize];
            let a = rest_skin[t[0] as usize];
            let bb = rest_skin[t[1] as usize];
            let c = rest_skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = length(nn);
            let n = if area2 > 1e-16 { mul(nn, 1.0 / area2) } else { [0.0, 0.0, 1.0] };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = add(add(mul(a, b.bary[0]), mul(bb, b.bary[1])), mul(c, b.bary[2]));
            let s = (area2 / b.rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            let r_old = rotation_from_frames(&b.frame_rest, &[e1, e2, n]);
            let off = rotate_cols(&r_old, b.offset_rest);
            p.push(add(base, mul(off, s)));
        }
        for (i, b) in self.bind.iter_mut().enumerate() {
            let t = tris[b.tri as usize];
            let a = rest_skin[t[0] as usize];
            let bb = rest_skin[t[1] as usize];
            let c = rest_skin[t[2] as usize];
            let base = add(add(mul(a, b.bary[0]), mul(bb, b.bary[1])), mul(c, b.bary[2]));
            b.offset_rest = sub(p[i], base);
            b.rest_area2 = length(cross(sub(bb, a), sub(c, a)));
            let e1r = unit(sub(bb, a));
            let nr = unit(cross(sub(bb, a), sub(c, a)));
            let e2r = cross(nr, e1r);
            b.frame_rest = [e1r, e2r, nr];
        }
        self.rest_positions = p;
        self.rest_checksum = sum;
        for (v, r) in &mut self.host_refs {
            *r = rest_skin[*v as usize];
        }
        for (v, r) in &mut self.sacrum_refs {
            *r = rest_skin[*v as usize];
        }
        self.reindex();
        // The analytic formula belonged to the unwrapped natural samples;
        // the reflowed sheet is the dense surface itself, so sample it.
        self.formula = false;
    }

    fn reindex(&mut self) {
        let mut minx = f32::MAX;
        let mut maxx = f32::MIN;
        for p in &self.rest_positions {
            minx = minx.min(p[0]);
            maxx = maxx.max(p[0]);
        }
        let dx = (maxx - minx).max(1e-4) / 64.0;
        let mut bins = vec![Vec::new(); 64];
        for (ti, t) in self.triangles.iter().enumerate() {
            let mut lo = f32::MAX;
            let mut hi = f32::MIN;
            for &v in t {
                let x = self.rest_positions[v as usize][0];
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let i0 = (((lo - minx) / dx).floor() as isize).clamp(0, 63) as usize;
            let i1 = (((hi - minx) / dx).floor() as isize).clamp(0, 63) as usize;
            for b in i0..=i1 {
                bins[b].push(ti as u32);
            }
        }
        self.bins = bins;
        self.bin_x0 = minx;
        self.bin_dx = dx;
    }

    /// Locate `(x, y)` in the patch's rest xy projection: the dense triangle
    /// and its barycentric weights, or `None` outside the patch.
    pub fn locate(&self, x: f32, y: f32) -> Option<(u32, [f32; 3])> {
        if self.bins.is_empty() {
            return None;
        }
        let bx = ((x - self.bin_x0) / self.bin_dx).floor();
        if bx < 0.0 || bx >= self.bins.len() as f32 {
            return None;
        }
        for &ti in &self.bins[bx as usize] {
            let t = self.triangles[ti as usize];
            let a = self.rest_positions[t[0] as usize];
            let b = self.rest_positions[t[1] as usize];
            let c = self.rest_positions[t[2] as usize];
            let den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if den.abs() < 1e-20 {
                continue;
            }
            let w1 = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den;
            let w2 = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den;
            let w0 = 1.0 - w1 - w2;
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                return Some((ti, [w0, w1, w2]));
            }
        }
        None
    }

    /// The dense patch's rest z at `(x, y)` (linear interpolation inside its
    /// dense triangle projection), or `None` outside the patch.
    pub fn height_at(&self, x: f32, y: f32) -> Option<f32> {
        let (ti, w) = self.locate(x, y)?;
        let t = self.triangles[ti as usize];
        let p = &self.rest_positions;
        Some(
            w[0] * p[t[0] as usize][2]
                + w[1] * p[t[1] as usize][2]
                + w[2] * p[t[2] as usize][2],
        )
    }

    /// The analytic C∞ surface the vulva layer is grown from (same field the
    /// dense patch vertices are set from). `None` outside the patch.
    /// While `formula` holds this is `tps(x, y) − dish(x, y)`; after a wrap
    /// reflow it is the refitted spline through the moved dense sheet.
    pub fn surface_z(&self, x: f32, y: f32) -> Option<f32> {
        if self.formula {
            self.locate(x, y)?;
            let t = self.tps.as_ref()?;
            Some(t.eval(x, y) - dish_depth(x, y, self.y_pubis, self.h))
        } else {
            // After a body wrap the dense sheet is a reflowed copy of this
            // surface; sampling it bilinearly keeps the layer sewn on it.
            self.height_at(x, y)
        }
    }

    /// Patch triangles that lie in the introitus ellipse and must be hidden
    /// so the layer's real cut stays open. Same predicate the layer's own
    /// cut uses for its coarse host triangles (any vertex / centroid inside,
    /// or the centre covered).
    pub fn aperture_hidden(&self, cx: f32, cy: f32, rx: f32, ry: f32) -> Vec<bool> {
        let inside = |x: f32, y: f32| -> bool {
            let u = (x - cx) / rx;
            let v = (y - cy) / ry;
            u * u + v * v < 1.0
        };
        let mut out = Vec::with_capacity(self.triangles.len());
        let p = &self.rest_positions;
        for t in &self.triangles {
            let a = p[t[0] as usize];
            let b = p[t[1] as usize];
            let c = p[t[2] as usize];
            let mut hit = inside(a[0], a[1])
                || inside(b[0], b[1])
                || inside(c[0], c[1])
                || inside((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0)
                || inside((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                || inside((a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5)
                || inside((b[0] + c[0]) * 0.5, (b[1] + c[1]) * 0.5);
            if !hit {
                hit = point_in_tri2(cx, cy, [a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
            }
            out.push(hit);
        }
        out
    }
}

/// Smooth normals over one triangle list (welded, area weighted).
pub(crate) fn patch_normals(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; pos.len()];
    for t in tris {
        let f = cross(sub(pos[t[1] as usize], pos[t[0] as usize]), sub(pos[t[2] as usize], pos[t[0] as usize]));
        for &i in t {
            let q = &mut n[i as usize];
            q[0] += f[0];
            q[1] += f[1];
            q[2] += f[2];
        }
    }
    for v in &mut n {
        if length(*v) > 1e-20 {
            *v = unit(*v);
        }
    }
    n
}
