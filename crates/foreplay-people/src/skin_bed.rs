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
    #[allow(dead_code)]
    rest_area2: f32,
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
    /// Unique coarse host vertex IDs referenced by `hidden` triangles.
    host_verts: Vec<u32>,
    /// For each entry in `host_verts`, its sorted deduplicated 1-ring host
    /// neighbors and rest edge vectors `rest[u] - rest[v]` (for Horn SO(3)).
    host_rings: Vec<Vec<(u32, [f64; 3])>>,
    /// For each entry in `host_verts`, whether the host vertex is pinned to
    /// the sacrum (weight >= 0.999). Sacrum-pure vertices use the shared rigid
    /// `sacrum_refs` SO(3) rotation so femur motion in 1-ring neighbors cannot
    /// leak onto the vulva rim.
    host_sacrum: Vec<bool>,
    /// All sacrum-pure host vertices in `host_verts` with their rest positions.
    sacrum_refs: Vec<(u32, [f64; 3])>,
    /// Compact indices into `host_verts` for each bed vertex's parent triangle.
    tri_hosts: Vec<[u32; 3]>,
    /// World-space rest offset `p - base` for each bed vertex (`[0,0,0]` on
    /// boundary vertices; `[0,0,delta]` at build time; refreshed on `reflow`).
    local_world: Vec<[f32; 3]>,
    /// Checksum of the rest skin the spline was built on (wrap detection).
    rest_checksum: f64,
}

const MAT3_ID: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Solve Horn's 4x4 symmetric Davenport K-matrix from cross-covariance `b`
/// (`B = sum d_posed * d_rest^T`) into a proper rotation matrix in SO(3).
fn horn_so3_from_cov(b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let scale = b
        .iter()
        .flat_map(|r| r.iter())
        .map(|&x| x * x)
        .sum::<f64>()
        .sqrt();
    if scale < 1e-18 {
        return MAT3_ID;
    }
    // Symmetric Davenport 4x4 matrix K for q = (w, x, y, z) maximizing trace(R(q)^T B).
    let [sxx, sxy, sxz] = b[0];
    let [syx, syy, syz] = b[1];
    let [szx, szy, szz] = b[2];
    let mut k = [
        [sxx + syy + szz, szy - syz, sxz - szx, syx - sxy],
        [szy - syz, sxx - syy - szz, sxy + syx, sxz + szx],
        [sxz - szx, sxy + syx, -sxx + syy - szz, syz + szy],
        [syx - sxy, sxz + szx, syz + szy, -sxx - syy + szz],
    ];
    let mut vecs = [
        [1.0f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // Max-pivot Jacobi eigendecomposition (converges to <1e-14 in <= 15 sweeps).
    for _ in 0..24 {
        let (mut p, mut q) = (0usize, 1usize);
        let mut max_off = 0.0f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let v = k[i][j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 * scale {
            break;
        }
        let app = k[p][p];
        let aqq = k[q][q];
        let apq = k[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        k[p][p] = app - t * apq;
        k[q][q] = aqq + t * apq;
        k[p][q] = 0.0;
        k[q][p] = 0.0;
        for r in 0..4 {
            if r != p && r != q {
                let krp = k[r][p];
                let krq = k[r][q];
                k[r][p] = c * krp - s * krq;
                k[p][r] = k[r][p];
                k[r][q] = s * krp + c * krq;
                k[q][r] = k[r][q];
            }
        }
        for r in 0..4 {
            let vrp = vecs[r][p];
            let vrq = vecs[r][q];
            vecs[r][p] = c * vrp - s * vrq;
            vecs[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    for i in 1..4 {
        if k[i][i] > k[best][best] {
            best = i;
        }
    }
    let qw = vecs[0][best];
    let qx = vecs[1][best];
    let qy = vecs[2][best];
    let qz = vecs[3][best];
    let ql = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    if ql < 1e-18 {
        return MAT3_ID;
    }
    let (w, x, y, z) = (qw / ql, qx / ql, qy / ql, qz / ql);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Best-fit proper rotation `R in SO(3)` minimizing `sum |d_posed - R * d_rest|^2`
/// over a single host vertex's 1-ring neighbors.
fn horn_so3(ring: &[(u32, [f64; 3])], v_pos: [f32; 3], skin: &[[f32; 3]]) -> [[f64; 3]; 3] {
    if ring.len() < 2 {
        return MAT3_ID;
    }
    let vx = v_pos[0] as f64;
    let vy = v_pos[1] as f64;
    let vz = v_pos[2] as f64;
    let mut b = [[0.0f64; 3]; 3];
    for &(u, dr) in ring {
        let up = skin[u as usize];
        let dp = [up[0] as f64 - vx, up[1] as f64 - vy, up[2] as f64 - vz];
        for r in 0..3 {
            for c in 0..3 {
                b[r][c] += dp[r] * dr[c];
            }
        }
    }
    horn_so3_from_cov(b)
}

/// Best-fit proper rotation `R in SO(3)` over a centered point cloud (used for
/// the shared rigid sacrum island so zero femur rotation can leak into it).
fn horn_so3_cloud(refs: &[(u32, [f64; 3])], skin: &[[f32; 3]]) -> [[f64; 3]; 3] {
    let n = refs.len();
    if n < 3 {
        return MAT3_ID;
    }
    let inv = 1.0 / n as f64;
    let mut cr = [0.0f64; 3];
    let mut cp = [0.0f64; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        for k in 0..3 {
            cr[k] += r[k];
            cp[k] += p[k] as f64;
        }
    }
    for k in 0..3 {
        cr[k] *= inv;
        cp[k] *= inv;
    }
    let mut b = [[0.0f64; 3]; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        let dp = [p[0] as f64 - cp[0], p[1] as f64 - cp[1], p[2] as f64 - cp[2]];
        let dr = [r[0] - cr[0], r[1] - cr[1], r[2] - cr[2]];
        for row in 0..3 {
            for col in 0..3 {
                b[row][col] += dp[row] * dr[col];
            }
        }
    }
    horn_so3_from_cov(b)
}

#[inline]
fn mat3_mul_vec3(m: &[[f64; 3]; 3], v: [f32; 3]) -> [f64; 3] {
    let (x, y, z) = (v[0] as f64, v[1] as f64, v[2] as f64);
    [
        m[0][0] * x + m[0][1] * y + m[0][2] * z,
        m[1][0] * x + m[1][1] * y + m[1][2] * z,
        m[2][0] * x + m[2][1] * y + m[2][2] * z,
    ]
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
    let rise = smoothstep(-0.0140, -0.0010, t);
    let fall = 1.0 - smoothstep(0.0035, 0.0200, t);
    let core = rise * fall;
    // Do not multiply the vertical rise/fall by a fixed x window: that drew
    // a rectangular amphitheatre around the vulva.  Narrow the lateral
    // feather continuously as the dish fades vertically so its support is a
    // rounded leaf.  At full depth (the calibrated clit rows) this is the
    // original window, widened slightly at the outer tail; at the top/bottom
    // tips the feather contracts with the amplitude.
    let half = core.sqrt().max(1e-4);
    let wx = 1.0 - smoothstep(0.014 * half, 0.032 * half, ax);
    0.0098 * core * wx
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
        // Build unique coarse host vertices and their full 1-ring rest edge vectors
        // so `place()` can compute continuous per-vertex SO(3) frames across the
        // sacrum/femur weight boundary.
        let mut host_verts: Vec<u32> = Vec::new();
        {
            let mut seen = vec![false; verts.len()];
            for &ti in &hidden {
                for &v in &tris[ti as usize] {
                    if !seen[v as usize] {
                        seen[v as usize] = true;
                        host_verts.push(v);
                    }
                }
            }
            host_verts.sort_unstable();
        }
        let mut host_slot: HashMap<u32, usize> = HashMap::with_capacity(host_verts.len());
        for (idx, &v) in host_verts.iter().enumerate() {
            host_slot.insert(v, idx);
        }
        let mut adj_raw: Vec<Vec<u32>> = vec![Vec::new(); host_verts.len()];
        for t in tris.iter() {
            for k in 0..3 {
                let v = t[k];
                if let Some(&slot) = host_slot.get(&v) {
                    let u1 = t[(k + 1) % 3];
                    let u2 = t[(k + 2) % 3];
                    if u1 != v {
                        adj_raw[slot].push(u1);
                    }
                    if u2 != v {
                        adj_raw[slot].push(u2);
                    }
                }
            }
        }
        let mut host_rings: Vec<Vec<(u32, [f64; 3])>> = Vec::with_capacity(host_verts.len());
        for (slot, mut nbrs) in adj_raw.into_iter().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            let v = verts[host_verts[slot] as usize];
            let ring = nbrs
                .into_iter()
                .map(|u| {
                    let up = verts[u as usize];
                    (
                        u,
                        [
                            up[0] as f64 - v[0] as f64,
                            up[1] as f64 - v[1] as f64,
                            up[2] as f64 - v[2] as f64,
                        ],
                    )
                })
                .collect();
            host_rings.push(ring);
        }
        bed.host_sacrum = vec![false; host_verts.len()];
        bed.sacrum_refs = Vec::new();
        bed.host_verts = host_verts;
        bed.host_rings = host_rings;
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
                        });
                        bed.anchor.push(anchor);
                        bed.boundary.push(boundary);
                        bed.tri_hosts.push([
                            host_slot[&t[0]] as u32,
                            host_slot[&t[1]] as u32,
                            host_slot[&t[2]] as u32,
                        ]);
                        bed.local_world.push([0.0, 0.0, delta]);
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
        bed.reindex();
        Some(bed)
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

    /// Updates the sacrum-pure vertex mask after bone weights are pinned so
    /// sacrum-pure host vertices share one rigid `SO(3)` rotation with zero
    /// femur rotation leak from neighboring 1-ring vertices.
    pub(crate) fn set_sacrum_mask(&mut self, sacrum_pure: &[bool], rest_skin: &[[f32; 3]]) {
        self.host_sacrum.clear();
        self.sacrum_refs.clear();
        self.host_sacrum.reserve(self.host_verts.len());
        for &v in &self.host_verts {
            let is_sacrum = sacrum_pure.get(v as usize).copied().unwrap_or(false);
            self.host_sacrum.push(is_sacrum);
            if is_sacrum {
                let p = rest_skin[v as usize];
                self.sacrum_refs.push((v, [p[0] as f64, p[1] as f64, p[2] as f64]));
            }
        }
    }

    fn vertex_rotations(&self, skin: &[[f32; 3]]) -> Vec<[[f64; 3]; 3]> {
        let use_sacrum = self.sacrum_refs.len() >= 3;
        let r_sacrum = if use_sacrum {
            horn_so3_cloud(&self.sacrum_refs, skin)
        } else {
            MAT3_ID
        };
        self.host_verts
            .iter()
            .zip(&self.host_rings)
            .enumerate()
            .map(|(k, (&v, ring))| {
                if use_sacrum && self.host_sacrum.get(k).copied().unwrap_or(false) {
                    r_sacrum
                } else {
                    horn_so3(ring, skin[v as usize], skin)
                }
            })
            .collect()
    }

    /// Posed (or rest) patch positions and smooth normals from host skin
    /// (`Basis` welded vertex order, as `Person::skin` returns).
    ///
    /// Uses continuous per-host-vertex `SO(3)` rotations (shared rigid Horn
    /// `SO(3)` on sacrum-pure vertices so zero femur motion leaks onto the
    /// vulva rim, and local 1-ring Horn `SO(3)` on non-sacrum vertices),
    /// barycentrically interpolated inside each host triangle. Shared coarse
    /// edges evaluate identically from both adjacent triangles. Boundary
    /// vertices keep zero offset so the patch remains welded to the host edge.
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &crate::basis::Basis::builtin().triangles;
        let rots = self.vertex_rotations(skin);
        let mut out = Vec::with_capacity(self.rest_positions.len());
        for i in 0..self.bind.len() {
            let b = &self.bind[i];
            let t = tris[b.tri as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let mut p = add(add(mul(a, b.bary[0]), mul(bb, b.bary[1])), mul(c, b.bary[2]));
            let lw = self.local_world[i];
            if !self.boundary[i] {
                let lwl = (lw[0] as f64 * lw[0] as f64
                    + lw[1] as f64 * lw[1] as f64
                    + lw[2] as f64 * lw[2] as f64)
                    .sqrt();
                if lwl > 1e-12 {
                    let th = self.tri_hosts[i];
                    let d0 = mat3_mul_vec3(&rots[th[0] as usize], lw);
                    let d1 = mat3_mul_vec3(&rots[th[1] as usize], lw);
                    let d2 = mat3_mul_vec3(&rots[th[2] as usize], lw);
                    let (wa, wb, wc) = (b.bary[0] as f64, b.bary[1] as f64, b.bary[2] as f64);
                    let mut d = [
                        wa * d0[0] + wb * d1[0] + wc * d2[0],
                        wa * d0[1] + wb * d1[1] + wc * d2[1],
                        wa * d0[2] + wb * d1[2] + wc * d2[2],
                    ];
                    let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if dl > 1e-18 {
                        let s = lwl / dl;
                        d[0] *= s;
                        d[1] *= s;
                        d[2] *= s;
                    }
                    p[0] += d[0] as f32;
                    p[1] += d[1] as f32;
                    p[2] += d[2] as f32;
                }
            }
            out.push(p);
        }
        let nrm = patch_normals(&out, &self.triangles);
        (out, nrm)
    }

    /// After a body wrap (`add_rest_offsets`), re-evaluate the patch on the
    /// new rest skin through the same host binds so it stays sewn on, then
    /// refresh the rest 1-rings and world offsets so `place(rest_skin)` stays
    /// exact identity after wrap.
    pub(crate) fn reflow(&mut self, rest_skin: &[[f32; 3]]) {
        let mut sum = 0.0f64;
        for q in rest_skin {
            sum += q[0] as f64 + q[1] as f64 + q[2] as f64;
        }
        if (sum - self.rest_checksum).abs() < 1e-12 {
            // Same rest skin the spline was built on (initial rebuild).
            return;
        }
        let (p, _) = self.place(rest_skin);
        let tris = &crate::basis::Basis::builtin().triangles;
        for i in 0..self.bind.len() {
            if self.boundary[i] {
                self.local_world[i] = [0.0; 3];
            } else {
                let b = &self.bind[i];
                let t = tris[b.tri as usize];
                let base = add(
                    add(mul(rest_skin[t[0] as usize], b.bary[0]), mul(rest_skin[t[1] as usize], b.bary[1])),
                    mul(rest_skin[t[2] as usize], b.bary[2]),
                );
                self.local_world[i] = sub(p[i], base);
            }
        }
        for (slot, ring) in self.host_rings.iter_mut().enumerate() {
            let v = rest_skin[self.host_verts[slot] as usize];
            for (u, dr) in ring.iter_mut() {
                let up = rest_skin[*u as usize];
                *dr = [
                    up[0] as f64 - v[0] as f64,
                    up[1] as f64 - v[1] as f64,
                    up[2] as f64 - v[2] as f64,
                ];
            }
        }
        for (v, r) in &mut self.sacrum_refs {
            let p = rest_skin[*v as usize];
            *r = [p[0] as f64, p[1] as f64, p[2] as f64];
        }
        self.rest_positions = p;
        self.rest_checksum = sum;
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

    /// Patch triangles that overlap the introitus ellipse and must be hidden
    /// so the layer's real cut stays open. Uses an exact triangle-vs-ellipse
    /// overlap test (closest point on the scaled triangle to the unit disc
    /// origin) so a narrow vertical slit cannot be bridged by a triangle edge
    /// whose vertices and midpoints all lie outside the ellipse.
    pub fn aperture_hidden(&self, cx: f32, cy: f32, rx: f32, ry: f32) -> Vec<bool> {
        let to_u = |q: [f32; 3]| -> [f32; 2] { [(q[0] - cx) / rx, (q[1] - cy) / ry] };
        let dist2_seg = |a: [f32; 2], b: [f32; 2]| -> f32 {
            let ab = [b[0] - a[0], b[1] - a[1]];
            let denom = ab[0] * ab[0] + ab[1] * ab[1];
            let t = if denom > 1e-20 {
                ((-a[0] * ab[0] - a[1] * ab[1]) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a[0] + t * ab[0];
            let py = a[1] + t * ab[1];
            px * px + py * py
        };
        let mut out = Vec::with_capacity(self.triangles.len());
        let p = &self.rest_positions;
        for t in &self.triangles {
            let a = to_u(p[t[0] as usize]);
            let b = to_u(p[t[1] as usize]);
            let c = to_u(p[t[2] as usize]);
            let hit = point_in_tri2(0.0, 0.0, a, b, c)
                || dist2_seg(a, b) < 1.0
                || dist2_seg(b, c) < 1.0
                || dist2_seg(c, a) < 1.0;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Person, PersonRecipe, PoseSpec};

    #[test]
    fn horn_so3_recovers_identity_and_exact_rotation() {
        let rest = [
            [0.0f32, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.0, 0.03, 0.0],
            [0.0, 0.0, 0.015],
            [-0.02, 0.01, -0.01],
        ];
        let ring: Vec<(u32, [f64; 3])> = (1..rest.len())
            .map(|i| {
                (
                    i as u32,
                    [rest[i][0] as f64, rest[i][1] as f64, rest[i][2] as f64],
                )
            })
            .collect();
        let ri = horn_so3(&ring, rest[0], &rest);
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((ri[r][c] - want).abs() < 1e-12, "identity [{r},{c}]={}", ri[r][c]);
            }
        }
        // 90° rotation around +Z, followed by a translation
        let t = [0.1f32, -0.2, 0.3];
        let posed: Vec<[f32; 3]> = rest
            .iter()
            .map(|p| [-p[1] + t[0], p[0] + t[1], p[2] + t[2]])
            .collect();
        let rz = horn_so3(&ring, posed[0], &posed);
        let mapped = mat3_mul_vec3(&rz, [1.0, 0.0, 0.0]);
        assert!((mapped[0]).abs() < 1e-6 && (mapped[1] - 1.0).abs() < 1e-6 && mapped[2].abs() < 1e-6);
        let det = rz[0][0] * (rz[1][1] * rz[2][2] - rz[1][2] * rz[2][1])
            - rz[0][1] * (rz[1][0] * rz[2][2] - rz[1][2] * rz[2][0])
            + rz[0][2] * (rz[1][0] * rz[2][1] - rz[1][1] * rz[2][0]);
        assert!((det - 1.0).abs() < 1e-12, "proper SO(3) det={det}");
    }

    #[test]
    fn skin_bed_so3_is_identity_at_rest_and_continuous_across_shared_edges() {
        let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
        let bed = p.skin_bed.as_ref().expect("female skin bed");
        let rest = p.rest_skin();
        let (placed_rest, _) = bed.place(&rest);
        let max_err = placed_rest
            .iter()
            .zip(&bed.rest_positions)
            .map(|(a, b)| length(sub(*a, *b)))
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "place(rest) error {max_err} m >= 1e-6 m");

        // Under hip_flex45, verify that for every shared interior coarse host
        // edge (a, b), the interpolated SO(3) rotation vector evaluated from
        // either adjacent triangle agrees identically (zero frame jump across
        // the sacrum/femur weight boundary).
        let mut flex = PoseSpec::rest();
        flex.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
        let skin = p.pose(&flex).unwrap();
        let rots = bed.vertex_rotations(&skin);
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut slot_of: HashMap<u32, usize> = HashMap::new();
        for (i, &v) in bed.host_verts.iter().enumerate() {
            slot_of.insert(v, i);
        }
        let mut checked = 0usize;
        for i in 0..bed.vertex_count() {
            if bed.boundary[i] {
                continue;
            }
            let b = &bed.bind[i];
            let zeros: Vec<usize> = (0..3).filter(|&k| b.bary[k] == 0.0).collect();
            if zeros.len() != 1 {
                continue;
            }
            let t = tris[b.tri as usize];
            let keep: Vec<(u32, f32)> = (0..3)
                .filter(|&k| k != zeros[0])
                .map(|k| (t[k], b.bary[k]))
                .collect();
            let lw = bed.local_world[i];
            let lwl = (lw[0] as f64).hypot(lw[1] as f64).hypot(lw[2] as f64);
            if lwl < 1e-12 {
                continue;
            }
            // Evaluate using the full triangle's `tri_hosts` vs directly from the
            // two edge endpoints (same formula another adjacent triangle gets).
            let th = bed.tri_hosts[i];
            let d_tri = (0..3).fold([0.0f64; 3], |acc, k| {
                let dk = mat3_mul_vec3(&rots[th[k] as usize], lw);
                let wk = b.bary[k] as f64;
                [acc[0] + wk * dk[0], acc[1] + wk * dk[1], acc[2] + wk * dk[2]]
            });
            let d_edge = keep.iter().fold([0.0f64; 3], |acc, &(v, w)| {
                let dk = mat3_mul_vec3(&rots[slot_of[&v]], lw);
                let wk = w as f64;
                [acc[0] + wk * dk[0], acc[1] + wk * dk[1], acc[2] + wk * dk[2]]
            });
            let diff = ((d_tri[0] - d_edge[0]).powi(2)
                + (d_tri[1] - d_edge[1]).powi(2)
                + (d_tri[2] - d_edge[2]).powi(2))
            .sqrt();
            assert!(diff < 1e-12, "edge frame jump at bed vertex {i}: {diff}");
            checked += 1;
        }
        assert!(checked > 20, "expected shared interior coarse edge vertices, got {checked}");
    }
}
