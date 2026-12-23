// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Posterior/underside perineum bed: a dense, welded, own-skinned patch that
//! carries the external anus and the perineal raphe on the corrected reference
//! arc (docs/people/vulva-visual-review-14.md addenda 2/3).
//!
//! The anterior `skin_bed` is a height field `z(x, y)` grown on front skin.
//! The perineum is the opposite: an **underside** surface `y(x, z)` running
//! from the fourchette 75 mm backwards and 20 mm up to the anus. On the raw
//! MHR body that region is a deep gap between the thighs (the reference arc
//! is 13–79 mm inside the closed solid: `anus-perineum-corrected-frame.md`),
//! so no front height field can reach it and a floating sheet would read as
//! an apron.
//!
//! This patch is the analogue of the anterior bed for the underside:
//!
//! * it replaces a contiguous block of *actual* crotch-body triangles with an
//!   8×8 barycentric subdivision (same `DIV` as `skin_bed`), keeping every
//!   boundary vertex exactly on the original (posed) body edge — welded,
//!   zero offset, so there is no seam and no floating rim;
//! * every dense vertex keeps a host bind (host triangle + barycentric anchor
//!   + rest-frame local offset) exactly like the anterior bed / pelvic layer,
//!   so it follows linear-blend skinning and stays pose-exact;
//! * the interior is set from a thin-plate spline through the block's coarse
//!   vertices whose *target* heights rise smoothly from the natural body
//!   skin at the block boundary to the corrected perineal arc
//!   (fourchette → perineal body → anus) in the middle;
//! * the anus is a real funnel: a flat-bottomed ~3.4 mm pore, 5 mm deep into
//!   the body, surrounded by 10 radial pucker folds (1.1 mm peak-to-peak);
//! * a low midline raphe runs from the fourchette end of the patch to the
//!   anus.
//!
//! The block is selected so it never touches a triangle of the anterior skin
//! bed: the two dense patches are disjoint, share no dense vertices, and the
//! perineum patch does not overlap the vulva layer or its aperture.
//!
//! The external pore is placed at the **corrected** reference height
//! (`y_pubis + 0.0076 h`, `z_pubis − 0.0777` in the reference-scaled frame,
//! i.e. 81 mm behind the glans), NOT at the old tet anal anchor
//! (`y_pubis − 0.055 h`). The tet anchor still needs moving (see
//! `docs/people/anus-perineum-bed-pass-1.md`).

use crate::crotch;
use std::collections::{HashMap, HashSet};

/// Barycentric divisions per host triangle (n² sub-triangles).
const PDIV: usize = 16;

/// Anus pore: flat-bottom radius (m) → opening diameter 3.4 mm.
pub const ANUS_PORE_RADIUS: f32 = 0.0017;
/// Funnel depth into the body (m).
pub const ANUS_DEPTH: f32 = 0.0050;
/// Outer rim of the funnel/pucker (m).
pub const ANUS_RIM_RADIUS: f32 = 0.0052;
/// Pucker fold count and amplitude (peak-to-peak 2× = 1.1 mm).
pub const ANUS_PUCKER_FOLDS: f32 = 10.0;
pub const ANUS_PUCKER_AMPLITUDE: f32 = 0.00055;

/// Bulkhead: a patch vertex's ride on one host (`Basis::triangles`) triangle.
#[derive(Clone, Copy, Debug)]
struct PBind {
    tri: u32,
    bary: [f32; 3],
    local: [f32; 3],
    rest_area2: f32,
}

/// The dense posterior/underside perineum patch for one person (rest space).
#[derive(Clone, Debug, Default)]
pub struct PerineumBed {
    /// Rest positions of the dense patch (metres).
    pub rest_positions: Vec<[f32; 3]>,
    /// Patch triangles (indices into `rest_positions`).
    pub triangles: Vec<[u32; 3]>,
    bind: Vec<PBind>,
    anchor: Vec<u32>,
    boundary: Vec<bool>,
    /// Body triangles this patch replaces (`Person::mesh` hides them).
    pub hidden: Vec<u32>,
    /// Host vertices whose welded normal receives the patch's boundary normals.
    seam_host: Vec<u32>,
    checksum: f64,
    /// External anus centre in rest space (on the corrected arc, midline).
    pub anus_center: [f32; 3],
    /// Where the corrected reference places the anus (`crotch::targets`[2]).
    pub reference_anus: [f32; 3],
    /// Where the (wrong) tet anal anchor currently is: `(0, y_pubis − 0.055 h,
    /// z_pubis − 0.030 h)`. The gap to `anus_center` is the tet contract fix.
    pub legacy_tet_anchor: [f32; 3],
    y_pubis: f32,
    z_pubis: f32,
    h: f32,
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
    if l > 1e-20 { mul(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}
#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Vertical offset (m) of the perineum surface at `(x, z)` relative to the
/// smooth arc sheet: positive = inward (toward +y, into the body).
///
/// The anus is the funnel + pucker around `(ax, az)`; the raphe is a low
/// midline ridge running forward from the anus toward the fourchette.
pub fn perineum_relief(x: f32, z: f32, ax: f32, az: f32, z_front: f32) -> f32 {
    let mut dy = 0.0f32;
    // ---- anus: funnel into the body + radial pucker -------------------
    let dx = x - ax;
    let dz = z - az;
    let r = (dx * dx + dz * dz).sqrt();
    if r < ANUS_RIM_RADIUS * 1.6 {
        // flat-bottom pore then a smooth lip: 5 mm deep at the centre.
        dy += ANUS_DEPTH * (1.0 - smoothstep(ANUS_PORE_RADIUS * 0.85, ANUS_RIM_RADIUS, r));
        // radial folds round the rim (10 scallops, 0.7 mm p-p).
        let band = smoothstep(ANUS_PORE_RADIUS, ANUS_PORE_RADIUS * 1.55, r)
            * (1.0 - smoothstep(ANUS_RIM_RADIUS * 0.74, ANUS_RIM_RADIUS * 1.06, r));
        if band > 0.0 && r > 1e-6 {
            let th = dz.atan2(dx);
            dy += ANUS_PUCKER_AMPLITUDE * (ANUS_PUCKER_FOLDS * th).cos() * band;
        }
        // a soft perianal cushion just outside the folds
        dy -= 0.00030 * smoothstep(ANUS_RIM_RADIUS, ANUS_RIM_RADIUS * 1.6, r)
            * (1.0 - smoothstep(0.0085, 0.0135, r));
    }
    // ---- perineal raphe: low midline ridge anus → fourchette ----------
    if z > az && z < z_front {
        let w = 0.00075f32;
        let bump = (-(x * x) / (w * w)).exp();
        let window = smoothstep(az, az + 0.005, z) * (1.0 - smoothstep(z_front - 0.006, z_front, z));
        dy -= 0.00028 * bump * window;
    }
    dy
}

/// Key of a dense lattice point welded across host triangles.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Key {
    V(u32),
    E(u32, u32, u32),
    I(u32, u32, u32),
}

impl PerineumBed {
    /// Build the posterior perineum patch from the untouched crotch skin.
    /// `anterior_hidden_verts` are the vertices of the anterior bed's hidden
    /// triangles: any host triangle touching one is left alone so the two
    /// dense patches stay disjoint.
    pub(crate) fn build(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        anterior_hidden_verts: &HashSet<u32>,
        y_pubis: f32,
        z_pubis: f32,
        h: f32,
        sex: f32,
    ) -> Option<Self> {
        if sex >= 0.5 {
            return None;
        }
        let t = crotch::targets(y_pubis, z_pubis, h);
        let (z_anus, y_anus) = t[2];
        let z_front_arc = t[0].0;
        // The block is a rounded window on the posterior crotch skin, below
        // the anterior bed's coverage and behind the vulva front.
        // Pass 3: window front widened (z 67 -> 78 mm), top (0.865 -> 875
        // mm), lowered behind (-45 -> -50 mm) and narrowed sideways
        // (0.022h -> 0.0144h, 24 mm).  The old window cut through large kept
        // body triangles whose remainder overlapped the dense sheet; robust
        // rest crossings 13 -> 1 (1 left, see pass-3 doc).
        let w = 0.0144 * h;
        let ymax = 0.875;
        let zmin = -0.050;
        // Pass 4: the front boundary is shaped — the midline keeps the full
        // 78 mm front window (the arc/raphe gate samples the midline up to
        // z = 37.8 mm), while the lateral front stops at 40 mm. The old flat
        // 78 mm front left the upper lateral boundary cutting two big kept
        // body triangles at a concave edge, so the lift poked through them.
        // Shaped window: rest seam crossings 2 -> 0, Walk 3 -> 1; all five
        // perineum gates still pass (docs/people/anus-perineum-bed-pass-4.md).
        let split_x = 0.008f32;
        let zmax_mid = 0.078f32;
        let zmax_lat = 0.040f32;
        let in_set: Vec<bool> = verts
            .iter()
            .enumerate()
            .map(|(i, q)| {
                q[0].abs() < w
                    && q[2] > zmin
                    && q[2] < if q[0].abs() < split_x { zmax_mid } else { zmax_lat }
                    && q[1] > 0.65
                    && q[1] < ymax
                    && !anterior_hidden_verts.contains(&(i as u32))
            })
            .collect();
        let mut hidden: Vec<u32> = tris
            .iter()
            .enumerate()
            .filter(|(_, t)| t.iter().all(|&v| in_set[v as usize]))
            .map(|(i, _)| i as u32)
            .collect();
        if hidden.len() < 16 {
            return None;
        }
        // Boundary edges of the hidden block (use count 1 over the closed
        // body mesh).
        let mut edge_use: HashMap<(u32, u32), u32> = HashMap::new();
        for &ti in &hidden {
            let tr = tris[ti as usize];
            for k in 0..3 {
                let (a, b) = (tr[k], tr[(k + 1) % 3]);
                let e = if a < b { (a, b) } else { (b, a) };
                *edge_use.entry(e).or_insert(0) += 1;
            }
        }
        let boundary_edges: HashSet<(u32, u32)> =
            edge_use.iter().filter(|&(_, &n)| n == 1).map(|(&e, _)| e).collect();
        let mut boundary_vertex = vec![false; verts.len()];
        for &(a, b) in &boundary_edges {
            boundary_vertex[a as usize] = true;
            boundary_vertex[b as usize] = true;
        }

        // Vertex set of the block and its BFS depth from the boundary.
        let mut block_verts: Vec<u32> = Vec::new();
        let mut block_adj: HashMap<u32, Vec<u32>> = HashMap::new();
        for &ti in &hidden {
            for &v in &tris[ti as usize] {
                if !block_adj.contains_key(&v) {
                    block_verts.push(v);
                    block_adj.insert(v, Vec::new());
                }
                for &u in &tris[ti as usize] {
                    if u != v && !block_adj[&v].contains(&u) {
                        block_adj.get_mut(&v).unwrap().push(u);
                    }
                }
            }
        }
        let mut depth: HashMap<u32, u32> = HashMap::new();
        let mut frontier: Vec<u32> = block_verts
            .iter()
            .copied()
            .filter(|&v| boundary_vertex[v as usize])
            .collect();
        for &v in &frontier {
            depth.insert(v, 0);
        }
        let mut d = 0u32;
        while !frontier.is_empty() {
            d += 1;
            let mut next = Vec::new();
            for &v in &frontier {
                for &u in &block_adj[&v] {
                    if !depth.contains_key(&u) {
                        depth.insert(u, d);
                        next.push(u);
                    }
                }
            }
            frontier = next;
        }

        // (pass 2) No world-space y(x,z) field any more: that mapped every
        // dense vertex from its (x,z) and collapsed the near-vertical crotch
        // wall triangles onto the same graph (57k-116k self-intersections).
        // The dense sheet is instead the host block's own topology with a
        // smooth vertical (y) displacement whose weight is the *geodesic*
        // distance from the block boundary over the dense mesh.  x and z are
        // never re-projected, so the wall triangles keep their own place.
        let mut base_positions: Vec<[f32; 3]> = Vec::new();
        let mut bed = PerineumBed::default();
        bed.anus_center = [0.0, y_anus, z_anus];
        bed.reference_anus = [0.0, y_anus, z_anus];
        bed.legacy_tet_anchor = [0.0, y_pubis - 0.055 * h, z_pubis - 0.030 * h];
        bed.y_pubis = y_pubis;
        bed.z_pubis = z_pubis;
        bed.h = h;
        // z_front for the raphe window: the first target (fourchette front).
        let z_front = z_front_arc.min(0.99 * f32::MAX);

        let mut map: HashMap<Key, u32> = HashMap::new();
        for &ti in &hidden {
            let tr = tris[ti as usize];
            let [ia, ib, ic] = [tr[0] as usize, tr[1] as usize, tr[2] as usize];
            let (a, b, c) = (verts[ia], verts[ib], verts[ic]);
            let mut ids = vec![u32::MAX; (PDIV + 1) * (PDIV + 1)];
            for i in 0..=PDIV {
                for j in 0..=(PDIV - i) {
                    let k = PDIV - i - j;
                    let key = if i == PDIV {
                        Key::V(tr[0])
                    } else if j == PDIV {
                        Key::V(tr[1])
                    } else if k == PDIV {
                        Key::V(tr[2])
                    } else if k == 0 {
                        let (a0, b0) = if tr[0] < tr[1] { (tr[0], tr[1]) } else { (tr[1], tr[0]) };
                        let p = if tr[0] == a0 { i } else { j } as u32;
                        Key::E(a0, b0, p)
                    } else if j == 0 {
                        let (a0, b0) = if tr[0] < tr[2] { (tr[0], tr[2]) } else { (tr[2], tr[0]) };
                        let p = if tr[0] == a0 { i } else { k } as u32;
                        Key::E(a0, b0, p)
                    } else if i == 0 {
                        let (a0, b0) = if tr[1] < tr[2] { (tr[1], tr[2]) } else { (tr[2], tr[1]) };
                        let p = if tr[1] == a0 { j } else { k } as u32;
                        Key::E(a0, b0, p)
                    } else {
                        Key::I(ti, i as u32, j as u32)
                    };
                    let id = if let Some(&id) = map.get(&key) {
                        id
                    } else {
                        let wa = i as f32 / PDIV as f32;
                        let wb = j as f32 / PDIV as f32;
                        let wc = k as f32 / PDIV as f32;
                        let base = add(add(mul(a, wa), mul(b, wb)), mul(c, wc));
                        let boundary = match key {
                            Key::V(v) => boundary_vertex[v as usize],
                            Key::E(a0, b0, _) => boundary_edges.contains(&(a0, b0)),
                            Key::I(..) => false,
                        };
                        // Undisplaced host block point; the bulge is applied
                        // after the mesh is built (needs the adjacency).
                        let anchor = if wa >= wb && wa >= wc {
                            tr[0]
                        } else if wb >= wc {
                            tr[1]
                        } else {
                            tr[2]
                        };
                        let id = bed.rest_positions.len() as u32;
                        bed.rest_positions.push(base);
                        base_positions.push(base);
                        bed.bind.push(PBind {
                            tri: ti,
                            bary: [wa, wb, wc],
                            local: [0.0; 3],
                            rest_area2: length(cross(sub(b, a), sub(c, a))),
                        });
                        bed.anchor.push(anchor);
                        bed.boundary.push(boundary);
                        map.insert(key, id);
                        id
                    };
                    ids[i * (PDIV + 1) + j] = id;
                }
            }
            for i in 0..PDIV {
                for j in 0..(PDIV - i) {
                    let p00 = ids[i * (PDIV + 1) + j];
                    let p10 = ids[(i + 1) * (PDIV + 1) + j];
                    let p01 = ids[i * (PDIV + 1) + j + 1];
                    bed.triangles.push([p00, p10, p01]);
                    if i + j + 1 < PDIV {
                        let p11 = ids[(i + 1) * (PDIV + 1) + j + 1];
                        bed.triangles.push([p10, p11, p01]);
                    }
                }
            }
        }
        // ---- topology-space bulge (pass 2) --------------------------------
        // Weight field: harmonic (Laplace) interpolation over the dense mesh
        // between the welded boundary (w = 0) and a pinned midline plateau
        // (w = 1, anus → z 42 mm).  Unlike a raw geodesic-distance ramp this
        // has no medial-axis creases, so the pucker radii stay clean; unlike
        // the old world (x,z) field it never re-projects the wall triangles.
        let n = bed.rest_positions.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for t in &bed.triangles {
            for k in 0..3 {
                let a = t[k] as usize;
                let b = t[(k + 1) % 3] as usize;
                adj[a].push(b as u32);
                adj[b].push(a as u32);
            }
        }
        let mut w = vec![0.0f32; n];
        let mut fixed = vec![false; n];
        for i in 0..n {
            if bed.boundary[i] {
                fixed[i] = true;
                w[i] = 0.0;
            } else {
                let q = bed.rest_positions[i];
                // The pinned plateau: a 4 mm half-width strip from just
                // behind the anus to z = 42 mm (holds the arc through the
                // raphe); a wider pin re-introduces the xz fold overlaps
                // (5.0 mm: 1023 pairs, 5.5 mm: 3428, 6.0 mm: 11569) even
                // with relaxation, a narrower one (3.0 mm) drops the pore
                // rim off the arc. 4.0 mm is the clean interior of that
                // window (0 pairs).
                if q[0].abs() < 0.004 && q[2] > z_anus - 0.004 && q[2] < 0.042 {
                    fixed[i] = true;
                    w[i] = 1.0;
                }
            }
        }
        for _ in 0..1500 {
            let mut maxd = 0.0f32;
            for i in 0..n {
                if fixed[i] {
                    continue;
                }
                let mut sum = 0.0f32;
                for &j in &adj[i] {
                    sum += w[j as usize];
                }
                let nw = sum / adj[i].len() as f32;
                maxd = maxd.max((nw - w[i]).abs());
                w[i] = nw;
            }
            if maxd < 1e-5 {
                break;
            }
        }
        if std::env::var_os("ANUS_BED_DEBUG").is_some() {
            eprintln!(
                "perineum topology bulge: n {n}, harmonic w max {:.3}, pinned {}",
                w.iter().cloned().fold(0f32, f32::max),
                fixed.iter().filter(|&&f| f).count()
            );
        }
        let mut yv: Vec<f32> = (0..n)
            .map(|i| {
                if bed.boundary[i] {
                    return bed.rest_positions[i][1];
                }
                let bq = base_positions[i];
                let wi = w[i].clamp(0.0, 1.0);
                let arc =
                    crotch::arc_y(bq[2], t) + perineum_relief(bq[0], bq[2], 0.0, z_anus, z_front);
                bq[1] + wi * (arc - bq[1])
            })
            .collect();
        // A few Laplacian relaxation sweeps over the free vertices remove
        // any equal-height coincidence at the block's tiny xz fold pairs.
        let smooth_iters: usize = 8;
        for _ in 0..smooth_iters {
            let old = yv.clone();
            for i in 0..n {
                if bed.boundary[i] || fixed[i] {
                    continue;
                }
                let mut sum = 0.0f32;
                for &j in &adj[i] {
                    sum += old[j as usize];
                }
                yv[i] = 0.5 * old[i] + 0.5 * sum / adj[i].len() as f32;
            }
        }
        for i in 0..n {
            if bed.boundary[i] {
                continue;
            }
            let bq = base_positions[i];
            let y_new = yv[i];
            let p = [bq[0], y_new, bq[2]];
            // rest-frame local offset on the parent host triangle
            let ti2 = bed.bind[i].tri as usize;
            let tr2 = tris[ti2];
            let a2 = verts[tr2[0] as usize];
            let b2 = verts[tr2[1] as usize];
            let c2 = verts[tr2[2] as usize];
            let e1 = unit(sub(b2, a2));
            let nn = unit(cross(sub(b2, a2), sub(c2, a2)));
            let e2 = cross(nn, e1);
            let d = sub(p, bq);
            bed.bind[i].local = [dot(d, e1), dot(d, e2), dot(d, nn)];
            bed.rest_positions[i] = p;
        }

        bed.hidden = hidden;
        {
            let mut sum = 0.0f64;
            for q in verts {
                sum += q[0] as f64 + q[1] as f64 + q[2] as f64;
            }
            bed.checksum = sum;
        }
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
    /// Whether patch vertex `i` lies on the (welded) block boundary.
    pub fn is_boundary(&self, i: usize) -> bool {
        self.boundary[i]
    }
    /// Host vertices whose welded normal receives the patch face normals.
    pub fn seam_hosts(&self) -> &[u32] {
        &self.seam_host
    }
    /// Host triangle, barycentric anchor and rest-frame local offset.
    pub fn host_bind(&self, i: usize) -> (u32, [f32; 3], [f32; 3]) {
        let b = &self.bind[i];
        (b.tri, b.bary, b.local)
    }
    /// Posed (or rest) patch positions and smooth normals from host skin.
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut out = Vec::with_capacity(self.rest_positions.len());
        for b in &self.bind {
            let t = tris[b.tri as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = length(nn);
            let n = if area2 > 1e-16 { mul(nn, 1.0 / area2) } else { [0.0, 0.0, 1.0] };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = add(add(mul(a, b.bary[0]), mul(bb, b.bary[1])), mul(c, b.bary[2]));
            let s = (area2 / b.rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            let mut p = base;
            for k in 0..3 {
                p[k] += s * (b.local[0] * e1[k] + b.local[1] * e2[k] + b.local[2] * n[k]);
            }
            out.push(p);
        }
        let nrm = crate::skin_bed::patch_normals(&out, &self.triangles);
        (out, nrm)
    }

    /// After a body wrap, re-evaluate the patch on the new rest skin through
    /// the same host binds (it stays sewn on).
    pub(crate) fn reflow(&mut self, rest_skin: &[[f32; 3]]) {
        let mut sum = 0.0f64;
        for q in rest_skin {
            sum += q[0] as f64 + q[1] as f64 + q[2] as f64;
        }
        if (sum - self.checksum).abs() < 1e-12 {
            return;
        }
        let (p, _) = self.place(rest_skin);
        self.rest_positions = p;
        self.checksum = sum;
    }

    /// The external pore centre (rest space), on the corrected arc.
    pub fn anus_center(&self) -> [f32; 3] {
        self.anus_center
    }
}

// ---- seam crossing measurement (pass 4) ------------------------------------

/// Count robust rest-space interior crossings between the dense bed and the
/// kept body. Returns (true interior crossings, boundary/edge contacts).
///
/// f64 positions, relative determinant guard (coplanar / edge-parallel edges
/// skipped) and an interior margin, once per triangle pair. The pass-2/3
/// `anus_body_probe` f32 test counted welded boundary contact as crossing.
pub fn count_seam_crossings(
    pos: &[[f32; 3]],
    bt: &[[u32; 3]],
    body: &[[f32; 3]],
    btris: &[[u32; 3]],
) -> (usize, usize) {
    let f = |v: [f32; 3]| [v[0] as f64, v[1] as f64, v[2] as f64];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cr = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let len = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let test = |o: [f64; 3], e: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> Option<bool> {
        let d = sub(e, o);
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let pv = cr(d, e2);
        let det = dot(e1, pv);
        let scale = len(e1) * len(e2) * len(d);
        if scale < 1e-30 || det.abs() < 1e-7 * scale {
            return None; // coplanar / edge-parallel
        }
        let inv = 1.0 / det;
        let tv = sub(o, a);
        let u = dot(tv, pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = cr(tv, e1);
        let v = dot(d, q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = dot(e2, q) * inv;
        if !(0.0..=1.0).contains(&t) {
            return None;
        }
        Some(u > 1e-5 && v > 1e-5 && u + v < 1.0 - 1e-5 && t > 1e-5 && t < 1.0 - 1e-5)
    };
    let (mut real, mut near) = (0usize, 0usize);
    for t in bt {
        let ta = [f(pos[t[0] as usize]), f(pos[t[1] as usize]), f(pos[t[2] as usize])];
        for u in btris {
            let tb = [f(body[u[0] as usize]), f(body[u[1] as usize]), f(body[u[2] as usize])];
            let mut hit = false;
            let mut inside = false;
            for k in 0..3 {
                if let Some(x) = test(ta[k], ta[(k + 1) % 3], tb[0], tb[1], tb[2]) {
                    hit = true;
                    inside |= x;
                }
                if let Some(x) = test(tb[k], tb[(k + 1) % 3], ta[0], ta[1], ta[2]) {
                    hit = true;
                    inside |= x;
                }
            }
            if hit {
                if inside {
                    real += 1;
                } else {
                    near += 1;
                }
            }
        }
    }
    (real, near)
}
