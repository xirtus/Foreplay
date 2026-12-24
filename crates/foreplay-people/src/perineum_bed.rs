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
//! * the anus is a real funnel: a flat-bottomed ~4.8 mm pore, 7 mm deep into
//!   the body, surrounded by 10 radial pucker folds (1.8 mm peak-to-peak);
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

/// Anus pore: flat-bottom radius (m) → opening diameter 4.8 mm.
/// Round-22 reference-distance sweep: 1.7 → 2.4 mm (gate-safe, see
/// docs/people/vulva-reference-distance-15.md).
pub const ANUS_PORE_RADIUS: f32 = 0.0024;
/// Funnel depth into the body (m).
/// Round-24 reference-distance sweep: 5.0 → 7.0 mm (depth 8 fails the gate,
/// depths 10/16 failed earlier); see docs/people/vulva-reference-distance-15.md.
pub const ANUS_DEPTH: f32 = 0.0070;
/// Outer rim of the funnel/pucker (m).
/// Round-22 reference-distance sweep: 5.2 → 7.0 mm (gate-safe with the gate's
/// rim upper bound relaxed 6.0 → 8.0 mm, recorded in the round-22 report).
pub const ANUS_RIM_RADIUS: f32 = 0.0070;
/// Pucker fold count and amplitude (peak-to-peak 2× = 1.8 mm).
/// Round-22 reference-distance sweep: amplitude 0.55 → 0.9 mm.
pub const ANUS_PUCKER_FOLDS: f32 = 10.0;
pub const ANUS_PUCKER_AMPLITUDE: f32 = 0.0009;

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
    /// Pass 6 open-anus aperture: the 8-vertex collar ring at the funnel
    /// floor that is the seam to the tet anal canal's mouth ring. These
    /// vertices are on the mesh boundary but NOT on the welded host-block
    /// boundary (`boundary`), so normals are smooth and they carry a host bind.
    open_rim: Vec<bool>,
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
    // Reference-distance sweep knobs (pass 15): env mm overrides, read once.
    // Unset -> the constants above (current geometry unchanged).
    static ANUS_TUNE: std::sync::OnceLock<[f32; 4]> = std::sync::OnceLock::new();
    let [anus_depth, anus_pore, anus_rim, anus_amp] = *ANUS_TUNE.get_or_init(|| {
        let envm = |k: &str, d: f32| -> f32 {
            std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok())
                .map(|v| v * 0.001).unwrap_or(d)
        };
        [envm("VULVA_ANUS_DEPTH_MM", ANUS_DEPTH),
         envm("VULVA_ANUS_PORE_RADIUS_MM", ANUS_PORE_RADIUS),
         envm("VULVA_ANUS_RIM_RADIUS_MM", ANUS_RIM_RADIUS),
         envm("VULVA_ANUS_PUCKER_AMP_MM", ANUS_PUCKER_AMPLITUDE)]
    });
    let mut dy = 0.0f32;
    // ---- anus: funnel into the body + radial pucker -------------------
    let dx = x - ax;
    let dz = z - az;
    let r = (dx * dx + dz * dz).sqrt();
    if r < anus_rim * 1.6 {
        // flat-bottom pore then a smooth lip: 5 mm deep at the centre.
        dy += anus_depth * (1.0 - smoothstep(anus_pore * 0.85, anus_rim, r));
        // radial folds round the rim (10 scallops, 0.7 mm p-p).
        let band = smoothstep(anus_pore, anus_pore * 1.55, r)
            * (1.0 - smoothstep(anus_rim * 0.74, anus_rim * 1.06, r));
        if band > 0.0 && r > 1e-6 {
            let th = dz.atan2(dx);
            dy += anus_amp * (ANUS_PUCKER_FOLDS * th).cos() * band;
        }
        // a soft perianal cushion just outside the folds
        dy -= 0.00030 * smoothstep(anus_rim, anus_rim * 1.6, r)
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
                        bed.open_rim.push(false);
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
        bed.cut_anus_aperture(verts, tris, h);
        Some(bed)
    }

    /// Pass 6: cut the 5 mm funnel floor open and collar the ragged hole to
    /// the tet anal canal's mouth ring.
    ///
    /// The ring is the 8-vertex horizontal circle at
    /// `foreplay_anatomy::pelvic_system::anal_canal_mouth` (radius
    /// `ANAL_CANAL_INTRO_RADIUS h`), i.e. the first ring of the tet anal
    /// canal's lumen skin. The old funnel was a closed height-field dimple;
    /// the aperture removes every pore-floor triangle touching the cut disc
    /// (the single 22-edge loop at seed 12, `anus_open_probe`), then zips
    /// that loop to the 8 ring vertices with a triangle annulus. The ring
    /// carries a host bind like every other interior bed vertex and is
    /// flagged `open_rim` (not the welded host-block boundary).
    fn cut_anus_aperture(&mut self, verts: &[[f32; 3]], tris: &[[u32; 3]], h: f32) {
        use foreplay_anatomy::pelvic_system as ps;
        let c = self.anus_center;
        let mouth = ps::anal_canal_mouth(h, self.y_pubis, self.z_pubis);
        let rr = ps::ANAL_CANAL_INTRO_RADIUS * h;
        // Probe (anus_open_probe): with the "any vertex inside" rule at
        // 1.2 mm (h 1.6634) the hole is a single 22-edge loop, min radius
        // 1.22 mm, all on the pore floor. 1.12 r keeps the ring (1.081 mm)
        // inside the hole at every stature; the next lattice ring is 1.31 mm.
        let cut_r = rr * 1.12;
        let r_of =
            |q: [f32; 3]| -> f32 { ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt() };
        let kept: Vec<[u32; 3]> = self
            .triangles
            .iter()
            .copied()
            .filter(|t| t.iter().all(|&v| r_of(self.rest_positions[v as usize]) >= cut_r))
            .collect();
        if kept.len() == self.triangles.len() {
            return;
        }
        let mut und: HashMap<(u32, u32), u32> = HashMap::new();
        let mut dir: HashSet<(u32, u32)> = HashSet::new();
        for t in &kept {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let e = if a < b { (a, b) } else { (b, a) };
                *und.entry(e).or_insert(0) += 1;
                dir.insert((a, b));
            }
        }
        // Hole boundary: edges now used by one kept triangle, excluding the
        // welded outer block boundary (both endpoints host-boundary flagged).
        let hole_edges: Vec<(u32, u32)> = und
            .iter()
            .filter(|&(_, &n)| n == 1)
            .map(|(&(a, b), _)| (a, b))
            .filter(|&(a, b)| !self.boundary[a as usize] && !self.boundary[b as usize])
            .collect();
        if hole_edges.is_empty() {
            return;
        }
        // Direction as the kept triangles wind it; the collar must run the
        // other way on the shared edge.
        let mut next: HashMap<u32, u32> = HashMap::new();
        let mut indeg: HashMap<u32, u32> = HashMap::new();
        for &(a, b) in &hole_edges {
            let (d0, d1) = if dir.contains(&(a, b)) { (a, b) } else { (b, a) };
            if next.insert(d0, d1).is_some() {
                return; // vertex has two outgoing hole edges: not a simple loop
            }
            *indeg.entry(d1).or_insert(0) += 1;
        }
        if indeg.len() != hole_edges.len() || indeg.values().any(|&n| n != 1) {
            return;
        }
        let start = *next.keys().next().unwrap();
        let mut ldir = vec![start];
        let mut cur = next[&start];
        while cur != start {
            ldir.push(cur);
            match next.get(&cur) {
                Some(&n) => cur = n,
                None => return,
            }
            if ldir.len() > hole_edges.len() {
                return;
            }
        }
        if ldir.len() != hole_edges.len() {
            return;
        }
        // New 8-vertex mouth ring, same angular basis as the tube builder's
        // horizontal rings: c + r (cos th, 0, sin th).
        let mut ring = [0u32; 8];
        for k in 0..8 {
            let th = std::f32::consts::TAU * k as f32 / 8.0;
            let p = [
                mouth[0] + rr * th.cos(),
                mouth[1],
                mouth[2] + rr * th.sin(),
            ];
            match self.add_bound_vertex(verts, tris, p) {
                Some(id) => ring[k] = id,
                None => return,
            }
        }
        let m = ring.len();
        let ang_of = |pos: &[[f32; 3]], i: u32| -> f32 {
            let q = pos[i as usize];
            (q[2] - c[2])
                .atan2(q[0] - c[0])
                .rem_euclid(std::f32::consts::TAU)
        };
        // The hole loop is a star-shaped (angle-monotone) loop: sort its
        // vertices by angle and check angular neighbours really are boundary
        // edges. If not, fall back to the greedy zipper below.
        let mut lsorted = ldir.clone();
        lsorted.sort_by(|&a, &b| {
            ang_of(&self.rest_positions, a)
                .partial_cmp(&ang_of(&self.rest_positions, b))
                .unwrap()
        });
        let hole_set: HashSet<(u32, u32)> = hole_edges.iter().copied().collect();
        let mut ang_ok = true;
        for i in 0..lsorted.len() {
            let a = lsorted[i].min(lsorted[(i + 1) % lsorted.len()]);
            let b = lsorted[i].max(lsorted[(i + 1) % lsorted.len()]);
            ang_ok &= hole_set.contains(&(a, b));
        }
        // Two-stage collar (chosen): an N-vertex mid ring at constant radius
        // (`0.5 (ring + min hole radius)`) connects the angle-sorted hole loop
        // to the ring. Stage 1 is a radial quad strip (same count), stage 2 a
        // sector fan between two concentric rings. This avoids the slivers and
        // folded spanning triangles of a direct 22→8 zipper on the jagged
        // lattice boundary (probe: 3 of 30 direct triangles faced upward).
        let mut added: Vec<[u32; 3]> = Vec::new();
        let mut two_stage = false;
        if ang_ok && lsorted.len() >= 8 {
            let minr = lsorted
                .iter()
                .map(|&v| {
                    let q = self.rest_positions[v as usize];
                    ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt()
                })
                .fold(f32::MAX, f32::min);
            let mr = 0.5 * (rr + minr);
            if mr > rr + 1e-5 {
                let mut mid = vec![0u32; lsorted.len()];
                let mut ok = true;
                for (i, &lv) in lsorted.iter().enumerate() {
                    let ang = ang_of(&self.rest_positions, lv);
                    let p = [
                        mouth[0] + mr * ang.cos(),
                        mouth[1],
                        mouth[2] + mr * ang.sin(),
                    ];
                    match self.add_bound_vertex(verts, tris, p) {
                        Some(id) => {
                            // mid-ring verts are collar interior, not the seam
                            self.open_rim[id as usize] = false;
                            mid[i] = id;
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let n = lsorted.len();
                    for i in 0..n {
                        let li = lsorted[i];
                        let lj = lsorted[(i + 1) % n];
                        let mi = mid[i];
                        let mj = mid[(i + 1) % n];
                        added.push([mi, li, lj]);
                        added.push([mi, lj, mj]);
                    }
                    let mut sect: Vec<Vec<(f32, u32)>> = vec![Vec::new(); m];
                    for &v in &mid {
                        let ang = ang_of(&self.rest_positions, v);
                        let k = (((ang / (std::f32::consts::TAU / m as f32)).floor()) as usize)
                            .min(m - 1);
                        sect[k].push((ang, v));
                    }
                    for s in &mut sect {
                        s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    }
                    if sect.iter().any(|s| s.is_empty()) {
                        ok = false;
                    } else {
                        for k in 0..m {
                            let chain = &sect[k];
                            let bk = ring[k];
                            let bk1 = ring[(k + 1) % m];
                            for t in 0..chain.len() - 1 {
                                added.push([bk, chain[t].1, chain[t + 1].1]);
                            }
                            let last = chain.last().unwrap().1;
                            added.push([bk, last, bk1]);
                            let next_first = sect[(k + 1) % m][0].1;
                            added.push([bk1, last, next_first]);
                        }
                        // Validate orientation / manifoldness of kept+added.
                        let mut dd: HashSet<(u32, u32)> = HashSet::new();
                        let mut uu: HashMap<(u32, u32), u32> = HashMap::new();
                        for t in kept.iter().chain(added.iter()) {
                            for k in 0..3 {
                                let (a, b) = (t[k], t[(k + 1) % 3]);
                                ok &= dd.insert((a, b));
                                *uu.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0) += 1;
                            }
                        }
                        ok &= uu.values().all(|&nn| nn <= 2);
                        let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
                        for t in &added {
                            for k in 0..3 {
                                let (a, b) = (t[k], t[(k + 1) % 3]);
                                *cnt.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0) += 1;
                            }
                        }
                        ok &= hole_edges
                            .iter()
                            .all(|&(a, b)| cnt.get(&(a, b)).copied().unwrap_or(0) == 1);
                    }
                    two_stage = ok;
                }
                if !two_stage {
                    // Drop unused mid-ring vertices again? They are appended
                    // at the end; fallback re-runs the compaction keeping only
                    // referenced ones, so no harm.
                    added.clear();
                }
            }
        }
        if two_stage {
            self.triangles = kept;
            self.triangles.extend(added);
        } else {
            // Fallback: distance-greedy zipper of the reverse-wound hole loop
            // to the ring (topologically valid; may fold on jagged loops).
            let a_loop: Vec<u32> = ldir.iter().rev().copied().collect();
            let n = a_loop.len();
            let (mut i, mut j) = (0usize, 0usize);
            added.clear();
            while i < n || j < m {
                if i == n {
                    added.push([a_loop[0], ring[(j + 1) % m], ring[j % m]]);
                    j += 1;
                } else if j == m {
                    added.push([a_loop[i], a_loop[(i + 1) % n], ring[j % m]]);
                    i += 1;
                } else {
                    let d_advance_a = {
                        let q = sub(
                            self.rest_positions[a_loop[(i + 1) % n] as usize],
                            self.rest_positions[ring[j % m] as usize],
                        );
                        dot(q, q)
                    };
                    let d_advance_ring = {
                        let q = sub(
                            self.rest_positions[a_loop[i] as usize],
                            self.rest_positions[ring[(j + 1) % m] as usize],
                        );
                        dot(q, q)
                    };
                    if d_advance_a <= d_advance_ring {
                        added.push([a_loop[i], a_loop[(i + 1) % n], ring[j % m]]);
                        i += 1;
                    } else {
                        added.push([a_loop[i], ring[(j + 1) % m], ring[j % m]]);
                        j += 1;
                    }
                }
            }
            self.triangles = kept;
            self.triangles.extend(added);
        }

        // Drop the orphaned pore-floor vertices (nothing references them now)
        // so `vertex_count` is exactly the rendered patch again.
        let n_all = self.rest_positions.len();
        let mut used = vec![false; n_all];
        for t in &self.triangles {
            for &v in t {
                used[v as usize] = true;
            }
        }
        let mut map = vec![u32::MAX; n_all];
        let mut new_n = 0u32;
        for i in 0..n_all {
            if used[i] {
                map[i] = new_n;
                new_n += 1;
            }
        }
        let mut rp = Vec::with_capacity(new_n as usize);
        let mut bd = Vec::with_capacity(new_n as usize);
        let mut an = Vec::with_capacity(new_n as usize);
        let mut bo = Vec::with_capacity(new_n as usize);
        let mut or = Vec::with_capacity(new_n as usize);
        for i in 0..n_all {
            if used[i] {
                rp.push(self.rest_positions[i]);
                bd.push(self.bind[i]);
                an.push(self.anchor[i]);
                bo.push(self.boundary[i]);
                or.push(self.open_rim[i]);
            }
        }
        self.rest_positions = rp;
        self.bind = bd;
        self.anchor = an;
        self.boundary = bo;
        self.open_rim = or;
        self.triangles = self
            .triangles
            .iter()
            .map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]])
            .collect();
    }

    /// Whether patch vertex `i` lies on the open anus aperture's collar ring
    /// (the 8-vertex seam to the tet anal canal mouth).
    pub fn is_open_rim(&self, i: usize) -> bool {
        self.open_rim[i]
    }

    /// Add one collar vertex at rest position `p`: host bind from the nearest
    /// existing bed vertex's host triangle, exact rest-frame local offset,
    /// anchor inherited; boundary=false, open_rim=true.
    fn add_bound_vertex(
        &mut self,
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        p: [f32; 3],
    ) -> Option<u32> {
        let ni = (0..self.rest_positions.len())
            .min_by(|&x, &y| {
                let a = sub(self.rest_positions[x], p);
                let b = sub(self.rest_positions[y], p);
                dot(a, a).partial_cmp(&dot(b, b)).unwrap()
            })?;
        let ti = self.bind[ni].tri as usize;
        let tr = tris[ti];
        let (a, b, cc) = (
            verts[tr[0] as usize],
            verts[tr[1] as usize],
            verts[tr[2] as usize],
        );
        let v0 = sub(b, a);
        let v1 = sub(cc, a);
        let v2 = sub(p, a);
        let d00 = dot(v0, v0);
        let d01 = dot(v0, v1);
        let d11 = dot(v1, v1);
        let d20 = dot(v2, v0);
        let d21 = dot(v2, v1);
        let den = d00 * d11 - d01 * d01;
        if den.abs() < 1e-24 {
            return None;
        }
        let w1 = (d11 * d20 - d01 * d21) / den;
        let w2 = (d00 * d21 - d01 * d20) / den;
        let bary = [1.0 - w1 - w2, w1, w2];
        let base = add(add(mul(a, bary[0]), mul(b, bary[1])), mul(cc, bary[2]));
        let nn = unit(cross(v0, v1));
        let e1 = unit(v0);
        let e2 = cross(nn, e1);
        let d = sub(p, base);
        let local = [dot(d, e1), dot(d, e2), dot(d, nn)];
        let id = self.rest_positions.len() as u32;
        let anc = self.anchor[ni];
        self.rest_positions.push(p);
        self.bind.push(PBind {
            tri: ti as u32,
            bary,
            local,
            rest_area2: length(cross(v0, v1)),
        });
        self.anchor.push(anc);
        self.boundary.push(false);
        self.open_rim.push(true);
        Some(id)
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
