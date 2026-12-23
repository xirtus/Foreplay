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
//!   the body, surrounded by 10 radial pucker folds (0.7 mm peak-to-peak);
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
use crate::skin_bed::Tps;
use std::collections::{HashMap, HashSet};

/// Barycentric divisions per host triangle (n² sub-triangles).
const PDIV: usize = 16;

/// Anus pore: flat-bottom radius (m) → opening diameter 3.4 mm.
pub const ANUS_PORE_RADIUS: f32 = 0.0017;
/// Funnel depth into the body (m).
pub const ANUS_DEPTH: f32 = 0.0050;
/// Outer rim of the funnel/pucker (m).
pub const ANUS_RIM_RADIUS: f32 = 0.0052;
/// Pucker fold count and amplitude (peak-to-peak 2× = 0.7 mm).
pub const ANUS_PUCKER_FOLDS: f32 = 10.0;
pub const ANUS_PUCKER_AMPLITUDE: f32 = 0.00035;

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
        // The block is a rounded window on the posterior crotch skin: below
        // the anterior bed's coverage (y ≤ 0.865 h-relative window), behind
        // the vulva front (z < 0.067), and above the legs (y > 0.70).
        let w = 0.022 * h;
        let in_set: Vec<bool> = verts
            .iter()
            .enumerate()
            .map(|(i, q)| {
                q[0].abs() < w
                    && q[2] > -0.045
                    && q[2] < 0.067
                    && q[1] > 0.65
                    && q[1] < 0.865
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

        // Natural surface: thin-plate spline through the block's untouched
        // coarse vertex heights (x,z -> y). The bulge to the corrected arc is
        // added as an analytic, distance-weighted bump so it vanishes exactly
        // on the block boundary and the spline never has to bridge a step.
        let mut nat_samples: Vec<[f32; 3]> = Vec::with_capacity(block_verts.len());
        for &v in &block_verts {
            let q = verts[v as usize];
            nat_samples.push([q[0], q[2], q[1]]);
        }
        let tps_nat = Tps::fit(&nat_samples);
        // Block boundary polygon in the (x,z) plane for the bulge weight.
        let mut bpoly: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(boundary_edges.len());
        for &(a, b) in &boundary_edges {
            let pa = verts[a as usize];
            let pb = verts[b as usize];
            bpoly.push((pa[0], pa[2], pb[0], pb[2]));
        }
        let dist_to_boundary = |x: f32, z: f32| -> f32 {
            // Smooth-min over the boundary segments (log-sum-exp): a hard
            // min has a crease along the medial axis of the block, which
            // would put a visible ridge down the middle of the perineum.
            const K: f32 = 0.0015;
            let mut sum = 0.0f64;
            for &(ax, az, bx, bz) in &bpoly {
                let ex = bx - ax;
                let ez = bz - az;
                let l2 = ex * ex + ez * ez;
                let t = if l2 > 1e-20 {
                    (((x - ax) * ex + (z - az) * ez) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = ax + ex * t - x;
                let pz = az + ez * t - z;
                let d = (px * px + pz * pz).sqrt();
                sum += (-d / K).exp() as f64;
            }
            if sum <= 0.0 { f32::MAX } else { -K * (sum.ln() as f32) }
        };
        // Width of the bulge's boundary falloff (m). The perineum is 12–25 mm
        // half-wide here; this fades the arc sheet into the natural skin over
        // the outer third of that half-width. At the front (fourchette-side
        // boundary) the skin is much closer to the arc, so the fade is made
        // tight there to keep the raphe on the arc almost to the boundary.
        let d_rise_at = |z: f32| -> f32 { 0.0060 - 0.0042 * smoothstep(0.030, 0.050, z) };
        if std::env::var_os("ANUS_BED_DEBUG").is_some() {
            if let Some(tp) = &tps_nat {
                let mut rmax = 0.0f32;
                for p in &nat_samples {
                    rmax = rmax.max((tp.eval(p[0], p[1]) - p[2]).abs());
                }
                eprintln!(
                    "perineum TPS natural samples {} depth max {} residual {:.4} mm",
                    nat_samples.len(),
                    depth.values().max().copied().unwrap_or(0),
                    rmax * 1000.0
                );
            }
        }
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
                        // Analytic y(x,z) field from the TPS + anus/raphe.
                        let mut y_new = base[1];
                        if !boundary {
                            let nat = tps_nat
                                .as_ref()
                                .map(|tp| tp.eval(base[0], base[2]))
                                .unwrap_or(base[1]);
                            let wb = smoothstep(0.0, d_rise_at(base[2]), dist_to_boundary(base[0], base[2]));
                            let arc = crotch::arc_y(base[2], t);
                            let mut yy = nat + wb * (arc - nat);
                            yy += perineum_relief(base[0], base[2], 0.0, z_anus, z_front);
                            y_new = yy;
                        }
                        let delta = if boundary { 0.0 } else { y_new - base[1] };
                        let mut p = base;
                        p[1] += delta;
                        // rest-frame bind on the parent host triangle
                        let e1 = unit(sub(b, a));
                        let n = unit(cross(sub(b, a), sub(c, a)));
                        let e2 = cross(n, e1);
                        let d = [0.0f32, delta, 0.0f32];
                        let local = [dot(d, e1), dot(d, e2), dot(d, n)];
                        let anchor = if wa >= wb && wa >= wc {
                            tr[0]
                        } else if wb >= wc {
                            tr[1]
                        } else {
                            tr[2]
                        };
                        let id = bed.rest_positions.len() as u32;
                        bed.rest_positions.push(p);
                        bed.bind.push(PBind {
                            tri: ti,
                            bary: [wa, wb, wc],
                            local,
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
