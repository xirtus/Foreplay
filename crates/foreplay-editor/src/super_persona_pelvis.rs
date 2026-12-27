// SPDX-License-Identifier: GPL-3.0-only

//! Opt-in Catmull-Clark pelvic surface stitching & `.obj` control-cage loader
//! for Super Persona Studio (`foreplay-editor`, `GPL-3.0-only`).
//!
//! Normal builds keep `enabled == false` (`EmptySurfaceProvider` — zero genital
//! vertices, zero masked host triangles, byte-identical to the legacy Studio
//! render path). When explicitly enabled by the user, this module seats a
//! smooth pure-quad Catmull-Clark control cage (either the built-in clean
//! starter cage or any user-supplied `.obj` cage exported from the Live
//! Conformer or Blender) directly onto the live deformed MHR preview body's
//! curved crotch saddle, masks strictly interior covered host crotch
//! triangles, and passes the unified stitched mesh into `WgpuRenderDevice`
//! (`PersonaMeshInput`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_physiology::PelvicTissueDrive;

/// Pure-data morphological parameters matching `genny-pelvis::PelvicParameters`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioPelvicParams {
    pub mons_fullness: f32,
    pub outer_fold_fullness: f32,
    pub inner_fold_projection: f32,
    pub hood_coverage: f32,
    pub aperture_width: f32,
    pub posterior_recess_depth: f32,
    pub scale: f32,
}

impl Default for StudioPelvicParams {
    fn default() -> Self {
        Self {
            mons_fullness: 0.35,
            outer_fold_fullness: 0.55,
            inner_fold_projection: 0.45,
            hood_coverage: 0.50,
            aperture_width: 0.15,
            posterior_recess_depth: 0.35,
            scale: 1.0,
        }
    }
}

/// Per-vertex semantic weights linearly interpolated during Catmull-Clark subd.
#[derive(Clone, Copy, Debug, Default)]
struct CageWeights {
    rim: f32,
    mons: f32,
    outer_fold: f32,
    inner_fold: f32,
    hood: f32,
    vestibule: f32,
    posterior_recess: f32,
}

impl CageWeights {
    fn infer(p: Vec3, is_bnd: bool) -> Self {
        let ax = p.x.abs();
        let c2 = |u: f32| -> f32 {
            let r2 = u * u;
            if r2 >= 1.0 { 0.0 } else { (1.0 - r2) * (1.0 - r2) }
        };
        Self {
            rim: if is_bnd { 1.0 } else { 0.0 },
            mons: c2(ax / 0.30) * c2((p.z - 0.30) / 0.22),
            outer_fold: c2((ax - 0.14) / 0.12) * c2((p.z - 0.02) / 0.34),
            inner_fold: c2((ax - 0.06) / 0.06) * c2((p.z - 0.01) / 0.24),
            hood: c2(ax / 0.08) * c2((p.z - 0.16) / 0.12),
            vestibule: c2(ax / 0.07) * c2((p.z + 0.02) / 0.16),
            posterior_recess: c2((ax / 0.10).hypot((p.z + 0.32) / 0.12)),
        }
    }
}

/// Precomputed composed sparse CSR Catmull-Clark linear operator mapping
/// control-cage positions `V_0` directly to subdivided positions `V_L` in one
/// pass with zero `HashMap` lookups and zero intermediate level buffers.
#[derive(Clone, Debug)]
pub struct PelvisSubdStencil {
    control_vertex_count: usize,
    /// CSR row offsets of length `V_L + 1`.
    pub row_offsets: Vec<u32>,
    /// CSR control-cage column indices for each nonzero weight.
    pub col_indices: Vec<u32>,
    /// CSR linear combination weights aligned with `col_indices`.
    pub weights: Vec<f32>,
    /// Precomputed subdivided texture coordinates (`V_L`).
    pub uvs: Vec<Vec2>,
    /// Precomputed triangulated index buffer (`3 * T_L`).
    pub indices: Vec<u32>,
    /// Precomputed boundary vertex mask (`V_L`).
    pub boundary: Vec<bool>,
}

fn finalize_sparse_row(scratch: &mut Vec<(u32, f64)>) -> Vec<(u32, f64)> {
    scratch.sort_unstable_by_key(|&(col, _)| col);
    let mut merged: Vec<(u32, f64)> = Vec::with_capacity(scratch.len());
    for &(col, w) in scratch.iter() {
        if let Some(last) = merged.last_mut()
            && last.0 == col
        {
            last.1 += w;
        } else {
            merged.push((col, w));
        }
    }
    merged.retain(|&(_, w)| w.abs() > 1e-12);
    merged
}

impl PelvisSubdStencil {
    /// Composes `levels.min(3)` rounds of Catmull-Clark subdivision into a
    /// single-pass CSR stencil over the `nv0` base control-cage vertices.
    fn build(nv0: usize, initial_faces: &[Vec<u32>], initial_uvs: &[Vec2], levels: u8) -> Self {
        let mut rows: Vec<Vec<(u32, f64)>> = (0..nv0).map(|i| vec![(i as u32, 1.0)]).collect();
        let mut faces: Vec<Vec<u32>> = initial_faces.to_vec();
        let mut uvs: Vec<Vec2> = initial_uvs.to_vec();
        let mut scratch: Vec<(u32, f64)> = Vec::with_capacity(64);

        for _ in 0..levels.min(3) {
            let nv = rows.len();
            let nf = faces.len();
            let mut face_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(nf);
            let mut face_uv = Vec::with_capacity(nf);
            let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let inv_f64 = 1.0 / m as f64;
                let inv_f32 = 1.0 / m as f32;
                let mut su = Vec2::ZERO;
                scratch.clear();
                for i in 0..m {
                    let v = f[i];
                    for &(col, w) in &rows[v as usize] {
                        scratch.push((col, w * inv_f64));
                    }
                    su += uvs[v as usize];
                    vert_faces[v as usize].push(fi);
                    edge_faces
                        .entry(edge_key(v, f[(i + 1) % m]))
                        .or_default()
                        .push(fi);
                }
                face_rows.push(finalize_sparse_row(&mut scratch));
                face_uv.push(su * inv_f32);
            }

            let mut order: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
            order.sort_unstable();
            let fp_base = nv as u32;
            let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
            let mut edge_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(order.len());

            let total_next = nv + nf + order.len();
            let mut next_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(total_next);
            next_rows.resize_with(nv, Vec::new);
            next_rows.extend(face_rows.iter().cloned());

            let mut next_uv = Vec::with_capacity(total_next);
            next_uv.extend_from_slice(&uvs);
            next_uv.extend_from_slice(&face_uv);

            for e in order {
                let (a, b) = e;
                vert_edges[a as usize].push(e);
                vert_edges[b as usize].push(e);
                let inc = &edge_faces[&e];
                scratch.clear();
                if inc.len() == 2 {
                    for &(col, w) in &rows[a as usize] {
                        scratch.push((col, w * 0.25));
                    }
                    for &(col, w) in &rows[b as usize] {
                        scratch.push((col, w * 0.25));
                    }
                    for &(col, w) in &face_rows[inc[0]] {
                        scratch.push((col, w * 0.25));
                    }
                    for &(col, w) in &face_rows[inc[1]] {
                        scratch.push((col, w * 0.25));
                    }
                } else {
                    for &(col, w) in &rows[a as usize] {
                        scratch.push((col, w * 0.5));
                    }
                    for &(col, w) in &rows[b as usize] {
                        scratch.push((col, w * 0.5));
                    }
                }
                let idx = next_rows.len() as u32;
                next_rows.push(finalize_sparse_row(&mut scratch));
                next_uv.push(0.5 * (uvs[a as usize] + uvs[b as usize]));
                edge_idx.insert(e, idx);
            }

            for v in 0..nv {
                let inc_f = &vert_faces[v];
                let inc_e = &vert_edges[v];
                let n = inc_f.len();
                let bnd_nbrs: Vec<u32> = inc_e
                    .iter()
                    .filter(|e| edge_faces[e].len() == 1)
                    .map(|&(a, b)| if a as usize == v { b } else { a })
                    .collect();
                next_rows[v] = if !bnd_nbrs.is_empty() {
                    if bnd_nbrs.len() == 2 && n >= 2 {
                        scratch.clear();
                        for &(col, w) in &rows[bnd_nbrs[0] as usize] {
                            scratch.push((col, w * 0.125));
                        }
                        for &(col, w) in &rows[v] {
                            scratch.push((col, w * 0.75));
                        }
                        for &(col, w) in &rows[bnd_nbrs[1] as usize] {
                            scratch.push((col, w * 0.125));
                        }
                        finalize_sparse_row(&mut scratch)
                    } else {
                        rows[v].clone()
                    }
                } else if n >= 3 && inc_e.len() == n {
                    let nf_f = n as f64;
                    let face_scale = 1.0 / (nf_f * nf_f);
                    let edge_end_scale = 1.0 / (nf_f * nf_f);
                    let self_scale = (nf_f - 3.0) / nf_f;
                    scratch.clear();
                    for &fi in inc_f {
                        for &(col, w) in &face_rows[fi] {
                            scratch.push((col, w * face_scale));
                        }
                    }
                    for &(a, b) in inc_e {
                        for &(col, w) in &rows[a as usize] {
                            scratch.push((col, w * edge_end_scale));
                        }
                        for &(col, w) in &rows[b as usize] {
                            scratch.push((col, w * edge_end_scale));
                        }
                    }
                    if self_scale != 0.0 {
                        for &(col, w) in &rows[v] {
                            scratch.push((col, w * self_scale));
                        }
                    }
                    finalize_sparse_row(&mut scratch)
                } else {
                    rows[v].clone()
                };
            }

            let mut next_f = Vec::with_capacity(faces.len() * 4);
            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let fp = fp_base + fi as u32;
                for i in 0..m {
                    let v = f[i];
                    let e_next = edge_idx[&edge_key(v, f[(i + 1) % m])];
                    let e_prev = edge_idx[&edge_key(f[(i + m - 1) % m], v)];
                    next_f.push(vec![v, e_next, fp, e_prev]);
                }
            }
            rows = next_rows;
            faces = next_f;
            uvs = next_uv;
        }

        let boundary = boundary_mask(rows.len(), &faces);
        let mut indices = Vec::with_capacity(faces.len() * 6);
        for f in &faces {
            if f.len() == 4 {
                indices.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
            } else if f.len() >= 3 {
                for i in 1..(f.len() - 1) {
                    indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                }
            }
        }

        let total_nnz: usize = rows.iter().map(Vec::len).sum();
        let mut row_offsets = Vec::with_capacity(rows.len() + 1);
        let mut col_indices = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        row_offsets.push(0);
        for row in &rows {
            for &(col, w) in row {
                col_indices.push(col);
                weights.push(w as f32);
            }
            row_offsets.push(col_indices.len() as u32);
        }

        Self {
            control_vertex_count: nv0,
            row_offsets,
            col_indices,
            weights,
            uvs,
            indices,
            boundary,
        }
    }

    /// Evaluates subdivided vertex positions directly from deformed control-cage
    /// positions in a single flat CSR pass.
    #[must_use]
    pub fn evaluate_positions(&self, deformed: &[Vec3]) -> Vec<Vec3> {
        let out_len = self.row_offsets.len().saturating_sub(1);
        assert!(
            deformed.len() >= self.control_vertex_count,
            "PelvisSubdStencil expects at least {} control vertices, got {}",
            self.control_vertex_count,
            deformed.len()
        );
        let mut out = Vec::with_capacity(out_len);
        let cols = &self.col_indices;
        let weights = &self.weights;
        for win in self.row_offsets.windows(2) {
            let start = win[0] as usize;
            let end = win[1] as usize;
            let mut acc = Vec3::ZERO;
            for (&col, &w) in cols[start..end].iter().zip(&weights[start..end]) {
                acc += deformed[col as usize] * w;
            }
            out.push(acc);
        }
        out
    }
}

/// Low-poly Catmull-Clark control cage loaded from built-in starter or `.obj`.
#[derive(Clone, Debug)]
pub struct StudioPelvicCage {
    pub label: String,
    vertices: Vec<Vec3>,
    faces: Vec<Vec<u32>>,
    weights: Vec<CageWeights>,
    uvs: Vec<Vec2>,
    stencil_cache: Arc<[OnceLock<PelvisSubdStencil>; 4]>,
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn boundary_mask(nv: usize, faces: &[Vec<u32>]) -> Vec<bool> {
    let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces {
        let m = f.len();
        for i in 0..m {
            *cnt.entry(edge_key(f[i], f[(i + 1) % m])).or_insert(0) += 1;
        }
    }
    let mut mask = vec![false; nv];
    for (&(a, b), &c) in &cnt {
        if c == 1 {
            mask[a as usize] = true;
            mask[b as usize] = true;
        }
    }
    mask
}

impl StudioPelvicCage {
    /// Clean, bilaterally symmetric `13 x 15` pure-quad starter cage with
    /// outward `+Y` winding (`[a, c, d, b]`).
    #[must_use]
    pub fn starter() -> Self {
        const NX: usize = 13;
        const NZ: usize = 15;
        let hw = 0.34f32;
        let hl = 0.48f32;
        let depth = 0.11f32;
        let c2 = |u: f32| -> f32 {
            let r2 = u * u;
            if r2 >= 1.0 { 0.0 } else { (1.0 - r2) * (1.0 - r2) }
        };
        let ss = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let mut vertices = Vec::with_capacity(NX * NZ);
        let mut weights = Vec::with_capacity(NX * NZ);
        let mut uvs = Vec::with_capacity(NX * NZ);
        for j in 0..NZ {
            let v = j as f32 / (NZ - 1) as f32;
            let s = -1.0 + 2.0 * v;
            let z = s * hl;
            let wv = ss(0.0, 0.22, v) * (1.0 - ss(0.78, 1.0, v));
            for i in 0..NX {
                let u = i as f32 / (NX - 1) as f32;
                let r = -1.0 + 2.0 * u;
                let x = r * hw;
                let ar = r.abs();
                let wu = 1.0 - ss(0.75, 1.0, ar);
                let ew = wu * wv;
                let is_b = i == 0 || i == NX - 1 || j == 0 || j == NZ - 1;
                let mons = c2(r / 0.78) * c2((s - 0.48) / 0.36);
                let outer = c2((ar - 0.36) / 0.32) * c2((s - 0.04) / 0.62);
                let inner = c2((ar - 0.16) / 0.18) * c2((s - 0.02) / 0.42);
                let hood = c2(r / 0.30) * c2((s - 0.28) / 0.22);
                let vest = c2(r / 0.16) * c2((s + 0.04) / 0.28);
                let post = c2((r / 0.28).hypot((s + 0.56) / 0.24));
                let y = (0.42 * mons + 0.35 * outer + 0.18 * inner + 0.22 * hood
                    - 0.22 * vest
                    - 0.18 * post)
                    * depth
                    * ew;
                vertices.push(Vec3::new(x, y, z));
                uvs.push(Vec2::new(u, v));
                weights.push(CageWeights {
                    rim: if is_b { 1.0 } else { 0.0 },
                    mons: (mons * ew).clamp(0.0, 1.0),
                    outer_fold: (outer * ew).clamp(0.0, 1.0),
                    inner_fold: (inner * ew).clamp(0.0, 1.0),
                    hood: (hood * ew).clamp(0.0, 1.0),
                    vestibule: (vest * ew).clamp(0.0, 1.0),
                    posterior_recess: (post * ew).clamp(0.0, 1.0),
                });
            }
        }
        let mut faces = Vec::with_capacity((NX - 1) * (NZ - 1));
        for j in 0..(NZ - 1) {
            for i in 0..(NX - 1) {
                let a = (j * NX + i) as u32;
                let b = a + 1;
                let c = a + NX as u32;
                let d = c + 1;
                faces.push(vec![a, c, d, b]);
            }
        }
        Self {
            label: "genny-pelvis.subd_cage(starter_13x15)".to_string(),
            vertices,
            faces,
            weights,
            uvs,
            stencil_cache: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        }
    }

    /// Parses a Wavefront `.obj` control cage (`v`, `f`).
    pub fn from_obj_str(label: impl Into<String>, src: &str) -> Result<Self, String> {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for (line_no, raw) in src.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut toks = line.split_whitespace();
            match toks.next() {
                Some("v") => {
                    let (Some(xs), Some(ys), Some(zs)) = (toks.next(), toks.next(), toks.next())
                    else {
                        return Err(format!("invalid vertex on line {}", line_no + 1));
                    };
                    let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    else {
                        return Err(format!("bad float on line {}", line_no + 1));
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(format!("non-finite vertex on line {}", line_no + 1));
                    }
                    vertices.push(Vec3::new(x, y, z));
                }
                Some("f") => {
                    let mut fv = Vec::with_capacity(4);
                    for tok in toks {
                        let vt = tok.split('/').next().unwrap_or("");
                        let idx = vt
                            .parse::<i64>()
                            .map_err(|_| format!("bad face index on line {}", line_no + 1))?;
                        let r = if idx > 0 {
                            idx - 1
                        } else if idx < 0 {
                            vertices.len() as i64 + idx
                        } else {
                            return Err(format!("zero face index on line {}", line_no + 1));
                        };
                        if r < 0 || r as usize >= vertices.len() {
                            return Err(format!("face index out of range on line {}", line_no + 1));
                        }
                        fv.push(r as u32);
                    }
                    if fv.len() >= 3 {
                        faces.push(fv);
                    }
                }
                _ => {}
            }
        }
        if vertices.is_empty() || faces.is_empty() {
            return Err("control cage OBJ has no vertices or faces".to_string());
        }
        let bnd = boundary_mask(vertices.len(), &faces);
        let weights = vertices
            .iter()
            .zip(&bnd)
            .map(|(&p, &is_b)| CageWeights::infer(p, is_b))
            .collect();
        let (mut minx, mut maxx, mut minz, mut maxz) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &vertices {
            minx = minx.min(p.x);
            maxx = maxx.max(p.x);
            minz = minz.min(p.z);
            maxz = maxz.max(p.z);
        }
        let sx = (maxx - minx).max(1e-4);
        let sz = (maxz - minz).max(1e-4);
        let uvs = vertices
            .iter()
            .map(|p| Vec2::new((p.x - minx) / sx, (p.z - minz) / sz))
            .collect();
        Ok(Self {
            label: label.into(),
            vertices,
            faces,
            weights,
            uvs,
            stencil_cache: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        })
    }

    /// Loads a Wavefront `.obj` control cage from disk.
    pub fn from_obj_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p)
            .map_err(|e| format!("failed to read cage {}: {e}", p.display()))?;
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("custom.obj");
        Self::from_obj_str(format!("genny-pelvis.subd_cage({name})"), &raw)
    }

    /// Returns exact `(vertex_count, triangle_count)` after `levels` rounds of
    /// Catmull-Clark subdivision without constructing a dummy mesh.
    #[must_use]
    pub fn subdivided_counts(&self, levels: u8) -> (usize, usize) {
        let mut edges = std::collections::HashSet::with_capacity(self.faces.len() * 4);
        let mut corner_sum = 0usize;
        for f in &self.faces {
            let m = f.len();
            corner_sum += m;
            for i in 0..m {
                edges.insert(edge_key(f[i], f[(i + 1) % m]));
            }
        }
        let mut v = self.vertices.len();
        let mut e = edges.len();
        let mut f = self.faces.len();
        for lvl in 0..levels.min(3) {
            let next_f = if lvl == 0 { corner_sum } else { f * 4 };
            let next_v = v + e + f;
            let next_e = 2 * e + next_f;
            v = next_v;
            e = next_e;
            f = next_f;
        }
        (v, f * 2)
    }

    /// Returns the cached sparse CSR Catmull-Clark stencil for `levels`
    /// (clamped to `0..=3`), building it lazily once per `(cage, level)`.
    #[must_use]
    pub fn stencil(&self, levels: u8) -> &PelvisSubdStencil {
        let lvl = levels.min(3);
        self.stencil_cache[lvl as usize].get_or_init(|| {
            PelvisSubdStencil::build(self.vertices.len(), &self.faces, &self.uvs, lvl)
        })
    }

    /// Subdivides `levels` times with Catmull-Clark smoothing and triangulates
    /// via the cached sparse CSR stencil.
    #[must_use]
    pub fn subdivide(
        &self,
        deformed: &[Vec3],
        levels: u8,
    ) -> (Vec<Vec3>, Vec<Vec2>, Vec<u32>, Vec<bool>) {
        let stencil = self.stencil(levels);
        let verts = stencil.evaluate_positions(deformed);
        (
            verts,
            stencil.uvs.clone(),
            stencil.indices.clone(),
            stencil.boundary.clone(),
        )
    }

    /// Original `HashMap`-based multi-pass Catmull-Clark reference kept under
    /// `#[cfg(test)]` for exact parity and speedup regression verification.
    #[cfg(test)]
    fn subdivide_reference(
        &self,
        deformed: &[Vec3],
        levels: u8,
    ) -> (Vec<Vec3>, Vec<Vec2>, Vec<u32>, Vec<bool>) {
        let mut verts = deformed.to_vec();
        let mut faces = self.faces.clone();
        let mut uvs = self.uvs.clone();

        for _ in 0..levels.min(3) {
            let nv = verts.len();
            let nf = faces.len();
            let mut face_pos = Vec::with_capacity(nf);
            let mut face_uv = Vec::with_capacity(nf);
            let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let inv = 1.0 / m as f32;
                let mut sp = Vec3::ZERO;
                let mut su = Vec2::ZERO;
                for i in 0..m {
                    let v = f[i];
                    sp += verts[v as usize];
                    su += uvs[v as usize];
                    vert_faces[v as usize].push(fi);
                    edge_faces
                        .entry(edge_key(v, f[(i + 1) % m]))
                        .or_default()
                        .push(fi);
                }
                face_pos.push(sp * inv);
                face_uv.push(su * inv);
            }

            let mut next_v = vec![Vec3::ZERO; nv];
            let mut next_uv = vec![Vec2::ZERO; nv];
            let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
            let mut edge_idx: HashMap<(u32, u32), u32> = HashMap::new();
            let mut order: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
            order.sort_unstable();
            let fp_base = nv as u32;
            next_v.extend_from_slice(&face_pos);
            next_uv.extend_from_slice(&face_uv);

            for e in order {
                let (a, b) = e;
                vert_edges[a as usize].push(e);
                vert_edges[b as usize].push(e);
                let inc = &edge_faces[&e];
                let ep = if inc.len() == 2 {
                    0.25 * (verts[a as usize]
                        + verts[b as usize]
                        + face_pos[inc[0]]
                        + face_pos[inc[1]])
                } else {
                    0.5 * (verts[a as usize] + verts[b as usize])
                };
                let idx = next_v.len() as u32;
                next_v.push(ep);
                next_uv.push(0.5 * (uvs[a as usize] + uvs[b as usize]));
                edge_idx.insert(e, idx);
            }

            for v in 0..nv {
                let p = verts[v];
                let inc_f = &vert_faces[v];
                let inc_e = &vert_edges[v];
                let n = inc_f.len();
                let bnd_nbrs: Vec<u32> = inc_e
                    .iter()
                    .filter(|e| edge_faces[e].len() == 1)
                    .map(|&(a, b)| if a as usize == v { b } else { a })
                    .collect();
                next_v[v] = if !bnd_nbrs.is_empty() {
                    if bnd_nbrs.len() == 2 && n >= 2 {
                        (verts[bnd_nbrs[0] as usize] + 6.0 * p + verts[bnd_nbrs[1] as usize]) / 8.0
                    } else {
                        p
                    }
                } else if n >= 3 && inc_e.len() == n {
                    let f_avg = inc_f.iter().map(|&fi| face_pos[fi]).sum::<Vec3>() / n as f32;
                    let r_avg = inc_e
                        .iter()
                        .map(|&(a, b)| 0.5 * (verts[a as usize] + verts[b as usize]))
                        .sum::<Vec3>()
                        / n as f32;
                    let nf_f = n as f32;
                    (f_avg + 2.0 * r_avg + (nf_f - 3.0) * p) / nf_f
                } else {
                    p
                };
                next_uv[v] = uvs[v];
            }

            let mut next_f = Vec::with_capacity(faces.len() * 4);
            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let fp = fp_base + fi as u32;
                for i in 0..m {
                    let v = f[i];
                    let e_next = edge_idx[&edge_key(v, f[(i + 1) % m])];
                    let e_prev = edge_idx[&edge_key(f[(i + m - 1) % m], v)];
                    next_f.push(vec![v, e_next, fp, e_prev]);
                }
            }
            verts = next_v;
            faces = next_f;
            uvs = next_uv;
        }

        let bnd = boundary_mask(verts.len(), &faces);
        let mut indices = Vec::with_capacity(faces.len() * 6);
        for f in &faces {
            if f.len() == 4 {
                indices.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
            } else if f.len() >= 3 {
                for i in 1..(f.len() - 1) {
                    indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                }
            }
        }
        (verts, uvs, indices, bnd)
    }
}

/// Studio configuration for the opt-in pelvic surface slot (`enabled = false`
/// by default keeps normal builds zero-geometry).
#[derive(Clone, Debug)]
pub struct StudioPelvicSurfaceConfig {
    pub enabled: bool,
    pub subd_levels: u8,
    pub params: StudioPelvicParams,
    pub cage_path: Option<String>,
    pub cage: StudioPelvicCage,
}

impl Default for StudioPelvicSurfaceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            subd_levels: 2,
            params: StudioPelvicParams::default(),
            cage_path: None,
            cage: StudioPelvicCage::starter(),
        }
    }
}

impl StudioPelvicSurfaceConfig {
    /// Replaces the active control cage from a Wavefront `.obj` file on disk.
    pub fn load_obj_cage(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        let cage = StudioPelvicCage::from_obj_file(p)?;
        self.cage = cage;
        self.cage_path = Some(p.display().to_string());
        Ok(())
    }

    /// Exact subdivided `(vertex_count, triangle_count)` for the active cage.
    #[must_use]
    pub fn subdivided_counts(&self) -> (usize, usize) {
        self.cage.subdivided_counts(self.subd_levels)
    }

    /// Resets back to the built-in clean `13 x 15` starter cage.
    pub fn reset_to_starter_cage(&mut self) {
        self.cage = StudioPelvicCage::starter();
        self.cage_path = None;
    }
}

/// Unified host + opt-in pelvic mesh ready for `PersonaMeshInput`.
#[derive(Clone, Debug)]
pub struct StitchedPreviewMesh {
    pub positions: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
    pub pelvis_vertex_count: usize,
    pub pelvis_triangle_count: usize,
    pub masked_host_triangles: usize,
}

/// Fits a smooth 6-term curved saddle `H(x, z)` directly to nearby host crotch
/// vertices so the pelvic patch seats flush on ANY deformed MHR body.
fn fit_host_saddle(pts: &[Vec3]) -> [f64; 6] {
    if pts.len() < 12 {
        return [0.0; 6];
    }
    let mut ata = [[0.0f64; 6]; 6];
    let mut atb = [0.0f64; 6];
    for p in pts {
        let (x, y, z) = (f64::from(p.x), f64::from(p.y), f64::from(p.z));
        let (x2, z2) = (x * x, z * z);
        let phi = [1.0, z, x2, z2, z2 * z, x2 * z];
        for r in 0..6 {
            atb[r] += phi[r] * y;
            for c in 0..6 {
                ata[r][c] += phi[r] * phi[c];
            }
        }
    }
    let reg = 1e-3 * pts.len() as f64;
    for i in 1..6 {
        ata[i][i] += reg;
    }
    ata[0][0] += 1e-6;
    for col in 0..6 {
        let mut piv = col;
        for r in (col + 1)..6 {
            if ata[r][col].abs() > ata[piv][col].abs() {
                piv = r;
            }
        }
        if ata[piv][col].abs() < 1e-12 {
            return [0.0; 6];
        }
        ata.swap(col, piv);
        atb.swap(col, piv);
        let d = ata[col][col];
        for r in (col + 1)..6 {
            let f = ata[r][col] / d;
            for c in col..6 {
                ata[r][c] -= f * ata[col][c];
            }
            atb[r] -= f * atb[col];
        }
    }
    let mut x = [0.0f64; 6];
    for r in (0..6).rev() {
        let mut s = atb[r];
        for c in (r + 1)..6 {
            s -= ata[r][c] * x[c];
        }
        x[r] = s / ata[r][r];
    }
    x
}

fn eval_saddle(c: &[f64; 6], x: f32, z: f32) -> f32 {
    let (xf, zf) = (f64::from(x), f64::from(z));
    let (x2, z2) = (xf * xf, zf * zf);
    (c[0] + c[1] * zf + c[2] * x2 + c[3] * z2 + c[4] * z2 * zf + c[5] * x2 * zf) as f32
}

/// Stitches the opt-in Catmull-Clark pelvic surface onto any live deformed MHR
/// preview mesh. When `cfg.enabled == false`, returns the exact host mesh
/// untouched (`pelvis_vertex_count == 0`, `masked_host_triangles == 0`).
#[must_use]
pub fn stitch_pelvic_surface_onto_preview_mesh(
    host_positions: &[Vec3],
    host_indices: &[u32],
    host_uvs: &[Vec2],
    cfg: &StudioPelvicSurfaceConfig,
    drive: &PelvicTissueDrive,
    anatomy_bus: Option<&[(Quat, Option<Vec3>)]>,
) -> StitchedPreviewMesh {
    if !cfg.enabled || host_positions.is_empty() || host_indices.len() < 3 {
        return StitchedPreviewMesh {
            positions: host_positions.to_vec(),
            uvs: host_uvs.to_vec(),
            indices: host_indices.to_vec(),
            pelvis_vertex_count: 0,
            pelvis_triangle_count: 0,
            masked_host_triangles: 0,
        };
    }

    // Detect character stature & midline crotch nadir directly from deformed MHR skin.
    let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
    for p in host_positions {
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let h = (max_y - min_y).max(1.2);
    let mut nadir: Option<Vec3> = None;
    for &p in host_positions {
        if p.x.abs() < 0.006
            && p.y > min_y + 0.35 * h
            && p.y < min_y + 0.60 * h
            && nadir.is_none_or(|c| p.y < c.y)
        {
            nadir = Some(p);
        }
    }
    if nadir.is_none() {
        for &p in host_positions {
            if p.x.abs() < 0.018
                && p.y > min_y + 0.35 * h
                && p.y < min_y + 0.60 * h
                && nadir.is_none_or(|c| p.y < c.y)
            {
                nadir = Some(p);
            }
        }
    }
    let scale_h = h / 1.72;
    let origin = if let Some(raw_nadir) = nadir {
        Vec3::new(0.0, raw_nadir.y + 0.014 * scale_h, raw_nadir.z + 0.026 * scale_h)
    } else {
        Vec3::new(0.0, min_y + 0.48 * h, 0.0)
    };
    let span = (0.055 * h) * cfg.params.scale.clamp(0.4, 2.0);
    let x_ax = Vec3::X;
    let out_ax = Vec3::new(0.0, -0.85, 0.52).normalize();
    let z_ax = Vec3::new(0.0, 0.52, 0.85).normalize();

    // Fit smooth saddle to nearby host crotch vertices.
    let mut local_crotch = Vec::new();
    for &p in host_positions {
        let rel = p - origin;
        let lx = rel.dot(x_ax) / span;
        let lz = rel.dot(z_ax) / span;
        let ly = rel.dot(out_ax) / span;
        if lx.abs() <= 0.50 && lz.abs() <= 0.65 && ly >= -0.60 && ly <= 0.50 {
            local_crotch.push(Vec3::new(lx, ly, lz));
        }
    }
    let saddle = fit_host_saddle(&local_crotch);

    // Route ALL channels in the isolated /rig/biped/anatomy bus (never drop 1..N).
    let mut bus_spread = 0.0f32;
    let mut bus_off = Vec3::ZERO;
    let mut ch_morph = [0.0f32; 6];
    if let Some(preds) = anatomy_bus
        && !preds.is_empty()
    {
        let mut off_sum = Vec3::ZERO;
        let mut off_count = 0u32;
        let mut angle_sum = 0.0f32;
        for (idx, &(q, pos)) in preds.iter().enumerate() {
            if q.is_finite() {
                let ang = q.angle_between(Quat::IDENTITY);
                if ang.is_finite() {
                    let weight = if idx == 0 { 1.0 } else { 0.5 };
                    angle_sum += ang * weight;
                    ch_morph[idx % 6] += (ang * 0.015).clamp(0.0, 0.025);
                }
            }
            if let Some(v) = pos
                && v.is_finite()
            {
                let l = v.length();
                let clamped = if l > 0.12 { v * (0.12 / l) } else { v };
                off_sum += clamped;
                off_count += 1;
            }
        }
        bus_spread = (angle_sum * 0.25).clamp(0.0, 0.45);
        if off_count > 0 {
            let avg = off_sum / off_count as f32;
            let l = avg.length();
            bus_off = if l > 0.12 { avg * (0.12 / l) } else { avg };
        }
    }

    // Deform control cage BEFORE subdivision so all morphs stay C2 smooth.
    let d = drive.sanitized();
    let p = cfg.params;
    let aperture = (p.aperture_width + bus_spread + 0.12 * d.engorgement).clamp(0.0, 1.0);
    let deformed: Vec<Vec3> = cfg
        .cage
        .vertices
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let w = cfg.cage.weights.get(i).copied().unwrap_or_default();
            let free = (1.0 - w.rim).clamp(0.0, 1.0);
            let mut x = v.x;
            let mut z = v.z;
            let mut y = v.y;
            if free > 0.0 {
                y += (0.040 * p.mons_fullness + ch_morph[0]) * w.mons * free;
                y += (0.032 * p.outer_fold_fullness + 0.024 * d.engorgement + ch_morph[1])
                    * w.outer_fold
                    * free;
                y += (0.036 * p.inner_fold_projection + 0.026 * d.engorgement + ch_morph[2])
                    * w.inner_fold
                    * free;
                y += (0.030 * (p.hood_coverage - 0.5) + 0.018 * d.engorgement + ch_morph[3])
                    * w.hood
                    * free;
                let side = (v.x / 0.06).clamp(-1.0, 1.0);
                x += side * 0.032 * aperture * w.inner_fold * free;
                y -= (0.034 * aperture + ch_morph[4]) * w.vestibule * free;
                y -= (0.028 * p.posterior_recess_depth + ch_morph[5])
                    * w.posterior_recess
                    * free;
                let bw = (w.inner_fold + w.hood + w.vestibule).clamp(0.0, 1.0) * free;
                x += bus_off.x * bw;
                y += bus_off.y * bw;
                z += bus_off.z * bw;
            } else {
                y = 0.0;
            }
            Vec3::new(x, y, z)
        })
        .collect();

    let stencil = cfg.cage.stencil(cfg.subd_levels);
    let sub_pos = stencil.evaluate_positions(&deformed);
    let sub_uv = &stencil.uvs;
    let sub_idx = &stencil.indices;
    let (mut min_lx, mut max_lx, mut min_lz, mut max_lz) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for lp in &sub_pos {
        min_lx = min_lx.min(lp.x);
        max_lx = max_lx.max(lp.x);
        min_lz = min_lz.min(lp.z);
        max_lz = max_lz.max(lp.z);
    }

    // Mask strictly interior covered host crotch triangles (zero z-fighting, zero rim hole).
    let mut indices = Vec::with_capacity(host_indices.len() + sub_idx.len());
    let mut masked_host_triangles = 0usize;
    let ix0 = min_lx * 0.78;
    let ix1 = max_lx * 0.78;
    let iz0 = min_lz * 0.78;
    let iz1 = max_lz * 0.78;
    for tri in host_indices.chunks_exact(3) {
        let a = host_positions[tri[0] as usize];
        let b = host_positions[tri[1] as usize];
        let c = host_positions[tri[2] as usize];
        let rel = (a + b + c) / 3.0 - origin;
        let lx = rel.dot(x_ax) / span;
        let lz = rel.dot(z_ax) / span;
        let ly = rel.dot(out_ax) / span;
        if lx > ix0 && lx < ix1 && lz > iz0 && lz < iz1 && ly > -0.35 {
            masked_host_triangles += 1;
        } else {
            indices.extend_from_slice(tri);
        }
    }

    let mut positions = host_positions.to_vec();
    let mut uvs = if host_uvs.len() == host_positions.len() {
        host_uvs.to_vec()
    } else {
        vec![Vec2::ZERO; host_positions.len()]
    };
    let v_base = positions.len() as u32;
    for (lp, luv) in sub_pos.iter().zip(sub_uv.iter()) {
        let sy = eval_saddle(&saddle, lp.x, lp.z);
        let wp = origin + x_ax * (lp.x * span) + out_ax * ((sy + lp.y) * span) + z_ax * (lp.z * span);
        positions.push(wp);
        uvs.push(*luv);
    }
    for &i in sub_idx {
        indices.push(v_base + i);
    }

    StitchedPreviewMesh {
        positions,
        uvs,
        indices,
        pelvis_vertex_count: sub_pos.len(),
        pelvis_triangle_count: sub_idx.len() / 3,
        masked_host_triangles,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_crotch_host() -> (Vec<Vec3>, Vec<u32>, Vec<Vec2>) {
        // Small curved MHR-proportioned standing sheet (feet at 0, head at 1.72, crotch at ~0.84).
        let mut pos = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        let (nx, nz) = (9usize, 9usize);
        for j in 0..nz {
            let v = j as f32 / (nz - 1) as f32;
            let z = -0.10 + 0.20 * v;
            for i in 0..nx {
                let u = i as f32 / (nx - 1) as f32;
                let x = -0.09 + 0.18 * u;
                let y = 0.84 + 0.3 * x * x - 0.5 * z * z;
                pos.push(Vec3::new(x, y, z));
                uv.push(Vec2::new(u, v));
            }
        }
        for j in 0..(nz - 1) {
            for i in 0..(nx - 1) {
                let a = (j * nx + i) as u32;
                idx.extend_from_slice(&[a, a + nx as u32, a + nx as u32 + 1, a, a + nx as u32 + 1, a + 1]);
            }
        }
        // Add head/foot sentinel verts so stature detection reads 1.72 m.
        pos.push(Vec3::new(0.0, 0.0, 0.0));
        uv.push(Vec2::ZERO);
        pos.push(Vec3::new(0.0, 1.72, 0.0));
        uv.push(Vec2::ZERO);
        (pos, idx, uv)
    }

    #[test]
    fn disabled_config_leaves_host_mesh_untouched() {
        let (pos, idx, uv) = synthetic_crotch_host();
        let cfg = StudioPelvicSurfaceConfig::default();
        assert!(!cfg.enabled);
        let out = stitch_pelvic_surface_onto_preview_mesh(
            &pos,
            &idx,
            &uv,
            &cfg,
            &PelvicTissueDrive::default(),
            None,
        );
        assert_eq!(out.pelvis_vertex_count, 0);
        assert_eq!(out.pelvis_triangle_count, 0);
        assert_eq!(out.masked_host_triangles, 0);
        assert_eq!(out.positions.len(), pos.len());
        assert_eq!(out.indices.len(), idx.len());
    }

    #[test]
    fn enabled_cage_stitches_masks_crotch_and_loads_custom_obj() {
        let (pos, idx, uv) = synthetic_crotch_host();
        let mut cfg = StudioPelvicSurfaceConfig::default();
        cfg.enabled = true;
        let drive = PelvicTissueDrive {
            engorgement: 0.7,
            color_shift: 0.6,
            ..PelvicTissueDrive::default()
        };
        let bus = [(Quat::from_rotation_x(0.3), Some(Vec3::new(0.0, 0.01, 0.0)))];
        let out = stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, Some(&bus));
        let (exp_v, exp_t) = cfg.subdivided_counts();
        assert_eq!(out.pelvis_vertex_count, exp_v);
        assert_eq!(out.pelvis_triangle_count, exp_t);
        assert!(out.pelvis_vertex_count > 1000);
        assert!(out.pelvis_triangle_count > 1500);
        assert!(out.masked_host_triangles > 0);
        assert!(out.indices.iter().all(|&i| (i as usize) < out.positions.len()));
        assert!(out.positions.iter().all(|p| p.is_finite()));

        // Verify higher anatomy channels (1..13) are NOT dropped!
        let base_bus = vec![(Quat::IDENTITY, Some(Vec3::ZERO)); 13];
        let mut ch7_bus = base_bus.clone();
        ch7_bus[7] = (Quat::from_rotation_y(0.65), Some(Vec3::new(0.0, 0.02, 0.01)));
        let out_base = stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, Some(&base_bus));
        let out_ch7 = stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, Some(&ch7_bus));
        let max_delta = out_base
            .positions
            .iter()
            .zip(&out_ch7.positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        assert!(max_delta > 1e-4, "channel 7 must visibly displace cage, got {max_delta}");

        // Verify custom minimal quad OBJ parses & stitches cleanly.
        let obj = "v -0.3 0 -0.4\nv 0.3 0 -0.4\nv 0.3 0 0.4\nv -0.3 0 0.4\nf 1 4 3 2\n";
        let custom = StudioPelvicCage::from_obj_str("test_custom", obj).expect("parse custom OBJ");
        cfg.cage = custom;
        let out2 = stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, None);
        let (exp_v2, exp_t2) = cfg.subdivided_counts();
        assert_eq!(out2.pelvis_vertex_count, exp_v2);
        assert_eq!(out2.pelvis_triangle_count, exp_t2);
    }

    #[test]
    fn csr_stencil_matches_reference_catmull_clark_all_levels_and_mixed_obj() {
        // Compile-time trait check: Clone + Debug + Send + Sync.
        fn assert_traits<T: Clone + std::fmt::Debug + Send + Sync>() {}
        assert_traits::<StudioPelvicCage>();
        assert_traits::<PelvisSubdStencil>();

        // 1. Built-in 13x15 starter cage with non-trivial smooth+asymmetric deformation.
        let starter = StudioPelvicCage::starter();
        let deformed_starter: Vec<Vec3> = starter
            .vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let t = i as f32 * 0.37;
                p + Vec3::new(0.03 * t.sin(), 0.04 * (t * 1.3).cos(), 0.025 * (t * 0.7).sin())
            })
            .collect();

        // 2. Non-grid mixed quad + triangle custom OBJ cage (extraordinary valence + boundary).
        let mixed_obj = "\
v -0.30 0.00 -0.40
v  0.00 0.02 -0.42
v  0.30 0.00 -0.40
v -0.32 0.01  0.00
v  0.00 0.06  0.00
v  0.32 0.01  0.00
v -0.25 0.00  0.38
v  0.00 0.03  0.45
v  0.25 0.00  0.38
v  0.00 0.01  0.60
f 1 4 5 2
f 2 5 6 3
f 4 7 8 5
f 5 8 9 6
f 7 10 8
f 8 10 9
";
        let mixed = StudioPelvicCage::from_obj_str("mixed_quad_tri", mixed_obj)
            .expect("parse mixed quad+tri OBJ");
        let deformed_mixed: Vec<Vec3> = mixed
            .vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let t = i as f32 * 0.83;
                p + Vec3::new(0.04 * t.cos(), 0.05 * t.sin(), -0.02 * (t * 0.5).cos())
            })
            .collect();

        for (name, cage, deformed) in [
            ("starter_13x15", &starter, &deformed_starter),
            ("mixed_quad_tri", &mixed, &deformed_mixed),
        ] {
            for lvl in 0..=3u8 {
                let (ref_pos, ref_uv, ref_idx, ref_bnd) = cage.subdivide_reference(deformed, lvl);
                let (csr_pos, csr_uv, csr_idx, csr_bnd) = cage.subdivide(deformed, lvl);

                assert_eq!(csr_pos.len(), ref_pos.len(), "{name} lvl {lvl}: vert count");
                assert_eq!(csr_uv.len(), ref_uv.len(), "{name} lvl {lvl}: uv count");
                assert_eq!(csr_idx, ref_idx, "{name} lvl {lvl}: index buffer mismatch");
                assert_eq!(csr_bnd, ref_bnd, "{name} lvl {lvl}: boundary mask mismatch");

                let max_pos_err = csr_pos
                    .iter()
                    .zip(&ref_pos)
                    .map(|(a, b)| a.distance(*b))
                    .fold(0.0f32, f32::max);
                let max_uv_err = csr_uv
                    .iter()
                    .zip(&ref_uv)
                    .map(|(a, b)| a.distance(*b))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_pos_err < 1e-5,
                    "{name} lvl {lvl}: max_pos_err={max_pos_err:.3e} (>= 1e-5)"
                );
                assert!(
                    max_uv_err < 1e-5,
                    "{name} lvl {lvl}: max_uv_err={max_uv_err:.3e} (>= 1e-5)"
                );
            }
        }
    }

    #[test]
    fn csr_stencil_catmull_clark_release_speedup_gate() {
        let cage = StudioPelvicCage::starter();
        let deformed: Vec<Vec3> = cage
            .vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let t = i as f32 * 0.29;
                p + Vec3::new(0.02 * t.sin(), 0.03 * t.cos(), 0.015 * (t * 0.5).sin())
            })
            .collect();

        // Warm up CSR stencil cache for level 2.
        let warm = cage.subdivide(&deformed, 2);
        let ref_once = cage.subdivide_reference(&deformed, 2);
        assert_eq!(warm.0.len(), ref_once.0.len());
        assert_eq!(warm.2, ref_once.2);

        const ITERS: usize = 64;

        let t_ref = std::time::Instant::now();
        for _ in 0..ITERS {
            let res = cage.subdivide_reference(std::hint::black_box(&deformed), 2);
            std::hint::black_box(res);
        }
        let ref_us = t_ref.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t_csr = std::time::Instant::now();
        for _ in 0..ITERS {
            let res = cage.subdivide(std::hint::black_box(&deformed), 2);
            std::hint::black_box(res);
        }
        let csr_us = t_csr.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t_eval = std::time::Instant::now();
        let stencil = cage.stencil(2);
        for _ in 0..ITERS {
            let res = stencil.evaluate_positions(std::hint::black_box(&deformed));
            std::hint::black_box(res);
        }
        let eval_us = t_eval.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let speedup = ref_us / csr_us.max(1e-9);
        let eval_speedup = ref_us / eval_us.max(1e-9);
        eprintln!(
            "[MV-2 G13] Catmull-Clark level=2 (13x15 -> {} verts): BEFORE {ref_us:.1} µs -> AFTER {csr_us:.1} µs ({speedup:.1}x speedup; zero-clone eval {eval_us:.1} µs / {eval_speedup:.1}x)",
            warm.0.len()
        );
        assert!(
            speedup >= 5.0,
            "CSR Catmull-Clark speedup {speedup:.2}x < 5.0x (ref={ref_us:.1} µs, csr={csr_us:.1} µs)"
        );

        // Verify stitch_pelvic_surface_onto_preview_mesh is fast and produces
        // identical subdivided output to the reference path.
        let (pos, idx, uv) = synthetic_crotch_host();
        let mut cfg = StudioPelvicSurfaceConfig::default();
        cfg.enabled = true;
        cfg.subd_levels = 2;
        let drive = PelvicTissueDrive {
            engorgement: 0.65,
            ..PelvicTissueDrive::default()
        };
        let bus = [(Quat::from_rotation_x(0.25), Some(Vec3::new(0.0, 0.01, 0.0)))];
        let stitched_first =
            stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, Some(&bus));
        let t_stitch = std::time::Instant::now();
        for _ in 0..ITERS {
            let s = stitch_pelvic_surface_onto_preview_mesh(
                std::hint::black_box(&pos),
                std::hint::black_box(&idx),
                std::hint::black_box(&uv),
                &cfg,
                &drive,
                Some(&bus),
            );
            std::hint::black_box(s);
        }
        let stitch_us = t_stitch.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        eprintln!(
            "[MV-2 G13] stitch_pelvic_surface_onto_preview_mesh (level=2, {} pelvis verts): {stitch_us:.1} µs/call",
            stitched_first.pelvis_vertex_count
        );
        let stitched_second =
            stitch_pelvic_surface_onto_preview_mesh(&pos, &idx, &uv, &cfg, &drive, Some(&bus));
        assert_eq!(stitched_first.positions, stitched_second.positions);
        assert_eq!(stitched_first.uvs, stitched_second.uvs);
        assert_eq!(stitched_first.indices, stitched_second.indices);
        assert_eq!(stitched_first.pelvis_vertex_count, warm.0.len());
    }
}
