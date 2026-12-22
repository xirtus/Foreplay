// SPDX-License-Identifier: MPL-2.0
//! Sparse SDF morphology: offset, dilate, erode, open, close, smooth and resample on
//! [`GpuSparseSdfTree`] (`foreplay-polyamour::sdf_morph`).
//!
//! Licensed under `MPL-2.0`. Original kernels; no OpenVDB or Houdini code.
//!
//! Every operator re-derives distances from the zero set instead of shifting the clamped
//! narrow band in place, so an offset larger than the band is exact (band widening):
//! 1. the zero set is extracted with Surface Nets and its vertices are Newton-projected onto
//!    the trilinear zero level;
//! 2. each output voxel takes `sign(source) · distance(zero-set mesh) − shift`;
//! 3. only bricks touched by the op (the mask region plus a falloff halo) are rebuilt; all
//!    other bricks are copied bit-for-bit so downstream caches keep their identity.
//!
//! Each op declares an error envelope ([`SdfOpReport::error_envelope_m`]): a bound on
//! `|result − exact|` near the surface for smooth shapes whose curvature radius is at least
//! [`SdfMorphSpec::reference_radius_m`].

use crate::geo_detail::GeoPrimKind;
use crate::remesh::{FxMap, TriQuery};
use crate::sparse_sdf::{BRICK_DIM, GpuSparseSdfTree, convert_vdb};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A morphology operator on a narrow-band SDF.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SdfOp {
    /// Moves the surface along its normal by `distance_m` (positive grows).
    Offset { distance_m: f32 },
    /// Grows the surface by `voxels` voxel widths.
    Dilate { voxels: f32 },
    /// Shrinks the surface by `voxels` voxel widths.
    Erode { voxels: f32 },
    /// Erode then dilate: removes features thinner than `2 × voxels`.
    Open { voxels: f32 },
    /// Dilate then erode: fills gaps / concavities narrower than `2 × voxels`.
    Close { voxels: f32 },
    /// `iterations` box-filter passes of half-width `radius_voxels`.
    Smooth { radius_voxels: u32, iterations: u32 },
    /// Re-samples onto a grid of `voxel_size_m` (the band keeps its width in voxels).
    Resample { voxel_size_m: f32 },
}

/// Operator plus optional world-space mask region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdfMorphSpec {
    pub op: SdfOp,
    /// Optional AABB the op is confined to (`[min, max]`).
    #[serde(default)]
    pub mask: Option<[[f32; 3]; 2]>,
    /// Linear blend width outside the mask.
    #[serde(default)]
    pub mask_falloff_m: f32,
    /// Smallest curvature radius the error envelope is quoted for (default 1 m).
    #[serde(default = "default_ref_radius")]
    pub reference_radius_m: f32,
}

fn default_ref_radius() -> f32 {
    1.0
}

impl SdfMorphSpec {
    pub fn new(op: SdfOp) -> Self {
        Self {
            op,
            mask: None,
            mask_falloff_m: 0.0,
            reference_radius_m: default_ref_radius(),
        }
    }
}

/// Receipt of one morphology op.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SdfOpReport {
    /// Declared bound on `|result − exact|` within the output band.
    pub error_envelope_m: f32,
    pub voxel_size_m: f32,
    pub half_band_m: f32,
    pub bricks_in: usize,
    pub bricks_out: usize,
    /// Bricks whose values were recomputed (dirty set + halo).
    pub bricks_rebuilt: usize,
    /// Bricks copied bit-identically from the input.
    pub bricks_kept: usize,
    /// Zero-set triangles used for re-distancing.
    pub surface_triangles: usize,
}

/// Zero-set approximation of a tree with a nearest-distance query.
struct ZeroSet {
    tq: TriQuery,
    tris: usize,
}

fn zero_set(tree: &GpuSparseSdfTree) -> ZeroSet {
    let geo = convert_vdb(tree, None);
    let mut pos: Vec<Vec3> = (0..geo.point_count)
        .map(|p| geo.point_position(p))
        .collect();
    // Newton-project Surface Nets vertices onto the trilinear zero level.
    let vs = tree.voxel_size;
    for p in &mut pos {
        for _ in 0..3 {
            let f = tree.sample_trilinear(*p);
            let e = vs * 0.5;
            let g = Vec3::new(
                tree.sample_trilinear(*p + Vec3::X * e) - tree.sample_trilinear(*p - Vec3::X * e),
                tree.sample_trilinear(*p + Vec3::Y * e) - tree.sample_trilinear(*p - Vec3::Y * e),
                tree.sample_trilinear(*p + Vec3::Z * e) - tree.sample_trilinear(*p - Vec3::Z * e),
            ) / (2.0 * e);
            let g2 = g.length_squared();
            if g2 < 1e-12 {
                break;
            }
            let step = (g * (f / g2)).clamp_length_max(0.5 * vs);
            *p -= step;
        }
    }
    let mut tris = Vec::new();
    for prim in &geo.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            let vs0 = vert_start as usize;
            for k in 1..(vert_count as usize).saturating_sub(1) {
                tris.push([
                    geo.vertex_point_ref(vs0),
                    geo.vertex_point_ref(vs0 + k),
                    geo.vertex_point_ref(vs0 + k + 1),
                ]);
            }
        }
    }
    let n = tris.len();
    ZeroSet {
        tq: TriQuery::new(pos, tris),
        tris: n,
    }
}

impl ZeroSet {
    /// Signed distance with the sign taken from `src`.
    fn signed(&self, src: &GpuSparseSdfTree, p: Vec3, clamp: f32) -> f32 {
        let s = src.sample_trilinear(p);
        let d = self.tq.closest(p).map_or(clamp, |(_, _, _, d)| d);
        if s < 0.0 { -d.min(clamp) } else { d.min(clamp) }
    }
}

/// Mask weight in `[0, 1]` at `p`.
fn mask_weight(spec: &SdfMorphSpec, p: Vec3) -> f32 {
    let Some([mn, mx]) = spec.mask else {
        return 1.0;
    };
    let mn = Vec3::from(mn);
    let mx = Vec3::from(mx);
    let d = (mn - p).max(p - mx).max(Vec3::ZERO).length();
    if d <= 0.0 {
        1.0
    } else if spec.mask_falloff_m <= 0.0 {
        0.0
    } else {
        (1.0 - d / spec.mask_falloff_m).clamp(0.0, 1.0)
    }
}

fn brick_world_box(tree: &GpuSparseSdfTree, bc: [i32; 3]) -> (Vec3, Vec3) {
    let s = BRICK_DIM as f32 * tree.voxel_size;
    let mn = Vec3::new(bc[0] as f32, bc[1] as f32, bc[2] as f32) * s;
    (mn, mn + Vec3::splat(s))
}

fn brick_touched(spec: &SdfMorphSpec, tree: &GpuSparseSdfTree, bc: [i32; 3]) -> bool {
    let Some([mn, mx]) = spec.mask else {
        return true;
    };
    let halo = spec.mask_falloff_m.max(0.0) + tree.voxel_size;
    let (bmn, bmx) = brick_world_box(tree, bc);
    let mn = Vec3::from(mn) - Vec3::splat(halo);
    let mx = Vec3::from(mx) + Vec3::splat(halo);
    bmx.cmpge(mn).all() && bmn.cmple(mx).all()
}

fn brick_range(tree: &GpuSparseSdfTree, mn: Vec3, mx: Vec3) -> ([i32; 3], [i32; 3]) {
    let s = BRICK_DIM as f32 * tree.voxel_size;
    (
        [
            (mn.x / s).floor() as i32,
            (mn.y / s).floor() as i32,
            (mn.z / s).floor() as i32,
        ],
        [
            (mx.x / s).floor() as i32,
            (mx.y / s).floor() as i32,
            (mx.z / s).floor() as i32,
        ],
    )
}

/// Error from reconstructing the zero set (Surface Nets + Newton) plus i8 quantisation.
fn base_envelope(tree: &GpuSparseSdfTree, reference_radius_m: f32) -> f32 {
    let vs = tree.voxel_size;
    let quant = tree.narrow_band_half_width / 127.0;
    // chordal error of a mesh with ~voxel-size edges on radius R, plus trilinear/zero-set error
    let chord = vs * vs / (8.0 * reference_radius_m.max(vs));
    0.08 * vs + chord + quant
}

/// Rebuilds `src` (or a resampled grid) as `sign · dist(zero set) − shift` with `value_fn`
/// post-processing, keeping untouched bricks bit-identical.
fn redistance(
    src: &GpuSparseSdfTree,
    out_voxel: f32,
    shift: f32,
    spec: &SdfMorphSpec,
    zs: &ZeroSet,
    report: &mut SdfOpReport,
) -> GpuSparseSdfTree {
    let same_grid = (out_voxel - src.voxel_size).abs() < 1e-7;
    let band_voxels = src.narrow_band_half_width / src.voxel_size;
    let mut out = GpuSparseSdfTree::new(out_voxel, band_voxels);
    let hw = out.narrow_band_half_width;
    let reach = hw + shift.max(0.0) + out_voxel;

    // Output brick set: source coverage + every brick the shifted band can reach.
    let mut bricks: BTreeSet<[i32; 3]> = BTreeSet::new();
    for &bc in &src.brick_coords {
        if same_grid {
            bricks.insert(bc);
        } else {
            let (mn, mx) = brick_world_box(src, bc);
            let (a, b) = brick_range(&out, mn, mx - Vec3::splat(1e-6));
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        bricks.insert([x, y, z]);
                    }
                }
            }
        }
    }
    for t in &zs_tris(zs) {
        let mn = t[0].min(t[1]).min(t[2]) - Vec3::splat(reach);
        let mx = t[0].max(t[1]).max(t[2]) + Vec3::splat(reach);
        let (a, b) = brick_range(&out, mn, mx);
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    bricks.insert([x, y, z]);
                }
            }
        }
    }

    let half_diag = 0.5 * (BRICK_DIM as f32) * out_voxel * 3f32.sqrt();
    for bc in bricks {
        let src_idx = src.brick_lookup.get(&bc).copied();
        let touched = !same_grid || brick_touched(spec, &out, bc);
        if !touched {
            if let Some(i) = src_idx {
                let b = out.get_or_insert_brick(bc);
                out.leaf_bricks[b as usize] = src.leaf_bricks[i as usize];
                report.bricks_kept += 1;
            }
            continue;
        }
        let (bmn, bmx) = brick_world_box(&out, bc);
        let centre = (bmn + bmx) * 0.5;
        let dc = zs
            .tq
            .closest(centre)
            .map_or(f32::INFINITY, |(_, _, _, d)| d);
        let far = dc - half_diag > reach + hw;
        let mut vals = [0.0f32; BRICK_DIM * BRICK_DIM * BRICK_DIM];
        let origin = [
            bc[0] * BRICK_DIM as i32,
            bc[1] * BRICK_DIM as i32,
            bc[2] * BRICK_DIM as i32,
        ];
        let mut all_out = true;
        for z in 0..BRICK_DIM {
            for y in 0..BRICK_DIM {
                for x in 0..BRICK_DIM {
                    let v = [
                        origin[0] + x as i32,
                        origin[1] + y as i32,
                        origin[2] + z as i32,
                    ];
                    let p = out.voxel_to_world(v);
                    let w = mask_weight(spec, p);
                    let old = if same_grid {
                        src.sample_voxel(v)
                    } else {
                        src.sample_trilinear(p)
                    };
                    let new = if same_grid && old.abs() < hw * 0.98 && (old - shift).abs() < hw {
                        // inside the stored band the distance is already known
                        old - shift
                    } else if far {
                        if old < 0.0 { -hw } else { hw }
                    } else {
                        zs.signed(src, p, hw + shift.abs() + out_voxel) - shift
                    };
                    let val = if w >= 1.0 { new } else { old + (new - old) * w };
                    vals[x + y * BRICK_DIM + z * BRICK_DIM * BRICK_DIM] = val;
                    if val < hw {
                        all_out = false;
                    }
                }
            }
        }
        if all_out && src_idx.is_none() {
            continue; // trim: entirely outside, equal to the background
        }
        let b = out.get_or_insert_brick(bc) as usize;
        for z in 0..BRICK_DIM {
            for y in 0..BRICK_DIM {
                for x in 0..BRICK_DIM {
                    let val = vals[x + y * BRICK_DIM + z * BRICK_DIM * BRICK_DIM];
                    let q = out.quantize(val);
                    let brick = &mut out.leaf_bricks[b];
                    brick.set_quantized(x, y, z, q);
                    brick.set_occupied(x, y, z, val.abs() <= hw || val < 0.0);
                }
            }
        }
        report.bricks_rebuilt += 1;
    }
    out
}

fn zs_tris(zs: &ZeroSet) -> Vec<[Vec3; 3]> {
    zs.tq.triangles()
}

/// Box filter with half-width `k`, `iters` passes, on a widened float copy of the band.
///
/// The field is held per brick (`[f32; 512]`), covering the touched bricks plus a one-brick
/// apron; the filter reach `k × iters` is clamped to one brick width.
fn smooth(
    src: &GpuSparseSdfTree,
    k: u32,
    iters: u32,
    spec: &SdfMorphSpec,
    zs: &ZeroSet,
    report: &mut SdfOpReport,
) -> GpuSparseSdfTree {
    const N: usize = BRICK_DIM;
    const NV: usize = N * N * N;
    let vs = src.voxel_size;
    let k = k.min(N as u32);
    let iters = iters.max(1).min((N as u32 / k.max(1)).max(1));
    let widen = (k * iters) as f32 * vs + vs;
    let hw = src.narrow_band_half_width;
    let hw_w = hw + widen;
    let n = N as i32;
    let mut needed: BTreeSet<[i32; 3]> = src.brick_coords.iter().copied().collect();
    for t in &zs_tris(zs) {
        let mn = t[0].min(t[1]).min(t[2]) - Vec3::splat(hw + vs);
        let mx = t[0].max(t[1]).max(t[2]) + Vec3::splat(hw + vs);
        let (a, b) = brick_range(src, mn, mx);
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    needed.insert([x, y, z]);
                }
            }
        }
    }
    let touched: BTreeSet<[i32; 3]> = needed
        .iter()
        .copied()
        .filter(|&bc| brick_touched(spec, src, bc))
        .collect();
    let mut domain: BTreeSet<[i32; 3]> = BTreeSet::new();
    for bc in &touched {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    domain.insert([bc[0] + dx, bc[1] + dy, bc[2] + dz]);
                }
            }
        }
    }
    let half_diag = 0.5 * N as f32 * vs * 3f32.sqrt();
    let mut field: FxMap<[i32; 3], Box<[f32; NV]>> = FxMap::default();
    for &bc in &domain {
        let (bmn, bmx) = brick_world_box(src, bc);
        let dc = zs
            .tq
            .closest((bmn + bmx) * 0.5)
            .map_or(f32::INFINITY, |(_, _, _, d)| d);
        let far = dc - half_diag > hw_w;
        let mut vals = Box::new([0.0f32; NV]);
        for z in 0..N {
            for y in 0..N {
                for x in 0..N {
                    let v = [
                        bc[0] * n + x as i32,
                        bc[1] * n + y as i32,
                        bc[2] * n + z as i32,
                    ];
                    let d0 = src.sample_voxel(v);
                    vals[x + y * N + z * N * N] = if d0.abs() < hw * 0.98 {
                        d0
                    } else if far {
                        if d0 < 0.0 { -hw_w } else { hw_w }
                    } else {
                        let d = zs
                            .tq
                            .closest(src.voxel_to_world(v))
                            .map_or(hw_w, |(_, _, _, d)| d)
                            .min(hw_w);
                        if d0 < 0.0 { -d } else { d }
                    };
                }
            }
        }
        field.insert(bc, vals);
    }
    let read = |f: &FxMap<[i32; 3], Box<[f32; NV]>>, v: [i32; 3], fallback: f32| -> f32 {
        let b = [v[0].div_euclid(n), v[1].div_euclid(n), v[2].div_euclid(n)];
        match f.get(&b) {
            Some(arr) => {
                let l = [
                    v[0].rem_euclid(n) as usize,
                    v[1].rem_euclid(n) as usize,
                    v[2].rem_euclid(n) as usize,
                ];
                arr[l[0] + l[1] * N + l[2] * N * N]
            }
            None => fallback,
        }
    };
    let keys: Vec<[i32; 3]> = domain.iter().copied().collect();
    for _ in 0..iters {
        for axis in 0..3 {
            let prev = field.clone();
            for bc in &keys {
                let arr = field.get_mut(bc).expect("domain brick");
                let pa = &prev[bc];
                for z in 0..N {
                    for y in 0..N {
                        for x in 0..N {
                            let li = x + y * N + z * N * N;
                            let v = [
                                bc[0] * n + x as i32,
                                bc[1] * n + y as i32,
                                bc[2] * n + z as i32,
                            ];
                            let mut s = 0.0;
                            for o in -(k as i32)..=(k as i32) {
                                let mut q = v;
                                q[axis] += o;
                                s += read(&prev, q, pa[li]);
                            }
                            arr[li] = s / (2 * k + 1) as f32;
                        }
                    }
                }
            }
        }
    }
    let mut out = GpuSparseSdfTree::new(vs, hw / vs);
    for bc in needed {
        let src_idx = src.brick_lookup.get(&bc).copied();
        if !touched.contains(&bc) {
            if let Some(i) = src_idx {
                let b = out.get_or_insert_brick(bc);
                out.leaf_bricks[b as usize] = src.leaf_bricks[i as usize];
                report.bricks_kept += 1;
            }
            continue;
        }
        let arr = &field[&bc];
        let b = out.get_or_insert_brick(bc) as usize;
        for z in 0..N {
            for y in 0..N {
                for x in 0..N {
                    let v = [
                        bc[0] * n + x as i32,
                        bc[1] * n + y as i32,
                        bc[2] * n + z as i32,
                    ];
                    let p = out.voxel_to_world(v);
                    let old = src.sample_voxel(v);
                    let new = arr[x + y * N + z * N * N];
                    let w = mask_weight(spec, p);
                    let val = old + (new - old) * w;
                    let q = out.quantize(val);
                    let brick = &mut out.leaf_bricks[b];
                    brick.set_quantized(x, y, z, q);
                    brick.set_occupied(x, y, z, val.abs() <= hw || val < 0.0);
                }
            }
        }
        report.bricks_rebuilt += 1;
    }
    out
}

/// Applies one morphology op and returns the new tree with its receipt.
pub fn apply_sdf_op(
    src: &GpuSparseSdfTree,
    spec: &SdfMorphSpec,
) -> (GpuSparseSdfTree, SdfOpReport) {
    let mut report = SdfOpReport {
        bricks_in: src.leaf_bricks.len(),
        ..Default::default()
    };
    if src.leaf_bricks.is_empty() {
        report.voxel_size_m = src.voxel_size;
        report.half_band_m = src.narrow_band_half_width;
        return (src.clone(), report);
    }
    let vs = src.voxel_size;
    let rr = spec.reference_radius_m;
    let base = base_envelope(src, rr);
    let zs = zero_set(src);
    report.surface_triangles = zs.tris;
    let (out, env) = match spec.op {
        SdfOp::Offset { distance_m } => (
            redistance(src, vs, distance_m, spec, &zs, &mut report),
            base,
        ),
        SdfOp::Dilate { voxels } => (
            redistance(src, vs, voxels * vs, spec, &zs, &mut report),
            base,
        ),
        SdfOp::Erode { voxels } => (
            redistance(src, vs, -voxels * vs, spec, &zs, &mut report),
            base,
        ),
        SdfOp::Open { voxels } | SdfOp::Close { voxels } => {
            let d = if matches!(spec.op, SdfOp::Open { .. }) {
                -voxels * vs
            } else {
                voxels * vs
            };
            let mut r1 = SdfOpReport::default();
            let mid = redistance(src, vs, d, spec, &zs, &mut r1);
            let zs2 = zero_set(&mid);
            let out = redistance(&mid, vs, -d, spec, &zs2, &mut report);
            (out, 2.0 * base)
        }
        SdfOp::Smooth {
            radius_voxels,
            iterations,
        } => {
            let k = radius_voxels.max(1);
            let it = iterations.max(1);
            // box filter of half-width k: per-axis variance k(k+1)/3 voxel², 3 axes per pass;
            // a sphere of radius R shifts by ≈ σ²·(Δf)/2 = σ²/R
            let sigma2 = it as f32 * (k * (k + 1)) as f32 / 3.0 * vs * vs;
            (
                smooth(src, k, it, spec, &zs, &mut report),
                base + sigma2 / rr.max(vs) * 1.25,
            )
        }
        SdfOp::Resample { voxel_size_m } => {
            let nv = voxel_size_m.max(1e-4);
            let mut tmp = GpuSparseSdfTree::new(nv, src.narrow_band_half_width / src.voxel_size);
            tmp.voxel_size = nv;
            let env = base.max(base_envelope(&tmp, rr)) + vs * vs / (8.0 * rr.max(vs));
            (redistance(src, nv, 0.0, spec, &zs, &mut report), env)
        }
    };
    report.error_envelope_m = env;
    report.voxel_size_m = out.voxel_size;
    report.half_band_m = out.narrow_band_half_width;
    report.bricks_out = out.leaf_bricks.len();
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense analytic sphere SDF over `[-ext, ext]^3`.
    fn sphere_tree(r: f32, vs: f32, band_voxels: f32, ext: f32) -> GpuSparseSdfTree {
        let mut t = GpuSparseSdfTree::new(vs, band_voxels);
        let n = (ext / vs).ceil() as i32;
        for z in -n..n {
            for y in -n..n {
                for x in -n..n {
                    let p = t.voxel_to_world([x, y, z]);
                    t.set_voxel([x, y, z], p.length() - r);
                }
            }
        }
        t
    }

    /// Max |value − exact| over voxels whose exact value is inside the band.
    fn max_err(t: &GpuSparseSdfTree, exact: impl Fn(Vec3) -> f32) -> f32 {
        let mut e: f32 = 0.0;
        let hw = t.narrow_band_half_width;
        for (i, bc) in t.brick_coords.iter().enumerate() {
            for z in 0..BRICK_DIM {
                for y in 0..BRICK_DIM {
                    for x in 0..BRICK_DIM {
                        let v = [
                            bc[0] * 8 + x as i32,
                            bc[1] * 8 + y as i32,
                            bc[2] * 8 + z as i32,
                        ];
                        let p = t.voxel_to_world(v);
                        let ex = exact(p);
                        if ex.abs() < hw * 0.9 {
                            let got = t.dequantize(t.leaf_bricks[i].get_quantized(x, y, z));
                            e = e.max((got - ex).abs());
                        }
                    }
                }
            }
        }
        e
    }

    fn inside_volume(t: &GpuSparseSdfTree) -> f32 {
        let mut n = 0usize;
        for b in &t.leaf_bricks {
            for z in 0..BRICK_DIM {
                for y in 0..BRICK_DIM {
                    for x in 0..BRICK_DIM {
                        if b.get_quantized(x, y, z) < 0 {
                            n += 1;
                        }
                    }
                }
            }
        }
        n as f32 * t.voxel_size.powi(3)
    }

    #[test]
    fn sdf_offset_beyond_band_matches_analytic_sphere() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        for d in [0.3f32, -0.25, 0.05] {
            let (out, rep) = apply_sdf_op(
                &src,
                &SdfMorphSpec {
                    reference_radius_m: 0.3,
                    ..SdfMorphSpec::new(SdfOp::Offset { distance_m: d })
                },
            );
            let err = max_err(&out, |p| p.length() - (0.6 + d));
            eprintln!("sdf {d}: err {err:.5} envelope {:.5}", rep.error_envelope_m);
            assert!(
                err <= rep.error_envelope_m,
                "offset {d}: err {err} > envelope {}",
                rep.error_envelope_m
            );
            let vol = inside_volume(&out);
            let exact = 4.0 / 3.0 * std::f32::consts::PI * (0.6 + d).powi(3);
            assert!(
                (vol - exact).abs() / exact < 0.05,
                "volume {vol} vs {exact}"
            );
        }
    }

    #[test]
    fn sdf_dilate_erode_open_close_envelopes() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        let vs = 0.05;
        let cases = [
            (SdfOp::Dilate { voxels: 2.0 }, 2.0 * vs),
            (SdfOp::Erode { voxels: 3.0 }, -3.0 * vs),
            (SdfOp::Open { voxels: 2.0 }, 0.0),
            (SdfOp::Close { voxels: 2.0 }, 0.0),
        ];
        for (op, d) in cases {
            let (out, rep) = apply_sdf_op(
                &src,
                &SdfMorphSpec {
                    reference_radius_m: 0.4,
                    ..SdfMorphSpec::new(op)
                },
            );
            let err = max_err(&out, |p| p.length() - (0.6 + d));
            eprintln!("sdf {d}: err {err:.5} envelope {:.5}", rep.error_envelope_m);
            assert!(
                err <= rep.error_envelope_m,
                "{op:?}: err {err} > {}",
                rep.error_envelope_m
            );
        }
    }

    #[test]
    fn sdf_smooth_shift_within_envelope() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        let (out, rep) = apply_sdf_op(
            &src,
            &SdfMorphSpec {
                reference_radius_m: 0.6,
                ..SdfMorphSpec::new(SdfOp::Smooth {
                    radius_voxels: 1,
                    iterations: 2,
                })
            },
        );
        let err = max_err(&out, |p| p.length() - 0.6);
        eprintln!("sdf: err {err:.5} envelope {:.5}", rep.error_envelope_m);
        assert!(
            err <= rep.error_envelope_m,
            "err {err} > {}",
            rep.error_envelope_m
        );
        assert!(rep.error_envelope_m < 0.05);
    }

    #[test]
    fn sdf_resample_matches_analytic_sphere() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        let (out, rep) = apply_sdf_op(
            &src,
            &SdfMorphSpec {
                reference_radius_m: 0.6,
                ..SdfMorphSpec::new(SdfOp::Resample {
                    voxel_size_m: 0.035,
                })
            },
        );
        assert!((out.voxel_size - 0.035).abs() < 1e-6);
        let err = max_err(&out, |p| p.length() - 0.6);
        eprintln!("sdf: err {err:.5} envelope {:.5}", rep.error_envelope_m);
        assert!(
            err <= rep.error_envelope_m,
            "err {err} > {}",
            rep.error_envelope_m
        );
    }

    #[test]
    fn sdf_masked_op_keeps_untouched_bricks_and_is_deterministic() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        let spec = SdfMorphSpec {
            op: SdfOp::Dilate { voxels: 2.0 },
            mask: Some([[0.3, -1.0, -1.0], [1.0, 1.0, 1.0]]),
            mask_falloff_m: 0.1,
            reference_radius_m: 0.6,
        };
        let (a, rep) = apply_sdf_op(&src, &spec);
        let (b, _) = apply_sdf_op(&src, &spec);
        assert_eq!(a, b, "warm == cold");
        assert!(rep.bricks_kept > 0 && rep.bricks_rebuilt > 0);
        for (i, bc) in a.brick_coords.iter().enumerate() {
            let (mn, _) = brick_world_box(&a, *bc);
            if mn.x + 0.4 < 0.3 - 0.1 - 0.05 {
                let j = src.brick_lookup[bc] as usize;
                assert_eq!(
                    a.leaf_bricks[i], src.leaf_bricks[j],
                    "brick {bc:?} changed outside mask"
                );
            }
        }
        // inside the mask the surface moved out by 2 voxels
        let p = Vec3::new(0.7, 0.0, 0.0);
        assert!(
            (a.sample_trilinear(p) - (0.7 - 0.7)).abs() < 0.03,
            "{}",
            a.sample_trilinear(p)
        );
        // far side unchanged
        let q = Vec3::new(-0.6, 0.0, 0.0);
        assert!(a.sample_trilinear(q).abs() < 0.01);
    }

    #[test]
    fn sdf_morph_sop_node_cooks_in_dag() {
        use crate::sop_dag::{SopCache, SopDag, SopOp, SopPrimitiveKind};
        use crate::wrangle_vm::WrangleEvalContext;
        let mut dag = SopDag::new();
        let sphere = dag.add_node(
            "sphere",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::IcoSphere,
                size: [0.5; 3],
                segments: 3,
                rings: 3,
            },
        );
        let vdb = dag.add_node(
            "vdb",
            SopOp::VdbFromPolygons {
                voxel_size: 0.05,
                half_band_voxels: 3.0,
                name: "s".into(),
            },
        );
        let morph = dag.add_node(
            "morph",
            SopOp::SdfMorph {
                spec: SdfMorphSpec::new(SdfOp::Dilate { voxels: 2.0 }),
            },
        );
        dag.connect(sphere, 0, vdb, 0).unwrap();
        dag.connect(vdb, 0, morph, 0).unwrap();
        dag.set_display_node(morph).unwrap();
        let mut cache = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let base = dag
            .cook_node_with_report(vdb, &mut cache, &[], &ctx)
            .unwrap()
            .0;
        let geo = dag.cook(&mut cache, &[], &ctx).unwrap();
        let t0 = &base.vdb_volumes[0].tree;
        let t1 = &geo.vdb_volumes[0].tree;
        // the surface along +X moved out by ~2 voxels
        let find = |t: &GpuSparseSdfTree| {
            let mut x = 0.0f32;
            while t.sample_trilinear(Vec3::new(x, 0.0, 0.0)) < 0.0 && x < 2.0 {
                x += 0.002;
            }
            x
        };
        let (r0, r1) = (find(t0), find(t1));
        assert!((r1 - r0 - 0.1).abs() < 0.015, "r0 {r0} r1 {r1}");
    }

    /// `cargo test -p foreplay-polyamour --release --lib sdf_morph_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sdf_morph_bench() {
        let src = sphere_tree(0.6, 0.02, 3.0, 0.8);
        for op in [
            SdfOp::Offset { distance_m: 0.05 },
            SdfOp::Smooth {
                radius_voxels: 1,
                iterations: 1,
            },
            SdfOp::Resample { voxel_size_m: 0.03 },
        ] {
            let t0 = std::time::Instant::now();
            let (_, rep) = apply_sdf_op(&src, &SdfMorphSpec::new(op));
            println!(
                "{op:?}: {} bricks in, {} out, {} surface tris, {:.3}s",
                rep.bricks_in,
                rep.bricks_out,
                rep.surface_triangles,
                t0.elapsed().as_secs_f64()
            );
        }
    }
}
