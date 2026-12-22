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

use crate::remesh::{FxMap, TriQuery};
use crate::sparse_sdf::{
    BRICK_DIM, BRICK_VOXEL_COUNT, BrickBox, GpuSdfLeafBrick8, GpuSparseSdfTree, SdfReader,
    surface_nets_raw,
};
use bevy_math::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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

/// Extracts the zero set (Surface Nets + Newton projection onto the trilinear zero level).
///
/// With `region`, only bricks inside that brick box contribute; [`local_region`] sizes the
/// box so every distance query the op makes is answered exactly as with the full zero set.
fn zero_set(tree: &GpuSparseSdfTree, region: Option<BrickBox>) -> ZeroSet {
    let reader = SdfReader::new(tree);
    let (mut pos, quads) = surface_nets_raw(&reader, region);
    // Newton-project Surface Nets vertices onto the trilinear zero level (independent per
    // vertex, so the parallel map is bit-identical to a serial loop).
    let vs = tree.voxel_size;
    pos.par_iter_mut().for_each(|p| {
        for _ in 0..3 {
            let f = reader.sample_trilinear(*p);
            let e = vs * 0.5;
            let g = Vec3::new(
                reader.sample_trilinear(*p + Vec3::X * e)
                    - reader.sample_trilinear(*p - Vec3::X * e),
                reader.sample_trilinear(*p + Vec3::Y * e)
                    - reader.sample_trilinear(*p - Vec3::Y * e),
                reader.sample_trilinear(*p + Vec3::Z * e)
                    - reader.sample_trilinear(*p - Vec3::Z * e),
            ) / (2.0 * e);
            let g2 = g.length_squared();
            if g2 < 1e-12 {
                break;
            }
            let step = (g * (f / g2)).clamp_length_max(0.5 * vs);
            *p -= step;
        }
    });
    let mut tris = Vec::with_capacity(quads.len() * 2);
    for q in &quads {
        tris.push([q[0], q[1], q[2]]);
        tris.push([q[0], q[2], q[3]]);
    }
    let n = tris.len();
    ZeroSet {
        tq: TriQuery::new(pos, tris),
        tris: n,
    }
}

impl ZeroSet {
    /// Unbounded distance to the zero set (`∞` when empty).
    fn distance(&self, p: Vec3) -> f32 {
        let mut h = u32::MAX;
        self.tq
            .distance_below(p, f32::INFINITY, &mut h)
            .unwrap_or(f32::INFINITY)
    }
}

/// Clamped unsigned distances `min(dist(zero set), clamp)` for the voxels of one brick.
///
/// `bound(li)` says how far the exact value matters for voxel `li` (negative = voxel not
/// needed): beyond it the caller's result saturates, so the clamp is returned instead. With
/// `bound = clamp` this is bit-identical to an independent bounded query per voxel.
///
/// Queries are coherent: each voxel starts its BVH search from the best of its already-solved
/// −x/−y/−z neighbours' triangles, and skips the search when a lower bound (brick-centre
/// distance or a neighbour's distance minus one voxel) already exceeds its bound. Searches run
/// two voxels past the bound so the lower bounds propagate through the outer band.
fn brick_distances(
    zs: &ZeroSet,
    tmpl: &GpuSparseSdfTree,
    bc: [i32; 3],
    centre: Vec3,
    dc: f32,
    clamp: f32,
    bound: impl Fn(usize) -> f32,
) -> [f32; BRICK_VOXEL_COUNT] {
    const N: usize = BRICK_DIM;
    let vs = tmpl.voxel_size;
    let mut out = [clamp; BRICK_VOXEL_COUNT];
    // lower bound on the exact distance per voxel (exact where a query found a triangle)
    let mut lbd = [f32::NEG_INFINITY; BRICK_VOXEL_COUNT];
    let mut tri = [u32::MAX; BRICK_VOXEL_COUNT];
    let step = vs * (1.0 + 1e-4);
    let mut run_hint = u32::MAX;
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let li = x + y * N + z * N * N;
                let b = bound(li);
                if b < 0.0 {
                    continue;
                }
                let b = b.min(clamp);
                let skip_above = b * (1.0 + 1e-4);
                let search = skip_above + 2.0 * vs;
                let v = [
                    bc[0] * N as i32 + x as i32,
                    bc[1] * N as i32 + y as i32,
                    bc[2] * N as i32 + z as i32,
                ];
                let p = tmpl.voxel_to_world(v);
                let mut lb = dc - p.distance(centre);
                let nb = [
                    (x > 0).then(|| li - 1),
                    (y > 0).then(|| li - N),
                    (z > 0).then(|| li - N * N),
                ];
                for q in nb.into_iter().flatten() {
                    lb = lb.max(lbd[q] - step);
                }
                if lb > skip_above {
                    lbd[li] = lb;
                    continue; // out[li] stays at the clamp
                }
                // best known candidate among neighbour triangles
                let mut hint = run_hint;
                let mut hd = if hint == u32::MAX {
                    f32::INFINITY
                } else {
                    zs.tq.tri_dist2(hint, p)
                };
                for q in nb.into_iter().flatten() {
                    let t = tri[q];
                    if t != u32::MAX && t != hint {
                        let d = zs.tq.tri_dist2(t, p);
                        if d < hd {
                            hd = d;
                            hint = t;
                        }
                    }
                }
                match zs.tq.distance_below(p, search, &mut hint) {
                    Some(d) => {
                        lbd[li] = d;
                        tri[li] = hint;
                        run_hint = hint;
                        out[li] = d.min(clamp);
                    }
                    None => lbd[li] = lb.max(search),
                }
            }
        }
    }
    out
}

/// Every brick within `reach` of some zero-set triangle (sorted, unique).
fn bricks_near_zero_set(zs: &ZeroSet, out: &GpuSparseSdfTree, reach: f32) -> Vec<[i32; 3]> {
    let tris = zs.tq.triangles();
    let ranges: Vec<([i32; 3], [i32; 3])> = tris
        .par_chunks(1024)
        .flat_map_iter(|ch| {
            let mut v: Vec<([i32; 3], [i32; 3])> = Vec::with_capacity(ch.len());
            for t in ch {
                let mn = t[0].min(t[1]).min(t[2]) - Vec3::splat(reach);
                let mx = t[0].max(t[1]).max(t[2]) + Vec3::splat(reach);
                let r = brick_range(out, mn, mx);
                if v.last() != Some(&r) {
                    v.push(r);
                }
            }
            v
        })
        .collect();
    let mut ranges = ranges;
    ranges.sort_unstable();
    ranges.dedup();
    let mut bricks: Vec<[i32; 3]> = Vec::new();
    for (a, b) in ranges {
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    bricks.push([x, y, z]);
                }
            }
        }
    }
    bricks.par_sort_unstable();
    bricks.dedup();
    bricks
}

/// Brick box for a local (masked) recook: every brick whose zero-set triangles can influence a
/// touched brick (`influence` metres beyond the mask + falloff halo). `None` = whole tree.
fn local_region(spec: &SdfMorphSpec, tree: &GpuSparseSdfTree, influence: f32) -> Option<BrickBox> {
    let [mn, mx] = spec.mask?;
    let halo = spec.mask_falloff_m.max(0.0) + tree.voxel_size;
    let brick = BRICK_DIM as f32 * tree.voxel_size;
    // touched bricks reach one brick beyond the halo box (smooth apron) + the influence radius
    let r = halo + brick + influence + 2.0 * tree.voxel_size;
    let (a, b) = brick_range(
        tree,
        Vec3::from(mn) - Vec3::splat(r),
        Vec3::from(mx) + Vec3::splat(r),
    );
    Some((a, b))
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

/// Per-brick result of a parallel brick pass, assembled in sorted order.
enum BrickOut {
    /// Not stored (untouched and absent from the input, or trimmed background).
    Skip,
    /// Copied bit-for-bit from input leaf `i`.
    Keep(u32),
    /// Recomputed leaf.
    Rebuilt(Box<GpuSdfLeafBrick8>),
}

/// Writes `vals` into a fresh leaf exactly as `set_quantized` / `set_occupied` would.
fn leaf_from_values(tmpl: &GpuSparseSdfTree, vals: &[f32; BRICK_VOXEL_COUNT]) -> GpuSdfLeafBrick8 {
    let hw = tmpl.narrow_band_half_width;
    let mut leaf = GpuSdfLeafBrick8::default();
    for z in 0..BRICK_DIM {
        for y in 0..BRICK_DIM {
            for x in 0..BRICK_DIM {
                let val = vals[x + y * BRICK_DIM + z * BRICK_DIM * BRICK_DIM];
                leaf.set_quantized(x, y, z, tmpl.quantize(val));
                leaf.set_occupied(x, y, z, val.abs() <= hw || val < 0.0);
            }
        }
    }
    leaf
}

/// Inserts brick results in their (sorted) order; deterministic regardless of thread count.
fn assemble(
    out: &mut GpuSparseSdfTree,
    src: &GpuSparseSdfTree,
    results: Vec<([i32; 3], BrickOut)>,
    report: &mut SdfOpReport,
) {
    for (bc, r) in results {
        match r {
            BrickOut::Skip => {}
            BrickOut::Keep(i) => {
                let b = out.get_or_insert_brick(bc);
                out.leaf_bricks[b as usize] = src.leaf_bricks[i as usize];
                report.bricks_kept += 1;
            }
            BrickOut::Rebuilt(leaf) => {
                let b = out.get_or_insert_brick(bc);
                out.leaf_bricks[b as usize] = *leaf;
                report.bricks_rebuilt += 1;
            }
        }
    }
}

/// Rebuilds `src` (or a resampled grid) as `sign · dist(zero set) − shift`, keeping
/// untouched bricks bit-identical. Bricks are independent and processed in parallel.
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
    let reader = SdfReader::new(src);

    // Output brick set: source coverage + every brick the shifted band can reach.
    let mut bricks: Vec<[i32; 3]> = Vec::new();
    for &bc in &src.brick_coords {
        if same_grid {
            bricks.push(bc);
        } else {
            let (mn, mx) = brick_world_box(src, bc);
            let (a, b) = brick_range(&out, mn, mx - Vec3::splat(1e-6));
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        bricks.push([x, y, z]);
                    }
                }
            }
        }
    }
    bricks.extend(bricks_near_zero_set(zs, &out, reach));
    bricks.par_sort_unstable();
    bricks.dedup();

    let half_diag = 0.5 * (BRICK_DIM as f32) * out_voxel * 3f32.sqrt();
    let clamp = hw + shift.abs() + out_voxel;
    let tmpl = &out;
    let results: Vec<([i32; 3], BrickOut)> = bricks
        .par_iter()
        .map(|&bc| {
            let src_idx = reader.brick(bc);
            let touched = !same_grid || brick_touched(spec, tmpl, bc);
            if !touched {
                return (bc, src_idx.map_or(BrickOut::Skip, BrickOut::Keep));
            }
            let (bmn, bmx) = brick_world_box(tmpl, bc);
            let centre = (bmn + bmx) * 0.5;
            let dc = zs.distance(centre);
            let far = dc - half_diag > reach + hw;
            let origin = [
                bc[0] * BRICK_DIM as i32,
                bc[1] * BRICK_DIM as i32,
                bc[2] * BRICK_DIM as i32,
            ];
            let voxel = |li: usize| {
                [
                    origin[0] + (li % BRICK_DIM) as i32,
                    origin[1] + ((li / BRICK_DIM) % BRICK_DIM) as i32,
                    origin[2] + (li / (BRICK_DIM * BRICK_DIM)) as i32,
                ]
            };
            // per-voxel inputs, evaluated once
            let mut old = [0.0f32; BRICK_VOXEL_COUNT];
            let mut wgt = [0.0f32; BRICK_VOXEL_COUNT];
            let mut pts = [Vec3::ZERO; BRICK_VOXEL_COUNT];
            for li in 0..BRICK_VOXEL_COUNT {
                let v = voxel(li);
                let p = tmpl.voxel_to_world(v);
                pts[li] = p;
                wgt[li] = mask_weight(spec, p);
                old[li] = if same_grid {
                    reader.sample_voxel(v)
                } else {
                    reader.sample_trilinear(p)
                };
            }
            let in_band = |old: f32| same_grid && old.abs() < hw * 0.98 && (old - shift).abs() < hw;
            // inside/outside of the source at voxels that need a distance
            let mut neg = [false; BRICK_VOXEL_COUNT];
            if !far {
                for li in 0..BRICK_VOXEL_COUNT {
                    if !in_band(old[li]) {
                        neg[li] = reader.sample_trilinear(pts[li]) < 0.0;
                    }
                }
            }
            let dist = if far {
                [clamp; BRICK_VOXEL_COUNT]
            } else {
                // the exact distance only matters until the result saturates at ±hw:
                // outside `d − shift ≥ hw`, inside `−d − shift ≤ −hw` (unless mask-blended)
                brick_distances(zs, tmpl, bc, centre, dc, clamp, |li| {
                    if in_band(old[li]) {
                        -1.0
                    } else if wgt[li] < 1.0 {
                        clamp
                    } else if neg[li] {
                        (hw - shift).max(0.0)
                    } else {
                        (hw + shift).max(0.0)
                    }
                })
            };
            let mut vals = [0.0f32; BRICK_VOXEL_COUNT];
            let mut all_out = true;
            for (li, val_out) in vals.iter_mut().enumerate() {
                let w = wgt[li];
                let old = old[li];
                let new = if in_band(old) {
                    // inside the stored band the distance is already known
                    old - shift
                } else if far {
                    if old < 0.0 { -hw } else { hw }
                } else {
                    let d = dist[li];
                    (if neg[li] { -d } else { d }) - shift
                };
                let val = if w >= 1.0 { new } else { old + (new - old) * w };
                *val_out = val;
                if val < hw {
                    all_out = false;
                }
            }
            if all_out && src_idx.is_none() {
                return (bc, BrickOut::Skip); // trim: entirely outside, equal to the background
            }
            (
                bc,
                BrickOut::Rebuilt(Box::new(leaf_from_values(tmpl, &vals))),
            )
        })
        .collect();
    assemble(&mut out, src, results, report);
    out
}

/// Box filter with half-width `k`, `iters` passes, on a widened float copy of the band.
///
/// The field is held per brick (`[f32; 512]`), covering the touched bricks plus a one-brick
/// apron; the filter reach `k × iters` is clamped to one brick width. Every pass reads the
/// previous field only (Jacobi), so bricks are filtered in parallel bit-identically.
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
    let reader = SdfReader::new(src);
    let mut needed: Vec<[i32; 3]> = src.brick_coords.clone();
    needed.extend(bricks_near_zero_set(zs, src, hw + vs));
    needed.par_sort_unstable();
    needed.dedup();
    let touched: Vec<[i32; 3]> = needed
        .iter()
        .copied()
        .filter(|&bc| brick_touched(spec, src, bc))
        .collect();
    let mut domain: Vec<[i32; 3]> = Vec::with_capacity(touched.len() * 4);
    for bc in &touched {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    domain.push([bc[0] + dx, bc[1] + dy, bc[2] + dz]);
                }
            }
        }
    }
    domain.par_sort_unstable();
    domain.dedup();
    let slot: FxMap<[i32; 3], usize> = domain.iter().enumerate().map(|(i, b)| (*b, i)).collect();
    let half_diag = 0.5 * N as f32 * vs * 3f32.sqrt();
    let mut field: Vec<Box<[f32; NV]>> = domain
        .par_iter()
        .map(|&bc| {
            let (bmn, bmx) = brick_world_box(src, bc);
            let centre = (bmn + bmx) * 0.5;
            let dc = zs.distance(centre);
            let far = dc - half_diag > hw_w;
            let mut d0s = [0.0f32; NV];
            for (li, d) in d0s.iter_mut().enumerate() {
                *d = reader.sample_voxel([
                    bc[0] * n + (li % N) as i32,
                    bc[1] * n + ((li / N) % N) as i32,
                    bc[2] * n + (li / (N * N)) as i32,
                ]);
            }
            let d0_at = |li: usize| d0s[li];
            let dist = if far {
                [hw_w; NV]
            } else {
                brick_distances(zs, src, bc, centre, dc, hw_w, |li| {
                    if d0_at(li).abs() >= hw * 0.98 {
                        hw_w
                    } else {
                        -1.0
                    }
                })
            };
            let mut vals = Box::new([0.0f32; NV]);
            for (li, v) in vals.iter_mut().enumerate() {
                let d0 = d0_at(li);
                *v = if d0.abs() < hw * 0.98 {
                    d0
                } else if far {
                    if d0 < 0.0 { -hw_w } else { hw_w }
                } else {
                    let d = dist[li];
                    if d0 < 0.0 { -d } else { d }
                };
            }
            vals
        })
        .collect();
    let stride = [1usize, N, N * N];
    for _ in 0..iters {
        for axis in 0..3 {
            let prev = &field;
            let next: Vec<Box<[f32; NV]>> = domain
                .par_iter()
                .enumerate()
                .map(|(bi, bc)| {
                    let pa = &prev[bi];
                    let nb = |d: i32| {
                        let mut q = *bc;
                        q[axis] += d;
                        slot.get(&q).map(|&j| &prev[j])
                    };
                    let (lo, hi) = (nb(-1), nb(1));
                    let mut arr = Box::new([0.0f32; NV]);
                    for z in 0..N {
                        for y in 0..N {
                            for x in 0..N {
                                let li = x + y * N + z * N * N;
                                let c = [x, y, z][axis] as i32;
                                let mut s = 0.0;
                                for o in -(k as i32)..=(k as i32) {
                                    let q = c + o;
                                    let val = if q < 0 {
                                        lo.map_or(pa[li], |a| {
                                            a[(li as i32 + (q + n - c) * stride[axis] as i32)
                                                as usize]
                                        })
                                    } else if q >= n {
                                        hi.map_or(pa[li], |a| {
                                            a[(li as i32 + (q - n - c) * stride[axis] as i32)
                                                as usize]
                                        })
                                    } else {
                                        pa[(li as i32 + o * stride[axis] as i32) as usize]
                                    };
                                    s += val;
                                }
                                arr[li] = s / (2 * k + 1) as f32;
                            }
                        }
                    }
                    arr
                })
                .collect();
            field = next;
        }
    }
    let mut out = GpuSparseSdfTree::new(vs, hw / vs);
    let tmpl = &out;
    let results: Vec<([i32; 3], BrickOut)> = needed
        .par_iter()
        .map(|&bc| {
            let src_idx = reader.brick(bc);
            if touched.binary_search(&bc).is_err() {
                return (bc, src_idx.map_or(BrickOut::Skip, BrickOut::Keep));
            }
            let arr = &field[slot[&bc]];
            let mut vals = [0.0f32; NV];
            for z in 0..N {
                for y in 0..N {
                    for x in 0..N {
                        let v = [
                            bc[0] * n + x as i32,
                            bc[1] * n + y as i32,
                            bc[2] * n + z as i32,
                        ];
                        let p = tmpl.voxel_to_world(v);
                        let old = reader.sample_voxel(v);
                        let new = arr[x + y * N + z * N * N];
                        let w = mask_weight(spec, p);
                        vals[x + y * N + z * N * N] = old + (new - old) * w;
                    }
                }
            }
            (
                bc,
                BrickOut::Rebuilt(Box::new(leaf_from_values(tmpl, &vals))),
            )
        })
        .collect();
    assemble(&mut out, src, results, report);
    out
}

/// Applies one morphology op and returns the new tree with its receipt.
///
/// Bricks are processed in parallel and assembled in sorted order: the result is bit-identical
/// for any thread count. A masked op extracts the zero set only near the mask (a local recook,
/// the interactive path for brush edits); its output equals the full-tree evaluation.
pub fn apply_sdf_op(
    src: &GpuSparseSdfTree,
    spec: &SdfMorphSpec,
) -> (GpuSparseSdfTree, SdfOpReport) {
    apply_sdf_op_impl(src, spec, false)
}

fn apply_sdf_op_impl(
    src: &GpuSparseSdfTree,
    spec: &SdfMorphSpec,
    force_full_zero_set: bool,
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
    // Masked ops recook locally: the zero set is extracted only near the mask, sized so every
    // distance query on a touched brick is answered exactly as with the full zero set
    // (bit-identical output, see `sdf_masked_local_recook_matches_full`).
    let hw = src.narrow_band_half_width;
    let half_diag = 0.5 * BRICK_DIM as f32 * vs * 3f32.sqrt();
    let brick = BRICK_DIM as f32 * vs;
    let shift_influence = |s: f32| {
        let reach = hw + s.max(0.0) + vs;
        (reach + hw).max(hw + s.abs() + vs) + 2.0 * half_diag + brick
    };
    let influence = match spec.op {
        SdfOp::Offset { distance_m } => shift_influence(distance_m),
        SdfOp::Dilate { voxels } | SdfOp::Erode { voxels } => shift_influence(voxels * vs),
        SdfOp::Open { voxels } | SdfOp::Close { voxels } => shift_influence(voxels * vs),
        SdfOp::Smooth {
            radius_voxels,
            iterations,
        } => {
            let k = radius_voxels.clamp(1, BRICK_DIM as u32);
            let it = iterations.max(1).min((BRICK_DIM as u32 / k).max(1));
            hw + (k * it) as f32 * vs + vs + 2.0 * half_diag + brick
        }
        SdfOp::Resample { .. } => 0.0,
    };
    let region = if force_full_zero_set || matches!(spec.op, SdfOp::Resample { .. }) {
        None
    } else {
        local_region(spec, src, influence)
    };
    let zs = zero_set(src, region);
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
            let zs2 = zero_set(&mid, region);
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

    /// Narrow-band shell of a sphere (only bricks near the surface are allocated).
    fn shell_tree(r: f32, vs: f32, band_voxels: f32) -> GpuSparseSdfTree {
        let mut t = GpuSparseSdfTree::new(vs, band_voxels);
        let hw = t.narrow_band_half_width;
        let n = ((r + 2.0 * hw) / vs).ceil() as i32 + 1;
        let b = BRICK_DIM as i32;
        let mut bricks = std::collections::BTreeSet::new();
        for z in -n..n {
            for y in -n..n {
                for x in -n..n {
                    let p = t.voxel_to_world([x, y, z]);
                    if (p.length() - r).abs() < 1.5 * hw {
                        bricks.insert([x.div_euclid(b), y.div_euclid(b), z.div_euclid(b)]);
                    }
                }
            }
        }
        for bc in bricks {
            for z in 0..b {
                for y in 0..b {
                    for x in 0..b {
                        let v = [bc[0] * b + x, bc[1] * b + y, bc[2] * b + z];
                        let p = t.voxel_to_world(v);
                        t.set_voxel(v, p.length() - r);
                    }
                }
            }
        }
        t
    }

    #[test]
    fn sdf_masked_local_recook_matches_full() {
        let src = shell_tree(1.0, 0.025, 3.0);
        let mask = Some([[0.9, -0.1, -0.1], [1.1, 0.1, 0.1]]);
        for op in [
            SdfOp::Dilate { voxels: 2.0 },
            SdfOp::Erode { voxels: 1.5 },
            SdfOp::Offset { distance_m: 0.1 },
            SdfOp::Close { voxels: 1.0 },
            SdfOp::Smooth {
                radius_voxels: 2,
                iterations: 2,
            },
        ] {
            let spec = SdfMorphSpec {
                op,
                mask,
                mask_falloff_m: 0.05,
                reference_radius_m: 0.3,
            };
            let (local, rl) = apply_sdf_op_impl(&src, &spec, false);
            let (full, rf) = apply_sdf_op_impl(&src, &spec, true);
            assert!(
                rl.surface_triangles < rf.surface_triangles,
                "{op:?}: not local"
            );
            assert_eq!(local, full, "{op:?}: local recook differs");
        }
    }

    #[test]
    fn sdf_ops_are_thread_count_independent() {
        let src = sphere_tree(0.6, 0.05, 3.0, 1.0);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for op in [
            SdfOp::Offset { distance_m: 0.12 },
            SdfOp::Smooth {
                radius_voxels: 1,
                iterations: 2,
            },
            SdfOp::Resample { voxel_size_m: 0.04 },
        ] {
            let spec = SdfMorphSpec::new(op);
            let a = one.install(|| apply_sdf_op(&src, &spec));
            let b = four.install(|| apply_sdf_op(&src, &spec));
            assert_eq!(a, b, "{op:?}");
        }
    }

    /// `cargo test -p foreplay-polyamour --release --lib sdf_morph_bench -- --ignored --nocapture`
    ///
    /// Best of 5 per op, on one thread and on the default pool, plus the time-to-preview of a
    /// masked edit (a brush-sized mask on the same 1000-brick tree).
    #[test]
    #[ignore]
    fn sdf_morph_bench() {
        let src = sphere_tree(0.6, 0.02, 3.0, 0.8);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let best = |f: &dyn Fn() -> SdfOpReport| {
            let mut b = f64::INFINITY;
            let mut rep = SdfOpReport::default();
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                rep = f();
                b = b.min(t0.elapsed().as_secs_f64());
            }
            (b, rep)
        };
        let brush = Some([[0.5, -0.1, -0.1], [0.7, 0.1, 0.1]]);
        for (op, mask) in [
            (SdfOp::Offset { distance_m: 0.05 }, None),
            (SdfOp::Dilate { voxels: 2.0 }, None),
            (
                SdfOp::Smooth {
                    radius_voxels: 1,
                    iterations: 1,
                },
                None,
            ),
            (SdfOp::Resample { voxel_size_m: 0.03 }, None),
            (SdfOp::Dilate { voxels: 2.0 }, brush),
            (
                SdfOp::Smooth {
                    radius_voxels: 1,
                    iterations: 2,
                },
                brush,
            ),
        ] {
            let spec = SdfMorphSpec {
                mask,
                mask_falloff_m: 0.05,
                ..SdfMorphSpec::new(op)
            };
            let (t1, _) = one.install(|| best(&|| apply_sdf_op(&src, &spec).1));
            let (tn, rep) = best(&|| apply_sdf_op(&src, &spec).1);
            println!(
                "{op:?}{}: {} bricks in, {} out, {} rebuilt, {} surface tris, 1 thread {:.1} ms, {} threads {:.1} ms",
                if mask.is_some() { " [masked]" } else { "" },
                rep.bricks_in,
                rep.bricks_out,
                rep.bricks_rebuilt,
                rep.surface_triangles,
                t1 * 1e3,
                rayon::current_num_threads(),
                tn * 1e3
            );
        }
    }
}
