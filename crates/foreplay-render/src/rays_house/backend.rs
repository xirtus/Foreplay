// SPDX-License-Identifier: MPL-2.0
//! Dual Hardware GPU Ray-Tracing Backends (`foreplay-render::rays_house::backend`).
//!
//! Both [`Cwbvh8ComputeBackend`] and [`WgpuRayQueryBackend`] implement [`RayBackend`]
//! over the exact same decoupled [`GpuSceneContract`]:
//! - [`Cwbvh8ComputeBackend`]: resident GPU storage buffers (zero per-frame rebuilds when
//!   unchanged, zero per-frame buffer allocations, zero forced readbacks in steady state),
//!   bounded 2D/tiled dispatch (`<= 65,535` workgroups per axis, `<= 128 MiB` storage buffers
//!   safe for 4K), WGSL `Cwbvh8` traversal with `SoftwareOmm64` alpha-cutout pre-rejection,
//!   `TetCage` $F^{-1}$ rest-pose ray transform, and `GaussianSplat48` / `HoloPrismFace64` hooks.
//! - [`WgpuRayQueryBackend`]: probes [`wgpu::Features::EXPERIMENTAL_RAY_QUERY`] on
//!   [`WgpuRenderDevice`]; when supported (Apple Silicon Metal / DX12 / Vulkan), builds
//!   hardware BLAS/TLAS (`create_blas` / `create_tlas`) and executes WGSL `enable wgpu_ray_query;`
//!   compute kernels with `SoftwareOmm64` candidate-intersection filtering; otherwise falls
//!   back cleanly to [`Cwbvh8ComputeBackend`] with explicit telemetry.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::arbor_nanite_gpu::{CanopyGaussianSplat48, SoftwareOmm64, eval_software_omm_cpu};
use crate::bobbin_jit::{BobbinLiveSpecializer, BobbinTargetArch, FusedMegakernelDescriptor};
use crate::gaussian_causal_splats::{
    CausalGaussianSplat, CausalSplatBvhBridge, CausalSplatBvhPackUniforms,
    RelightableCausalSplat48, pack_causal_splats_to_bvh_leaves_cpu,
};
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::sexos_gpu::{
    Aabb3, Cwbvh8Node, SatinFrameBatch, SatinPersistentQueueState, SatinQmdV0300,
    UsermodeSubmitReceipt,
};
use foreplay_platform::HostTarget;

use super::gpu_hploc::{
    GpuHplocPipeline, HPLOC_DEFAULT_SEARCH_RADIUS, build_ploc_bvh2_cpu, compute_bvh2_sah_cost,
};
use super::pathtracing_turbo::{TurboBvhNode, build_turbo_bvh2};
use super::scene_contract::{
    DualRateTlasState, GpuInstanceRecord, GpuMaterialDesc, GpuSceneContract, GpuSceneSnapshot,
    HeterogeneousLeafKind, SceneDirtyState, TetRestPoseTransform, compute_mesh_geometry_hash,
};
use super::sms_caustics::{
    SmsCausticsPipeline, SmsSeedRecord, SmsUniforms, solve_sms_caustic_pixel_with_bvh,
};
use super::{INSTANCE_FLAG_CUTOUT_OMM, RayBackendKind, RaysHouseLight, RaysHouseSurface};

/// Conservative storage-buffer binding cap (`128 MiB`) safe across Metal/Vulkan/DX12/WebGPU.
pub const MAX_SAFE_STORAGE_BINDING_BYTES: u64 = 128 * 1024 * 1024;
/// Hardware `wgpu` per-dimension workgroup dispatch ceiling (`65,535`).
pub const MAX_DISPATCH_WORKGROUPS_PER_AXIS: u32 = 65_535;
/// Maximum rays per `trace_rays` batch so ray (`48 B`) + hit (`64 B`) buffers stay `<= 128 MiB`.
pub const MAX_RAYS_PER_BATCH: usize = 1_500_000;

/// Compute bounded 2D workgroup dispatch `(wg_x, wg_y)` for `total_items` with `@workgroup_size(wg_size, 1, 1)`
/// guaranteeing `wg_x <= 65_535` and `wg_y <= 65_535` (safe up to `> 274 billion` items, including 4K).
#[inline]
#[must_use]
pub const fn compute_2d_dispatch_dims(total_items: u32, wg_size: u32) -> (u32, u32) {
    let wg = if wg_size == 0 { 64 } else { wg_size };
    let total_wg = total_items.div_ceil(wg);
    let total_wg = if total_wg == 0 { 1 } else { total_wg };
    let x = if total_wg > MAX_DISPATCH_WORKGROUPS_PER_AXIS {
        MAX_DISPATCH_WORKGROUPS_PER_AXIS
    } else {
        total_wg
    };
    let y = total_wg.div_ceil(MAX_DISPATCH_WORKGROUPS_PER_AXIS);
    (x, y)
}

/// Compute 2D image tile dispatch `(tiles_x, tiles_y)` for `@workgroup_size(8, 8, 1)` (4K `3840x2160` => `480x270`).
#[inline]
#[must_use]
pub const fn compute_image_dispatch_dims(width: u32, height: u32) -> (u32, u32) {
    let wx = width.div_ceil(8);
    let wy = height.div_ceil(8);
    (if wx == 0 { 1 } else { wx }, if wy == 0 { 1 } else { wy })
}

/// Errors returned by [`RayBackend`] operations.
#[derive(Debug, Error)]
pub enum RayBackendError {
    #[error("dispatch dimensions {0:?} exceed hardware limits")]
    InvalidDimensions([u32; 2]),
    #[error("storage buffer size {requested_bytes} B exceeds safe 128 MiB limit {limit_bytes} B")]
    StorageLimitExceeded {
        requested_bytes: u64,
        limit_bytes: u64,
    },
    #[error("GPU readback mapping failed: {0}")]
    ReadbackFailed(String),
}

/// GPU-aligned ray query descriptor (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RayQueryDesc {
    /// `xyz` = world origin, `w` = `t_min`.
    pub origin_tmin: [f32; 4],
    /// `xyz` = world direction (normalized), `w` = `t_max`.
    pub dir_tmax: [f32; 4],
    /// `x` = ray flags (`1` = terminate on first hit / shadow ray), `y` = cull mask, `z` = user tag, `w` = pixel idx.
    pub flags_mask_tag: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<RayQueryDesc>() == 48);

/// GPU-aligned ray hit record (`64` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RayHitResult {
    /// `xyz` = world hit position, `w` = hit distance `t` (`< 0.0` on miss).
    pub pos_t: [f32; 4],
    /// `xyz` = world shading normal, `w` = `bitcast<f32>(instance_slot)`.
    pub normal_inst: [f32; 4],
    /// `xy` = barycentric `(u, v)`, `z` = `bitcast<f32>(primitive_idx)`, `w` = `bitcast<f32>(leaf_kind)`.
    pub bary_prim_leaf: [f32; 4],
    /// `rgb` = linear surface albedo, `a` = roughness.
    pub albedo_roughness: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RayHitResult>() == 64);

impl RayHitResult {
    #[inline]
    #[must_use]
    pub const fn miss() -> Self {
        Self {
            pos_t: [0.0, 0.0, 0.0, -1.0],
            normal_inst: [0.0, 1.0, 0.0, 0.0],
            bary_prim_leaf: [0.0, 0.0, 0.0, 0.0],
            albedo_roughness: [0.0, 0.0, 0.0, 1.0],
        }
    }

    #[inline]
    #[must_use]
    pub fn is_hit(&self) -> bool {
        self.pos_t[3] >= 0.0
    }

    #[inline]
    #[must_use]
    pub fn instance_slot(&self) -> u32 {
        self.normal_inst[3].to_bits()
    }

    #[inline]
    #[must_use]
    pub fn primitive_index(&self) -> u32 {
        self.bary_prim_leaf[2].to_bits()
    }
}

/// High-bit tag encoded in [`TlasBvh2Node::bmin_left`]`[3]` (via `f32::to_bits`) for leaf nodes.
/// The lower 31 bits hold the instance index (`0..=0x7FFF_FFFF`).
pub const TLAS_BVH2_LEAF_BIT: u32 = 0x8000_0000;

/// Compact 32-byte binary TLAS BVH node replacing linear `O(N_inst)` instance scans.
///
/// Internal node:
/// - `bmin_left[0..3]` = world AABB minimum
/// - `bmin_left[3]` = `f32::from_bits(left_child_index)` (high bit `0`)
/// - `bmax_right[0..3]` = world AABB maximum
/// - `bmax_right[3]` = `f32::from_bits(right_child_index)` (high bit `0`)
///
/// Leaf node:
/// - `bmin_left[0..3]` = world AABB minimum
/// - `bmin_left[3]` = `f32::from_bits(TLAS_BVH2_LEAF_BIT | instance_index)` (high bit `1`)
/// - `bmax_right[0..3]` = world AABB maximum
/// - `bmax_right[3]` = `f32::from_bits(1)` (single instance per leaf)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TlasBvh2Node {
    pub bmin_left: [f32; 4],
    pub bmax_right: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TlasBvh2Node>() == 32);

impl TlasBvh2Node {
    /// Returns `true` when this node is a leaf referencing an instance index.
    #[inline]
    #[must_use]
    pub fn is_leaf(self) -> bool {
        (self.bmin_left[3].to_bits() & TLAS_BVH2_LEAF_BIT) != 0
    }

    /// Instance index encoded in a leaf node (low 31 bits of `bmin_left[3]`).
    #[inline]
    #[must_use]
    pub fn leaf_instance_index(self) -> u32 {
        self.bmin_left[3].to_bits() & !TLAS_BVH2_LEAF_BIT
    }

    /// Left child node index for an internal node.
    #[inline]
    #[must_use]
    pub fn left_child(self) -> u32 {
        self.bmin_left[3].to_bits()
    }

    /// Right child node index for an internal node.
    #[inline]
    #[must_use]
    pub fn right_child(self) -> u32 {
        self.bmax_right[3].to_bits()
    }

    /// World-space AABB minimum corner.
    #[inline]
    #[must_use]
    pub const fn aabb_min(self) -> [f32; 3] {
        [self.bmin_left[0], self.bmin_left[1], self.bmin_left[2]]
    }

    /// World-space AABB maximum corner.
    #[inline]
    #[must_use]
    pub const fn aabb_max(self) -> [f32; 3] {
        [self.bmax_right[0], self.bmax_right[1], self.bmax_right[2]]
    }

    #[inline]
    fn leaf(bmin: [f32; 3], bmax: [f32; 3], instance_index: u32) -> Self {
        Self {
            bmin_left: [
                bmin[0],
                bmin[1],
                bmin[2],
                f32::from_bits(TLAS_BVH2_LEAF_BIT | (instance_index & !TLAS_BVH2_LEAF_BIT)),
            ],
            bmax_right: [bmax[0], bmax[1], bmax[2], f32::from_bits(1)],
        }
    }

    #[inline]
    fn internal(bmin: [f32; 3], bmax: [f32; 3], left: u32, right: u32) -> Self {
        Self {
            bmin_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(left)],
            bmax_right: [bmax[0], bmax[1], bmax[2], f32::from_bits(right)],
        }
    }
}

#[inline]
fn tlas_aabb_union(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    (
        [
            a_min[0].min(b_min[0]),
            a_min[1].min(b_min[1]),
            a_min[2].min(b_min[2]),
        ],
        [
            a_max[0].max(b_max[0]),
            a_max[1].max(b_max[1]),
            a_max[2].max(b_max[2]),
        ],
    )
}

#[inline]
fn tlas_aabb_half_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - bmin[2]).max(0.0);
    dx * dy + dy * dz + dz * dx
}

#[inline]
fn tlas_centroid(bmin: [f32; 3], bmax: [f32; 3]) -> [f32; 3] {
    [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ]
}

#[inline]
fn tlas_ray_aabb_hit_t(
    origin: [f32; 3],
    inv_dir: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    t_max: f32,
) -> Option<f32> {
    let tx0 = (bmin[0] - origin[0]) * inv_dir[0];
    let tx1 = (bmax[0] - origin[0]) * inv_dir[0];
    let ty0 = (bmin[1] - origin[1]) * inv_dir[1];
    let ty1 = (bmax[1] - origin[1]) * inv_dir[1];
    let tz0 = (bmin[2] - origin[2]) * inv_dir[2];
    let tz1 = (bmax[2] - origin[2]) * inv_dir[2];

    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
    let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
    if tmax >= tmin { Some(tmin) } else { None }
}

/// Build a deterministic top-down SAH-binned binary [`TlasBvh2Node`] hierarchy from
/// instance world-space bounds `[[min_x, min_y, min_z], [max_x, max_y, max_z]]`.
///
/// The root node is always stored at index `0`. Ties are broken deterministically by
/// ascending axis index and instance index.
#[must_use]
pub fn build_tlas_bvh2(
    instances: &[GpuInstanceRecord],
    world_bounds: &[[[f32; 3]; 2]],
) -> Vec<TlasBvh2Node> {
    let count = instances.len().min(world_bounds.len());
    build_tlas_bvh2_from_bounds(&world_bounds[..count])
}

/// Build a deterministic [`TlasBvh2Node`] tree directly from world-space AABBs.
#[must_use]
pub fn build_tlas_bvh2_from_bounds(world_bounds: &[[[f32; 3]; 2]]) -> Vec<TlasBvh2Node> {
    let mut nodes = Vec::new();
    build_tlas_bvh2_from_bounds_into(world_bounds, &mut nodes);
    nodes
}

/// Build a deterministic [`TlasBvh2Node`] tree into a reusable caller-owned vector
/// (avoids heap reallocations once warmed up).
pub fn build_tlas_bvh2_from_bounds_into(
    world_bounds: &[[[f32; 3]; 2]],
    out_nodes: &mut Vec<TlasBvh2Node>,
) {
    out_nodes.clear();
    let count = world_bounds.len();
    if count == 0 {
        return;
    }

    let expected_nodes = count.saturating_mul(2).saturating_sub(1);
    if out_nodes.capacity() < expected_nodes {
        out_nodes.reserve(expected_nodes - out_nodes.capacity());
    }

    let mut indices: Vec<u32> = (0..count as u32).collect();

    /// Maximum binary TLAS tree depth so `traverse_tlas_bvh2`'s `[0u32; 64]` stack
    /// (`sp <= depth + 2 <= 62 < 64`) can never overflow or drop nodes.
    const MAX_TLAS_BVH2_DEPTH: usize = 60;

    fn build_recursive(
        bounds: &[[[f32; 3]; 2]],
        indices: &mut [u32],
        out_nodes: &mut Vec<TlasBvh2Node>,
        depth: usize,
    ) -> u32 {
        debug_assert!(!indices.is_empty());
        let first = bounds[indices[0] as usize];
        let mut node_min = first[0];
        let mut node_max = first[1];
        let c0 = tlas_centroid(first[0], first[1]);
        let mut cmin = c0;
        let mut cmax = c0;

        for &idx in &indices[1..] {
            let b = bounds[idx as usize];
            (node_min, node_max) = tlas_aabb_union(node_min, node_max, b[0], b[1]);
            let c = tlas_centroid(b[0], b[1]);
            (cmin, cmax) = tlas_aabb_union(cmin, cmax, c, c);
        }

        if indices.len() == 1 {
            let node_idx = out_nodes.len() as u32;
            out_nodes.push(TlasBvh2Node::leaf(node_min, node_max, indices[0]));
            return node_idx;
        }

        // Reserve internal node slot at index `node_idx`.
        let node_idx = out_nodes.len() as u32;
        out_nodes.push(TlasBvh2Node::default());

        // Evaluate 8-bin SAH across all 3 axes with deterministic tie-breaking.
        const NUM_BINS: usize = 8;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_bin = 0usize;
        let mut found_sah = false;

        for axis in 0..3 {
            let extent = cmax[axis] - cmin[axis];
            if extent <= 1e-6 {
                continue;
            }
            let inv_extent = (NUM_BINS as f32) / extent;
            let mut bin_min = [[f32::INFINITY; 3]; NUM_BINS];
            let mut bin_max = [[f32::NEG_INFINITY; 3]; NUM_BINS];
            let mut bin_count = [0u32; NUM_BINS];

            for &idx in indices.iter() {
                let b = bounds[idx as usize];
                let c = tlas_centroid(b[0], b[1]);
                let raw_bin = ((c[axis] - cmin[axis]) * inv_extent).floor() as i32;
                let bin = raw_bin.clamp(0, (NUM_BINS - 1) as i32) as usize;
                bin_count[bin] += 1;
                (bin_min[bin], bin_max[bin]) =
                    tlas_aabb_union(bin_min[bin], bin_max[bin], b[0], b[1]);
            }

            let mut left_area = [0.0f32; NUM_BINS - 1];
            let mut left_count = [0u32; NUM_BINS - 1];
            let mut l_min = [f32::INFINITY; 3];
            let mut l_max = [f32::NEG_INFINITY; 3];
            let mut l_cnt = 0u32;
            for i in 0..(NUM_BINS - 1) {
                if bin_count[i] > 0 {
                    (l_min, l_max) = tlas_aabb_union(l_min, l_max, bin_min[i], bin_max[i]);
                    l_cnt += bin_count[i];
                }
                left_count[i] = l_cnt;
                left_area[i] = if l_cnt > 0 {
                    tlas_aabb_half_area(l_min, l_max)
                } else {
                    0.0
                };
            }

            let mut r_min = [f32::INFINITY; 3];
            let mut r_max = [f32::NEG_INFINITY; 3];
            let mut r_cnt = 0u32;
            for i in (0..(NUM_BINS - 1)).rev() {
                let rb = i + 1;
                if bin_count[rb] > 0 {
                    (r_min, r_max) = tlas_aabb_union(r_min, r_max, bin_min[rb], bin_max[rb]);
                    r_cnt += bin_count[rb];
                }
                if left_count[i] == 0 || r_cnt == 0 {
                    continue;
                }
                let r_area = tlas_aabb_half_area(r_min, r_max);
                let cost = left_area[i] * (left_count[i] as f32) + r_area * (r_cnt as f32);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = i + 1;
                    found_sah = true;
                }
            }
        }

        let mid = if found_sah {
            let extent = cmax[best_axis] - cmin[best_axis];
            let inv_extent = (NUM_BINS as f32) / extent;
            let mut split = 0usize;
            for i in 0..indices.len() {
                let b = bounds[indices[i] as usize];
                let c = tlas_centroid(b[0], b[1]);
                let raw_bin = ((c[best_axis] - cmin[best_axis]) * inv_extent).floor() as i32;
                let bin = raw_bin.clamp(0, (NUM_BINS - 1) as i32) as usize;
                if bin < best_split_bin {
                    indices.swap(i, split);
                    split += 1;
                }
            }
            if split == 0 || split == indices.len() {
                indices.len() / 2
            } else {
                split
            }
        } else {
            // Deterministic fallback: sort along widest centroid axis, tie-breaking by instance index.
            let ex = cmax[0] - cmin[0];
            let ey = cmax[1] - cmin[1];
            let ez = cmax[2] - cmin[2];
            let axis = if ex >= ey && ex >= ez {
                0
            } else if ey >= ez {
                1
            } else {
                2
            };
            indices.sort_by(|&a, &b| {
                let ca = tlas_centroid(bounds[a as usize][0], bounds[a as usize][1])[axis];
                let cb = tlas_centroid(bounds[b as usize][0], bounds[b as usize][1])[axis];
                ca.total_cmp(&cb).then_with(|| a.cmp(&b))
            });
            indices.len() / 2
        };

        // Enforce exact median-index split whenever remaining depth budget would
        // be violated by an unbalanced SAH partition (guarantees max depth <= 60).
        let remaining_depth = MAX_TLAS_BVH2_DEPTH.saturating_sub(depth);
        let max_child_len = if remaining_depth == 0 {
            1
        } else if remaining_depth >= usize::BITS as usize {
            usize::MAX
        } else {
            1usize << (remaining_depth - 1)
        };
        let mid = if depth >= MAX_TLAS_BVH2_DEPTH
            || mid > max_child_len
            || indices.len() - mid > max_child_len
        {
            indices.len() / 2
        } else {
            mid
        };

        let (left_slice, right_slice) = indices.split_at_mut(mid);
        let left_idx = build_recursive(bounds, left_slice, out_nodes, depth + 1);
        let right_idx = build_recursive(bounds, right_slice, out_nodes, depth + 1);
        out_nodes[node_idx as usize] =
            TlasBvh2Node::internal(node_min, node_max, left_idx, right_idx);
        node_idx
    }

    let _root = build_recursive(world_bounds, &mut indices, out_nodes, 0);
}

/// Traverse a [`TlasBvh2Node`] hierarchy for a world-space ray, invoking `on_leaf(inst_idx, best_t)`
/// only on leaf nodes whose AABB overlaps `[0, best_t]`.
///
/// Returns `(nodes_visited, leaves_tested)`.
pub fn traverse_tlas_bvh2(
    nodes: &[TlasBvh2Node],
    origin: [f32; 3],
    dir: [f32; 3],
    initial_t_max: f32,
    mut on_leaf: impl FnMut(u32, f32) -> f32,
) -> (u32, u32) {
    if nodes.is_empty() {
        return (0, 0);
    }
    let inv_dir = [
        if dir[0].abs() > 1e-12 {
            1.0 / dir[0]
        } else {
            1e12_f32.copysign(dir[0])
        },
        if dir[1].abs() > 1e-12 {
            1.0 / dir[1]
        } else {
            1e12_f32.copysign(dir[1])
        },
        if dir[2].abs() > 1e-12 {
            1.0 / dir[2]
        } else {
            1e12_f32.copysign(dir[2])
        },
    ];

    let mut stack = [0u32; 64];
    let mut sp = 0usize;
    let mut best_t = initial_t_max;
    let mut nodes_visited = 0u32;
    let mut leaves_tested = 0u32;

    if tlas_ray_aabb_hit_t(
        origin,
        inv_dir,
        nodes[0].aabb_min(),
        nodes[0].aabb_max(),
        best_t,
    )
    .is_none()
    {
        return (1, 0);
    }

    stack[sp] = 0;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let idx = stack[sp] as usize;
        if idx >= nodes.len() {
            continue;
        }
        let node = nodes[idx];
        nodes_visited += 1;
        if tlas_ray_aabb_hit_t(origin, inv_dir, node.aabb_min(), node.aabb_max(), best_t).is_none()
        {
            continue;
        }

        if node.is_leaf() {
            leaves_tested += 1;
            let new_t = on_leaf(node.leaf_instance_index(), best_t);
            if new_t < best_t {
                best_t = new_t;
            }
            continue;
        }

        let left = node.left_child() as usize;
        let right = node.right_child() as usize;
        let tl = if left < nodes.len() {
            tlas_ray_aabb_hit_t(
                origin,
                inv_dir,
                nodes[left].aabb_min(),
                nodes[left].aabb_max(),
                best_t,
            )
        } else {
            None
        };
        let tr = if right < nodes.len() {
            tlas_ray_aabb_hit_t(
                origin,
                inv_dir,
                nodes[right].aabb_min(),
                nodes[right].aabb_max(),
                best_t,
            )
        } else {
            None
        };

        // Visit closer child first by pushing farther child onto the stack first.
        match (tl, tr) {
            (Some(t_l), Some(t_r)) => {
                if t_l <= t_r {
                    if sp + 2 <= stack.len() {
                        stack[sp] = right as u32;
                        stack[sp + 1] = left as u32;
                        sp += 2;
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = left as u32;
                    stack[sp + 1] = right as u32;
                    sp += 2;
                }
            }
            (Some(_), None) => {
                if sp < stack.len() {
                    stack[sp] = left as u32;
                    sp += 1;
                }
            }
            (None, Some(_)) => {
                if sp < stack.len() {
                    stack[sp] = right as u32;
                    sp += 1;
                }
            }
            (None, None) => {}
        }
    }

    (nodes_visited, leaves_tested)
}

/// Explicit opt-in BVH2 builder selection for BLAS builds on [`Cwbvh8ComputeBackend`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BvhBuilderKind {
    /// Existing top-down binned builder (`pathtracing_turbo::build_turbo_bvh2`).
    #[default]
    Default,
    /// Opt-in agglomerative PLOC++ builder (`gpu_hploc::build_ploc_bvh2_cpu` +
    /// resident [`GpuHplocPipeline`] Morton-code init when a `wgpu::Device` is active).
    PlocPlusPlus,
}

/// SAH and node telemetry emitted by [`build_blas_bvh2_with_builder`] and
/// [`Cwbvh8ComputeBackend::build_blas_bvh2`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BvhBuildReport {
    pub builder_used: BvhBuilderKind,
    pub node_count: usize,
    pub prim_count: usize,
    /// Expected SAH cost of the returned BVH2 (`compute_bvh2_sah_cost(nodes, 1.0, 1.2)`).
    pub sah_cost: f32,
    /// Expected SAH cost of [`BvhBuilderKind::Default`] on the same triangles.
    pub baseline_sah_cost: f32,
    /// `sah_cost - baseline_sah_cost` (negative indicates PLOC++ reduced traversal cost).
    pub sah_delta: f32,
    /// Whether a GPU Morton-code initialization pass executed and produced live output.
    /// Currently always `false` until the full GPU H-PLOC builder consumes Morton codes on-device.
    pub gpu_morton_dispatched: bool,
}

#[inline]
fn triangle_aabb_minmax(tri: &GpuPathTriangle) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [tri.p0[0], tri.p0[1], tri.p0[2]];
    let mut bmax = bmin;
    for p in [&tri.p1, &tri.p2] {
        for axis in 0..3 {
            bmin[axis] = bmin[axis].min(p[axis]);
            bmax[axis] = bmax[axis].max(p[axis]);
        }
    }
    (bmin, bmax)
}

/// Build a [`TurboBvhNode`] BLAS for `triangles` using the requested [`BvhBuilderKind`],
/// returning `(nodes, ordered_triangles, report)`.
///
/// Empty input returns empty vectors and a zeroed [`BvhBuildReport`].
#[must_use]
pub fn build_blas_bvh2_with_builder(
    triangles: &[GpuPathTriangle],
    builder: BvhBuilderKind,
) -> (Vec<TurboBvhNode>, Vec<GpuPathTriangle>, BvhBuildReport) {
    if triangles.is_empty() {
        return (
            Vec::new(),
            Vec::new(),
            BvhBuildReport {
                builder_used: builder,
                ..Default::default()
            },
        );
    }

    let (turbo_nodes, turbo_tris) = build_turbo_bvh2(triangles);
    let baseline_sah = compute_bvh2_sah_cost(&turbo_nodes, 1.0, 1.2);

    match builder {
        BvhBuilderKind::Default => {
            let report = BvhBuildReport {
                builder_used: BvhBuilderKind::Default,
                node_count: turbo_nodes.len(),
                prim_count: triangles.len(),
                sah_cost: baseline_sah,
                baseline_sah_cost: baseline_sah,
                sah_delta: 0.0,
                gpu_morton_dispatched: false,
            };
            (turbo_nodes, turbo_tris, report)
        }
        BvhBuilderKind::PlocPlusPlus => {
            let aabbs: Vec<([f32; 3], [f32; 3])> =
                triangles.iter().map(triangle_aabb_minmax).collect();
            let ploc_nodes = build_ploc_bvh2_cpu(&aabbs, HPLOC_DEFAULT_SEARCH_RADIUS);
            let ploc_sah = compute_bvh2_sah_cost(&ploc_nodes, 1.0, 1.2);
            let report = BvhBuildReport {
                builder_used: BvhBuilderKind::PlocPlusPlus,
                node_count: ploc_nodes.len(),
                prim_count: triangles.len(),
                sah_cost: ploc_sah,
                baseline_sah_cost: baseline_sah,
                sah_delta: ploc_sah - baseline_sah,
                gpu_morton_dispatched: false,
            };
            // `build_ploc_bvh2_cpu` emits leaves whose `left_or_first()` indexes input order 1:1.
            (ploc_nodes, triangles.to_vec(), report)
        }
    }
}

/// Configuration for the opt-in Specular Manifold Sampling (SMS) caustic pass on
/// [`Cwbvh8ComputeBackend`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmsCausticsConfig {
    pub max_iters: u32,
    pub eta_default: f32,
    pub curvature_scale: f32,
    pub ambient_floor: f32,
}

impl Default for SmsCausticsConfig {
    fn default() -> Self {
        let u = SmsUniforms::default();
        Self {
            max_iters: u.max_iters,
            eta_default: u.eta_default,
            curvature_scale: u.curvature_scale,
            ambient_floor: u.ambient_floor,
        }
    }
}

impl SmsCausticsConfig {
    #[inline]
    fn to_uniforms(
        self,
        pixel_count: usize,
        light_count: usize,
        seed_count: usize,
        bvh_node_count: usize,
    ) -> SmsUniforms {
        SmsUniforms {
            pixel_count: pixel_count as u32,
            light_count: light_count as u32,
            seed_count: seed_count as u32,
            bvh_node_count: bvh_node_count as u32,
            max_iters: self.max_iters,
            eta_default: self.eta_default,
            curvature_scale: self.curvature_scale,
            ambient_floor: self.ambient_floor,
        }
    }
}

/// Output and residency telemetry returned by [`Cwbvh8ComputeBackend::evaluate_sms_caustics`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SmsCausticsOutput {
    /// Linear HDR `[r, g, b, focus_gain]` per receiver surface.
    pub pixels: Vec<[f32; 4]>,
    pub ran_on_gpu: bool,
    pub pipeline_compiles: u32,
    pub dispatches: u64,
}

/// CPU reference SMS caustic evaluator matching `WGSL_SMS_CAUSTICS_COMPUTE` over arbitrary
/// surface/seed/light slices (delegates per-pair solving to [`solve_sms_caustic_pixel_with_bvh`]).
#[must_use]
pub fn solve_sms_caustic_pixels_cpu(
    uniforms: SmsUniforms,
    surfaces: &[RaysHouseSurface],
    seeds: &[SmsSeedRecord],
    lights: &[RaysHouseLight],
) -> Vec<[f32; 4]> {
    solve_sms_caustic_pixels_cpu_with_bvh(uniforms, surfaces, seeds, lights, &[], &[])
}

/// CPU reference SMS caustic evaluator with optional BVH2 shadow occlusion parity.
#[must_use]
pub fn solve_sms_caustic_pixels_cpu_with_bvh(
    uniforms: SmsUniforms,
    surfaces: &[RaysHouseSurface],
    seeds: &[SmsSeedRecord],
    lights: &[RaysHouseLight],
    triangles: &[GpuPathTriangle],
    bvh_nodes: &[TurboBvhNode],
) -> Vec<[f32; 4]> {
    let sanitize = |v: f32| -> f32 {
        if !v.is_finite() || v < 0.0 {
            0.0
        } else {
            v.min(65_504.0)
        }
    };

    let mut pair_uniforms = uniforms;
    pair_uniforms.ambient_floor = 0.0;

    let mut out = Vec::with_capacity(surfaces.len());
    for surf in surfaces {
        if surf.pos_depth[3] < 0.0 {
            out.push([0.0; 4]);
            continue;
        }
        let mut accum = [0.0f32; 3];
        let mut best_gain = 0.0f32;
        let mut any_converged = false;

        for seed in seeds {
            for light in lights {
                let res = solve_sms_caustic_pixel_with_bvh(
                    surf,
                    seed,
                    light,
                    &pair_uniforms,
                    triangles,
                    bvh_nodes,
                );
                if res.converged {
                    accum[0] += sanitize(res.radiance[0]);
                    accum[1] += sanitize(res.radiance[1]);
                    accum[2] += sanitize(res.radiance[2]);
                    best_gain = best_gain.max(sanitize(res.focus_gain));
                    any_converged = true;
                }
            }
        }

        if uniforms.ambient_floor > 0.0 {
            let albedo = [
                surf.albedo_metallic[0].max(0.0),
                surf.albedo_metallic[1].max(0.0),
                surf.albedo_metallic[2].max(0.0),
            ];
            let mut amb = [
                albedo[0] * uniforms.ambient_floor,
                albedo[1] * uniforms.ambient_floor,
                albedo[2] * uniforms.ambient_floor,
            ];
            if let Some(l0) = lights.first() {
                let x_r = Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]);
                let n_r = Vec3::new(
                    surf.normal_roughness[0],
                    surf.normal_roughness[1],
                    surf.normal_roughness[2],
                )
                .normalize_or(Vec3::Y);
                let is_dir = l0.dir_kind[3] > 0.5 && l0.dir_kind[3] < 1.5;
                let l_dir = if is_dir {
                    -Vec3::new(l0.dir_kind[0], l0.dir_kind[1], l0.dir_kind[2])
                        .normalize_or(Vec3::NEG_Y)
                } else {
                    (Vec3::new(l0.pos_radius[0], l0.pos_radius[1], l0.pos_radius[2]) - x_r)
                        .normalize_or(Vec3::Y)
                };
                let ndl = n_r.dot(l_dir).max(0.15);
                for c in 0..3 {
                    amb[c] *= ndl * l0.color_power[c].max(0.1);
                }
            }
            for c in 0..3 {
                accum[c] += amb[c];
            }
        }

        out.push([
            sanitize(accum[0]),
            sanitize(accum[1]),
            sanitize(accum[2]),
            if any_converged {
                sanitize(best_gain)
            } else {
                0.0
            },
        ]);
    }
    out
}

/// Configuration for direct-lit linear HDR frame rendering across both backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectLightingConfig {
    pub camera: GpuPathCamera,
    pub width: u32,
    pub height: u32,
    pub shadow_bias: f32,
    pub ambient_sky: [f32; 3],
}

impl Default for DirectLightingConfig {
    fn default() -> Self {
        Self {
            camera: GpuPathCamera::default(),
            width: 64,
            height: 64,
            shadow_bias: 1e-3,
            ambient_sky: [0.02, 0.025, 0.035],
        }
    }
}

/// Sync statistics emitted by [`RayBackend::sync_scene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendSyncStats {
    pub backend_used: RayBackendKind,
    pub blas_rebuilt: bool,
    pub tlas_updated: bool,
    pub blas_count: u32,
    pub instance_count: u32,
    pub bytes_uploaded: u64,
}

/// Execution telemetry emitted by [`RayBackend::render_direct_lit_hdr`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RayBackendTelemetry {
    pub backend_used: RayBackendKind,
    pub hardware_gpu: bool,
    pub ray_query_supported: bool,
    pub fallback_reason: Option<String>,
    pub blas_builds: u32,
    pub tlas_updates: u32,
    pub dispatch_workgroups: [u32; 3],
    pub resident_storage_bytes: u64,
    pub elapsed_ms: f64,
}

/// Output of [`RayBackend::render_direct_lit_hdr`]: pre-tonemap linear `RGBA32F` + telemetry.
#[derive(Clone, Debug, Default)]
pub struct BackendRenderOutput {
    pub width: u32,
    pub height: u32,
    /// Pre-tonemap exposure-independent linear HDR `RGBA32F` pixels (`[r, g, b, a]`).
    pub linear_hdr_rgba32f: Vec<[f32; 4]>,
    pub telemetry: RayBackendTelemetry,
}

/// Common ray-tracing backend trait operating over [`GpuSceneContract`].
pub trait RayBackend {
    fn kind(&self) -> RayBackendKind;
    fn is_hardware_accelerated(&self) -> bool;
    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError>;
    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError>;
    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError>;
}

// ============================================================================
// Resident GPU Buffer Helper (Zero Per-Frame Reallocations in Steady State)
// ============================================================================

static NEXT_RESIDENT_GPU_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct ResidentGpuBuffer {
    label: &'static str,
    buffer: wgpu::Buffer,
    buffer_id: u64,
    capacity_bytes: u64,
    used_bytes: u64,
    usage: wgpu::BufferUsages,
}

impl ResidentGpuBuffer {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        initial_bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<Self, RayBackendError> {
        let cap = (initial_bytes.len() as u64).max(256).next_power_of_two();
        if cap > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: cap,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            label,
            buffer,
            buffer_id: NEXT_RESIDENT_GPU_BUFFER_ID.fetch_add(1, Ordering::Relaxed),
            capacity_bytes: cap,
            used_bytes: initial_bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
        })
    }

    /// Upload bytes into the resident GPU buffer. Returns `(reallocated, bytes_written)`.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Result<(bool, u64), RayBackendError> {
        let needed = (bytes.len() as u64).max(16);
        if needed > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: needed,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        let mut reallocated = false;
        if needed > self.capacity_bytes {
            let new_cap = needed
                .next_power_of_two()
                .min(MAX_SAFE_STORAGE_BINDING_BYTES);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.buffer_id = NEXT_RESIDENT_GPU_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
            self.capacity_bytes = new_cap;
            reallocated = true;
        }
        self.used_bytes = bytes.len() as u64;
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        Ok((reallocated, bytes.len() as u64))
    }

    /// Overwrite a sub-range in-place at a 4-byte-aligned offset without reallocating.
    fn upload_at(&self, queue: &wgpu::Queue, offset: u64, bytes: &[u8]) -> u64 {
        if bytes.is_empty() || offset.saturating_add(bytes.len() as u64) > self.capacity_bytes {
            return 0;
        }
        queue.write_buffer(&self.buffer, offset, bytes);
        bytes.len() as u64
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        needed_bytes: u64,
    ) -> Result<bool, RayBackendError> {
        let needed = needed_bytes.max(16);
        if needed > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: needed,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        if needed > self.capacity_bytes {
            let new_cap = needed
                .next_power_of_two()
                .min(MAX_SAFE_STORAGE_BINDING_BYTES);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.buffer_id = NEXT_RESIDENT_GPU_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
            self.capacity_bytes = new_cap;
            self.used_bytes = needed;
            return Ok(true);
        }
        self.used_bytes = needed;
        Ok(false)
    }
}

// ============================================================================
// GPU Uniform Layouts
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BackendSceneUniforms {
    cam_pos_bias: [f32; 4],
    cam_forward_fov: [f32; 4],
    cam_right_aspect: [f32; 4],
    cam_up_pad: [f32; 4],
    ambient_pad: [f32; 4],
    /// `x` = width / ray_count, `y` = height, `z` = instance_count, `w` = light_count.
    counts0: [u32; 4],
    /// `x` = cwbvh_node_count, `y` = tri_count, `z` = omm_count, `w` = splat_count.
    counts1: [u32; 4],
    /// `x` = relight_splat_count, `y` = relight_splat_bvh_node_count, `z` = max_reflection_bounces, `w` = canopy_bvh_node_count.
    counts2: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<BackendSceneUniforms>() == 128);

/// Per-instance metadata uploaded for `WgpuRayQueryBackend` mapping `instance_custom_data`
/// to sequential raw triangles (`raw_tris` / `raw_omm_masks`) and material/flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RayQueryInstanceMeta {
    pub raw_tri_offset: u32,
    pub raw_tri_count: u32,
    pub material_slot: u32,
    pub flags: u32,
    pub leaf_kind: u32,
    pub splat_or_prism_offset: u32,
    pub splat_or_prism_count: u32,
    pub tet_offset: u32,
}

const _: () = assert!(std::mem::size_of::<RayQueryInstanceMeta>() == 32);

// ============================================================================
// Shared WGSL Math: SoftwareOmm64, Tet F^-1, GaussianSplat48, HoloPrism, Direct Shading
// ============================================================================

const WGSL_RAYS_HOUSE_COMMON: &str = r#"
const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;
const INSTANCE_FLAG_CUTOUT_OMM: u32 = 4u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

const LEAF_DGF_TRI_OMM: u32 = 0u;
const LEAF_GAUSSIAN_SPLAT_48: u32 = 1u;
const LEAF_HOLO_PRISM_BRICK: u32 = 2u;
const LEAF_TET_REST_FINV: u32 = 3u;

const PI: f32 = 3.14159265359;

struct SceneUniforms {
    cam_pos_bias: vec4<f32>,
    cam_forward_fov: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_pad: vec4<f32>,
    ambient_pad: vec4<f32>,
    counts0: vec4<u32>,
    counts1: vec4<u32>,
    counts2: vec4<u32>,
};

struct GpuTransform3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct GpuInstanceRecord {
    local_to_world: GpuTransform3x4,
    prev_local_to_world: GpuTransform3x4,
    world_to_local: GpuTransform3x4,
    mesh_slot: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    blas_node_offset: u32,
    blas_node_count: u32,
    tri_offset: u32,
    tri_count: u32,
    omm_offset: u32,
    tet_offset: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
};

struct GpuMaterialDesc {
    albedo_opacity: vec4<f32>,
    emissive_power: vec4<f32>,
    pbr_params: vec4<f32>,
    beer_tint_flags: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

struct TetRestPoseTransform {
    row0_rest_x: vec4<f32>,
    row1_rest_y: vec4<f32>,
    row2_rest_z: vec4<f32>,
    deformed_v0_valid: vec4<f32>,
};

struct CanopyGaussianSplat48 {
    center_quat: vec4<u32>,
    scale_density_fp16: vec2<u32>,
    sh_l1_0: vec2<u32>,
    sh_l1_1: vec2<u32>,
    sh_l1_2: vec2<u32>,
};

struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

struct SplatRayHit {
    t: f32,
    alpha: f32,
    splat_idx: u32,
    world_n: vec3<f32>,
};

struct RayQueryDesc {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    flags_mask_tag: vec4<u32>,
};

struct RayHitResult {
    pos_t: vec4<f32>,
    normal_inst: vec4<f32>,
    bary_prim_leaf: vec4<f32>,
    albedo_roughness: vec4<f32>,
};

fn xf_point(m: GpuTransform3x4, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, p) + m.row0.w,
        dot(m.row1.xyz, p) + m.row1.w,
        dot(m.row2.xyz, p) + m.row2.w,
    );
}

fn xf_vector(m: GpuTransform3x4, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, v),
        dot(m.row1.xyz, v),
        dot(m.row2.xyz, v),
    );
}

fn xf_normal_inv_transpose(w2l: GpuTransform3x4, n: vec3<f32>) -> vec3<f32> {
    let wn = vec3<f32>(
        w2l.row0.x * n.x + w2l.row1.x * n.y + w2l.row2.x * n.z,
        w2l.row0.y * n.x + w2l.row1.y * n.y + w2l.row2.y * n.z,
        w2l.row0.z * n.x + w2l.row1.z * n.y + w2l.row2.z * n.z,
    );
    let len = length(wn);
    return select(vec3<f32>(0.0, 1.0, 0.0), wn / len, len > 1e-7);
}

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let bu = clamp(bary.y, 0.0, 1.0);
    let bv = clamp(bary.z, 0.0, 1.0);
    let su = bu * 8.0;
    let sv = bv * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

fn eval_software_omm(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return (word >> (idx & 31u)) & 1u;
}

fn decode_quat_snorm8x4(packed: u32) -> vec4<f32> {
    let x = f32((bitcast<i32>(packed << 24u)) >> 24) / 127.0;
    let y = f32((bitcast<i32>(packed << 16u)) >> 24) / 127.0;
    let z = f32((bitcast<i32>(packed << 8u)) >> 24) / 127.0;
    let w = f32((bitcast<i32>(packed)) >> 24) / 127.0;
    return normalize(vec4<f32>(x, y, z, w));
}

fn rotate_vec_conj_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn rotate_vec_quat_rh(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = vec3<f32>(q.x, q.y, q.z);
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn unpack_quat_spz_10_10_10_2_rh(packed: u32) -> vec4<f32> {
    let sqrt1_2 = 0.70710678;
    let largest_idx = (packed >> 30u) & 3u;
    let c0 = ((f32(packed & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c1 = ((f32((packed >> 10u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c2 = ((f32((packed >> 20u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = sqrt(max(0.0, 1.0 - rem_sq));
    var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (largest_idx == 0u) {
        out = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        out = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        out = vec4<f32>(c0, c1, largest, c2);
    } else {
        out = vec4<f32>(c0, c1, c2, largest);
    }
    return normalize(out);
}

fn unpack_rg11b10f_rh(packed: u32) -> vec3<f32> {
    let r11 = (packed & 0x7FFu) << 4u;
    let g11 = ((packed >> 11u) & 0x7FFu) << 4u;
    let b10 = ((packed >> 22u) & 0x3FFu) << 5u;
    let rg = unpack2x16float(r11 | (g11 << 16u));
    let b = unpack2x16float(b10).x;
    return vec3<f32>(rg.x, rg.y, b);
}

fn unpack_oct_normal_snorm16x2_rh(packed: u32) -> vec3<f32> {
    let o = unpack2x16snorm(packed);
    let nz = 1.0 - abs(o.x) - abs(o.y);
    var x = o.x;
    var y = o.y;
    if (nz < 0.0) {
        let sx = select(-1.0, 1.0, o.x >= 0.0);
        let sy = select(-1.0, 1.0, o.y >= 0.0);
        x = (1.0 - abs(o.y)) * sx;
        y = (1.0 - abs(o.x)) * sy;
    }
    return normalize(vec3<f32>(x, y, nz));
}

fn unpack_pbr_u8x4_rh(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

fn intersect_relightable_causal_splat(
    ro: vec3<f32>,
    rd: vec3<f32>,
    splat: RelightableCausalSplat48,
    splat_idx: u32,
) -> SplatRayHit {
    let center = vec3<f32>(splat.pos_x, splat.pos_y, splat.pos_z);
    let q = unpack_quat_spz_10_10_10_2_rh(splat.rot_spz_u32);
    let sxy = unpack2x16float(splat.scale_xy_fp16);
    let sz_op = unpack2x16float(splat.scale_z_op_fp16);
    let scale = max(vec3<f32>(sxy.x, sxy.y, sz_op.x), vec3<f32>(1e-4));
    let opacity = clamp(sz_op.y, 0.0, 1.0);
    if (opacity <= 1e-4) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let inv_scale = 1.0 / scale;
    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let alpha = clamp(opacity * exp(-0.5 * dist_sq), 0.0, 0.999);
    if (alpha < 0.002) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }

    // Ellipsoid entry normal blended with RelightableCausalSplat48 octahedral normal
    let dt_entry = sqrt(max(1.0 - min(dist_sq, 1.0), 0.0) / dd);
    let p_entry_local = o_local + d_local * max(t_star - dt_entry, 0.0);
    let n_ellip_local = p_entry_local * inv_scale;
    let n_ellip = select(
        -rd,
        normalize(rotate_vec_quat_rh(q, n_ellip_local)),
        dot(n_ellip_local, n_ellip_local) > 1e-8,
    );
    let splat_n = unpack_oct_normal_snorm16x2_rh(splat.normal_oct_snorm16x2);
    let world_n = normalize(mix(splat_n, n_ellip, 0.35));
    return SplatRayHit(t_star, alpha, splat_idx, world_n);
}

fn intersect_canopy_gaussian_splat(
    ro: vec3<f32>,
    rd: vec3<f32>,
    splat: CanopyGaussianSplat48,
) -> vec2<f32> {
    let center = vec3<f32>(
        bitcast<f32>(splat.center_quat.x),
        bitcast<f32>(splat.center_quat.y),
        bitcast<f32>(splat.center_quat.z),
    );
    let q = decode_quat_snorm8x4(splat.center_quat.w);
    let sxy = unpack2x16float(splat.scale_density_fp16.x);
    let szd = unpack2x16float(splat.scale_density_fp16.y);
    let inv_scale = 1.0 / max(vec3<f32>(sxy.x, sxy.y, szd.x), vec3<f32>(1e-3));
    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return vec2<f32>(-1.0, 0.0);
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let alpha = szd.y * exp(-0.5 * dist_sq);
    return vec2<f32>(t_star, alpha);
}

fn eval_ggx_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let a = max(roughness * roughness, 0.0004);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom + 1e-7);

    let k = (roughness + 1.0);
    let k_g = (k * k) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k_g) + k_g);
    let gl = ndotl / (ndotl * (1.0 - k_g) + k_g);
    let g = gv * gl;

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;
    return (diff + spec) * ndotl;
}

fn generate_primary_ray(px: u32, py: u32, width: u32, height: u32) -> vec3<f32> {
    let u_ndc = ((f32(px) + 0.5) / f32(width)) * 2.0 - 1.0;
    let v_ndc = 1.0 - ((f32(py) + 0.5) / f32(height)) * 2.0;
    let tan_half = tan(u.cam_forward_fov.w * 0.5);
    let aspect = u.cam_right_aspect.w;
    return normalize(
        u.cam_forward_fov.xyz
        + u.cam_right_aspect.xyz * (u_ndc * aspect * tan_half)
        + u.cam_up_pad.xyz * (v_ndc * tan_half)
    );
}
"#;

const WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL: &str = r#"
struct Cwbvh8NodeGpu {
    p_x: f32,
    p_y: f32,
    p_z: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta_0: u32,
    meta_1: u32,
    qlo_x0: u32,
    qlo_x1: u32,
    qlo_y0: u32,
    qlo_y1: u32,
    qlo_z0: u32,
    qlo_z1: u32,
    qhi_x0: u32,
    qhi_x1: u32,
    qhi_y0: u32,
    qhi_y1: u32,
    qhi_z0: u32,
    qhi_z1: u32,
};

struct HoloPrismFace64Gpu {
    w: array<u32, 16>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(2) var<storage, read> materials: array<GpuMaterialDesc>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> tets: array<TetRestPoseTransform>;
@group(0) @binding(8) var<storage, read> splats: array<CanopyGaussianSplat48>;
@group(0) @binding(9) var<storage, read> prisms: array<HoloPrismFace64Gpu>;
@group(0) @binding(12) var<storage, read> relight_splats: array<RelightableCausalSplat48>;
@group(0) @binding(13) var<storage, read> relight_splat_bvh_nodes: array<Cwbvh8NodeGpu>;

fn extract_byte8(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    let shift = (slot & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn intersect_aabb_ray(
    ro: vec3<f32>,
    inv_rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min_in: f32,
    t_max_in: f32,
) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, t_min_in));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, t_max_in));
    return vec2<f32>(t_enter, t_exit);
}

struct TraceHitInternal {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    local_n: vec3<f32>,
    leaf_kind: u32,
};

const CWBVH8_STACK_SIZE: u32 = 32u;

fn trace_cwbvh8_scene(world_ro: vec3<f32>, world_rd: vec3<f32>, t_min: f32, t_max: f32, any_hit: bool) -> TraceHitInternal {
    var best = TraceHitInternal(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
    var best_t = t_max;
    let inst_count = u.counts0.z;
    let total_nodes = u.counts1.x;
    let total_tris = u.counts1.y;
    let total_omm = u.counts1.z;
    let inv_world_rd = 1.0 / select(world_rd, vec3<f32>(1e-6), abs(world_rd) < vec3<f32>(1e-6));

    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        if (inst.leaf_kind == LEAF_DGF_TRI_OMM) {
            if (inst.blas_node_count == 0u || inst.tri_count == 0u) {
                continue;
            }
            // Conservative world-space AABB slab early-out before world_to_local transform
            // (Arvo's affine AABB transform of the root CWBVH8 node's occupied child union).
            if (inst.blas_node_offset < total_nodes) {
                let root = cwbvh_nodes[inst.blas_node_offset];
                let r_p = vec3<f32>(root.p_x, root.p_y, root.p_z);
                let r_step = vec3<f32>(
                    bitcast<f32>((root.e_imask & 0xFFu) << 23u),
                    bitcast<f32>(((root.e_imask >> 8u) & 0xFFu) << 23u),
                    bitcast<f32>(((root.e_imask >> 16u) & 0xFFu) << 23u),
                );
                var min_q = vec3<f32>(255.0);
                var max_q = vec3<f32>(0.0);
                var has_child = false;
                for (var rs: u32 = 0u; rs < 8u; rs = rs + 1u) {
                    if (extract_byte8(root.meta_0, root.meta_1, rs) == 0u) {
                        continue;
                    }
                    has_child = true;
                    min_q = min(min_q, vec3<f32>(
                        f32(extract_byte8(root.qlo_x0, root.qlo_x1, rs)),
                        f32(extract_byte8(root.qlo_y0, root.qlo_y1, rs)),
                        f32(extract_byte8(root.qlo_z0, root.qlo_z1, rs)),
                    ));
                    max_q = max(max_q, vec3<f32>(
                        f32(extract_byte8(root.qhi_x0, root.qhi_x1, rs)),
                        f32(extract_byte8(root.qhi_y0, root.qhi_y1, rs)),
                        f32(extract_byte8(root.qhi_z0, root.qhi_z1, rs)),
                    ));
                }
                if (has_child) {
                    let lmin = r_p + min_q * r_step;
                    let lmax = r_p + max_q * r_step;
                    if (all(lmin <= lmax)) {
                        let center = 0.5 * (lmin + lmax);
                        let extent = 0.5 * (lmax - lmin);
                        let m = inst.local_to_world;
                        let w_center = xf_point(m, center);
                        let w_extent = vec3<f32>(
                            dot(abs(m.row0.xyz), extent),
                            dot(abs(m.row1.xyz), extent),
                            dot(abs(m.row2.xyz), extent),
                        );
                        let w_hit = intersect_aabb_ray(
                            world_ro,
                            inv_world_rd,
                            w_center - w_extent,
                            w_center + w_extent,
                            t_min,
                            best_t,
                        );
                        if (w_hit.y < w_hit.x) {
                            continue;
                        }
                    }
                }
            }
        }
        var local_ro = xf_point(inst.world_to_local, world_ro);
        var local_rd = xf_vector(inst.world_to_local, world_rd);

        if (inst.leaf_kind == LEAF_TET_REST_FINV && inst.tet_offset < arrayLength(&tets)) {
            let tet = tets[inst.tet_offset];
            if (tet.deformed_v0_valid.w > 0.5) {
                let r0 = vec3<f32>(tet.row0_rest_x.w, tet.row1_rest_y.w, tet.row2_rest_z.w);
                let d0 = tet.deformed_v0_valid.xyz;
                let diff_o = local_ro - d0;
                local_ro = r0 + vec3<f32>(
                    dot(tet.row0_rest_x.xyz, diff_o),
                    dot(tet.row1_rest_y.xyz, diff_o),
                    dot(tet.row2_rest_z.xyz, diff_o),
                );
                local_rd = vec3<f32>(
                    dot(tet.row0_rest_x.xyz, local_rd),
                    dot(tet.row1_rest_y.xyz, local_rd),
                    dot(tet.row2_rest_z.xyz, local_rd),
                );
            }
        }

        if (inst.leaf_kind == LEAF_GAUSSIAN_SPLAT_48) {
            let s_off = inst.splat_or_prism_offset;
            let s_cnt = inst.splat_or_prism_count;
            for (var si: u32 = 0u; si < s_cnt; si = si + 1u) {
                let res = intersect_canopy_gaussian_splat(local_ro, local_rd, splats[s_off + si]);
                if (res.x > t_min && res.x < best_t && res.y > 0.25) {
                    best_t = res.x;
                    best.t = res.x;
                    best.inst_slot = ii;
                    best.prim_idx = si;
                    best.local_n = normalize(-local_rd);
                    best.leaf_kind = LEAF_GAUSSIAN_SPLAT_48;
                    if (any_hit) {
                        return best;
                    }
                }
            }
            continue;
        }

        if (inst.leaf_kind == LEAF_HOLO_PRISM_BRICK && inst.splat_or_prism_count > 0u) {
            let p_off = inst.splat_or_prism_offset;
            for (var pi: u32 = 0u; pi < inst.splat_or_prism_count; pi = pi + 1u) {
                let pf = prisms[p_off + pi];
                let po = vec3<f32>(bitcast<f32>(pf.w[0]), bitcast<f32>(pf.w[1]), bitcast<f32>(pf.w[2]));
                let pu = vec3<f32>(bitcast<f32>(pf.w[3]), bitcast<f32>(pf.w[4]), bitcast<f32>(pf.w[5]));
                let pv = vec3<f32>(bitcast<f32>(pf.w[6]), bitcast<f32>(pf.w[7]), bitcast<f32>(pf.w[8]));
                let pn = normalize(cross(pu, pv));
                let denom = dot(local_rd, pn);
                if (abs(denom) > 1e-6) {
                    let pt = dot(po - local_ro, pn) / denom;
                    if (pt > t_min && pt < best_t) {
                        let rel = local_ro + local_rd * pt - po;
                        let u_c = dot(rel, pu) / max(dot(pu, pu), 1e-6);
                        let v_c = dot(rel, pv) / max(dot(pv, pv), 1e-6);
                        if (u_c >= 0.0 && u_c <= 1.0 && v_c >= 0.0 && v_c <= 1.0) {
                            best_t = pt;
                            best.t = pt;
                            best.inst_slot = ii;
                            best.prim_idx = pi;
                            best.bary_u = u_c;
                            best.bary_v = v_c;
                            best.local_n = pn;
                            best.leaf_kind = LEAF_HOLO_PRISM_BRICK;
                            if (any_hit) {
                                return best;
                            }
                        }
                    }
                }
            }
            continue;
        }

        if (inst.blas_node_count == 0u || inst.tri_count == 0u) {
            continue;
        }
        let inv_rd = 1.0 / select(local_rd, vec3<f32>(1e-6), abs(local_rd) < vec3<f32>(1e-6));
        let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u;
        let octant: u32 = select(0u, 1u, inv_rd.x < 0.0)
            | select(0u, 2u, inv_rd.y < 0.0)
            | select(0u, 4u, inv_rd.z < 0.0);
        var stack: array<u32, 32>;
        var sp: u32 = 0u;
        var has_node: bool = true;
        var rel_node: u32 = 0u;

        while (has_node) {
            if (rel_node >= inst.blas_node_count) {
                if (sp > 0u) {
                    sp = sp - 1u;
                    rel_node = stack[sp];
                } else {
                    has_node = false;
                }
                continue;
            }
            let abs_node = inst.blas_node_offset + rel_node;
            if (abs_node >= total_nodes) {
                if (sp > 0u) {
                    sp = sp - 1u;
                    rel_node = stack[sp];
                } else {
                    has_node = false;
                }
                continue;
            }
            let node = cwbvh_nodes[abs_node];
            let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
            let step = vec3<f32>(
                bitcast<f32>((node.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
            );
            let imask = (node.e_imask >> 24u) & 0xFFu;
            var near_t: f32 = 1e30;
            var near_child: u32 = 0u;
            var has_near: bool = false;

            for (var raw_s: u32 = 0u; raw_s < 8u; raw_s = raw_s + 1u) {
                let s = raw_s ^ octant;
                let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
                if (meta_b == 0u) {
                    continue;
                }
                let qlo = vec3<f32>(
                    f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                    f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                    f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
                );
                let qhi = vec3<f32>(
                    f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                    f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                    f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
                );
                let cmin = p + qlo * step;
                let cmax = p + qhi * step;
                let hit_box = intersect_aabb_ray(local_ro, inv_rd, cmin, cmax, t_min, best_t);
                if (hit_box.y < hit_box.x) {
                    continue;
                }

                if ((imask & (1u << s)) != 0u) {
                    let child_idx = node.child_base_idx + (meta_b & 0x1Fu);
                    if (!has_near) {
                        near_child = child_idx;
                        near_t = hit_box.x;
                        has_near = true;
                    } else if (hit_box.x < near_t) {
                        if (sp < CWBVH8_STACK_SIZE) {
                            stack[sp] = near_child;
                            sp = sp + 1u;
                        }
                        near_child = child_idx;
                        near_t = hit_box.x;
                    } else if (sp < CWBVH8_STACK_SIZE) {
                        stack[sp] = child_idx;
                        sp = sp + 1u;
                    }
                } else {
                    let leaf_tris = (meta_b >> 5u) & 0x07u;
                    let leaf_off = meta_b & 0x1Fu;
                    let base_tri = node.tri_base_idx + leaf_off;
                    for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {
                        let rel_tri = base_tri + k;
                        if (rel_tri >= inst.tri_count) {
                            continue;
                        }
                        let abs_tri = inst.tri_offset + rel_tri;
                        if (abs_tri >= total_tris) {
                            continue;
                        }
                        let tri = tris[abs_tri];
                        let e1 = tri.p1.xyz - tri.p0.xyz;
                        let e2 = tri.p2.xyz - tri.p0.xyz;
                        let h = cross(local_rd, e2);
                        let a = dot(e1, h);
                        if (abs(a) < 1e-7) {
                            continue;
                        }
                        let f = 1.0 / a;
                        let sv = local_ro - tri.p0.xyz;
                        let bu = f * dot(sv, h);
                        if (bu < 0.0 || bu > 1.0) {
                            continue;
                        }
                        let q = cross(sv, e1);
                        let bv = f * dot(local_rd, q);
                        if (bv < 0.0 || bu + bv > 1.0) {
                            continue;
                        }
                        let t = f * dot(e2, q);
                        if (t > t_min && t < best_t) {
                            let bw = 1.0 - bu - bv;
                            if (use_omm) {
                                let omm_idx = inst.omm_offset + rel_tri;
                                if (omm_idx < total_omm) {
                                    if (eval_software_omm(omm_masks[omm_idx], vec3<f32>(bw, bu, bv)) == 0u) {
                                        continue;
                                    }
                                }
                            }
                            best_t = t;
                            best.t = t;
                            best.inst_slot = ii;
                            best.prim_idx = rel_tri;
                            best.bary_u = bu;
                            best.bary_v = bv;
                            best.local_n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
                            best.leaf_kind = inst.leaf_kind;
                            if (any_hit) {
                                return best;
                            }
                        }
                    }
                }
            }

            if (has_near && (any_hit || near_t <= best_t)) {
                rel_node = near_child;
            } else if (sp > 0u) {
                sp = sp - 1u;
                rel_node = stack[sp];
            } else {
                has_node = false;
            }
        }
    }
    return best;
}

fn trace_relight_splat_bvh_closest(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> SplatRayHit {
    var best = SplatRayHit(-1.0, 0.0, 0u, vec3<f32>(0.0, 1.0, 0.0));
    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return best;
    }
    var best_t = t_max;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let octant: u32 = select(0u, 1u, inv_rd.x < 0.0)
        | select(0u, 2u, inv_rd.y < 0.0)
        | select(0u, 4u, inv_rd.z < 0.0);
    var stack: array<u32, 32>;
    var sp: u32 = 0u;
    var has_node: bool = true;
    var node_idx: u32 = 0u;

    while (has_node) {
        if (node_idx >= node_cnt) {
            if (sp > 0u) {
                sp = sp - 1u;
                node_idx = stack[sp];
            } else {
                has_node = false;
            }
            continue;
        }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        var near_t: f32 = 1e30;
        var near_child: u32 = 0u;
        var has_near: bool = false;

        for (var raw_s: u32 = 0u; raw_s < 8u; raw_s = raw_s + 1u) {
            let s = raw_s ^ octant;
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, best_t);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let child_idx = node.child_base_idx + (meta_b & 0x1Fu);
                if (!has_near) {
                    near_child = child_idx;
                    near_t = hit_box.x;
                    has_near = true;
                } else if (hit_box.x < near_t) {
                    if (sp < CWBVH8_STACK_SIZE) {
                        stack[sp] = near_child;
                        sp = sp + 1u;
                    }
                    near_child = child_idx;
                    near_t = hit_box.x;
                } else if (sp < CWBVH8_STACK_SIZE) {
                    stack[sp] = child_idx;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < best_t && h.alpha >= 0.25) {
                        best_t = h.t;
                        best = h;
                    }
                }
            }
        }

        if (has_near && near_t <= best_t) {
            node_idx = near_child;
        } else if (sp > 0u) {
            sp = sp - 1u;
            node_idx = stack[sp];
        } else {
            has_node = false;
        }
    }
    return best;
}

fn trace_relight_splat_bvh_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    var transmittance = 1.0;

    // Also include CanopyGaussianSplat48 instances in Beer-Lambert shadow transmittance
    let inst_count = u.counts0.z;
    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        if (inst.leaf_kind == LEAF_GAUSSIAN_SPLAT_48) {
            let local_ro = xf_point(inst.world_to_local, ro);
            let local_rd = xf_vector(inst.world_to_local, rd);
            let s_off = inst.splat_or_prism_offset;
            let s_cnt = inst.splat_or_prism_count;
            for (var si: u32 = 0u; si < s_cnt; si = si + 1u) {
                let res = intersect_canopy_gaussian_splat(local_ro, local_rd, splats[s_off + si]);
                if (res.x > t_min && res.x < t_max && res.y > 0.002) {
                    transmittance = transmittance * (1.0 - clamp(res.y, 0.0, 0.999));
                    if (transmittance < 1e-3) {
                        return 0.0;
                    }
                }
            }
        }
    }

    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return transmittance;
    }
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let octant: u32 = select(0u, 1u, inv_rd.x < 0.0)
        | select(0u, 2u, inv_rd.y < 0.0)
        | select(0u, 4u, inv_rd.z < 0.0);
    var stack: array<u32, 32>;
    var sp: u32 = 0u;
    var has_node: bool = true;
    var node_idx: u32 = 0u;

    while (has_node) {
        if (node_idx >= node_cnt) {
            if (sp > 0u) {
                sp = sp - 1u;
                node_idx = stack[sp];
            } else {
                has_node = false;
            }
            continue;
        }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        var near_t: f32 = 1e30;
        var near_child: u32 = 0u;
        var has_near: bool = false;

        for (var raw_s: u32 = 0u; raw_s < 8u; raw_s = raw_s + 1u) {
            let s = raw_s ^ octant;
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let child_idx = node.child_base_idx + (meta_b & 0x1Fu);
                if (!has_near) {
                    near_child = child_idx;
                    near_t = hit_box.x;
                    has_near = true;
                } else if (hit_box.x < near_t) {
                    if (sp < CWBVH8_STACK_SIZE) {
                        stack[sp] = near_child;
                        sp = sp + 1u;
                    }
                    near_child = child_idx;
                    near_t = hit_box.x;
                } else if (sp < CWBVH8_STACK_SIZE) {
                    stack[sp] = child_idx;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.002) {
                        transmittance = transmittance * (1.0 - h.alpha);
                        if (transmittance < 1e-3) {
                            return 0.0;
                        }
                    }
                }
            }
        }

        if (has_near) {
            node_idx = near_child;
        } else if (sp > 0u) {
            sp = sp - 1u;
            node_idx = stack[sp];
        } else {
            has_node = false;
        }
    }
    return transmittance;
}

fn trace_cwbvh8_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let occ = trace_cwbvh8_scene(ro, rd, t_min, t_max, true);
    if (occ.t >= 0.0) {
        return 0.0;
    }
    return trace_relight_splat_bvh_transmittance(ro, rd, t_min, t_max);
}

fn shade_relightable_splat(
    s: RelightableCausalSplat48,
    world_p: vec3<f32>,
    world_n_in: vec3<f32>,
    view_dir: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let albedo_raw = unpack_rg11b10f_rh(s.albedo_rg11b10_wet);
    let emissive = unpack_rg11b10f_rh(s.emissive_rg11b10);
    let pbr = unpack_pbr_u8x4_rh(s.pbr_u8x4);
    let darken = clamp(1.0 - 0.42 * pbr.z, 0.25, 1.0);
    let albedo = albedo_raw * darken;
    let rough = clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.04, 1.0);
    let metal = clamp(pbr.y, 0.0, 1.0);
    var n = normalize(world_n_in);
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    var accum = emissive + albedo * (u.ambient_pad.rgb + vec3<f32>(0.02));
    let light_count = u.counts0.w;
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;
        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }
        // Check opaque mesh occlusion along shadow ray (avoid self-shadowing inside same splat)
        let occ_mesh = trace_cwbvh8_scene(world_p + l_dir * max(bias * 2.0, 0.02), l_dir, bias, max(l_dist - bias * 2.0, bias), true);
        if (occ_mesh.t < 0.0) {
            let brdf = eval_ggx_brdf(n, view_dir, l_dir, albedo, rough, metal);
            // Soft wrap scattering for thin foliage/mist/smoke splats
            let wrap_diff = (albedo / PI) * max(dot(n, l_dir) * 0.5 + 0.5, 0.12) * 0.35;
            accum = accum + (brdf + wrap_diff) * rad;
        }
    }
    return accum;
}

fn trace_relight_splat_bvh_radiance(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_min: f32,
    t_max: f32,
    bg_rgb: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let splat_cnt = u.counts2.x;
    let node_cnt = u.counts2.y;
    if (splat_cnt == 0u || node_cnt == 0u) {
        return bg_rgb;
    }

    var hits: array<SplatRayHit, 8>;
    var hit_count: u32 = 0u;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let octant: u32 = select(0u, 1u, inv_rd.x < 0.0)
        | select(0u, 2u, inv_rd.y < 0.0)
        | select(0u, 4u, inv_rd.z < 0.0);
    var stack: array<u32, 32>;
    var sp: u32 = 0u;
    var has_node: bool = true;
    var node_idx: u32 = 0u;

    while (has_node) {
        if (node_idx >= node_cnt) {
            if (sp > 0u) {
                sp = sp - 1u;
                node_idx = stack[sp];
            } else {
                has_node = false;
            }
            continue;
        }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        var near_t: f32 = 1e30;
        var near_child: u32 = 0u;
        var has_near: bool = false;

        for (var raw_s: u32 = 0u; raw_s < 8u; raw_s = raw_s + 1u) {
            let s = raw_s ^ octant;
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) {
                continue;
            }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) {
                continue;
            }
            if ((imask & (1u << s)) != 0u) {
                let child_idx = node.child_base_idx + (meta_b & 0x1Fu);
                if (!has_near) {
                    near_child = child_idx;
                    near_t = hit_box.x;
                    has_near = true;
                } else if (hit_box.x < near_t) {
                    if (sp < CWBVH8_STACK_SIZE) {
                        stack[sp] = near_child;
                        sp = sp + 1u;
                    }
                    near_child = child_idx;
                    near_t = hit_box.x;
                } else if (sp < CWBVH8_STACK_SIZE) {
                    stack[sp] = child_idx;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) {
                        continue;
                    }
                    let h = intersect_relightable_causal_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.004) {
                        // Insertion sort front-to-back into top-8 splat hits
                        if (hit_count < 8u || h.t < hits[7u].t) {
                            let lim = min(hit_count, 7u);
                            var ins = lim;
                            for (var m: u32 = 0u; m < lim; m = m + 1u) {
                                if (h.t < hits[m].t) {
                                    ins = m;
                                    break;
                                }
                            }
                            let upper = min(hit_count, 7u);
                            for (var sh: u32 = upper; sh > ins; sh = sh - 1u) {
                                hits[sh] = hits[sh - 1u];
                            }
                            hits[ins] = h;
                            if (hit_count < 8u) {
                                hit_count = hit_count + 1u;
                            }
                        }
                    }
                }
            }
        }

        if (has_near) {
            node_idx = near_child;
        } else if (sp > 0u) {
            sp = sp - 1u;
            node_idx = stack[sp];
        } else {
            has_node = false;
        }
    }

    if (hit_count == 0u) {
        return bg_rgb;
    }

    var accum = vec3<f32>(0.0);
    var transmittance = 1.0;
    let view_dir = -rd;
    for (var i: u32 = 0u; i < hit_count; i = i + 1u) {
        let h = hits[i];
        let wp = ro + rd * h.t;
        let splat_rgb = shade_relightable_splat(relight_splats[h.splat_idx], wp, h.world_n, view_dir, bias);
        accum = accum + transmittance * h.alpha * splat_rgb;
        transmittance = transmittance * (1.0 - h.alpha);
        if (transmittance < 1e-3) {
            break;
        }
    }
    return accum + transmittance * bg_rgb;
}
"#;

const WGSL_CWBVH8_TRACE_BATCH_COMPUTE: &str = r#"
@group(0) @binding(10) var<storage, read> ray_batch: array<RayQueryDesc>;
@group(0) @binding(11) var<storage, read_write> hit_batch: array<RayHitResult>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    let total = u.counts0.x;
    if (idx >= total) {
        return;
    }
    let ray = ray_batch[idx];
    let any_hit = (ray.flags_mask_tag.x & 1u) != 0u;
    let h = trace_cwbvh8_scene(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, ray.dir_tmax.w, any_hit);
    let max_splat_t = select(ray.dir_tmax.w, h.t, h.t >= 0.0);
    let sh = trace_relight_splat_bvh_closest(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, max_splat_t);
    if (sh.t >= 0.0 && (h.t < 0.0 || sh.t < h.t)) {
        let rs = relight_splats[sh.splat_idx];
        let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * sh.t;
        let alb = unpack_rg11b10f_rh(rs.albedo_rg11b10_wet);
        let pbr = unpack_pbr_u8x4_rh(rs.pbr_u8x4);
        hit_batch[idx] = RayHitResult(
            vec4<f32>(world_p, sh.t),
            vec4<f32>(sh.world_n, bitcast<f32>(0xFFFFFFFFu)),
            vec4<f32>(sh.alpha, 0.0, bitcast<f32>(sh.splat_idx), bitcast<f32>(LEAF_GAUSSIAN_SPLAT_48)),
            vec4<f32>(alb, pbr.x),
        );
        return;
    }
    if (h.t < 0.0) {
        hit_batch[idx] = RayHitResult(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        return;
    }
    let inst = instances[h.inst_slot];
    let mat = materials[inst.material_slot];
    let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * h.t;
    let world_n = xf_normal_inv_transpose(inst.world_to_local, h.local_n);
    hit_batch[idx] = RayHitResult(
        vec4<f32>(world_p, h.t),
        vec4<f32>(world_n, bitcast<f32>(h.inst_slot)),
        vec4<f32>(h.bary_u, h.bary_v, bitcast<f32>(h.prim_idx), bitcast<f32>(h.leaf_kind)),
        vec4<f32>(mat.albedo_opacity.rgb, mat.pbr_params.x),
    );
}
"#;

const WGSL_CWBVH8_DIRECT_LIT_COMPUTE: &str = r#"
@group(0) @binding(10) var<storage, read_write> hdr_out: array<vec4<f32>>;

fn shade_cwbvh8_surface(
    hit: TraceHitInternal,
    ro: vec3<f32>,
    rd: vec3<f32>,
    bias: f32,
) -> vec3<f32> {
    let inst = instances[hit.inst_slot];
    let mat = materials[inst.material_slot];
    let world_p = ro + rd * hit.t;
    var world_n = xf_normal_inv_transpose(inst.world_to_local, hit.local_n);
    if (dot(world_n, -rd) < 0.0) {
        world_n = -world_n;
    }

    var accum = mat.emissive_power.rgb + mat.albedo_opacity.rgb * u.ambient_pad.rgb;
    let light_count = u.counts0.w;
    let view_dir = -rd;

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;

        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }

        let ndotl = dot(world_n, l_dir);
        if (ndotl > 0.0) {
            let shadow_ro = world_p + world_n * bias;
            let shadow_tmax = max(l_dist - bias * 2.0, bias);
            let transmittance = trace_cwbvh8_transmittance(shadow_ro, l_dir, bias, shadow_tmax);
            if (transmittance > 1e-4) {
                let brdf = eval_ggx_brdf(
                    world_n,
                    view_dir,
                    l_dir,
                    mat.albedo_opacity.rgb,
                    mat.pbr_params.x,
                    mat.pbr_params.y,
                );
                accum = accum + brdf * rad * transmittance;
            }
        }
    }
    return accum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts0.x;
    let h = u.counts0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px_idx = gid.y * w + gid.x;
    let ro = u.cam_pos_bias.xyz;
    let rd = generate_primary_ray(gid.x, gid.y, w, h);
    let bias = max(u.cam_pos_bias.w, 1e-4);

    let hit = trace_cwbvh8_scene(ro, rd, 1e-4, 1e6, false);
    var surface_rgb = u.ambient_pad.rgb;
    var t_opaque = 1e6;

    if (hit.t >= 0.0) {
        t_opaque = hit.t;
        surface_rgb = shade_cwbvh8_surface(hit, ro, rd, bias);

        let inst = instances[hit.inst_slot];
        let mat = materials[inst.material_slot];
        let rough = mat.pbr_params.x;
        let metal = mat.pbr_params.y;
        let is_glossy = (rough < 0.5) || (metal > 0.05) || ((inst.flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u);
        if (is_glossy && u.counts2.z > 0u) {
            let world_p = ro + rd * hit.t;
            var world_n = xf_normal_inv_transpose(inst.world_to_local, hit.local_n);
            if (dot(world_n, -rd) < 0.0) {
                world_n = -world_n;
            }
            let refl_dir = reflect(rd, world_n);
            let refl_ro = world_p + world_n * bias;
            let refl_hit = trace_cwbvh8_scene(refl_ro, refl_dir, bias, 1e6, false);
            var refl_bg = u.ambient_pad.rgb;
            var refl_tmax = 1e6;
            if (refl_hit.t >= 0.0) {
                refl_tmax = refl_hit.t;
                refl_bg = shade_cwbvh8_surface(refl_hit, refl_ro, refl_dir, bias);
            }
            let refl_rad = trace_relight_splat_bvh_radiance(refl_ro, refl_dir, bias, refl_tmax, refl_bg, bias);
            let ndotv = clamp(dot(world_n, -rd), 0.02, 1.0);
            let f0 = mix(vec3<f32>(0.04), mat.albedo_opacity.rgb, metal);
            let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndotv, 5.0);
            let gloss_w = clamp(1.0 - rough * 1.5, 0.05, 1.0);
            surface_rgb = surface_rgb + f_schlick * gloss_w * refl_rad;
        }
    }

    let final_rgb = trace_relight_splat_bvh_radiance(ro, rd, 1e-4, t_opaque, surface_rgb, bias);
    hdr_out[px_idx] = vec4<f32>(final_rgb, 1.0);
}
"#;

// ============================================================================
// Backend 1: Cwbvh8ComputeBackend (Portable Resident Hardware Compute)
// ============================================================================

/// Resident GPU `Cwbvh8` compute ray-tracing backend.
///
/// Reuses GPU storage buffers across frames with zero per-frame allocations in steady state,
/// zero BLAS rebuilds on transform-only edits, bounded 2D/tiled dispatches (`<= 65,535` WGs/axis),
/// and zero forced readbacks in steady-state [`Self::dispatch_direct_lit_resident`].
#[derive(Debug)]
pub struct Cwbvh8ComputeBackend {
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    trace_pipeline: Option<wgpu::ComputePipeline>,
    direct_lit_pipeline: Option<wgpu::ComputePipeline>,
    last_synced_versions: SceneDirtyState,
    cached_snapshot: GpuSceneSnapshot,
    // Resident GPU buffers
    uniform_buf: Option<ResidentGpuBuffer>,
    instance_buf: Option<ResidentGpuBuffer>,
    material_buf: Option<ResidentGpuBuffer>,
    light_buf: Option<ResidentGpuBuffer>,
    node_buf: Option<ResidentGpuBuffer>,
    tri_buf: Option<ResidentGpuBuffer>,
    omm_buf: Option<ResidentGpuBuffer>,
    tet_buf: Option<ResidentGpuBuffer>,
    splat_buf: Option<ResidentGpuBuffer>,
    prism_buf: Option<ResidentGpuBuffer>,
    relight_splat_buf: Option<ResidentGpuBuffer>,
    relight_splat_bvh_buf: Option<ResidentGpuBuffer>,
    relight_splat_count: u32,
    relight_splat_bvh_node_count: u32,
    max_reflection_bounces: u32,
    ray_buf: Option<ResidentGpuBuffer>,
    hit_buf: Option<ResidentGpuBuffer>,
    hdr_buf: Option<ResidentGpuBuffer>,
    readback_buf: Option<ResidentGpuBuffer>,
    last_sync_stats: BackendSyncStats,
    cached_mesh_hashes: HashSet<u64>,
    last_blas_rebuilt_count: u32,
    last_blas_reused_count: u32,
    last_tlas_patched_slots: u32,
    dual_rate_tlas: DualRateTlasState,
    cached_lit_bg: Option<([u64; 13], wgpu::BindGroup)>,
    cached_trace_bg: Option<([u64; 14], wgpu::BindGroup)>,
    bind_group_rebuilds: u64,
    // Opt-in H-PLOC / PLOC++ BVH2 builder state (zero startup cost when Default).
    bvh_builder: BvhBuilderKind,
    hploc_pipeline: Option<GpuHplocPipeline>,
    hploc_pipeline_compiles: u32,
    last_bvh_build_report: Option<BvhBuildReport>,
    cached_blas_bvh2: Vec<TurboBvhNode>,
    // Opt-in SMS caustic pass state (lazy-compiled once; zero per-frame recompiles).
    sms_caustics_enabled: bool,
    sms_caustics_pipeline: Option<SmsCausticsPipeline>,
    sms_caustics_pipeline_compiles: u32,
    sms_caustics_dispatches: u64,
}

impl Cwbvh8ComputeBackend {
    #[must_use]
    pub fn new(render_device: &WgpuRenderDevice) -> Self {
        let (device, queue) = match (render_device.device(), render_device.queue()) {
            (Some(d), Some(q)) => (Some(d.clone()), Some(q.clone())),
            _ => (None, None),
        };
        let mut this = Self {
            device,
            queue,
            trace_pipeline: None,
            direct_lit_pipeline: None,
            last_synced_versions: SceneDirtyState::default(),
            cached_snapshot: GpuSceneSnapshot::default(),
            uniform_buf: None,
            instance_buf: None,
            material_buf: None,
            light_buf: None,
            node_buf: None,
            tri_buf: None,
            omm_buf: None,
            tet_buf: None,
            splat_buf: None,
            prism_buf: None,
            relight_splat_buf: None,
            relight_splat_bvh_buf: None,
            relight_splat_count: 0,
            relight_splat_bvh_node_count: 0,
            max_reflection_bounces: 1,
            ray_buf: None,
            hit_buf: None,
            hdr_buf: None,
            readback_buf: None,
            last_sync_stats: BackendSyncStats::default(),
            cached_mesh_hashes: HashSet::new(),
            last_blas_rebuilt_count: 0,
            last_blas_reused_count: 0,
            last_tlas_patched_slots: 0,
            dual_rate_tlas: DualRateTlasState::new(),
            cached_lit_bg: None,
            cached_trace_bg: None,
            bind_group_rebuilds: 0,
            bvh_builder: BvhBuilderKind::Default,
            hploc_pipeline: None,
            hploc_pipeline_compiles: 0,
            last_bvh_build_report: None,
            cached_blas_bvh2: Vec::new(),
            sms_caustics_enabled: false,
            sms_caustics_pipeline: None,
            sms_caustics_pipeline_compiles: 0,
            sms_caustics_dispatches: 0,
        };
        this.init_pipelines_and_buffers();
        this
    }

    /// Number of unique mesh BLAS entries rebuilt during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_blas_rebuilt_count(&self) -> u32 {
        self.last_blas_rebuilt_count
    }

    /// Number of unchanged mesh BLAS entries reused from the content-addressed cache
    /// during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_blas_reused_count(&self) -> u32 {
        self.last_blas_reused_count
    }

    /// Dual-rate TLAS dirty tracking state (static vs dynamic instance slots).
    #[inline]
    #[must_use]
    pub fn dual_rate_tlas(&self) -> &DualRateTlasState {
        &self.dual_rate_tlas
    }

    /// Number of TLAS instance slots patched during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_tlas_patched_slots(&self) -> u32 {
        self.last_tlas_patched_slots
    }

    /// Total number of `wgpu::BindGroup` allocations/rebuilds performed by this backend.
    ///
    /// Steady-state dispatches reuse cached bind groups when resident buffer identities are
    /// unchanged, incurring zero per-dispatch `create_bind_group()` calls.
    #[inline]
    #[must_use]
    pub const fn bind_group_rebuilds(&self) -> u64 {
        self.bind_group_rebuilds
    }

    /// Currently selected opt-in BVH2 builder.
    #[inline]
    #[must_use]
    pub const fn bvh_builder(&self) -> BvhBuilderKind {
        self.bvh_builder
    }

    /// Select the BVH2 builder ([`BvhBuilderKind::Default`] or opt-in [`BvhBuilderKind::PlocPlusPlus`]).
    #[inline]
    pub fn set_bvh_builder(&mut self, builder: BvhBuilderKind) {
        self.bvh_builder = builder;
    }

    /// Telemetry from the most recent [`Self::build_blas_bvh2`] call (or `sync_scene` when
    /// [`BvhBuilderKind::PlocPlusPlus`] is active).
    #[inline]
    #[must_use]
    pub const fn last_bvh_build_report(&self) -> Option<BvhBuildReport> {
        self.last_bvh_build_report
    }

    /// Most recently built [`TurboBvhNode`] BLAS stored by [`Self::build_blas_bvh2`].
    #[inline]
    #[must_use]
    pub fn cached_blas_bvh2(&self) -> &[TurboBvhNode] {
        &self.cached_blas_bvh2
    }

    /// Number of times [`GpuHplocPipeline`] was compiled on this backend (`<= 1`).
    #[inline]
    #[must_use]
    pub const fn hploc_pipeline_compiles(&self) -> u32 {
        self.hploc_pipeline_compiles
    }

    /// Build a [`TurboBvhNode`] BLAS using the active [`BvhBuilderKind`].
    ///
    /// When [`BvhBuilderKind::PlocPlusPlus`] is selected on a live GPU device with non-empty
    /// geometry, this lazily compiles [`GpuHplocPipeline`] once (so it stays ready and validated
    /// without submitting an unread throwaway Morton dispatch), builds the PLOC++ BVH2 via
    /// [`build_ploc_bvh2_cpu`], and records SAH delta telemetry vs [`BvhBuilderKind::Default`].
    /// `report.gpu_morton_dispatched` remains `false` because no unread GPU dispatch is issued.
    pub fn build_blas_bvh2(
        &mut self,
        triangles: &[GpuPathTriangle],
    ) -> (Vec<TurboBvhNode>, Vec<GpuPathTriangle>, BvhBuildReport) {
        let (nodes, ordered_tris, report) =
            build_blas_bvh2_with_builder(triangles, self.bvh_builder);

        if self.bvh_builder == BvhBuilderKind::PlocPlusPlus
            && !triangles.is_empty()
            && let Some(device) = self.device.as_ref()
            && self.hploc_pipeline.is_none()
        {
            self.hploc_pipeline = Some(GpuHplocPipeline::new(device));
            self.hploc_pipeline_compiles = self.hploc_pipeline_compiles.saturating_add(1);
        }

        self.last_bvh_build_report = Some(report);
        self.cached_blas_bvh2 = nodes.clone();
        (nodes, ordered_tris, report)
    }

    /// Whether the opt-in SMS caustic pass is enabled on this backend.
    #[inline]
    #[must_use]
    pub const fn sms_caustics_enabled(&self) -> bool {
        self.sms_caustics_enabled
    }

    /// Enable or disable the opt-in SMS caustic pass slot.
    #[inline]
    pub fn set_sms_caustics_enabled(&mut self, enabled: bool) {
        self.sms_caustics_enabled = enabled;
    }

    /// Number of times [`SmsCausticsPipeline`] was compiled on this backend (`<= 1`).
    #[inline]
    #[must_use]
    pub const fn sms_caustics_pipeline_compiles(&self) -> u32 {
        self.sms_caustics_pipeline_compiles
    }

    /// Total number of SMS caustic dispatches executed by this backend.
    #[inline]
    #[must_use]
    pub const fn sms_caustics_dispatches(&self) -> u64 {
        self.sms_caustics_dispatches
    }

    /// Execute the opt-in Specular Manifold Sampling (SMS) caustic pass.
    ///
    /// Lazily compiles [`SmsCausticsPipeline`] once on a live `wgpu::Device` (zero per-frame
    /// recompilation) and dispatches it via [`SmsCausticsPipeline::dispatch_gpu_on_device`];
    /// falls back cleanly to [`solve_sms_caustic_pixels_cpu`] when no GPU device is active.
    pub fn evaluate_sms_caustics(
        &mut self,
        config: &SmsCausticsConfig,
        surfaces: &[RaysHouseSurface],
        seeds: &[SmsSeedRecord],
        lights: &[RaysHouseLight],
        triangles: &[GpuPathTriangle],
        bvh_nodes: &[TurboBvhNode],
    ) -> SmsCausticsOutput {
        if !self.sms_caustics_enabled || surfaces.is_empty() {
            return SmsCausticsOutput {
                pixels: Vec::new(),
                ran_on_gpu: false,
                pipeline_compiles: self.sms_caustics_pipeline_compiles,
                dispatches: self.sms_caustics_dispatches,
            };
        }

        let uniforms =
            config.to_uniforms(surfaces.len(), lights.len(), seeds.len(), bvh_nodes.len());

        if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
            if self.sms_caustics_pipeline.is_none() {
                self.sms_caustics_pipeline = Some(SmsCausticsPipeline::new(device));
                self.sms_caustics_pipeline_compiles =
                    self.sms_caustics_pipeline_compiles.saturating_add(1);
            }
            if let Some(pipeline) = self.sms_caustics_pipeline.as_mut() {
                match pipeline.dispatch_gpu_on_device(
                    device, queue, uniforms, surfaces, seeds, lights, triangles, bvh_nodes,
                ) {
                    Ok(pixels) => {
                        self.sms_caustics_dispatches =
                            self.sms_caustics_dispatches.saturating_add(1);
                        return SmsCausticsOutput {
                            pixels,
                            ran_on_gpu: true,
                            pipeline_compiles: self.sms_caustics_pipeline_compiles,
                            dispatches: self.sms_caustics_dispatches,
                        };
                    }
                    Err(err) => {
                        eprintln!("SMS caustics GPU dispatch failed, falling back to CPU: {err}");
                    }
                }
            }
        }

        let pixels = solve_sms_caustic_pixels_cpu_with_bvh(
            uniforms, surfaces, seeds, lights, triangles, bvh_nodes,
        );
        self.sms_caustics_dispatches = self.sms_caustics_dispatches.saturating_add(1);
        SmsCausticsOutput {
            pixels,
            ran_on_gpu: false,
            pipeline_compiles: self.sms_caustics_pipeline_compiles,
            dispatches: self.sms_caustics_dispatches,
        }
    }

    fn init_pipelines_and_buffers(&mut self) {
        let Some(device) = self.device.as_ref() else {
            return;
        };

        let bgl_entry_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_entry_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_cwbvh8_trace_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, true),
                bgl_entry_storage(8, true),
                bgl_entry_storage(9, true),
                bgl_entry_storage(10, true),
                bgl_entry_storage(11, false),
                bgl_entry_storage(12, true),
                bgl_entry_storage(13, true),
            ],
        });
        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_cwbvh8_trace_pl"),
            bind_group_layouts: &[Some(&trace_bgl)],
            immediate_size: 0,
        });

        let trace_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_TRACE_BATCH_COMPUTE}"
        );
        let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_cwbvh8_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_src.into()),
        });
        self.trace_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_cwbvh8_trace_pipe"),
                layout: Some(&trace_pl),
                module: &trace_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let lit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_cwbvh8_lit_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, true),
                bgl_entry_storage(8, true),
                bgl_entry_storage(9, true),
                bgl_entry_storage(10, false),
                bgl_entry_storage(12, true),
                bgl_entry_storage(13, true),
            ],
        });
        let lit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_cwbvh8_lit_pl"),
            bind_group_layouts: &[Some(&lit_bgl)],
            immediate_size: 0,
        });

        let lit_src = format!(
            "{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_CWBVH8_BINDINGS_AND_TRAVERSAL}\n{WGSL_CWBVH8_DIRECT_LIT_COMPUTE}"
        );
        let lit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_cwbvh8_direct_lit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(lit_src.into()),
        });
        self.direct_lit_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_cwbvh8_direct_lit_pipe"),
                layout: Some(&lit_pl),
                module: &lit_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let make_storage = |label: &'static str, init: &[u8]| {
            ResidentGpuBuffer::new(device, label, init, wgpu::BufferUsages::STORAGE).ok()
        };
        self.uniform_buf = ResidentGpuBuffer::new(
            device,
            "rh_uniforms",
            bytemuck::bytes_of(&BackendSceneUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        )
        .ok();
        self.instance_buf = make_storage("rh_instances", &[0u8; 192]);
        self.material_buf = make_storage("rh_materials", &[0u8; 64]);
        self.light_buf = make_storage("rh_lights", &[0u8; 48]);
        self.node_buf = make_storage("rh_cwbvh_nodes", &[0u8; 80]);
        self.tri_buf = make_storage("rh_tris", &[0u8; 144]);
        self.omm_buf = make_storage("rh_omm", &[0xFFu8; 8]);
        self.tet_buf = make_storage("rh_tets", &[0u8; 64]);
        self.splat_buf = make_storage("rh_splats", &[0u8; 48]);
        self.prism_buf = make_storage("rh_prisms", &[0u8; 64]);
        self.relight_splat_buf = make_storage("rh_relight_splats", &[0u8; 48]);
        self.relight_splat_bvh_buf = make_storage("rh_relight_splat_bvh8", &[0u8; 80]);
        self.ray_buf = make_storage("rh_ray_batch", &[0u8; 48]);
        self.hit_buf = ResidentGpuBuffer::new(
            device,
            "rh_hit_batch",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.hdr_buf = ResidentGpuBuffer::new(
            device,
            "rh_hdr_out",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.readback_buf = ResidentGpuBuffer::new(
            device,
            "rh_readback",
            &[0u8; 64],
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
        .ok();
    }

    /// Total resident GPU storage capacity in bytes currently held by this backend.
    #[must_use]
    pub fn resident_storage_bytes(&self) -> u64 {
        [
            &self.instance_buf,
            &self.material_buf,
            &self.light_buf,
            &self.node_buf,
            &self.tri_buf,
            &self.omm_buf,
            &self.tet_buf,
            &self.splat_buf,
            &self.prism_buf,
            &self.relight_splat_buf,
            &self.relight_splat_bvh_buf,
            &self.ray_buf,
            &self.hit_buf,
            &self.hdr_buf,
        ]
        .iter()
        .filter_map(|b| b.as_ref().map(|buf| buf.capacity_bytes))
        .sum()
    }

    /// Build a resident 8-wide `Cwbvh8` BVH8 over live [`RelightableCausalSplat48`] ellipsoids
    /// and upload both reordered splats and 80-byte [`Cwbvh8Node`]s into GPU VRAM.
    pub fn sync_relightable_causal_splats(
        &mut self,
        splats: &[RelightableCausalSplat48],
    ) -> Result<BackendSyncStats, RayBackendError> {
        let (bvh_nodes, reordered_splats) = build_relightable_splat_cwbvh8(splats);
        self.relight_splat_count = reordered_splats.len() as u32;
        self.relight_splat_bvh_node_count = bvh_nodes.len() as u32;

        let mut bytes_uploaded = 0u64;
        if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
            let dummy_s = [RelightableCausalSplat48::default()];
            let s_data = if reordered_splats.is_empty() {
                &dummy_s[..]
            } else {
                &reordered_splats[..]
            };
            if let Some(buf) = self.relight_splat_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(s_data))?.1;
            }
            let dummy_n = [Cwbvh8Node::default()];
            let n_data = if bvh_nodes.is_empty() {
                &dummy_n[..]
            } else {
                &bvh_nodes[..]
            };
            if let Some(buf) = self.relight_splat_bvh_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(n_data))?.1;
            }
        }
        Ok(BackendSyncStats {
            backend_used: RayBackendKind::ComputeCwbvh8,
            blas_rebuilt: true,
            tlas_updated: true,
            blas_count: self.cached_snapshot.mesh_slices.len() as u32
                + u32::from(!splats.is_empty()),
            instance_count: self.cached_snapshot.instances.len() as u32,
            bytes_uploaded,
        })
    }

    /// Pack live advected [`CausalGaussianSplat`]s on GPU via [`CausalSplatBvhBridge`]
    /// (`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`) and sync their [`RelightableCausalSplat48`] BVH8
    /// leaves directly into this [`Cwbvh8ComputeBackend`].
    pub fn sync_causal_splats_with_bridge(
        &mut self,
        bridge: &mut CausalSplatBvhBridge,
        splats: &[CausalGaussianSplat],
        pack_u: &CausalSplatBvhPackUniforms,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let packed =
            if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
                bridge
                    .pack_slice(device, queue, splats, pack_u)
                    .map_err(|e| RayBackendError::ReadbackFailed(format!("{e}")))?
            } else {
                pack_causal_splats_to_bvh_leaves_cpu(splats, pack_u)
            };
        self.sync_relightable_causal_splats(&packed.relightable_splats)
    }

    /// Pack a live GPU-resident `CausalGaussianSplat` buffer via [`CausalSplatBvhBridge`]
    /// (`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`) and sync its [`RelightableCausalSplat48`] BVH8 leaves.
    pub fn sync_causal_splat_buffer_with_bridge(
        &mut self,
        bridge: &mut CausalSplatBvhBridge,
        live_splat_buf: &wgpu::Buffer,
        pack_u: &CausalSplatBvhPackUniforms,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) else {
            return Ok(BackendSyncStats::default());
        };
        let packed = bridge
            .pack_from_gpu_buffer(device, queue, live_splat_buf, pack_u)
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e}")))?;
        self.sync_relightable_causal_splats(&packed.relightable_splats)
    }

    /// Steady-state GPU dispatch with **zero forced CPU readbacks**.
    pub fn dispatch_direct_lit_resident(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<RayBackendTelemetry, RayBackendError> {
        let t0 = Instant::now();
        if config.width == 0 || config.height == 0 {
            return Err(RayBackendError::InvalidDimensions([
                config.width,
                config.height,
            ]));
        }
        let Some(device) = self.device.as_ref() else {
            return Ok(RayBackendTelemetry {
                backend_used: RayBackendKind::ComputeCwbvh8,
                hardware_gpu: false,
                ray_query_supported: false,
                fallback_reason: Some("No hardware wgpu::Device available".to_string()),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                ..Default::default()
            });
        };
        let Some(queue) = self.queue.as_ref() else {
            return Ok(RayBackendTelemetry::default());
        };
        let Some(pipe) = self.direct_lit_pipeline.as_ref() else {
            return Ok(RayBackendTelemetry::default());
        };

        let pixel_bytes = (config.width as u64) * (config.height as u64) * 16;
        if let Some(hdr_buf) = self.hdr_buf.as_mut() {
            hdr_buf.ensure_capacity(device, pixel_bytes)?;
        }

        let mut uniforms = build_scene_uniforms(config, &self.cached_snapshot);
        uniforms.counts2 = [
            self.relight_splat_count,
            self.relight_splat_bvh_node_count,
            self.max_reflection_bounces,
            0,
        ];
        if let Some(ubuf) = self.uniform_buf.as_mut() {
            ubuf.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
        }

        let bg_key = [
            self.uniform_buf.as_ref().unwrap().buffer_id,
            self.instance_buf.as_ref().unwrap().buffer_id,
            self.material_buf.as_ref().unwrap().buffer_id,
            self.light_buf.as_ref().unwrap().buffer_id,
            self.node_buf.as_ref().unwrap().buffer_id,
            self.tri_buf.as_ref().unwrap().buffer_id,
            self.omm_buf.as_ref().unwrap().buffer_id,
            self.tet_buf.as_ref().unwrap().buffer_id,
            self.splat_buf.as_ref().unwrap().buffer_id,
            self.prism_buf.as_ref().unwrap().buffer_id,
            self.hdr_buf.as_ref().unwrap().buffer_id,
            self.relight_splat_buf.as_ref().unwrap().buffer_id,
            self.relight_splat_bvh_buf.as_ref().unwrap().buffer_id,
        ];
        let needs_rebuild = !matches!(self.cached_lit_bg.as_ref(), Some((k, _)) if *k == bg_key);
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rh_cwbvh8_lit_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self
                            .uniform_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self
                            .instance_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self
                            .material_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.light_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.node_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.tri_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.omm_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.tet_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.splat_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.prism_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: self.hdr_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: self
                            .relight_splat_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: self
                            .relight_splat_bvh_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                ],
            });
            self.cached_lit_bg = Some((bg_key, bg));
            self.bind_group_rebuilds += 1;
        }
        let bg = &self.cached_lit_bg.as_ref().unwrap().1;

        let (wx, wy) = compute_image_dispatch_dims(config.width, config.height);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_cwbvh8_lit_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_cwbvh8_lit_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(encoder.finish()));

        Ok(RayBackendTelemetry {
            backend_used: RayBackendKind::ComputeCwbvh8,
            hardware_gpu: true,
            ray_query_supported: false,
            fallback_reason: None,
            blas_builds: u32::from(self.last_sync_stats.blas_rebuilt),
            tlas_updates: u32::from(self.last_sync_stats.tlas_updated),
            dispatch_workgroups: [wx, wy, 1],
            resident_storage_bytes: self.resident_storage_bytes(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn readback_buffer_vec<T: Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        readback: &mut ResidentGpuBuffer,
        count: usize,
    ) -> Result<Vec<T>, RayBackendError> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        readback.ensure_capacity(device, byte_len)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_readback_enc"),
        });
        enc.copy_buffer_to_buffer(src, 0, &readback.buffer, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let slice = readback.buffer.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RayBackendError::ReadbackFailed(e.to_string()))?
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RayBackendError::ReadbackFailed(format!("{e:?}")))?;
        let out: Vec<T> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.buffer.unmap();
        Ok(out)
    }
}

/// Number of staging slots in [`AsyncReadbackRing3`].
pub const ASYNC_READBACK_RING_SLOTS: usize = 3;

const ASYNC_MAP_PENDING: u8 = 0;
const ASYNC_MAP_OK: u8 = 1;
const ASYNC_MAP_ERR: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncReadbackSlotState {
    Idle,
    CopySubmitted,
    MapPending,
    Ready,
}

#[derive(Debug)]
struct AsyncReadbackSlot {
    buffer: Option<wgpu::Buffer>,
    capacity_bytes: u64,
    pending_bytes: u64,
    frame_tag: u64,
    state: AsyncReadbackSlotState,
    map_status: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

impl Default for AsyncReadbackSlot {
    fn default() -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
            pending_bytes: 0,
            frame_tag: 0,
            state: AsyncReadbackSlotState::Idle,
            map_status: std::sync::Arc::new(std::sync::atomic::AtomicU8::new(ASYNC_MAP_PENDING)),
        }
    }
}

/// Triple-buffered non-blocking `MAP_READ` ring for steady-state GPU->CPU telemetry readbacks.
///
/// Uses [`wgpu::PollType::Poll`] exclusively in [`Self::try_poll_latest`] and never calls
/// `wait_indefinitely()`. Synchronous one-shot verification tests should continue using
/// `Cwbvh8ComputeBackend::readback_buffer_vec`.
#[derive(Debug)]
pub struct AsyncReadbackRing3 {
    slots: [AsyncReadbackSlot; ASYNC_READBACK_RING_SLOTS],
    write_cursor: usize,
    total_enqueued: u64,
    total_completed: u64,
    total_skipped_busy: u64,
}

impl Default for AsyncReadbackRing3 {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncReadbackRing3 {
    /// Construct an empty triple-buffered non-blocking readback ring.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| AsyncReadbackSlot::default()),
            write_cursor: 0,
            total_enqueued: 0,
            total_completed: 0,
            total_skipped_busy: 0,
        }
    }

    /// Current ring write cursor (`0..3`).
    #[inline]
    #[must_use]
    pub const fn write_cursor(&self) -> usize {
        self.write_cursor
    }

    /// Number of slots currently in flight (`CopySubmitted`, `MapPending`, or `Ready`).
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state != AsyncReadbackSlotState::Idle)
            .count()
    }

    /// Total enqueued copy operations across the lifetime of the ring.
    #[inline]
    #[must_use]
    pub const fn total_enqueued(&self) -> u64 {
        self.total_enqueued
    }

    /// Total completed readbacks drained via [`Self::try_poll_latest`].
    #[inline]
    #[must_use]
    pub const fn total_completed(&self) -> u64 {
        self.total_completed
    }

    /// Total enqueue attempts skipped because all 3 ring slots were still busy.
    #[inline]
    #[must_use]
    pub const fn total_skipped_busy(&self) -> u64 {
        self.total_skipped_busy
    }

    /// Enqueue a `copy_buffer_to_buffer` into the current ring slot if idle.
    ///
    /// Returns `Ok(Some(slot_idx))` when encoded, or `Ok(None)` without blocking if the
    /// slot is still busy or `byte_len == 0`.
    pub fn enqueue_copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        byte_len: u64,
        frame_tag: u64,
    ) -> Result<Option<usize>, RayBackendError> {
        if byte_len == 0 {
            return Ok(None);
        }
        if byte_len > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RayBackendError::StorageLimitExceeded {
                requested_bytes: byte_len,
                limit_bytes: MAX_SAFE_STORAGE_BINDING_BYTES,
            });
        }
        let idx = self.write_cursor;
        let slot = &mut self.slots[idx];
        if slot.state != AsyncReadbackSlotState::Idle {
            self.total_skipped_busy += 1;
            return Ok(None);
        }
        let needed_cap = byte_len.max(256).next_power_of_two();
        if slot.buffer.is_none() || slot.capacity_bytes < needed_cap {
            let cap = needed_cap.min(MAX_SAFE_STORAGE_BINDING_BYTES);
            slot.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rh_async_readback_ring3"),
                size: cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.capacity_bytes = cap;
        }
        if let Some(buf) = &slot.buffer {
            encoder.copy_buffer_to_buffer(src, 0, buf, 0, byte_len);
        }
        slot.pending_bytes = byte_len;
        slot.frame_tag = frame_tag;
        slot.state = AsyncReadbackSlotState::CopySubmitted;
        slot.map_status
            .store(ASYNC_MAP_PENDING, std::sync::atomic::Ordering::Release);
        self.write_cursor = (self.write_cursor + 1) % ASYNC_READBACK_RING_SLOTS;
        self.total_enqueued += 1;
        Ok(Some(idx))
    }

    /// Initiate non-blocking `map_async(MapMode::Read)` on any slots whose command buffer
    /// has just been submitted via `queue.submit(...)`.
    pub fn begin_map_submitted(&mut self) {
        for slot in &mut self.slots {
            if slot.state != AsyncReadbackSlotState::CopySubmitted {
                continue;
            }
            let Some(buf) = &slot.buffer else {
                slot.state = AsyncReadbackSlotState::Idle;
                continue;
            };
            slot.map_status
                .store(ASYNC_MAP_PENDING, std::sync::atomic::Ordering::Release);
            let status = std::sync::Arc::clone(&slot.map_status);
            buf.slice(..slot.pending_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let code = if res.is_ok() {
                        ASYNC_MAP_OK
                    } else {
                        ASYNC_MAP_ERR
                    };
                    status.store(code, std::sync::atomic::Ordering::Release);
                });
            slot.state = AsyncReadbackSlotState::MapPending;
        }
    }

    /// Non-blocking poll using `wgpu::PollType::Poll`.
    ///
    /// Drains all completed slots (returning only the newest `frame_tag` payload so
    /// telemetry stays fresh) and recycles them back to `Idle`.
    pub fn try_poll_latest(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<(u64, Vec<u8>)>, RayBackendError> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut first_err: Option<RayBackendError> = None;
        let mut newest_idx: Option<usize> = None;
        let mut newest_tag: u64 = 0;

        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.state == AsyncReadbackSlotState::MapPending {
                match slot.map_status.load(std::sync::atomic::Ordering::Acquire) {
                    ASYNC_MAP_OK => {
                        slot.state = AsyncReadbackSlotState::Ready;
                    }
                    ASYNC_MAP_ERR => {
                        slot.state = AsyncReadbackSlotState::Idle;
                        slot.pending_bytes = 0;
                        slot.map_status
                            .store(ASYNC_MAP_PENDING, std::sync::atomic::Ordering::Release);
                        if first_err.is_none() {
                            first_err = Some(RayBackendError::ReadbackFailed(format!(
                                "AsyncReadbackRing3 slot {idx} map_async failed"
                            )));
                        }
                    }
                    _ => {}
                }
            }
            if slot.state == AsyncReadbackSlotState::Ready
                && (newest_idx.is_none() || slot.frame_tag >= newest_tag)
            {
                newest_idx = Some(idx);
                newest_tag = slot.frame_tag;
            }
        }

        let mut latest_payload: Option<(u64, Vec<u8>)> = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.state != AsyncReadbackSlotState::Ready {
                continue;
            }
            if let Some(buf) = &slot.buffer {
                if newest_idx == Some(idx) {
                    let slice = buf.slice(..slot.pending_bytes);
                    match slice.get_mapped_range() {
                        Ok(mapped) => {
                            latest_payload = Some((slot.frame_tag, mapped.to_vec()));
                            drop(mapped);
                        }
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(RayBackendError::ReadbackFailed(format!("{e:?}")));
                            }
                        }
                    }
                }
                buf.unmap();
            }
            slot.state = AsyncReadbackSlotState::Idle;
            slot.pending_bytes = 0;
            slot.map_status
                .store(ASYNC_MAP_PENDING, std::sync::atomic::Ordering::Release);
            self.total_completed += 1;
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(latest_payload)
    }

    /// Record a slot transition for pure CPU state-machine testing (no GPU required).
    #[cfg(test)]
    fn test_enqueue_slot(&mut self, frame_tag: u64) -> Option<usize> {
        let idx = self.write_cursor;
        let slot = &mut self.slots[idx];
        if slot.state != AsyncReadbackSlotState::Idle {
            self.total_skipped_busy += 1;
            return None;
        }
        slot.frame_tag = frame_tag;
        slot.state = AsyncReadbackSlotState::MapPending;
        self.write_cursor = (self.write_cursor + 1) % ASYNC_READBACK_RING_SLOTS;
        self.total_enqueued += 1;
        Some(idx)
    }

    /// Mark a slot as completed and drain the newest ready `frame_tag` without a GPU device.
    #[cfg(test)]
    fn test_complete_and_poll(&mut self, complete_slot: Option<usize>) -> Option<u64> {
        if let Some(idx) = complete_slot {
            self.slots[idx].state = AsyncReadbackSlotState::Ready;
        }
        let mut newest: Option<u64> = None;
        for slot in &mut self.slots {
            if slot.state == AsyncReadbackSlotState::Ready {
                newest = Some(newest.map_or(slot.frame_tag, |cur| cur.max(slot.frame_tag)));
                slot.state = AsyncReadbackSlotState::Idle;
                self.total_completed += 1;
            }
        }
        newest
    }
}

impl RayBackend for Cwbvh8ComputeBackend {
    fn kind(&self) -> RayBackendKind {
        RayBackendKind::ComputeCwbvh8
    }

    fn is_hardware_accelerated(&self) -> bool {
        self.device.is_some() && self.direct_lit_pipeline.is_some()
    }

    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let new_versions = scene.versions();
        if new_versions == self.last_synced_versions
            && self.cached_snapshot.versions == new_versions
        {
            self.last_blas_rebuilt_count = 0;
            self.last_blas_reused_count = self.cached_mesh_hashes.len() as u32;
            let stats = BackendSyncStats {
                backend_used: RayBackendKind::ComputeCwbvh8,
                blas_rebuilt: false,
                tlas_updated: false,
                blas_count: self.cached_snapshot.mesh_slices.len() as u32,
                instance_count: self.cached_snapshot.instances.len() as u32,
                bytes_uploaded: 0,
            };
            self.last_sync_stats = stats;
            return Ok(stats);
        }

        let struct_changed = new_versions.needs_structure_rebuild(self.last_synced_versions)
            || self.last_synced_versions == SceneDirtyState::default();
        let xf_changed = new_versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = new_versions.needs_material_update(self.last_synced_versions);
        let light_changed = new_versions.needs_light_rebuild(self.last_synced_versions);

        let snap = scene.compile_snapshot();
        let mut bytes_uploaded = 0u64;

        let mut blas_rebuilt_count = 0u32;
        let mut blas_reused_count = 0u32;
        if struct_changed {
            let mut next_hashes = HashSet::with_capacity(snap.mesh_slices.len());
            for slice in &snap.mesh_slices {
                if slice.raw_tri_count == 0 {
                    continue;
                }
                let geom_hash = if slice.geometry_hash != 0 {
                    slice.geometry_hash
                } else {
                    let start = slice.raw_tri_offset as usize;
                    let count = slice.raw_tri_count as usize;
                    let positions: Vec<[f32; 3]> = snap.raw_tris[start..start + count]
                        .iter()
                        .flat_map(|tri| {
                            [
                                [tri.p0[0], tri.p0[1], tri.p0[2]],
                                [tri.p1[0], tri.p1[1], tri.p1[2]],
                                [tri.p2[0], tri.p2[1], tri.p2[2]],
                            ]
                        })
                        .collect();
                    let indices: Vec<u32> = (0..positions.len() as u32).collect();
                    compute_mesh_geometry_hash(&positions, &indices)
                };
                if next_hashes.contains(&geom_hash) || self.cached_mesh_hashes.contains(&geom_hash)
                {
                    blas_reused_count = blas_reused_count.saturating_add(1);
                } else {
                    blas_rebuilt_count = blas_rebuilt_count.saturating_add(1);
                }
                next_hashes.insert(geom_hash);
            }
            self.cached_mesh_hashes = next_hashes;
            self.dual_rate_tlas.mark_instance_dirty(0, true);
        } else {
            blas_reused_count = self.cached_mesh_hashes.len() as u32;
            if xf_changed {
                for (idx, inst) in snap.instances.iter().enumerate() {
                    if inst.local_to_world != inst.prev_local_to_world {
                        self.dual_rate_tlas.mark_instance_dirty(idx as u32, false);
                    }
                }
            }
        }
        self.last_blas_rebuilt_count = blas_rebuilt_count;
        self.last_blas_reused_count = blas_reused_count;
        let mut tlas_patched_slots = 0u32;
        if struct_changed || self.dual_rate_tlas.static_dirty {
            tlas_patched_slots = snap.instances.len() as u32;
        } else if xf_changed {
            for (idx, inst) in snap.instances.iter().enumerate() {
                let moved = inst.local_to_world != inst.prev_local_to_world
                    || self
                        .cached_snapshot
                        .instances
                        .get(idx)
                        .is_some_and(|prev| prev.local_to_world != inst.local_to_world);
                if moved {
                    self.dual_rate_tlas.mark_instance_dirty(idx as u32, false);
                }
            }
            tlas_patched_slots = self.dual_rate_tlas.dirty_dynamic_slots.len() as u32;
        }
        self.last_tlas_patched_slots = tlas_patched_slots;
        if self.dual_rate_tlas.needs_tlas_update() {
            self.dual_rate_tlas.clear_frame_dirty();
        }

        if let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) {
            if struct_changed || xf_changed {
                let dummy = [GpuInstanceRecord::default()];
                let data = if snap.instances.is_empty() {
                    &dummy[..]
                } else {
                    &snap.instances[..]
                };
                if let Some(buf) = self.instance_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
                let dummy_tet = [TetRestPoseTransform::default()];
                let tet_data = if snap.tet_rest_transforms.is_empty() {
                    &dummy_tet[..]
                } else {
                    &snap.tet_rest_transforms[..]
                };
                if let Some(buf) = self.tet_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(tet_data))?.1;
                }
            }
            if struct_changed || mat_changed {
                let dummy = [GpuMaterialDesc::default()];
                let data = if snap.materials.is_empty() {
                    &dummy[..]
                } else {
                    &snap.materials[..]
                };
                if let Some(buf) = self.material_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
            }
            if struct_changed || light_changed {
                let dummy = [RaysHouseLight::default()];
                let data = if snap.lights.is_empty() {
                    &dummy[..]
                } else {
                    &snap.lights[..]
                };
                if let Some(buf) = self.light_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
                }
            }
            if struct_changed {
                let dummy_n = [Cwbvh8Node::default()];
                let n_data = if snap.cwbvh_nodes.is_empty() {
                    &dummy_n[..]
                } else {
                    &snap.cwbvh_nodes[..]
                };
                if let Some(buf) = self.node_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(n_data))?.1;
                }
                let dummy_t = [GpuPathTriangle::default()];
                let t_data = if snap.cwbvh_tris.is_empty() {
                    &dummy_t[..]
                } else {
                    &snap.cwbvh_tris[..]
                };
                if let Some(buf) = self.tri_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(t_data))?.1;
                }
                let dummy_o = [SoftwareOmm64::all_opaque()];
                let o_data = if snap.cwbvh_omm_masks.is_empty() {
                    &dummy_o[..]
                } else {
                    &snap.cwbvh_omm_masks[..]
                };
                if let Some(buf) = self.omm_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(o_data))?.1;
                }
                let dummy_s = [CanopyGaussianSplat48::default()];
                let s_data = if snap.gaussian_splats.is_empty() {
                    &dummy_s[..]
                } else {
                    &snap.gaussian_splats[..]
                };
                if let Some(buf) = self.splat_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(s_data))?.1;
                }
                let dummy_p = [crate::gen2_moonshots::HoloPrismFace64::default()];
                let p_data = if snap.holo_prisms.is_empty() {
                    &dummy_p[..]
                } else {
                    &snap.holo_prisms[..]
                };
                if let Some(buf) = self.prism_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(p_data))?.1;
                }
            }
        }

        let stats = BackendSyncStats {
            backend_used: RayBackendKind::ComputeCwbvh8,
            blas_rebuilt: blas_rebuilt_count > 0,
            tlas_updated: struct_changed || xf_changed,
            blas_count: snap.mesh_slices.len() as u32,
            instance_count: snap.instances.len() as u32,
            bytes_uploaded,
        };
        self.cached_snapshot = snap;
        self.last_synced_versions = new_versions;
        self.last_sync_stats = stats;
        Ok(stats)
    }

    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError> {
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(device), Some(queue), Some(pipe)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.trace_pipeline.as_ref(),
        ) else {
            return Ok(rays
                .iter()
                .map(|r| trace_snapshot_cpu(&self.cached_snapshot, r))
                .collect());
        };

        let mut all_hits = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(MAX_RAYS_PER_BATCH) {
            let ray_bytes = bytemuck::cast_slice(chunk);
            if let Some(rb) = self.ray_buf.as_mut() {
                rb.upload(device, queue, ray_bytes)?;
            }
            let hit_bytes = (chunk.len() * std::mem::size_of::<RayHitResult>()) as u64;
            if let Some(hb) = self.hit_buf.as_mut() {
                hb.ensure_capacity(device, hit_bytes)?;
            }

            let mut uniforms =
                build_scene_uniforms(&DirectLightingConfig::default(), &self.cached_snapshot);
            uniforms.counts0[0] = chunk.len() as u32;
            uniforms.counts0[1] = 1;
            uniforms.counts2 = [
                self.relight_splat_count,
                self.relight_splat_bvh_node_count,
                self.max_reflection_bounces,
                0,
            ];
            if let Some(ub) = self.uniform_buf.as_mut() {
                ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
            }

            let bg_key = [
                self.uniform_buf.as_ref().unwrap().buffer_id,
                self.instance_buf.as_ref().unwrap().buffer_id,
                self.material_buf.as_ref().unwrap().buffer_id,
                self.light_buf.as_ref().unwrap().buffer_id,
                self.node_buf.as_ref().unwrap().buffer_id,
                self.tri_buf.as_ref().unwrap().buffer_id,
                self.omm_buf.as_ref().unwrap().buffer_id,
                self.tet_buf.as_ref().unwrap().buffer_id,
                self.splat_buf.as_ref().unwrap().buffer_id,
                self.prism_buf.as_ref().unwrap().buffer_id,
                self.ray_buf.as_ref().unwrap().buffer_id,
                self.hit_buf.as_ref().unwrap().buffer_id,
                self.relight_splat_buf.as_ref().unwrap().buffer_id,
                self.relight_splat_bvh_buf.as_ref().unwrap().buffer_id,
            ];
            let needs_rebuild =
                !matches!(self.cached_trace_bg.as_ref(), Some((k, _)) if *k == bg_key);
            if needs_rebuild {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_cwbvh8_trace_bg"),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self
                                .uniform_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self
                                .instance_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self
                                .material_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.light_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.node_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.tri_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.omm_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.tet_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: self.splat_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: self.prism_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: self.ray_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: self.hit_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: self
                                .relight_splat_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: self
                                .relight_splat_bvh_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                    ],
                });
                self.cached_trace_bg = Some((bg_key, bg));
                self.bind_group_rebuilds += 1;
            }
            let bg = &self.cached_trace_bg.as_ref().unwrap().1;

            let (wx, wy) = compute_2d_dispatch_dims(chunk.len() as u32, 64);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_cwbvh8_trace_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_cwbvh8_trace_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));

            let hits = Self::readback_buffer_vec::<RayHitResult>(
                device,
                queue,
                &self.hit_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                chunk.len(),
            )?;
            all_hits.extend(hits);
        }
        Ok(all_hits)
    }

    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        let mut telemetry = self.dispatch_direct_lit_resident(config)?;
        let pixel_count = (config.width as usize) * (config.height as usize);
        let linear_hdr_rgba32f = if let (Some(device), Some(queue), Some(hdr), Some(rb)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.hdr_buf.as_ref(),
            self.readback_buf.as_mut(),
        ) {
            Self::readback_buffer_vec::<[f32; 4]>(device, queue, &hdr.buffer, rb, pixel_count)?
        } else {
            telemetry.hardware_gpu = false;
            render_direct_lit_cpu(&self.cached_snapshot, config)
        };
        Ok(BackendRenderOutput {
            width: config.width,
            height: config.height,
            linear_hdr_rgba32f,
            telemetry,
        })
    }
}

// ============================================================================
// Backend 2: WgpuRayQueryBackend (`EXPERIMENTAL_RAY_QUERY` + Clean Fallback)
// ============================================================================

const WGSL_RAY_QUERY_COMMON: &str = r#"
enable wgpu_ray_query;
"#;

const WGSL_RAY_QUERY_BINDINGS_AND_FUNCS: &str = r#"
struct RayQueryInstanceMeta {
    raw_tri_offset: u32,
    raw_tri_count: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
    tet_offset: u32,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterialDesc>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstanceRecord>;

struct HwTraceHit {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    world_n: vec3<f32>,
    leaf_kind: u32,
};

fn rq_trace_closest(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HwTraceHit {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let committed = rayQueryGetCommittedIntersection(&rq);
    if (committed.kind == 0u) {
        return HwTraceHit(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
    }
    let inst_slot = committed.instance_custom_data;
    let imeta = inst_meta[inst_slot];
    let tri_idx = imeta.raw_tri_offset + committed.primitive_index;
    let tri = raw_tris[tri_idx];
    let bu = committed.barycentrics.x;
    let bv = committed.barycentrics.y;
    let bw = 1.0 - bu - bv;
    let local_n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
    let inst = instances[inst_slot];
    let world_n = xf_normal_inv_transpose(inst.world_to_local, local_n);
    return HwTraceHit(
        committed.t,
        inst_slot,
        committed.primitive_index,
        bu,
        bv,
        world_n,
        imeta.leaf_kind,
    );
}

fn rq_trace_shadow(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let committed = rayQueryGetCommittedIntersection(&rq);
    return committed.kind != 0u;
}
"#;

const WGSL_RAY_QUERY_TRACE_BATCH_COMPUTE: &str = r#"
@group(0) @binding(8) var<storage, read> ray_batch: array<RayQueryDesc>;
@group(0) @binding(9) var<storage, read_write> hit_batch: array<RayHitResult>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    let total = u.counts0.x;
    if (idx >= total) {
        return;
    }
    let ray = ray_batch[idx];
    let h = rq_trace_closest(ray.origin_tmin.xyz, ray.dir_tmax.xyz, ray.origin_tmin.w, ray.dir_tmax.w);
    if (h.t < 0.0) {
        hit_batch[idx] = RayHitResult(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        return;
    }
    let imeta = inst_meta[h.inst_slot];
    let mat = materials[imeta.material_slot];
    let world_p = ray.origin_tmin.xyz + ray.dir_tmax.xyz * h.t;
    hit_batch[idx] = RayHitResult(
        vec4<f32>(world_p, h.t),
        vec4<f32>(h.world_n, bitcast<f32>(h.inst_slot)),
        vec4<f32>(h.bary_u, h.bary_v, bitcast<f32>(h.prim_idx), bitcast<f32>(h.leaf_kind)),
        vec4<f32>(mat.albedo_opacity.rgb, mat.pbr_params.x),
    );
}
"#;

const WGSL_RAY_QUERY_DIRECT_LIT_COMPUTE: &str = r#"
@group(0) @binding(8) var<storage, read_write> hdr_out: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts0.x;
    let h = u.counts0.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px_idx = gid.y * w + gid.x;
    let ro = u.cam_pos_bias.xyz;
    let rd = generate_primary_ray(gid.x, gid.y, w, h);
    let bias = max(u.cam_pos_bias.w, 1e-4);

    let hit = rq_trace_closest(ro, rd, 1e-4, 1e6);
    if (hit.t < 0.0) {
        hdr_out[px_idx] = vec4<f32>(u.ambient_pad.rgb, 1.0);
        return;
    }

    let imeta = inst_meta[hit.inst_slot];
    let mat = materials[imeta.material_slot];
    let world_p = ro + rd * hit.t;
    var world_n = hit.world_n;
    if (dot(world_n, -rd) < 0.0) {
        world_n = -world_n;
    }

    var accum = mat.emissive_power.rgb + mat.albedo_opacity.rgb * u.ambient_pad.rgb;
    let light_count = u.counts0.w;
    let view_dir = -rd;

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = lights[li];
        let kind = u32(round(light.dir_kind.w));
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var l_dist = 1000.0;
        var rad = light.color_power.rgb;

        if (kind == 1u) {
            l_dir = normalize(-light.dir_kind.xyz);
            l_dist = 1e5;
        } else {
            let to_l = light.pos_radius.xyz - world_p;
            let d2 = max(dot(to_l, to_l), 1e-4);
            l_dist = sqrt(d2);
            l_dir = to_l / l_dist;
            if (kind == 3u) {
                let emit_n = normalize(light.dir_kind.xyz);
                let cos_emit = max(dot(emit_n, -l_dir), 0.0);
                let area_est = max(light.color_power.w / max(PI * (0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z), 1e-5), 1e-4);
                rad = rad * ((cos_emit * area_est) / d2);
            } else {
                rad = rad / d2;
            }
        }

        let ndotl = dot(world_n, l_dir);
        if (ndotl > 0.0) {
            let shadow_ro = world_p + world_n * bias;
            let shadow_tmax = max(l_dist - bias * 2.0, bias);
            if (!rq_trace_shadow(shadow_ro, l_dir, bias, shadow_tmax)) {
                let brdf = eval_ggx_brdf(
                    world_n,
                    view_dir,
                    l_dir,
                    mat.albedo_opacity.rgb,
                    mat.pbr_params.x,
                    mat.pbr_params.y,
                );
                accum = accum + brdf * rad;
            }
        }
    }

    hdr_out[px_idx] = vec4<f32>(accum, 1.0);
}
"#;

struct HardwareBlasEntry {
    blas: wgpu::Blas,
    _vertex_buf: wgpu::Buffer,
    _vertex_count: u32,
}

/// Hardware ray-query backend (`wgpu::Features::EXPERIMENTAL_RAY_QUERY`).
///
/// Probes `WgpuRenderDevice::adapter()` for `EXPERIMENTAL_RAY_QUERY`. When supported
/// (Metal RT / DX12 / Vulkan), builds hardware BLAS/TLAS acceleration structures via
/// `device.create_blas` / `device.create_tlas` and executes `enable wgpu_ray_query;` WGSL
/// shaders. When unavailable, delegates cleanly to [`Cwbvh8ComputeBackend`] with
/// explicit `fallback_reason` telemetry.
pub struct WgpuRayQueryBackend {
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    ray_query_supported: bool,
    fallback_reason: Option<String>,
    fallback_compute: Cwbvh8ComputeBackend,
    trace_pipeline: Option<wgpu::ComputePipeline>,
    direct_lit_pipeline: Option<wgpu::ComputePipeline>,
    /// Content-addressed BLAS cache keyed by mesh `geometry_hash`.
    blas_cache: HashMap<u64, HardwareBlasEntry>,
    /// Per-`mesh_slot` lookup into `blas_cache` (`None` for empty/non-triangle meshes).
    mesh_blas_hashes: Vec<Option<u64>>,
    last_blas_rebuilt_count: u32,
    last_blas_reused_count: u32,
    last_tlas_patched_slots: u32,
    dual_rate_tlas: DualRateTlasState,
    tlas: Option<wgpu::Tlas>,
    tlas_capacity: u32,
    tlas_generation: u64,
    last_synced_versions: SceneDirtyState,
    cached_snapshot: GpuSceneSnapshot,
    uniform_buf: Option<ResidentGpuBuffer>,
    inst_meta_buf: Option<ResidentGpuBuffer>,
    instance_buf: Option<ResidentGpuBuffer>,
    material_buf: Option<ResidentGpuBuffer>,
    light_buf: Option<ResidentGpuBuffer>,
    raw_tri_buf: Option<ResidentGpuBuffer>,
    raw_omm_buf: Option<ResidentGpuBuffer>,
    ray_buf: Option<ResidentGpuBuffer>,
    hit_buf: Option<ResidentGpuBuffer>,
    hdr_buf: Option<ResidentGpuBuffer>,
    readback_buf: Option<ResidentGpuBuffer>,
    last_sync_stats: BackendSyncStats,
    cached_trace_bg: Option<([u64; 10], wgpu::BindGroup)>,
    cached_lit_bg: Option<([u64; 9], wgpu::BindGroup)>,
    bind_group_rebuilds: u64,
}

impl std::fmt::Debug for WgpuRayQueryBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuRayQueryBackend")
            .field("ray_query_supported", &self.ray_query_supported)
            .field("fallback_reason", &self.fallback_reason)
            .field("blas_count", &self.blas_cache.len())
            .field("last_blas_rebuilt_count", &self.last_blas_rebuilt_count)
            .field("last_blas_reused_count", &self.last_blas_reused_count)
            .field("tlas_capacity", &self.tlas_capacity)
            .finish()
    }
}

impl WgpuRayQueryBackend {
    /// Probe [`WgpuRenderDevice`] for `EXPERIMENTAL_RAY_QUERY` and initialize hardware RT
    /// pipelines or clean compute fallback.
    #[must_use]
    pub fn new(render_device: &WgpuRenderDevice) -> Self {
        let fallback_compute = Cwbvh8ComputeBackend::new(render_device);
        let mut device_opt = None;
        let mut queue_opt = None;
        let mut supported = false;
        let mut reason = None;

        if let (Some(dev), Some(q)) = (render_device.device(), render_device.queue())
            && dev
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            device_opt = Some(dev.clone());
            queue_opt = Some(q.clone());
            supported = true;
        } else if let Some(adapter) = render_device.adapter() {
            if adapter
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            {
                let a_lim = adapter.limits();
                let min_as =
                    wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
                let req_limits = wgpu::Limits {
                    max_blas_primitive_count: a_lim
                        .max_blas_primitive_count
                        .max(min_as.max_blas_primitive_count),
                    max_blas_geometry_count: a_lim
                        .max_blas_geometry_count
                        .max(min_as.max_blas_geometry_count),
                    max_tlas_instance_count: a_lim
                        .max_tlas_instance_count
                        .max(min_as.max_tlas_instance_count),
                    max_storage_buffer_binding_size: a_lim
                        .max_storage_buffer_binding_size
                        .min(MAX_SAFE_STORAGE_BINDING_BYTES),
                    max_compute_workgroup_storage_size: a_lim
                        .max_compute_workgroup_storage_size
                        .min(32768),
                    ..Default::default()
                };
                // SAFETY: `wgpu 30.0.2` gates `Features::EXPERIMENTAL_RAY_QUERY` behind
                // `ExperimentalFeatures::enabled()`; adapter support was probed above and all
                // downstream BLAS/TLAS/shader operations go through validated safe `wgpu` APIs.
                let exp = unsafe { wgpu::ExperimentalFeatures::enabled() };
                match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("rays_house_wgpu_ray_query_device"),
                    required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
                    required_limits: req_limits,
                    memory_hints: wgpu::MemoryHints::default(),
                    trace: wgpu::Trace::default(),
                    experimental_features: exp,
                })) {
                    Ok((dev, q)) => {
                        device_opt = Some(dev);
                        queue_opt = Some(q);
                        supported = true;
                    }
                    Err(err) => {
                        reason = Some(format!(
                            "EXPERIMENTAL_RAY_QUERY device creation failed: {err:?}"
                        ));
                    }
                }
            } else {
                reason = Some("Adapter lacks wgpu::Features::EXPERIMENTAL_RAY_QUERY".to_string());
            }
        } else {
            reason = Some("No hardware wgpu::Adapter available".to_string());
        }

        let mut this = Self {
            device: device_opt,
            queue: queue_opt,
            ray_query_supported: supported,
            fallback_reason: reason,
            fallback_compute,
            trace_pipeline: None,
            direct_lit_pipeline: None,
            blas_cache: HashMap::new(),
            mesh_blas_hashes: Vec::new(),
            last_blas_rebuilt_count: 0,
            last_blas_reused_count: 0,
            last_tlas_patched_slots: 0,
            dual_rate_tlas: DualRateTlasState::new(),
            tlas: None,
            tlas_capacity: 0,
            tlas_generation: 0,
            last_synced_versions: SceneDirtyState::default(),
            cached_snapshot: GpuSceneSnapshot::default(),
            uniform_buf: None,
            inst_meta_buf: None,
            instance_buf: None,
            material_buf: None,
            light_buf: None,
            raw_tri_buf: None,
            raw_omm_buf: None,
            ray_buf: None,
            hit_buf: None,
            hdr_buf: None,
            readback_buf: None,
            last_sync_stats: BackendSyncStats::default(),
            cached_trace_bg: None,
            cached_lit_bg: None,
            bind_group_rebuilds: 0,
        };
        if supported {
            this.init_hw_pipelines();
        }
        this
    }

    #[must_use]
    pub const fn is_ray_query_supported(&self) -> bool {
        self.ray_query_supported
    }

    #[must_use]
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Number of hardware BLAS entries rebuilt during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_blas_rebuilt_count(&self) -> u32 {
        if self.ray_query_supported {
            self.last_blas_rebuilt_count
        } else {
            self.fallback_compute.last_blas_rebuilt_count()
        }
    }

    /// Number of unchanged hardware BLAS entries retained from cache by `geometry_hash`
    /// during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_blas_reused_count(&self) -> u32 {
        if self.ray_query_supported {
            self.last_blas_reused_count
        } else {
            self.fallback_compute.last_blas_reused_count()
        }
    }

    /// Dual-rate TLAS dirty tracking state (static vs dynamic instance slots).
    #[inline]
    #[must_use]
    pub fn dual_rate_tlas(&self) -> &DualRateTlasState {
        if self.ray_query_supported {
            &self.dual_rate_tlas
        } else {
            self.fallback_compute.dual_rate_tlas()
        }
    }

    /// Number of TLAS instance slots patched during the most recent `sync_scene`.
    #[inline]
    #[must_use]
    pub const fn last_tlas_patched_slots(&self) -> u32 {
        if self.ray_query_supported {
            self.last_tlas_patched_slots
        } else {
            self.fallback_compute.last_tlas_patched_slots()
        }
    }

    /// Total number of `wgpu::BindGroup` allocations/rebuilds performed by this backend.
    #[inline]
    #[must_use]
    pub const fn bind_group_rebuilds(&self) -> u64 {
        if self.ray_query_supported {
            self.bind_group_rebuilds
        } else {
            self.fallback_compute.bind_group_rebuilds()
        }
    }

    fn init_hw_pipelines(&mut self) {
        let Some(device) = self.device.as_ref() else {
            return;
        };

        let bgl_entry_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_entry_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rq_trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays_house_hw_rq_trace_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, true),
                bgl_entry_storage(4, true),
                bgl_entry_storage(5, true),
                bgl_entry_storage(6, true),
                bgl_entry_storage(7, true),
                bgl_entry_storage(8, true),
                bgl_entry_storage(9, false),
            ],
        });
        let rq_trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays_house_hw_rq_trace_pl"),
            bind_group_layouts: &[Some(&rq_trace_bgl)],
            immediate_size: 0,
        });

        let trace_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_TRACE_BATCH_COMPUTE}"
        );
        let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_hw_rq_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_src.into()),
        });
        self.trace_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_hw_rq_trace_pipe"),
                layout: Some(&rq_trace_pl),
                module: &trace_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let lit_src = format!(
            "{WGSL_RAY_QUERY_COMMON}\n{WGSL_RAYS_HOUSE_COMMON}\n{WGSL_RAY_QUERY_BINDINGS_AND_FUNCS}\n{WGSL_RAY_QUERY_DIRECT_LIT_COMPUTE}"
        );
        let lit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rays_house_hw_rq_lit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(lit_src.into()),
        });
        self.direct_lit_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("rays_house_hw_rq_lit_pipe"),
                layout: None,
                module: &lit_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));

        let make_storage = |label: &'static str, init: &[u8]| {
            ResidentGpuBuffer::new(device, label, init, wgpu::BufferUsages::STORAGE).ok()
        };
        self.uniform_buf = ResidentGpuBuffer::new(
            device,
            "rq_uniforms",
            bytemuck::bytes_of(&BackendSceneUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        )
        .ok();
        self.inst_meta_buf = make_storage("rq_inst_meta", &[0u8; 32]);
        self.instance_buf = make_storage("rq_instances", &[0u8; 192]);
        self.material_buf = make_storage("rq_materials", &[0u8; 64]);
        self.light_buf = make_storage("rq_lights", &[0u8; 48]);
        self.raw_tri_buf = make_storage("rq_raw_tris", &[0u8; 144]);
        self.raw_omm_buf = make_storage("rq_raw_omm", &[0xFFu8; 8]);
        self.ray_buf = make_storage("rq_ray_batch", &[0u8; 48]);
        self.hit_buf = ResidentGpuBuffer::new(
            device,
            "rq_hit_batch",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.hdr_buf = ResidentGpuBuffer::new(
            device,
            "rq_hdr_out",
            &[0u8; 64],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .ok();
        self.readback_buf = ResidentGpuBuffer::new(
            device,
            "rq_readback",
            &[0u8; 64],
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
        .ok();
    }

    #[must_use]
    pub fn resident_storage_bytes(&self) -> u64 {
        if !self.ray_query_supported {
            return self.fallback_compute.resident_storage_bytes();
        }
        [
            &self.inst_meta_buf,
            &self.instance_buf,
            &self.material_buf,
            &self.light_buf,
            &self.raw_tri_buf,
            &self.raw_omm_buf,
            &self.ray_buf,
            &self.hit_buf,
            &self.hdr_buf,
        ]
        .iter()
        .filter_map(|b| b.as_ref().map(|buf| buf.capacity_bytes))
        .sum()
    }
}

impl RayBackend for WgpuRayQueryBackend {
    fn kind(&self) -> RayBackendKind {
        if self.ray_query_supported {
            RayBackendKind::WgpuRayQuery
        } else {
            self.fallback_compute.kind()
        }
    }

    fn is_hardware_accelerated(&self) -> bool {
        if self.ray_query_supported {
            self.device.is_some() && self.direct_lit_pipeline.is_some()
        } else {
            self.fallback_compute.is_hardware_accelerated()
        }
    }

    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError> {
        if !self.ray_query_supported {
            return self.fallback_compute.sync_scene(scene);
        }
        let new_versions = scene.versions();
        if new_versions == self.last_synced_versions && self.tlas.is_some() {
            self.last_blas_rebuilt_count = 0;
            self.last_blas_reused_count = self.blas_cache.len() as u32;
            let stats = BackendSyncStats {
                backend_used: RayBackendKind::WgpuRayQuery,
                blas_rebuilt: false,
                tlas_updated: false,
                blas_count: self.blas_cache.len() as u32,
                instance_count: self.cached_snapshot.instances.len() as u32,
                bytes_uploaded: 0,
            };
            self.last_sync_stats = stats;
            return Ok(stats);
        }

        let struct_changed =
            new_versions.needs_structure_rebuild(self.last_synced_versions) || self.tlas.is_none();
        let xf_changed = new_versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = new_versions.needs_material_update(self.last_synced_versions);
        let light_changed = new_versions.needs_light_rebuild(self.last_synced_versions);

        let snap = scene.compile_snapshot();
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let mut bytes_uploaded = 0u64;

        let mut newly_built_blas: Vec<(u64, u32, bool)> = Vec::new();
        let mut blas_rebuilt_count = 0u32;
        let mut blas_reused_count = 0u32;
        if struct_changed {
            // Content-addressed incremental BLAS cache: retain unchanged BLAS entries
            // by `geometry_hash` instead of clearing and rebuilding the entire cache.
            let mut prev_blas_cache = std::mem::take(&mut self.blas_cache);
            let mut next_blas_cache = HashMap::with_capacity(snap.mesh_slices.len());
            self.mesh_blas_hashes.clear();
            self.mesh_blas_hashes.reserve(snap.mesh_slices.len());

            for (m_idx, slice) in snap.mesh_slices.iter().enumerate() {
                let start = slice.raw_tri_offset as usize;
                let count = slice.raw_tri_count as usize;
                if count == 0 {
                    self.mesh_blas_hashes.push(None);
                    continue;
                }
                let geom_hash = if slice.geometry_hash != 0 {
                    slice.geometry_hash
                } else {
                    let positions: Vec<[f32; 3]> = snap.raw_tris[start..start + count]
                        .iter()
                        .flat_map(|tri| {
                            [
                                [tri.p0[0], tri.p0[1], tri.p0[2]],
                                [tri.p1[0], tri.p1[1], tri.p1[2]],
                                [tri.p2[0], tri.p2[1], tri.p2[2]],
                            ]
                        })
                        .collect();
                    let indices: Vec<u32> = (0..positions.len() as u32).collect();
                    compute_mesh_geometry_hash(&positions, &indices)
                };

                if next_blas_cache.contains_key(&geom_hash) {
                    blas_reused_count = blas_reused_count.saturating_add(1);
                    self.mesh_blas_hashes.push(Some(geom_hash));
                    continue;
                }
                if let Some(existing) = prev_blas_cache.remove(&geom_hash) {
                    next_blas_cache.insert(geom_hash, existing);
                    blas_reused_count = blas_reused_count.saturating_add(1);
                    self.mesh_blas_hashes.push(Some(geom_hash));
                    continue;
                }

                let mut verts: Vec<[f32; 3]> = Vec::with_capacity(count * 3);
                for tri in &snap.raw_tris[start..start + count] {
                    verts.push([tri.p0[0], tri.p0[1], tri.p0[2]]);
                    verts.push([tri.p1[0], tri.p1[1], tri.p1[2]]);
                    verts.push([tri.p2[0], tri.p2[1], tri.p2[2]]);
                }
                let v_bytes = bytemuck::cast_slice(&verts);
                bytes_uploaded += v_bytes.len() as u64;
                let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rq_blas_verts"),
                    contents: v_bytes,
                    usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE,
                });
                let geom_flags = if slice.has_cutout_omm {
                    wgpu::AccelerationStructureGeometryFlags::empty()
                } else {
                    wgpu::AccelerationStructureGeometryFlags::OPAQUE
                };
                let vertex_count = (count * 3) as u32;
                let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count,
                    index_format: None,
                    index_count: None,
                    flags: geom_flags,
                };
                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some(&format!("rh_blas_{m_idx}_{geom_hash:x}")),
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size_desc],
                    },
                );
                next_blas_cache.insert(
                    geom_hash,
                    HardwareBlasEntry {
                        blas,
                        _vertex_buf: vertex_buf,
                        _vertex_count: vertex_count,
                    },
                );
                newly_built_blas.push((geom_hash, vertex_count, slice.has_cutout_omm));
                blas_rebuilt_count = blas_rebuilt_count.saturating_add(1);
                self.mesh_blas_hashes.push(Some(geom_hash));
            }
            self.blas_cache = next_blas_cache;
            self.dual_rate_tlas.mark_instance_dirty(0, true);

            let dummy_t = [GpuPathTriangle::default()];
            let t_data = if snap.raw_tris.is_empty() {
                &dummy_t[..]
            } else {
                &snap.raw_tris[..]
            };
            if let Some(buf) = self.raw_tri_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(t_data))?.1;
            }
            let dummy_o = [SoftwareOmm64::all_opaque()];
            let o_data = if snap.raw_omm_masks.is_empty() {
                &dummy_o[..]
            } else {
                &snap.raw_omm_masks[..]
            };
            if let Some(buf) = self.raw_omm_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(o_data))?.1;
            }
        } else {
            blas_reused_count = self.blas_cache.len() as u32;
        }
        self.last_blas_rebuilt_count = blas_rebuilt_count;
        self.last_blas_reused_count = blas_reused_count;

        if struct_changed || mat_changed {
            let dummy = [GpuMaterialDesc::default()];
            let data = if snap.materials.is_empty() {
                &dummy[..]
            } else {
                &snap.materials[..]
            };
            if let Some(buf) = self.material_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
            }
        }

        if struct_changed || light_changed {
            let dummy = [RaysHouseLight::default()];
            let data = if snap.lights.is_empty() {
                &dummy[..]
            } else {
                &snap.lights[..]
            };
            if let Some(buf) = self.light_buf.as_mut() {
                bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(data))?.1;
            }
        }

        let mut tlas_patched_slots = 0u32;
        let mut tlas_updated = false;
        if struct_changed || xf_changed {
            let req_instances = (snap.instances.len() as u32).max(1);
            let needs_tlas_realloc = self.tlas.is_none()
                || req_instances > self.tlas_capacity
                || snap.instances.len() != self.cached_snapshot.instances.len();
            if self.tlas.is_none() || req_instances > self.tlas_capacity {
                let cap = req_instances.next_power_of_two();
                self.tlas = Some(device.create_tlas(&wgpu::CreateTlasDescriptor {
                    label: Some("rh_hw_tlas"),
                    max_instances: cap,
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                        | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
                }));
                self.tlas_capacity = cap;
                self.tlas_generation = self.tlas_generation.wrapping_add(1);
            }

            let full_tlas_rebuild =
                struct_changed || self.dual_rate_tlas.static_dirty || needs_tlas_realloc;
            let mut tlas_dirty_for_build = full_tlas_rebuild || !newly_built_blas.is_empty();

            if full_tlas_rebuild {
                let mut metas = Vec::with_capacity(snap.instances.len().max(1));
                for inst in &snap.instances {
                    let slice = snap.mesh_slices[inst.mesh_slot as usize];
                    metas.push(RayQueryInstanceMeta {
                        raw_tri_offset: slice.raw_tri_offset,
                        raw_tri_count: slice.raw_tri_count,
                        material_slot: inst.material_slot,
                        flags: inst.flags,
                        leaf_kind: inst.leaf_kind,
                        splat_or_prism_offset: inst.splat_or_prism_offset,
                        splat_or_prism_count: inst.splat_or_prism_count,
                        tet_offset: inst.tet_offset,
                    });
                }
                if metas.is_empty() {
                    metas.push(RayQueryInstanceMeta::default());
                }
                if let Some(buf) = self.inst_meta_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(&metas))?.1;
                }
                let dummy_i = [GpuInstanceRecord::default()];
                let i_data = if snap.instances.is_empty() {
                    &dummy_i[..]
                } else {
                    &snap.instances[..]
                };
                if let Some(buf) = self.instance_buf.as_mut() {
                    bytes_uploaded += buf.upload(device, queue, bytemuck::cast_slice(i_data))?.1;
                }

                let tlas = self.tlas.as_mut().unwrap();
                for slot in tlas.get_mut_slice(0..self.tlas_capacity as usize).unwrap() {
                    *slot = None;
                }
                for (idx, inst) in snap.instances.iter().enumerate() {
                    if let Some(Some(geom_hash)) =
                        self.mesh_blas_hashes.get(inst.mesh_slot as usize)
                        && let Some(blas_entry) = self.blas_cache.get(geom_hash)
                    {
                        let mask = snap.instance_cull_masks.get(idx).copied().unwrap_or(0xFF);
                        tlas[idx] = Some(wgpu::TlasInstance::new(
                            &blas_entry.blas,
                            inst.local_to_world.to_wgpu_row_major_12(),
                            idx as u32,
                            mask,
                        ));
                    }
                }
                tlas_patched_slots = snap.instances.len() as u32;
            } else {
                // Incremental dual-rate TLAS patch: only update moved dynamic instance slots,
                // preserving all untouched static and unmoved dynamic TLAS entries in place.
                for (idx, inst) in snap.instances.iter().enumerate() {
                    let moved = inst.local_to_world != inst.prev_local_to_world
                        || self
                            .cached_snapshot
                            .instances
                            .get(idx)
                            .is_some_and(|prev| prev.local_to_world != inst.local_to_world);
                    if moved {
                        self.dual_rate_tlas.mark_instance_dirty(idx as u32, false);
                    }
                }

                let tlas = self.tlas.as_mut().unwrap();
                for &slot_u32 in &self.dual_rate_tlas.dirty_dynamic_slots {
                    let idx = slot_u32 as usize;
                    let Some(inst) = snap.instances.get(idx) else {
                        continue;
                    };
                    let slice = snap.mesh_slices[inst.mesh_slot as usize];
                    let meta = RayQueryInstanceMeta {
                        raw_tri_offset: slice.raw_tri_offset,
                        raw_tri_count: slice.raw_tri_count,
                        material_slot: inst.material_slot,
                        flags: inst.flags,
                        leaf_kind: inst.leaf_kind,
                        splat_or_prism_offset: inst.splat_or_prism_offset,
                        splat_or_prism_count: inst.splat_or_prism_count,
                        tet_offset: inst.tet_offset,
                    };
                    if let Some(buf) = self.inst_meta_buf.as_mut() {
                        let offset = (idx * std::mem::size_of::<RayQueryInstanceMeta>()) as u64;
                        bytes_uploaded += buf.upload_at(queue, offset, bytemuck::bytes_of(&meta));
                    }
                    if let Some(buf) = self.instance_buf.as_mut() {
                        let offset = (idx * std::mem::size_of::<GpuInstanceRecord>()) as u64;
                        bytes_uploaded += buf.upload_at(queue, offset, bytemuck::bytes_of(inst));
                    }
                    if let Some(Some(geom_hash)) =
                        self.mesh_blas_hashes.get(inst.mesh_slot as usize)
                        && let Some(blas_entry) = self.blas_cache.get(geom_hash)
                    {
                        let mask = snap.instance_cull_masks.get(idx).copied().unwrap_or(0xFF);
                        tlas[idx] = Some(wgpu::TlasInstance::new(
                            &blas_entry.blas,
                            inst.local_to_world.to_wgpu_row_major_12(),
                            idx as u32,
                            mask,
                        ));
                    } else {
                        tlas[idx] = None;
                    }
                    tlas_patched_slots = tlas_patched_slots.saturating_add(1);
                }
                if tlas_patched_slots > 0 {
                    tlas_dirty_for_build = true;
                }
            }

            if tlas_dirty_for_build {
                let size_descs_holder: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> =
                    newly_built_blas
                        .iter()
                        .map(|&(_hash, vertex_count, has_cutout_omm)| {
                            let geom_flags = if has_cutout_omm {
                                wgpu::AccelerationStructureGeometryFlags::empty()
                            } else {
                                wgpu::AccelerationStructureGeometryFlags::OPAQUE
                            };
                            wgpu::BlasTriangleGeometrySizeDescriptor {
                                vertex_format: wgpu::VertexFormat::Float32x3,
                                vertex_count,
                                index_format: None,
                                index_count: None,
                                flags: geom_flags,
                            }
                        })
                        .collect();
                let mut blas_build_descs = Vec::with_capacity(newly_built_blas.len());
                for (desc_idx, &(geom_hash, _vertex_count, _has_cutout_omm)) in
                    newly_built_blas.iter().enumerate()
                {
                    if let Some(entry) = self.blas_cache.get(&geom_hash) {
                        blas_build_descs.push(wgpu::BlasBuildEntry {
                            blas: &entry.blas,
                            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                                wgpu::BlasTriangleGeometry {
                                    size: &size_descs_holder[desc_idx],
                                    vertex_buffer: &entry._vertex_buf,
                                    first_vertex: 0,
                                    vertex_stride: 12,
                                    index_buffer: None,
                                    first_index: None,
                                    transform_buffer: None,
                                    transform_buffer_offset: None,
                                },
                            ]),
                        });
                    }
                }

                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rh_hw_as_build_enc"),
                });
                enc.build_acceleration_structures(
                    blas_build_descs.iter(),
                    std::iter::once(self.tlas.as_ref().unwrap()),
                );
                queue.submit(Some(enc.finish()));
                tlas_updated = true;
            }
            self.dual_rate_tlas.clear_frame_dirty();
        }
        self.last_tlas_patched_slots = tlas_patched_slots;

        let stats = BackendSyncStats {
            backend_used: RayBackendKind::WgpuRayQuery,
            blas_rebuilt: blas_rebuilt_count > 0,
            tlas_updated,
            blas_count: self.blas_cache.len() as u32,
            instance_count: snap.instances.len() as u32,
            bytes_uploaded,
        };
        self.cached_snapshot = snap;
        self.last_synced_versions = new_versions;
        self.last_sync_stats = stats;
        Ok(stats)
    }

    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError> {
        if !self.ray_query_supported {
            return self.fallback_compute.trace_rays(rays);
        }
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let pipe = self.trace_pipeline.as_ref().unwrap();
        let tlas = self.tlas.as_ref().unwrap();

        let mut all_hits = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(MAX_RAYS_PER_BATCH) {
            if let Some(rb) = self.ray_buf.as_mut() {
                rb.upload(device, queue, bytemuck::cast_slice(chunk))?;
            }
            let hit_bytes = (chunk.len() * std::mem::size_of::<RayHitResult>()) as u64;
            if let Some(hb) = self.hit_buf.as_mut() {
                hb.ensure_capacity(device, hit_bytes)?;
            }
            let mut uniforms =
                build_scene_uniforms(&DirectLightingConfig::default(), &self.cached_snapshot);
            uniforms.counts0[0] = chunk.len() as u32;
            uniforms.counts0[1] = 1;
            if let Some(ub) = self.uniform_buf.as_mut() {
                ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
            }

            let bg_key = [
                self.uniform_buf.as_ref().unwrap().buffer_id,
                self.tlas_generation,
                self.inst_meta_buf.as_ref().unwrap().buffer_id,
                self.material_buf.as_ref().unwrap().buffer_id,
                self.light_buf.as_ref().unwrap().buffer_id,
                self.raw_tri_buf.as_ref().unwrap().buffer_id,
                self.raw_omm_buf.as_ref().unwrap().buffer_id,
                self.instance_buf.as_ref().unwrap().buffer_id,
                self.ray_buf.as_ref().unwrap().buffer_id,
                self.hit_buf.as_ref().unwrap().buffer_id,
            ];
            let needs_rebuild =
                !matches!(self.cached_trace_bg.as_ref(), Some((k, _)) if *k == bg_key);
            if needs_rebuild {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_hw_rq_trace_bg"),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self
                                .uniform_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: tlas.as_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self
                                .inst_meta_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self
                                .material_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.light_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self
                                .raw_tri_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self
                                .raw_omm_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self
                                .instance_buf
                                .as_ref()
                                .unwrap()
                                .buffer
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: self.ray_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: self.hit_buf.as_ref().unwrap().buffer.as_entire_binding(),
                        },
                    ],
                });
                self.cached_trace_bg = Some((bg_key, bg));
                self.bind_group_rebuilds += 1;
            }
            let bg = &self.cached_trace_bg.as_ref().unwrap().1;

            let (wx, wy) = compute_2d_dispatch_dims(chunk.len() as u32, 64);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_hw_rq_trace_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_hw_rq_trace_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));

            let hits = Cwbvh8ComputeBackend::readback_buffer_vec::<RayHitResult>(
                device,
                queue,
                &self.hit_buf.as_ref().unwrap().buffer,
                self.readback_buf.as_mut().unwrap(),
                chunk.len(),
            )?;
            all_hits.extend(hits);
        }
        Ok(all_hits)
    }

    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        if !self.ray_query_supported {
            let mut out = self.fallback_compute.render_direct_lit_hdr(config)?;
            out.telemetry.ray_query_supported = false;
            out.telemetry.fallback_reason = self.fallback_reason.clone();
            return Ok(out);
        }
        let t0 = Instant::now();
        if config.width == 0 || config.height == 0 {
            return Err(RayBackendError::InvalidDimensions([
                config.width,
                config.height,
            ]));
        }
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let pipe = self.direct_lit_pipeline.as_ref().unwrap();
        let tlas = self.tlas.as_ref().unwrap();

        let pixel_count = (config.width as usize) * (config.height as usize);
        let pixel_bytes = (pixel_count * 16) as u64;
        if let Some(hb) = self.hdr_buf.as_mut() {
            hb.ensure_capacity(device, pixel_bytes)?;
        }

        let uniforms = build_scene_uniforms(config, &self.cached_snapshot);
        if let Some(ub) = self.uniform_buf.as_mut() {
            ub.upload(device, queue, bytemuck::bytes_of(&uniforms))?;
        }

        let bg_key = [
            self.uniform_buf.as_ref().unwrap().buffer_id,
            self.tlas_generation,
            self.inst_meta_buf.as_ref().unwrap().buffer_id,
            self.material_buf.as_ref().unwrap().buffer_id,
            self.light_buf.as_ref().unwrap().buffer_id,
            self.raw_tri_buf.as_ref().unwrap().buffer_id,
            self.raw_omm_buf.as_ref().unwrap().buffer_id,
            self.instance_buf.as_ref().unwrap().buffer_id,
            self.hdr_buf.as_ref().unwrap().buffer_id,
        ];
        let needs_rebuild = !matches!(self.cached_lit_bg.as_ref(), Some((k, _)) if *k == bg_key);
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rh_hw_rq_lit_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self
                            .uniform_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tlas.as_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self
                            .inst_meta_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self
                            .material_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.light_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self
                            .raw_tri_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self
                            .raw_omm_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self
                            .instance_buf
                            .as_ref()
                            .unwrap()
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.hdr_buf.as_ref().unwrap().buffer.as_entire_binding(),
                    },
                ],
            });
            self.cached_lit_bg = Some((bg_key, bg));
            self.bind_group_rebuilds += 1;
        }
        let bg = &self.cached_lit_bg.as_ref().unwrap().1;

        let (wx, wy) = compute_image_dispatch_dims(config.width, config.height);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_hw_rq_lit_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_hw_rq_lit_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(enc.finish()));

        let linear_hdr_rgba32f = Cwbvh8ComputeBackend::readback_buffer_vec::<[f32; 4]>(
            device,
            queue,
            &self.hdr_buf.as_ref().unwrap().buffer,
            self.readback_buf.as_mut().unwrap(),
            pixel_count,
        )?;

        Ok(BackendRenderOutput {
            width: config.width,
            height: config.height,
            linear_hdr_rgba32f,
            telemetry: RayBackendTelemetry {
                backend_used: RayBackendKind::WgpuRayQuery,
                hardware_gpu: true,
                ray_query_supported: true,
                fallback_reason: None,
                blas_builds: u32::from(self.last_sync_stats.blas_rebuilt),
                tlas_updates: u32::from(self.last_sync_stats.tlas_updated),
                dispatch_workgroups: [wx, wy, 1],
                resident_storage_bytes: self.resident_storage_bytes(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }
}

// ============================================================================
// Shared Helpers & CPU Parity Fallback
// ============================================================================

fn build_scene_uniforms(
    config: &DirectLightingConfig,
    snap: &GpuSceneSnapshot,
) -> BackendSceneUniforms {
    let cam = &config.camera;
    let forward = (cam.target - cam.origin).normalize_or_zero();
    let right = forward.cross(cam.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = (config.width.max(1) as f32) / (config.height.max(1) as f32);
    BackendSceneUniforms {
        cam_pos_bias: [cam.origin.x, cam.origin.y, cam.origin.z, config.shadow_bias],
        cam_forward_fov: [forward.x, forward.y, forward.z, cam.fov_y_radians],
        cam_right_aspect: [right.x, right.y, right.z, aspect],
        cam_up_pad: [up.x, up.y, up.z, 0.0],
        ambient_pad: [
            config.ambient_sky[0],
            config.ambient_sky[1],
            config.ambient_sky[2],
            0.0,
        ],
        counts0: [
            config.width,
            config.height,
            snap.instances.len() as u32,
            snap.lights.len() as u32,
        ],
        counts1: [
            snap.cwbvh_nodes.len() as u32,
            snap.cwbvh_tris.len() as u32,
            snap.cwbvh_omm_masks.len() as u32,
            snap.gaussian_splats.len() as u32,
        ],
        counts2: [0, 0, 0, 0],
    }
}

#[derive(Clone, Copy, Debug)]
struct SplatBvh2Node {
    bounds: Aabb3,
    children: Option<(usize, usize)>,
    first_prim: usize,
    prim_count: usize,
}

#[inline]
fn relight_splat_world_aabb(s: &RelightableCausalSplat48) -> Aabb3 {
    let pos = s.position();
    let scale = s.scale().max(Vec3::splat(1e-4));
    let rot_m = Mat3::from_quat(s.rotation());
    let m0 = rot_m.x_axis * scale.x;
    let m1 = rot_m.y_axis * scale.y;
    let m2 = rot_m.z_axis * scale.z;
    let half_ext = 3.0
        * Vec3::new(
            (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x).sqrt(),
            (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y).sqrt(),
            (m0.z * m0.z + m1.z * m1.z + m2.z * m2.z).sqrt(),
        );
    Aabb3 {
        min: pos - half_ext,
        max: pos + half_ext,
    }
}

fn build_splat_bvh2_recursive(
    indices: &mut [usize],
    first: usize,
    count: usize,
    aabbs: &[Aabb3],
    centroids: &[Vec3],
    nodes: &mut Vec<SplatBvh2Node>,
) -> usize {
    let mut bounds = Aabb3::EMPTY;
    let mut c_bounds = Aabb3::EMPTY;
    for &pi in &indices[first..first + count] {
        bounds = bounds.union(aabbs[pi]);
        c_bounds = c_bounds.grow_point(centroids[pi]);
    }
    let idx = nodes.len();
    if count <= 3 {
        nodes.push(SplatBvh2Node {
            bounds,
            children: None,
            first_prim: first,
            prim_count: count,
        });
        return idx;
    }
    let ext = c_bounds.extent();
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let mid_coord = 0.5 * (c_bounds.min[axis] + c_bounds.max[axis]);
    let slice = &mut indices[first..first + count];
    let mut split = 0usize;
    for i in 0..count {
        if centroids[slice[i]][axis] < mid_coord {
            slice.swap(i, split);
            split += 1;
        }
    }
    if split == 0 || split == count {
        split = count / 2;
        slice.select_nth_unstable_by(split, |&a, &b| {
            centroids[a][axis]
                .partial_cmp(&centroids[b][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    nodes.push(SplatBvh2Node {
        bounds,
        children: None,
        first_prim: first,
        prim_count: count,
    });
    let left = build_splat_bvh2_recursive(indices, first, split, aabbs, centroids, nodes);
    let right = build_splat_bvh2_recursive(
        indices,
        first + split,
        count - split,
        aabbs,
        centroids,
        nodes,
    );
    nodes[idx].children = Some((left, right));
    idx
}

#[inline]
fn quantize_splat_bvh_exponent(extent: f32) -> (u8, f32) {
    let safe = extent.max(1e-5);
    let step_target = safe / 255.0;
    let exp_unbiased = step_target.log2().ceil() as i32;
    let biased = (exp_unbiased + 127).clamp(1, 254) as u8;
    let step = f32::from_bits(u32::from(biased) << 23);
    (biased, step)
}

fn collapse_splat_bvh2_to_cwbvh8(
    bvh2_idx: usize,
    out_idx: usize,
    bvh2_nodes: &[SplatBvh2Node],
    indices: &[usize],
    splats: &[RelightableCausalSplat48],
    out_nodes: &mut Vec<Cwbvh8Node>,
    out_splats: &mut Vec<RelightableCausalSplat48>,
) {
    let root = &bvh2_nodes[bvh2_idx];
    let mut slots: Vec<usize> = match root.children {
        Some((l, r)) => vec![l, r],
        None => vec![bvh2_idx],
    };
    while slots.len() < 8 {
        let mut best_pos = None;
        let mut best_area = -1.0_f32;
        for (pos, &cid) in slots.iter().enumerate() {
            if bvh2_nodes[cid].children.is_some() {
                let area = bvh2_nodes[cid].bounds.surface_area();
                if area > best_area {
                    best_area = area;
                    best_pos = Some(pos);
                }
            }
        }
        let Some(pos) = best_pos else { break };
        let exp_id = slots.remove(pos);
        if let Some((l, r)) = bvh2_nodes[exp_id].children {
            slots.push(l);
            slots.push(r);
        }
    }

    let p = root.bounds.min;
    let ext = root.bounds.extent();
    let (ex, sx) = quantize_splat_bvh_exponent(ext.x);
    let (ey, sy) = quantize_splat_bvh_exponent(ext.y);
    let (ez, sz) = quantize_splat_bvh_exponent(ext.z);

    let mut inner_children = Vec::new();
    let mut node = Cwbvh8Node {
        p: [p.x, p.y, p.z],
        e: [ex, ey, ez],
        imask: 0,
        child_base_idx: 0,
        tri_base_idx: out_splats.len() as u32,
        ..Cwbvh8Node::default()
    };

    let mut local_off = 0usize;
    for (s, &cid) in slots.iter().enumerate() {
        let child = &bvh2_nodes[cid];
        let b = child.bounds;
        node.qlo_x[s] = ((b.min.x - p.x) / sx).floor().clamp(0.0, 255.0) as u8;
        node.qlo_y[s] = ((b.min.y - p.y) / sy).floor().clamp(0.0, 255.0) as u8;
        node.qlo_z[s] = ((b.min.z - p.z) / sz).floor().clamp(0.0, 255.0) as u8;
        node.qhi_x[s] = ((b.max.x - p.x) / sx).ceil().clamp(0.0, 255.0) as u8;
        node.qhi_y[s] = ((b.max.y - p.y) / sy).ceil().clamp(0.0, 255.0) as u8;
        node.qhi_z[s] = ((b.max.z - p.z) / sz).ceil().clamp(0.0, 255.0) as u8;

        if child.children.is_some() {
            let inner_slot = inner_children.len() as u8;
            node.imask |= 1u8 << s;
            node.meta[s] = 0x20 | (inner_slot & 0x1F);
            inner_children.push(cid);
        } else {
            let count = child.prim_count.min(3);
            node.meta[s] = ((count as u8) << 5) | ((local_off as u8) & 0x1F);
            for k in 0..count {
                out_splats.push(splats[indices[child.first_prim + k]]);
            }
            local_off += count;
        }
    }

    let child_base = out_nodes.len() as u32;
    node.child_base_idx = child_base;
    for _ in 0..inner_children.len() {
        out_nodes.push(Cwbvh8Node::default());
    }
    out_nodes[out_idx] = node;

    for (off, cid) in inner_children.into_iter().enumerate() {
        collapse_splat_bvh2_to_cwbvh8(
            cid,
            child_base as usize + off,
            bvh2_nodes,
            indices,
            splats,
            out_nodes,
            out_splats,
        );
    }
}

// ============================================================================
// SexOsSatinBackend (Persistent Satin GPFIFO Megakernel Queue, 0 Syscalls/Submit)
// ============================================================================

/// Default `GLOBAL_VAS` base for Foreplay's persistent `Satin-Persistent` megakernel queue.
const SATIN_GLOBAL_VAS_BASE: u64 = 0x0000_0001_0000_0000;
/// Default `VOLTA_USERMODE_A` work-submit token for the persistent ray-tracing channel.
const SATIN_PERSISTENT_WORK_SUBMIT_TOKEN: u32 = 0x5A71_0001;

/// SexOS native **`Satin-Persistent`** GPU ray-tracing backend implementing [`RayBackend`].
///
/// Encodes every frame into SexOS's bit-exact `0x280`-byte `SatinRootTable` + 256-byte
/// `SatinQmdV0300` (`clc7c0qmd.h`) + `UsermodeSubmitRing` GPFIFO sequence (`Cwbvh8`,
/// `LightTree`, `ReSTIR DI/PT/PG`, `Haar-NRC`, `ForeplayDenoiserInt8`) sharing tiles via
/// L2/SMEM with `GLOBAL_VAS` pointers and **0 syscalls per submit**.
///
/// On non-SexOS hosts (macOS/Linux/Windows), executes the full ABI validation, Bobbin
/// fused-megakernel specialization (`spills_to_vram == 0`), and zero-syscall ring simulation
/// alongside [`Cwbvh8ComputeBackend`] for real hardware GPU ray tracing with explicit
/// `fallback_reason` telemetry.
pub struct SexOsSatinBackend {
    persistent_queue: SatinPersistentQueueState,
    fallback: Cwbvh8ComputeBackend,
    host_target: HostTarget,
    target_arch: BobbinTargetArch,
    specializer: BobbinLiveSpecializer,
    last_megakernel: Option<FusedMegakernelDescriptor>,
    last_submit_receipt: Option<UsermodeSubmitReceipt>,
    last_qmds: Vec<SatinQmdV0300>,
    last_frame_batch: Option<SatinFrameBatch>,
    last_fallback_reason: Option<String>,
    total_frames_submitted: u64,
    total_syscalls_invoked: u64,
    last_light_count: u16,
    last_material_mask: u32,
}

impl std::fmt::Debug for SexOsSatinBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SexOsSatinBackend")
            .field("host_target", &self.host_target)
            .field("target_arch", &self.target_arch)
            .field("total_frames_submitted", &self.total_frames_submitted)
            .field("total_syscalls_invoked", &self.total_syscalls_invoked)
            .field("last_fallback_reason", &self.last_fallback_reason)
            .field("last_submit_receipt", &self.last_submit_receipt)
            .finish()
    }
}

impl SexOsSatinBackend {
    /// Construct a `SexOsSatinBackend` targeting Ampere `sm_86` (`crates/sex-bobbin`).
    #[must_use]
    pub fn new(device: &WgpuRenderDevice) -> Self {
        Self::with_target_arch(device, BobbinTargetArch::NvidiaAmpereSm86)
    }

    /// Construct a `SexOsSatinBackend` targeting a specific multi-vendor [`BobbinTargetArch`].
    #[must_use]
    pub fn with_target_arch(device: &WgpuRenderDevice, target_arch: BobbinTargetArch) -> Self {
        let host_target = HostTarget::detect_current();
        let fallback_reason = if matches!(host_target, HostTarget::SexOsSilkUserspace) {
            None
        } else {
            Some(format!(
                "host target {host_target:?} lacks native SexOS Satin GPFIFO doorbell; \
                 running bit-exact ABI/ring simulation + Cwbvh8ComputeBackend fallback"
            ))
        };
        Self {
            persistent_queue: SatinPersistentQueueState::new(
                SATIN_GLOBAL_VAS_BASE,
                SATIN_PERSISTENT_WORK_SUBMIT_TOKEN,
            ),
            fallback: Cwbvh8ComputeBackend::new(device),
            host_target,
            target_arch,
            specializer: BobbinLiveSpecializer::new(),
            last_megakernel: None,
            last_submit_receipt: None,
            last_qmds: Vec::new(),
            last_frame_batch: None,
            last_fallback_reason: fallback_reason,
            total_frames_submitted: 0,
            total_syscalls_invoked: 0,
            last_light_count: 0,
            last_material_mask: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn host_target(&self) -> HostTarget {
        self.host_target
    }

    #[inline]
    #[must_use]
    pub const fn target_arch(&self) -> BobbinTargetArch {
        self.target_arch
    }

    #[inline]
    #[must_use]
    pub fn persistent_queue(&self) -> &SatinPersistentQueueState {
        &self.persistent_queue
    }

    #[inline]
    #[must_use]
    pub fn last_submit_receipt(&self) -> Option<UsermodeSubmitReceipt> {
        self.last_submit_receipt
    }

    #[inline]
    #[must_use]
    pub fn last_qmds(&self) -> &[SatinQmdV0300] {
        &self.last_qmds
    }

    #[inline]
    #[must_use]
    pub fn last_frame_batch(&self) -> Option<&SatinFrameBatch> {
        self.last_frame_batch.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn last_megakernel(&self) -> Option<&FusedMegakernelDescriptor> {
        self.last_megakernel.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn last_fallback_reason(&self) -> Option<&str> {
        self.last_fallback_reason.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn total_frames_submitted(&self) -> u64 {
        self.total_frames_submitted
    }

    #[inline]
    #[must_use]
    pub const fn total_syscalls_invoked(&self) -> u64 {
        self.total_syscalls_invoked
    }

    #[inline]
    #[must_use]
    pub fn specializer(&self) -> &BobbinLiveSpecializer {
        &self.specializer
    }

    fn rebuild_global_vas_table_from_snapshot(
        snap: &GpuSceneSnapshot,
        persistent_queue: &mut SatinPersistentQueueState,
        last_light_count: &mut u16,
        last_material_mask: &mut u32,
    ) {
        let mut cursor = SATIN_GLOBAL_VAS_BASE + 0x0010_0000;
        let mut push_region = |byte_len: usize| -> (u64, u32) {
            let aligned_len = ((byte_len.max(16) + 255) & !255) as u64;
            let va = cursor;
            cursor += aligned_len;
            (va, byte_len.min(u32::MAX as usize) as u32)
        };
        let bindings = vec![
            push_region(snap.instances.len() * std::mem::size_of::<GpuInstanceRecord>()),
            push_region(snap.materials.len() * std::mem::size_of::<GpuMaterialDesc>()),
            push_region(snap.lights.len() * std::mem::size_of::<RaysHouseLight>()),
            push_region(snap.cwbvh_nodes.len() * std::mem::size_of::<Cwbvh8Node>()),
            push_region(snap.cwbvh_tris.len() * std::mem::size_of::<GpuPathTriangle>()),
            push_region(snap.cwbvh_omm_masks.len() * std::mem::size_of::<SoftwareOmm64>()),
            push_region(
                snap.tet_rest_transforms.len() * std::mem::size_of::<TetRestPoseTransform>(),
            ),
            push_region(snap.gaussian_splats.len() * std::mem::size_of::<CanopyGaussianSplat48>()),
        ];
        persistent_queue.global_vas_bindings = bindings;
        *last_light_count = snap.lights.len().min(u16::MAX as usize) as u16;
        let mut mask = 0u32;
        for (i, _) in snap.materials.iter().take(32).enumerate() {
            mask |= 1u32 << i;
        }
        *last_material_mask = mask.max(1);
    }

    fn submit_satin_persistent_batch(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<UsermodeSubmitReceipt, RayBackendError> {
        let (batch, receipt) = self
            .persistent_queue
            .submit_persistent_frame(width.max(1), height.max(1))
            .map_err(|e| RayBackendError::ReadbackFailed(e.to_string()))?;
        self.last_qmds = batch
            .dispatches
            .iter()
            .filter_map(|d| d.qmd.clone())
            .collect();
        self.last_submit_receipt = Some(receipt);
        self.last_frame_batch = Some(batch);
        self.total_frames_submitted += 1;
        self.total_syscalls_invoked += receipt.syscalls_invoked;
        Ok(receipt)
    }
}

impl RayBackend for SexOsSatinBackend {
    fn kind(&self) -> RayBackendKind {
        RayBackendKind::SexOsSatin
    }

    fn is_hardware_accelerated(&self) -> bool {
        self.fallback.is_hardware_accelerated()
    }

    fn sync_scene(
        &mut self,
        scene: &mut GpuSceneContract,
    ) -> Result<BackendSyncStats, RayBackendError> {
        let mut stats = self.fallback.sync_scene(scene)?;
        Self::rebuild_global_vas_table_from_snapshot(
            &self.fallback.cached_snapshot,
            &mut self.persistent_queue,
            &mut self.last_light_count,
            &mut self.last_material_mask,
        );
        let (mega, _) = self.specializer.specialize_rays_house_fused_megakernel(
            self.target_arch,
            self.last_light_count,
            self.last_material_mask,
        );
        if mega.residency.spills_to_vram != 0 {
            return Err(RayBackendError::ReadbackFailed(format!(
                "Bobbin fused megakernel spilled {} regs to VRAM",
                mega.residency.spills_to_vram
            )));
        }
        self.last_megakernel = Some(mega.clone());
        stats.backend_used = RayBackendKind::SexOsSatin;
        Ok(stats)
    }

    fn trace_rays(&mut self, rays: &[RayQueryDesc]) -> Result<Vec<RayHitResult>, RayBackendError> {
        if !rays.is_empty() {
            let _ = self.submit_satin_persistent_batch(rays.len() as u32, 1)?;
        }
        self.fallback.trace_rays(rays)
    }

    fn render_direct_lit_hdr(
        &mut self,
        config: &DirectLightingConfig,
    ) -> Result<BackendRenderOutput, RayBackendError> {
        let _receipt = self.submit_satin_persistent_batch(config.width, config.height)?;
        let (mega, _) = self.specializer.specialize_rays_house_fused_megakernel(
            self.target_arch,
            self.last_light_count,
            self.last_material_mask,
        );
        if mega.residency.spills_to_vram != 0 {
            return Err(RayBackendError::ReadbackFailed(format!(
                "Bobbin fused megakernel spilled {} regs to VRAM",
                mega.residency.spills_to_vram
            )));
        }
        let mut out = self.fallback.render_direct_lit_hdr(config)?;
        out.telemetry.backend_used = RayBackendKind::SexOsSatin;
        if let Some(reason) = &self.last_fallback_reason {
            out.telemetry.fallback_reason = Some(reason.clone());
        }
        Ok(out)
    }
}

/// Build an 80-byte-per-node `Cwbvh8` BVH8 over [`RelightableCausalSplat48`] 3-sigma rotated ellipsoid AABBs.
#[must_use]
pub fn build_relightable_splat_cwbvh8(
    splats: &[RelightableCausalSplat48],
) -> (Vec<Cwbvh8Node>, Vec<RelightableCausalSplat48>) {
    if splats.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let aabbs: Vec<Aabb3> = splats.iter().map(relight_splat_world_aabb).collect();
    let centroids: Vec<Vec3> = aabbs.iter().map(|b| b.centroid()).collect();
    let mut indices: Vec<usize> = (0..splats.len()).collect();
    let mut bvh2_nodes = Vec::with_capacity(splats.len() * 2);
    let root = build_splat_bvh2_recursive(
        &mut indices,
        0,
        splats.len(),
        &aabbs,
        &centroids,
        &mut bvh2_nodes,
    );
    let mut out_nodes = vec![Cwbvh8Node::default()];
    let mut out_splats = Vec::with_capacity(splats.len());
    collapse_splat_bvh2_to_cwbvh8(
        root,
        0,
        &bvh2_nodes,
        &indices,
        splats,
        &mut out_nodes,
        &mut out_splats,
    );
    (out_nodes, out_splats)
}

#[inline]
fn intersect_tri_bary(
    ro: Vec3,
    rd: Vec3,
    tri: &GpuPathTriangle,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
    let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
    let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = rd.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro - p0;
    let bu = f * s.dot(h);
    if !(0.0..=1.0).contains(&bu) {
        return None;
    }
    let q = s.cross(e1);
    let bv = f * rd.dot(q);
    if bv < 0.0 || bu + bv > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > t_min && t < t_max {
        Some((t, bu, bv))
    } else {
        None
    }
}

/// CPU parity ray query across [`GpuSceneSnapshot`] (used in driverless environments).
#[must_use]
pub fn trace_snapshot_cpu(snap: &GpuSceneSnapshot, ray: &RayQueryDesc) -> RayHitResult {
    let ro = Vec3::new(ray.origin_tmin[0], ray.origin_tmin[1], ray.origin_tmin[2]);
    let rd = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
    let t_min = ray.origin_tmin[3];
    let mut best_t = ray.dir_tmax[3];
    let any_hit = (ray.flags_mask_tag[0] & 1) != 0;
    let mut best: Option<(u32, u32, f32, f32, Vec3, u32)> = None;

    for (ii, inst) in snap.instances.iter().enumerate() {
        let mut local_ro = inst.world_to_local.transform_point(ro);
        let mut local_rd = inst.world_to_local.transform_vector(rd);
        let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
        if leaf_kind == HeterogeneousLeafKind::TetRestPoseFInv
            && let Some(tet) = snap.tet_rest_transforms.get(inst.tet_offset as usize)
            && let Some((tro, trd)) = tet.transform_ray(local_ro, local_rd)
        {
            local_ro = tro;
            local_rd = trd;
        }
        let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0;
        let start = inst.tri_offset as usize;
        let end = (start + inst.tri_count as usize).min(snap.cwbvh_tris.len());
        for (rel_ti, tri) in snap.cwbvh_tris[start..end].iter().enumerate() {
            if let Some((t, bu, bv)) = intersect_tri_bary(local_ro, local_rd, tri, t_min, best_t) {
                let bw = 1.0 - bu - bv;
                if use_omm
                    && let Some(&omm) = snap.cwbvh_omm_masks.get(inst.omm_offset as usize + rel_ti)
                    && !eval_software_omm_cpu(omm, [bw, bu, bv])
                {
                    continue;
                }
                let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
                let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
                let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
                let ln = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();
                let w2l_m3 = Mat3::from_cols(
                    Vec3::new(
                        inst.world_to_local.rows[0][0],
                        inst.world_to_local.rows[1][0],
                        inst.world_to_local.rows[2][0],
                    ),
                    Vec3::new(
                        inst.world_to_local.rows[0][1],
                        inst.world_to_local.rows[1][1],
                        inst.world_to_local.rows[2][1],
                    ),
                    Vec3::new(
                        inst.world_to_local.rows[0][2],
                        inst.world_to_local.rows[1][2],
                        inst.world_to_local.rows[2][2],
                    ),
                );
                let wn = (w2l_m3.transpose() * ln).normalize_or_zero();
                best_t = t;
                best = Some((ii as u32, rel_ti as u32, bu, bv, wn, inst.leaf_kind));
                if any_hit {
                    break;
                }
            }
        }
        if any_hit && best.is_some() {
            break;
        }
    }

    let Some((inst_slot, prim_idx, bu, bv, wn, leaf_kind)) = best else {
        return RayHitResult::miss();
    };
    let mat = snap.materials[snap.instances[inst_slot as usize].material_slot as usize];
    let world_p = ro + rd * best_t;
    RayHitResult {
        pos_t: [world_p.x, world_p.y, world_p.z, best_t],
        normal_inst: [wn.x, wn.y, wn.z, f32::from_bits(inst_slot)],
        bary_prim_leaf: [bu, bv, f32::from_bits(prim_idx), f32::from_bits(leaf_kind)],
        albedo_roughness: [
            mat.albedo_opacity[0],
            mat.albedo_opacity[1],
            mat.albedo_opacity[2],
            mat.pbr_params[0],
        ],
    }
}

fn render_direct_lit_cpu(snap: &GpuSceneSnapshot, config: &DirectLightingConfig) -> Vec<[f32; 4]> {
    let w = config.width.max(1);
    let h = config.height.max(1);
    let cam = &config.camera;
    let forward = (cam.target - cam.origin).normalize_or_zero();
    let right = forward.cross(cam.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let tan_half = (cam.fov_y_radians * 0.5).tan();
    let aspect = (w as f32) / (h as f32);
    let mut out = Vec::with_capacity((w * h) as usize);
    for py in 0..h {
        for px in 0..w {
            let u_ndc = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let v_ndc = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            let rd = (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                .normalize_or_zero();
            let hit = trace_snapshot_cpu(
                snap,
                &RayQueryDesc {
                    origin_tmin: [cam.origin.x, cam.origin.y, cam.origin.z, 1e-4],
                    dir_tmax: [rd.x, rd.y, rd.z, 1e6],
                    flags_mask_tag: [0, 0xFF, 0, py * w + px],
                },
            );
            if !hit.is_hit() {
                out.push([
                    config.ambient_sky[0],
                    config.ambient_sky[1],
                    config.ambient_sky[2],
                    1.0,
                ]);
                continue;
            }
            let inst_slot = hit.instance_slot() as usize;
            let mat = snap.materials[snap.instances[inst_slot].material_slot as usize];
            let wp = Vec3::new(hit.pos_t[0], hit.pos_t[1], hit.pos_t[2]);
            let mut wn = Vec3::new(hit.normal_inst[0], hit.normal_inst[1], hit.normal_inst[2]);
            if wn.dot(-rd) < 0.0 {
                wn = -wn;
            }
            let mut accum = Vec3::new(
                mat.emissive_power[0],
                mat.emissive_power[1],
                mat.emissive_power[2],
            ) + Vec3::new(
                mat.albedo_opacity[0] * config.ambient_sky[0],
                mat.albedo_opacity[1] * config.ambient_sky[1],
                mat.albedo_opacity[2] * config.ambient_sky[2],
            );
            for l in &snap.lights {
                let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
                let to_l = lp - wp;
                let d2 = to_l.length_squared().max(1e-4);
                let dist = d2.sqrt();
                let l_dir = to_l / dist;
                let ndotl = wn.dot(l_dir);
                if ndotl > 0.0 {
                    let s_ro = wp + wn * config.shadow_bias;
                    let occ = trace_snapshot_cpu(
                        snap,
                        &RayQueryDesc {
                            origin_tmin: [s_ro.x, s_ro.y, s_ro.z, config.shadow_bias],
                            dir_tmax: [
                                l_dir.x,
                                l_dir.y,
                                l_dir.z,
                                (dist - config.shadow_bias * 2.0).max(config.shadow_bias),
                            ],
                            flags_mask_tag: [1, 0xFF, 0, 0],
                        },
                    );
                    if !occ.is_hit() {
                        let alb = Vec3::new(
                            mat.albedo_opacity[0],
                            mat.albedo_opacity[1],
                            mat.albedo_opacity[2],
                        );
                        let rad =
                            Vec3::new(l.color_power[0], l.color_power[1], l.color_power[2]) / d2;
                        accum += (alb / std::f32::consts::PI) * ndotl * rad;
                    }
                }
            }
            out.push([accum.x, accum.y, accum.z, 1.0]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::scene_contract::{
        ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_CUTOUT_OMM, GPU_INSTANCE_MOVING_CASTER,
    };
    use bevy_math::Mat4;

    fn make_quad_tris(half_extent: f32, y: f32, normal: [f32; 3]) -> Vec<GpuPathTriangle> {
        vec![
            GpuPathTriangle {
                p0: [-half_extent, y, -half_extent, 1.0],
                p1: [half_extent, y, -half_extent, 1.0],
                p2: [half_extent, y, half_extent, 1.0],
                n0: [normal[0], normal[1], normal[2], 0.0],
                n1: [normal[0], normal[1], normal[2], 0.0],
                n2: [normal[0], normal[1], normal[2], 0.0],
                ..Default::default()
            },
            GpuPathTriangle {
                p0: [-half_extent, y, -half_extent, 1.0],
                p1: [half_extent, y, half_extent, 1.0],
                p2: [-half_extent, y, half_extent, 1.0],
                n0: [normal[0], normal[1], normal[2], 0.0],
                n1: [normal[0], normal[1], normal[2], 0.0],
                n2: [normal[0], normal[1], normal[2], 0.0],
                ..Default::default()
            },
        ]
    }

    fn fixture_camera() -> DirectLightingConfig {
        DirectLightingConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 2.2, 4.2),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: 50.0_f32.to_radians(),
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 4.0,
            },
            width: 32,
            height: 32,
            shadow_bias: 1e-3,
            ambient_sky: [0.01, 0.01, 0.01],
        }
    }

    #[inline]
    fn luma(px: [f32; 4]) -> f32 {
        0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
    }

    #[test]
    fn four_k_dispatch_and_128mib_bounds_are_respected() {
        let (wx, wy) = compute_image_dispatch_dims(3840, 2160);
        assert_eq!((wx, wy), (480, 270));
        assert!(wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);

        let (bx, by) = compute_2d_dispatch_dims(3840 * 2160, 64);
        assert!(bx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && by <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        assert!((bx as u64) * (by as u64) * 64 >= (3840 * 2160) as u64);
    }

    /// Runs the 3 Milestone-1 shadow fixtures on BOTH `Cwbvh8ComputeBackend` and `WgpuRayQueryBackend`
    /// on hardware Apple Silicon Metal, verifying lit-vs-occluded linear HDR values & backend identity.
    #[test]
    fn dual_backends_pass_all_3_milestone1_shadow_fixtures_on_metal() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut cwbvh_backend = Cwbvh8ComputeBackend::new(&rd);
        let mut rq_backend = WgpuRayQueryBackend::new(&rd);

        assert!(
            cwbvh_backend.is_hardware_accelerated(),
            "Cwbvh8ComputeBackend must run on hardware Metal"
        );
        assert_eq!(cwbvh_backend.kind(), RayBackendKind::ComputeCwbvh8);

        // On Apple Silicon Metal (`wgpu 30.0.2`), `EXPERIMENTAL_RAY_QUERY` should be supported!
        let rq_expected_kind = if rq_backend.is_ray_query_supported() {
            RayBackendKind::WgpuRayQuery
        } else {
            RayBackendKind::ComputeCwbvh8
        };
        assert_eq!(rq_backend.kind(), rq_expected_kind);
        println!(
            "[Milestone-1] Cwbvh8Compute={:?} (hw={}), WgpuRayQuery={:?} (rq_supported={}, fallback={:?})",
            cwbvh_backend.kind(),
            cwbvh_backend.is_hardware_accelerated(),
            rq_backend.kind(),
            rq_backend.is_ray_query_supported(),
            rq_backend.fallback_reason()
        );

        let cfg = fixture_camera();
        let center_idx = (cfg.height as usize / 2) * cfg.width as usize + (cfg.width as usize / 2);

        // --------------------------------------------------------------------
        // Fixture (a): Analytic Point Light + Moving Blocker
        // --------------------------------------------------------------------
        {
            let mut scene = GpuSceneContract::new();
            let floor_mesh = scene.alloc_mesh_id();
            let blocker_mesh = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let blocker_mat = scene.alloc_material_id();
            let floor_inst = scene.alloc_instance_id();
            let blocker_inst = scene.alloc_instance_id();
            let light_id = scene.alloc_light_id();

            scene.upsert_material(
                floor_mat,
                GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
            );
            scene.upsert_material(
                blocker_mat,
                GpuMaterialDesc::pbr([0.2, 0.2, 0.25], 0.7, 0.0),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_mesh,
                make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                blocker_mesh,
                make_quad_tris(0.8, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                blocker_inst,
                blocker_mesh,
                blocker_mat,
                Mat4::from_translation(Vec3::new(6.0, 1.8, 0.0)), // Off to side -> UNOCCLUDED
                GPU_INSTANCE_MOVING_CASTER,
            );
            scene.upsert_light(ContractLightEntry {
                id: light_id,
                light: RaysHouseLight {
                    pos_radius: [0.0, 3.6, 0.0, 0.1],
                    color_power: [32.0, 30.0, 28.0, 30.0],
                    dir_kind: [0.0, -1.0, 0.0, 0.0],
                },
                tri_vertices: None,
                source_instance: None,
            });

            let s0_c = cwbvh_backend.sync_scene(&mut scene).unwrap();
            let s0_r = rq_backend.sync_scene(&mut scene).unwrap();
            assert!(s0_c.blas_rebuilt && s0_r.blas_rebuilt);

            let out_lit_c = cwbvh_backend.render_direct_lit_hdr(&cfg).unwrap();
            let out_lit_r = rq_backend.render_direct_lit_hdr(&cfg).unwrap();
            assert_eq!(
                out_lit_c.telemetry.backend_used,
                RayBackendKind::ComputeCwbvh8
            );
            assert_eq!(out_lit_r.telemetry.backend_used, rq_expected_kind);

            // Second sync without changes: zero BLAS rebuilds & zero bytes uploaded!
            let s_noop = cwbvh_backend.sync_scene(&mut scene).unwrap();
            assert!(!s_noop.blas_rebuilt && !s_noop.tlas_updated && s_noop.bytes_uploaded == 0);

            // Move blocker directly between light (0, 3.6, 0) and floor center (0, 0, 0)
            // Must update TLAS ONLY with ZERO BLAS rebuilds!
            assert!(scene.set_instance_transform(
                blocker_inst,
                Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0))
            ));
            let s1_c = cwbvh_backend.sync_scene(&mut scene).unwrap();
            let s1_r = rq_backend.sync_scene(&mut scene).unwrap();
            assert!(!s1_c.blas_rebuilt && s1_c.tlas_updated);
            assert!(!s1_r.blas_rebuilt && s1_r.tlas_updated);

            let out_occ_c = cwbvh_backend.render_direct_lit_hdr(&cfg).unwrap();
            let out_occ_r = rq_backend.render_direct_lit_hdr(&cfg).unwrap();

            let lit_luma_c = luma(out_lit_c.linear_hdr_rgba32f[center_idx]);
            let occ_luma_c = luma(out_occ_c.linear_hdr_rgba32f[center_idx]);
            let lit_luma_r = luma(out_lit_r.linear_hdr_rgba32f[center_idx]);
            let occ_luma_r = luma(out_occ_r.linear_hdr_rgba32f[center_idx]);

            assert!(
                lit_luma_c > 0.35 && occ_luma_c < 0.03,
                "Cwbvh8 lit={lit_luma_c} occ={occ_luma_c}"
            );
            assert!(
                lit_luma_r > 0.35 && occ_luma_r < 0.03,
                "WgpuRayQuery lit={lit_luma_r} occ={occ_luma_r}"
            );
            assert!((lit_luma_c - lit_luma_r).abs() < 0.05);
            assert!((occ_luma_c - occ_luma_r).abs() < 0.01);
        }

        // --------------------------------------------------------------------
        // Fixture (b): Emissive Panel (No Point Lights)
        // --------------------------------------------------------------------
        {
            let mut scene = GpuSceneContract::new();
            let floor_mesh = scene.alloc_mesh_id();
            let panel_mesh = scene.alloc_mesh_id();
            let blocker_mesh = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let panel_mat = scene.alloc_material_id();
            let blocker_mat = scene.alloc_material_id();

            scene.upsert_material(
                floor_mat,
                GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
            );
            scene.upsert_material(
                panel_mat,
                GpuMaterialDesc::emissive([1.0, 0.9, 0.7], [14.0, 11.0, 8.0], 1.0),
            );
            scene.upsert_material(blocker_mat, GpuMaterialDesc::pbr([0.1, 0.1, 0.1], 0.9, 0.0));

            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_mesh,
                make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                panel_mesh,
                make_quad_tris(0.9, 0.0, [0.0, -1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                blocker_mesh,
                make_quad_tris(1.2, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));

            let floor_inst = scene.alloc_instance_id();
            let panel_inst = scene.alloc_instance_id();
            let blocker_inst = scene.alloc_instance_id();
            scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                panel_inst,
                panel_mesh,
                panel_mat,
                Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
                0,
            );
            scene.upsert_instance(
                blocker_inst,
                blocker_mesh,
                blocker_mat,
                Mat4::from_translation(Vec3::new(8.0, 1.5, 0.0)),
                GPU_INSTANCE_MOVING_CASTER,
            );
            let emitted_lights = scene.register_emissive_mesh_lights(panel_inst, [14.0, 11.0, 8.0]);
            assert_eq!(emitted_lights.len(), 2);

            cwbvh_backend.sync_scene(&mut scene).unwrap();
            rq_backend.sync_scene(&mut scene).unwrap();
            let lit_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let lit_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            scene.set_instance_transform(
                blocker_inst,
                Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)),
            );
            cwbvh_backend.sync_scene(&mut scene).unwrap();
            rq_backend.sync_scene(&mut scene).unwrap();
            let occ_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let occ_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            assert!(
                lit_c > 0.45 && occ_c < 0.03,
                "Emissive Cwbvh8 lit={lit_c} occ={occ_c}"
            );
            assert!(
                lit_r > 0.45 && occ_r < 0.03,
                "Emissive WgpuRayQuery lit={lit_r} occ={occ_r}"
            );
            assert!((lit_c - lit_r).abs() < 0.05);
        }

        // --------------------------------------------------------------------
        // Fixture (c): SoftwareOmm64 Alpha Cutout Shadow Filtering
        // --------------------------------------------------------------------
        {
            let build_omm_scene = |mask: SoftwareOmm64| {
                let mut scene = GpuSceneContract::new();
                let floor_mesh = scene.alloc_mesh_id();
                let leaf_mesh = scene.alloc_mesh_id();
                let floor_mat = scene.alloc_material_id();
                let leaf_mat = scene.alloc_material_id();
                scene.upsert_material(
                    floor_mat,
                    GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
                );
                scene.upsert_material(leaf_mat, GpuMaterialDesc::pbr([0.1, 0.5, 0.1], 0.6, 0.0));
                scene.upsert_mesh(ContractMeshAsset::from_triangles(
                    floor_mesh,
                    make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
                    None,
                ));
                let leaf_tris = make_quad_tris(1.0, 0.0, [0.0, 1.0, 0.0]);
                scene.upsert_mesh(ContractMeshAsset::from_triangles(
                    leaf_mesh,
                    leaf_tris,
                    Some(vec![mask, mask]),
                ));
                let fi = scene.alloc_instance_id();
                let li = scene.alloc_instance_id();
                scene.upsert_instance(fi, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
                // Placed directly between light (0, 3.6, 0) and floor center (0, 0, 0)
                scene.upsert_instance(
                    li,
                    leaf_mesh,
                    leaf_mat,
                    Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0)),
                    GPU_INSTANCE_CUTOUT_OMM,
                );
                let lid = scene.alloc_light_id();
                scene.upsert_light(ContractLightEntry {
                    id: lid,
                    light: RaysHouseLight {
                        pos_radius: [0.0, 3.6, 0.0, 0.1],
                        color_power: [32.0, 32.0, 32.0, 32.0],
                        dir_kind: [0.0, -1.0, 0.0, 0.0],
                    },
                    tri_vertices: None,
                    source_instance: None,
                });
                scene
            };

            let mut scene_transp = build_omm_scene(SoftwareOmm64::all_transparent());
            cwbvh_backend.sync_scene(&mut scene_transp).unwrap();
            rq_backend.sync_scene(&mut scene_transp).unwrap();
            let transp_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let transp_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            let mut scene_opaque = build_omm_scene(SoftwareOmm64::all_opaque());
            cwbvh_backend.sync_scene(&mut scene_opaque).unwrap();
            rq_backend.sync_scene(&mut scene_opaque).unwrap();
            let opaque_c = luma(
                cwbvh_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );
            let opaque_r = luma(
                rq_backend
                    .render_direct_lit_hdr(&cfg)
                    .unwrap()
                    .linear_hdr_rgba32f[center_idx],
            );

            assert!(
                transp_c > 0.35 && opaque_c < 0.03,
                "OMM Cwbvh8 transparent={transp_c} opaque={opaque_c}"
            );
            assert!(
                transp_r > 0.35 && opaque_r < 0.03,
                "OMM WgpuRayQuery transparent={transp_r} opaque={opaque_r}"
            );
            assert!((transp_c - transp_r).abs() < 0.05);
            assert!((opaque_c - opaque_r).abs() < 0.01);
            println!(
                "[Milestone-1 OMM] Cwbvh8(transp={transp_c:.4}, opaque={opaque_c:.4}) | WgpuRayQuery(transp={transp_r:.4}, opaque={opaque_r:.4})"
            );
        }
    }

    #[test]
    fn cwbvh8_tet_cage_f_inv_hits_deformed_mesh_without_blas_rebuild() {
        use crate::arbor_nanite_gpu::{TetCageDeformed, TetCageRestBind};

        let rd = WgpuRenderDevice::new_or_fallback();
        let mut backend = Cwbvh8ComputeBackend::new(&rd);

        let mut scene = GpuSceneContract::new();
        let mesh_id = scene.alloc_mesh_id();
        let mat_id = scene.alloc_material_id();
        let inst_id = scene.alloc_instance_id();

        let rest_cage = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        };
        // Quad resting at y = 0.0
        scene.upsert_material(mat_id, GpuMaterialDesc::pbr([0.5, 0.8, 0.5], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_tet_rest_pose(
            mesh_id,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            rest_cage,
            None,
        ));
        scene.upsert_instance(inst_id, mesh_id, mat_id, Mat4::IDENTITY, 0);

        let s0 = backend.sync_scene(&mut scene).unwrap();
        assert!(s0.blas_rebuilt);

        // Deform tet cage vertically by +2.5 m (NO BLAS rebuild!)
        let deformed_cage = TetCageDeformed {
            v: [
                [0.0, 2.5, 0.0, 1.0],
                [1.0, 2.5, 0.0, 1.0],
                [0.0, 3.5, 0.0, 1.0],
                [0.0, 2.5, 1.0, 1.0],
            ],
        };
        assert!(scene.set_instance_tet_deformed(inst_id, deformed_cage));
        let s1 = backend.sync_scene(&mut scene).unwrap();
        assert!(!s1.blas_rebuilt && s1.tlas_updated);

        let hits = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 5.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 100.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(hits[0].is_hit());
        assert!(
            (hits[0].pos_t[1] - 2.5).abs() < 1e-3,
            "expected deformed hit at y=2.5 via F^-1 without BLAS rebuild, got y={}",
            hits[0].pos_t[1]
        );

        // Also verify WgpuRayQueryBackend::trace_rays on an opaque mesh
        let mut rq_backend = WgpuRayQueryBackend::new(&rd);
        let mut static_scene = GpuSceneContract::new();
        let m2 = static_scene.alloc_mesh_id();
        let mat2 = static_scene.alloc_material_id();
        let i2 = static_scene.alloc_instance_id();
        static_scene.upsert_material(mat2, GpuMaterialDesc::pbr([0.8, 0.4, 0.2], 0.5, 0.0));
        static_scene.upsert_mesh(ContractMeshAsset::from_triangles(
            m2,
            make_quad_tris(2.0, 1.25, [0.0, 1.0, 0.0]),
            None,
        ));
        static_scene.upsert_instance(i2, m2, mat2, Mat4::IDENTITY, 0);
        rq_backend.sync_scene(&mut static_scene).unwrap();
        let rq_hits = rq_backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [0.0, 5.0, 0.0, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 100.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(rq_hits[0].is_hit());
        assert!((rq_hits[0].pos_t[1] - 1.25).abs() < 1e-3);
    }

    #[test]
    fn raytraced_causal_gaussian_splats_cast_shadows_and_reflect_on_metal() {
        use crate::PerspectiveCamera3D;
        use crate::gaussian_causal_splats::{
            CausalFieldUniforms, CausalGaussianSplatPipeline, CausalMaterialKind, CausalSplatAnchor,
        };
        use bevy_math::Quat;

        let rd = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = rd.device().zip(rd.queue()) else {
            assert!(!cfg!(target_os = "macos"), "Metal hardware required");
            return;
        };
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        assert!(backend.is_hardware_accelerated());

        // Glossy metallic floor at y=0, overhead point light at (0, 4.0, 0)
        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let floor_inst = scene.alloc_instance_id();
        let light_id = scene.alloc_light_id();

        scene.upsert_material(
            floor_mat,
            GpuMaterialDesc::pbr([0.85, 0.85, 0.88], 0.12, 0.20),
        );
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad_tris(5.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light_id,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.0, 0.0, 0.15],
                color_power: [45.0, 42.0, 40.0, 40.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        backend.sync_scene(&mut scene).unwrap();

        let cfg = DirectLightingConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 1.6, 3.6),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: 45.0_f32.to_radians(),
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 3.6,
            },
            width: 32,
            height: 32,
            shadow_bias: 1e-3,
            ambient_sky: [0.01, 0.01, 0.015],
        };
        let center_idx = (cfg.height as usize / 2) * cfg.width as usize + (cfg.width as usize / 2);

        // 1. Baseline unoccluded glossy floor (no splats)
        let out_lit = backend.render_direct_lit_hdr(&cfg).unwrap();
        let lit_luma = luma(out_lit.linear_hdr_rgba32f[center_idx]);
        assert!(
            lit_luma > 0.25,
            "expected lit glossy floor luma > 0.25, got {lit_luma}"
        );

        // 2. Advect CausalGaussianSplats on Metal under wind/gravity so they move between light & floor,
        //    pack via CausalSplatBvhBridge (WGSL_PACK_RELEASABLE_CAUSAL_SPLATS), and sync into BVH8
        let splat_pipe = CausalGaussianSplatPipeline::new(device);
        let mut bridge = CausalSplatBvhBridge::new(device);

        // Place splat cluster slightly left of center and advect +X into (0, 2.0, 0) to occlude center shadow ray
        let mut seed_splats = Vec::new();
        let mut anchors = Vec::new();
        for iz in -1..=1 {
            for ix in -1..=1 {
                let p = Vec3::new(-0.35 + ix as f32 * 0.25, 2.0, iz as f32 * 0.25);
                seed_splats.push(CausalGaussianSplat::new(
                    p,
                    Vec3::new(7.0, 0.0, 0.0),
                    Vec3::new(0.45, 0.35, 0.45),
                    Quat::IDENTITY,
                    [0.2, 0.75, 0.25],
                    0.96,
                    CausalMaterialKind::Foliage,
                    0.85,
                    0.1,
                    0.1,
                ));
                anchors.push(CausalSplatAnchor::free());
            }
        }
        let field_u = CausalFieldUniforms {
            dt: 0.05,
            time: 0.1,
            splat_count: seed_splats.len() as u32,
            shockwave_count: 0,
            wind_dir_gust: [7.0, 0.0, 0.0, 0.0],
            wind_vortex_center_omega: [0.0, 0.0, 0.0, 0.0],
            fluid_current_vel_level: [0.0, 0.0, 0.0, -10.0],
            gravity_stretch: [0.0, 0.0, 0.0, 0.05],
            scale_clamp: [0.1, 1.5, 2.0, 0.0],
            ..Default::default()
        };
        let mut pcam = PerspectiveCamera3D::new(cfg.camera.origin, 45.0, 1.0);
        pcam.look_at(cfg.camera.target, Vec3::Y);
        let advected = splat_pipe
            .execute_frame(
                device,
                queue,
                &seed_splats,
                &anchors,
                &field_u,
                &pcam,
                32,
                32,
            )
            .expect("GPU splat advection must succeed");
        // Verify splats actually advected +X toward x=0
        let avg_x = advected
            .advected_splats
            .iter()
            .map(|s| s.position().x)
            .sum::<f32>()
            / advected.advected_splats.len() as f32;
        assert!(
            avg_x > -0.1,
            "splats must advect toward x=0, got avg_x={avg_x}"
        );

        let pack_u = CausalSplatBvhPackUniforms::from_cameras(
            &pcam,
            &pcam,
            cfg.width,
            cfg.height,
            advected.advected_splats.len() as u32,
            field_u.dt,
        );
        backend
            .sync_causal_splats_with_bridge(&mut bridge, &advected.advected_splats, &pack_u)
            .expect("BVH8 splat sync must succeed");

        let out_occ = backend.render_direct_lit_hdr(&cfg).unwrap();
        let occ_luma = luma(out_occ.linear_hdr_rgba32f[center_idx]);
        assert!(
            occ_luma < lit_luma * 0.5,
            "advected RelightableCausalSplat48 BVH8 must cast real RT shadow (occ={occ_luma:.4} vs lit={lit_luma:.4})"
        );

        // 3. Verify Beer-Lambert partial transmittance with a semi-transparent Smoke splat (opacity = 0.45)
        let smoke_splat = vec![RelightableCausalSplat48::new(
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.65, 0.4, 0.65),
            0.45,
            [0.5, 0.5, 0.55],
            Vec3::Y,
            0.9,
            0.0,
            0.0,
            0.0,
            0,
            [0.0, 0.0, 0.0],
            0,
            0,
            CausalMaterialKind::Smoke,
        )];
        backend
            .sync_relightable_causal_splats(&smoke_splat)
            .unwrap();
        let out_semi = backend.render_direct_lit_hdr(&cfg).unwrap();
        let semi_luma = luma(out_semi.linear_hdr_rgba32f[center_idx]);
        assert!(
            semi_luma > occ_luma + 0.05 && semi_luma < lit_luma * 0.85,
            "semi-transparent Smoke splat must transmit partial Beer-Lambert attenuation (occ={occ_luma:.4}, semi={semi_luma:.4}, lit={lit_luma:.4})"
        );

        // 4. Verify glossy reflection: place a bright glowing red/orange RelightableCausalSplat48
        //    along the floor center's reflection vector: cam=(0,1.6,3.6) -> floor=(0,0,0) -> refl_dir = normalize(0, 1.6, -3.6)
        //    At t_refl = 2.0 along refl_dir, position = (0, 0.81, -1.83), completely outside the overhead shadow cone!
        let refl_dir = Vec3::new(0.0, 1.6, -3.6).normalize();
        let refl_pos = refl_dir * 2.0;
        let refl_splat = vec![RelightableCausalSplat48::new(
            refl_pos,
            Quat::IDENTITY,
            Vec3::new(0.7, 0.7, 0.7),
            0.95,
            [1.0, 0.15, 0.05],
            -refl_dir,
            0.35,
            0.0,
            0.2,
            0.0,
            0,
            [6.0, 0.6, 0.1],
            0,
            0,
            CausalMaterialKind::Debris,
        )];
        backend.sync_relightable_causal_splats(&refl_splat).unwrap();
        let out_refl = backend.render_direct_lit_hdr(&cfg).unwrap();
        let lit_r = out_lit.linear_hdr_rgba32f[center_idx][0];
        let refl_r = out_refl.linear_hdr_rgba32f[center_idx][0];
        assert!(
            refl_r > lit_r + 0.4,
            "glossy floor must reflect RelightableCausalSplat48 red radiance (refl_r={refl_r:.4} vs baseline_r={lit_r:.4})"
        );

        // 5. Verify trace_rays hits RelightableCausalSplat48 BVH8 leaf directly
        let splat_rays = backend
            .trace_rays(&[RayQueryDesc {
                origin_tmin: [refl_pos.x, refl_pos.y + 3.0, refl_pos.z, 1e-4],
                dir_tmax: [0.0, -1.0, 0.0, 20.0],
                flags_mask_tag: [0, 0xFF, 0, 0],
            }])
            .unwrap();
        assert!(
            splat_rays[0].is_hit(),
            "trace_rays must intersect RelightableCausalSplat48 BVH8"
        );
        assert_eq!(
            splat_rays[0].bary_prim_leaf[3].to_bits(),
            1,
            "expected LEAF_GAUSSIAN_SPLAT_48"
        );
        println!(
            "[Moonshot-4 RT Splats on Metal] lit_luma={lit_luma:.4} occ_luma={occ_luma:.4} semi_luma={semi_luma:.4} | glossy_refl_red: base={lit_r:.4} -> refl={refl_r:.4}"
        );
    }

    fn make_sexos_satin_test_scene() -> GpuSceneContract {
        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let floor_inst = scene.alloc_instance_id();
        let light_id = scene.alloc_light_id();
        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.8, 0.75, 0.7], 0.6, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light_id,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.0, 0.0, 0.25],
                color_power: [1.0, 0.95, 0.9, 12.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        scene
    }

    #[test]
    fn sexos_satin_backend_persistent_gpfifo_zero_syscalls_and_hdr_parity() {
        let device = WgpuRenderDevice::new_or_fallback();
        let mut scene = make_sexos_satin_test_scene();
        let cfg = DirectLightingConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 1.5, 4.0),
                target: Vec3::new(0.0, 0.5, 0.0),
                up: Vec3::Y,
                fov_y_radians: std::f32::consts::FRAC_PI_3,
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 4.0,
            },
            width: 32,
            height: 32,
            shadow_bias: 1e-3,
            ambient_sky: [0.03, 0.04, 0.06],
        };

        let mut satin = SexOsSatinBackend::new(&device);
        assert_eq!(satin.kind(), RayBackendKind::SexOsSatin);
        let sync = satin.sync_scene(&mut scene).unwrap();
        assert_eq!(sync.backend_used, RayBackendKind::SexOsSatin);
        assert_eq!(
            satin
                .last_megakernel()
                .expect("fused megakernel")
                .residency
                .spills_to_vram,
            0
        );

        let out_satin = satin.render_direct_lit_hdr(&cfg).unwrap();
        assert_eq!(out_satin.telemetry.backend_used, RayBackendKind::SexOsSatin);
        assert_eq!(satin.total_syscalls_invoked(), 0);
        assert_eq!(satin.total_frames_submitted(), 1);
        let receipt = satin.last_submit_receipt().expect("GPFIFO submit receipt");
        assert_eq!(receipt.syscalls_invoked, 0);
        assert_eq!(receipt.total_dispatches, 6);
        assert_eq!(receipt.tensor_core_dispatches, 2);
        assert_eq!(satin.last_qmds().len(), 6);
        assert!(out_satin.telemetry.fallback_reason.is_some());

        // Second frame hits Bobbin warm cache with 0 PSO hitches and 0 syscalls
        let hitches_before = satin.specializer().pso_hitches;
        let _out2 = satin.render_direct_lit_hdr(&cfg).unwrap();
        assert_eq!(satin.specializer().pso_hitches, hitches_before);
        assert_eq!(satin.total_syscalls_invoked(), 0);
        assert_eq!(satin.total_frames_submitted(), 2);

        // HDR parity against Cwbvh8ComputeBackend
        let mut ref_backend = Cwbvh8ComputeBackend::new(&device);
        let mut scene2 = make_sexos_satin_test_scene();
        let _ = ref_backend.sync_scene(&mut scene2).unwrap();
        let out_ref = ref_backend.render_direct_lit_hdr(&cfg).unwrap();
        assert_eq!(
            out_satin.linear_hdr_rgba32f.len(),
            out_ref.linear_hdr_rgba32f.len()
        );
        let max_diff = out_satin
            .linear_hdr_rgba32f
            .iter()
            .zip(out_ref.linear_hdr_rgba32f.iter())
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "SexOsSatin HDR parity mismatch: {max_diff}"
        );
    }

    #[test]
    fn async_readback_ring3_wraparound_and_nonblocking_empty_state() {
        let mut ring = AsyncReadbackRing3::new();
        assert_eq!(ring.write_cursor(), 0);
        assert_eq!(ring.in_flight_count(), 0);
        // Empty ring returns None immediately without blocking.
        assert_eq!(ring.test_complete_and_poll(None), None);

        // Fill all 3 slots and verify cursor wraps cleanly modulo 3.
        assert_eq!(ring.test_enqueue_slot(10), Some(0));
        assert_eq!(ring.test_enqueue_slot(11), Some(1));
        assert_eq!(ring.test_enqueue_slot(12), Some(2));
        assert_eq!(ring.write_cursor(), 0);
        assert_eq!(ring.in_flight_count(), 3);

        // Fourth enqueue while all 3 slots are busy is skipped non-blockingly.
        assert_eq!(ring.test_enqueue_slot(13), None);
        assert_eq!(ring.total_skipped_busy(), 1);
        assert_eq!(ring.test_complete_and_poll(None), None);

        // Complete slot 0, recycle, and wrap around for frame 14 -> slot 0 again.
        assert_eq!(ring.test_complete_and_poll(Some(0)), Some(10));
        assert_eq!(ring.in_flight_count(), 2);
        assert_eq!(ring.test_enqueue_slot(14), Some(0));
        assert_eq!(ring.write_cursor(), 1);
        assert_eq!(ring.in_flight_count(), 3);

        // Drain remaining slots and verify newest frame tag wins and counts match.
        assert_eq!(ring.test_complete_and_poll(Some(1)), Some(11));
        assert_eq!(ring.test_complete_and_poll(Some(2)), Some(12));
        assert_eq!(ring.test_complete_and_poll(Some(0)), Some(14));
        assert_eq!(ring.in_flight_count(), 0);
        assert_eq!(ring.total_enqueued(), 4);
        assert_eq!(ring.total_completed(), 4);
        assert_eq!(ring.test_complete_and_poll(None), None);
    }

    #[test]
    fn incremental_blas_cache_and_dual_rate_tlas_avoid_full_rebuilds() {
        use super::super::scene_contract::ContractMeshAsset;

        // 1. Verify deterministic FNV-1a geometry hashing over vertex/index bit patterns.
        let base_pos = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let base_idx = [0u32, 1, 2];
        let h0 = compute_mesh_geometry_hash(&base_pos, &base_idx);
        let h1 = compute_mesh_geometry_hash(&base_pos, &base_idx);
        assert_eq!(h0, h1, "geometry hash must be deterministic");
        let moved_pos = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let h2 = compute_mesh_geometry_hash(&moved_pos, &base_idx);
        assert_ne!(h0, h2, "vertex change must alter geometry hash");
        let reordered_idx = [0u32, 2, 1];
        let h3 = compute_mesh_geometry_hash(&base_pos, &reordered_idx);
        assert_ne!(h0, h3, "index change must alter geometry hash");

        // 2. Verify DualRateTlasState separates static vs dynamic dirty slots.
        let mut tlas_state = DualRateTlasState::new();
        assert!(!tlas_state.needs_tlas_update());
        tlas_state.mark_instance_dirty(7, false);
        tlas_state.mark_instance_dirty(2, false);
        tlas_state.mark_instance_dirty(7, false); // deduplicated
        assert!(!tlas_state.static_dirty);
        assert_eq!(tlas_state.dirty_dynamic_slots, vec![2, 7]);
        assert!(tlas_state.needs_tlas_update());
        tlas_state.mark_instance_dirty(0, true);
        let st = tlas_state.stats();
        assert!(st.static_dirty);
        assert_eq!(st.dirty_dynamic_count, 2);
        assert_eq!(st.static_slots_touched, 1);
        assert_eq!(st.total_dynamic_marks, 3);
        assert_eq!(st.total_static_marks, 1);
        tlas_state.clear_frame_dirty();
        assert!(!tlas_state.needs_tlas_update());
        let st_after = tlas_state.stats();
        assert_eq!(st_after.last_dirty_dynamic_count, 2);
        assert_eq!(st_after.total_flushes, 1);

        // 3. Verify incremental content-addressed BLAS reuse across struct_changed edits.
        let device = WgpuRenderDevice::new_or_fallback();
        let mut rq_backend = WgpuRayQueryBackend::new(&device);
        let mut cwbvh_backend = Cwbvh8ComputeBackend::new(&device);

        let mut scene = GpuSceneContract::new();
        let mat_id = scene.alloc_material_id();
        scene.upsert_material(mat_id, GpuMaterialDesc::pbr([0.7, 0.7, 0.7], 0.5, 0.0));

        let make_tri = |x_off: f32, y_top: f32| {
            vec![GpuPathTriangle {
                p0: [x_off, 0.0, 0.0, 1.0],
                p1: [x_off + 1.0, 0.0, 0.0, 1.0],
                p2: [x_off, y_top, 0.0, 1.0],
                n0: [0.0, 0.0, 1.0, 0.0],
                n1: [0.0, 0.0, 1.0, 0.0],
                n2: [0.0, 0.0, 1.0, 0.0],
                ..Default::default()
            }]
        };

        let mut mesh_ids = Vec::new();
        let mut inst_ids = Vec::new();
        for i in 0..4 {
            let mid = scene.alloc_mesh_id();
            let iid = scene.alloc_instance_id();
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                mid,
                make_tri(i as f32 * 3.0, 1.0),
                None,
            ));
            scene.upsert_instance(iid, mid, mat_id, bevy_math::Mat4::IDENTITY, 0);
            mesh_ids.push(mid);
            inst_ids.push(iid);
        }

        // Initial sync builds all 4 BLAS entries and populates all 4 TLAS slots.
        let _ = rq_backend.sync_scene(&mut scene).unwrap();
        let _ = cwbvh_backend.sync_scene(&mut scene).unwrap();
        assert_eq!(rq_backend.last_blas_rebuilt_count(), 4);
        assert_eq!(rq_backend.last_blas_reused_count(), 0);
        assert_eq!(rq_backend.last_tlas_patched_slots(), 4);
        assert_eq!(cwbvh_backend.last_blas_rebuilt_count(), 4);
        assert_eq!(cwbvh_backend.last_blas_reused_count(), 0);
        assert_eq!(cwbvh_backend.last_tlas_patched_slots(), 4);

        // Editing 1 mesh out of 4 must rebuild <= 1 BLAS and reuse the 3 unchanged ones.
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh_ids[1],
            make_tri(3.0, 2.5),
            None,
        ));
        let _ = rq_backend.sync_scene(&mut scene).unwrap();
        let _ = cwbvh_backend.sync_scene(&mut scene).unwrap();
        assert!(
            rq_backend.last_blas_rebuilt_count() <= 1,
            "expected <= 1 BLAS rebuild, got {}",
            rq_backend.last_blas_rebuilt_count()
        );
        assert_eq!(rq_backend.last_blas_rebuilt_count(), 1);
        assert_eq!(rq_backend.last_blas_reused_count(), 3);
        assert_eq!(cwbvh_backend.last_blas_rebuilt_count(), 1);
        assert_eq!(cwbvh_backend.last_blas_reused_count(), 3);

        // Transform-only edit on 1 instance out of 4 must rebuild 0 BLAS entries
        // and incrementally patch strictly 1 TLAS slot (leaving the other 3 untouched).
        assert!(scene.set_instance_transform(
            inst_ids[2],
            bevy_math::Mat4::from_translation(bevy_math::Vec3::new(0.0, 1.5, 0.0)),
        ));
        let _ = rq_backend.sync_scene(&mut scene).unwrap();
        let _ = cwbvh_backend.sync_scene(&mut scene).unwrap();
        assert_eq!(rq_backend.last_blas_rebuilt_count(), 0);
        assert_eq!(rq_backend.last_tlas_patched_slots(), 1);
        assert_eq!(cwbvh_backend.last_blas_rebuilt_count(), 0);
        assert_eq!(cwbvh_backend.last_tlas_patched_slots(), 1);
    }

    #[test]
    fn tlas_bvh2_matches_linear_scan_and_culls_instances() {
        assert_eq!(std::mem::size_of::<TlasBvh2Node>(), 32);

        // Build a 256-instance 8x8x4 3D grid with deterministic non-overlapping world AABBs.
        const COUNT: usize = 256;
        let mut instances = Vec::with_capacity(COUNT);
        let mut world_bounds = Vec::with_capacity(COUNT);
        for z in 0..4usize {
            for y in 0..8usize {
                for x in 0..8usize {
                    let cx = x as f32 * 4.0;
                    let cy = y as f32 * 4.0;
                    let cz = z as f32 * 4.0;
                    let half = 0.75f32;
                    world_bounds.push([
                        [cx - half, cy - half, cz - half],
                        [cx + half, cy + half, cz + half],
                    ]);
                    instances.push(GpuInstanceRecord::default());
                }
            }
        }

        let nodes = build_tlas_bvh2(&instances, &world_bounds);
        assert_eq!(nodes.len(), COUNT * 2 - 1);
        assert!(!nodes[0].is_leaf());

        // Determinism check: second build yields bit-identical nodes.
        let nodes_again = build_tlas_bvh2(&instances, &world_bounds);
        assert_eq!(
            bytemuck::cast_slice::<TlasBvh2Node, u8>(&nodes),
            bytemuck::cast_slice::<TlasBvh2Node, u8>(&nodes_again)
        );

        let mut total_linear_tests: u64 = 0;
        let mut total_bvh2_tests: u64 = 0;
        let mut total_hits: u64 = 0;

        // Cast 192 rays covering direct hits, oblique diagonals, and open misses.
        let mut rays = Vec::with_capacity(192);
        for i in 0..64usize {
            let x = (i % 8) as f32 * 4.0;
            let y = (i / 8) as f32 * 4.0;
            rays.push(([x, y, -10.0], [0.0, 0.0, 1.0], 100.0));
        }
        for i in 0..64usize {
            let x = (i % 8) as f32 * 4.0 + 2.0; // between columns -> misses
            let y = (i / 8) as f32 * 4.0 + 2.0;
            rays.push(([x, y, -10.0], [0.0, 0.0, 1.0], 100.0));
        }
        for i in 0..64usize {
            let y = (i % 8) as f32 * 4.0;
            let z = (i / 8 % 4) as f32 * 4.0;
            let dy = ((i % 5) as f32 - 2.0) * 0.05;
            let len = (1.0f32 + dy * dy).sqrt();
            rays.push(([-8.0, y, z], [1.0 / len, dy / len, 0.0], 100.0));
        }

        for &(origin, dir, t_max) in &rays {
            let inv_dir = [
                if dir[0].abs() > 1e-12 {
                    1.0 / dir[0]
                } else {
                    1e12_f32.copysign(dir[0])
                },
                if dir[1].abs() > 1e-12 {
                    1.0 / dir[1]
                } else {
                    1e12_f32.copysign(dir[1])
                },
                if dir[2].abs() > 1e-12 {
                    1.0 / dir[2]
                } else {
                    1e12_f32.copysign(dir[2])
                },
            ];

            // Reference linear O(N_inst) scan.
            let mut lin_best_t = t_max;
            let mut lin_best_inst: Option<u32> = None;
            for (idx, b) in world_bounds.iter().enumerate() {
                total_linear_tests += 1;
                if let Some(t_hit) = tlas_ray_aabb_hit_t(origin, inv_dir, b[0], b[1], lin_best_t) {
                    if t_hit < lin_best_t
                        || ((t_hit - lin_best_t).abs() <= 1e-6
                            && lin_best_inst.is_none_or(|prev| (idx as u32) < prev))
                    {
                        lin_best_t = t_hit;
                        lin_best_inst = Some(idx as u32);
                    }
                }
            }

            // Hierarchical TlasBvh2 traversal.
            let mut bvh_best_t = t_max;
            let mut bvh_best_inst: Option<u32> = None;
            let (_visited, leaves_tested) =
                traverse_tlas_bvh2(&nodes, origin, dir, t_max, |inst_idx, cur_t| {
                    let b = world_bounds[inst_idx as usize];
                    if let Some(t_hit) = tlas_ray_aabb_hit_t(origin, inv_dir, b[0], b[1], cur_t) {
                        if t_hit < bvh_best_t
                            || ((t_hit - bvh_best_t).abs() <= 1e-6
                                && bvh_best_inst.is_none_or(|prev| inst_idx < prev))
                        {
                            bvh_best_t = t_hit;
                            bvh_best_inst = Some(inst_idx);
                        }
                    }
                    bvh_best_t
                });
            total_bvh2_tests += u64::from(leaves_tested);

            if lin_best_inst.is_some() {
                total_hits += 1;
            }
            assert_eq!(
                bvh_best_inst, lin_best_inst,
                "TlasBvh2 hit instance mismatch for ray origin={origin:?} dir={dir:?}"
            );
            assert!(
                (bvh_best_t - lin_best_t).abs() < 1e-5,
                "TlasBvh2 hit distance mismatch: {bvh_best_t} vs {lin_best_t}"
            );
        }

        assert!(
            total_hits > 64,
            "expected substantial hits, got {total_hits}"
        );
        assert!(
            total_linear_tests >= total_bvh2_tests * 4,
            "expected >= 4x fewer instance tests: linear={total_linear_tests}, bvh2={total_bvh2_tests}"
        );
    }

    #[test]
    fn tlas_bvh2_degenerate_128_chain_never_overflows_stack() {
        const COUNT: usize = 128;
        let mut world_bounds = Vec::with_capacity(COUNT);
        // Exponentially spaced X positions cause 8-bin SAH to peel off 1 instance per level
        // (depth 127 without a depth cap, overflowing traverse_tlas_bvh2's [0u32; 64] stack).
        for i in 0..COUNT {
            let x = 1.5_f32.powi(i as i32);
            let half = 0.25_f32;
            world_bounds.push([[x - half, -half, -half], [x + half, half, half]]);
        }

        let nodes = build_tlas_bvh2_from_bounds(&world_bounds);
        assert_eq!(nodes.len(), COUNT * 2 - 1);

        // Verify tree depth <= 60 (stack peak <= 62 < 64) and all 128 leaves are reachable.
        let mut stack = vec![(0u32, 0usize)];
        let mut max_depth = 0usize;
        let mut seen_leaves = vec![false; COUNT];
        while let Some((idx, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);
            let node = nodes[idx as usize];
            if node.is_leaf() {
                let inst = node.leaf_instance_index() as usize;
                assert!(!seen_leaves[inst], "duplicate leaf instance {inst}");
                seen_leaves[inst] = true;
            } else {
                stack.push((node.left_child(), depth + 1));
                stack.push((node.right_child(), depth + 1));
            }
        }
        assert!(
            max_depth <= 60,
            "TlasBvh2 exceeded depth cap: max_depth={max_depth}"
        );
        assert!(
            seen_leaves.iter().all(|&s| s),
            "TlasBvh2 dropped one or more instances"
        );

        // Cast rays hitting every single instance and verify exact parity with linear scan.
        for target_idx in 0..COUNT {
            let b = world_bounds[target_idx];
            let cx = 0.5 * (b[0][0] + b[1][0]);
            let origin = [cx, 0.0, -5.0];
            let dir = [0.0, 0.0, 1.0];
            let t_max = 100.0;
            let inv_dir = [1e12_f32, 1e12_f32, 1.0];

            let mut lin_best_t = t_max;
            let mut lin_best_inst: Option<u32> = None;
            for (idx, wb) in world_bounds.iter().enumerate() {
                if let Some(t_hit) = tlas_ray_aabb_hit_t(origin, inv_dir, wb[0], wb[1], lin_best_t)
                    && (t_hit < lin_best_t
                        || ((t_hit - lin_best_t).abs() <= 1e-6
                            && lin_best_inst.is_none_or(|prev| (idx as u32) < prev)))
                {
                    lin_best_t = t_hit;
                    lin_best_inst = Some(idx as u32);
                }
            }

            let mut bvh_best_t = t_max;
            let mut bvh_best_inst: Option<u32> = None;
            let _ = traverse_tlas_bvh2(&nodes, origin, dir, t_max, |inst_idx, cur_t| {
                let wb = world_bounds[inst_idx as usize];
                if let Some(t_hit) = tlas_ray_aabb_hit_t(origin, inv_dir, wb[0], wb[1], cur_t)
                    && (t_hit < bvh_best_t
                        || ((t_hit - bvh_best_t).abs() <= 1e-6
                            && bvh_best_inst.is_none_or(|prev| inst_idx < prev)))
                {
                    bvh_best_t = t_hit;
                    bvh_best_inst = Some(inst_idx);
                }
                bvh_best_t
            });

            assert_eq!(
                bvh_best_inst, lin_best_inst,
                "degenerate chain hit mismatch for target instance {target_idx}"
            );
            assert!(
                (bvh_best_t - lin_best_t).abs() < 1e-5,
                "degenerate chain distance mismatch for target instance {target_idx}: {bvh_best_t} vs {lin_best_t}"
            );
        }
    }

    #[test]
    fn cwbvh8_resident_dispatch_caches_bind_group_zero_steady_rebuilds() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        assert!(
            backend.is_hardware_accelerated(),
            "Cwbvh8ComputeBackend must run on hardware Metal"
        );
        assert_eq!(backend.bind_group_rebuilds(), 0);

        let mut scene = GpuSceneContract::new();
        let mesh_id = scene.alloc_mesh_id();
        let mat_id = scene.alloc_material_id();
        let inst_id = scene.alloc_instance_id();
        let light_id = scene.alloc_light_id();
        scene.upsert_material(mat_id, GpuMaterialDesc::pbr([0.8, 0.7, 0.6], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh_id,
            make_quad_tris(2.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(inst_id, mesh_id, mat_id, Mat4::IDENTITY, 0);
        scene.upsert_light(ContractLightEntry {
            id: light_id,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.0, 1.0, 0.15],
                color_power: [20.0, 19.0, 18.0, 20.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        backend.sync_scene(&mut scene).unwrap();

        let mut cfg = fixture_camera();
        for frame in 0..3 {
            let telem = backend.dispatch_direct_lit_resident(&cfg).unwrap();
            assert!(telem.hardware_gpu, "frame {frame} must run on hardware GPU");
            assert_eq!(
                backend.bind_group_rebuilds(),
                1,
                "frame {frame}: expected exactly 1 bind group build and 0 steady-state rebuilds"
            );
        }

        // Growing the output resolution reallocates `hdr_buf`, invalidating the cache once.
        cfg.width = 256;
        cfg.height = 256;
        backend.dispatch_direct_lit_resident(&cfg).unwrap();
        assert_eq!(backend.bind_group_rebuilds(), 2);
        backend.dispatch_direct_lit_resident(&cfg).unwrap();
        assert_eq!(backend.bind_group_rebuilds(), 2);
    }

    #[test]
    fn backend_hploc_opt_in_builder_improves_sah_and_runs_morton_on_metal() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        assert_eq!(backend.bvh_builder(), BvhBuilderKind::Default);
        assert_eq!(backend.hploc_pipeline_compiles(), 0);

        // Empty geometry edge case under both builders.
        let (empty_nodes, empty_tris, empty_report) = backend.build_blas_bvh2(&[]);
        assert!(empty_nodes.is_empty());
        assert!(empty_tris.is_empty());
        assert_eq!(empty_report.prim_count, 0);
        assert_eq!(empty_report.node_count, 0);

        // Deterministic 256-triangle scene matching gpu_hploc's SAH benchmark distribution.
        let mut tris = Vec::with_capacity(256);
        let mut state: u32 = 0x9e37_79b9;
        let mut next_f = || -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32)
        };
        for _ in 0..256 {
            let cx = (next_f() - 0.5) * 40.0;
            let cy = (next_f() - 0.5) * 20.0;
            let cz = (next_f() - 0.5) * 40.0;
            let hx = 0.15 + next_f() * 0.85;
            let hy = 0.15 + next_f() * 0.85;
            let hz = 0.15 + next_f() * 0.85;
            tris.push(GpuPathTriangle {
                p0: [cx - hx, cy - hy, cz - hz, 1.0],
                p1: [cx + hx, cy - hy, cz + hz, 1.0],
                p2: [cx - hx, cy + hy, cz + hz, 1.0],
                ..Default::default()
            });
        }

        // Default builder baseline.
        let (default_nodes, _default_tris, default_report) = backend.build_blas_bvh2(&tris);
        assert_eq!(default_report.builder_used, BvhBuilderKind::Default);
        assert_eq!(default_report.sah_delta, 0.0);
        assert!(!default_report.gpu_morton_dispatched);
        assert!(!default_nodes.is_empty());

        // Opt-in PLOC++ builder (lazy-compiles GpuHplocPipeline without a throwaway Morton dispatch).
        backend.set_bvh_builder(BvhBuilderKind::PlocPlusPlus);
        let (ploc_nodes, ploc_tris, ploc_report) = backend.build_blas_bvh2(&tris);
        assert_eq!(ploc_report.builder_used, BvhBuilderKind::PlocPlusPlus);
        // Leaf collapse (`PLOC_MAX_LEAF_TRIS = 4`) may compact pure-leaf subtrees below `2N - 1`.
        assert!(!ploc_nodes.is_empty() && ploc_nodes.len() <= 2 * tris.len() - 1);
        assert_eq!(ploc_tris.len(), tris.len());
        assert!(!ploc_report.gpu_morton_dispatched);
        assert_eq!(
            backend.hploc_pipeline_compiles(),
            u32::from(backend.is_hardware_accelerated())
        );
        assert!(ploc_report.sah_cost.is_finite() && ploc_report.sah_cost > 0.0);
        assert!(
            ploc_report.sah_delta < 0.0,
            "expected PLOC++ SAH ({:.4}) < Default SAH ({:.4}), delta={:.4}",
            ploc_report.sah_cost,
            ploc_report.baseline_sah_cost,
            ploc_report.sah_delta
        );

        // Verify every triangle leaf is reachable and bounded by its parent.
        let mut seen = vec![false; tris.len()];
        let mut stack = vec![0usize];
        while let Some(idx) = stack.pop() {
            let n = ploc_nodes[idx];
            if n.is_leaf() {
                let count = n.tri_count() as usize;
                assert!(count >= 1 && count <= crate::rays_house::gpu_hploc::PLOC_MAX_LEAF_TRIS);
                let first = n.left_or_first() as usize;
                for off in 0..count {
                    let prim = first + off;
                    assert!(prim < ploc_tris.len());
                    assert!(!seen[prim]);
                    seen[prim] = true;
                }
            } else {
                let left = n.left_or_first() as usize;
                let right = left + 1;
                assert!(right < ploc_nodes.len());
                stack.push(left);
                stack.push(right);
            }
        }
        assert!(seen.iter().all(|&v| v));

        // sync_scene must not clone raw_tris / rebuild an unused BVH2 for CWBVH8, nor recompile GpuHplocPipeline.
        let mut scene = GpuSceneContract::new();
        let mesh_id = scene.alloc_mesh_id();
        let mat_id = scene.alloc_material_id();
        let inst_id = scene.alloc_instance_id();
        scene.upsert_material(mat_id, GpuMaterialDesc::pbr([0.7, 0.7, 0.7], 0.5, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(mesh_id, tris.clone(), None));
        scene.upsert_instance(inst_id, mesh_id, mat_id, Mat4::IDENTITY, 0);
        backend.sync_scene(&mut scene).unwrap();
        assert_eq!(
            backend.hploc_pipeline_compiles(),
            u32::from(backend.is_hardware_accelerated())
        );
        // Explicit second build_blas_bvh2 call must reuse the compiled GpuHplocPipeline (zero recompile).
        let (ploc_nodes_2, _ploc_tris_2, ploc_report_2) = backend.build_blas_bvh2(&tris);
        assert_eq!(ploc_report_2.builder_used, BvhBuilderKind::PlocPlusPlus);
        assert!(!ploc_report_2.gpu_morton_dispatched);
        assert_eq!(ploc_nodes_2.len(), ploc_nodes.len());
        assert_eq!(
            backend.hploc_pipeline_compiles(),
            u32::from(backend.is_hardware_accelerated())
        );
        let last_report = backend
            .last_bvh_build_report()
            .expect("build_blas_bvh2 with PlocPlusPlus must record a BvhBuildReport");
        assert_eq!(last_report.builder_used, BvhBuilderKind::PlocPlusPlus);
        assert_eq!(backend.cached_blas_bvh2().len(), ploc_nodes.len());
        println!(
            "BACKEND H-PLOC: PLOC++ SAH={:.4} vs Default SAH={:.4}, delta={:.4}, ratio={:.4}, gpu_morton={}, compiles={}",
            ploc_report.sah_cost,
            ploc_report.baseline_sah_cost,
            ploc_report.sah_delta,
            ploc_report.sah_cost / ploc_report.baseline_sah_cost,
            ploc_report.gpu_morton_dispatched,
            backend.hploc_pipeline_compiles()
        );
    }

    #[test]
    fn backend_sms_caustics_live_metal_and_cpu_parity_zero_recompile() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        assert!(!backend.sms_caustics_enabled());
        assert_eq!(backend.sms_caustics_pipeline_compiles(), 0);

        let make_floor = |x: f32, y: f32, z: f32| RaysHouseSurface {
            pos_depth: [x, y, z, 2.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.9],
            albedo_metallic: [0.8, 0.8, 0.8, 0.0],
            motion_flags_id: [0.0, 0.0, 0.0, 1.0],
        };
        let luma = |px: [f32; 4]| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];

        // Convex lens centered at (0, 2, 0), k=1.0, IOR=1.5 (focal plane y=-1.0).
        let seed = SmsSeedRecord::new(Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 1.0, 1.5);
        let light = RaysHouseLight {
            pos_radius: [0.0, 100.0, 0.0, 0.05],
            color_power: [1.0, 0.96, 0.9, 1.0],
            dir_kind: [0.0, -1.0, 0.0, 1.0],
        };
        let mut surfaces = Vec::with_capacity(65);
        for gz in 0..8 {
            for gx in 0..8 {
                let x = (gx as f32 - 3.5) * 0.6;
                let z = (gz as f32 - 3.5) * 0.6;
                surfaces.push(make_floor(x, -1.0, z));
            }
        }
        surfaces.push(make_floor(0.0, -1.0, 0.0)); // exact focal center
        let glass_tri = GpuPathTriangle {
            p0: [-0.5, 2.0, -0.5, 1.0],
            p1: [0.5, 2.0, -0.5, 1.0],
            p2: [0.0, 2.0, 0.5, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.02, 0.0, 1.5, 0.0],
        };
        backend.set_bvh_builder(BvhBuilderKind::PlocPlusPlus);
        let (bvh_nodes, sorted_tris, _report) = backend.build_blas_bvh2(&[glass_tri]);

        let cfg = SmsCausticsConfig::default();

        // Disabled by default -> zero dispatches, zero compiles.
        let off =
            backend.evaluate_sms_caustics(&cfg, &surfaces, &[seed], &[light], &sorted_tris, &bvh_nodes);
        assert!(off.pixels.is_empty());
        assert_eq!(off.pipeline_compiles, 0);
        assert_eq!(off.dispatches, 0);

        // Opt in and run live on Apple M5 Metal (twice to verify zero recompilation).
        backend.set_sms_caustics_enabled(true);
        let out1 =
            backend.evaluate_sms_caustics(&cfg, &surfaces, &[seed], &[light], &sorted_tris, &bvh_nodes);
        assert_eq!(out1.pixels.len(), surfaces.len());
        assert_eq!(out1.ran_on_gpu, backend.is_hardware_accelerated());
        assert_eq!(out1.pipeline_compiles, u32::from(backend.is_hardware_accelerated()));
        assert_eq!(out1.dispatches, 1);

        let out2 =
            backend.evaluate_sms_caustics(&cfg, &surfaces, &[seed], &[light], &sorted_tris, &bvh_nodes);
        assert_eq!(out2.pipeline_compiles, u32::from(backend.is_hardware_accelerated()));
        assert_eq!(out2.dispatches, 2);
        assert_eq!(out1.pixels, out2.pixels);

        for (idx, px) in out1.pixels.iter().enumerate() {
            for c in *px {
                assert!(
                    c.is_finite() && c >= 0.0,
                    "SMS pixel {idx} non-finite or negative: {px:?}"
                );
            }
        }
        let center_lum = luma(out1.pixels[64]);
        let corner_lum = luma(out1.pixels[0]);
        assert!(
            center_lum > corner_lum * 2.0 && center_lum > 1.0,
            "expected focused caustic center ({center_lum}) > 2x corner ({corner_lum})"
        );

        // CPU/GPU parity check at finite focusing distance (dist_out = 2.0, non-singular).
        let parity_surf = [make_floor(0.0, 0.0, 0.0)];
        let gpu_parity =
            backend.evaluate_sms_caustics(&cfg, &parity_surf, &[seed], &[light], &[], &[]);
        let cpu_parity = solve_sms_caustic_pixels_cpu(
            cfg.to_uniforms(1, 1, 1, 0),
            &parity_surf,
            &[seed],
            &[light],
        );
        let max_diff = (0..4)
            .map(|c| (gpu_parity.pixels[0][c] - cpu_parity[0][c]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "SMS GPU/CPU parity drift too large: gpu={:?}, cpu={:?}, max_diff={max_diff}",
            gpu_parity.pixels[0],
            cpu_parity[0]
        );

        // Edge cases: 0 seeds, 0 lights, empty surfaces.
        let zero_seeds =
            backend.evaluate_sms_caustics(&cfg, &parity_surf, &[], &[light], &[], &[]);
        assert_eq!(zero_seeds.pixels.len(), 1);
        assert!(zero_seeds.pixels[0].iter().all(|c| c.is_finite() && *c >= 0.0));
        let cpu_zero_seeds =
            solve_sms_caustic_pixels_cpu(cfg.to_uniforms(1, 1, 0, 0), &parity_surf, &[], &[light]);
        for c in 0..4 {
            assert!((zero_seeds.pixels[0][c] - cpu_zero_seeds[0][c]).abs() < 1e-5);
        }

        let zero_lights =
            backend.evaluate_sms_caustics(&cfg, &parity_surf, &[seed], &[], &[], &[]);
        assert_eq!(zero_lights.pixels.len(), 1);
        assert!(zero_lights.pixels[0].iter().all(|c| c.is_finite() && *c >= 0.0));

        let empty_surfs = backend.evaluate_sms_caustics(&cfg, &[], &[seed], &[light], &[], &[]);
        assert!(empty_surfs.pixels.is_empty());

        println!(
            "BACKEND SMS: gpu={}, compiles={}, dispatches={}, center_lum={center_lum:.4}, corner_lum={corner_lum:.4}, parity_max_diff={max_diff:.6}",
            out2.ran_on_gpu, out2.pipeline_compiles, out2.dispatches
        );
    }
}
