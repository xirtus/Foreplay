// SPDX-License-Identifier: MPL-2.0
//! Hierarchical 4-Wide GPU BVH Cluster Traversal & 8×8 VisBuffer Tile Material Classifier (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL compute pipelines delivering two Tier-1 Nanite-class
//! GPU performance multipliers:
//!
//! 1. **2-Level Hierarchical 4-Wide GPU BVH Traversal ([`ClusterBvh4Builder`],
//!    [`HardwareBvhClusterTraverser`], [`NANITE_BVH_TRAVERSE_WGSL`]):**
//!    - [`ClusterBvh4Builder::build_from_clusters`] builds a balanced 4-wide spatial BVH
//!      ([`GpuBvh4Node`], 96 B, 16-byte aligned) over [`GpuClusterBounds`] using 30-bit 3D
//!      Morton spatial ordering and binned Surface-Area Heuristic (SAH) 4-way partitioning.
//!    - `cs_bvh_cull_and_traverse` executes a 2-level hierarchy on GPU:
//!      - **Level 0 (Instance Cull):** Tests each [`GpuInstanceBvh`]'s world bounding sphere
//!        against all 6 camera frustum planes; off-screen instances are rejected in O(1) without
//!        touching a single BVH node.
//!      - **Level 1 (4-Wide Cluster-Group BVH Traversal):** Traverses each surviving instance's
//!        4-wide BVH using a fixed-depth uniform-safe stack (`BVH4_MAX_DEPTH = 16`, capacity 64),
//!        pruning whole off-screen subtrees before reaching leaves and atomically emitting
//!        surviving `(instance_id, cluster_id)` [`GpuBvhClusterWorkItem`] entries +
//!        [`GpuBvhTraversalStats`] telemetry.
//!    - Includes a bit-consistent CPU mirror ([`traverse_bvh_cpu`]) for deterministic verification
//!      and headless fallback.
//!
//! 2. **8×8 VisBuffer Tile Material Classifier & Indirect Material Dispatch
//!    ([`HardwareVisBufTileClassifier`], [`NANITE_TILE_CLASSIFY_WGSL`]):**
//!    - `cs_classify_visbuf_tiles` runs `@workgroup_size(8, 8, 1)` (1 workgroup per 8×8 screen
//!      tile) over a [`GpuVisBufferTexel`] buffer.
//!    - Deduplicates up to [`MAX_CLASSIFY_MATERIALS`] (`64`) distinct materials per tile inside
//!      only 8 bytes of `var<workgroup>` shared memory (`array<atomic<u32>, 2>`) with zero global
//!      atomics per pixel.
//!    - After `workgroupBarrier()`, each active material bit atomically appends its packed
//!      `(tile_x, tile_y)` coordinate into `material_tile_lists[mat_id * max_tiles + slot]` and
//!      increments `material_dispatch_args[mat_id].x` ([`GpuDispatchIndirectArgs`]), ready
//!      directly for `ComputePass::dispatch_workgroups_indirect` with zero wasted empty tiles
//!      and zero SIMD material divergence.
//!    - Includes a bit-exact CPU mirror ([`classify_visbuf_tiles_cpu`]).

use std::mem::{align_of, size_of};

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_visbuf_3dgs_sr::{
    GpuDispatchIndirectArgs, GpuVisBufferTexel, VISBUF_CLEAR_DEPTH_BITS, VISBUF_CLEAR_PAYLOAD,
    unpack_visbuf_payload,
};
use crate::nanite_cluster_gpu::GpuClusterBounds;
use crate::pipeline::Frustum;
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// Constants & Shared ABI Limits
// ============================================================================

/// Compute workgroup size for [`NANITE_BVH_TRAVERSE_WGSL`] (`64` instances per workgroup).
pub const BVH_TRAVERSE_WORKGROUP_SIZE: u32 = 64;

/// Maximum BVH traversal depth supported by the fixed-size uniform-safe WGSL stack.
///
/// A 4-wide tree of depth `16` can index up to $4^{16} \approx 4.29 \times 10^9$ leaves.
pub const BVH4_MAX_DEPTH: u32 = 16;

/// Worst-case stack capacity required for depth-first traversal of a 4-wide tree of depth `16`
/// (`3 * 16 + 1 = 49`, rounded up to `64`).
pub const BVH4_STACK_CAPACITY: usize = 64;

/// Default maximum clusters packed into a single BVH4 leaf range.
pub const DEFAULT_BVH4_MAX_LEAF_CLUSTERS: usize = 4;

/// Maximum clusters encodable in a single BVH4 leaf range (8-bit count field `1..=255`).
pub const MAX_BVH4_LEAF_CLUSTERS: usize = 255;

/// High bit in `GpuBvh4Node::child_indices` marking a leaf cluster range instead of an internal node.
pub const BVH4_LEAF_BIT: u32 = 0x8000_0000;

/// Sentinel child index marking an unused/empty slot in `GpuBvh4Node::child_indices`.
///
/// Internal node `0` is always the tree root and can never be referenced as a child.
pub const BVH4_EMPTY_CHILD: u32 = 0;

/// Bit mask for the 23-bit `first_cluster` offset inside an encoded BVH4 leaf child.
pub const BVH4_LEAF_FIRST_MASK: u32 = 0x007F_FFFF;

/// Bit shift for the 8-bit `cluster_count` inside an encoded BVH4 leaf child.
pub const BVH4_LEAF_COUNT_SHIFT: u32 = 23;

/// Bit mask for the 8-bit `cluster_count` inside an encoded BVH4 leaf child.
pub const BVH4_LEAF_COUNT_MASK: u32 = 0xFF;

/// Instance BVH flag: disable/skip this instance unconditionally.
pub const INSTANCE_BVH_FLAG_DISABLED: u32 = 1 << 0;

/// Screen tile width and height in pixels for [`NANITE_TILE_CLASSIFY_WGSL`] (`8×8`).
pub const TILE_CLASSIFY_SIZE: u32 = 8;

/// Maximum distinct materials deduplicated in a single 8×8 tile classifier pass (`64` bits = 8 B).
pub const MAX_CLASSIFY_MATERIALS: usize = 64;

// ============================================================================
// Encoding / Packing Helpers
// ============================================================================

/// Encode a leaf cluster range `(first_cluster, cluster_count)` into a `GpuBvh4Node` child code.
///
/// Layout: `bit 31 = 1` (leaf), `bits 23..31 = count (1..=255)`, `bits 0..23 = first_cluster`.
#[inline]
#[must_use]
pub const fn encode_bvh4_leaf(first_cluster: u32, cluster_count: u32) -> u32 {
    BVH4_LEAF_BIT
        | ((cluster_count & BVH4_LEAF_COUNT_MASK) << BVH4_LEAF_COUNT_SHIFT)
        | (first_cluster & BVH4_LEAF_FIRST_MASK)
}

/// Returns `true` when `child_code` encodes a leaf cluster range rather than an internal node.
#[inline]
#[must_use]
pub const fn is_bvh4_leaf(child_code: u32) -> bool {
    (child_code & BVH4_LEAF_BIT) != 0
}

/// Decode a leaf `child_code` into `(first_cluster, cluster_count)`.
#[inline]
#[must_use]
pub const fn decode_bvh4_leaf(child_code: u32) -> (u32, u32) {
    let first_cluster = child_code & BVH4_LEAF_FIRST_MASK;
    let cluster_count = (child_code >> BVH4_LEAF_COUNT_SHIFT) & BVH4_LEAF_COUNT_MASK;
    (first_cluster, cluster_count)
}

/// Pack an 8×8 tile coordinate `(tile_x, tile_y)` into a single `u32`: `(tile_y << 16) | tile_x`.
#[inline]
#[must_use]
pub const fn pack_tile_coord(tile_x: u32, tile_y: u32) -> u32 {
    ((tile_y & 0xFFFF) << 16) | (tile_x & 0xFFFF)
}

/// Unpack a packed tile coordinate into `(tile_x, tile_y)`.
#[inline]
#[must_use]
pub const fn unpack_tile_coord(packed: u32) -> (u32, u32) {
    (packed & 0xFFFF, packed >> 16)
}

// ============================================================================
// 1. Hierarchical 4-Wide BVH GPU ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// 96-byte 4-wide Cluster-Group BVH node (`align(16)`), GPU-shared with `cs_bvh_cull_and_traverse`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBvh4Node {
    /// Local-space bounding spheres for the 4 children: `[cx, cy, cz, radius]`.
    /// Empty slots have `radius = -1.0` and `child_indices[i] = BVH4_EMPTY_CHILD`.
    pub child_spheres: [[f32; 4]; 4],
    /// Encoded child indices:
    /// - `0` (`BVH4_EMPTY_CHILD`): empty slot
    /// - bit 31 clear (`1..0x7FFF_FFFF`): internal child node index (relative to instance root)
    /// - bit 31 set (`BVH4_LEAF_BIT`): leaf range `encode_bvh4_leaf(first_cluster, count)`
    pub child_indices: [u32; 4],
    /// Conservative geometric screen-space error metric (meters) per child subtree.
    pub child_sse_error: [f32; 4],
}

impl Default for GpuBvh4Node {
    fn default() -> Self {
        Self {
            child_spheres: [[0.0, 0.0, 0.0, -1.0]; 4],
            child_indices: [BVH4_EMPTY_CHILD; 4],
            child_sse_error: [0.0; 4],
        }
    }
}

/// 96-byte 2-level scene instance descriptor referencing a 4-wide cluster BVH (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuInstanceBvh {
    /// Column-major local-to-world transform matrix.
    pub model: [[f32; 4]; 4],
    /// World-space bounding sphere `[cx, cy, cz, radius]` enclosing the entire instance for O(1)
    /// top-level frustum rejection.
    pub world_bounds_sphere: [f32; 4],
    /// `[root_node_index, cluster_base_offset, instance_id, flags]`.
    pub bvh_info: [u32; 4],
}

impl Default for GpuInstanceBvh {
    fn default() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            world_bounds_sphere: [0.0, 0.0, 0.0, 1.0],
            bvh_info: [0, 0, 0, 0],
        }
    }
}

impl GpuInstanceBvh {
    /// Construct a [`GpuInstanceBvh`] from a model matrix and a built [`ClusterBvh4`],
    /// automatically transforming the BVH root's local bounding sphere into world space.
    #[must_use]
    pub fn from_model_and_bvh(
        model: Mat4,
        bvh: &ClusterBvh4,
        root_node_index: u32,
        cluster_base_offset: u32,
        instance_id: u32,
        flags: u32,
    ) -> Self {
        let local_center = Vec3::new(bvh.root_sphere[0], bvh.root_sphere[1], bvh.root_sphere[2]);
        let world_center = model.transform_point3(local_center);
        let max_scale = mat4_max_axis_scale(&model);
        let world_radius = (bvh.root_sphere[3].max(0.0)) * max_scale;
        Self {
            model: model.to_cols_array_2d(),
            world_bounds_sphere: [world_center.x, world_center.y, world_center.z, world_radius],
            bvh_info: [root_node_index, cluster_base_offset, instance_id, flags],
        }
    }

    /// Root node index in the global `GpuBvh4Node` buffer.
    #[inline]
    #[must_use]
    pub const fn root_node_index(&self) -> u32 {
        self.bvh_info[0]
    }

    /// Cluster base offset added to leaf cluster indices.
    #[inline]
    #[must_use]
    pub const fn cluster_base_offset(&self) -> u32 {
        self.bvh_info[1]
    }

    /// Scene instance ID emitted into [`GpuBvhClusterWorkItem`].
    #[inline]
    #[must_use]
    pub const fn instance_id(&self) -> u32 {
        self.bvh_info[2]
    }

    /// Instance flags bitmask.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.bvh_info[3]
    }
}

/// 16-byte surviving `(instance_id, cluster_id)` work item emitted by `cs_bvh_cull_and_traverse`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Pod, Zeroable)]
pub struct GpuBvhClusterWorkItem {
    /// Surviving scene instance ID.
    pub instance_id: u32,
    /// Surviving cluster index (`cluster_base_offset + leaf_cluster_idx`).
    pub cluster_id: u32,
    /// BVH depth at which this leaf cluster was emitted.
    pub node_depth: u32,
    /// Propagated instance flags.
    pub flags: u32,
}

/// 32-byte atomic traversal telemetry counters emitted by `cs_bvh_cull_and_traverse`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuBvhTraversalStats {
    /// Total instances evaluated by `cs_bvh_cull_and_traverse`.
    pub instances_tested: u32,
    /// Instances rejected immediately by top-level frustum sphere cull (or disabled flag).
    pub instances_culled: u32,
    /// Total internal 4-wide BVH nodes visited across all surviving instances.
    pub bvh_nodes_visited: u32,
    /// Total child subtrees/leaves pruned by frustum culling inside the 4-wide BVH.
    pub bvh_subtrees_pruned: u32,
    /// Total leaf cluster work items emitted into the output queue.
    pub leaf_clusters_emitted: u32,
    /// Leaf cluster work items dropped because output queue capacity was exceeded.
    pub overflow_clusters_dropped: u32,
    /// Reserved padding.
    pub _pad0: u32,
    /// Reserved padding.
    pub _pad1: u32,
}

/// 208-byte uniform block bound to `cs_bvh_cull_and_traverse` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBvhTraverseUniforms {
    /// Combined camera `projection * view` matrix (column-major).
    pub view_proj: [[f32; 4]; 4],
    /// Normalized inward-facing 6 frustum planes `(nx, ny, nz, d)`.
    pub frustum_planes: [[f32; 4]; 6],
    /// `[camera_x, camera_y, camera_z, max_sse_error]` (`<= 0.0` disables error pruning).
    pub camera_pos_error: [f32; 4],
    /// `[instance_count, node_count, output_capacity, flags]`.
    pub counts_flags: [u32; 4],
    /// `[viewport_width, viewport_height, proj_scale_y, hiz_depth_bias]`.
    pub viewport_params: [f32; 4],
}

impl GpuBvhTraverseUniforms {
    /// Build traversal uniforms from a camera `view_proj` matrix, eye position, and buffer sizes.
    #[must_use]
    pub fn new(
        view_proj: Mat4,
        camera_pos: Vec3,
        instance_count: u32,
        node_count: u32,
        output_capacity: u32,
    ) -> Self {
        let frustum = Frustum::from_view_projection(&view_proj);
        let mut frustum_planes = [[0.0_f32; 4]; 6];
        for (dst, plane) in frustum_planes.iter_mut().zip(frustum.planes.iter()) {
            *dst = [
                plane.normal.x,
                plane.normal.y,
                plane.normal.z,
                plane.distance,
            ];
        }
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            frustum_planes,
            camera_pos_error: [camera_pos.x, camera_pos.y, camera_pos.z, 0.0],
            counts_flags: [instance_count, node_count, output_capacity, 0],
            viewport_params: [1920.0, 1080.0, 1.0, 0.0005],
        }
    }
}

// ============================================================================
// 2. 8×8 VisBuffer Tile Classifier GPU ABI Structs
// ============================================================================

/// 32-byte uniform block bound to `cs_classify_visbuf_tiles` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuTileClassifyUniforms {
    /// VisBuffer width in pixels.
    pub width: u32,
    /// VisBuffer height in pixels.
    pub height: u32,
    /// Number of 8×8 tiles horizontally (`ceil(width / 8)`).
    pub tiles_x: u32,
    /// Number of 8×8 tiles vertically (`ceil(height / 8)`).
    pub tiles_y: u32,
    /// Maximum tiles per material bucket (`tiles_x * tiles_y`).
    pub max_tiles_per_material: u32,
    /// Number of material buckets (`<= MAX_CLASSIFY_MATERIALS`).
    pub material_count: u32,
    /// Number of entries in `instance_material_ids`.
    pub instance_count: u32,
    /// Padding.
    pub _pad: u32,
}

/// 16-byte atomic telemetry counters emitted by `cs_classify_visbuf_tiles` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuTileClassifyStats {
    /// Total 8×8 screen tiles processed (`tiles_x * tiles_y`).
    pub total_tiles: u32,
    /// Number of 8×8 tiles containing at least one non-empty pixel with a valid material.
    pub non_empty_tiles: u32,
    /// Sum of active tile dispatches across all materials (`sum_m dispatch_args[m].x`).
    pub total_material_tile_dispatches: u32,
    /// Peak number of distinct materials observed inside any single 8×8 tile.
    pub max_materials_per_tile: u32,
}

const _: () = assert!(size_of::<GpuBvh4Node>() == 96);
const _: () = assert!(align_of::<GpuBvh4Node>() == 16);
const _: () = assert!(size_of::<GpuInstanceBvh>() == 96);
const _: () = assert!(align_of::<GpuInstanceBvh>() == 16);
const _: () = assert!(size_of::<GpuBvhClusterWorkItem>() == 16);
const _: () = assert!(size_of::<GpuBvhTraversalStats>() == 32);
const _: () = assert!(size_of::<GpuBvhTraverseUniforms>() == 208);
const _: () = assert!(align_of::<GpuBvhTraverseUniforms>() == 16);
const _: () = assert!(size_of::<GpuTileClassifyUniforms>() == 32);
const _: () = assert!(align_of::<GpuTileClassifyUniforms>() == 16);
const _: () = assert!(size_of::<GpuTileClassifyStats>() == 16);
const _: () = assert!(align_of::<GpuTileClassifyStats>() == 16);
const _: () = assert!(size_of::<GpuDispatchIndirectArgs>() == 12);

// ============================================================================
// 3. 4-Wide Cluster-Group BVH Builder (Morton + Binned SAH 4-Way Partitioner)
// ============================================================================

/// Built 4-wide cluster-group BVH ready for upload to GPU storage buffers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterBvh4 {
    /// Flat array of 4-wide BVH nodes (`nodes[0]` is always the root when non-empty).
    pub nodes: Vec<GpuBvh4Node>,
    /// Mapping from contiguous BVH leaf cluster index (`0..leaf_cluster_count`) back to the
    /// original index in the input `&[GpuClusterBounds]` slice.
    pub cluster_order: Vec<u32>,
    /// Local-space bounding sphere `[cx, cy, cz, radius]` enclosing all clusters in this BVH.
    pub root_sphere: [f32; 4],
    /// Maximum node depth reached during construction (`0` = root has only leaf children).
    pub max_depth: u32,
    /// Total clusters indexed by the BVH leaves.
    pub leaf_cluster_count: u32,
}

/// Spatial builder producing balanced 4-wide [`ClusterBvh4`] hierarchies over [`GpuClusterBounds`].
#[derive(Debug)]
pub struct ClusterBvh4Builder;

#[derive(Clone, Copy)]
struct BuildClusterItem {
    orig_idx: u32,
    center: Vec3,
    radius: f32,
    self_error: f32,
    morton: u32,
}

impl ClusterBvh4Builder {
    /// Build a balanced 4-wide spatial BVH over `bounds` using 30-bit 3D Morton ordering and
    /// binned Surface-Area Heuristic (SAH) 4-way partitioning (`max_leaf_clusters = 4`).
    #[must_use]
    pub fn build_from_clusters(bounds: &[GpuClusterBounds]) -> ClusterBvh4 {
        Self::build_from_clusters_with_leaf_size(bounds, DEFAULT_BVH4_MAX_LEAF_CLUSTERS)
    }

    /// Build a balanced 4-wide spatial BVH with a custom maximum leaf cluster count (`1..=255`).
    #[must_use]
    pub fn build_from_clusters_with_leaf_size(
        bounds: &[GpuClusterBounds],
        max_leaf_clusters: usize,
    ) -> ClusterBvh4 {
        if bounds.is_empty() {
            return ClusterBvh4::default();
        }
        let max_leaf = max_leaf_clusters.clamp(1, MAX_BVH4_LEAF_CLUSTERS);

        // Compute centroid AABB for 30-bit 3D Morton quantization.
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for b in bounds {
            let c = Vec3::new(b.bounds_sphere[0], b.bounds_sphere[1], b.bounds_sphere[2]);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        let extent = (cmax - cmin).max(Vec3::splat(1.0e-5));

        let mut items: Vec<BuildClusterItem> = bounds
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let c = Vec3::new(b.bounds_sphere[0], b.bounds_sphere[1], b.bounds_sphere[2]);
                let norm = ((c - cmin) / extent).clamp(Vec3::ZERO, Vec3::ONE);
                let morton = encode_morton_3d(norm);
                BuildClusterItem {
                    orig_idx: i as u32,
                    center: c,
                    radius: b.bounds_sphere[3].max(0.0),
                    self_error: b.self_error().max(0.0),
                    morton,
                }
            })
            .collect();

        // Deterministic spatial pre-sort along 3D Morton curve.
        items.sort_unstable_by(|a, b| {
            a.morton
                .cmp(&b.morton)
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });

        let root_sphere = compute_enclosing_sphere(&items);
        let mut nodes = Vec::new();
        let mut max_depth = 0u32;

        // Allocate root node at index 0.
        nodes.push(GpuBvh4Node::default());
        Self::build_node(
            &mut items,
            0,
            bounds.len(),
            0,
            0,
            max_leaf,
            &mut nodes,
            &mut max_depth,
        );

        let cluster_order = items.iter().map(|it| it.orig_idx).collect();
        ClusterBvh4 {
            nodes,
            cluster_order,
            root_sphere,
            max_depth,
            leaf_cluster_count: bounds.len() as u32,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_node(
        items: &mut [BuildClusterItem],
        start: usize,
        end: usize,
        node_idx: usize,
        depth: u32,
        max_leaf: usize,
        nodes: &mut Vec<GpuBvh4Node>,
        max_depth: &mut u32,
    ) {
        *max_depth = (*max_depth).max(depth);
        let count = end - start;
        if count == 0 {
            return;
        }

        // Partition [start, end) into up to 4 spatially coherent sub-ranges via 2-level SAH split.
        let mut ranges: [(usize, usize); 4] = [(0, 0); 4];
        let mut num_ranges = 0usize;

        if count <= max_leaf {
            // Single leaf child directly inside this node.
            ranges[0] = (start, end);
            num_ranges = 1;
        } else {
            let mid = partition_sah_binary(items, start, end);
            let left_count = mid - start;
            let right_count = end - mid;

            if left_count > max_leaf && left_count >= 2 {
                let mid_l = partition_sah_binary(items, start, mid);
                ranges[num_ranges] = (start, mid_l);
                num_ranges += 1;
                ranges[num_ranges] = (mid_l, mid);
                num_ranges += 1;
            } else if left_count > 0 {
                ranges[num_ranges] = (start, mid);
                num_ranges += 1;
            }

            if right_count > max_leaf && right_count >= 2 {
                let mid_r = partition_sah_binary(items, mid, end);
                ranges[num_ranges] = (mid, mid_r);
                num_ranges += 1;
                ranges[num_ranges] = (mid_r, end);
                num_ranges += 1;
            } else if right_count > 0 {
                ranges[num_ranges] = (mid, end);
                num_ranges += 1;
            }
        }

        let mut child_spheres = [[0.0, 0.0, 0.0, -1.0]; 4];
        let mut child_indices = [BVH4_EMPTY_CHILD; 4];
        let mut child_sse_error = [0.0_f32; 4];
        let mut recurse_children: [(usize, usize, usize); 4] = [(0, 0, 0); 4];
        let mut recurse_count = 0usize;

        for slot in 0..num_ranges {
            let (rs, re) = ranges[slot];
            let rcount = re - rs;
            if rcount == 0 {
                continue;
            }
            let slice = &items[rs..re];
            child_spheres[slot] = compute_enclosing_sphere(slice);
            child_sse_error[slot] = slice.iter().fold(0.0_f32, |acc, it| acc.max(it.self_error));

            let force_leaf = depth + 1 >= BVH4_MAX_DEPTH;
            if rcount <= max_leaf || (force_leaf && rcount <= MAX_BVH4_LEAF_CLUSTERS) {
                child_indices[slot] = encode_bvh4_leaf(rs as u32, rcount as u32);
            } else if force_leaf {
                // Depth cap reached with >255 items: clamp to max leaf encoding (unreachable for <4^16).
                child_indices[slot] =
                    encode_bvh4_leaf(rs as u32, (rcount.min(MAX_BVH4_LEAF_CLUSTERS)) as u32);
            } else {
                let child_node_idx = nodes.len();
                nodes.push(GpuBvh4Node::default());
                child_indices[slot] = child_node_idx as u32;
                recurse_children[recurse_count] = (child_node_idx, rs, re);
                recurse_count += 1;
            }
        }

        nodes[node_idx] = GpuBvh4Node {
            child_spheres,
            child_indices,
            child_sse_error,
        };

        for &(child_node_idx, rs, re) in &recurse_children[..recurse_count] {
            Self::build_node(
                items,
                rs,
                re,
                child_node_idx,
                depth + 1,
                max_leaf,
                nodes,
                max_depth,
            );
        }
    }
}

/// Binary binned SAH partition on the longest centroid axis (falls back to midpoint if centroids coincide).
fn partition_sah_binary(items: &mut [BuildClusterItem], start: usize, end: usize) -> usize {
    const NUM_BINS: usize = 8;
    let count = end - start;
    if count <= 2 {
        return start + count / 2;
    }

    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for it in &items[start..end] {
        cmin = cmin.min(it.center);
        cmax = cmax.max(it.center);
    }
    let diag = cmax - cmin;
    let axis = if diag.x >= diag.y && diag.x >= diag.z {
        0
    } else if diag.y >= diag.z {
        1
    } else {
        2
    };

    let axis_min = cmin[axis];
    let axis_extent = diag[axis];
    if axis_extent <= 1.0e-6 {
        return start + count / 2;
    }

    let mut bin_counts = [0usize; NUM_BINS];
    let mut bin_min = [Vec3::splat(f32::INFINITY); NUM_BINS];
    let mut bin_max = [Vec3::splat(f32::NEG_INFINITY); NUM_BINS];

    let inv_extent = (NUM_BINS as f32) / axis_extent;
    for it in &items[start..end] {
        let b = (((it.center[axis] - axis_min) * inv_extent) as usize).min(NUM_BINS - 1);
        bin_counts[b] += 1;
        let r = Vec3::splat(it.radius);
        bin_min[b] = bin_min[b].min(it.center - r);
        bin_max[b] = bin_max[b].max(it.center + r);
    }

    let mut left_area = [0.0_f32; NUM_BINS - 1];
    let mut left_count = [0usize; NUM_BINS - 1];
    let mut run_min = Vec3::splat(f32::INFINITY);
    let mut run_max = Vec3::splat(f32::NEG_INFINITY);
    let mut run_cnt = 0usize;
    for i in 0..(NUM_BINS - 1) {
        if bin_counts[i] > 0 {
            run_min = run_min.min(bin_min[i]);
            run_max = run_max.max(bin_max[i]);
            run_cnt += bin_counts[i];
        }
        left_count[i] = run_cnt;
        left_area[i] = if run_cnt > 0 {
            aabb_half_area(run_min, run_max)
        } else {
            0.0
        };
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split_bin = NUM_BINS / 2;
    run_min = Vec3::splat(f32::INFINITY);
    run_max = Vec3::splat(f32::NEG_INFINITY);
    run_cnt = 0;
    for i in (1..NUM_BINS).rev() {
        if bin_counts[i] > 0 {
            run_min = run_min.min(bin_min[i]);
            run_max = run_max.max(bin_max[i]);
            run_cnt += bin_counts[i];
        }
        let lc = left_count[i - 1];
        if lc > 0 && run_cnt > 0 {
            let cost = left_area[i - 1] * (lc as f32)
                + aabb_half_area(run_min, run_max) * (run_cnt as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split_bin = i;
            }
        }
    }

    let split_pos = axis_min + (best_split_bin as f32) * (axis_extent / (NUM_BINS as f32));
    let mut left = start;
    let mut right = end;
    while left < right {
        if items[left].center[axis] < split_pos {
            left += 1;
        } else {
            right -= 1;
            items.swap(left, right);
        }
    }

    if left == start || left == end {
        // Degenerate partition: fall back to median sort along the longest axis.
        items[start..end].sort_unstable_by(|a, b| {
            a.center[axis]
                .total_cmp(&b.center[axis])
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
        start + count / 2
    } else {
        left
    }
}

#[inline]
fn aabb_half_area(bmin: Vec3, bmax: Vec3) -> f32 {
    let e = (bmax - bmin).max(Vec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

/// Compute a conservative enclosing bounding sphere `[cx, cy, cz, radius]` around cluster spheres.
fn compute_enclosing_sphere(items: &[BuildClusterItem]) -> [f32; 4] {
    if items.is_empty() {
        return [0.0, 0.0, 0.0, -1.0];
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for it in items {
        let r = Vec3::splat(it.radius);
        bmin = bmin.min(it.center - r);
        bmax = bmax.max(it.center + r);
    }
    let center = (bmin + bmax) * 0.5;
    let mut radius = 0.0_f32;
    for it in items {
        let dist = center.distance(it.center) + it.radius;
        if dist > radius {
            radius = dist;
        }
    }
    [center.x, center.y, center.z, radius]
}

#[inline]
fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn encode_morton_3d(norm_pos: Vec3) -> u32 {
    let x = ((norm_pos.x * 1023.0).round() as u32).min(1023);
    let y = ((norm_pos.y * 1023.0).round() as u32).min(1023);
    let z = ((norm_pos.z * 1023.0).round() as u32).min(1023);
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

#[inline]
fn mat4_max_axis_scale(m: &Mat4) -> f32 {
    let sx = m.x_axis.truncate().length();
    let sy = m.y_axis.truncate().length();
    let sz = m.z_axis.truncate().length();
    sx.max(sy).max(sz)
}

// ============================================================================
// 4. Deterministic CPU Mirrors (`traverse_bvh_cpu` & `classify_visbuf_tiles_cpu`)
// ============================================================================

/// Result of 2-level hierarchical GPU/CPU BVH traversal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BvhTraversalOutput {
    /// Surviving `(instance_id, cluster_id)` leaf work items.
    pub work_items: Vec<GpuBvhClusterWorkItem>,
    /// Traversal & culling telemetry counters.
    pub stats: GpuBvhTraversalStats,
    /// `true` when executed on a live hardware `wgpu::Device` (Metal/Vulkan/DX12).
    pub used_hardware_gpu: bool,
}

impl BvhTraversalOutput {
    /// Return a deterministically sorted copy of `work_items` by `(instance_id, cluster_id)`.
    #[must_use]
    pub fn sorted_work_items(&self) -> Vec<GpuBvhClusterWorkItem> {
        let mut items = self.work_items.clone();
        items.sort_unstable();
        items
    }
}

/// Deterministic CPU mirror of `cs_bvh_cull_and_traverse` (bit-consistent with WGSL).
#[must_use]
pub fn traverse_bvh_cpu(
    uniforms: &GpuBvhTraverseUniforms,
    instances: &[GpuInstanceBvh],
    bvh_nodes: &[GpuBvh4Node],
) -> BvhTraversalOutput {
    let output_capacity = uniforms.counts_flags[2] as usize;
    let node_count = bvh_nodes.len();
    let mut work_items = Vec::new();
    let mut stats = GpuBvhTraversalStats::default();

    for inst in instances {
        stats.instances_tested += 1;

        let flags = inst.flags();
        if (flags & INSTANCE_BVH_FLAG_DISABLED) != 0 {
            stats.instances_culled += 1;
            continue;
        }

        // Level 0: 1-test world-space instance bounding sphere vs 6 frustum planes.
        if !sphere_in_frustum_planes(inst.world_bounds_sphere, &uniforms.frustum_planes) {
            stats.instances_culled += 1;
            continue;
        }

        let root_node = inst.root_node_index() as usize;
        if root_node >= node_count {
            continue;
        }

        let model = Mat4::from_cols_array_2d(&inst.model);
        let max_scale = mat4_max_axis_scale(&model);
        let cluster_base = inst.cluster_base_offset();
        let instance_id = inst.instance_id();

        let mut stack_node = [0u32; BVH4_STACK_CAPACITY];
        let mut stack_depth = [0u32; BVH4_STACK_CAPACITY];
        let mut sp = 0usize;

        stack_node[sp] = root_node as u32;
        stack_depth[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack_node[sp] as usize;
            let depth = stack_depth[sp];
            if node_idx >= node_count {
                continue;
            }
            stats.bvh_nodes_visited += 1;
            let node = &bvh_nodes[node_idx];

            for c in 0..4usize {
                let child_code = node.child_indices[c];
                if child_code == BVH4_EMPTY_CHILD {
                    continue;
                }
                let local_s = node.child_spheres[c];
                let wc = model * Vec4::new(local_s[0], local_s[1], local_s[2], 1.0);
                let world_sphere = [wc.x, wc.y, wc.z, local_s[3] * max_scale];

                if !sphere_in_frustum_planes(world_sphere, &uniforms.frustum_planes) {
                    stats.bvh_subtrees_pruned += 1;
                    continue;
                }

                if is_bvh4_leaf(child_code) {
                    let (first_cluster, count) = decode_bvh4_leaf(child_code);
                    for i in 0..count {
                        if work_items.len() < output_capacity {
                            work_items.push(GpuBvhClusterWorkItem {
                                instance_id,
                                cluster_id: cluster_base + first_cluster + i,
                                node_depth: depth,
                                flags,
                            });
                            stats.leaf_clusters_emitted += 1;
                        } else {
                            stats.overflow_clusters_dropped += 1;
                        }
                    }
                } else {
                    let next_depth = depth + 1;
                    if next_depth < BVH4_MAX_DEPTH && sp < BVH4_STACK_CAPACITY {
                        // Internal child index is relative to the instance's root node offset.
                        stack_node[sp] = (root_node as u32) + child_code;
                        stack_depth[sp] = next_depth;
                        sp += 1;
                    }
                }
            }
        }
    }

    work_items.sort_unstable();
    BvhTraversalOutput {
        work_items,
        stats,
        used_hardware_gpu: false,
    }
}

#[inline]
fn sphere_in_frustum_planes(sphere: [f32; 4], planes: &[[f32; 4]; 6]) -> bool {
    let cx = sphere[0];
    let cy = sphere[1];
    let cz = sphere[2];
    let r = sphere[3];
    for p in planes {
        let dist = p[0] * cx + p[1] * cy + p[2] * cz + p[3];
        if dist < -r {
            return false;
        }
    }
    true
}

/// Result of 8×8 VisBuffer tile material classification.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileClassifyOutput {
    /// Screen width in pixels.
    pub width: u32,
    /// Screen height in pixels.
    pub height: u32,
    /// Tile grid width (`ceil(width / 8)`).
    pub tiles_x: u32,
    /// Tile grid height (`ceil(height / 8)`).
    pub tiles_y: u32,
    /// Maximum tiles per material stride (`tiles_x * tiles_y`).
    pub max_tiles_per_material: u32,
    /// Per-material indirect compute dispatch arguments (`[active_tiles, 1, 1]`).
    pub material_dispatch_args: Vec<GpuDispatchIndirectArgs>,
    /// Flat per-material active tile queue (`[mat_id * max_tiles_per_material + slot]`),
    /// each entry packed as `(tile_y << 16) | tile_x`.
    pub material_tile_lists: Vec<u32>,
    /// Tile classification telemetry counters.
    pub stats: GpuTileClassifyStats,
    /// `true` when executed on a live hardware `wgpu::Device` (Metal/Vulkan/DX12).
    pub used_hardware_gpu: bool,
}

impl TileClassifyOutput {
    /// Return the active `(tile_x, tile_y)` coordinates for `material_id`, sorted deterministically.
    #[must_use]
    pub fn tiles_for_material(&self, material_id: usize) -> Vec<(u32, u32)> {
        if material_id >= self.material_dispatch_args.len() {
            return Vec::new();
        }
        let count = self.material_dispatch_args[material_id].x as usize;
        let stride = self.max_tiles_per_material as usize;
        let start = material_id * stride;
        let end = (start + count).min(self.material_tile_lists.len());
        let mut coords: Vec<(u32, u32)> = self.material_tile_lists[start..end]
            .iter()
            .copied()
            .map(unpack_tile_coord)
            .collect();
        coords.sort_unstable_by_key(|&(tx, ty)| (ty, tx));
        coords
    }
}

/// Deterministic CPU mirror of `cs_classify_visbuf_tiles` (bit-exact with WGSL).
#[must_use]
pub fn classify_visbuf_tiles_cpu(
    width: u32,
    height: u32,
    material_count: u32,
    visbuffer: &[GpuVisBufferTexel],
    instance_material_ids: &[u32],
) -> TileClassifyOutput {
    let mat_count = (material_count as usize).min(MAX_CLASSIFY_MATERIALS);
    let tiles_x = width.div_ceil(TILE_CLASSIFY_SIZE);
    let tiles_y = height.div_ceil(TILE_CLASSIFY_SIZE);
    let max_tiles = tiles_x * tiles_y;
    let stride = max_tiles as usize;

    let mut material_dispatch_args = vec![GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 }; mat_count];
    let mut material_tile_lists = vec![0u32; mat_count * stride];
    let mut stats = GpuTileClassifyStats::default();

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let mut mask0 = 0u32;
            let mut mask1 = 0u32;

            for ly in 0..TILE_CLASSIFY_SIZE {
                let py = ty * TILE_CLASSIFY_SIZE + ly;
                if py >= height {
                    continue;
                }
                for lx in 0..TILE_CLASSIFY_SIZE {
                    let px = tx * TILE_CLASSIFY_SIZE + lx;
                    if px >= width {
                        continue;
                    }
                    let idx = (py as usize) * (width as usize) + (px as usize);
                    if idx >= visbuffer.len() {
                        continue;
                    }
                    let texel = visbuffer[idx];
                    if texel.depth_bits >= VISBUF_CLEAR_DEPTH_BITS
                        || texel.payload == VISBUF_CLEAR_PAYLOAD
                    {
                        continue;
                    }
                    let (instance_id, _meshlet_id, _prim_id) = unpack_visbuf_payload(texel.payload);
                    if let Some(&mat_id) = instance_material_ids.get(instance_id as usize)
                        && (mat_id as usize) < mat_count
                    {
                        if mat_id < 32 {
                            mask0 |= 1u32 << mat_id;
                        } else {
                            mask1 |= 1u32 << (mat_id - 32);
                        }
                    }
                }
            }

            stats.total_tiles += 1;
            let tile_mats = mask0.count_ones() + mask1.count_ones();
            if tile_mats > 0 {
                stats.non_empty_tiles += 1;
                stats.total_material_tile_dispatches += tile_mats;
                stats.max_materials_per_tile = stats.max_materials_per_tile.max(tile_mats);

                let packed_tile = pack_tile_coord(tx, ty);
                for (mat_id, args) in material_dispatch_args
                    .iter_mut()
                    .enumerate()
                    .take(mat_count)
                {
                    let present = if mat_id < 32 {
                        (mask0 & (1u32 << mat_id)) != 0
                    } else {
                        (mask1 & (1u32 << (mat_id - 32))) != 0
                    };
                    if present {
                        let slot = args.x as usize;
                        args.x += 1;
                        if slot < stride {
                            material_tile_lists[mat_id * stride + slot] = packed_tile;
                        }
                    }
                }
            }
        }
    }

    TileClassifyOutput {
        width,
        height,
        tiles_x,
        tiles_y,
        max_tiles_per_material: max_tiles,
        material_dispatch_args,
        material_tile_lists,
        stats,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 5. WGSL Compute Shaders (`NANITE_BVH_TRAVERSE_WGSL` & `NANITE_TILE_CLASSIFY_WGSL`)
// ============================================================================

/// WGSL compute shader for 2-level hierarchical GPU BVH culling and 4-wide cluster traversal.
pub const NANITE_BVH_TRAVERSE_WGSL: &str = r#"
const BVH4_LEAF_BIT: u32 = 0x80000000u;
const BVH4_EMPTY_CHILD: u32 = 0u;
const BVH4_LEAF_FIRST_MASK: u32 = 0x007FFFFFu;
const BVH4_LEAF_COUNT_SHIFT: u32 = 23u;
const BVH4_LEAF_COUNT_MASK: u32 = 0xFFu;
const BVH4_MAX_DEPTH: u32 = 16u;
const BVH4_STACK_CAP: u32 = 64u;
const INSTANCE_FLAG_DISABLED: u32 = 1u;

struct BvhTraverseUniforms {
    view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_error: vec4<f32>,
    counts_flags: vec4<u32>,
    viewport_params: vec4<f32>,
};

struct GpuBvh4Node {
    child_spheres: array<vec4<f32>, 4>,
    child_indices: vec4<u32>,
    child_sse_error: vec4<f32>,
};

struct GpuInstanceBvh {
    model: mat4x4<f32>,
    world_bounds_sphere: vec4<f32>,
    bvh_info: vec4<u32>,
};

struct GpuBvhClusterWorkItem {
    instance_id: u32,
    cluster_id: u32,
    node_depth: u32,
    flags: u32,
};

struct GpuBvhTraversalStatsAtomic {
    instances_tested: atomic<u32>,
    instances_culled: atomic<u32>,
    bvh_nodes_visited: atomic<u32>,
    bvh_subtrees_pruned: atomic<u32>,
    leaf_clusters_emitted: atomic<u32>,
    overflow_clusters_dropped: atomic<u32>,
    _pad0: atomic<u32>,
    _pad1: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: BvhTraverseUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstanceBvh>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<GpuBvh4Node>;
@group(0) @binding(3) var<storage, read_write> out_work_items: array<GpuBvhClusterWorkItem>;
@group(0) @binding(4) var<storage, read_write> stats: GpuBvhTraversalStatsAtomic;

fn sphere_in_frustum(sphere: vec4<f32>) -> bool {
    let center = sphere.xyz;
    let radius = sphere.w;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = uniforms.frustum_planes[i];
        let dist = dot(p.xyz, center) + p.w;
        if (dist < -radius) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cs_bvh_cull_and_traverse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let inst_idx = gid.x;
    let instance_count = uniforms.counts_flags.x;
    if (inst_idx >= instance_count) {
        return;
    }

    atomicAdd(&stats.instances_tested, 1u);

    let inst = instances[inst_idx];
    let flags = inst.bvh_info.w;
    if ((flags & INSTANCE_FLAG_DISABLED) != 0u) {
        atomicAdd(&stats.instances_culled, 1u);
        return;
    }

    // Level 0: O(1) instance world bounding sphere vs 6 frustum planes.
    if (!sphere_in_frustum(inst.world_bounds_sphere)) {
        atomicAdd(&stats.instances_culled, 1u);
        return;
    }

    let root_node = inst.bvh_info.x;
    let cluster_base = inst.bvh_info.y;
    let instance_id = inst.bvh_info.z;
    let node_count = uniforms.counts_flags.y;
    let output_capacity = uniforms.counts_flags.z;
    if (root_node >= node_count) {
        return;
    }

    let sx = length(inst.model[0].xyz);
    let sy = length(inst.model[1].xyz);
    let sz = length(inst.model[2].xyz);
    let max_scale = max(sx, max(sy, sz));

    var stack_node: array<u32, 64>;
    var stack_depth: array<u32, 64>;
    var sp: u32 = 0u;
    stack_node[0u] = root_node;
    stack_depth[0u] = 0u;
    sp = 1u;

    var local_nodes_visited: u32 = 0u;
    var local_subtrees_pruned: u32 = 0u;
    var local_overflow: u32 = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack_node[sp];
        let depth = stack_depth[sp];
        if (node_idx >= node_count) {
            continue;
        }

        local_nodes_visited = local_nodes_visited + 1u;
        let node = bvh_nodes[node_idx];

        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            let child_code = node.child_indices[c];
            if (child_code == BVH4_EMPTY_CHILD) {
                continue;
            }

            let local_sphere = node.child_spheres[c];
            let world_center = (inst.model * vec4<f32>(local_sphere.xyz, 1.0)).xyz;
            let world_sphere = vec4<f32>(world_center, local_sphere.w * max_scale);

            if (!sphere_in_frustum(world_sphere)) {
                local_subtrees_pruned = local_subtrees_pruned + 1u;
                continue;
            }

            if ((child_code & BVH4_LEAF_BIT) != 0u) {
                let first_cluster = child_code & BVH4_LEAF_FIRST_MASK;
                let count = (child_code >> BVH4_LEAF_COUNT_SHIFT) & BVH4_LEAF_COUNT_MASK;
                if (count > 0u) {
                    let base_slot = atomicAdd(&stats._pad0, count);
                    for (var i: u32 = 0u; i < count; i = i + 1u) {
                        let slot = base_slot + i;
                        if (slot < output_capacity) {
                            out_work_items[slot] = GpuBvhClusterWorkItem(
                                instance_id,
                                cluster_base + first_cluster + i,
                                depth,
                                flags
                            );
                            atomicAdd(&stats.leaf_clusters_emitted, 1u);
                        } else {
                            local_overflow = local_overflow + 1u;
                        }
                    }
                }
            } else {
                let next_depth = depth + 1u;
                if (next_depth < BVH4_MAX_DEPTH && sp < BVH4_STACK_CAP) {
                    stack_node[sp] = root_node + child_code;
                    stack_depth[sp] = next_depth;
                    sp = sp + 1u;
                }
            }
        }
    }

    if (local_nodes_visited > 0u) {
        atomicAdd(&stats.bvh_nodes_visited, local_nodes_visited);
    }
    if (local_subtrees_pruned > 0u) {
        atomicAdd(&stats.bvh_subtrees_pruned, local_subtrees_pruned);
    }
    if (local_overflow > 0u) {
        atomicAdd(&stats.overflow_clusters_dropped, local_overflow);
    }
}
"#;

/// WGSL compute shader for 8×8 VisBuffer tile material classification and indirect dispatch building.
pub const NANITE_TILE_CLASSIFY_WGSL: &str = r#"
const VISBUF_CLEAR_DEPTH_BITS: u32 = 0x3F800000u;
const VISBUF_CLEAR_PAYLOAD: u32 = 0xFFFFFFFFu;
const VISBUF_INSTANCE_MASK: u32 = 0x3FFFu;
const MAX_MATERIALS: u32 = 64u;

struct TileClassifyUniforms {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
    max_tiles_per_material: u32,
    material_count: u32,
    instance_count: u32,
    _pad: u32,
};

struct VisBufTexel {
    depth_bits: u32,
    payload: u32,
};

struct DispatchIndirectArgsAtomic {
    x: atomic<u32>,
    y: u32,
    z: u32,
};

struct TileClassifyStatsAtomic {
    total_tiles: atomic<u32>,
    non_empty_tiles: atomic<u32>,
    total_material_tile_dispatches: atomic<u32>,
    max_materials_per_tile: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: TileClassifyUniforms;
@group(0) @binding(1) var<storage, read> visbuffer: array<VisBufTexel>;
@group(0) @binding(2) var<storage, read> instance_material_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> material_tile_lists: array<u32>;
@group(0) @binding(4) var<storage, read_write> material_dispatch_args: array<DispatchIndirectArgsAtomic>;
@group(0) @binding(5) var<storage, read_write> stats: TileClassifyStatsAtomic;

var<workgroup> wg_mat_mask: array<atomic<u32>, 2>;

@compute @workgroup_size(8, 8, 1)
fn cs_classify_visbuf_tiles(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile_x = wg_id.x;
    let tile_y = wg_id.y;
    let tid = lid.y * 8u + lid.x;

    // Step 1: Clear 64-bit shared-memory material bitmask (8 bytes total).
    if (tid < 2u) {
        atomicStore(&wg_mat_mask[tid], 0u);
    }
    workgroupBarrier();

    // Step 2: Each thread reads 1 VisBuffer pixel and sets its material bit in shared memory.
    let px = tile_x * 8u + lid.x;
    let py = tile_y * 8u + lid.y;
    if (tile_x < uniforms.tiles_x && tile_y < uniforms.tiles_y && px < uniforms.width && py < uniforms.height) {
        let texel = visbuffer[py * uniforms.width + px];
        if (texel.depth_bits < VISBUF_CLEAR_DEPTH_BITS && texel.payload != VISBUF_CLEAR_PAYLOAD) {
            let instance_id = (texel.payload >> 18u) & VISBUF_INSTANCE_MASK;
            if (instance_id < uniforms.instance_count) {
                let mat_id = instance_material_ids[instance_id];
                if (mat_id < uniforms.material_count && mat_id < MAX_MATERIALS) {
                    let word = mat_id >> 5u;
                    let bit = 1u << (mat_id & 31u);
                    atomicOr(&wg_mat_mask[word], bit);
                }
            }
        }
    }
    workgroupBarrier();

    if (tile_x >= uniforms.tiles_x || tile_y >= uniforms.tiles_y) {
        return;
    }

    let mask0 = atomicLoad(&wg_mat_mask[0u]);
    let mask1 = atomicLoad(&wg_mat_mask[1u]);

    // Step 3a: Thread 0 updates tile classification telemetry.
    if (tid == 0u) {
        atomicAdd(&stats.total_tiles, 1u);
        let tile_mat_count = countOneBits(mask0) + countOneBits(mask1);
        if (tile_mat_count > 0u) {
            atomicAdd(&stats.non_empty_tiles, 1u);
            atomicAdd(&stats.total_material_tile_dispatches, tile_mat_count);
            atomicMax(&stats.max_materials_per_tile, tile_mat_count);
        }
    }

    // Step 3b: Threads 0..64 emit active tile into their material's compact queue + indirect args.
    if (tid < uniforms.material_count && tid < MAX_MATERIALS) {
        let word_val = select(mask0, mask1, tid >= 32u);
        let bit = 1u << (tid & 31u);
        if ((word_val & bit) != 0u) {
            let slot = atomicAdd(&material_dispatch_args[tid].x, 1u);
            if (slot < uniforms.max_tiles_per_material) {
                let packed_tile = ((tile_y & 0xFFFFu) << 16u) | (tile_x & 0xFFFFu);
                material_tile_lists[tid * uniforms.max_tiles_per_material + slot] = packed_tile;
            }
        }
    }
}
"#;

// ============================================================================
// 6. Hardware `wgpu 30` Compute Pipelines
// ============================================================================

/// Hardware `wgpu 30` compute pipeline for 2-level hierarchical 4-wide BVH cluster traversal.
#[derive(Debug)]
pub struct HardwareBvhClusterTraverser {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl HardwareBvhClusterTraverser {
    /// Compile [`NANITE_BVH_TRAVERSE_WGSL`] and create the compute pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_bvh_traverse_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_bvh_traverse_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_BVH_TRAVERSE_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_bvh_traverse_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_bvh_cull_and_traverse"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_bvh_cull_and_traverse"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            pipeline,
        }
    }

    /// Execute 2-level hierarchical BVH traversal on a live `wgpu::Device` and read back results.
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuBvhTraverseUniforms,
        instances: &[GpuInstanceBvh],
        bvh_nodes: &[GpuBvh4Node],
    ) -> Result<BvhTraversalOutput, RenderHardwareError> {
        let output_capacity = uniforms.counts_flags[2].max(1) as usize;

        let dummy_inst = [GpuInstanceBvh::default()];
        let inst_slice = if instances.is_empty() {
            &dummy_inst[..]
        } else {
            instances
        };
        let dummy_node = [GpuBvh4Node::default()];
        let node_slice = if bvh_nodes.is_empty() {
            &dummy_node[..]
        } else {
            bvh_nodes
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_bvh_uniforms"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_bvh_instances"),
            contents: bytemuck::cast_slice(inst_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_bvh_nodes"),
            contents: bytemuck::cast_slice(node_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let work_bytes = (output_capacity * size_of::<GpuBvhClusterWorkItem>()) as u64;
        let out_work_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_bvh_out_work_items"),
            size: work_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let init_stats = GpuBvhTraversalStats::default();
        let stats_bytes = size_of::<GpuBvhTraversalStats>() as u64;
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_bvh_stats"),
            contents: bytemuck::bytes_of(&init_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_bvh_traverse_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_work_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let staging_work = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_bvh_staging_work"),
            size: work_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_bvh_staging_stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_bvh_traverse_encoder"),
        });

        if !instances.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_bvh_traverse_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (instances.len() as u32).div_ceil(BVH_TRAVERSE_WORKGROUP_SIZE);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&out_work_buf, 0, &staging_work, 0, work_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &staging_stats, 0, stats_bytes);
        queue.submit(Some(encoder.finish()));

        let work_raw = read_staging_bytes(device, &staging_work)?;
        let stats_raw = read_staging_bytes(device, &staging_stats)?;

        let mut stats: GpuBvhTraversalStats = *bytemuck::from_bytes(&stats_raw);
        // Clear internal atomic write cursor before returning stats.
        stats._pad0 = 0;
        stats._pad1 = 0;

        let all_items: &[GpuBvhClusterWorkItem] = bytemuck::cast_slice(&work_raw);
        let emitted = (stats.leaf_clusters_emitted as usize).min(all_items.len());
        let mut work_items = all_items[..emitted].to_vec();
        work_items.sort_unstable();

        Ok(BvhTraversalOutput {
            work_items,
            stats,
            used_hardware_gpu: true,
        })
    }

    /// Execute on hardware [`WgpuRenderDevice`] when available, or fall back seamlessly to
    /// [`traverse_bvh_cpu`].
    pub fn execute_or_fallback(
        device_wrap: &WgpuRenderDevice,
        uniforms: &GpuBvhTraverseUniforms,
        instances: &[GpuInstanceBvh],
        bvh_nodes: &[GpuBvh4Node],
    ) -> Result<BvhTraversalOutput, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let traverser = Self::new(device);
            traverser.execute(device, queue, uniforms, instances, bvh_nodes)
        } else {
            Ok(traverse_bvh_cpu(uniforms, instances, bvh_nodes))
        }
    }
}

/// Hardware `wgpu 30` compute pipeline for 8×8 VisBuffer tile material classification.
#[derive(Debug)]
pub struct HardwareVisBufTileClassifier {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl HardwareVisBufTileClassifier {
    /// Compile [`NANITE_TILE_CLASSIFY_WGSL`] and create the compute pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_tile_classify_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_tile_classify_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_TILE_CLASSIFY_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_tile_classify_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_classify_visbuf_tiles"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_classify_visbuf_tiles"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            pipeline,
        }
    }

    /// Execute 8×8 VisBuffer tile classification on a live `wgpu::Device` and read back results.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        material_count: u32,
        visbuffer: &[GpuVisBufferTexel],
        instance_material_ids: &[u32],
    ) -> Result<TileClassifyOutput, RenderHardwareError> {
        let mat_count = (material_count as usize).min(MAX_CLASSIFY_MATERIALS);
        let tiles_x = width.div_ceil(TILE_CLASSIFY_SIZE);
        let tiles_y = height.div_ceil(TILE_CLASSIFY_SIZE);
        let max_tiles = tiles_x * tiles_y;
        let stride = max_tiles as usize;

        if width == 0 || height == 0 || mat_count == 0 {
            return Ok(TileClassifyOutput {
                width,
                height,
                tiles_x,
                tiles_y,
                max_tiles_per_material: max_tiles,
                material_dispatch_args: vec![
                    GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 };
                    mat_count
                ],
                material_tile_lists: vec![0u32; mat_count * stride],
                stats: GpuTileClassifyStats::default(),
                used_hardware_gpu: true,
            });
        }

        let uniforms = GpuTileClassifyUniforms {
            width,
            height,
            tiles_x,
            tiles_y,
            max_tiles_per_material: max_tiles,
            material_count: mat_count as u32,
            instance_count: instance_material_ids.len() as u32,
            _pad: 0,
        };

        let dummy_texel = [GpuVisBufferTexel::default()];
        let vis_slice = if visbuffer.is_empty() {
            &dummy_texel[..]
        } else {
            visbuffer
        };
        let dummy_mat = [0u32];
        let inst_mat_slice = if instance_material_ids.is_empty() {
            &dummy_mat[..]
        } else {
            instance_material_ids
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let visbuf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_visbuf"),
            contents: bytemuck::cast_slice(vis_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inst_mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_inst_mats"),
            contents: bytemuck::cast_slice(inst_mat_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let tile_list_len = (mat_count * stride).max(1);
        let tile_list_bytes = (tile_list_len * size_of::<u32>()) as u64;
        let init_tile_lists = vec![0u32; tile_list_len];
        let tile_lists_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_lists"),
            contents: bytemuck::cast_slice(&init_tile_lists),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let init_args = vec![GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 }; mat_count];
        let args_bytes = (mat_count * size_of::<GpuDispatchIndirectArgs>()) as u64;
        let args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_dispatch_args"),
            contents: bytemuck::cast_slice(&init_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let init_stats = GpuTileClassifyStats::default();
        let stats_bytes = size_of::<GpuTileClassifyStats>() as u64;
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_tile_classify_stats"),
            contents: bytemuck::bytes_of(&init_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_tile_classify_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: visbuf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inst_mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tile_lists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let staging_lists = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_tile_classify_staging_lists"),
            size: tile_list_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_tile_classify_staging_args"),
            size: args_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_tile_classify_staging_stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_tile_classify_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_tile_classify_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        encoder.copy_buffer_to_buffer(&tile_lists_buf, 0, &staging_lists, 0, tile_list_bytes);
        encoder.copy_buffer_to_buffer(&args_buf, 0, &staging_args, 0, args_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &staging_stats, 0, stats_bytes);
        queue.submit(Some(encoder.finish()));

        let lists_raw = read_staging_bytes(device, &staging_lists)?;
        let args_raw = read_staging_bytes(device, &staging_args)?;
        let stats_raw = read_staging_bytes(device, &staging_stats)?;

        let material_dispatch_args: Vec<GpuDispatchIndirectArgs> =
            bytemuck::cast_slice(&args_raw).to_vec();
        let mut material_tile_lists: Vec<u32> = bytemuck::cast_slice(&lists_raw).to_vec();
        let stats: GpuTileClassifyStats = *bytemuck::from_bytes(&stats_raw);

        // Sort each material's active tile range into canonical row-major (tile_y, tile_x) order
        // so GPU output matches CPU reference bit-for-bit regardless of workgroup scheduling.
        for (mat_id, args) in material_dispatch_args.iter().enumerate() {
            let count = (args.x as usize).min(stride);
            let start = mat_id * stride;
            let end = (start + count).min(material_tile_lists.len());
            material_tile_lists[start..end].sort_unstable();
        }

        Ok(TileClassifyOutput {
            width,
            height,
            tiles_x,
            tiles_y,
            max_tiles_per_material: max_tiles,
            material_dispatch_args,
            material_tile_lists,
            stats,
            used_hardware_gpu: true,
        })
    }

    /// Execute on hardware [`WgpuRenderDevice`] when available, or fall back seamlessly to
    /// [`classify_visbuf_tiles_cpu`].
    pub fn execute_or_fallback(
        device_wrap: &WgpuRenderDevice,
        width: u32,
        height: u32,
        material_count: u32,
        visbuffer: &[GpuVisBufferTexel],
        instance_material_ids: &[u32],
    ) -> Result<TileClassifyOutput, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let classifier = Self::new(device);
            classifier.execute(
                device,
                queue,
                width,
                height,
                material_count,
                visbuffer,
                instance_material_ids,
            )
        } else {
            Ok(classify_visbuf_tiles_cpu(
                width,
                height,
                material_count,
                visbuffer,
                instance_material_ids,
            ))
        }
    }
}

fn read_staging_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|e| RenderHardwareError::Execution(format!("buffer map channel closed: {e}")))??;
    let data = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("get_mapped_range failed: {e}")))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

// ============================================================================
// 7. Unit & Live Apple Metal `wgpu 30` Hardware Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;

    fn make_perspective_cam(eye: Vec3, target: Vec3, aspect: f32) -> Mat4 {
        let mut cam = PerspectiveCamera3D::new(eye, 60.0, aspect);
        cam.look_at(target, Vec3::Y);
        cam.view_projection_matrix()
    }

    fn make_grid_clusters(
        nx: usize,
        ny: usize,
        nz: usize,
        spacing: f32,
        radius: f32,
    ) -> Vec<GpuClusterBounds> {
        let mut clusters = Vec::with_capacity(nx * ny * nz);
        let ox = (nx as f32 - 1.0) * 0.5 * spacing;
        let oy = (ny as f32 - 1.0) * 0.5 * spacing;
        let oz = (nz as f32 - 1.0) * 0.5 * spacing;
        let mut idx = 0u32;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let center = [
                        (x as f32) * spacing - ox,
                        (y as f32) * spacing - oy,
                        (z as f32) * spacing - oz,
                    ];
                    clusters.push(GpuClusterBounds::new(
                        center,
                        radius,
                        [0.0, 0.0, 1.0],
                        1.0,
                        center,
                        radius,
                        0.05 * ((idx % 4) as f32),
                        1.0e24,
                        idx * 384,
                        384,
                        0,
                        0,
                    ));
                    idx += 1;
                }
            }
        }
        clusters
    }

    #[test]
    fn bvh4_leaf_and_tile_pack_roundtrip() {
        for &(first, count) in &[(0u32, 1u32), (42, 4), (100_000, 16), (0x007F_FFFF, 255)] {
            let code = encode_bvh4_leaf(first, count);
            assert!(is_bvh4_leaf(code));
            assert_ne!(code, BVH4_EMPTY_CHILD);
            assert_eq!(decode_bvh4_leaf(code), (first, count));
        }
        assert!(!is_bvh4_leaf(BVH4_EMPTY_CHILD));
        assert!(!is_bvh4_leaf(1));
        assert!(!is_bvh4_leaf(0x7FFF_FFFF));

        for &(tx, ty) in &[(0u32, 0u32), (17, 42), (4095, 2160), (65_535, 65_535)] {
            let packed = pack_tile_coord(tx, ty);
            assert_eq!(unpack_tile_coord(packed), (tx, ty));
        }
    }

    #[test]
    fn bvh4_builder_creates_balanced_multi_level_hierarchy() {
        let clusters = make_grid_clusters(8, 4, 4, 2.0, 0.6); // 128 clusters
        let bvh = ClusterBvh4Builder::build_from_clusters(&clusters);

        assert_eq!(bvh.leaf_cluster_count, 128);
        assert_eq!(bvh.cluster_order.len(), 128);
        assert!(
            bvh.nodes.len() >= 5,
            "expected multi-level 4-wide BVH, got {} nodes",
            bvh.nodes.len()
        );
        assert!(
            bvh.max_depth >= 2,
            "expected depth >= 2 for 128 clusters, got {}",
            bvh.max_depth
        );
        assert!(bvh.max_depth < BVH4_MAX_DEPTH);

        // Verify every original cluster index appears exactly once in cluster_order.
        let mut seen = vec![false; 128];
        for &orig in &bvh.cluster_order {
            assert!(!seen[orig as usize], "duplicate cluster index {orig}");
            seen[orig as usize] = true;
        }
        assert!(seen.into_iter().all(|s| s));

        // Verify root sphere conservatively encloses every cluster sphere.
        let rc = Vec3::new(bvh.root_sphere[0], bvh.root_sphere[1], bvh.root_sphere[2]);
        let rr = bvh.root_sphere[3];
        for c in &clusters {
            let cc = Vec3::new(c.bounds_sphere[0], c.bounds_sphere[1], c.bounds_sphere[2]);
            let cr = c.bounds_sphere[3];
            assert!(
                rc.distance(cc) + cr <= rr + 1.0e-4,
                "root sphere failed to enclose cluster at {cc:?}"
            );
        }
    }

    #[test]
    fn nanite_bvh_and_tile_wgsl_validate_on_metal_wgpu() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _traverser = HardwareBvhClusterTraverser::new(device);
        let _classifier = HardwareVisBufTileClassifier::new(device);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "WGSL validation error on Metal/wgpu: {err:?}"
        );
    }

    #[test]
    fn nanite_bvh_traversal_metal_gpu_matches_cpu_with_instance_and_subtree_pruning() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();

        // Build a large 16x4x4 = 256-cluster wide mesh spanning X in [-30, +30] so that
        // a partially-visible instance straddling the frustum boundary prunes off-screen subtrees!
        let clusters = make_grid_clusters(16, 4, 4, 4.0, 0.8);
        let bvh = ClusterBvh4Builder::build_from_clusters(&clusters);
        assert!(bvh.max_depth >= 2);

        let eye = Vec3::new(0.0, 0.0, 25.0);
        let view_proj = make_perspective_cam(eye, Vec3::ZERO, 16.0 / 9.0);

        let instances = vec![
            // Instance 0: Straddling center of frustum (wide X in [-30, +30] -> left/right subtrees pruned!).
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
                &bvh,
                0,
                0,
                100,
                0,
            ),
            // Instance 1: Partially on-screen to the right (straddles right frustum plane -> many subtrees pruned!).
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(35.0, 0.0, -5.0)),
                &bvh,
                0,
                1000,
                101,
                0,
            ),
            // Instance 2: Completely off-screen to the far left -> culled at Level 0!
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(-250.0, 0.0, 0.0)),
                &bvh,
                0,
                2000,
                102,
                0,
            ),
            // Instance 3: Completely behind camera -> culled at Level 0!
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(0.0, 0.0, 120.0)),
                &bvh,
                0,
                3000,
                103,
                0,
            ),
            // Instance 4: Explicitly disabled -> culled at Level 0!
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)),
                &bvh,
                0,
                4000,
                104,
                INSTANCE_BVH_FLAG_DISABLED,
            ),
            // Instance 5: Small scaled instance well inside frustum -> all 256 clusters visible!
            GpuInstanceBvh::from_model_and_bvh(
                Mat4::from_translation(Vec3::new(0.0, 0.0, -10.0))
                    * Mat4::from_scale(Vec3::splat(0.1)),
                &bvh,
                0,
                5000,
                105,
                0,
            ),
        ];

        let output_capacity = (instances.len() * clusters.len()) as u32;
        let uniforms = GpuBvhTraverseUniforms::new(
            view_proj,
            eye,
            instances.len() as u32,
            bvh.nodes.len() as u32,
            output_capacity,
        );

        let cpu_out = traverse_bvh_cpu(&uniforms, &instances, &bvh.nodes);
        let gpu_out = HardwareBvhClusterTraverser::execute_or_fallback(
            &device_wrap,
            &uniforms,
            &instances,
            &bvh.nodes,
        )
        .expect("GPU BVH traversal executes cleanly");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute live BVH traversal compute shader"
            );
        }

        // Verify culling effectiveness.
        assert_eq!(cpu_out.stats.instances_tested, 6);
        assert_eq!(
            cpu_out.stats.instances_culled, 3,
            "expected 3 off-screen/disabled instances culled"
        );
        assert!(
            cpu_out.stats.bvh_subtrees_pruned > 0,
            "expected multi-level BVH subtree pruning > 0, got {}",
            cpu_out.stats.bvh_subtrees_pruned
        );
        assert!(cpu_out.stats.bvh_nodes_visited > 0);
        assert!(cpu_out.stats.leaf_clusters_emitted > 256);
        assert!(cpu_out.stats.leaf_clusters_emitted < 3 * 256);
        assert_eq!(cpu_out.stats.overflow_clusters_dropped, 0);

        // Verify exact Metal GPU vs CPU parity on stats and emitted (instance_id, cluster_id) set.
        assert_eq!(gpu_out.stats, cpu_out.stats);
        assert_eq!(gpu_out.work_items, cpu_out.work_items);
    }

    #[test]
    fn nanite_tile_classifier_metal_gpu_matches_cpu_with_5_materials_and_empty_tiles() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();

        // 40x24 viewport = 5x3 = 15 tiles (8x8 each).
        let width = 40u32;
        let height = 24u32;
        let material_count = 8u32; // 5 active materials (0..5), 3 unused materials (5..8)
        let mut visbuffer = vec![GpuVisBufferTexel::default(); (width * height) as usize];

        // 8 instances mapped to 5 distinct materials (0..=4), including multiple instances sharing a material.
        let instance_material_ids: Vec<u32> = vec![
            0, // inst 0 -> mat 0
            1, // inst 1 -> mat 1
            2, // inst 2 -> mat 2
            3, // inst 3 -> mat 3
            4, // inst 4 -> mat 4
            0, // inst 5 -> mat 0 (duplicate material on same tile tests deduplication!)
            2, // inst 6 -> mat 2
            4, // inst 7 -> mat 4
        ];

        let mut set_px =
            |x: u32, y: u32, depth: f32, inst_id: u32, meshlet_id: u32, prim_id: u32| {
                visbuffer[(y * width + x) as usize] =
                    GpuVisBufferTexel::from_depth_ids(depth, inst_id, meshlet_id, prim_id);
            };

        // Tile (0, 0): Mat 0 only (from two different instances 0 and 5 -> must deduplicate to 1 tile!).
        set_px(1, 1, 0.4, 0, 1, 0);
        set_px(5, 6, 0.3, 5, 2, 7);

        // Tile (1, 0): Disjoint Mat 1 only.
        set_px(10, 2, 0.5, 1, 0, 3);

        // Tile (2, 0): Empty sky/background (zero pixels written -> must NOT be dispatched!).

        // Tile (3, 1): Overlapping 3 materials (Mat 0, Mat 2, Mat 4).
        set_px(25, 9, 0.2, 0, 4, 1);
        set_px(26, 10, 0.25, 2, 5, 2);
        set_px(27, 11, 0.3, 4, 6, 3);
        set_px(28, 12, 0.35, 6, 7, 4); // another Mat 2 pixel (deduplicated)

        // Tile (4, 2): Overlapping ALL 5 active materials (Mat 0, 1, 2, 3, 4) -> peak = 5!
        set_px(32, 16, 0.1, 0, 1, 0);
        set_px(33, 17, 0.1, 1, 1, 1);
        set_px(34, 18, 0.1, 2, 1, 2);
        set_px(35, 19, 0.1, 3, 1, 3);
        set_px(36, 20, 0.1, 7, 1, 4);

        // Tile (0, 2): Disjoint Mat 3 only.
        set_px(3, 21, 0.6, 3, 9, 5);

        let cpu_out = classify_visbuf_tiles_cpu(
            width,
            height,
            material_count,
            &visbuffer,
            &instance_material_ids,
        );
        let gpu_out = HardwareVisBufTileClassifier::execute_or_fallback(
            &device_wrap,
            width,
            height,
            material_count,
            &visbuffer,
            &instance_material_ids,
        )
        .expect("GPU 8x8 tile material classifier executes cleanly");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute live 8x8 tile classifier compute shader"
            );
        }

        // Verify exact tile counts & indirect dispatch arguments:
        // Total tiles = 15, non-empty tiles = 5 (10 completely empty background tiles skipped!).
        assert_eq!(cpu_out.stats.total_tiles, 15);
        assert_eq!(cpu_out.stats.non_empty_tiles, 5);
        assert_eq!(cpu_out.stats.max_materials_per_tile, 5);
        // Active tile counts per material:
        // Mat 0: (0,0), (3,1), (4,2) -> 3
        // Mat 1: (1,0), (4,2)        -> 2
        // Mat 2: (3,1), (4,2)        -> 2
        // Mat 3: (0,2), (4,2)        -> 2
        // Mat 4: (3,1), (4,2)        -> 2
        // Mat 5..8: unused           -> 0 each
        // Total material-tile dispatches = 3 + 2 + 2 + 2 + 2 = 11 (vs 15 * 8 = 120 brute-force!).
        assert_eq!(cpu_out.stats.total_material_tile_dispatches, 11);

        assert_eq!(
            cpu_out.material_dispatch_args[0],
            GpuDispatchIndirectArgs { x: 3, y: 1, z: 1 }
        );
        assert_eq!(
            cpu_out.material_dispatch_args[1],
            GpuDispatchIndirectArgs { x: 2, y: 1, z: 1 }
        );
        assert_eq!(
            cpu_out.material_dispatch_args[2],
            GpuDispatchIndirectArgs { x: 2, y: 1, z: 1 }
        );
        assert_eq!(
            cpu_out.material_dispatch_args[3],
            GpuDispatchIndirectArgs { x: 2, y: 1, z: 1 }
        );
        assert_eq!(
            cpu_out.material_dispatch_args[4],
            GpuDispatchIndirectArgs { x: 2, y: 1, z: 1 }
        );
        for mat_id in 5..8usize {
            assert_eq!(
                cpu_out.material_dispatch_args[mat_id],
                GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 },
                "unused material {mat_id} must dispatch 0 workgroups"
            );
        }

        assert_eq!(cpu_out.tiles_for_material(0), vec![(0, 0), (3, 1), (4, 2)]);
        assert_eq!(cpu_out.tiles_for_material(1), vec![(1, 0), (4, 2)]);
        assert_eq!(cpu_out.tiles_for_material(2), vec![(3, 1), (4, 2)]);
        assert_eq!(cpu_out.tiles_for_material(3), vec![(0, 2), (4, 2)]);
        assert_eq!(cpu_out.tiles_for_material(4), vec![(3, 1), (4, 2)]);

        // Bit-exact Metal GPU vs CPU parity!
        assert_eq!(gpu_out.stats, cpu_out.stats);
        assert_eq!(
            gpu_out.material_dispatch_args,
            cpu_out.material_dispatch_args
        );
        assert_eq!(gpu_out.material_tile_lists, cpu_out.material_tile_lists);
    }

    #[test]
    fn nanite_tile_classifier_handles_high_material_ids_32_to_63_and_non_multiple_of_8_viewport() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();

        // Non-multiple-of-8 viewport (13x11 -> 2x2 = 4 tiles) testing upper 32-bit word (mat 32..63).
        let width = 13u32;
        let height = 11u32;
        let material_count = 64u32;
        let mut visbuffer = vec![GpuVisBufferTexel::default(); (width * height) as usize];
        let instance_material_ids = vec![0u32, 31, 32, 63];

        visbuffer[0] = GpuVisBufferTexel::from_depth_ids(0.2, 0, 0, 0); // tile (0,0) -> mat 0
        visbuffer[(10 * width + 12) as usize] = GpuVisBufferTexel::from_depth_ids(0.3, 2, 1, 1); // tile (1,1) -> mat 32
        visbuffer[(9 * width + 11) as usize] = GpuVisBufferTexel::from_depth_ids(0.4, 3, 2, 2); // tile (1,1) -> mat 63
        visbuffer[(2 * width + 10) as usize] = GpuVisBufferTexel::from_depth_ids(0.5, 1, 3, 3); // tile (1,0) -> mat 31

        let cpu_out = classify_visbuf_tiles_cpu(
            width,
            height,
            material_count,
            &visbuffer,
            &instance_material_ids,
        );
        let gpu_out = HardwareVisBufTileClassifier::execute_or_fallback(
            &device_wrap,
            width,
            height,
            material_count,
            &visbuffer,
            &instance_material_ids,
        )
        .expect("high-material non-multiple-of-8 tile classify executes cleanly");

        assert_eq!(cpu_out.tiles_x, 2);
        assert_eq!(cpu_out.tiles_y, 2);
        assert_eq!(cpu_out.stats.total_tiles, 4);
        assert_eq!(cpu_out.stats.non_empty_tiles, 3);
        assert_eq!(cpu_out.stats.total_material_tile_dispatches, 4);
        assert_eq!(cpu_out.stats.max_materials_per_tile, 2);
        assert_eq!(cpu_out.tiles_for_material(0), vec![(0, 0)]);
        assert_eq!(cpu_out.tiles_for_material(31), vec![(1, 0)]);
        assert_eq!(cpu_out.tiles_for_material(32), vec![(1, 1)]);
        assert_eq!(cpu_out.tiles_for_material(63), vec![(1, 1)]);

        assert_eq!(gpu_out.stats, cpu_out.stats);
        assert_eq!(
            gpu_out.material_dispatch_args,
            cpu_out.material_dispatch_args
        );
        assert_eq!(gpu_out.material_tile_lists, cpu_out.material_tile_lists);
    }
}
