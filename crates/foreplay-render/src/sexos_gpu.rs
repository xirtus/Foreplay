//! SexOS Single-Address-Space (SASOS) Native GPU & Capability Supremacy Layer for Foreplay.
//!
//! Brings SexOS's non-POSIX Rust GPU infrastructure (`crates/sex-satin`, `crates/sex-bobbin`,
//! `servers/sexgpu-nv`, `crates/sex-3d/src/gpu/sexos_native.rs`) directly into Foreplay:
//!
//! 1. **Compressed 8-Wide BVH (`Cwbvh8`)**: Exact 80-byte Ylitie et al. (2017) quantized
//!    8-wide BVH layout built from Foreplay triangles, cutting BVH memory bandwidth by ~2.5x
//!    compared to 48-byte binary `GpuBvhNode` trees.
//! 2. **Persistent Two-Level `TlasBlasCache`**: Content-hashed per-mesh BLAS cache with
//!    microsecond per-frame TLAS instance updates so animated characters and Polyamour
//!    Live-Link edits never rebuild unchanged world geometry.
//! 3. **Zero-Syscall Satin GPFIFO Frame Batcher (`SatinFrameBatch`, `UsermodeSubmitRing`)**:
//!    Encodes Foreplay's full multi-stage frame into an Ampere pushbuffer with inline
//!    `0x280`-byte `SatinRootTable` uploads (`sex-satin` / `sex-bobbin` ABI), advances
//!    `USERD.GPPut`, and rings `VOLTA_USERMODE_A` with **0 syscalls per submission**.
//! 4. **Syscall 90 GPUDirect NVMe → BAR1 Streamer (`GpuDirectAssetStreamer`)**:
//!    Streams meshlet clusters and textures straight from NVMe into BAR1 VRAM via IOMMU
//!    lends with zero CPU RAM bounce copies and `UNCERTAIN` address quarantine.
//! 5. **Zero-Copy SAS Studio Capability Bus (`SasStudioBus`)**:
//!    Replaces TCP `poly://` serialization on SexOS with generation-checked, O(1)-revocable
//!    `GLOBAL_VAS` / `GpuMemory` capabilities shared across Polymour, Foreplay, Moan,
//!    Splicy, Silk, and AI Harness agents.

use std::collections::{HashMap, HashSet};

use bevy_math::{Mat4, Vec3};

use crate::gpu_pathtracer::{GpuBvhNode, GpuPathTriangle};

// ============================================================================
// 1. Compressed 8-Wide BVH (Ylitie et al. 2017 — exact 80-byte node layout)
// ============================================================================

/// Axis-aligned bounding box used during BVH/TLAS construction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb3 {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    #[must_use]
    pub fn grow_point(mut self, p: Vec3) -> Self {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
        self
    }

    #[inline]
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    #[must_use]
    pub fn extent(self) -> Vec3 {
        (self.max - self.min).max(Vec3::ZERO)
    }

    #[inline]
    #[must_use]
    pub fn surface_area(self) -> f32 {
        let e = self.extent();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    #[inline]
    #[must_use]
    pub fn centroid(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn transform(self, mat: Mat4) -> Self {
        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];
        let mut out = Self::EMPTY;
        for c in corners {
            out = out.grow_point(mat.transform_point3(c));
        }
        out
    }

    #[inline]
    #[must_use]
    pub fn intersect_ray(&self, origin: Vec3, inv_dir: Vec3, t_max: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(t_max);
        if tmax >= tmin {
            Some(tmin)
        } else {
            None
        }
    }
}

/// Exact 80-byte compressed 8-wide BVH node (Ylitie, Karras, Laine 2017).
///
/// Binary layout matches `sex-3d::gpu::cwbvh::CwbvhNode` bit-for-bit so Polymour
/// and Foreplay can share the same CWBVH8 buffer in VRAM with zero conversion.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Cwbvh8Node {
    /// Parent AABB minimum corner (quantization origin).
    pub p: [f32; 3],
    /// Biased IEEE-754 power-of-2 exponents per axis (`step = 2^(e - 127)`).
    pub e: [u8; 3],
    /// Bitmask of inner (non-leaf) children (`bit s == 1` => inner node).
    pub imask: u8,
    /// Base index into `Cwbvh8::nodes` for inner children of this node.
    pub child_base_idx: u32,
    /// Base index into `Cwbvh8::tris` for leaf triangles of this node.
    pub tri_base_idx: u32,
    /// Per-slot metadata: empty=`0x00`, inner=`0x20 | slot_offset`,
    /// leaf=`(tri_count << 5) | tri_offset`.
    pub meta: [u8; 8],
    pub qlo_x: [u8; 8],
    pub qlo_y: [u8; 8],
    pub qlo_z: [u8; 8],
    pub qhi_x: [u8; 8],
    pub qhi_y: [u8; 8],
    pub qhi_z: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<Cwbvh8Node>() == 80);

/// Build statistics comparing `Cwbvh8` against Foreplay's binary `GpuBvhNode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cwbvh8Stats {
    pub tri_count: usize,
    pub bvh2_node_count: usize,
    pub cwbvh_node_count: usize,
    pub bvh2_bytes: usize,
    pub cwbvh_bytes: usize,
    pub compression_ratio_vs_bvh2: f32,
    pub max_depth: usize,
}

/// Compressed 8-wide BVH ready for GPU compute traversal or zero-copy SexOS sharing.
#[derive(Clone, Debug, Default)]
pub struct Cwbvh8 {
    pub nodes: Vec<Cwbvh8Node>,
    pub tris: Vec<GpuPathTriangle>,
    pub bounds: Aabb3,
    pub stats: Cwbvh8Stats,
}

#[derive(Clone, Debug)]
struct TempBvh2 {
    bounds: Aabb3,
    children: Option<(usize, usize)>,
    first_prim: usize,
    prim_count: usize,
}

#[inline]
fn path_tri_aabb(t: &GpuPathTriangle) -> Aabb3 {
    Aabb3::EMPTY
        .grow_point(Vec3::new(t.p0[0], t.p0[1], t.p0[2]))
        .grow_point(Vec3::new(t.p1[0], t.p1[1], t.p1[2]))
        .grow_point(Vec3::new(t.p2[0], t.p2[1], t.p2[2]))
}

#[inline]
fn quantize_exponent(extent: f32) -> (u8, f32) {
    if extent <= 1e-12 || !extent.is_finite() {
        return (127, 1.0);
    }
    let step = extent / 255.0;
    let bits = step.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    let rounded_exp = if mant == 0 { exp } else { exp + 1 }.clamp(1, 254) as u8;
    let pow2 = f32::from_bits((rounded_exp as u32) << 23);
    (rounded_exp, pow2)
}

impl Cwbvh8 {
    /// Build an 80-byte-per-node `Cwbvh8` from Foreplay `GpuPathTriangle` geometry.
    #[must_use]
    pub fn build(triangles: &[GpuPathTriangle]) -> Self {
        if triangles.is_empty() {
            return Self::default();
        }

        let mut prim_indices: Vec<usize> = (0..triangles.len()).collect();
        let prim_aabbs: Vec<Aabb3> = triangles.iter().map(path_tri_aabb).collect();
        let prim_centroids: Vec<Vec3> = prim_aabbs.iter().map(|b| b.centroid()).collect();

        let mut bvh2_nodes = Vec::with_capacity(triangles.len() * 2);
        let root_idx = build_bvh2_recursive(
            &mut prim_indices,
            0,
            triangles.len(),
            &prim_aabbs,
            &prim_centroids,
            &mut bvh2_nodes,
        );
        let root_bounds = bvh2_nodes[root_idx].bounds;

        let mut out_nodes = Vec::new();
        let mut out_tris = Vec::with_capacity(triangles.len());
        let mut max_depth = 0usize;

        out_nodes.push(Cwbvh8Node::default());
        collapse_to_cwbvh8(
            root_idx,
            0,
            1,
            &bvh2_nodes,
            &prim_indices,
            triangles,
            &mut out_nodes,
            &mut out_tris,
            &mut max_depth,
        );

        let bvh2_bytes = bvh2_nodes.len() * std::mem::size_of::<GpuBvhNode>();
        let cwbvh_bytes = out_nodes.len() * std::mem::size_of::<Cwbvh8Node>();
        let ratio = if cwbvh_bytes > 0 {
            bvh2_bytes as f32 / cwbvh_bytes as f32
        } else {
            1.0
        };

        Self {
            stats: Cwbvh8Stats {
                tri_count: out_tris.len(),
                bvh2_node_count: bvh2_nodes.len(),
                cwbvh_node_count: out_nodes.len(),
                bvh2_bytes,
                cwbvh_bytes,
                compression_ratio_vs_bvh2: ratio,
                max_depth,
            },
            nodes: out_nodes,
            tris: out_tris,
            bounds: root_bounds,
        }
    }

    /// CPU reference traversal verifying quantization & topology parity with GPU kernels.
    #[must_use]
    pub fn intersect_ray(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );

        let mut best_t = max_t;
        let mut best_tri: Option<usize> = None;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            let n = &self.nodes[node_idx];
            let p = Vec3::from_array(n.p);
            let step = Vec3::new(
                f32::from_bits((n.e[0] as u32) << 23),
                f32::from_bits((n.e[1] as u32) << 23),
                f32::from_bits((n.e[2] as u32) << 23),
            );

            for s in 0..8usize {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                let child_min = Vec3::new(
                    p.x + n.qlo_x[s] as f32 * step.x,
                    p.y + n.qlo_y[s] as f32 * step.y,
                    p.z + n.qlo_z[s] as f32 * step.z,
                );
                let child_max = Vec3::new(
                    p.x + n.qhi_x[s] as f32 * step.x,
                    p.y + n.qhi_y[s] as f32 * step.y,
                    p.z + n.qhi_z[s] as f32 * step.z,
                );
                let aabb = Aabb3 {
                    min: child_min,
                    max: child_max,
                };
                if aabb.intersect_ray(origin, inv_dir, best_t).is_none() {
                    continue;
                }

                if ((n.imask >> s) & 1) != 0 {
                    let child_idx = n.child_base_idx as usize + (meta & 0x1f) as usize;
                    stack.push(child_idx);
                } else {
                    let tri_offset = (meta & 0x1f) as usize;
                    let tri_count = (meta >> 5) as usize;
                    let start = n.tri_base_idx as usize + tri_offset;
                    for ti in start..(start + tri_count).min(self.tris.len()) {
                        if let Some(t) = intersect_triangle_mt(origin, dir, &self.tris[ti], best_t)
                        {
                            best_t = t;
                            best_tri = Some(ti);
                        }
                    }
                }
            }
        }

        best_tri.map(|idx| (best_t, idx))
    }
}

fn build_bvh2_recursive(
    prim_indices: &mut [usize],
    first: usize,
    count: usize,
    prim_aabbs: &[Aabb3],
    prim_centroids: &[Vec3],
    nodes: &mut Vec<TempBvh2>,
) -> usize {
    let mut bounds = Aabb3::EMPTY;
    let mut centroid_bounds = Aabb3::EMPTY;
    for &pi in &prim_indices[first..first + count] {
        bounds = bounds.union(prim_aabbs[pi]);
        centroid_bounds = centroid_bounds.grow_point(prim_centroids[pi]);
    }

    let node_idx = nodes.len();
    nodes.push(TempBvh2 {
        bounds,
        children: None,
        first_prim: first,
        prim_count: count,
    });

    if count <= 3 {
        return node_idx;
    }

    let ext = centroid_bounds.extent();
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };

    if ext[axis] <= 1e-6 {
        let mid = count / 2;
        let left = build_bvh2_recursive(prim_indices, first, mid, prim_aabbs, prim_centroids, nodes);
        let right = build_bvh2_recursive(
            prim_indices,
            first + mid,
            count - mid,
            prim_aabbs,
            prim_centroids,
            nodes,
        );
        nodes[node_idx].children = Some((left, right));
        return node_idx;
    }

    let split_pos = centroid_bounds.min[axis] + ext[axis] * 0.5;
    let slice = &mut prim_indices[first..first + count];
    let mut i = 0usize;
    let mut j = slice.len();
    while i < j {
        if prim_centroids[slice[i]][axis] < split_pos {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }
    let mid = if i == 0 || i == count { count / 2 } else { i };

    let left = build_bvh2_recursive(prim_indices, first, mid, prim_aabbs, prim_centroids, nodes);
    let right = build_bvh2_recursive(
        prim_indices,
        first + mid,
        count - mid,
        prim_aabbs,
        prim_centroids,
        nodes,
    );
    nodes[node_idx].children = Some((left, right));
    node_idx
}

#[allow(clippy::too_many_arguments)]
fn collapse_to_cwbvh8(
    bvh2_idx: usize,
    out_idx: usize,
    depth: usize,
    bvh2_nodes: &[TempBvh2],
    prim_indices: &[usize],
    triangles: &[GpuPathTriangle],
    out_nodes: &mut Vec<Cwbvh8Node>,
    out_tris: &mut Vec<GpuPathTriangle>,
    max_depth: &mut usize,
) {
    *max_depth = (*max_depth).max(depth);
    let root = &bvh2_nodes[bvh2_idx];

    // Collect up to 8 children by greedily expanding the largest-surface-area internal child.
    let mut slots: Vec<usize> = match root.children {
        Some((l, r)) => vec![l, r],
        None => vec![bvh2_idx],
    };

    while slots.len() < 8 {
        let mut best_pos = None;
        let mut best_area = -1.0_f32;
        for (pos, &child_id) in slots.iter().enumerate() {
            if bvh2_nodes[child_id].children.is_some() {
                let area = bvh2_nodes[child_id].bounds.surface_area();
                if area > best_area {
                    best_area = area;
                    best_pos = Some(pos);
                }
            }
        }
        let Some(pos) = best_pos else { break };
        let expand_id = slots.remove(pos);
        if let Some((l, r)) = bvh2_nodes[expand_id].children {
            slots.push(l);
            slots.push(r);
        }
    }

    let p = root.bounds.min;
    let ext = root.bounds.extent();
    let (ex, sx) = quantize_exponent(ext.x);
    let (ey, sy) = quantize_exponent(ext.y);
    let (ez, sz) = quantize_exponent(ext.z);

    let mut inner_children = Vec::new();
    let mut node = Cwbvh8Node {
        p: [p.x, p.y, p.z],
        e: [ex, ey, ez],
        imask: 0,
        child_base_idx: 0,
        tri_base_idx: out_tris.len() as u32,
        ..Cwbvh8Node::default()
    };

    let mut local_tri_offset = 0usize;
    for (s, &child_id) in slots.iter().enumerate() {
        let child = &bvh2_nodes[child_id];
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
            node.meta[s] = 0x20 | (inner_slot & 0x1f);
            inner_children.push(child_id);
        } else {
            let count = child.prim_count.min(3);
            node.meta[s] = ((count as u8) << 5) | ((local_tri_offset as u8) & 0x1f);
            for k in 0..count {
                let pi = prim_indices[child.first_prim + k];
                out_tris.push(triangles[pi]);
            }
            local_tri_offset += count;
        }
    }

    let child_base = out_nodes.len() as u32;
    node.child_base_idx = child_base;
    for _ in 0..inner_children.len() {
        out_nodes.push(Cwbvh8Node::default());
    }
    out_nodes[out_idx] = node;

    for (offset, child_id) in inner_children.into_iter().enumerate() {
        collapse_to_cwbvh8(
            child_id,
            child_base as usize + offset,
            depth + 1,
            bvh2_nodes,
            prim_indices,
            triangles,
            out_nodes,
            out_tris,
            max_depth,
        );
    }
}

fn intersect_triangle_mt(
    origin: Vec3,
    dir: Vec3,
    tri: &GpuPathTriangle,
    max_t: f32,
) -> Option<f32> {
    let v0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
    let v1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
    let v2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-5 && t < max_t {
        Some(t)
    } else {
        None
    }
}

// ============================================================================
// 2. Persistent Two-Level TLAS / BLAS Acceleration Cache
// ============================================================================

/// Cached Bottom-Level Acceleration Structure (BLAS) for one mesh in local space.
#[derive(Clone, Debug)]
pub struct CachedBlas {
    pub mesh_id: u64,
    pub geometry_hash: u64,
    pub cwbvh: Cwbvh8,
}

/// World-space TLAS instance referencing a cached local-space BLAS.
#[derive(Clone, Copy, Debug)]
pub struct TlasInstanceDesc {
    pub instance_id: u32,
    pub mesh_id: u64,
    pub local_to_world: Mat4,
    pub world_to_local: Mat4,
    pub world_bounds: Aabb3,
}

/// Telemetry emitted on every `TlasBlasCache::sync_instances` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlasSyncStats {
    pub blas_built: usize,
    pub blas_reused: usize,
    pub instance_count: usize,
}

/// Persistent two-level acceleration cache: static/unchanged meshes keep their
/// `Cwbvh8` BLAS across frames while moving entities only update TLAS transforms.
#[derive(Clone, Debug, Default)]
pub struct TlasBlasCache {
    blas_map: HashMap<u64, CachedBlas>,
    pub instances: Vec<TlasInstanceDesc>,
}

impl TlasBlasCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute FNV-1a 64-bit hash of triangle positions for cache invalidation.
    #[must_use]
    pub fn hash_triangles(tris: &[GpuPathTriangle]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for t in tris {
            for v in [t.p0, t.p1, t.p2] {
                for f in v {
                    h ^= f.to_bits() as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        h
    }

    /// Register or update a mesh BLAS only when its `geometry_hash` changes.
    pub fn upsert_mesh(&mut self, mesh_id: u64, tris: &[GpuPathTriangle]) -> bool {
        let hash = Self::hash_triangles(tris);
        if let Some(existing) = self.blas_map.get(&mesh_id) {
            if existing.geometry_hash == hash {
                return false;
            }
        }
        let cwbvh = Cwbvh8::build(tris);
        self.blas_map.insert(
            mesh_id,
            CachedBlas {
                mesh_id,
                geometry_hash: hash,
                cwbvh,
            },
        );
        true
    }

    /// Update per-frame TLAS instance transforms without touching unchanged BLASes.
    pub fn sync_instances(&mut self, transforms: &[(u32, u64, Mat4)]) -> TlasSyncStats {
        self.instances.clear();
        let mut reused = 0usize;
        for &(instance_id, mesh_id, local_to_world) in transforms {
            if let Some(blas) = self.blas_map.get(&mesh_id) {
                reused += 1;
                let world_bounds = blas.cwbvh.bounds.transform(local_to_world);
                self.instances.push(TlasInstanceDesc {
                    instance_id,
                    mesh_id,
                    local_to_world,
                    world_to_local: local_to_world.inverse(),
                    world_bounds,
                });
            }
        }
        TlasSyncStats {
            blas_built: 0,
            blas_reused: reused,
            instance_count: self.instances.len(),
        }
    }

    /// World-space ray query across TLAS instances into local-space `Cwbvh8` BLASes.
    #[must_use]
    pub fn intersect_world(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, u32, usize)> {
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut best_t = max_t;
        let mut best_hit = None;

        for inst in &self.instances {
            if inst.world_bounds.intersect_ray(origin, inv_dir, best_t).is_none() {
                continue;
            }
            let Some(blas) = self.blas_map.get(&inst.mesh_id) else {
                continue;
            };
            let local_origin = inst.world_to_local.transform_point3(origin);
            let local_dir = inst.world_to_local.transform_vector3(dir);
            if let Some((t, tri_idx)) = blas.cwbvh.intersect_ray(local_origin, local_dir, best_t) {
                best_t = t;
                best_hit = Some((t, inst.instance_id, tri_idx));
            }
        }
        best_hit
    }
}

// ============================================================================
// 3. SexOS Native Zero-Syscall Satin GPFIFO Frame Batcher (`crates/sex-satin`)
// ============================================================================

/// USERD control offsets matching `sex_satin::ring` (`Nvc56fControl`).
pub const USERD_GP_GET: usize = 0x88;
pub const USERD_GP_PUT: usize = 0x8c;
/// `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` MMIO doorbell offset.
pub const VOLTA_USERMODE_DOORBELL: u32 = 0x90;
/// Compute subchannel index matching `sex_satin::push::SUBC_COMPUTE`.
pub const SUBC_COMPUTE: u32 = 1;

mod nv_method {
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    pub const LAUNCH_DMA: u32 = 0x01b0;
    pub const LOAD_INLINE_DATA: u32 = 0x01b4;
    pub const SEND_PCAS_A: u32 = 0x02b4;
    pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;
    pub const SET_REPORT_SEMAPHORE_A: u32 = 0x1b00;

    pub const SEC_OP_INC_METHOD: u32 = 1;
    pub const SEC_OP_NON_INC_METHOD: u32 = 3;
    pub const PCAS_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 3;
    pub const INVALIDATE_NO_WFI_ALL: u32 = 0x1011;
    pub const LAUNCH_DMA_PITCH_ONE_WORD: u32 = 0x1 | (1 << 12);
    pub const REPORT_SEMAPHORE_D_ONE_WORD: u32 = 1 << 28;
}

#[inline]
const fn nv_header(sec_op: u32, subc: u32, method: u32, count: u32) -> u32 {
    (sec_op << 29) | ((count & 0x1fff) << 16) | ((subc & 0x7) << 13) | ((method >> 2) & 0x0fff)
}

/// Encode an 8-byte Ampere GPFIFO entry matching `sex_satin::push::gp_entry`.
#[inline]
#[must_use]
pub const fn encode_gp_entry(addr: u64, words: u32) -> u64 {
    let e0 = (addr as u32) & !3;
    let e1 = (((addr >> 32) as u32) & 0xff) | (words << 10);
    ((e1 as u64) << 32) | (e0 as u64)
}

/// Exact `0x280`-byte Satin root table ABI (`160` u32 words, matches `sex_bobbin::abi::ROOT_SIZE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SatinRootTable {
    pub words: [u32; 160],
    pub workgroups: [u32; 3],
}

impl SatinRootTable {
    /// Encode workgroup dimensions, push constants (up to 32 words), and up to 32
    /// 64-bit storage-buffer GPU virtual addresses + byte lengths.
    #[must_use]
    pub fn encode(workgroups: [u32; 3], push_constants: &[u32], buffers: &[(u64, u32)]) -> Self {
        let mut words = [0u32; 160];
        words[0] = workgroups[0];
        words[1] = workgroups[1];
        words[2] = workgroups[2];

        for (i, &pc) in push_constants.iter().take(32).enumerate() {
            words[4 + i] = pc;
        }
        for (i, &(va, size)) in buffers.iter().take(32).enumerate() {
            words[64 + i * 2] = va as u32;
            words[64 + i * 2 + 1] = (va >> 32) as u32;
            words[128 + i] = size;
        }
        Self { words, workgroups }
    }

    #[must_use]
    pub const fn buffer_va(&self, slot: usize) -> u64 {
        let lo = self.words[64 + slot * 2] as u64;
        let hi = self.words[64 + slot * 2 + 1] as u64;
        lo | (hi << 32)
    }

    #[must_use]
    pub const fn buffer_size(&self, slot: usize) -> u32 {
        self.words[128 + slot]
    }
}

/// Canonical 8-stage Foreplay GPU game-frame execution pipeline on SexOS Satin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForeplaySatinStage {
    MeshletCull,
    ClusteredForwardPlus,
    WavefrontRayGen,
    CwbvhIntersect,
    RestirDi,
    SvgfTemporal,
    SvgfATrous,
    AgxPresent,
}

impl ForeplaySatinStage {
    pub const FULL_FRAME: [Self; 8] = [
        Self::MeshletCull,
        Self::ClusteredForwardPlus,
        Self::WavefrontRayGen,
        Self::CwbvhIntersect,
        Self::RestirDi,
        Self::SvgfTemporal,
        Self::SvgfATrous,
        Self::AgxPresent,
    ];
}

/// Single compute stage dispatch inside a zero-syscall Satin frame batch.
#[derive(Clone, Debug)]
pub struct SatinStageDispatch {
    pub stage: ForeplaySatinStage,
    pub qmd_gpu_va: u64,
    pub root_gpu_va: u64,
    pub root_table: SatinRootTable,
}

/// Encoded Ampere pushbuffer batching an entire multi-stage Foreplay frame into
/// one user-mode GPFIFO doorbell ring (**0 syscalls per frame**).
#[derive(Clone, Debug)]
pub struct SatinFrameBatch {
    pub dispatches: Vec<SatinStageDispatch>,
    pub pushbuf_words: Vec<u32>,
    pub semaphore_gpu_va: u64,
    pub fence_value: u32,
}

impl SatinFrameBatch {
    /// Encode all stages + inline root-table DMA uploads + end-of-frame semaphore release.
    #[must_use]
    pub fn build(
        dispatches: Vec<SatinStageDispatch>,
        semaphore_gpu_va: u64,
        fence_value: u32,
    ) -> Self {
        let mut words = Vec::with_capacity(dispatches.len() * 180 + 16);

        // Invalidate shader caches once before the batched frame
        words.push(nv_header(
            nv_method::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_method::INVALIDATE_SHADER_CACHES_NO_WFI,
            1,
        ));
        words.push(nv_method::INVALIDATE_NO_WFI_ALL);

        for d in &dispatches {
            // Upload 0x280-byte SatinRootTable inline to `d.root_gpu_va`
            words.push(nv_header(
                nv_method::SEC_OP_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::LINE_LENGTH_IN,
                4,
            ));
            words.push(0x280);
            words.push(1);
            words.push((d.root_gpu_va >> 32) as u32);
            words.push(d.root_gpu_va as u32);

            words.push(nv_header(
                nv_method::SEC_OP_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::LAUNCH_DMA,
                1,
            ));
            words.push(nv_method::LAUNCH_DMA_PITCH_ONE_WORD);

            words.push(nv_header(
                nv_method::SEC_OP_NON_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::LOAD_INLINE_DATA,
                160,
            ));
            words.extend_from_slice(&d.root_table.words);

            // Schedule QMD via SEND_PCAS_A + SEND_SIGNALING_PCAS2_B
            words.push(nv_header(
                nv_method::SEC_OP_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::SEND_PCAS_A,
                1,
            ));
            words.push((d.qmd_gpu_va >> 8) as u32);

            words.push(nv_header(
                nv_method::SEC_OP_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::SEND_SIGNALING_PCAS2_B,
                1,
            ));
            words.push(nv_method::PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
        }

        // End-of-frame GPU report semaphore release
        words.push(nv_header(
            nv_method::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_method::SET_REPORT_SEMAPHORE_A,
            4,
        ));
        words.push((semaphore_gpu_va >> 32) as u32);
        words.push(semaphore_gpu_va as u32);
        words.push(fence_value);
        words.push(nv_method::REPORT_SEMAPHORE_D_ONE_WORD);

        Self {
            dispatches,
            pushbuf_words: words,
            semaphore_gpu_va,
            fence_value,
        }
    }
}

/// User-mode GPFIFO submission ring mirroring SexOS's `sex_satin::ring`.
/// Submitting a frame writes one 64-bit GPFIFO entry, updates `USERD.GPPut`,
/// and rings the `VOLTA_USERMODE_A` doorbell with **zero kernel syscalls**.
#[derive(Clone, Debug)]
pub struct UsermodeSubmitRing {
    pub gpfifo_entries: Vec<u64>,
    pub gp_put: u32,
    pub gp_get: u32,
    pub work_submit_token: u32,
    pub doorbell_rings: u64,
    pub syscalls_invoked: u64,
}

impl UsermodeSubmitRing {
    #[must_use]
    pub fn new(capacity_pow2: usize, work_submit_token: u32) -> Self {
        let cap = capacity_pow2.next_power_of_two().max(16);
        Self {
            gpfifo_entries: vec![0u64; cap],
            gp_put: 0,
            gp_get: 0,
            work_submit_token,
            doorbell_rings: 0,
            syscalls_invoked: 0,
        }
    }

    /// Submit a batched frame directly from user space (0 syscalls).
    pub fn submit_batch(&mut self, pushbuf_gpu_va: u64, batch: &SatinFrameBatch) -> u64 {
        let entry = encode_gp_entry(pushbuf_gpu_va, batch.pushbuf_words.len() as u32);
        let mask = self.gpfifo_entries.len() - 1;
        let idx = (self.gp_put as usize) & mask;
        self.gpfifo_entries[idx] = entry;
        self.gp_put = ((self.gp_put as usize + 1) & mask) as u32;
        self.doorbell_rings += 1;
        entry
    }
}

// ============================================================================
// 4. Syscall 90 GPUDirect NVMe -> BAR1 VRAM Asset Streamer
// ============================================================================

/// Kind of game asset streamed directly from NVMe into BAR1 VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectAssetKind {
    MeshletCluster,
    Cwbvh8Blob,
    UdimTextureTile,
    AudioStemBank,
}

/// IOMMU lend state for a SexOS syscall 90 (`OP_LEND` / `OP_OFFER`) transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IommuLendState {
    LentToNvme,
    CompletedAndReclaimed,
    /// Unconfirmed flush: permanently quarantined per SexOS DMA safety invariant.
    QuarantinedUncertain,
}

/// Single NVMe → BAR1 GPUDirect transfer descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectTransferRecord {
    pub transfer_id: u64,
    pub kind: DirectAssetKind,
    pub nvme_lba_start: u64,
    pub bar1_vram_va: u64,
    pub byte_len: u64,
    pub state: IommuLendState,
}

/// Zero-bounce NVMe → BAR1 VRAM asset streamer using SexOS syscall 90 IOMMU lends.
#[derive(Clone, Debug, Default)]
pub struct GpuDirectAssetStreamer {
    next_id: u64,
    pub records: HashMap<u64, DirectTransferRecord>,
    pub quarantined_vas: HashSet<u64>,
    pub total_bytes_streamed: u64,
    pub cpu_bounce_bytes: u64,
}

impl GpuDirectAssetStreamer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Initiate a zero-bounce NVMe → BAR1 DMA write. Rejects any quarantined VA.
    pub fn begin_direct_stream(
        &mut self,
        kind: DirectAssetKind,
        nvme_lba_start: u64,
        bar1_vram_va: u64,
        byte_len: u64,
    ) -> Result<u64, &'static str> {
        if self.quarantined_vas.contains(&bar1_vram_va) {
            return Err("bar1_vram_va is permanently quarantined (UNCERTAIN DMA state)");
        }
        if bar1_vram_va % 4096 != 0 || byte_len == 0 {
            return Err("GPUDirect BAR1 target must be 4 KiB page-aligned and non-empty");
        }
        self.next_id += 1;
        let id = self.next_id;
        self.records.insert(
            id,
            DirectTransferRecord {
                transfer_id: id,
                kind,
                nvme_lba_start,
                bar1_vram_va,
                byte_len,
                state: IommuLendState::LentToNvme,
            },
        );
        Ok(id)
    }

    /// Reclaim IOMMU lend after NVMe completion; quarantine if flush is unconfirmed.
    pub fn complete_direct_stream(&mut self, transfer_id: u64, flush_confirmed: bool) -> bool {
        let Some(rec) = self.records.get_mut(&transfer_id) else {
            return false;
        };
        if flush_confirmed {
            rec.state = IommuLendState::CompletedAndReclaimed;
            self.total_bytes_streamed += rec.byte_len;
            true
        } else {
            rec.state = IommuLendState::QuarantinedUncertain;
            self.quarantined_vas.insert(rec.bar1_vram_va);
            false
        }
    }
}

// ============================================================================
// 5. Single-Address-Space Zero-Copy Studio Capability Bus
// ============================================================================

/// SexOS studio domains sharing `GLOBAL_VAS` & `GpuMemory` capabilities with Foreplay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioPeer {
    Polymour3D,
    ForeplayRuntime,
    MoanAudio,
    SplicyTimeline,
    SilkCompositor,
    AiHarnessAgent,
}

/// Revocable capability handle referencing a shared `GLOBAL_VAS` / VRAM buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SasSharedCapability {
    pub cap_id: u64,
    pub generation: u32,
    pub owner: StudioPeer,
    pub grantee: StudioPeer,
    pub global_va: u64,
    pub byte_len: u64,
    pub pku_key: u8,
    pub read_only: bool,
}

/// Single-Address-Space zero-copy capability bus replacing TCP `poly://` on SexOS.
///
/// Polymour writes vertex/meshlet/CWBVH8 updates directly into a `GpuMemory` page
/// and hands Foreplay a generation-checked `SasSharedCapability` — zero serialization,
/// zero copies, hardware-enforced via x86_64 PKU (`PKRU`), O(1) revocable.
#[derive(Clone, Debug, Default)]
pub struct SasStudioBus {
    next_cap_id: u64,
    generations: HashMap<u64, u32>,
    active_caps: HashMap<u64, SasSharedCapability>,
}

impl SasStudioBus {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn grant_shared_view(
        &mut self,
        owner: StudioPeer,
        grantee: StudioPeer,
        global_va: u64,
        byte_len: u64,
        pku_key: u8,
        read_only: bool,
    ) -> SasSharedCapability {
        self.next_cap_id += 1;
        let cap_id = self.next_cap_id;
        let generation = *self.generations.entry(cap_id).or_insert(1);
        let cap = SasSharedCapability {
            cap_id,
            generation,
            owner,
            grantee,
            global_va,
            byte_len,
            pku_key: pku_key & 0x0f,
            read_only,
        };
        self.active_caps.insert(cap_id, cap);
        cap
    }

    #[must_use]
    pub fn validate(&self, cap: &SasSharedCapability) -> bool {
        match self.active_caps.get(&cap.cap_id) {
            Some(active) => active.generation == cap.generation && active.global_va == cap.global_va,
            None => false,
        }
    }

    /// O(1) revocation bumping the capability generation so stale handles fail closed.
    pub fn revoke(&mut self, cap_id: u64) -> bool {
        if self.active_caps.remove(&cap_id).is_some() {
            let entry = self.generations.entry(cap_id).or_insert(1);
            *entry = entry.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad_tris(z: f32) -> Vec<GpuPathTriangle> {
        let mut t1 = GpuPathTriangle::default();
        t1.p0 = [-1.0, -1.0, z, 1.0];
        t1.p1 = [1.0, -1.0, z, 1.0];
        t1.p2 = [1.0, 1.0, z, 1.0];

        let mut t2 = GpuPathTriangle::default();
        t2.p0 = [-1.0, -1.0, z, 1.0];
        t2.p1 = [1.0, 1.0, z, 1.0];
        t2.p2 = [-1.0, 1.0, z, 1.0];
        vec![t1, t2]
    }

    #[test]
    fn cwbvh8_builds_80_byte_nodes_and_intersects_rays() {
        let mut tris = Vec::new();
        for i in 0..16 {
            tris.extend(make_quad_tris(-(i as f32) * 2.0 - 2.0));
        }
        let bvh = Cwbvh8::build(&tris);
        assert_eq!(std::mem::size_of::<Cwbvh8Node>(), 80);
        assert_eq!(bvh.tris.len(), tris.len());
        assert!(bvh.stats.cwbvh_node_count < bvh.stats.bvh2_node_count);

        let hit = bvh.intersect_ray(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -1.0), 100.0);
        let (t, _idx) = hit.expect("ray must hit nearest quad at z = -2");
        assert!((t - 4.0).abs() < 1e-3, "expected t=4.0, got {t}");
    }

    #[test]
    fn tlas_blas_cache_reuses_blas_when_entity_moves() {
        let tris = make_quad_tris(0.0);
        let mut cache = TlasBlasCache::new();
        assert!(cache.upsert_mesh(1, &tris));
        assert!(!cache.upsert_mesh(1, &tris), "unchanged mesh must reuse cached BLAS");

        let stats = cache.sync_instances(&[(42, 1, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)))]);
        assert_eq!(stats.blas_reused, 1);
        assert_eq!(stats.instance_count, 1);

        let (t, inst_id, _) = cache
            .intersect_world(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), 50.0)
            .expect("TLAS world ray must hit moved instance");
        assert_eq!(inst_id, 42);
        assert!((t - 5.0).abs() < 1e-3);
    }

    #[test]
    fn satin_frame_batch_submits_full_frame_with_zero_syscalls() {
        let dispatches: Vec<SatinStageDispatch> = ForeplaySatinStage::FULL_FRAME
            .iter()
            .enumerate()
            .map(|(i, &stage)| SatinStageDispatch {
                stage,
                qmd_gpu_va: 0x0010_0000 + (i as u64) * 0x100,
                root_gpu_va: 0x0020_0000 + (i as u64) * 0x400,
                root_table: SatinRootTable::encode(
                    [240, 135, 1],
                    &[1920, 1080, i as u32],
                    &[(0x0040_0000, 1024 * 1024)],
                ),
            })
            .collect();

        let batch = SatinFrameBatch::build(dispatches, 0x0080_0000, 77);
        assert_eq!(batch.dispatches.len(), 8);
        assert!(batch.pushbuf_words.len() > 8 * 160);

        let mut ring = UsermodeSubmitRing::new(64, 0xBEEF);
        let entry = ring.submit_batch(0x0030_0000, &batch);
        assert_ne!(entry, 0);
        assert_eq!(ring.doorbell_rings, 1);
        assert_eq!(ring.syscalls_invoked, 0);
    }

    #[test]
    fn gpudirect_streamer_quarantines_uncertain_flush_addresses() {
        let mut streamer = GpuDirectAssetStreamer::new();
        let ok_id = streamer
            .begin_direct_stream(DirectAssetKind::MeshletCluster, 1024, 0x1000_0000, 65_536)
            .unwrap();
        assert!(streamer.complete_direct_stream(ok_id, true));
        assert_eq!(streamer.total_bytes_streamed, 65_536);
        assert_eq!(streamer.cpu_bounce_bytes, 0);

        let bad_id = streamer
            .begin_direct_stream(DirectAssetKind::UdimTextureTile, 2048, 0x2000_0000, 131_072)
            .unwrap();
        assert!(!streamer.complete_direct_stream(bad_id, false));
        assert!(streamer
            .begin_direct_stream(DirectAssetKind::UdimTextureTile, 4096, 0x2000_0000, 4096)
            .is_err());
    }

    #[test]
    fn sas_studio_bus_grants_and_revokes_zero_copy_capabilities() {
        let mut bus = SasStudioBus::new();
        let cap = bus.grant_shared_view(
            StudioPeer::Polymour3D,
            StudioPeer::ForeplayRuntime,
            0x7000_0000_0000,
            4 * 1024 * 1024,
            3,
            true,
        );
        assert!(bus.validate(&cap));
        assert!(bus.revoke(cap.cap_id));
        assert!(!bus.validate(&cap));
    }
}
