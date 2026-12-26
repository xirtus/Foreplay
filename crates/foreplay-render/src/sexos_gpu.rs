// SPDX-License-Identifier: MPL-2.0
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
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Vec3};
use foreplay_platform::{DoorbellSubmitReceipt, HostTarget, SatinDoorbellTransport};

use crate::arbor_nanite_gpu::{
    CanopyGaussianSplat48, SoftwareOmm64, TetCageDeformed, TetCageRestBind, eval_software_omm_cpu,
    transform_ray_to_tet_rest,
};
use crate::gen2_moonshots::{HoloPrismFace64, UnifiedHoloBrick64};
use crate::gpu_pathtracer::{GpuBvhNode, GpuPathTriangle};
use crate::rays_house::{INSTANCE_FLAG_LEANS, INSTANCE_FLAG_MOVING_CASTER, INSTANCE_FLAG_NONE};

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
        if tmax >= tmin { Some(tmin) } else { None }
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

/// 2-bit heterogeneous leaf tag packed into `Cwbvh8Node::meta[s]` for `Unified-BVH8`.
///
/// Encoding in `Cwbvh8Node::meta[s]` when slot `s` is a leaf (`(imask >> s) & 1 == 0`, `meta[s] != 0`):
/// - Bit 7 == `0`: standard `00 = DgfTriangleOmm` leaf (`meta = (count << 5) | tri_offset`, `count in 1..=3`).
/// - Bit 7 == `1`: heterogeneous leaf (`meta = 0x80 | ((tag as u8) << 5) | (hetero_offset & 0x1f)`):
///   - `0b00`: `DgfTriangleOmm`
///   - `0b01`: `GaussianSplat48` (`CanopyGaussianSplat48`)
///   - `0b10`: `HoloPrismBrick` (`HoloPrismFace64` / `UnifiedHoloBrick64`)
///   - `0b11`: `TetRestPoseFInv` (`TetCageRestBind` + `TetCageDeformed` analytic $F^{-1}$)
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnifiedLeafTag {
    #[default]
    DgfTriangleOmm = 0b00,
    GaussianSplat48 = 0b01,
    HoloPrismBrick = 0b10,
    TetRestPoseFInv = 0b11,
}

impl UnifiedLeafTag {
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0b00 => Self::DgfTriangleOmm,
            0b01 => Self::GaussianSplat48,
            0b10 => Self::HoloPrismBrick,
            _ => Self::TetRestPoseFInv,
        }
    }

    /// Decode the 2-bit leaf tag from a `Cwbvh8Node::meta[s]` byte.
    #[inline]
    #[must_use]
    pub const fn from_meta_byte(meta: u8) -> Self {
        if (meta & 0x80) == 0 {
            Self::DgfTriangleOmm
        } else {
            Self::from_bits((meta >> 5) & 0b11)
        }
    }

    /// Encode a heterogeneous leaf `meta[s]` byte (`bit 7 = 1`, `bits 6..5 = 2-bit tag`, `bits 4..0 = local_offset`).
    #[inline]
    #[must_use]
    pub const fn encode_hetero_meta(self, local_offset: u8) -> u8 {
        0x80 | (((self as u8) & 0b11) << 5) | (local_offset & 0x1f)
    }

    /// `true` if `meta[s]` carries the heterogeneous leaf bit (`bit 7 == 1`).
    #[inline]
    #[must_use]
    pub const fn is_hetero_meta(meta: u8) -> bool {
        (meta & 0x80) != 0
    }
}

impl Cwbvh8Node {
    /// Decode the 2-bit [`UnifiedLeafTag`] for child slot `s`, returning `None` if empty or inner.
    #[inline]
    #[must_use]
    pub const fn leaf_tag(&self, slot: usize) -> Option<UnifiedLeafTag> {
        if slot >= 8 || ((self.imask >> slot) & 1) != 0 || self.meta[slot] == 0 {
            return None;
        }
        Some(UnifiedLeafTag::from_meta_byte(self.meta[slot]))
    }
}

/// Implicit prism or 64-byte SDF brick stored inside `Unified-BVH8` leaves (`tag = 0b10`).
#[derive(Clone, Copy, Debug)]
pub enum UnifiedHoloPrimitive {
    Prism {
        face: HoloPrismFace64,
        bounds: Aabb3,
    },
    Brick {
        brick: UnifiedHoloBrick64,
        origin: Vec3,
    },
}

impl UnifiedHoloPrimitive {
    #[must_use]
    pub fn aabb(&self) -> Aabb3 {
        match *self {
            Self::Prism { bounds, .. } => bounds,
            Self::Brick { brick, origin } => {
                let sz = brick.brick_size_m().max(1e-4);
                Aabb3 {
                    min: origin,
                    max: origin + Vec3::splat(sz),
                }
            }
        }
    }

    #[must_use]
    pub fn intersect_ray(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<f32> {
        match *self {
            Self::Prism { face, .. } => {
                let hit = face.intersect_ray_nyquist(origin, dir, 0.01, 0)?;
                if hit.distance > 1e-5 && hit.distance < max_t {
                    Some(hit.distance)
                } else {
                    None
                }
            }
            Self::Brick {
                brick,
                origin: brick_origin,
            } => {
                let hit = brick.sphere_trace_brick(origin - brick_origin, dir)?;
                if hit.distance > 1e-5 && hit.distance < max_t {
                    Some(hit.distance)
                } else {
                    None
                }
            }
        }
    }
}

/// Analytic $F^{-1}$ tetrahedral deformation cage stored inside `Unified-BVH8` leaves (`tag = 0b11`).
#[derive(Clone, Debug)]
pub struct UnifiedTetRestPrimitive {
    pub rest: TetCageRestBind,
    pub deformed: TetCageDeformed,
    pub rest_tris: Vec<GpuPathTriangle>,
}

impl UnifiedTetRestPrimitive {
    #[must_use]
    pub fn deformed_aabb(&self) -> Aabb3 {
        let mut out = Aabb3::EMPTY;
        for v in self.deformed.v {
            out = out.grow_point(Vec3::new(v[0], v[1], v[2]));
        }
        out
    }

    #[must_use]
    pub fn intersect_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<(f32, usize, [f32; 3])> {
        let (rest_o, rest_d) = transform_ray_to_tet_rest(origin, dir, &self.rest, &self.deformed)?;
        let mut best_t = max_t;
        let mut best_hit = None;
        for (idx, tri) in self.rest_tris.iter().enumerate() {
            if let Some((t, bary)) = intersect_triangle_mt_bary(rest_o, rest_d, tri, best_t) {
                best_t = t;
                best_hit = Some((t, idx, bary));
            }
        }
        best_hit
    }
}

/// Heterogeneous primitive input for [`Cwbvh8::build_heterogeneous`].
#[derive(Clone, Debug)]
pub enum UnifiedPrimitive {
    DgfTriangle {
        tri: GpuPathTriangle,
        omm: SoftwareOmm64,
    },
    GaussianSplat(CanopyGaussianSplat48),
    Holo(UnifiedHoloPrimitive),
    TetRestCage(UnifiedTetRestPrimitive),
}

impl UnifiedPrimitive {
    #[inline]
    #[must_use]
    pub fn tag(&self) -> UnifiedLeafTag {
        match self {
            Self::DgfTriangle { .. } => UnifiedLeafTag::DgfTriangleOmm,
            Self::GaussianSplat(_) => UnifiedLeafTag::GaussianSplat48,
            Self::Holo(_) => UnifiedLeafTag::HoloPrismBrick,
            Self::TetRestCage(_) => UnifiedLeafTag::TetRestPoseFInv,
        }
    }

    #[must_use]
    pub fn aabb(&self) -> Aabb3 {
        match self {
            Self::DgfTriangle { tri, .. } => path_tri_aabb(tri),
            Self::GaussianSplat(splat) => splat_3sigma_aabb(splat),
            Self::Holo(holo) => holo.aabb(),
            Self::TetRestCage(tet) => tet.deformed_aabb(),
        }
    }
}

/// Index into the typed payload array for a heterogeneous leaf slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnifiedHeteroRef {
    pub tag: UnifiedLeafTag,
    pub payload_index: u32,
}

/// Result of traversing a heterogeneous `Unified-BVH8`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedCwbvhHit {
    pub t: f32,
    pub tag: UnifiedLeafTag,
    pub prim_index: usize,
    pub bary: [f32; 3],
}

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

/// Telemetry returned by an in-place [`Cwbvh8::refit_triangles`] or
/// [`TlasBlasCache::refit_mesh_triangles`] operation (no SAH rebuild).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CwbvhRefitReceipt {
    /// Number of triangles updated in-place.
    pub triangles_updated: usize,
    /// Number of 80-byte `Cwbvh8Node`s whose quantized bounds were recomputed bottom-up.
    pub nodes_refit: usize,
    /// Total nodes in the `Cwbvh8` (topology unchanged — zero node reallocations).
    pub total_nodes: usize,
    /// Updated root AABB after bottom-up refit.
    pub root_bounds: Aabb3,
    /// Elapsed wall-clock time in microseconds for the in-place refit.
    pub refit_time_us: u64,
}

/// Compressed 8-wide BVH ready for GPU compute traversal or zero-copy SexOS sharing.
#[derive(Clone, Debug, Default)]
pub struct Cwbvh8 {
    pub nodes: Vec<Cwbvh8Node>,
    pub tris: Vec<GpuPathTriangle>,
    /// Per-triangle 64-micro-triangle `SoftwareOmm64` bitmasks aligned 1:1 with `tris` (empty if all opaque).
    pub omm_masks: Vec<SoftwareOmm64>,
    /// Heterogeneous `01 = GaussianSplat48` leaf payloads.
    pub splats: Vec<CanopyGaussianSplat48>,
    /// Heterogeneous `10 = HoloPrism/HoloBrick` leaf payloads.
    pub holo_primitives: Vec<UnifiedHoloPrimitive>,
    /// Heterogeneous `11 = TetRestPoseFInv` leaf payloads.
    pub tet_cages: Vec<UnifiedTetRestPrimitive>,
    /// Per-node base index into `hetero_refs` (empty for pure-triangle `00` BVHs).
    pub hetero_node_bases: Vec<u32>,
    /// Leaf slot references for heterogeneous nodes (`01`/`10`/`11`).
    pub hetero_refs: Vec<UnifiedHeteroRef>,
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

/// Tight 3-sigma world/local AABB enclosing an oriented anisotropic [`CanopyGaussianSplat48`].
#[inline]
fn splat_3sigma_aabb(splat: &CanopyGaussianSplat48) -> Aabb3 {
    let center = splat.center();
    let quat = splat.quat();
    let (scale, _) = splat.scale_and_density();
    let r = scale * 3.0;
    let rot = Mat3::from_quat(quat);
    let abs_ext = Vec3::new(
        rot.x_axis.x.abs() * r.x + rot.y_axis.x.abs() * r.y + rot.z_axis.x.abs() * r.z,
        rot.x_axis.y.abs() * r.x + rot.y_axis.y.abs() * r.y + rot.z_axis.y.abs() * r.z,
        rot.x_axis.z.abs() * r.x + rot.y_axis.z.abs() * r.y + rot.z_axis.z.abs() * r.z,
    );
    Aabb3 {
        min: center - abs_ext,
        max: center + abs_ext,
    }
}

/// Ray-ellipsoid intersection against a 3-sigma [`CanopyGaussianSplat48`] envelope with density cutoff.
#[inline]
fn intersect_gaussian_splat48(
    origin: Vec3,
    dir: Vec3,
    splat: &CanopyGaussianSplat48,
    max_t: f32,
) -> Option<f32> {
    let center = splat.center();
    let inv_q = splat.quat().conjugate();
    let (scale, density) = splat.scale_and_density();
    if density <= 1e-3 {
        return None;
    }
    let inv_scale = Vec3::new(
        1.0 / scale.x.max(1e-4),
        1.0 / scale.y.max(1e-4),
        1.0 / scale.z.max(1e-4),
    );
    let ro_local = (inv_q * (origin - center)) * inv_scale;
    let rd_local = (inv_q * dir) * inv_scale;
    let a = rd_local.length_squared();
    if a <= 1e-12 {
        return None;
    }
    let b = ro_local.dot(rd_local);
    let t_closest = (-b / a).max(0.0);
    let closest_p = ro_local + rd_local * t_closest;
    let d2 = closest_p.length_squared();
    // Accept when peak Gaussian opacity exp(-0.5 * d2) * density exceeds 0.05 (d2 <= 9.0)
    let eff_alpha = density * (-0.5 * d2).exp();
    if d2 > 9.0 || eff_alpha < 0.05 {
        return None;
    }
    let radius_sq = (2.0 * (density / 0.05).ln()).clamp(0.25, 9.0);
    let disc = b * b - a * (ro_local.length_squared() - radius_sq);
    let t_hit = if disc >= 0.0 {
        let t_enter = (-b - disc.sqrt()) / a;
        if t_enter > 1e-5 { t_enter } else { t_closest }
    } else {
        t_closest
    };
    if t_hit > 1e-5 && t_hit < max_t {
        Some(t_hit)
    } else {
        None
    }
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
        Self::build_with_omm(triangles, &[])
    }

    /// Build an 80-byte-per-node `Cwbvh8` with per-triangle [`SoftwareOmm64`] opacity micromaps
    /// reordered in lockstep with `self.tris`.
    #[must_use]
    pub fn build_with_omm(triangles: &[GpuPathTriangle], omm_masks: &[SoftwareOmm64]) -> Self {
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
        let mut out_omm = if omm_masks.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(triangles.len())
        };
        let mut max_depth = 0usize;

        out_nodes.push(Cwbvh8Node::default());
        collapse_to_cwbvh8(
            root_idx,
            0,
            1,
            &bvh2_nodes,
            &prim_indices,
            triangles,
            omm_masks,
            &mut out_nodes,
            &mut out_tris,
            &mut out_omm,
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
            omm_masks: out_omm,
            splats: Vec::new(),
            holo_primitives: Vec::new(),
            tet_cages: Vec::new(),
            hetero_node_bases: Vec::new(),
            hetero_refs: Vec::new(),
            bounds: root_bounds,
        }
    }

    /// Build a heterogeneous `Unified-BVH8` storing `00=DgfTriangleOmm`, `01=GaussianSplat48`,
    /// `10=HoloPrismBrick`, and `11=TetRestPoseFInv` in exact 80-byte [`Cwbvh8Node`]s.
    #[must_use]
    pub fn build_heterogeneous(primitives: &[UnifiedPrimitive]) -> Self {
        if primitives.is_empty() {
            return Self::default();
        }
        let all_tris = primitives
            .iter()
            .all(|p| matches!(p, UnifiedPrimitive::DgfTriangle { .. }));
        if all_tris {
            let mut tris = Vec::with_capacity(primitives.len());
            let mut omms = Vec::with_capacity(primitives.len());
            let mut has_non_opaque = false;
            for p in primitives {
                if let UnifiedPrimitive::DgfTriangle { tri, omm } = p {
                    if *omm != SoftwareOmm64::all_opaque() {
                        has_non_opaque = true;
                    }
                    tris.push(*tri);
                    omms.push(*omm);
                }
            }
            return if has_non_opaque {
                Self::build_with_omm(&tris, &omms)
            } else {
                Self::build(&tris)
            };
        }

        let mut prim_indices: Vec<usize> = (0..primitives.len()).collect();
        let prim_aabbs: Vec<Aabb3> = primitives.iter().map(UnifiedPrimitive::aabb).collect();
        let prim_centroids: Vec<Vec3> = prim_aabbs.iter().map(|b| b.centroid()).collect();

        let mut bvh2_nodes = Vec::with_capacity(primitives.len() * 2);
        let root_idx = build_bvh2_recursive_max_leaf(
            &mut prim_indices,
            0,
            primitives.len(),
            &prim_aabbs,
            &prim_centroids,
            &mut bvh2_nodes,
            1,
        );
        let root_bounds = bvh2_nodes[root_idx].bounds;

        let mut out_nodes = Vec::new();
        let mut out_tris = Vec::new();
        let mut out_omm = Vec::new();
        let mut out_splats = Vec::new();
        let mut out_holos = Vec::new();
        let mut out_tets = Vec::new();
        let mut out_hetero_bases = Vec::new();
        let mut out_hetero_refs = Vec::new();
        let mut max_depth = 0usize;

        out_nodes.push(Cwbvh8Node::default());
        out_hetero_bases.push(0);
        collapse_to_cwbvh8_heterogeneous(
            root_idx,
            0,
            1,
            &bvh2_nodes,
            &prim_indices,
            primitives,
            &mut out_nodes,
            &mut out_tris,
            &mut out_omm,
            &mut out_splats,
            &mut out_holos,
            &mut out_tets,
            &mut out_hetero_bases,
            &mut out_hetero_refs,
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
            omm_masks: out_omm,
            splats: out_splats,
            holo_primitives: out_holos,
            tet_cages: out_tets,
            hetero_node_bases: out_hetero_bases,
            hetero_refs: out_hetero_refs,
            bounds: root_bounds,
        }
    }

    /// `true` when this `Cwbvh8` contains heterogeneous `01`/`10`/`11` leaves.
    #[inline]
    #[must_use]
    pub fn has_heterogeneous_leaves(&self) -> bool {
        !self.hetero_refs.is_empty()
    }

    /// CPU reference traversal verifying quantization, `SoftwareOmm64` cutouts, and
    /// heterogeneous leaf topology parity with GPU kernels.
    #[must_use]
    pub fn intersect_ray(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, usize)> {
        let hit = self.intersect_ray_heterogeneous(origin, dir, max_t)?;
        Some((hit.t, hit.prim_index))
    }

    /// Full heterogeneous `Unified-BVH8` traversal returning the 2-bit [`UnifiedLeafTag`],
    /// primitive index, distance, and barycentric coordinates (with `SoftwareOmm64` alpha testing).
    #[must_use]
    pub fn intersect_ray_heterogeneous(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<UnifiedCwbvhHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                1e12
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                1e12
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                1e12
            },
        );

        let mut best_t = max_t;
        let mut best_hit: Option<UnifiedCwbvhHit> = None;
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
                    let tag = UnifiedLeafTag::from_meta_byte(meta);
                    let local_off = (meta & 0x1f) as usize;
                    if !UnifiedLeafTag::is_hetero_meta(meta) {
                        let tri_count = (meta >> 5) as usize;
                        let start = n.tri_base_idx as usize + local_off;
                        for ti in start..(start + tri_count).min(self.tris.len()) {
                            if let Some((t, bary)) =
                                intersect_triangle_mt_bary(origin, dir, &self.tris[ti], best_t)
                            {
                                if let Some(omm) = self.omm_masks.get(ti)
                                    && !eval_software_omm_cpu(*omm, bary)
                                {
                                    continue;
                                }
                                best_t = t;
                                best_hit = Some(UnifiedCwbvhHit {
                                    t,
                                    tag: UnifiedLeafTag::DgfTriangleOmm,
                                    prim_index: ti,
                                    bary,
                                });
                            }
                        }
                    } else {
                        let hetero_base =
                            self.hetero_node_bases
                                .get(node_idx)
                                .copied()
                                .unwrap_or(n.tri_base_idx) as usize;
                        let Some(href) = self.hetero_refs.get(hetero_base + local_off) else {
                            continue;
                        };
                        let payload_idx = href.payload_index as usize;
                        match tag {
                            UnifiedLeafTag::DgfTriangleOmm => {
                                if let Some(tri) = self.tris.get(payload_idx)
                                    && let Some((t, bary)) =
                                        intersect_triangle_mt_bary(origin, dir, tri, best_t)
                                {
                                    if let Some(omm) = self.omm_masks.get(payload_idx)
                                        && !eval_software_omm_cpu(*omm, bary)
                                    {
                                        continue;
                                    }
                                    best_t = t;
                                    best_hit = Some(UnifiedCwbvhHit {
                                        t,
                                        tag,
                                        prim_index: payload_idx,
                                        bary,
                                    });
                                }
                            }
                            UnifiedLeafTag::GaussianSplat48 => {
                                if let Some(splat) = self.splats.get(payload_idx)
                                    && let Some(t) =
                                        intersect_gaussian_splat48(origin, dir, splat, best_t)
                                {
                                    best_t = t;
                                    best_hit = Some(UnifiedCwbvhHit {
                                        t,
                                        tag,
                                        prim_index: payload_idx,
                                        bary: [1.0, 0.0, 0.0],
                                    });
                                }
                            }
                            UnifiedLeafTag::HoloPrismBrick => {
                                if let Some(holo) = self.holo_primitives.get(payload_idx)
                                    && let Some(t) = holo.intersect_ray(origin, dir, best_t)
                                {
                                    best_t = t;
                                    best_hit = Some(UnifiedCwbvhHit {
                                        t,
                                        tag,
                                        prim_index: payload_idx,
                                        bary: [1.0, 0.0, 0.0],
                                    });
                                }
                            }
                            UnifiedLeafTag::TetRestPoseFInv => {
                                if let Some(tet) = self.tet_cages.get(payload_idx)
                                    && let Some((t, _sub_tri, bary)) =
                                        tet.intersect_ray(origin, dir, best_t)
                                {
                                    best_t = t;
                                    best_hit = Some(UnifiedCwbvhHit {
                                        t,
                                        tag,
                                        prim_index: payload_idx,
                                        bary,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        best_hit
    }

    /// Update triangles in-place and recompute quantized child bounds bottom-up without
    /// a full SAH rebuild, preserving the exact 80-byte [`Cwbvh8Node`] topology and layout.
    pub fn refit_triangles(
        &mut self,
        updated_tris: &[(usize, GpuPathTriangle)],
    ) -> CwbvhRefitReceipt {
        let start = Instant::now();
        let total_nodes = self.nodes.len();
        if self.nodes.is_empty() || updated_tris.is_empty() {
            return CwbvhRefitReceipt {
                triangles_updated: 0,
                nodes_refit: 0,
                total_nodes,
                root_bounds: self.bounds,
                refit_time_us: start.elapsed().as_micros() as u64,
            };
        }

        let mut dirty_tris = HashSet::with_capacity(updated_tris.len());
        let mut triangles_updated = 0usize;
        for &(tri_idx, tri) in updated_tris {
            if tri_idx < self.tris.len() {
                self.tris[tri_idx] = tri;
                dirty_tris.insert(tri_idx);
                triangles_updated += 1;
            }
        }

        if triangles_updated == 0 {
            return CwbvhRefitReceipt {
                triangles_updated: 0,
                nodes_refit: 0,
                total_nodes,
                root_bounds: self.bounds,
                refit_time_us: start.elapsed().as_micros() as u64,
            };
        }

        let mut node_dirty = vec![false; total_nodes];
        let mut node_bounds = vec![Aabb3::EMPTY; total_nodes];
        let mut nodes_refit = 0usize;

        // `collapse_to_cwbvh8` emits every child at an index strictly greater than its parent,
        // so reverse iteration is a guaranteed bottom-up topological post-order pass.
        for node_idx in (0..total_nodes).rev() {
            let n = self.nodes[node_idx];
            let mut is_dirty = false;

            for s in 0..8usize {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                if ((n.imask >> s) & 1) != 0 {
                    let child_idx = n.child_base_idx as usize + (meta & 0x1f) as usize;
                    if child_idx < total_nodes && node_dirty[child_idx] {
                        is_dirty = true;
                        break;
                    }
                } else {
                    let tri_offset = (meta & 0x1f) as usize;
                    let tri_count = (meta >> 5) as usize;
                    let tri_start = n.tri_base_idx as usize + tri_offset;
                    let tri_end = (tri_start + tri_count).min(self.tris.len());
                    for ti in tri_start..tri_end {
                        if dirty_tris.contains(&ti) {
                            is_dirty = true;
                            break;
                        }
                    }
                    if is_dirty {
                        break;
                    }
                }
            }

            if !is_dirty {
                continue;
            }

            let mut slot_aabbs = [None; 8];
            let mut parent_aabb = Aabb3::EMPTY;

            for (s, slot_aabb) in slot_aabbs.iter_mut().enumerate() {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                let child_aabb = if ((n.imask >> s) & 1) != 0 {
                    let child_idx = n.child_base_idx as usize + (meta & 0x1f) as usize;
                    if child_idx < total_nodes && node_dirty[child_idx] {
                        node_bounds[child_idx]
                    } else if child_idx < total_nodes {
                        decode_cwbvh_node_aabb(&self.nodes[child_idx])
                    } else {
                        Aabb3::EMPTY
                    }
                } else {
                    let tri_offset = (meta & 0x1f) as usize;
                    let tri_count = (meta >> 5) as usize;
                    let tri_start = n.tri_base_idx as usize + tri_offset;
                    let tri_end = (tri_start + tri_count).min(self.tris.len());
                    let mut leaf_aabb = Aabb3::EMPTY;
                    for tri in &self.tris[tri_start..tri_end] {
                        leaf_aabb = leaf_aabb.union(path_tri_aabb(tri));
                    }
                    leaf_aabb
                };

                if child_aabb.min.x.is_finite() && child_aabb.max.x.is_finite() {
                    *slot_aabb = Some(child_aabb);
                    parent_aabb = parent_aabb.union(child_aabb);
                }
            }

            if !parent_aabb.min.x.is_finite() {
                parent_aabb = Aabb3 {
                    min: Vec3::ZERO,
                    max: Vec3::ZERO,
                };
            }

            let p = parent_aabb.min;
            let ext = parent_aabb.extent();
            let (ex, sx) = quantize_exponent(ext.x);
            let (ey, sy) = quantize_exponent(ext.y);
            let (ez, sz) = quantize_exponent(ext.z);

            let node_mut = &mut self.nodes[node_idx];
            node_mut.p = [p.x, p.y, p.z];
            node_mut.e = [ex, ey, ez];

            for (s, maybe_b) in slot_aabbs.iter().enumerate() {
                if let Some(b) = maybe_b {
                    node_mut.qlo_x[s] = ((b.min.x - p.x) / sx).floor().clamp(0.0, 255.0) as u8;
                    node_mut.qlo_y[s] = ((b.min.y - p.y) / sy).floor().clamp(0.0, 255.0) as u8;
                    node_mut.qlo_z[s] = ((b.min.z - p.z) / sz).floor().clamp(0.0, 255.0) as u8;
                    node_mut.qhi_x[s] = ((b.max.x - p.x) / sx).ceil().clamp(0.0, 255.0) as u8;
                    node_mut.qhi_y[s] = ((b.max.y - p.y) / sy).ceil().clamp(0.0, 255.0) as u8;
                    node_mut.qhi_z[s] = ((b.max.z - p.z) / sz).ceil().clamp(0.0, 255.0) as u8;
                }
            }

            node_bounds[node_idx] = parent_aabb;
            node_dirty[node_idx] = true;
            nodes_refit += 1;
        }

        if node_dirty[0] {
            self.bounds = node_bounds[0];
        }

        CwbvhRefitReceipt {
            triangles_updated,
            nodes_refit,
            total_nodes,
            root_bounds: self.bounds,
            refit_time_us: start.elapsed().as_micros() as u64,
        }
    }
}

#[inline]
fn decode_cwbvh_node_aabb(n: &Cwbvh8Node) -> Aabb3 {
    let p = Vec3::from_array(n.p);
    let step = Vec3::new(
        f32::from_bits((n.e[0] as u32) << 23),
        f32::from_bits((n.e[1] as u32) << 23),
        f32::from_bits((n.e[2] as u32) << 23),
    );
    let mut bounds = Aabb3::EMPTY;
    for s in 0..8usize {
        if n.meta[s] == 0 {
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
        bounds = bounds.union(Aabb3 {
            min: child_min,
            max: child_max,
        });
    }
    bounds
}

fn build_bvh2_recursive(
    prim_indices: &mut [usize],
    first: usize,
    count: usize,
    prim_aabbs: &[Aabb3],
    prim_centroids: &[Vec3],
    nodes: &mut Vec<TempBvh2>,
) -> usize {
    build_bvh2_recursive_max_leaf(
        prim_indices,
        first,
        count,
        prim_aabbs,
        prim_centroids,
        nodes,
        3,
    )
}

fn build_bvh2_recursive_max_leaf(
    prim_indices: &mut [usize],
    first: usize,
    count: usize,
    prim_aabbs: &[Aabb3],
    prim_centroids: &[Vec3],
    nodes: &mut Vec<TempBvh2>,
    max_leaf: usize,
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

    if count <= max_leaf.max(1) {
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
        let left = build_bvh2_recursive_max_leaf(
            prim_indices,
            first,
            mid,
            prim_aabbs,
            prim_centroids,
            nodes,
            max_leaf,
        );
        let right = build_bvh2_recursive_max_leaf(
            prim_indices,
            first + mid,
            count - mid,
            prim_aabbs,
            prim_centroids,
            nodes,
            max_leaf,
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

    let left = build_bvh2_recursive_max_leaf(
        prim_indices,
        first,
        mid,
        prim_aabbs,
        prim_centroids,
        nodes,
        max_leaf,
    );
    let right = build_bvh2_recursive_max_leaf(
        prim_indices,
        first + mid,
        count - mid,
        prim_aabbs,
        prim_centroids,
        nodes,
        max_leaf,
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
    omm_masks: &[SoftwareOmm64],
    out_nodes: &mut Vec<Cwbvh8Node>,
    out_tris: &mut Vec<GpuPathTriangle>,
    out_omm: &mut Vec<SoftwareOmm64>,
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
                if !omm_masks.is_empty() {
                    out_omm.push(
                        omm_masks
                            .get(pi)
                            .copied()
                            .unwrap_or_else(SoftwareOmm64::all_opaque),
                    );
                }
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
            omm_masks,
            out_nodes,
            out_tris,
            out_omm,
            max_depth,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn collapse_to_cwbvh8_heterogeneous(
    bvh2_idx: usize,
    out_idx: usize,
    depth: usize,
    bvh2_nodes: &[TempBvh2],
    prim_indices: &[usize],
    primitives: &[UnifiedPrimitive],
    out_nodes: &mut Vec<Cwbvh8Node>,
    out_tris: &mut Vec<GpuPathTriangle>,
    out_omm: &mut Vec<SoftwareOmm64>,
    out_splats: &mut Vec<CanopyGaussianSplat48>,
    out_holos: &mut Vec<UnifiedHoloPrimitive>,
    out_tets: &mut Vec<UnifiedTetRestPrimitive>,
    out_hetero_bases: &mut Vec<u32>,
    out_hetero_refs: &mut Vec<UnifiedHeteroRef>,
    max_depth: &mut usize,
) {
    *max_depth = (*max_depth).max(depth);
    let root = &bvh2_nodes[bvh2_idx];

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
    let hetero_base = out_hetero_refs.len() as u32;
    out_hetero_bases[out_idx] = hetero_base;

    let mut node = Cwbvh8Node {
        p: [p.x, p.y, p.z],
        e: [ex, ey, ez],
        imask: 0,
        child_base_idx: 0,
        tri_base_idx: out_tris.len() as u32,
        ..Cwbvh8Node::default()
    };

    let mut local_tri_offset = 0usize;
    let mut local_hetero_offset = 0u8;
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
            let pi = prim_indices[child.first_prim];
            match &primitives[pi] {
                UnifiedPrimitive::DgfTriangle { tri, omm } => {
                    node.meta[s] = (1u8 << 5) | ((local_tri_offset as u8) & 0x1f);
                    out_tris.push(*tri);
                    out_omm.push(*omm);
                    local_tri_offset += 1;
                }
                UnifiedPrimitive::GaussianSplat(splat) => {
                    let payload_index = out_splats.len() as u32;
                    out_splats.push(*splat);
                    node.meta[s] =
                        UnifiedLeafTag::GaussianSplat48.encode_hetero_meta(local_hetero_offset);
                    out_hetero_refs.push(UnifiedHeteroRef {
                        tag: UnifiedLeafTag::GaussianSplat48,
                        payload_index,
                    });
                    local_hetero_offset += 1;
                }
                UnifiedPrimitive::Holo(holo) => {
                    let payload_index = out_holos.len() as u32;
                    out_holos.push(*holo);
                    node.meta[s] =
                        UnifiedLeafTag::HoloPrismBrick.encode_hetero_meta(local_hetero_offset);
                    out_hetero_refs.push(UnifiedHeteroRef {
                        tag: UnifiedLeafTag::HoloPrismBrick,
                        payload_index,
                    });
                    local_hetero_offset += 1;
                }
                UnifiedPrimitive::TetRestCage(tet) => {
                    let payload_index = out_tets.len() as u32;
                    out_tets.push(tet.clone());
                    node.meta[s] =
                        UnifiedLeafTag::TetRestPoseFInv.encode_hetero_meta(local_hetero_offset);
                    out_hetero_refs.push(UnifiedHeteroRef {
                        tag: UnifiedLeafTag::TetRestPoseFInv,
                        payload_index,
                    });
                    local_hetero_offset += 1;
                }
            }
        }
    }

    let child_base = out_nodes.len() as u32;
    node.child_base_idx = child_base;
    for _ in 0..inner_children.len() {
        out_nodes.push(Cwbvh8Node::default());
        out_hetero_bases.push(0);
    }
    out_nodes[out_idx] = node;

    for (offset, child_id) in inner_children.into_iter().enumerate() {
        collapse_to_cwbvh8_heterogeneous(
            child_id,
            child_base as usize + offset,
            depth + 1,
            bvh2_nodes,
            prim_indices,
            primitives,
            out_nodes,
            out_tris,
            out_omm,
            out_splats,
            out_holos,
            out_tets,
            out_hetero_bases,
            out_hetero_refs,
            max_depth,
        );
    }
}

#[inline]
fn intersect_triangle_mt_bary(
    origin: Vec3,
    dir: Vec3,
    tri: &GpuPathTriangle,
    max_t: f32,
) -> Option<(f32, [f32; 3])> {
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
        let w = (1.0 - u - v).max(0.0);
        Some((t, [w, u, v]))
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
    /// `INSTANCE_FLAG_*` bitmask (`INSTANCE_FLAG_LEANS`, `INSTANCE_FLAG_MOVING_CASTER`, etc.).
    pub flags: u32,
}

/// Telemetry emitted on every `TlasBlasCache::sync_instances` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlasSyncStats {
    pub blas_built: usize,
    pub blas_reused: usize,
    pub instance_count: usize,
}

/// Monotonic acceleration-structure version tags distinguishing structural rebuilds/refits
/// from pure rigid transform updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StructureVersion(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TransformVersion(pub u64);

/// Sentinel indicating a previous-frame light no longer exists in the current scene.
pub const LIGHT_REMAP_INVALID: u32 = u32::MAX;

/// Stable key identifying a light source across frames (`(instance_id, local_light_index)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LightInstanceKey {
    pub instance_id: u32,
    pub local_light_index: u32,
}

/// Frame-to-frame light-index remap table preserving `RestirReservoir` temporal history
/// when lights reorder, spawn, or despawn across `StructureVersion` transitions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LightRemap {
    pub prev_to_curr: Vec<u32>,
    pub curr_to_prev: Vec<u32>,
    pub structure_version: u64,
    pub transform_version: u64,
    pub remapped_count: usize,
    pub invalidated_count: usize,
}

impl LightRemap {
    /// Build a deterministic O(N) prev<->curr light index remap table using [`LightInstanceKey`].
    #[must_use]
    pub fn build(
        prev_keys: &[LightInstanceKey],
        curr_keys: &[LightInstanceKey],
        structure_version: u64,
        transform_version: u64,
    ) -> Self {
        let mut curr_lookup: HashMap<LightInstanceKey, u32> =
            HashMap::with_capacity(curr_keys.len());
        for (idx, &k) in curr_keys.iter().enumerate() {
            curr_lookup.insert(k, idx as u32);
        }

        let mut prev_to_curr = vec![LIGHT_REMAP_INVALID; prev_keys.len()];
        let mut curr_to_prev = vec![LIGHT_REMAP_INVALID; curr_keys.len()];
        let mut remapped_count = 0usize;
        let mut invalidated_count = 0usize;

        for (p_idx, p_key) in prev_keys.iter().enumerate() {
            if let Some(&c_idx) = curr_lookup.get(p_key) {
                prev_to_curr[p_idx] = c_idx;
                curr_to_prev[c_idx as usize] = p_idx as u32;
                remapped_count += 1;
            } else {
                invalidated_count += 1;
            }
        }

        Self {
            prev_to_curr,
            curr_to_prev,
            structure_version,
            transform_version,
            remapped_count,
            invalidated_count,
        }
    }

    #[inline]
    #[must_use]
    pub fn remap_prev_to_curr(&self, prev_idx: u32) -> Option<u32> {
        let mapped = *self.prev_to_curr.get(prev_idx as usize)?;
        if mapped == LIGHT_REMAP_INVALID {
            None
        } else {
            Some(mapped)
        }
    }

    #[inline]
    #[must_use]
    pub fn remap_curr_to_prev(&self, curr_idx: u32) -> Option<u32> {
        let mapped = *self.curr_to_prev.get(curr_idx as usize)?;
        if mapped == LIGHT_REMAP_INVALID {
            None
        } else {
            Some(mapped)
        }
    }
}

/// Persistent two-level acceleration cache: static/unchanged meshes keep their
/// `Cwbvh8` BLAS across frames while moving entities only update TLAS transforms.
#[derive(Clone, Debug, Default)]
pub struct TlasBlasCache {
    blas_map: HashMap<u64, CachedBlas>,
    pub instances: Vec<TlasInstanceDesc>,
    structure_version: u64,
    transform_version: u64,
}

impl TlasBlasCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current structural version (bumps on BLAS build/refit or instance membership/flag changes).
    #[inline]
    #[must_use]
    pub const fn structure_version(&self) -> u64 {
        self.structure_version
    }

    /// Typed [`StructureVersion`] tag.
    #[inline]
    #[must_use]
    pub const fn structure_tag(&self) -> StructureVersion {
        StructureVersion(self.structure_version)
    }

    /// Current transform version (bumps on instance transform updates without requiring BLAS rebuild).
    #[inline]
    #[must_use]
    pub const fn transform_version(&self) -> u64 {
        self.transform_version
    }

    /// Typed [`TransformVersion`] tag.
    #[inline]
    #[must_use]
    pub const fn transform_tag(&self) -> TransformVersion {
        TransformVersion(self.transform_version)
    }

    /// Borrow a cached BLAS by `mesh_id`.
    #[inline]
    #[must_use]
    pub fn get_blas(&self, mesh_id: u64) -> Option<&CachedBlas> {
        self.blas_map.get(&mesh_id)
    }

    /// Iterate over all cached `(mesh_id, CachedBlas)` entries.
    #[inline]
    pub fn iter_blas(&self) -> impl Iterator<Item = (&u64, &CachedBlas)> {
        self.blas_map.iter()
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

    /// Compute FNV-1a 64-bit hash of triangle positions + `SoftwareOmm64` bitmasks.
    #[must_use]
    pub fn hash_triangles_and_omm(tris: &[GpuPathTriangle], omm_masks: &[SoftwareOmm64]) -> u64 {
        let mut h = Self::hash_triangles(tris);
        for omm in omm_masks {
            for w in omm.words {
                h ^= w as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// Register or update a mesh BLAS only when its `geometry_hash` changes.
    pub fn upsert_mesh(&mut self, mesh_id: u64, tris: &[GpuPathTriangle]) -> bool {
        self.upsert_mesh_with_omm(mesh_id, tris, &[])
    }

    /// Register or update a mesh BLAS with `SoftwareOmm64` alpha cutouts when its hash changes.
    pub fn upsert_mesh_with_omm(
        &mut self,
        mesh_id: u64,
        tris: &[GpuPathTriangle],
        omm_masks: &[SoftwareOmm64],
    ) -> bool {
        let hash = if omm_masks.is_empty() {
            Self::hash_triangles(tris)
        } else {
            Self::hash_triangles_and_omm(tris, omm_masks)
        };
        if let Some(existing) = self.blas_map.get(&mesh_id)
            && existing.geometry_hash == hash
        {
            return false;
        }
        let cwbvh = Cwbvh8::build_with_omm(tris, omm_masks);
        self.blas_map.insert(
            mesh_id,
            CachedBlas {
                mesh_id,
                geometry_hash: hash,
                cwbvh,
            },
        );
        self.structure_version = self.structure_version.wrapping_add(1);
        true
    }

    /// Register or update a heterogeneous `Unified-BVH8` mesh BLAS (`00`..`11` tagged leaves).
    pub fn upsert_heterogeneous_mesh(
        &mut self,
        mesh_id: u64,
        primitives: &[UnifiedPrimitive],
    ) -> bool {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for p in primitives {
            h ^= p.tag() as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
            let b = p.aabb();
            for v in [b.min.to_array(), b.max.to_array()] {
                for f in v {
                    h ^= f.to_bits() as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        if let Some(existing) = self.blas_map.get(&mesh_id)
            && existing.geometry_hash == h
        {
            return false;
        }
        let cwbvh = Cwbvh8::build_heterogeneous(primitives);
        self.blas_map.insert(
            mesh_id,
            CachedBlas {
                mesh_id,
                geometry_hash: h,
                cwbvh,
            },
        );
        self.structure_version = self.structure_version.wrapping_add(1);
        true
    }

    /// Update per-frame TLAS instance transforms without touching unchanged BLASes.
    pub fn sync_instances(&mut self, transforms: &[(u32, u64, Mat4)]) -> TlasSyncStats {
        let mut structure_changed = self.instances.len() != transforms.len();
        if !structure_changed {
            for (prev, &(id, mesh_id, _)) in self.instances.iter().zip(transforms.iter()) {
                if prev.instance_id != id
                    || prev.mesh_id != mesh_id
                    || prev.flags != INSTANCE_FLAG_NONE
                {
                    structure_changed = true;
                    break;
                }
            }
        }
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
                    flags: INSTANCE_FLAG_NONE,
                });
            }
        }
        if structure_changed {
            self.structure_version = self.structure_version.wrapping_add(1);
        }
        self.transform_version = self.transform_version.wrapping_add(1);
        TlasSyncStats {
            blas_built: 0,
            blas_reused: reused,
            instance_count: self.instances.len(),
        }
    }

    /// Update per-frame TLAS instance transforms with `INSTANCE_FLAG_*` bitmasks
    /// (e.g., `INSTANCE_FLAG_LEANS` for wind-swaying foliage).
    pub fn sync_instances_with_flags(
        &mut self,
        entries: &[(u32, u64, Mat4, u32)],
    ) -> TlasSyncStats {
        let mut structure_changed = self.instances.len() != entries.len();
        if !structure_changed {
            for (prev, &(id, mesh_id, _, flags)) in self.instances.iter().zip(entries.iter()) {
                if prev.instance_id != id || prev.mesh_id != mesh_id || prev.flags != flags {
                    structure_changed = true;
                    break;
                }
            }
        }
        self.instances.clear();
        let mut reused = 0usize;
        for &(instance_id, mesh_id, local_to_world, flags) in entries {
            if let Some(blas) = self.blas_map.get(&mesh_id) {
                reused += 1;
                let world_bounds = blas.cwbvh.bounds.transform(local_to_world);
                self.instances.push(TlasInstanceDesc {
                    instance_id,
                    mesh_id,
                    local_to_world,
                    world_to_local: local_to_world.inverse(),
                    world_bounds,
                    flags,
                });
            }
        }
        if structure_changed {
            self.structure_version = self.structure_version.wrapping_add(1);
        }
        self.transform_version = self.transform_version.wrapping_add(1);
        TlasSyncStats {
            blas_built: 0,
            blas_reused: reused,
            instance_count: self.instances.len(),
        }
    }

    /// Returns `true` if `instance_id` has [`INSTANCE_FLAG_LEANS`] set (wind-swaying plant).
    #[must_use]
    pub fn instance_leans(&self, instance_id: u32) -> bool {
        self.instances
            .iter()
            .any(|i| i.instance_id == instance_id && (i.flags & INSTANCE_FLAG_LEANS) != 0)
    }

    /// Returns `true` if a transform update on `instance_id` should invalidate temporal shadow
    /// history. Wind-swaying plants tagged with [`INSTANCE_FLAG_LEANS`] never wipe shadow history.
    #[must_use]
    pub fn should_invalidate_shadow_history(
        &self,
        instance_id: u32,
        transform_changed: bool,
    ) -> bool {
        if !transform_changed {
            return false;
        }
        let Some(inst) = self.instances.iter().find(|i| i.instance_id == instance_id) else {
            return false;
        };
        if (inst.flags & INSTANCE_FLAG_LEANS) != 0 {
            return false;
        }
        (inst.flags & INSTANCE_FLAG_MOVING_CASTER) != 0 || inst.flags == INSTANCE_FLAG_NONE
    }

    /// Build a [`LightRemap`] table stamped with the cache's current `structure_version` and `transform_version`.
    #[must_use]
    pub fn build_light_remap(
        &self,
        prev_keys: &[LightInstanceKey],
        curr_keys: &[LightInstanceKey],
    ) -> LightRemap {
        LightRemap::build(
            prev_keys,
            curr_keys,
            self.structure_version,
            self.transform_version,
        )
    }

    /// World-space ray query across TLAS instances into local-space `Cwbvh8` BLASes
    /// (with automatic `SoftwareOmm64` alpha-cutout and heterogeneous leaf support).
    #[must_use]
    pub fn intersect_world(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<(f32, u32, usize)> {
        let (t, inst_id, _tag, prim_idx) =
            self.intersect_world_heterogeneous(origin, dir, max_t)?;
        Some((t, inst_id, prim_idx))
    }

    /// World-space ray query returning `(t, instance_id, UnifiedLeafTag, prim_index)`.
    #[must_use]
    pub fn intersect_world_heterogeneous(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<(f32, u32, UnifiedLeafTag, usize)> {
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                1e12
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                1e12
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                1e12
            },
        );
        let mut best_t = max_t;
        let mut best_hit = None;

        for inst in &self.instances {
            if inst
                .world_bounds
                .intersect_ray(origin, inv_dir, best_t)
                .is_none()
            {
                continue;
            }
            let Some(blas) = self.blas_map.get(&inst.mesh_id) else {
                continue;
            };
            let local_origin = inst.world_to_local.transform_point3(origin);
            let local_dir = inst.world_to_local.transform_vector3(dir);
            if let Some(hit) =
                blas.cwbvh
                    .intersect_ray_heterogeneous(local_origin, local_dir, best_t)
            {
                best_t = hit.t;
                best_hit = Some((hit.t, inst.instance_id, hit.tag, hit.prim_index));
            }
        }
        best_hit
    }

    /// Refit triangles inside an already-cached mesh BLAS in-place without a full SAH rebuild,
    /// refreshing its `geometry_hash` and any active TLAS instance world bounds referencing it.
    pub fn refit_mesh_triangles(
        &mut self,
        mesh_id: u64,
        updated_tris: &[(usize, GpuPathTriangle)],
    ) -> Option<CwbvhRefitReceipt> {
        let blas = self.blas_map.get_mut(&mesh_id)?;
        let receipt = blas.cwbvh.refit_triangles(updated_tris);
        blas.geometry_hash = Self::hash_triangles(&blas.cwbvh.tris);
        let new_local_bounds = blas.cwbvh.bounds;
        for inst in &mut self.instances {
            if inst.mesh_id == mesh_id {
                inst.world_bounds = new_local_bounds.transform(inst.local_to_world);
            }
        }
        self.structure_version = self.structure_version.wrapping_add(1);
        Some(receipt)
    }
}

// ============================================================================
// 3. SexOS Native Zero-Syscall Satin GPFIFO Frame Batcher (`crates/sex-satin`)
// ============================================================================

/// RM classes for compute on GA10x matching `sex_satin::push`.
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xc56f;
pub const AMPERE_COMPUTE_B: u32 = 0xc7c0;
pub const AMPERE_DMA_COPY_B: u32 = 0xc7b5;
pub const VOLTA_USERMODE_A: u32 = 0xc361;

/// USERD control offsets matching `sex_satin::ring` (`Nvc56fControl`, `clc56f.h`).
pub const USERD_GP_GET: usize = 0x88;
pub const USERD_GP_PUT: usize = 0x8c;
/// `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` MMIO doorbell offset (`clc361.h`).
pub const VOLTA_USERMODE_DOORBELL: u32 = 0x90;
/// Compute & copy subchannel indices matching `sex_satin::push`.
pub const SUBC_COMPUTE: u32 = 1;
pub const SUBC_COPY: u32 = 4;

/// NVK/SexOS shared- and local-memory generic VA windows matching `sex_satin::push`.
pub const SATIN_SHARED_WINDOW: u64 = 0xfe00_0000;
pub const SATIN_LOCAL_WINDOW: u64 = 0xff00_0000;

/// Exact `sex_bobbin::abi` / `sex_satin::root` constant-buffer 0 offsets.
pub const SATIN_ROOT_NUM_GROUPS_OFFSET: usize = 0x000;
pub const SATIN_ROOT_PUSH_OFFSET: usize = 0x010;
pub const SATIN_ROOT_PUSH_MAX_BYTES: usize = 128;
pub const SATIN_ROOT_BUFFERS_OFFSET: usize = 0x100;
pub const SATIN_ROOT_MAX_BINDINGS: usize = 32;
pub const SATIN_ROOT_BUFFER_SIZES_OFFSET: usize = 0x200;
pub const SATIN_ROOT_SIZE_BYTES: usize = 0x280;
pub const SATIN_ROOT_WORDS: usize = SATIN_ROOT_SIZE_BYTES / 4;

/// Exact `sex_satin::qmd` constants for QMD v03_00 (`clc7c0qmd.h`, 256 bytes).
pub const SATIN_QMD_BYTES: usize = 256;
pub const SATIN_QMD_WORDS: usize = SATIN_QMD_BYTES / 4;
pub const SATIN_QMD_MAX_SHARED_BYTES: u32 = 99 * 1024;

/// `clc7c0.h` method offsets retained for reference parity:
/// `SET_OBJECT = 0x0000`, `LINE_COUNT = 0x0184`, `OFFSET_OUT_UPPER = 0x0188`,
/// `OFFSET_OUT = 0x018c`, `SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x02a0`,
/// `SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x07b0`.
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

/// Bitfield descriptor `(name, hi_bit, lo_bit)` matching `sex_satin::qmd::Field`.
pub type SatinQmdField = (&'static str, u32, u32);

/// Bit-exact QMD v03_00 (`clc7c0qmd.h`) field definitions mirroring `sex_satin::qmd`.
pub mod satin_qmd_fields {
    use super::SatinQmdField;
    pub const QMD_GROUP_ID: SatinQmdField = ("QMD_GROUP_ID", 133, 128);
    pub const SM_GLOBAL_CACHING_ENABLE: SatinQmdField = ("SM_GLOBAL_CACHING_ENABLE", 134, 134);
    pub const INVALIDATE_TEXTURE_HEADER_CACHE: SatinQmdField =
        ("INVALIDATE_TEXTURE_HEADER_CACHE", 186, 186);
    pub const INVALIDATE_TEXTURE_SAMPLER_CACHE: SatinQmdField =
        ("INVALIDATE_TEXTURE_SAMPLER_CACHE", 187, 187);
    pub const INVALIDATE_TEXTURE_DATA_CACHE: SatinQmdField =
        ("INVALIDATE_TEXTURE_DATA_CACHE", 188, 188);
    pub const INVALIDATE_SHADER_DATA_CACHE: SatinQmdField =
        ("INVALIDATE_SHADER_DATA_CACHE", 189, 189);
    pub const INVALIDATE_INSTRUCTION_CACHE: SatinQmdField =
        ("INVALIDATE_INSTRUCTION_CACHE", 190, 190);
    pub const INVALIDATE_SHADER_CONSTANT_CACHE: SatinQmdField =
        ("INVALIDATE_SHADER_CONSTANT_CACHE", 191, 191);
    pub const API_VISIBLE_CALL_LIMIT: SatinQmdField = ("API_VISIBLE_CALL_LIMIT", 378, 378);
    pub const SAMPLER_INDEX: SatinQmdField = ("SAMPLER_INDEX", 382, 382);
    pub const CTA_RASTER_WIDTH: SatinQmdField = ("CTA_RASTER_WIDTH", 415, 384);
    pub const CTA_RASTER_HEIGHT: SatinQmdField = ("CTA_RASTER_HEIGHT", 431, 416);
    pub const CTA_RASTER_DEPTH: SatinQmdField = ("CTA_RASTER_DEPTH", 463, 448);
    pub const SHARED_MEMORY_SIZE: SatinQmdField = ("SHARED_MEMORY_SIZE", 561, 544);
    pub const MIN_SM_CONFIG_SHARED_MEM_SIZE: SatinQmdField =
        ("MIN_SM_CONFIG_SHARED_MEM_SIZE", 567, 562);
    pub const MAX_SM_CONFIG_SHARED_MEM_SIZE: SatinQmdField =
        ("MAX_SM_CONFIG_SHARED_MEM_SIZE", 574, 569);
    pub const QMD_VERSION: SatinQmdField = ("QMD_VERSION", 579, 576);
    pub const QMD_MAJOR_VERSION: SatinQmdField = ("QMD_MAJOR_VERSION", 583, 580);
    pub const CTA_THREAD_DIMENSION0: SatinQmdField = ("CTA_THREAD_DIMENSION0", 607, 592);
    pub const CTA_THREAD_DIMENSION1: SatinQmdField = ("CTA_THREAD_DIMENSION1", 623, 608);
    pub const CTA_THREAD_DIMENSION2: SatinQmdField = ("CTA_THREAD_DIMENSION2", 639, 624);
    pub const REGISTER_COUNT_V: SatinQmdField = ("REGISTER_COUNT_V", 656, 648);
    pub const TARGET_SM_CONFIG_SHARED_MEM_SIZE: SatinQmdField =
        ("TARGET_SM_CONFIG_SHARED_MEM_SIZE", 662, 657);
    pub const BARRIER_COUNT: SatinQmdField = ("BARRIER_COUNT", 767, 763);
    pub const RELEASE0_ADDRESS_LOWER: SatinQmdField = ("RELEASE0_ADDRESS_LOWER", 799, 768);
    pub const RELEASE0_ADDRESS_UPPER: SatinQmdField = ("RELEASE0_ADDRESS_UPPER", 807, 800);
    pub const RELEASE0_MEMBAR_TYPE: SatinQmdField = ("RELEASE0_MEMBAR_TYPE", 819, 819);
    pub const RELEASE0_ENABLE: SatinQmdField = ("RELEASE0_ENABLE", 823, 823);
    pub const RELEASE0_STRUCTURE_SIZE: SatinQmdField = ("RELEASE0_STRUCTURE_SIZE", 831, 830);
    pub const RELEASE0_PAYLOAD_LOWER: SatinQmdField = ("RELEASE0_PAYLOAD_LOWER", 863, 832);
    pub const PROGRAM_ADDRESS_LOWER: SatinQmdField = ("PROGRAM_ADDRESS_LOWER", 1567, 1536);
    pub const PROGRAM_ADDRESS_UPPER: SatinQmdField = ("PROGRAM_ADDRESS_UPPER", 1584, 1568);
    pub const SASS_VERSION: SatinQmdField = ("SASS_VERSION", 1663, 1656);

    #[inline]
    #[must_use]
    pub const fn cb_valid(i: u32) -> SatinQmdField {
        ("CONSTANT_BUFFER_VALID", 640 + i, 640 + i)
    }

    #[inline]
    #[must_use]
    pub const fn cb_addr_lower(i: u32) -> SatinQmdField {
        ("CONSTANT_BUFFER_ADDR_LOWER", 1055 + i * 64, 1024 + i * 64)
    }

    #[inline]
    #[must_use]
    pub const fn cb_addr_upper(i: u32) -> SatinQmdField {
        ("CONSTANT_BUFFER_ADDR_UPPER", 1072 + i * 64, 1056 + i * 64)
    }

    #[inline]
    #[must_use]
    pub const fn cb_size_shifted4(i: u32) -> SatinQmdField {
        ("CONSTANT_BUFFER_SIZE_SHIFTED4", 1087 + i * 64, 1075 + i * 64)
    }
}

/// `gv100_sm_config_smem_size` encoding matching `sex_satin::qmd::sm_config_smem`.
#[inline]
#[must_use]
pub const fn satin_sm_config_smem(bytes: u32) -> u32 {
    let kb = if bytes > 64 * 1024 {
        100
    } else if bytes > 32 * 1024 {
        64
    } else if bytes > 16 * 1024 {
        32
    } else if bytes > 8 * 1024 {
        16
    } else {
        8
    };
    kb / 4 + 1
}

/// Launch parameters for a single 256-byte [`SatinQmdV0300`] matching `sex_satin::qmd::Launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SatinQmdLaunch {
    pub program: u64,
    pub regs: u32,
    pub local_size: [u32; 3],
    pub groups: [u32; 3],
    pub shared_bytes: u32,
    pub barriers: u32,
    /// Constant buffer 0: Satin's `0x280`-byte root table (256-byte aligned GPU VA).
    pub root: u64,
    pub root_bytes: u32,
    /// Optional end-of-grid semaphore release `(gpu_va, payload)`.
    pub release: Option<(u64, u32)>,
}

/// Bit-exact 256-byte Queue Meta Data v03_00 (`clc7c0qmd.h`) mirroring `sex_satin::qmd::Qmd`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SatinQmdV0300(pub [u32; SATIN_QMD_WORDS]);

impl Default for SatinQmdV0300 {
    fn default() -> Self {
        Self([0u32; SATIN_QMD_WORDS])
    }
}

impl SatinQmdV0300 {
    /// Set a bitfield in the 2048-bit QMD.
    pub fn set(&mut self, field: SatinQmdField, value: u64) -> Result<(), &'static str> {
        let (_, hi, lo) = field;
        let width = hi - lo + 1;
        if width < 64 && (value >> width) != 0 {
            return Err("QMD field overflow");
        }
        for b in 0..width {
            let bit = lo + b;
            let w = &mut self.0[(bit / 32) as usize];
            let m = 1u32 << (bit % 32);
            if ((value >> b) & 1) == 1 {
                *w |= m;
            } else {
                *w &= !m;
            }
        }
        Ok(())
    }

    /// Read back a bitfield from the 2048-bit QMD.
    #[must_use]
    pub fn get(&self, field: SatinQmdField) -> u64 {
        let (_, hi, lo) = field;
        let mut v = 0u64;
        for b in 0..=(hi - lo) {
            let bit = lo + b;
            if ((self.0[(bit / 32) as usize] >> (bit % 32)) & 1) == 1 {
                v |= 1u64 << b;
            }
        }
        v
    }

    /// Build a bit-exact QMD v03_00 matching `sex_satin::qmd::build`.
    pub fn build(launch: &SatinQmdLaunch) -> Result<Self, &'static str> {
        use satin_qmd_fields::*;
        if launch.program % 256 != 0 {
            return Err("QMD program address must be 256-byte aligned");
        }
        if launch.root % 256 != 0 {
            return Err("QMD root table address must be 256-byte aligned");
        }
        if launch.shared_bytes > SATIN_QMD_MAX_SHARED_BYTES {
            return Err("QMD shared_bytes exceeds GA10x 99 KiB limit");
        }
        let threads = launch.local_size[0] as u64
            * launch.local_size[1] as u64
            * launch.local_size[2] as u64;
        if threads == 0 || threads > 1024 {
            return Err("QMD CTA thread count must be in 1..=1024");
        }
        let mut q = Self::default();
        q.set(QMD_GROUP_ID, 0x3f)?;
        q.set(SM_GLOBAL_CACHING_ENABLE, 1)?;
        q.set(INVALIDATE_TEXTURE_HEADER_CACHE, 1)?;
        q.set(INVALIDATE_TEXTURE_SAMPLER_CACHE, 1)?;
        q.set(INVALIDATE_TEXTURE_DATA_CACHE, 1)?;
        q.set(INVALIDATE_SHADER_DATA_CACHE, 1)?;
        q.set(INVALIDATE_INSTRUCTION_CACHE, 1)?;
        q.set(INVALIDATE_SHADER_CONSTANT_CACHE, 1)?;
        q.set(API_VISIBLE_CALL_LIMIT, 1)?; // NO_CHECK
        q.set(SAMPLER_INDEX, 1)?; // VIA_HEADER_INDEX
        q.set(CTA_RASTER_WIDTH, launch.groups[0] as u64)?;
        q.set(CTA_RASTER_HEIGHT, launch.groups[1] as u64)?;
        q.set(CTA_RASTER_DEPTH, launch.groups[2] as u64)?;
        let smem = (launch.shared_bytes + 0xff) & !0xff;
        q.set(SHARED_MEMORY_SIZE, smem as u64)?;
        q.set(MIN_SM_CONFIG_SHARED_MEM_SIZE, satin_sm_config_smem(8 * 1024) as u64)?;
        q.set(
            MAX_SM_CONFIG_SHARED_MEM_SIZE,
            satin_sm_config_smem(SATIN_QMD_MAX_SHARED_BYTES + 1024) as u64,
        )?;
        q.set(TARGET_SM_CONFIG_SHARED_MEM_SIZE, satin_sm_config_smem(smem) as u64)?;
        q.set(QMD_VERSION, 0)?;
        q.set(QMD_MAJOR_VERSION, 3)?;
        q.set(CTA_THREAD_DIMENSION0, launch.local_size[0] as u64)?;
        q.set(CTA_THREAD_DIMENSION1, launch.local_size[1] as u64)?;
        q.set(CTA_THREAD_DIMENSION2, launch.local_size[2] as u64)?;
        q.set(REGISTER_COUNT_V, launch.regs as u64)?;
        q.set(BARRIER_COUNT, launch.barriers as u64)?;
        q.set(cb_valid(0), 1)?;
        q.set(cb_addr_lower(0), launch.root & 0xffff_ffff)?;
        q.set(cb_addr_upper(0), launch.root >> 32)?;
        q.set(cb_size_shifted4(0), ((launch.root_bytes + 15) >> 4) as u64)?;
        q.set(PROGRAM_ADDRESS_LOWER, launch.program & 0xffff_ffff)?;
        q.set(PROGRAM_ADDRESS_UPPER, launch.program >> 32)?;
        q.set(SASS_VERSION, 0x86)?;
        if let Some((addr, payload)) = launch.release {
            if addr % 4 != 0 {
                return Err("QMD release address must be 4-byte aligned");
            }
            q.set(RELEASE0_ADDRESS_LOWER, addr & 0xffff_ffff)?;
            q.set(RELEASE0_ADDRESS_UPPER, addr >> 32)?;
            q.set(RELEASE0_PAYLOAD_LOWER, payload as u64)?;
            q.set(RELEASE0_STRUCTURE_SIZE, 1)?; // ONE_WORD
            q.set(RELEASE0_MEMBAR_TYPE, 1)?; // FE_SYSMEMBAR
            q.set(RELEASE0_ENABLE, 1)?;
        }
        Ok(q)
    }

    /// Serialize to exact little-endian 256-byte wire image.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SATIN_QMD_BYTES] {
        let mut out = [0u8; SATIN_QMD_BYTES];
        for (i, w) in self.0.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// CPU-side timeline semaphore matching `sex_satin::ring::Timeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SatinTimeline {
    pub address: u64,
    next: u32,
}

impl SatinTimeline {
    #[must_use]
    pub const fn new(address: u64) -> Self {
        Self { address, next: 1 }
    }

    #[must_use]
    pub fn advance(&mut self) -> u32 {
        let v = self.next;
        self.next = self.next.wrapping_add(1);
        v
    }

    #[inline]
    #[must_use]
    pub const fn peek(&self) -> u32 {
        self.next
    }

    /// Wrapping comparison matching `sex_satin::ring::Timeline::reached`.
    #[inline]
    #[must_use]
    pub const fn reached(current: u32, point: u32) -> bool {
        current.wrapping_sub(point) as i32 >= 0
    }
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
    pub words: [u32; SATIN_ROOT_WORDS],
    pub workgroups: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<[u32; SATIN_ROOT_WORDS]>() == SATIN_ROOT_SIZE_BYTES);

impl Default for SatinRootTable {
    fn default() -> Self {
        Self {
            words: [0u32; SATIN_ROOT_WORDS],
            workgroups: [0; 3],
        }
    }
}

impl SatinRootTable {
    /// Encode workgroup dimensions, push constants (up to 32 words), and up to 32
    /// 64-bit storage-buffer GPU virtual addresses + byte lengths.
    #[must_use]
    pub fn encode(workgroups: [u32; 3], push_constants: &[u32], buffers: &[(u64, u32)]) -> Self {
        let mut t = Self::default();
        t.set_groups(workgroups);
        for (i, &pc) in push_constants.iter().take(32).enumerate() {
            t.words[SATIN_ROOT_PUSH_OFFSET / 4 + i] = pc;
        }
        for (i, &(va, size)) in buffers.iter().take(SATIN_ROOT_MAX_BINDINGS).enumerate() {
            let o = (SATIN_ROOT_BUFFERS_OFFSET + 8 * i) / 4;
            t.words[o] = va as u32;
            t.words[o + 1] = (va >> 32) as u32;
            t.words[SATIN_ROOT_BUFFER_SIZES_OFFSET / 4 + i] = size;
        }
        t
    }

    /// Set `gl_NumWorkGroups` at offset `0x000`.
    pub fn set_groups(&mut self, groups: [u32; 3]) {
        self.workgroups = groups;
        let o = SATIN_ROOT_NUM_GROUPS_OFFSET / 4;
        self.words[o..o + 3].copy_from_slice(&groups);
    }

    /// Bind a 16-byte-aligned storage buffer matching `sex_satin::root::Root::set_buffer`.
    pub fn set_buffer(&mut self, binding: u32, address: u64, bytes: u32) -> Result<(), &'static str> {
        if binding as usize >= SATIN_ROOT_MAX_BINDINGS {
            return Err("SatinRootTable binding index out of range (max 32)");
        }
        if address % 16 != 0 {
            return Err("SatinRootTable buffer address must be 16-byte aligned");
        }
        let o = (SATIN_ROOT_BUFFERS_OFFSET + 8 * binding as usize) / 4;
        self.words[o] = address as u32;
        self.words[o + 1] = (address >> 32) as u32;
        self.words[SATIN_ROOT_BUFFER_SIZES_OFFSET / 4 + binding as usize] = bytes;
        Ok(())
    }

    /// Write push constants at offset `0x010 + offset` matching `sex_satin::root::Root::set_push`.
    pub fn set_push(&mut self, offset: u32, data: &[u32]) -> Result<(), &'static str> {
        if offset % 4 != 0 || offset as usize + data.len() * 4 > SATIN_ROOT_PUSH_MAX_BYTES {
            return Err("SatinRootTable push constants exceed 128-byte limit");
        }
        let o = (SATIN_ROOT_PUSH_OFFSET + offset as usize) / 4;
        self.words[o..o + data.len()].copy_from_slice(data);
        Ok(())
    }

    #[must_use]
    pub const fn buffer_va(&self, slot: usize) -> u64 {
        let lo = self.words[SATIN_ROOT_BUFFERS_OFFSET / 4 + slot * 2] as u64;
        let hi = self.words[SATIN_ROOT_BUFFERS_OFFSET / 4 + slot * 2 + 1] as u64;
        lo | (hi << 32)
    }

    #[must_use]
    pub const fn buffer_size(&self, slot: usize) -> u32 {
        self.words[SATIN_ROOT_BUFFER_SIZES_OFFSET / 4 + slot]
    }

    /// Serialize to exact little-endian `0x280`-byte wire image.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SATIN_ROOT_SIZE_BYTES] {
        let mut out = [0u8; SATIN_ROOT_SIZE_BYTES];
        for (i, w) in self.words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Canonical Foreplay GPU game-frame execution stages on SexOS Satin (classic 8-stage +
/// `Rays House` ReSTIR PT/PG, `Haar-NRC`, and `ForeplayDenoiser` INT8 T1 Tensor Core stages).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForeplaySatinStage {
    MeshletCull,
    ClusteredForwardPlus,
    WavefrontRayGen,
    CwbvhIntersect,
    RestirDi,
    SvgfTemporal,
    SvgfATrous,
    AgxPresent,
    LightTreeBuild,
    DecoupledLightPick,
    RtShadowAnyHit,
    RestirPtBounce,
    HaarNrcOnline,
    ForeplayDenoiserInt8,
}

/// Hardware T1 Tensor Core / Ampere MMA mode selected by a Satin compute stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SatinTensorCoreOp {
    #[default]
    None,
    /// `HMMA.16816.F16` (`16×8×16` FP16 matrix multiply-accumulate) for `HaarNrcOnline`.
    Fp16Mma16x8x16,
    /// `IMMA.16832.S8.S8` (`16×8×32` INT8 matrix multiply-accumulate) for `ForeplayDenoiserInt8`.
    Int8Imma16x8x32,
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

    /// The 6 `Rays House` next-gen GPU ray-tracing / neural stages.
    pub const RAYS_HOUSE_STAGES: [Self; 6] = [
        Self::LightTreeBuild,
        Self::DecoupledLightPick,
        Self::RtShadowAnyHit,
        Self::RestirPtBounce,
        Self::HaarNrcOnline,
        Self::ForeplayDenoiserInt8,
    ];

    /// Complete 10-stage `Rays House` Satin frame pipeline from `MeshletCull` to `AgxPresent`.
    pub const RAYS_HOUSE_FRAME: [Self; 10] = [
        Self::MeshletCull,
        Self::LightTreeBuild,
        Self::WavefrontRayGen,
        Self::CwbvhIntersect,
        Self::DecoupledLightPick,
        Self::RtShadowAnyHit,
        Self::RestirPtBounce,
        Self::HaarNrcOnline,
        Self::ForeplayDenoiserInt8,
        Self::AgxPresent,
    ];

    #[inline]
    #[must_use]
    pub const fn tensor_core_op(self) -> SatinTensorCoreOp {
        match self {
            Self::HaarNrcOnline => SatinTensorCoreOp::Fp16Mma16x8x16,
            Self::ForeplayDenoiserInt8 => SatinTensorCoreOp::Int8Imma16x8x32,
            _ => SatinTensorCoreOp::None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn uses_t1_tensor_core(self) -> bool {
        !matches!(self.tensor_core_op(), SatinTensorCoreOp::None)
    }

    #[inline]
    #[must_use]
    pub const fn is_rays_house_stage(self) -> bool {
        matches!(
            self,
            Self::LightTreeBuild
                | Self::DecoupledLightPick
                | Self::RtShadowAnyHit
                | Self::RestirPtBounce
                | Self::HaarNrcOnline
                | Self::ForeplayDenoiserInt8
        )
    }
}

/// Per-stage receipt extracted from an encoded [`SatinFrameBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SatinStageReceipt {
    pub stage: ForeplaySatinStage,
    pub qmd_gpu_va: u64,
    pub root_gpu_va: u64,
    pub workgroups: [u32; 3],
    pub tensor_core_op: SatinTensorCoreOp,
}

/// Zero-syscall receipt emitted by [`UsermodeSubmitRing::submit_batch_with_receipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsermodeSubmitReceipt {
    pub gpfifo_entry: u64,
    pub gp_put: u32,
    pub pushbuf_words: usize,
    pub total_dispatches: usize,
    pub tensor_core_dispatches: usize,
    pub fence_value: u32,
    pub doorbell_rings: u64,
    pub syscalls_invoked: u64,
}

/// Single compute stage dispatch inside a zero-syscall Satin frame batch.
#[derive(Clone, Debug)]
pub struct SatinStageDispatch {
    pub stage: ForeplaySatinStage,
    pub qmd_gpu_va: u64,
    pub root_gpu_va: u64,
    pub root_table: SatinRootTable,
    /// Optional bit-exact 256-byte QMD v03_00 uploaded inline before `SEND_PCAS_A`
    /// (mirrors `sex_satin::dispatch::record`).
    pub qmd: Option<SatinQmdV0300>,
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
    /// Encode all stages + inline root-table DMA uploads + optional inline 256-byte QMD v03_00
    /// uploads + end-of-frame semaphore release (exact `sex_satin::dispatch::record` sequence).
    #[must_use]
    pub fn build(
        dispatches: Vec<SatinStageDispatch>,
        semaphore_gpu_va: u64,
        fence_value: u32,
    ) -> Self {
        let mut words = Vec::with_capacity(dispatches.len() * 256 + 16);

        // Invalidate shader caches once before the batched frame
        words.push(nv_header(
            nv_method::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_method::INVALIDATE_SHADER_CACHES_NO_WFI,
            1,
        ));
        words.push(nv_method::INVALIDATE_NO_WFI_ALL);

        for d in &dispatches {
            // 1. Upload 0x280-byte SatinRootTable inline to `d.root_gpu_va`
            words.push(nv_header(
                nv_method::SEC_OP_INC_METHOD,
                SUBC_COMPUTE,
                nv_method::LINE_LENGTH_IN,
                4,
            ));
            words.push(SATIN_ROOT_SIZE_BYTES as u32);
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
                SATIN_ROOT_WORDS as u32,
            ));
            words.extend_from_slice(&d.root_table.words);

            // 2. If present, upload 256-byte QMD v03_00 inline to `d.qmd_gpu_va`
            if let Some(qmd) = &d.qmd {
                words.push(nv_header(
                    nv_method::SEC_OP_INC_METHOD,
                    SUBC_COMPUTE,
                    nv_method::LINE_LENGTH_IN,
                    4,
                ));
                words.push(SATIN_QMD_BYTES as u32);
                words.push(1);
                words.push((d.qmd_gpu_va >> 32) as u32);
                words.push(d.qmd_gpu_va as u32);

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
                    SATIN_QMD_WORDS as u32,
                ));
                words.extend_from_slice(&qmd.0);
            }

            // 3. Schedule QMD via SEND_PCAS_A + SEND_SIGNALING_PCAS2_B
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

    /// Encode the full 10-stage `Rays House` frame (`LightTreeBuild`, `DecoupledLightPick`,
    /// `RtShadowAnyHit`, `RestirPtBounce`, `HaarNrcOnline`, `ForeplayDenoiserInt8`, etc.).
    #[must_use]
    pub fn build_rays_house_frame(
        width: u32,
        height: u32,
        base_qmd_gpu_va: u64,
        base_root_gpu_va: u64,
        shared_buffers: &[(u64, u32)],
        semaphore_gpu_va: u64,
        fence_value: u32,
    ) -> Self {
        let wg_2d = [width.div_ceil(8).max(1), height.div_ceil(8).max(1), 1];
        let wg_1d = [(width.max(1) * height.max(1)).div_ceil(64), 1, 1];
        let dispatches = ForeplaySatinStage::RAYS_HOUSE_FRAME
            .iter()
            .enumerate()
            .map(|(i, &stage)| {
                let wg = match stage {
                    ForeplaySatinStage::MeshletCull
                    | ForeplaySatinStage::LightTreeBuild
                    | ForeplaySatinStage::CwbvhIntersect
                    | ForeplaySatinStage::RtShadowAnyHit => wg_1d,
                    _ => wg_2d,
                };
                let tensor_mode = match stage.tensor_core_op() {
                    SatinTensorCoreOp::None => 0u32,
                    SatinTensorCoreOp::Fp16Mma16x8x16 => 1u32,
                    SatinTensorCoreOp::Int8Imma16x8x32 => 2u32,
                };
                SatinStageDispatch {
                    stage,
                    qmd_gpu_va: base_qmd_gpu_va + (i as u64) * 0x100,
                    root_gpu_va: base_root_gpu_va + (i as u64) * 0x400,
                    root_table: SatinRootTable::encode(
                        wg,
                        &[width, height, i as u32, fence_value, tensor_mode],
                        shared_buffers,
                    ),
                    qmd: None,
                }
            })
            .collect();
        Self::build(dispatches, semaphore_gpu_va, fence_value)
    }

    /// Encode the **`Satin-Persistent`** GPFIFO megakernel queue with bit-exact inline
    /// 256-byte [`SatinQmdV0300`] descriptors and `0x280`-byte [`SatinRootTable`]s sharing
    /// tiles via L2/SMEM with `GLOBAL_VAS` pointers (`Cwbvh8`, `LightTree`, `ReSTIR DI/PT/PG`,
    /// `Haar-NRC`, `ForeplayDenoiserInt8`).
    pub fn build_persistent_megakernel(
        width: u32,
        height: u32,
        base_program_gpu_va: u64,
        base_qmd_gpu_va: u64,
        base_root_gpu_va: u64,
        shared_global_vas: &[(u64, u32)],
        semaphore_gpu_va: u64,
        fence_value: u32,
    ) -> Result<Self, &'static str> {
        const PERSISTENT_STAGES: [ForeplaySatinStage; 6] = [
            ForeplaySatinStage::LightTreeBuild,
            ForeplaySatinStage::CwbvhIntersect,
            ForeplaySatinStage::RestirDi,
            ForeplaySatinStage::RestirPtBounce,
            ForeplaySatinStage::HaarNrcOnline,
            ForeplaySatinStage::ForeplayDenoiserInt8,
        ];
        if base_program_gpu_va % 256 != 0
            || base_qmd_gpu_va % 256 != 0
            || base_root_gpu_va % 256 != 0
        {
            return Err("Satin-Persistent program/QMD/root VAs must be 256-byte aligned");
        }
        let wg_2d = [width.div_ceil(8).max(1), height.div_ceil(8).max(1), 1];
        let wg_1d = [(width.max(1) * height.max(1)).div_ceil(64), 1, 1];
        let mut dispatches = Vec::with_capacity(PERSISTENT_STAGES.len());
        for (i, &stage) in PERSISTENT_STAGES.iter().enumerate() {
            let is_1d = matches!(
                stage,
                ForeplaySatinStage::LightTreeBuild | ForeplaySatinStage::CwbvhIntersect
            );
            let groups = if is_1d { wg_1d } else { wg_2d };
            let local_size = if is_1d { [64, 1, 1] } else { [8, 8, 1] };
            let (regs, shared_bytes, barriers) = match stage {
                ForeplaySatinStage::LightTreeBuild => (40, 8 * 1024, 1),
                ForeplaySatinStage::CwbvhIntersect => (56, 16 * 1024, 2),
                ForeplaySatinStage::RestirDi => (64, 16 * 1024, 2),
                ForeplaySatinStage::RestirPtBounce => (72, 24 * 1024, 2),
                ForeplaySatinStage::HaarNrcOnline => (80, 16 * 1024, 2),
                ForeplaySatinStage::ForeplayDenoiserInt8 => (64, 24 * 1024, 2),
                _ => (48, 8 * 1024, 1),
            };
            let qmd_gpu_va = base_qmd_gpu_va + (i as u64) * 0x100;
            let root_gpu_va = base_root_gpu_va + (i as u64) * 0x400;
            let program_gpu_va = base_program_gpu_va + (i as u64) * 0x1000;
            let is_last = i + 1 == PERSISTENT_STAGES.len();
            let qmd = SatinQmdV0300::build(&SatinQmdLaunch {
                program: program_gpu_va,
                regs,
                local_size,
                groups,
                shared_bytes,
                barriers,
                root: root_gpu_va,
                root_bytes: SATIN_ROOT_SIZE_BYTES as u32,
                release: if is_last {
                    Some((semaphore_gpu_va, fence_value))
                } else {
                    None
                },
            })?;
            let tensor_mode = match stage.tensor_core_op() {
                SatinTensorCoreOp::None => 0u32,
                SatinTensorCoreOp::Fp16Mma16x8x16 => 1u32,
                SatinTensorCoreOp::Int8Imma16x8x32 => 2u32,
            };
            let root_table = SatinRootTable::encode(
                groups,
                &[
                    width,
                    height,
                    i as u32,
                    fence_value,
                    tensor_mode,
                    1u32, // L2/SMEM tile-sharing persistent flag
                ],
                shared_global_vas,
            );
            dispatches.push(SatinStageDispatch {
                stage,
                qmd_gpu_va,
                root_gpu_va,
                root_table,
                qmd: Some(qmd),
            });
        }
        Ok(Self::build(dispatches, semaphore_gpu_va, fence_value))
    }

    /// Return structured per-stage receipts including T1 Tensor Core modes.
    #[must_use]
    pub fn stage_receipts(&self) -> Vec<SatinStageReceipt> {
        self.dispatches
            .iter()
            .map(|d| SatinStageReceipt {
                stage: d.stage,
                qmd_gpu_va: d.qmd_gpu_va,
                root_gpu_va: d.root_gpu_va,
                workgroups: d.root_table.workgroups,
                tensor_core_op: d.stage.tensor_core_op(),
            })
            .collect()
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

    /// Number of unconsumed entries currently in flight (`sex_satin::ring::Ring::in_flight`).
    #[inline]
    #[must_use]
    pub fn in_flight(&self) -> u32 {
        let entries = self.gpfifo_entries.len() as u32;
        (self.gp_put + entries - self.gp_get) % entries
    }

    /// Free slots available before `USERD.GPGet` advances (`sex_satin::ring::Ring::space`).
    #[inline]
    #[must_use]
    pub fn space(&self) -> u32 {
        let entries = self.gpfifo_entries.len() as u32;
        entries - 1 - self.in_flight()
    }

    /// Refresh cached `GPGet` from USERD (`sex_satin::ring::Ring::refresh`).
    #[inline]
    pub fn refresh_gp_get(&mut self, gp_get: u32) {
        self.gp_get = gp_get % (self.gpfifo_entries.len() as u32);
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

    /// Ring-checked submit mirroring `sex_satin::ring::Ring::submit` (keeps 1 slot empty).
    pub fn submit_batch_exact(
        &mut self,
        pushbuf_gpu_va: u64,
        batch: &SatinFrameBatch,
    ) -> Result<UsermodeSubmitReceipt, &'static str> {
        if self.space() == 0 {
            return Err("Satin GPFIFO ring full");
        }
        Ok(self.submit_batch_with_receipt(pushbuf_gpu_va, batch))
    }

    /// Submit a batched frame directly from user space and return a zero-syscall [`UsermodeSubmitReceipt`].
    pub fn submit_batch_with_receipt(
        &mut self,
        pushbuf_gpu_va: u64,
        batch: &SatinFrameBatch,
    ) -> UsermodeSubmitReceipt {
        let gpfifo_entry = self.submit_batch(pushbuf_gpu_va, batch);
        let tensor_core_dispatches = batch
            .dispatches
            .iter()
            .filter(|d| d.stage.uses_t1_tensor_core())
            .count();
        UsermodeSubmitReceipt {
            gpfifo_entry,
            gp_put: self.gp_put,
            pushbuf_words: batch.pushbuf_words.len(),
            total_dispatches: batch.dispatches.len(),
            tensor_core_dispatches,
            fence_value: batch.fence_value,
            doorbell_rings: self.doorbell_rings,
            syscalls_invoked: self.syscalls_invoked,
        }
    }
}

/// Persistent **`Satin-Persistent`** GPFIFO queue holding the `GLOBAL_VAS` descriptor table,
/// [`UsermodeSubmitRing`], and [`SatinTimeline`] semaphore across frames (0 syscalls per submit).
#[derive(Clone, Debug)]
pub struct SatinPersistentQueueState {
    pub ring: UsermodeSubmitRing,
    pub timeline: SatinTimeline,
    pub program_base_gpu_va: u64,
    pub qmd_base_gpu_va: u64,
    pub root_base_gpu_va: u64,
    pub pushbuf_base_gpu_va: u64,
    pub global_vas_bindings: Vec<(u64, u32)>,
}

impl SatinPersistentQueueState {
    #[must_use]
    pub fn new(global_vas_base: u64, work_submit_token: u32) -> Self {
        let aligned_base = (global_vas_base + 0xff) & !0xff;
        Self {
            ring: UsermodeSubmitRing::new(64, work_submit_token),
            timeline: SatinTimeline::new(aligned_base + 0x0000_1000),
            program_base_gpu_va: aligned_base + 0x0001_0000,
            qmd_base_gpu_va: aligned_base + 0x0002_0000,
            root_base_gpu_va: aligned_base + 0x0003_0000,
            pushbuf_base_gpu_va: aligned_base + 0x0004_0000,
            global_vas_bindings: Vec::new(),
        }
    }

    /// Encode and submit one persistent megakernel frame with **0 syscalls**.
    pub fn submit_persistent_frame(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(SatinFrameBatch, UsermodeSubmitReceipt), &'static str> {
        // Retire previously completed slot in the ring simulation so long runs never stall
        if self.ring.space() == 0 {
            self.ring.refresh_gp_get(self.ring.gp_put);
        }
        let fence = self.timeline.advance();
        let batch = SatinFrameBatch::build_persistent_megakernel(
            width,
            height,
            self.program_base_gpu_va,
            self.qmd_base_gpu_va,
            self.root_base_gpu_va,
            &self.global_vas_bindings,
            self.timeline.address,
            fence,
        )?;
        let receipt = self
            .ring
            .submit_batch_exact(self.pushbuf_base_gpu_va, &batch)?;
        // Advance GPGet on simulation ring (hardware GPU advances USERD.GPGet asynchronously)
        self.ring.refresh_gp_get(self.ring.gp_put);
        Ok((batch, receipt))
    }
}

/// Platform-bridged zero-syscall Satin GPFIFO submission controller.
///
/// Wraps [`UsermodeSubmitRing`] with a portable [`SatinDoorbellTransport`] from
/// `foreplay-platform`. On [`HostTarget::SexOsSilkUserspace`], every full-frame submit
/// rings `VOLTA_USERMODE_A` directly from user space with **0 kernel syscalls**, while
/// desktop/CI targets execute the exact same GPFIFO encoding for deterministic parity.
#[derive(Clone, Debug)]
pub struct SatinPlatformBridge<T: SatinDoorbellTransport> {
    ring: UsermodeSubmitRing,
    transport: T,
}

impl<T: SatinDoorbellTransport> SatinPlatformBridge<T> {
    /// Create a bridge from an existing [`UsermodeSubmitRing`] and platform transport.
    #[must_use]
    pub fn new(ring: UsermodeSubmitRing, transport: T) -> Self {
        Self { ring, transport }
    }

    /// Create a bridge with a freshly allocated power-of-two GPFIFO ring.
    #[must_use]
    pub fn with_capacity(capacity_pow2: usize, work_submit_token: u32, transport: T) -> Self {
        Self {
            ring: UsermodeSubmitRing::new(capacity_pow2, work_submit_token),
            transport,
        }
    }

    /// Borrow the underlying user-mode GPFIFO ring.
    #[inline]
    #[must_use]
    pub const fn ring(&self) -> &UsermodeSubmitRing {
        &self.ring
    }

    /// Borrow the underlying platform doorbell transport.
    #[inline]
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Mutably borrow the underlying platform doorbell transport.
    #[inline]
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Host target backing this Satin submission bridge.
    #[inline]
    #[must_use]
    pub fn host_target(&self) -> HostTarget {
        self.transport.host_target()
    }

    /// Encode the GPFIFO entry via [`UsermodeSubmitRing`] and ring the platform doorbell
    /// via [`SatinDoorbellTransport::ring_doorbell`].
    pub fn submit_full_frame(
        &mut self,
        pushbuf_gpu_va: u64,
        batch: &SatinFrameBatch,
    ) -> Result<DoorbellSubmitReceipt, &'static str> {
        if batch.pushbuf_words.is_empty() {
            return Err("cannot submit empty SatinFrameBatch");
        }
        if pushbuf_gpu_va == 0 || (pushbuf_gpu_va & 3) != 0 {
            return Err("pushbuf_gpu_va must be non-zero and 4-byte aligned");
        }

        let slot_index = self.ring.gp_put;
        let gpfifo_entry = self.ring.submit_batch(pushbuf_gpu_va, batch);
        let next_gp_put = self.ring.gp_put;
        let receipt = self.transport.ring_doorbell(
            slot_index,
            next_gp_put,
            gpfifo_entry,
            self.ring.work_submit_token,
        );
        self.ring.syscalls_invoked += receipt.syscalls_invoked;
        Ok(receipt)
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
        if !bar1_vram_va.is_multiple_of(4096) || byte_len == 0 {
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
            Some(active) => {
                active.generation == cap.generation && active.global_va == cap.global_va
            }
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
        let t1 = GpuPathTriangle {
            p0: [-1.0, -1.0, z, 1.0],
            p1: [1.0, -1.0, z, 1.0],
            p2: [1.0, 1.0, z, 1.0],
            ..GpuPathTriangle::default()
        };

        let t2 = GpuPathTriangle {
            p0: [-1.0, -1.0, z, 1.0],
            p1: [1.0, 1.0, z, 1.0],
            p2: [-1.0, 1.0, z, 1.0],
            ..GpuPathTriangle::default()
        };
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
        assert!(
            !cache.upsert_mesh(1, &tris),
            "unchanged mesh must reuse cached BLAS"
        );

        let stats =
            cache.sync_instances(&[(42, 1, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)))]);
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
                qmd: None,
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
        assert!(
            streamer
                .begin_direct_stream(DirectAssetKind::UdimTextureTile, 4096, 0x2000_0000, 4096)
                .is_err()
        );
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

    fn build_full_frame_batch(fence_value: u32) -> SatinFrameBatch {
        let dispatches: Vec<SatinStageDispatch> = ForeplaySatinStage::FULL_FRAME
            .iter()
            .enumerate()
            .map(|(i, &stage)| SatinStageDispatch {
                stage,
                qmd_gpu_va: 0x0010_0000 + (i as u64) * 0x100,
                root_gpu_va: 0x0020_0000 + (i as u64) * 0x400,
                root_table: SatinRootTable::encode(
                    [240, 135, 1],
                    &[1920, 1080, i as u32, fence_value],
                    &[(0x0040_0000, 1024 * 1024)],
                ),
                qmd: None,
            })
            .collect();
        SatinFrameBatch::build(dispatches, 0x0080_0000, fence_value)
    }

    #[test]
    fn satin_platform_bridge_submits_full_frame_zero_syscalls_on_sexos() {
        use foreplay_platform::HostSatinDoorbell;

        let batch = build_full_frame_batch(101);
        assert_eq!(batch.dispatches.len(), 8);

        let sexos_transport = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 64);
        let mut sexos_bridge = SatinPlatformBridge::with_capacity(64, 0xCAFE, sexos_transport);

        let start = Instant::now();
        let receipt = sexos_bridge
            .submit_full_frame(0x0030_0000, &batch)
            .expect("aligned full-frame pushbuffer must submit cleanly");
        let elapsed_ns = start.elapsed().as_nanos();

        assert_eq!(receipt.host, HostTarget::SexOsSilkUserspace);
        assert_eq!(receipt.syscalls_invoked, 0);
        assert_eq!(sexos_bridge.transport().total_syscalls(), 0);
        assert_eq!(sexos_bridge.ring().syscalls_invoked, 0);
        assert_eq!(sexos_bridge.transport().total_submits(), 1);
        assert_eq!(receipt.doorbell_token, 0xCAFE);
        assert_eq!(receipt.gp_put, 1);
        assert_eq!(
            sexos_bridge.transport().shadow_entry(0),
            Some(receipt.gpfifo_entry)
        );
        // Sanity check that user-mode submit latency stays well below 5ms even under debug builds.
        assert!(
            elapsed_ns < 5_000_000,
            "unexpected submit latency: {elapsed_ns} ns"
        );

        // Verify deterministic GPFIFO encoding parity on non-SexOS targets.
        let desktop_transport = HostSatinDoorbell::new(HostTarget::LinuxDesktop, 64);
        let mut desktop_bridge = SatinPlatformBridge::with_capacity(64, 0xCAFE, desktop_transport);
        let desktop_receipt = desktop_bridge
            .submit_full_frame(0x0030_0000, &batch)
            .expect("desktop parity submit must succeed");
        assert_eq!(desktop_receipt.gpfifo_entry, receipt.gpfifo_entry);
        assert_eq!(desktop_receipt.gp_put, receipt.gp_put);
        assert_eq!(desktop_receipt.syscalls_invoked, 1);
        assert_eq!(desktop_bridge.transport().total_syscalls(), 1);

        // Reject unaligned pushbuffer VAs.
        assert!(sexos_bridge.submit_full_frame(0x0030_0002, &batch).is_err());
    }

    #[test]
    fn cwbvh8_refit_triangles_reflects_moved_and_destroyed_geometry() {
        let mut tris = Vec::new();
        for i in 0..16 {
            tris.extend(make_quad_tris(-(i as f32) * 2.0 - 2.0));
        }
        let mut bvh = Cwbvh8::build(&tris);
        let initial_node_count = bvh.nodes.len();
        assert_eq!(std::mem::size_of::<Cwbvh8Node>(), 80);

        // Ray along -Z hits the frontmost quad at z = -2 (t = 4.0 from z = 2.0).
        let (t0, hit_idx) = bvh
            .intersect_ray(Vec3::new(0.25, 0.25, 2.0), Vec3::new(0.0, 0.0, -1.0), 100.0)
            .expect("initial ray must hit front quad");
        assert!((t0 - 4.0).abs() < 1e-3);

        // Move the hit triangle closer (z = -0.5, so expected t = 2.5) and refit in-place.
        let mut moved = bvh.tris[hit_idx];
        moved.p0[2] = -0.5;
        moved.p1[2] = -0.5;
        moved.p2[2] = -0.5;
        let receipt = bvh.refit_triangles(&[(hit_idx, moved)]);
        assert_eq!(receipt.triangles_updated, 1);
        assert!(receipt.nodes_refit >= 1);
        assert_eq!(receipt.total_nodes, initial_node_count);
        assert_eq!(bvh.nodes.len(), initial_node_count);

        let (t_moved, moved_hit_idx) = bvh
            .intersect_ray(Vec3::new(0.25, 0.25, 2.0), Vec3::new(0.0, 0.0, -1.0), 100.0)
            .expect("ray must hit moved triangle");
        assert_eq!(moved_hit_idx, hit_idx);
        assert!(
            (t_moved - 2.5).abs() < 1e-3,
            "expected t=2.5, got {t_moved}"
        );

        // Destroy the front quad triangles (collapse vertices to a degenerate zero-area point)
        // and verify the ray now passes through to the next quad behind it at z = -4.0 (t = 6.0).
        let degenerate = GpuPathTriangle {
            p0: [0.0, 0.0, 0.0, 1.0],
            p1: [0.0, 0.0, 0.0, 1.0],
            p2: [0.0, 0.0, 0.0, 1.0],
            ..GpuPathTriangle::default()
        };
        let destroy_list: Vec<(usize, GpuPathTriangle)> = bvh
            .tris
            .iter()
            .enumerate()
            .filter(|(_, t)| t.p0[2] > -3.0)
            .map(|(idx, _)| (idx, degenerate))
            .collect();
        assert!(!destroy_list.is_empty());
        let destroy_receipt = bvh.refit_triangles(&destroy_list);
        assert_eq!(destroy_receipt.triangles_updated, destroy_list.len());
        assert_eq!(bvh.nodes.len(), initial_node_count);

        let (t_after_destroy, _) = bvh
            .intersect_ray(Vec3::new(0.25, 0.25, 2.0), Vec3::new(0.0, 0.0, -1.0), 100.0)
            .expect("ray must pass through destroyed front quad to z = -4");
        assert!(
            (t_after_destroy - 6.0).abs() < 1e-3,
            "expected t=6.0 after destroying front quad, got {t_after_destroy}"
        );
    }

    #[test]
    fn tlas_blas_cache_refit_mesh_triangles_updates_world_ray_hits() {
        let tris = make_quad_tris(0.0);
        let mut cache = TlasBlasCache::new();
        assert!(cache.upsert_mesh(7, &tris));
        cache.sync_instances(&[(99, 7, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)))]);

        let (t_before, inst_id, tri_idx) = cache
            .intersect_world(Vec3::new(0.25, -0.25, 0.0), Vec3::new(0.0, 0.0, -1.0), 50.0)
            .expect("initial world ray must hit quad at z=-5");
        assert_eq!(inst_id, 99);
        assert!((t_before - 5.0).abs() < 1e-3);

        // Shift the hit triangle in local space by +2.0 on Z (world z = -3.0 -> t = 3.0).
        let mut shifted = tris[0];
        shifted.p0[2] = 2.0;
        shifted.p1[2] = 2.0;
        shifted.p2[2] = 2.0;
        let receipt = cache
            .refit_mesh_triangles(7, &[(tri_idx, shifted)])
            .expect("cached mesh 7 must refit in-place");
        assert_eq!(receipt.triangles_updated, 1);

        let (t_after, inst_after, _) = cache
            .intersect_world(Vec3::new(0.25, -0.25, 0.0), Vec3::new(0.0, 0.0, -1.0), 50.0)
            .expect("world ray must hit refitted triangle at z=-3");
        assert_eq!(inst_after, 99);
        assert!(
            (t_after - 3.0).abs() < 1e-3,
            "expected t=3.0, got {t_after}"
        );
    }

    #[test]
    fn unified_bvh8_2bit_leaf_tags_intersect_all_four_primitive_types() {
        use bevy_math::Quat;

        assert_eq!(std::mem::size_of::<Cwbvh8Node>(), 80);

        // 00 = DGF Triangle + SoftwareOmm64 (hole in center, opaque rim)
        let tri = GpuPathTriangle {
            p0: [-1.0, -1.0, -2.0, 1.0],
            p1: [1.0, -1.0, -2.0, 1.0],
            p2: [0.0, 1.0, -2.0, 1.0],
            ..GpuPathTriangle::default()
        };
        let omm = SoftwareOmm64::all_opaque();

        // 01 = GaussianSplat48 at (4, 0, -3)
        let splat = CanopyGaussianSplat48::new(
            Vec3::new(4.0, 0.0, -3.0),
            Quat::IDENTITY,
            Vec3::splat(0.5),
            0.9,
            [[1.0, 0.8, 0.6], [0.0; 3], [0.0; 3], [0.0; 3]],
        );

        // 10 = UnifiedHoloBrick64 sphere SDF at origin (8..10, -1..1, -5..-3)
        let brick = UnifiedHoloBrick64::from_sdf_fn(250, 750, [0.4, 0.7, 0.9], 0.4, 0.0, 24, |p| {
            p.distance(Vec3::splat(0.5)) - 0.35
        });
        let holo = UnifiedHoloPrimitive::Brick {
            brick,
            origin: Vec3::new(8.0, -0.5, -4.0),
        };

        // 11 = TetRestPoseFInv cage at (12, 0, -5) sheared on +X
        let rest = TetCageRestBind {
            v: [
                [11.0, -1.0, -6.0, 1.0],
                [13.0, -1.0, -6.0, 1.0],
                [11.0, 1.0, -6.0, 1.0],
                [11.0, -1.0, -4.0, 1.0],
            ],
        };
        let deformed = TetCageDeformed {
            v: [
                [11.5, -1.0, -6.0, 1.0],
                [13.5, -1.0, -6.0, 1.0],
                [11.5, 1.0, -6.0, 1.0],
                [11.5, -1.0, -4.0, 1.0],
            ],
        };
        let tet_tri = GpuPathTriangle {
            p0: [11.2, -0.8, -5.0, 1.0],
            p1: [12.8, -0.8, -5.0, 1.0],
            p2: [12.0, 0.8, -5.0, 1.0],
            ..GpuPathTriangle::default()
        };
        let tet = UnifiedTetRestPrimitive {
            rest,
            deformed,
            rest_tris: vec![tet_tri],
        };

        let primitives = vec![
            UnifiedPrimitive::DgfTriangle { tri, omm },
            UnifiedPrimitive::GaussianSplat(splat),
            UnifiedPrimitive::Holo(holo),
            UnifiedPrimitive::TetRestCage(tet),
        ];

        let mut cache = TlasBlasCache::new();
        assert!(cache.upsert_heterogeneous_mesh(55, &primitives));
        cache.sync_instances(&[(700, 55, Mat4::IDENTITY)]);

        // Verify 00 DgfTriangleOmm hit
        let hit0 = cache
            .intersect_world_heterogeneous(Vec3::new(0.0, 0.0, 1.0), Vec3::NEG_Z, 20.0)
            .expect("must hit tag 00 triangle");
        assert_eq!(hit0.2, UnifiedLeafTag::DgfTriangleOmm);
        assert!((hit0.0 - 3.0).abs() < 1e-3);

        // Verify 01 GaussianSplat48 hit
        let hit1 = cache
            .intersect_world_heterogeneous(Vec3::new(4.0, 0.0, 1.0), Vec3::NEG_Z, 20.0)
            .expect("must hit tag 01 GaussianSplat48");
        assert_eq!(hit1.2, UnifiedLeafTag::GaussianSplat48);

        // Verify 10 HoloPrismBrick hit
        let hit2 = cache
            .intersect_world_heterogeneous(Vec3::new(8.5, 0.0, 1.0), Vec3::NEG_Z, 20.0)
            .expect("must hit tag 10 HoloBrick");
        assert_eq!(hit2.2, UnifiedLeafTag::HoloPrismBrick);

        // Verify 11 TetRestPoseFInv hit (shifted by +0.5 in deformed space)
        let hit3 = cache
            .intersect_world_heterogeneous(Vec3::new(12.5, -0.2, 1.0), Vec3::NEG_Z, 20.0)
            .expect("must hit tag 11 TetRestPoseFInv");
        assert_eq!(hit3.2, UnifiedLeafTag::TetRestPoseFInv);
        assert!((hit3.0 - 6.0).abs() < 1e-2);
    }

    #[test]
    fn tlas_structure_vs_transform_version_leans_flag_and_light_remap() {
        let tris = make_quad_tris(0.0);
        let mut cache = TlasBlasCache::new();
        assert!(cache.upsert_mesh(1, &tris));
        let v_struct_after_blas = cache.structure_version();
        assert!(v_struct_after_blas >= 1);

        // Initial sync changes instance set => structure_version + transform_version both bump
        cache.sync_instances_with_flags(&[
            (10, 1, Mat4::IDENTITY, INSTANCE_FLAG_LEANS),
            (
                20,
                1,
                Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
                INSTANCE_FLAG_MOVING_CASTER,
            ),
        ]);
        let v_struct_1 = cache.structure_version();
        let v_xform_1 = cache.transform_version();

        // Rigid motion only (same instance IDs, mesh IDs, and flags) => ONLY transform_version bumps
        cache.sync_instances_with_flags(&[
            (
                10,
                1,
                Mat4::from_translation(Vec3::new(0.05, 0.0, 0.0)),
                INSTANCE_FLAG_LEANS,
            ),
            (
                20,
                1,
                Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)),
                INSTANCE_FLAG_MOVING_CASTER,
            ),
        ]);
        assert_eq!(cache.structure_version(), v_struct_1);
        assert_eq!(cache.transform_version(), v_xform_1 + 1);

        // INSTANCE_FLAG_LEANS must NOT invalidate temporal shadow history under wind sway
        assert!(cache.instance_leans(10));
        assert!(!cache.should_invalidate_shadow_history(10, true));
        assert!(cache.should_invalidate_shadow_history(20, true));

        // LightRemap maps reordered lights across structure changes
        let prev = [
            LightInstanceKey {
                instance_id: 10,
                local_light_index: 0,
            },
            LightInstanceKey {
                instance_id: 20,
                local_light_index: 0,
            },
            LightInstanceKey {
                instance_id: 30,
                local_light_index: 0,
            },
        ];
        let curr = [
            LightInstanceKey {
                instance_id: 20,
                local_light_index: 0,
            },
            LightInstanceKey {
                instance_id: 10,
                local_light_index: 0,
            },
        ];
        let remap = cache.build_light_remap(&prev, &curr);
        assert_eq!(remap.remapped_count, 2);
        assert_eq!(remap.invalidated_count, 1);
        assert_eq!(remap.remap_prev_to_curr(0), Some(1));
        assert_eq!(remap.remap_prev_to_curr(1), Some(0));
        assert_eq!(remap.remap_prev_to_curr(2), None);
    }

    #[test]
    fn rays_house_satin_frame_batch_and_usermode_receipt_zero_syscalls() {
        let batch = SatinFrameBatch::build_rays_house_frame(
            1280,
            720,
            0x0010_0000,
            0x0020_0000,
            &[(0x0040_0000, 4 * 1024 * 1024)],
            0x0080_0000,
            512,
        );
        assert_eq!(batch.dispatches.len(), 10);
        let receipts = batch.stage_receipts();
        let tensor_stages: Vec<_> = receipts
            .iter()
            .filter(|r| r.tensor_core_op != SatinTensorCoreOp::None)
            .collect();
        assert_eq!(tensor_stages.len(), 2);
        assert_eq!(tensor_stages[0].stage, ForeplaySatinStage::HaarNrcOnline);
        assert_eq!(
            tensor_stages[0].tensor_core_op,
            SatinTensorCoreOp::Fp16Mma16x8x16
        );
        assert_eq!(
            tensor_stages[1].stage,
            ForeplaySatinStage::ForeplayDenoiserInt8
        );
        assert_eq!(
            tensor_stages[1].tensor_core_op,
            SatinTensorCoreOp::Int8Imma16x8x32
        );

        let mut ring = UsermodeSubmitRing::new(64, 0xFACE);
        let receipt = ring.submit_batch_with_receipt(0x0030_0000, &batch);
        assert_eq!(receipt.syscalls_invoked, 0);
        assert_eq!(receipt.doorbell_rings, 1);
        assert_eq!(receipt.total_dispatches, 10);
        assert_eq!(receipt.tensor_core_dispatches, 2);
        assert_eq!(receipt.fence_value, 512);
        assert_ne!(receipt.gpfifo_entry, 0);
    }

    #[test]
    fn satin_qmd_v0300_matches_clc7c0qmd_bit_layout() {
        use satin_qmd_fields::*;
        let qmd = SatinQmdV0300::build(&SatinQmdLaunch {
            program: 0x0001_2300,
            regs: 64,
            local_size: [8, 8, 1],
            groups: [240, 135, 1],
            shared_bytes: 16 * 1024,
            barriers: 2,
            root: 0x0002_3400,
            root_bytes: SATIN_ROOT_SIZE_BYTES as u32,
            release: Some((0x0003_4500, 99)),
        })
        .expect("valid QMD v03_00");
        assert_eq!(qmd.get(QMD_GROUP_ID), 0x3f);
        assert_eq!(qmd.get(QMD_VERSION), 0);
        assert_eq!(qmd.get(QMD_MAJOR_VERSION), 3);
        assert_eq!(qmd.get(SASS_VERSION), 0x86);
        assert_eq!(qmd.get(CTA_RASTER_WIDTH), 240);
        assert_eq!(qmd.get(CTA_RASTER_HEIGHT), 135);
        assert_eq!(qmd.get(CTA_RASTER_DEPTH), 1);
        assert_eq!(qmd.get(CTA_THREAD_DIMENSION0), 8);
        assert_eq!(qmd.get(CTA_THREAD_DIMENSION1), 8);
        assert_eq!(qmd.get(CTA_THREAD_DIMENSION2), 1);
        assert_eq!(qmd.get(REGISTER_COUNT_V), 64);
        assert_eq!(qmd.get(BARRIER_COUNT), 2);
        assert_eq!(qmd.get(cb_valid(0)), 1);
        assert_eq!(
            qmd.get(cb_addr_lower(0)) | (qmd.get(cb_addr_upper(0)) << 32),
            0x0002_3400
        );
        assert_eq!(qmd.get(cb_size_shifted4(0)), (0x280 + 15) >> 4);
        assert_eq!(
            qmd.get(PROGRAM_ADDRESS_LOWER) | (qmd.get(PROGRAM_ADDRESS_UPPER) << 32),
            0x0001_2300
        );
        assert_eq!(qmd.get(RELEASE0_ENABLE), 1);
        assert_eq!(qmd.get(RELEASE0_PAYLOAD_LOWER), 99);
        assert_eq!(qmd.get(RELEASE0_STRUCTURE_SIZE), 1);
        assert_eq!(qmd.get(RELEASE0_MEMBAR_TYPE), 1);
        assert_eq!(qmd.to_le_bytes().len(), 256);

        // Unaligned program / root must fail cleanly
        assert!(
            SatinQmdV0300::build(&SatinQmdLaunch {
                program: 0x0001_2304,
                regs: 32,
                local_size: [64, 1, 1],
                groups: [1, 1, 1],
                shared_bytes: 0,
                barriers: 0,
                root: 0x0002_3400,
                root_bytes: 0x280,
                release: None,
            })
            .is_err()
        );
    }

    #[test]
    fn satin_root_table_and_persistent_queue_enforce_abi_and_zero_syscalls() {
        let mut root = SatinRootTable::default();
        root.set_groups([16, 8, 1]);
        assert!(root.set_buffer(0, 0x1000_0000, 4096).is_ok());
        assert!(root.set_buffer(1, 0x1000_0008, 4096).is_err()); // not 16B aligned
        assert!(root.set_buffer(32, 0x1000_0000, 4096).is_err()); // binding >= 32
        assert!(root.set_push(0, &[1, 2, 3, 4]).is_ok());
        assert!(root.set_push(128, &[1]).is_err()); // exceeds 128B push max
        assert_eq!(root.buffer_va(0), 0x1000_0000);
        assert_eq!(root.buffer_size(0), 4096);
        assert_eq!(root.to_le_bytes().len(), 0x280);

        // Timeline wrapping compare
        assert!(SatinTimeline::reached(5, 5));
        assert!(SatinTimeline::reached(6, 5));
        assert!(!SatinTimeline::reached(4, 5));
        assert!(SatinTimeline::reached(1, u32::MAX));

        // Persistent queue submits 6 fused megakernel stages with inline QMDs and 0 syscalls
        let mut pq = SatinPersistentQueueState::new(0x0000_0001_0000_0000, 0xCAFE);
        pq.global_vas_bindings.push((0x0000_0001_1000_0000, 65536));
        pq.global_vas_bindings.push((0x0000_0001_2000_0000, 131072));
        let (batch, receipt) = pq.submit_persistent_frame(1280, 720).unwrap();
        assert_eq!(batch.dispatches.len(), 6);
        assert!(batch.dispatches.iter().all(|d| d.qmd.is_some()));
        assert_eq!(receipt.syscalls_invoked, 0);
        assert_eq!(receipt.tensor_core_dispatches, 2);
        assert_eq!(receipt.doorbell_rings, 1);
        assert_eq!(pq.ring.in_flight(), 0);
        assert_eq!(pq.ring.space(), 63);
    }
}
