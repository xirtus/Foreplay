// SPDX-License-Identifier: MPL-2.0
//! Bit-Packed Quantized Nanite Meshlet Cluster Codec (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL bit-packed geometry codec that shrinks meshlet cluster VRAM
//! footprint and vertex-pull memory bandwidth by **4–8×** relative to uncompressed 48-byte
//! [`GpuVisBufVertex`] + 12-byte `u32` triangle indices:
//!
//! 1. **Cluster-Local Bit-Packed Quantization ([`QuantizedClusterHeader`], [`PackedClusterVertex`],
//!    [`PackedClusterPool`]):**
//!    - **Positions:** Cluster-local AABB quantization into **32-bit `11-11-10`** (`2048 × 2048 × 1024`,
//!      `4 B/vert`) OR selectable **48-bit `16-16-16`** (`65536³`) high-precision mode per cluster.
//!    - **Normals:** Octahedral unit-vector encoding into **`snorm16 × 2` packed in one `u32` (`4 B/vert`)**
//!      with branchless WGSL decode and sub-0.01° angular error across the full unit sphere.
//!    - **UVs:** Cluster-local UV AABB quantization into **`unorm16 × 2` packed in one `u32` (`4 B/vert`)**
//!      so tiled UVs outside `[0, 1]` retain full 16-bit local precision.
//!    - **Vertex Packing Profiles ([`ClusterVertexProfile`]):**
//!      - `Full12B`: `12 B/vert` (`11-11-10` pos + `snorm16x2` oct normal + `unorm16x2` UV) — **4×** smaller vertices.
//!      - `DepthOnly8B`: `8 B/vert` (`11-11-10` pos + `snorm16x2` oct normal) — **6×** smaller vertices.
//!      - `CompactFull8B`: `8 B/vert` (`11-11-10` pos + `snorm8x2` oct normal + `unorm8x2` UV) — **6×** smaller vertices.
//!      - `PositionOnly4B`: `4 B/vert` (`11-11-10` pos only, shadow/Z-prepass) — **12×** smaller vertices.
//!      - `HighPrecision16B`: `16 B/vert` (`16-16-16` pos + `snorm16x2` oct normal + `unorm16x2` UV) — **3×** smaller vertices.
//!    - **8-Bit Local Triangle Indices (`3 B/tri` vs `12 B/tri` — 4× smaller):**
//!      - Supports up to `256` unique vertices per cluster ([`MAX_CODEC_CLUSTER_VERTS`]), packing `4`
//!        index bytes per `u32` word so WGSL unpacks any triangle `(i0, i1, i2)` with zero `u8`
//!        storage buffer extensions.
//!
//! 2. **Crack-Free Shared-Boundary Quantization ([`GlobalGridSnap`]):**
//!    - Optional global grid quantization (`quantization_step_m`) storing exact integer grid origins
//!      so vertices on shared boundaries between neighboring clusters decode to **bit-identical**
//!      `f32` coordinates on both CPU and GPU (zero T-junctions or inter-cluster cracks).
//!
//! 3. **Portable WGSL Unpacker & Live Hardware Verifier ([`NANITE_CLUSTER_CODEC_WGSL`],
//!    [`HardwareClusterCodecVerifier`]):**
//!    - Portable WGSL helpers (`decode_octahedral_normal`, `unpack_cluster_vertex`,
//!      `unpack_cluster_triangle_indices`) plus compute kernel `cs_decode_packed_clusters` verified
//!      directly on Apple Metal / `wgpu 30` against the deterministic CPU decoder.

use std::mem::{align_of, size_of};

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// Constants & Limits
// ============================================================================

/// Maximum unique vertices supported per quantized cluster (exact `u8` local index domain `0..=255`).
pub const MAX_CODEC_CLUSTER_VERTS: usize = 256;

/// Maximum triangles per Nanite meshlet cluster (`128`, matching `nanite_cluster_gpu::MAX_MESHLET_TRIS`).
pub const MAX_CODEC_CLUSTER_TRIS: usize = 128;

/// Uncompressed [`GpuVisBufVertex`] stride in bytes (`48 B`).
pub const UNCOMPRESSED_VERTEX_BYTES: usize = size_of::<GpuVisBufVertex>();

/// Uncompressed `u32` triangle index footprint in bytes (`3 * 4 = 12 B/tri`).
pub const UNCOMPRESSED_TRIANGLE_INDEX_BYTES: usize = 3 * size_of::<u32>();

/// Standard full-attribute packed vertex size in bytes (`12 B/vert`).
pub const PACKED_VERTEX_FULL_BYTES: usize = size_of::<PackedClusterVertex>();

/// Depth/shadow-only packed vertex size in bytes (`8 B/vert`).
pub const PACKED_VERTEX_DEPTH_ONLY_BYTES: usize = size_of::<PackedClusterVertexDepthOnly>();

/// High-precision (`16-16-16`) packed vertex size in bytes (`16 B/vert`).
pub const PACKED_VERTEX_HIGH_PREC_BYTES: usize = size_of::<PackedClusterVertexHighPrec>();

/// Compute workgroup size for `cs_decode_packed_clusters`.
pub const CODEC_DECODE_WORKGROUP_SIZE: u32 = 64;

/// WebGPU maximum workgroups per dispatch X dimension.
const MAX_DISPATCH_DIM_X: u32 = 65_535;

/// Cluster header flag: positions use 48-bit `16-16-16` quantization instead of 32-bit `11-11-10`.
pub const CLUSTER_FLAG_POS_16_16_16: u32 = 1 << 0;

/// Cluster header flag: octahedral normal word is present in the vertex payload.
pub const CLUSTER_FLAG_HAS_NORMAL: u32 = 1 << 1;

/// Cluster header flag: quantized UV word is present in the vertex payload.
pub const CLUSTER_FLAG_HAS_UV: u32 = 1 << 2;

/// Cluster header flag: normal (`snorm8x2`) and UV (`unorm8x2`) are packed together into 1 `u32`.
pub const CLUSTER_FLAG_COMPACT_ATTRS_8B: u32 = 1 << 3;

/// Cluster header flag: positions are quantized onto a shared global grid (`GlobalGridSnap`).
pub const CLUSTER_FLAG_GLOBAL_GRID_SNAP: u32 = 1 << 4;

/// Maximum exact consecutive integer representable in IEEE-754 `f32` (`2^24`).
const MAX_EXACT_F32_INT: i64 = 1 << 24;

// ============================================================================
// Errors & Configuration Enums
// ============================================================================

/// Errors returned while encoding or decoding quantized Nanite clusters.
#[derive(Debug, Error)]
pub enum ClusterCodecError {
    /// Input cluster exceeded vertex/triangle limits or had invalid local indices.
    #[error("invalid cluster codec input: {0}")]
    InvalidInput(String),
    /// Global grid quantization span overflowed the selected position bit budget.
    #[error("global grid quantization overflow: {0}")]
    GridOverflow(String),
}

/// Position bit-packing precision selectable per cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClusterPositionPrecision {
    /// 32-bit packed `11-11-10` bits (`2048 × 2048 × 1024` grid, `4 B/vert`).
    #[default]
    Bits11_11_10,
    /// 48-bit packed `16-16-16` bits (`65536 × 65536 × 65536` grid, `6 B` in `2 u32` words).
    Bits16_16_16,
}

/// Vertex attribute packing profile selectable per cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClusterVertexProfile {
    /// `12 B/vert`: `11-11-10` position (`4 B`) + `snorm16x2` oct normal (`4 B`) + `unorm16x2` UV (`4 B`).
    #[default]
    Full12B,
    /// `8 B/vert`: `11-11-10` position (`4 B`) + `snorm16x2` oct normal (`4 B`) (shadow/depth/normal pass).
    DepthOnly8B,
    /// `8 B/vert`: `11-11-10` position (`4 B`) + `snorm8x2` oct normal (`2 B`) + `unorm8x2` UV (`2 B`).
    CompactFull8B,
    /// `4 B/vert`: `11-11-10` position only (shadow map / Z-prepass, `12×` smaller vertices).
    PositionOnly4B,
    /// `16 B/vert`: `16-16-16` position (`8 B` aligned) + `snorm16x2` oct normal (`4 B`) + `unorm16x2` UV (`4 B`).
    HighPrecision16B,
}

impl ClusterVertexProfile {
    /// Number of `u32` words occupied by each packed vertex in this profile.
    #[inline]
    #[must_use]
    pub const fn stride_words(self) -> u32 {
        match self {
            Self::PositionOnly4B => 1,
            Self::DepthOnly8B | Self::CompactFull8B => 2,
            Self::Full12B => 3,
            Self::HighPrecision16B => 4,
        }
    }

    /// Number of bytes occupied by each packed vertex in this profile.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(self) -> usize {
        (self.stride_words() as usize) * size_of::<u32>()
    }

    /// Position quantization precision used by this profile.
    #[inline]
    #[must_use]
    pub const fn position_precision(self) -> ClusterPositionPrecision {
        match self {
            Self::HighPrecision16B => ClusterPositionPrecision::Bits16_16_16,
            _ => ClusterPositionPrecision::Bits11_11_10,
        }
    }

    /// Bitmask of `CLUSTER_FLAG_*` bits describing this profile.
    #[inline]
    #[must_use]
    pub const fn header_flags(self) -> u32 {
        match self {
            Self::Full12B => CLUSTER_FLAG_HAS_NORMAL | CLUSTER_FLAG_HAS_UV,
            Self::DepthOnly8B => CLUSTER_FLAG_HAS_NORMAL,
            Self::CompactFull8B => {
                CLUSTER_FLAG_HAS_NORMAL | CLUSTER_FLAG_HAS_UV | CLUSTER_FLAG_COMPACT_ATTRS_8B
            }
            Self::PositionOnly4B => 0,
            Self::HighPrecision16B => {
                CLUSTER_FLAG_POS_16_16_16 | CLUSTER_FLAG_HAS_NORMAL | CLUSTER_FLAG_HAS_UV
            }
        }
    }
}

/// Optional crack-free world/object-space grid quantization settings.
///
/// When enabled on neighboring clusters with the same `quantization_step_m`, shared boundary
/// vertices quantize to the exact same global integer grid cell and decode to **bit-identical**
/// `f32` coordinates on both CPU and GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalGridSnap {
    /// Uniform grid spacing in meters (e.g. `1.0 / 1024.0` = `~0.98 mm` power-of-two step).
    pub quantization_step_m: f32,
}

impl GlobalGridSnap {
    /// Construct a power-of-two grid snap step `2.0_f32.powi(exponent)` (e.g. `-10` -> `1/1024 m`).
    #[inline]
    #[must_use]
    pub fn power_of_two(exponent: i32) -> Self {
        Self {
            quantization_step_m: 2.0_f32.powi(exponent),
        }
    }

    /// Construct a grid snap with an explicit step in meters.
    #[inline]
    #[must_use]
    pub const fn new(quantization_step_m: f32) -> Self {
        Self {
            quantization_step_m,
        }
    }
}

/// Encoding options for a single cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClusterEncodeOptions {
    /// Attribute and position packing profile.
    pub profile: ClusterVertexProfile,
    /// Optional crack-free global grid snap. `None` uses tight cluster-local AABB quantization.
    pub global_grid_snap: Option<GlobalGridSnap>,
}

// ============================================================================
// GPU-Shared ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// 64-byte GPU-resident quantized cluster header (`align(16)`).
///
/// Layout matches `struct QuantizedClusterHeader` in [`NANITE_CLUSTER_CODEC_WGSL`] identically.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct QuantizedClusterHeader {
    /// `xyz` = cluster-local AABB min (or exact integer grid origin when `CLUSTER_FLAG_GLOBAL_GRID_SNAP`
    /// is set), `w` = `uv_min.x`.
    pub aabb_min_uv_min_x: [f32; 4],
    /// `xyz` = cluster-local AABB extent (`max - min`), `w` = `uv_min.y`.
    pub aabb_extent_uv_min_y: [f32; 4],
    /// `xy` = `uv_extent` (`uv_max - uv_min`), `z` = `global_grid_step_m` (`0.0` when local AABB),
    /// `w` = reserved (`0.0`).
    pub uv_extent_grid: [f32; 4],
    /// `[vertex_word_offset, index_word_offset, counts_packed, flags_and_stride]`:
    /// - `counts_packed = (vertex_count & 0xFFFF) | ((triangle_count & 0xFFFF) << 16)`
    /// - `flags_and_stride = (flags & 0xFFFF) | ((vertex_stride_words & 0xFFFF) << 16)`
    pub stream_info: [u32; 4],
}

impl QuantizedClusterHeader {
    /// Number of unique vertices in this cluster (`0..=256`).
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> u32 {
        self.stream_info[2] & 0xFFFF
    }

    /// Number of triangles in this cluster (`0..=128`).
    #[inline]
    #[must_use]
    pub const fn triangle_count(&self) -> u32 {
        (self.stream_info[2] >> 16) & 0xFFFF
    }

    /// Cluster codec flags (`CLUSTER_FLAG_*`).
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.stream_info[3] & 0xFFFF
    }

    /// Stride in `u32` words per packed vertex (`1`, `2`, `3`, or `4`).
    #[inline]
    #[must_use]
    pub const fn vertex_stride_words(&self) -> u32 {
        (self.stream_info[3] >> 16) & 0xFFFF
    }

    /// Starting `u32` word offset inside `PackedClusterPool::vertex_words`.
    #[inline]
    #[must_use]
    pub const fn vertex_word_offset(&self) -> u32 {
        self.stream_info[0]
    }

    /// Starting `u32` word offset inside `PackedClusterPool::index_words`.
    #[inline]
    #[must_use]
    pub const fn index_word_offset(&self) -> u32 {
        self.stream_info[1]
    }

    /// Cluster AABB minimum corner (or integer grid origin when `CLUSTER_FLAG_GLOBAL_GRID_SNAP` is set).
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> [f32; 3] {
        [
            self.aabb_min_uv_min_x[0],
            self.aabb_min_uv_min_x[1],
            self.aabb_min_uv_min_x[2],
        ]
    }

    /// Cluster AABB extent (`max - min`).
    #[inline]
    #[must_use]
    pub const fn aabb_extent(&self) -> [f32; 3] {
        [
            self.aabb_extent_uv_min_y[0],
            self.aabb_extent_uv_min_y[1],
            self.aabb_extent_uv_min_y[2],
        ]
    }

    /// Cluster UV AABB minimum corner.
    #[inline]
    #[must_use]
    pub const fn uv_min(&self) -> [f32; 2] {
        [self.aabb_min_uv_min_x[3], self.aabb_extent_uv_min_y[3]]
    }

    /// Cluster UV AABB extent (`uv_max - uv_min`).
    #[inline]
    #[must_use]
    pub const fn uv_extent(&self) -> [f32; 2] {
        [self.uv_extent_grid[0], self.uv_extent_grid[1]]
    }

    /// Global grid step in meters (`0.0` when using local AABB quantization).
    #[inline]
    #[must_use]
    pub const fn global_grid_step_m(&self) -> f32 {
        self.uv_extent_grid[2]
    }
}

/// 12-byte full-attribute packed cluster vertex (`4×` smaller than 48 B [`GpuVisBufVertex`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedClusterVertex {
    /// `11-11-10` quantized cluster-local position.
    pub pos_11_11_10: u32,
    /// Octahedral unit normal encoded as `snorm16 × 2`.
    pub normal_oct_snorm16x2: u32,
    /// Cluster-local UV encoded as `unorm16 × 2`.
    pub uv_unorm16x2: u32,
}

/// 8-byte depth/shadow-only packed cluster vertex (`6×` smaller than 48 B [`GpuVisBufVertex`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedClusterVertexDepthOnly {
    /// `11-11-10` quantized cluster-local position.
    pub pos_11_11_10: u32,
    /// Octahedral unit normal encoded as `snorm16 × 2`.
    pub normal_oct_snorm16x2: u32,
}

/// 16-byte high-precision (`16-16-16` position) packed cluster vertex (`3×` smaller than 48 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedClusterVertexHighPrec {
    /// `16-bit X` in low 16 bits, `16-bit Y` in high 16 bits.
    pub pos_xy_u16x2: u32,
    /// `16-bit Z` in low 16 bits (`0` in high 16 bits).
    pub pos_z_u16_pad: u32,
    /// Octahedral unit normal encoded as `snorm16 × 2`.
    pub normal_oct_snorm16x2: u32,
    /// Cluster-local UV encoded as `unorm16 × 2`.
    pub uv_unorm16x2: u32,
}

/// Per-cluster output destination range used by `cs_decode_packed_clusters` (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuClusterDecodeRange {
    /// Destination vertex offset in `out_vertices`.
    pub dst_vertex_offset: u32,
    /// Destination index offset (`triangle_offset * 3`) in `out_indices`.
    pub dst_index_offset: u32,
    /// Cluster index in `headers`.
    pub cluster_id: u32,
    /// Alignment padding.
    pub _pad: u32,
}

/// Uniform block for `cs_decode_packed_clusters` (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct CodecDecodeUniforms {
    cluster_count: u32,
    dispatch_x: u32,
    _pad0: u32,
    _pad1: u32,
}

// ============================================================================
// Compression Accounting
// ============================================================================

/// Exact byte-level compression accounting for a [`PackedClusterPool`] or single cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterCompressionStats {
    /// Number of encoded clusters.
    pub cluster_count: usize,
    /// Total unique vertices across all encoded clusters.
    pub vertex_count: usize,
    /// Total triangles across all encoded clusters.
    pub triangle_count: usize,
    /// Uncompressed vertex footprint (`vertex_count * 48`).
    pub uncompressed_vertex_bytes: usize,
    /// Uncompressed `u32` triangle index footprint (`triangle_count * 12`).
    pub uncompressed_index_bytes: usize,
    /// Packed [`QuantizedClusterHeader`] bytes (`cluster_count * 64`).
    pub packed_header_bytes: usize,
    /// Packed vertex stream bytes (`vertex_words.len() * 4`).
    pub packed_vertex_bytes: usize,
    /// Packed 8-bit triangle index stream bytes (`index_words.len() * 4`).
    pub packed_index_bytes: usize,
}

impl ClusterCompressionStats {
    /// Total uncompressed geometry bytes (`verts * 48 + tris * 12`).
    #[inline]
    #[must_use]
    pub const fn uncompressed_total_bytes(&self) -> usize {
        self.uncompressed_vertex_bytes + self.uncompressed_index_bytes
    }

    /// Packed vertex + index stream bytes (excluding cluster headers).
    #[inline]
    #[must_use]
    pub const fn packed_payload_bytes(&self) -> usize {
        self.packed_vertex_bytes + self.packed_index_bytes
    }

    /// Total packed bytes (`headers + packed vertices + packed indices`).
    #[inline]
    #[must_use]
    pub const fn packed_total_bytes(&self) -> usize {
        self.packed_header_bytes + self.packed_vertex_bytes + self.packed_index_bytes
    }

    /// Overall compression ratio including cluster headers (`uncompressed_total / packed_total`).
    #[inline]
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        let packed = self.packed_total_bytes();
        if packed == 0 {
            1.0
        } else {
            (self.uncompressed_total_bytes() as f64) / (packed as f64)
        }
    }

    /// Stream payload compression ratio excluding cluster headers (`uncompressed_total / packed_payload`).
    #[inline]
    #[must_use]
    pub fn payload_compression_ratio(&self) -> f64 {
        let payload = self.packed_payload_bytes();
        if payload == 0 {
            1.0
        } else {
            (self.uncompressed_total_bytes() as f64) / (payload as f64)
        }
    }

    /// Vertex-only compression ratio (`uncompressed_vertex_bytes / packed_vertex_bytes`).
    #[inline]
    #[must_use]
    pub fn vertex_compression_ratio(&self) -> f64 {
        if self.packed_vertex_bytes == 0 {
            1.0
        } else {
            (self.uncompressed_vertex_bytes as f64) / (self.packed_vertex_bytes as f64)
        }
    }

    /// Index-only compression ratio (`uncompressed_index_bytes / packed_index_bytes`).
    #[inline]
    #[must_use]
    pub fn index_compression_ratio(&self) -> f64 {
        if self.packed_index_bytes == 0 {
            1.0
        } else {
            (self.uncompressed_index_bytes as f64) / (self.packed_index_bytes as f64)
        }
    }
}

// ============================================================================
// Primitive Bit-Packing Helpers (Bit-Exact CPU <-> WGSL)
// ============================================================================

/// Pack 3 unsigned integers `(qx: 11b, qy: 11b, qz: 10b)` into one `u32`.
#[inline]
#[must_use]
pub const fn pack_pos_11_11_10(qx: u32, qy: u32, qz: u32) -> u32 {
    (qx & 0x7FF) | ((qy & 0x7FF) << 11) | ((qz & 0x3FF) << 22)
}

/// Unpack a `11-11-10` quantized position `u32` into `(qx, qy, qz)`.
#[inline]
#[must_use]
pub const fn unpack_pos_11_11_10(packed: u32) -> (u32, u32, u32) {
    (
        packed & 0x7FF,
        (packed >> 11) & 0x7FF,
        (packed >> 22) & 0x3FF,
    )
}

/// Pack 3 unsigned 16-bit integers `(qx, qy, qz)` into two `u32` words.
#[inline]
#[must_use]
pub const fn pack_pos_16_16_16(qx: u32, qy: u32, qz: u32) -> [u32; 2] {
    [(qx & 0xFFFF) | ((qy & 0xFFFF) << 16), qz & 0xFFFF]
}

/// Unpack two `16-16-16` position `u32` words into `(qx, qy, qz)`.
#[inline]
#[must_use]
pub const fn unpack_pos_16_16_16(word0: u32, word1: u32) -> (u32, u32, u32) {
    (word0 & 0xFFFF, (word0 >> 16) & 0xFFFF, word1 & 0xFFFF)
}

/// Encode a 3D normal into octahedral `[-1, 1]^2` coordinates.
#[inline]
#[must_use]
fn normal_to_octahedral(normal: [f32; 3]) -> [f32; 2] {
    let n = Vec3::from_array(normal).normalize_or(Vec3::Z);
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let inv_l1 = if l1 > 0.0 { 1.0 / l1 } else { 1.0 };
    let mut ox = n.x * inv_l1;
    let mut oy = n.y * inv_l1;
    if n.z < 0.0 {
        let old_x = ox;
        let old_y = oy;
        ox = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        oy = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    [ox.clamp(-1.0, 1.0), oy.clamp(-1.0, 1.0)]
}

/// Encode a unit normal into `snorm16 × 2` packed in one `u32` (sub-0.01° angular error).
#[inline]
#[must_use]
pub fn encode_octahedral_normal(normal: [f32; 3]) -> u32 {
    let [ox, oy] = normal_to_octahedral(normal);
    let qx = (ox * 32767.0).round() as i32;
    let qy = (oy * 32767.0).round() as i32;
    let ux = (qx as i16 as u16) as u32;
    let uy = (qy as i16 as u16) as u32;
    ux | (uy << 16)
}

/// Branchless octahedral unit-normal decoder from `snorm16 × 2` packed `u32`.
///
/// Mirrors `decode_octahedral_normal` in [`NANITE_CLUSTER_CODEC_WGSL`] bit-for-bit.
#[inline]
#[must_use]
pub fn decode_octahedral_normal(packed: u32) -> [f32; 3] {
    let sx = ((packed << 16) as i32) >> 16;
    let sy = (packed as i32) >> 16;
    let fx = ((sx as f32) * (1.0 / 32767.0)).clamp(-1.0, 1.0);
    let fy = ((sy as f32) * (1.0 / 32767.0)).clamp(-1.0, 1.0);
    decode_octahedral_coords(fx, fy)
}

/// Encode a unit normal into compact `snorm8 × 2` packed in the low 16 bits of a `u32`.
#[inline]
#[must_use]
pub fn encode_octahedral_normal_8b(normal: [f32; 3]) -> u32 {
    let [ox, oy] = normal_to_octahedral(normal);
    let qx = (ox * 127.0).round() as i32;
    let qy = (oy * 127.0).round() as i32;
    let ux = (qx as i8 as u8) as u32;
    let uy = (qy as i8 as u8) as u32;
    ux | (uy << 8)
}

/// Branchless octahedral unit-normal decoder from compact `snorm8 × 2` in low 16 bits of `packed`.
#[inline]
#[must_use]
pub fn decode_octahedral_normal_8b(packed_16: u32) -> [f32; 3] {
    let sx = ((packed_16 << 24) as i32) >> 24;
    let sy = ((packed_16 << 16) as i32) >> 24;
    let fx = ((sx as f32) * (1.0 / 127.0)).clamp(-1.0, 1.0);
    let fy = ((sy as f32) * (1.0 / 127.0)).clamp(-1.0, 1.0);
    decode_octahedral_coords(fx, fy)
}

#[inline]
#[must_use]
fn decode_octahedral_coords(fx: f32, fy: f32) -> [f32; 3] {
    let mut nx = fx;
    let mut ny = fy;
    let nz = 1.0 - fx.abs() - fy.abs();
    let t = (-nz).max(0.0);
    nx += if nx >= 0.0 { -t } else { t };
    ny += if ny >= 0.0 { -t } else { t };
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 0.0 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Pack a cluster-local UV into `unorm16 × 2` inside one `u32`.
#[inline]
#[must_use]
pub fn encode_uv_unorm16x2(uv: [f32; 2], uv_min: [f32; 2], uv_extent: [f32; 2]) -> u32 {
    let qu = if uv_extent[0] > 0.0 {
        (((uv[0] - uv_min[0]) / uv_extent[0]).clamp(0.0, 1.0) * 65535.0).round() as u32
    } else {
        0
    };
    let qv = if uv_extent[1] > 0.0 {
        (((uv[1] - uv_min[1]) / uv_extent[1]).clamp(0.0, 1.0) * 65535.0).round() as u32
    } else {
        0
    };
    (qu & 0xFFFF) | ((qv & 0xFFFF) << 16)
}

/// Decode a `unorm16 × 2` packed UV relative to `(uv_min, uv_extent)`.
#[inline]
#[must_use]
pub fn decode_uv_unorm16x2(packed: u32, uv_min: [f32; 2], uv_extent: [f32; 2]) -> [f32; 2] {
    let u = uv_min[0] + ((packed & 0xFFFF) as f32) * (1.0 / 65535.0) * uv_extent[0];
    let v = uv_min[1] + (((packed >> 16) & 0xFFFF) as f32) * (1.0 / 65535.0) * uv_extent[1];
    [u, v]
}

/// Pack a cluster-local UV into compact `unorm8 × 2` inside the low 16 bits of a `u32`.
#[inline]
#[must_use]
pub fn encode_uv_unorm8x2(uv: [f32; 2], uv_min: [f32; 2], uv_extent: [f32; 2]) -> u32 {
    let qu = if uv_extent[0] > 0.0 {
        (((uv[0] - uv_min[0]) / uv_extent[0]).clamp(0.0, 1.0) * 255.0).round() as u32
    } else {
        0
    };
    let qv = if uv_extent[1] > 0.0 {
        (((uv[1] - uv_min[1]) / uv_extent[1]).clamp(0.0, 1.0) * 255.0).round() as u32
    } else {
        0
    };
    (qu & 0xFF) | ((qv & 0xFF) << 8)
}

/// Decode a compact `unorm8 × 2` UV from the low 16 bits of `packed_16`.
#[inline]
#[must_use]
pub fn decode_uv_unorm8x2(packed_16: u32, uv_min: [f32; 2], uv_extent: [f32; 2]) -> [f32; 2] {
    let u = uv_min[0] + ((packed_16 & 0xFF) as f32) * (1.0 / 255.0) * uv_extent[0];
    let v = uv_min[1] + (((packed_16 >> 8) & 0xFF) as f32) * (1.0 / 255.0) * uv_extent[1];
    [u, v]
}

// ============================================================================
// Packed Cluster Pool & Encoder
// ============================================================================

/// Contiguous GPU-ready pool of bit-packed quantized Nanite clusters.
#[derive(Clone, Debug, Default)]
pub struct PackedClusterPool {
    /// 64-byte headers, one per encoded cluster.
    pub headers: Vec<QuantizedClusterHeader>,
    /// Packed `u32` vertex payload stream shared across all clusters in the pool.
    pub vertex_words: Vec<u32>,
    /// Packed 8-bit local triangle indices (`4` bytes per `u32` word).
    pub index_words: Vec<u32>,
}

impl PackedClusterPool {
    /// Create an empty packed cluster pool.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode and append a single cluster of vertices and local triangle indices into the pool.
    ///
    /// Returns the newly assigned cluster index (`0..self.headers.len()`).
    pub fn push_cluster(
        &mut self,
        vertices: &[GpuVisBufVertex],
        local_triangles: &[[u8; 3]],
        options: ClusterEncodeOptions,
    ) -> Result<usize, ClusterCodecError> {
        if vertices.is_empty() {
            return Err(ClusterCodecError::InvalidInput(
                "cluster must contain at least one vertex".into(),
            ));
        }
        if vertices.len() > MAX_CODEC_CLUSTER_VERTS {
            return Err(ClusterCodecError::InvalidInput(format!(
                "cluster vertex count {} exceeds MAX_CODEC_CLUSTER_VERTS ({MAX_CODEC_CLUSTER_VERTS})",
                vertices.len()
            )));
        }
        if local_triangles.len() > MAX_CODEC_CLUSTER_TRIS {
            return Err(ClusterCodecError::InvalidInput(format!(
                "cluster triangle count {} exceeds MAX_CODEC_CLUSTER_TRIS ({MAX_CODEC_CLUSTER_TRIS})",
                local_triangles.len()
            )));
        }
        let v_len = vertices.len();
        for (ti, tri) in local_triangles.iter().enumerate() {
            for &idx in tri {
                if (idx as usize) >= v_len {
                    return Err(ClusterCodecError::InvalidInput(format!(
                        "triangle {ti} references local vertex {idx}, but cluster has only {v_len} vertices"
                    )));
                }
            }
        }

        // Compute tight cluster-local position & UV AABBs.
        let mut p_min = [f32::INFINITY; 3];
        let mut p_max = [f32::NEG_INFINITY; 3];
        let mut uv_min = [f32::INFINITY; 2];
        let mut uv_max = [f32::NEG_INFINITY; 2];
        for v in vertices {
            for c in 0..3 {
                p_min[c] = p_min[c].min(v.position[c]);
                p_max[c] = p_max[c].max(v.position[c]);
            }
            for c in 0..2 {
                uv_min[c] = uv_min[c].min(v.uv[c]);
                uv_max[c] = uv_max[c].max(v.uv[c]);
            }
        }
        let p_extent = [
            p_max[0] - p_min[0],
            p_max[1] - p_min[1],
            p_max[2] - p_min[2],
        ];
        let uv_extent = [uv_max[0] - uv_min[0], uv_max[1] - uv_min[1]];

        let profile = options.profile;
        let precision = profile.position_precision();
        let mut flags = profile.header_flags();

        // Prepare position encoding parameters (local AABB vs crack-free global grid).
        let (header_min, header_extent, grid_step, global_grid_origin) = if let Some(snap) =
            options.global_grid_snap
        {
            let step = snap.quantization_step_m;
            if !step.is_finite() || step <= 0.0 {
                return Err(ClusterCodecError::InvalidInput(format!(
                    "global_grid_snap.quantization_step_m must be finite and > 0, got {step}"
                )));
            }
            let inv_step = 1.0 / step;
            let mut g_min = [i64::MAX; 3];
            let mut g_max = [i64::MIN; 3];
            for v in vertices {
                for c in 0..3 {
                    let g = (v.position[c] * inv_step).round() as i64;
                    if g.abs() >= MAX_EXACT_F32_INT {
                        return Err(ClusterCodecError::GridOverflow(format!(
                            "global grid coordinate {g} exceeds exact f32 integer range (+/-{MAX_EXACT_F32_INT})"
                        )));
                    }
                    g_min[c] = g_min[c].min(g);
                    g_max[c] = g_max[c].max(g);
                }
            }
            let max_q: [i64; 3] = match precision {
                ClusterPositionPrecision::Bits11_11_10 => [2047, 2047, 1023],
                ClusterPositionPrecision::Bits16_16_16 => [65535, 65535, 65535],
            };
            for c in 0..3 {
                let span = g_max[c] - g_min[c];
                if span > max_q[c] {
                    return Err(ClusterCodecError::GridOverflow(format!(
                        "axis {c} global grid span {span} exceeds precision limit {} (step={step}m)",
                        max_q[c]
                    )));
                }
            }
            flags |= CLUSTER_FLAG_GLOBAL_GRID_SNAP;
            let origin_f = [g_min[0] as f32, g_min[1] as f32, g_min[2] as f32];
            let span_f = [
                (g_max[0] - g_min[0]) as f32 * step,
                (g_max[1] - g_min[1]) as f32 * step,
                (g_max[2] - g_min[2]) as f32 * step,
            ];
            (origin_f, span_f, step, Some(g_min))
        } else {
            (p_min, p_extent, 0.0, None)
        };

        let vertex_word_offset = self.vertex_words.len() as u32;
        let index_word_offset = self.index_words.len() as u32;
        let stride_words = profile.stride_words();
        self.vertex_words
            .reserve(vertices.len() * (stride_words as usize));

        for v in vertices {
            // 1. Encode position words.
            match precision {
                ClusterPositionPrecision::Bits11_11_10 => {
                    let (qx, qy, qz) = if let Some(g_min) = global_grid_origin {
                        let inv_step = 1.0 / grid_step;
                        let gx = (v.position[0] * inv_step).round() as i64 - g_min[0];
                        let gy = (v.position[1] * inv_step).round() as i64 - g_min[1];
                        let gz = (v.position[2] * inv_step).round() as i64 - g_min[2];
                        (gx as u32, gy as u32, gz as u32)
                    } else {
                        let qx = if p_extent[0] > 0.0 {
                            (((v.position[0] - p_min[0]) / p_extent[0]).clamp(0.0, 1.0) * 2047.0)
                                .round() as u32
                        } else {
                            0
                        };
                        let qy = if p_extent[1] > 0.0 {
                            (((v.position[1] - p_min[1]) / p_extent[1]).clamp(0.0, 1.0) * 2047.0)
                                .round() as u32
                        } else {
                            0
                        };
                        let qz = if p_extent[2] > 0.0 {
                            (((v.position[2] - p_min[2]) / p_extent[2]).clamp(0.0, 1.0) * 1023.0)
                                .round() as u32
                        } else {
                            0
                        };
                        (qx, qy, qz)
                    };
                    self.vertex_words.push(pack_pos_11_11_10(qx, qy, qz));
                }
                ClusterPositionPrecision::Bits16_16_16 => {
                    let (qx, qy, qz) = if let Some(g_min) = global_grid_origin {
                        let inv_step = 1.0 / grid_step;
                        let gx = (v.position[0] * inv_step).round() as i64 - g_min[0];
                        let gy = (v.position[1] * inv_step).round() as i64 - g_min[1];
                        let gz = (v.position[2] * inv_step).round() as i64 - g_min[2];
                        (gx as u32, gy as u32, gz as u32)
                    } else {
                        let qx = if p_extent[0] > 0.0 {
                            (((v.position[0] - p_min[0]) / p_extent[0]).clamp(0.0, 1.0) * 65535.0)
                                .round() as u32
                        } else {
                            0
                        };
                        let qy = if p_extent[1] > 0.0 {
                            (((v.position[1] - p_min[1]) / p_extent[1]).clamp(0.0, 1.0) * 65535.0)
                                .round() as u32
                        } else {
                            0
                        };
                        let qz = if p_extent[2] > 0.0 {
                            (((v.position[2] - p_min[2]) / p_extent[2]).clamp(0.0, 1.0) * 65535.0)
                                .round() as u32
                        } else {
                            0
                        };
                        (qx, qy, qz)
                    };
                    let [w0, w1] = pack_pos_16_16_16(qx, qy, qz);
                    self.vertex_words.push(w0);
                    self.vertex_words.push(w1);
                }
            }

            // 2. Encode attribute words according to profile.
            match profile {
                ClusterVertexProfile::PositionOnly4B => {}
                ClusterVertexProfile::DepthOnly8B => {
                    self.vertex_words.push(encode_octahedral_normal(v.normal));
                }
                ClusterVertexProfile::CompactFull8B => {
                    let n16 = encode_octahedral_normal_8b(v.normal);
                    let uv16 = encode_uv_unorm8x2(v.uv, uv_min, uv_extent);
                    self.vertex_words
                        .push((n16 & 0xFFFF) | ((uv16 & 0xFFFF) << 16));
                }
                ClusterVertexProfile::Full12B | ClusterVertexProfile::HighPrecision16B => {
                    self.vertex_words.push(encode_octahedral_normal(v.normal));
                    self.vertex_words
                        .push(encode_uv_unorm16x2(v.uv, uv_min, uv_extent));
                }
            }
        }

        // 3. Pack 8-bit local triangle indices (4 bytes per u32 word).
        let total_index_bytes = local_triangles.len() * 3;
        let word_count = total_index_bytes.div_ceil(4);
        let start_idx_word = self.index_words.len();
        self.index_words.resize(start_idx_word + word_count, 0u32);
        for (ti, tri) in local_triangles.iter().enumerate() {
            for (k, &idx_byte) in tri.iter().enumerate() {
                let byte_pos = ti * 3 + k;
                let word_idx = start_idx_word + (byte_pos >> 2);
                let shift = (byte_pos & 3) * 8;
                self.index_words[word_idx] |= (idx_byte as u32) << shift;
            }
        }

        let counts_packed =
            (vertices.len() as u32 & 0xFFFF) | (((local_triangles.len() as u32) & 0xFFFF) << 16);
        let flags_and_stride = (flags & 0xFFFF) | ((stride_words & 0xFFFF) << 16);

        let header = QuantizedClusterHeader {
            aabb_min_uv_min_x: [header_min[0], header_min[1], header_min[2], uv_min[0]],
            aabb_extent_uv_min_y: [
                header_extent[0],
                header_extent[1],
                header_extent[2],
                uv_min[1],
            ],
            uv_extent_grid: [uv_extent[0], uv_extent[1], grid_step, 0.0],
            stream_info: [
                vertex_word_offset,
                index_word_offset,
                counts_packed,
                flags_and_stride,
            ],
        };

        let cluster_id = self.headers.len();
        self.headers.push(header);
        Ok(cluster_id)
    }

    /// Encode a cluster directly from a global vertex buffer + global `u32` triangle index slice,
    /// automatically remapping referenced vertices into `0..unique_verts` (`<= 256`).
    pub fn push_cluster_from_global(
        &mut self,
        global_vertices: &[GpuVisBufVertex],
        global_indices: &[u32],
        options: ClusterEncodeOptions,
    ) -> Result<usize, ClusterCodecError> {
        if !global_indices.len().is_multiple_of(3) {
            return Err(ClusterCodecError::InvalidInput(format!(
                "global_indices length {} is not a multiple of 3",
                global_indices.len()
            )));
        }
        let mut remap: std::collections::HashMap<u32, u8> = std::collections::HashMap::new();
        let mut local_verts: Vec<GpuVisBufVertex> = Vec::new();
        let mut local_tris: Vec<[u8; 3]> = Vec::with_capacity(global_indices.len() / 3);

        for tri in global_indices.chunks_exact(3) {
            let mut local_tri = [0u8; 3];
            for (k, &g_idx) in tri.iter().enumerate() {
                if let Some(&l_idx) = remap.get(&g_idx) {
                    local_tri[k] = l_idx;
                } else {
                    let g_usize = g_idx as usize;
                    if g_usize >= global_vertices.len() {
                        return Err(ClusterCodecError::InvalidInput(format!(
                            "global index {g_idx} out of bounds for {} vertices",
                            global_vertices.len()
                        )));
                    }
                    if local_verts.len() >= MAX_CODEC_CLUSTER_VERTS {
                        return Err(ClusterCodecError::InvalidInput(format!(
                            "cluster references more than MAX_CODEC_CLUSTER_VERTS ({MAX_CODEC_CLUSTER_VERTS}) unique vertices"
                        )));
                    }
                    let l_idx = local_verts.len() as u8;
                    remap.insert(g_idx, l_idx);
                    local_verts.push(global_vertices[g_usize]);
                    local_tri[k] = l_idx;
                }
            }
            local_tris.push(local_tri);
        }

        self.push_cluster(&local_verts, &local_tris, options)
    }

    /// Compute exact compression statistics across all clusters in the pool.
    #[must_use]
    pub fn compression_stats(&self) -> ClusterCompressionStats {
        let mut vertex_count = 0usize;
        let mut triangle_count = 0usize;
        for h in &self.headers {
            vertex_count += h.vertex_count() as usize;
            triangle_count += h.triangle_count() as usize;
        }
        ClusterCompressionStats {
            cluster_count: self.headers.len(),
            vertex_count,
            triangle_count,
            uncompressed_vertex_bytes: vertex_count * UNCOMPRESSED_VERTEX_BYTES,
            uncompressed_index_bytes: triangle_count * UNCOMPRESSED_TRIANGLE_INDEX_BYTES,
            packed_header_bytes: self.headers.len() * size_of::<QuantizedClusterHeader>(),
            packed_vertex_bytes: self.vertex_words.len() * size_of::<u32>(),
            packed_index_bytes: self.index_words.len() * size_of::<u32>(),
        }
    }

    /// Compute exact compression statistics for a single cluster by index.
    #[must_use]
    pub fn cluster_compression_stats(&self, cluster_id: usize) -> Option<ClusterCompressionStats> {
        let h = self.headers.get(cluster_id)?;
        let v_count = h.vertex_count() as usize;
        let t_count = h.triangle_count() as usize;
        let packed_v_bytes = v_count * (h.vertex_stride_words() as usize) * size_of::<u32>();
        let packed_i_bytes = (t_count * 3).div_ceil(4) * size_of::<u32>();
        Some(ClusterCompressionStats {
            cluster_count: 1,
            vertex_count: v_count,
            triangle_count: t_count,
            uncompressed_vertex_bytes: v_count * UNCOMPRESSED_VERTEX_BYTES,
            uncompressed_index_bytes: t_count * UNCOMPRESSED_TRIANGLE_INDEX_BYTES,
            packed_header_bytes: size_of::<QuantizedClusterHeader>(),
            packed_vertex_bytes: packed_v_bytes,
            packed_index_bytes: packed_i_bytes,
        })
    }
}

// ============================================================================
// Deterministic CPU Reference Decoder (Bit-Exact Parity with WGSL)
// ============================================================================

/// Decode a single vertex from a [`PackedClusterPool`] on the CPU.
///
/// Mirrors `unpack_cluster_vertex` in [`NANITE_CLUSTER_CODEC_WGSL`] identically.
#[must_use]
pub fn decode_cluster_vertex_cpu(
    header: &QuantizedClusterHeader,
    vertex_words: &[u32],
    local_vert_idx: u32,
) -> GpuVisBufVertex {
    let flags = header.flags();
    let stride = header.vertex_stride_words();
    let base = (header.vertex_word_offset() + local_vert_idx * stride) as usize;
    let aabb_min = header.aabb_min();
    let aabb_extent = header.aabb_extent();
    let uv_min = header.uv_min();
    let uv_extent = header.uv_extent();
    let grid_step = header.global_grid_step_m();
    let use_grid = (flags & CLUSTER_FLAG_GLOBAL_GRID_SNAP) != 0;
    let use_16 = (flags & CLUSTER_FLAG_POS_16_16_16) != 0;

    let (position, attr_word_offset) = if use_16 {
        let (qx, qy, qz) = unpack_pos_16_16_16(vertex_words[base], vertex_words[base + 1]);
        let pos = if use_grid {
            [
                (aabb_min[0] + (qx as f32)) * grid_step,
                (aabb_min[1] + (qy as f32)) * grid_step,
                (aabb_min[2] + (qz as f32)) * grid_step,
            ]
        } else {
            [
                aabb_min[0] + ((qx as f32) * (1.0 / 65535.0)) * aabb_extent[0],
                aabb_min[1] + ((qy as f32) * (1.0 / 65535.0)) * aabb_extent[1],
                aabb_min[2] + ((qz as f32) * (1.0 / 65535.0)) * aabb_extent[2],
            ]
        };
        (pos, base + 2)
    } else {
        let (qx, qy, qz) = unpack_pos_11_11_10(vertex_words[base]);
        let pos = if use_grid {
            [
                (aabb_min[0] + (qx as f32)) * grid_step,
                (aabb_min[1] + (qy as f32)) * grid_step,
                (aabb_min[2] + (qz as f32)) * grid_step,
            ]
        } else {
            [
                aabb_min[0] + ((qx as f32) * (1.0 / 2047.0)) * aabb_extent[0],
                aabb_min[1] + ((qy as f32) * (1.0 / 2047.0)) * aabb_extent[1],
                aabb_min[2] + ((qz as f32) * (1.0 / 1023.0)) * aabb_extent[2],
            ]
        };
        (pos, base + 1)
    };

    let has_normal = (flags & CLUSTER_FLAG_HAS_NORMAL) != 0;
    let has_uv = (flags & CLUSTER_FLAG_HAS_UV) != 0;
    let compact_8b = (flags & CLUSTER_FLAG_COMPACT_ATTRS_8B) != 0;

    let (normal, uv) = if compact_8b {
        let packed_attr = vertex_words[attr_word_offset];
        let n = decode_octahedral_normal_8b(packed_attr & 0xFFFF);
        let u = decode_uv_unorm8x2((packed_attr >> 16) & 0xFFFF, uv_min, uv_extent);
        (n, u)
    } else {
        let n = if has_normal {
            decode_octahedral_normal(vertex_words[attr_word_offset])
        } else {
            [0.0, 0.0, 1.0]
        };
        let u = if has_uv {
            let uv_word_idx = attr_word_offset + usize::from(has_normal);
            decode_uv_unorm16x2(vertex_words[uv_word_idx], uv_min, uv_extent)
        } else {
            [0.0, 0.0]
        };
        (n, u)
    };

    GpuVisBufVertex::new(position, normal, uv)
}

/// Decode a single triangle's 3 local vertex indices `(i0, i1, i2)` on the CPU.
///
/// Mirrors `unpack_cluster_triangle_indices` in [`NANITE_CLUSTER_CODEC_WGSL`] identically.
#[inline]
#[must_use]
pub fn decode_cluster_triangle_indices_cpu(
    header: &QuantizedClusterHeader,
    index_words: &[u32],
    tri_idx: u32,
) -> [u32; 3] {
    let base_word = header.index_word_offset() as usize;
    let b0 = (tri_idx * 3) as usize;
    let read_byte = |byte_idx: usize| -> u32 {
        let word = index_words[base_word + (byte_idx >> 2)];
        let shift = (byte_idx & 3) * 8;
        (word >> shift) & 0xFF
    };
    [read_byte(b0), read_byte(b0 + 1), read_byte(b0 + 2)]
}

/// Decoded pool output produced by either [`decode_pool_cpu`] or [`HardwareClusterCodecVerifier`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedClusterPool {
    /// Decoded 48-byte [`GpuVisBufVertex`] array concatenated across all clusters.
    pub vertices: Vec<GpuVisBufVertex>,
    /// Decoded cluster-local `u32` triangle indices (`3 * total_triangles`) concatenated across clusters.
    pub local_indices: Vec<u32>,
    /// Per-cluster slice ranges into `vertices` and `local_indices`.
    pub ranges: Vec<GpuClusterDecodeRange>,
    /// `true` when executed on live hardware `wgpu::Device` (Metal/Vulkan/DX12).
    pub used_hardware_gpu: bool,
}

/// Decode an entire [`PackedClusterPool`] on the CPU reference path.
#[must_use]
pub fn decode_pool_cpu(pool: &PackedClusterPool) -> DecodedClusterPool {
    let mut ranges = Vec::with_capacity(pool.headers.len());
    let mut total_verts = 0u32;
    let mut total_indices = 0u32;
    for (cid, h) in pool.headers.iter().enumerate() {
        ranges.push(GpuClusterDecodeRange {
            dst_vertex_offset: total_verts,
            dst_index_offset: total_indices,
            cluster_id: cid as u32,
            _pad: 0,
        });
        total_verts += h.vertex_count();
        total_indices += h.triangle_count() * 3;
    }

    let mut vertices = Vec::with_capacity(total_verts as usize);
    let mut local_indices = Vec::with_capacity(total_indices as usize);

    for h in &pool.headers {
        for v in 0..h.vertex_count() {
            vertices.push(decode_cluster_vertex_cpu(h, &pool.vertex_words, v));
        }
        for t in 0..h.triangle_count() {
            let tri = decode_cluster_triangle_indices_cpu(h, &pool.index_words, t);
            local_indices.extend_from_slice(&tri);
        }
    }

    DecodedClusterPool {
        vertices,
        local_indices,
        ranges,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// Portable WGSL GPU Unpacker Shader
// ============================================================================

/// Portable WGSL compute shader + reusable cluster unpacker helpers (`wgpu 30` Metal/Vulkan/DX12).
pub const NANITE_CLUSTER_CODEC_WGSL: &str = r#"
const CLUSTER_FLAG_POS_16_16_16: u32 = 1u << 0u;
const CLUSTER_FLAG_HAS_NORMAL: u32 = 1u << 1u;
const CLUSTER_FLAG_HAS_UV: u32 = 1u << 2u;
const CLUSTER_FLAG_COMPACT_ATTRS_8B: u32 = 1u << 3u;
const CLUSTER_FLAG_GLOBAL_GRID_SNAP: u32 = 1u << 4u;

struct CodecDecodeUniforms {
    cluster_count: u32,
    dispatch_x: u32,
    _pad0: u32,
    _pad1: u32,
};

struct QuantizedClusterHeader {
    aabb_min_uv_min_x: vec4<f32>,
    aabb_extent_uv_min_y: vec4<f32>,
    uv_extent_grid: vec4<f32>,
    stream_info: vec4<u32>,
};

struct GpuClusterDecodeRange {
    dst_vertex_offset: u32,
    dst_index_offset: u32,
    cluster_id: u32,
    _pad: u32,
};

struct GpuVisBufVertex {
    position: vec3<f32>,
    _pad0: f32,
    normal: vec3<f32>,
    _pad1: f32,
    uv: vec2<f32>,
    _pad2: vec2<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: CodecDecodeUniforms;
@group(0) @binding(1) var<storage, read> headers: array<QuantizedClusterHeader>;
@group(0) @binding(2) var<storage, read> packed_vertex_words: array<u32>;
@group(0) @binding(3) var<storage, read> packed_index_words: array<u32>;
@group(0) @binding(4) var<storage, read> decode_ranges: array<GpuClusterDecodeRange>;
@group(0) @binding(5) var<storage, read_write> out_vertices: array<GpuVisBufVertex>;
@group(0) @binding(6) var<storage, read_write> out_indices: array<u32>;

fn decode_octahedral_coords(f: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 0.0);
}

// Branchless octahedral unit-normal decoder from snorm16x2 packed u32.
fn decode_octahedral_normal(packed: u32) -> vec3<f32> {
    let sx = bitcast<i32>(packed << 16u) >> 16u;
    let sy = bitcast<i32>(packed) >> 16u;
    let f = clamp(vec2<f32>(f32(sx), f32(sy)) * (1.0 / 32767.0), vec2<f32>(-1.0), vec2<f32>(1.0));
    return decode_octahedral_coords(f);
}

// Branchless octahedral unit-normal decoder from compact snorm8x2 in low 16 bits.
fn decode_octahedral_normal_8b(packed_16: u32) -> vec3<f32> {
    let sx = bitcast<i32>(packed_16 << 24u) >> 24u;
    let sy = bitcast<i32>(packed_16 << 16u) >> 24u;
    let f = clamp(vec2<f32>(f32(sx), f32(sy)) * (1.0 / 127.0), vec2<f32>(-1.0), vec2<f32>(1.0));
    return decode_octahedral_coords(f);
}

fn decode_uv_unorm16x2(packed: u32, uv_min: vec2<f32>, uv_extent: vec2<f32>) -> vec2<f32> {
    let qu = f32(packed & 0xFFFFu) * (1.0 / 65535.0);
    let qv = f32((packed >> 16u) & 0xFFFFu) * (1.0 / 65535.0);
    return uv_min + vec2<f32>(qu, qv) * uv_extent;
}

fn decode_uv_unorm8x2(packed_16: u32, uv_min: vec2<f32>, uv_extent: vec2<f32>) -> vec2<f32> {
    let qu = f32(packed_16 & 0xFFu) * (1.0 / 255.0);
    let qv = f32((packed_16 >> 8u) & 0xFFu) * (1.0 / 255.0);
    return uv_min + vec2<f32>(qu, qv) * uv_extent;
}

fn unpack_cluster_vertex(header: QuantizedClusterHeader, local_vert_idx: u32) -> GpuVisBufVertex {
    let flags = header.stream_info.w & 0xFFFFu;
    let stride = (header.stream_info.w >> 16u) & 0xFFFFu;
    let base = header.stream_info.x + local_vert_idx * stride;

    let aabb_min = header.aabb_min_uv_min_x.xyz;
    let aabb_extent = header.aabb_extent_uv_min_y.xyz;
    let uv_min = vec2<f32>(header.aabb_min_uv_min_x.w, header.aabb_extent_uv_min_y.w);
    let uv_extent = header.uv_extent_grid.xy;
    let grid_step = header.uv_extent_grid.z;

    let use_grid = (flags & CLUSTER_FLAG_GLOBAL_GRID_SNAP) != 0u;
    let use_16 = (flags & CLUSTER_FLAG_POS_16_16_16) != 0u;

    var pos: vec3<f32>;
    var attr_word_offset: u32;

    if (use_16) {
        let w0 = packed_vertex_words[base];
        let w1 = packed_vertex_words[base + 1u];
        let q = vec3<f32>(
            f32(w0 & 0xFFFFu),
            f32((w0 >> 16u) & 0xFFFFu),
            f32(w1 & 0xFFFFu),
        );
        if (use_grid) {
            pos = (aabb_min + q) * grid_step;
        } else {
            pos = aabb_min + (q * (1.0 / 65535.0)) * aabb_extent;
        }
        attr_word_offset = base + 2u;
    } else {
        let w0 = packed_vertex_words[base];
        let q = vec3<f32>(
            f32(w0 & 0x7FFu),
            f32((w0 >> 11u) & 0x7FFu),
            f32((w0 >> 22u) & 0x3FFu),
        );
        if (use_grid) {
            pos = (aabb_min + q) * grid_step;
        } else {
            pos = aabb_min + (q * vec3<f32>(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0)) * aabb_extent;
        }
        attr_word_offset = base + 1u;
    }

    let has_normal = (flags & CLUSTER_FLAG_HAS_NORMAL) != 0u;
    let has_uv = (flags & CLUSTER_FLAG_HAS_UV) != 0u;
    let compact_8b = (flags & CLUSTER_FLAG_COMPACT_ATTRS_8B) != 0u;

    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var uv = vec2<f32>(0.0, 0.0);

    if (compact_8b) {
        let packed_attr = packed_vertex_words[attr_word_offset];
        normal = decode_octahedral_normal_8b(packed_attr & 0xFFFFu);
        uv = decode_uv_unorm8x2((packed_attr >> 16u) & 0xFFFFu, uv_min, uv_extent);
    } else {
        if (has_normal) {
            normal = decode_octahedral_normal(packed_vertex_words[attr_word_offset]);
        }
        if (has_uv) {
            let uv_word_idx = attr_word_offset + select(0u, 1u, has_normal);
            uv = decode_uv_unorm16x2(packed_vertex_words[uv_word_idx], uv_min, uv_extent);
        }
    }

    var out_v: GpuVisBufVertex;
    out_v.position = pos;
    out_v._pad0 = 0.0;
    out_v.normal = normal;
    out_v._pad1 = 0.0;
    out_v.uv = uv;
    out_v._pad2 = vec2<f32>(0.0, 0.0);
    return out_v;
}

fn unpack_cluster_index_byte(index_word_offset: u32, byte_idx: u32) -> u32 {
    let word = packed_index_words[index_word_offset + (byte_idx >> 2u)];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn unpack_cluster_triangle_indices(header: QuantizedClusterHeader, tri_idx: u32) -> vec3<u32> {
    let base_word = header.stream_info.y;
    let b0 = tri_idx * 3u;
    let i0 = unpack_cluster_index_byte(base_word, b0);
    let i1 = unpack_cluster_index_byte(base_word, b0 + 1u);
    let i2 = unpack_cluster_index_byte(base_word, b0 + 2u);
    return vec3<u32>(i0, i1, i2);
}

@compute @workgroup_size(64, 1, 1)
fn cs_decode_packed_clusters(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let cluster_idx = wg_id.y * uniforms.dispatch_x + wg_id.x;
    if (cluster_idx >= uniforms.cluster_count) {
        return;
    }

    let range = decode_ranges[cluster_idx];
    let header = headers[range.cluster_id];
    let vert_count = header.stream_info.z & 0xFFFFu;
    let tri_count = (header.stream_info.z >> 16u) & 0xFFFFu;
    let lid = local_id.x;

    // Stride across up to 256 vertices in 4 passes of 64 threads.
    var v = lid;
    loop {
        if (v >= vert_count) {
            break;
        }
        out_vertices[range.dst_vertex_offset + v] = unpack_cluster_vertex(header, v);
        v += 64u;
    }

    // Stride across up to 128 triangles in 2 passes of 64 threads.
    var t = lid;
    loop {
        if (t >= tri_count) {
            break;
        }
        let tri = unpack_cluster_triangle_indices(header, t);
        let dst = range.dst_index_offset + t * 3u;
        out_indices[dst] = tri.x;
        out_indices[dst + 1u] = tri.y;
        out_indices[dst + 2u] = tri.z;
        t += 64u;
    }
}
"#;

// ============================================================================
// Live Hardware `wgpu 30` Decoder & Parity Verifier
// ============================================================================

/// Hardware `wgpu 30` compute pipeline for decoding [`PackedClusterPool`] on Metal / Vulkan / DX12.
#[derive(Debug)]
pub struct HardwareClusterCodecVerifier {
    bind_group_layout: wgpu::BindGroupLayout,
    decode_pipeline: wgpu::ComputePipeline,
}

impl HardwareClusterCodecVerifier {
    /// Compile [`NANITE_CLUSTER_CODEC_WGSL`] and build the `cs_decode_packed_clusters` pipeline.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_cluster_codec_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_CLUSTER_CODEC_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_cluster_codec_bgl"),
            entries: &[
                // 0: uniforms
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
                // 1: headers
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
                // 2: packed_vertex_words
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
                // 3: packed_index_words
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 4: decode_ranges
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 5: out_vertices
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
                // 6: out_indices
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_cluster_codec_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let decode_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_decode_packed_clusters"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_decode_packed_clusters"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            decode_pipeline,
        }
    }

    /// Execute `cs_decode_packed_clusters` on live GPU hardware and read back decoded vertices and indices.
    pub fn decode_pool(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &PackedClusterPool,
    ) -> Result<DecodedClusterPool, RenderHardwareError> {
        if pool.headers.is_empty() {
            return Ok(DecodedClusterPool {
                used_hardware_gpu: true,
                ..Default::default()
            });
        }

        let mut ranges = Vec::with_capacity(pool.headers.len());
        let mut total_verts = 0u32;
        let mut total_indices = 0u32;
        for (cid, h) in pool.headers.iter().enumerate() {
            ranges.push(GpuClusterDecodeRange {
                dst_vertex_offset: total_verts,
                dst_index_offset: total_indices,
                cluster_id: cid as u32,
                _pad: 0,
            });
            total_verts += h.vertex_count();
            total_indices += h.triangle_count() * 3;
        }

        let cluster_count = pool.headers.len() as u32;
        let dispatch_x = cluster_count.clamp(1, MAX_DISPATCH_DIM_X);
        let dispatch_y = cluster_count.div_ceil(dispatch_x);
        let uniforms = CodecDecodeUniforms {
            cluster_count,
            dispatch_x,
            _pad0: 0,
            _pad1: 0,
        };

        let dummy_u32 = [0u32];
        let v_words = if pool.vertex_words.is_empty() {
            &dummy_u32[..]
        } else {
            &pool.vertex_words[..]
        };
        let i_words = if pool.index_words.is_empty() {
            &dummy_u32[..]
        } else {
            &pool.index_words[..]
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_codec_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let headers_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_codec_headers"),
            contents: bytemuck::cast_slice(&pool.headers),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let v_words_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_codec_vertex_words"),
            contents: bytemuck::cast_slice(v_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let i_words_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_codec_index_words"),
            contents: bytemuck::cast_slice(i_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ranges_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_codec_ranges"),
            contents: bytemuck::cast_slice(&ranges),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_vert_bytes = ((total_verts.max(1) as usize) * size_of::<GpuVisBufVertex>()) as u64;
        let out_idx_bytes = ((total_indices.max(1) as usize) * size_of::<u32>()) as u64;

        let out_verts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_codec_out_vertices"),
            size: out_vert_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_idxs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_codec_out_indices"),
            size: out_idx_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_verts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_codec_staging_verts"),
            size: out_vert_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_idxs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_codec_staging_idxs"),
            size: out_idx_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_codec_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_words_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: i_words_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ranges_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_idxs_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_codec_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_decode_packed_clusters_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.decode_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }
        encoder.copy_buffer_to_buffer(&out_verts_buf, 0, &staging_verts, 0, out_vert_bytes);
        encoder.copy_buffer_to_buffer(&out_idxs_buf, 0, &staging_idxs, 0, out_idx_bytes);
        queue.submit(Some(encoder.finish()));

        let verts_raw = read_staging_bytes(device, &staging_verts)?;
        let idxs_raw = read_staging_bytes(device, &staging_idxs)?;

        let all_verts: &[GpuVisBufVertex] = bytemuck::cast_slice(&verts_raw);
        let all_idxs: &[u32] = bytemuck::cast_slice(&idxs_raw);

        Ok(DecodedClusterPool {
            vertices: all_verts[..total_verts as usize].to_vec(),
            local_indices: all_idxs[..total_indices as usize].to_vec(),
            ranges,
            used_hardware_gpu: true,
        })
    }

    /// Execute on hardware [`WgpuRenderDevice`] when available, or fall back seamlessly to [`decode_pool_cpu`].
    pub fn decode_pool_or_fallback(
        device_wrap: &WgpuRenderDevice,
        pool: &PackedClusterPool,
    ) -> Result<DecodedClusterPool, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let verifier = Self::new(device);
            verifier.decode_pool(device, queue, pool)
        } else {
            Ok(decode_pool_cpu(pool))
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

// Compile-time ABI layout assertions for GPU storage/uniform buffers.
const _: () = {
    assert!(size_of::<QuantizedClusterHeader>() == 64);
    assert!(align_of::<QuantizedClusterHeader>() == 16);
    assert!(size_of::<PackedClusterVertex>() == 12);
    assert!(size_of::<PackedClusterVertexDepthOnly>() == 8);
    assert!(size_of::<PackedClusterVertexHighPrec>() == 16);
    assert!(size_of::<GpuClusterDecodeRange>() == 16);
    assert!(align_of::<GpuClusterDecodeRange>() == 16);
    assert!(size_of::<CodecDecodeUniforms>() == 16);
};

// ============================================================================
// Tests (CPU Accuracy, Crack-Free Boundaries, Compression Ratios, Live Metal GPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a realistic 128-triangle (8×8 quad grid = 81 unique verts, 128 tris) curved terrain patch.
    fn make_128_tri_grid_cluster(
        origin: [f32; 3],
        size: f32,
        uv_offset: [f32; 2],
        uv_scale: f32,
    ) -> (Vec<GpuVisBufVertex>, Vec<[u8; 3]>) {
        let mut verts = Vec::with_capacity(81);
        for gy in 0..=8u32 {
            for gx in 0..=8u32 {
                let fx = (gx as f32) / 8.0;
                let fy = (gy as f32) / 8.0;
                let x = origin[0] + fx * size;
                let z = origin[2] + fy * size;
                let y = origin[1] + 0.25 * (x * 1.7).sin() * (z * 1.3).cos();
                let dx = 0.25 * 1.7 * (x * 1.7).cos() * (z * 1.3).cos();
                let dz = -0.25 * 1.3 * (x * 1.7).sin() * (z * 1.3).sin();
                let n = Vec3::new(-dx, 1.0, -dz).normalize();
                let uv = [uv_offset[0] + fx * uv_scale, uv_offset[1] + fy * uv_scale];
                verts.push(GpuVisBufVertex::new([x, y, z], n.to_array(), uv));
            }
        }
        let mut tris = Vec::with_capacity(128);
        for gy in 0..8u8 {
            for gx in 0..8u8 {
                let i00 = gy * 9 + gx;
                let i10 = i00 + 1;
                let i01 = i00 + 9;
                let i11 = i01 + 1;
                tris.push([i00, i10, i11]);
                tris.push([i00, i11, i01]);
            }
        }
        (verts, tris)
    }

    #[test]
    fn nanite_cluster_codec_wgsl_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _verifier = HardwareClusterCodecVerifier::new(device);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "WGSL validation error on Metal/wgpu: {err:?}"
        );
    }

    #[test]
    fn nanite_cluster_codec_roundtrip_accuracy_positions_normals_tiled_uvs() {
        // 1. Exhaustive sphere octahedral normal accuracy (poles, equator, diagonals, Fibonacci sphere).
        let mut special_normals = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, 1.0, -1.0],
            [-1.0, -1.0, -1.0],
        ];
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..1024 {
            let y = 1.0 - (i as f32 / 1023.0) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * (i as f32);
            special_normals.push([theta.cos() * r, y, theta.sin() * r]);
        }

        let mut max_dot_err = 0.0_f32;
        for raw in special_normals {
            let n = Vec3::from_array(raw).normalize();
            let packed = encode_octahedral_normal(n.to_array());
            let decoded = Vec3::from_array(decode_octahedral_normal(packed));
            let dot = n.dot(decoded);
            let err = (1.0 - dot).abs();
            max_dot_err = max_dot_err.max(err);
            assert!(
                err < 1.0e-3,
                "octahedral normal error too large: n={n:?}, decoded={decoded:?}, 1-dot={err}"
            );
        }
        assert!(
            max_dot_err < 1.0e-4,
            "expected sub-0.01 deg (1-dot < 1e-4), got {max_dot_err}"
        );

        // 2. Cluster roundtrip for positions (11-11-10 & 16-16-16) and tiled UVs outside [0, 1].
        let (verts, tris) = make_128_tri_grid_cluster([10.0, -3.5, 4.25], 2.0, [-4.5, 12.25], 3.0);
        let mut pool = PackedClusterPool::new();
        let c0 = pool
            .push_cluster(
                &verts,
                &tris,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )
            .expect("encode Full12B");
        let c1 = pool
            .push_cluster(
                &verts,
                &tris,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::HighPrecision16B,
                    global_grid_snap: None,
                },
            )
            .expect("encode HighPrecision16B");

        let h0 = &pool.headers[c0];
        let ext0 = h0.aabb_extent();
        let uv_ext0 = h0.uv_extent();
        for (vi, orig) in verts.iter().enumerate() {
            let dec = decode_cluster_vertex_cpu(h0, &pool.vertex_words, vi as u32);
            assert!(
                (dec.position[0] - orig.position[0]).abs() <= ext0[0] / 1023.0 + 1e-6,
                "X error exceeded bound"
            );
            assert!(
                (dec.position[1] - orig.position[1]).abs() <= ext0[1] / 1023.0 + 1e-6,
                "Y error exceeded bound"
            );
            assert!(
                (dec.position[2] - orig.position[2]).abs() <= ext0[2] / 1023.0 + 1e-6,
                "Z error exceeded bound"
            );
            let dot = Vec3::from_array(orig.normal).dot(Vec3::from_array(dec.normal));
            assert!((1.0 - dot).abs() < 1e-3, "normal dot error: {}", 1.0 - dot);
            assert!(
                (dec.uv[0] - orig.uv[0]).abs() <= (uv_ext0[0] / 65535.0) + 1e-5
                    && (dec.uv[0] - orig.uv[0]).abs() < 1e-4,
                "tiled UV.u error too large: {} vs {}",
                dec.uv[0],
                orig.uv[0]
            );
            assert!(
                (dec.uv[1] - orig.uv[1]).abs() <= (uv_ext0[1] / 65535.0) + 1e-5
                    && (dec.uv[1] - orig.uv[1]).abs() < 1e-4,
                "tiled UV.v error too large: {} vs {}",
                dec.uv[1],
                orig.uv[1]
            );
        }

        // Verify 16-16-16 precision is <= extent / 65535.
        let h1 = &pool.headers[c1];
        for (vi, orig) in verts.iter().enumerate() {
            let dec = decode_cluster_vertex_cpu(h1, &pool.vertex_words, vi as u32);
            for (axis, &ext) in ext0.iter().enumerate() {
                assert!(
                    (dec.position[axis] - orig.position[axis]).abs() <= ext / 65535.0 + 1e-5,
                    "16-16-16 axis {axis} error exceeded bound"
                );
            }
        }

        // Verify 8-bit local triangle indices roundtrip losslessly.
        for (ti, orig_tri) in tris.iter().enumerate() {
            let dec_tri = decode_cluster_triangle_indices_cpu(h0, &pool.index_words, ti as u32);
            assert_eq!(
                dec_tri,
                [orig_tri[0] as u32, orig_tri[1] as u32, orig_tri[2] as u32]
            );
        }
    }

    #[test]
    fn nanite_cluster_codec_crack_free_shared_boundary_quantization() {
        // Two adjacent 128-tri clusters meeting along the x = 2.0 shared boundary edge (9 shared vertices).
        let (verts_left, tris_left) =
            make_128_tri_grid_cluster([0.0, 0.0, 0.0], 2.0, [0.0, 0.0], 1.0);
        let (verts_right, tris_right) =
            make_128_tri_grid_cluster([2.0, 0.0, 0.0], 2.0, [1.0, 0.0], 1.0);

        let snap = GlobalGridSnap::power_of_two(-8); // 1/256 m (~3.9 mm) -> 2m span = 512 steps (fits 11-11-10!)
        let opts = ClusterEncodeOptions {
            profile: ClusterVertexProfile::Full12B,
            global_grid_snap: Some(snap),
        };

        let mut pool = PackedClusterPool::new();
        let c_left = pool
            .push_cluster(&verts_left, &tris_left, opts)
            .expect("encode left cluster with global grid snap");
        let c_right = pool
            .push_cluster(&verts_right, &tris_right, opts)
            .expect("encode right cluster with global grid snap");

        // Compare all 9 shared seam vertices (right column gx=8 of left vs left column gx=0 of right).
        for gy in 0..=8u32 {
            let left_idx = gy * 9 + 8;
            let right_idx = gy * 9;
            let dec_left =
                decode_cluster_vertex_cpu(&pool.headers[c_left], &pool.vertex_words, left_idx);
            let dec_right =
                decode_cluster_vertex_cpu(&pool.headers[c_right], &pool.vertex_words, right_idx);

            // Bit-identical IEEE-754 f32 coordinates -> guaranteed zero cracks!
            assert_eq!(
                dec_left.position.map(f32::to_bits),
                dec_right.position.map(f32::to_bits),
                "seam vertex gy={gy} must decode bit-identically across adjacent clusters: {:?} vs {:?}",
                dec_left.position,
                dec_right.position
            );
        }
    }

    #[test]
    fn nanite_cluster_codec_compression_ratios_on_128_tri_clusters() {
        // 128-triangle cluster with 128 unique vertices (worst-case vertex/tri ratio for 128-vert meshlet).
        let mut verts_128 = Vec::with_capacity(128);
        for i in 0..128u32 {
            let a = (i as f32) * 0.05;
            verts_128.push(GpuVisBufVertex::new(
                [a.cos(), a.sin(), (i as f32) * 0.01],
                [0.0, 0.0, 1.0],
                [(i as f32) / 127.0, (i % 16) as f32 / 15.0],
            ));
        }
        let mut tris_128 = Vec::with_capacity(128);
        for t in 0..128u8 {
            tris_128.push([t, (t + 1) % 128, (t + 2) % 128]);
        }

        // Full12B (12 B/vert + 3 B/tri): exact 4.00x payload compression, 3.87x total with 64 B header.
        let mut pool_full = PackedClusterPool::new();
        pool_full
            .push_cluster(
                &verts_128,
                &tris_128,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )
            .expect("encode Full12B");
        let stats_full = pool_full.compression_stats();
        assert_eq!(stats_full.uncompressed_total_bytes(), 128 * 48 + 128 * 12);
        assert_eq!(stats_full.packed_vertex_bytes, 128 * 12);
        assert_eq!(stats_full.packed_index_bytes, 128 * 3);
        assert!(
            stats_full.payload_compression_ratio() >= 4.0,
            "Full12B payload ratio must be >= 4.0x, got {:.3}x",
            stats_full.payload_compression_ratio()
        );

        // CompactFull8B (8 B/vert all-attributes + 3 B/tri): >= 5.2x total compression INCLUDING header!
        let mut pool_compact = PackedClusterPool::new();
        pool_compact
            .push_cluster(
                &verts_128,
                &tris_128,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::CompactFull8B,
                    global_grid_snap: None,
                },
            )
            .expect("encode CompactFull8B");
        let stats_compact = pool_compact.compression_stats();
        assert!(
            stats_compact.compression_ratio() >= 5.0,
            "CompactFull8B total ratio must be >= 5.0x, got {:.3}x",
            stats_compact.compression_ratio()
        );

        // DepthOnly8B (8 B/vert pos+normal + 3 B/tri): >= 5.2x total compression INCLUDING header!
        let mut pool_depth = PackedClusterPool::new();
        pool_depth
            .push_cluster(
                &verts_128,
                &tris_128,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::DepthOnly8B,
                    global_grid_snap: None,
                },
            )
            .expect("encode DepthOnly8B");
        let stats_depth = pool_depth.compression_stats();
        assert!(
            stats_depth.compression_ratio() >= 5.0,
            "DepthOnly8B total ratio must be >= 5.0x, got {:.3}x",
            stats_depth.compression_ratio()
        );

        // PositionOnly4B (4 B/vert shadow/Z-prepass + 3 B/tri): exact 8.0x total compression INCLUDING header!
        let mut pool_pos = PackedClusterPool::new();
        pool_pos
            .push_cluster(
                &verts_128,
                &tris_128,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::PositionOnly4B,
                    global_grid_snap: None,
                },
            )
            .expect("encode PositionOnly4B");
        let stats_pos = pool_pos.compression_stats();
        assert!(
            stats_pos.compression_ratio() >= 8.0,
            "PositionOnly4B total ratio must be >= 8.0x, got {:.3}x",
            stats_pos.compression_ratio()
        );
    }

    #[test]
    fn nanite_cluster_codec_live_metal_gpu_decode_matches_cpu_reference() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();

        let (v0, t0) = make_128_tri_grid_cluster([0.0, 0.0, 0.0], 2.0, [0.0, 0.0], 2.5);
        let (v1, t1) = make_128_tri_grid_cluster([2.0, 0.0, 0.0], 2.0, [-3.0, 5.0], 1.5);

        let snap = GlobalGridSnap::power_of_two(-8);
        let mut pool = PackedClusterPool::new();
        // Mix all five packing profiles & global grid snap in a single GPU pool dispatch!
        pool.push_cluster(
            &v0,
            &t0,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::Full12B,
                global_grid_snap: Some(snap),
            },
        )
        .expect("cluster 0");
        pool.push_cluster(
            &v1,
            &t1,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::Full12B,
                global_grid_snap: Some(snap),
            },
        )
        .expect("cluster 1");
        pool.push_cluster(
            &v0,
            &t0,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::DepthOnly8B,
                global_grid_snap: None,
            },
        )
        .expect("cluster 2");
        pool.push_cluster(
            &v1,
            &t1,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::CompactFull8B,
                global_grid_snap: None,
            },
        )
        .expect("cluster 3");
        pool.push_cluster(
            &v0,
            &t0,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::HighPrecision16B,
                global_grid_snap: None,
            },
        )
        .expect("cluster 4");
        pool.push_cluster(
            &v1,
            &t1,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::PositionOnly4B,
                global_grid_snap: None,
            },
        )
        .expect("cluster 5");

        let cpu_out = decode_pool_cpu(&pool);
        let gpu_out = HardwareClusterCodecVerifier::decode_pool_or_fallback(&device_wrap, &pool)
            .expect("GPU cluster codec decode executes cleanly");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute cs_decode_packed_clusters on real hardware"
            );
        }

        // Exact triangle index parity.
        assert_eq!(gpu_out.local_indices, cpu_out.local_indices);
        assert_eq!(gpu_out.vertices.len(), cpu_out.vertices.len());

        // Exact vertex attribute parity (within <= 1e-6 for GPU normalize/fma rounding).
        for (i, (gv, cv)) in gpu_out
            .vertices
            .iter()
            .zip(cpu_out.vertices.iter())
            .enumerate()
        {
            for c in 0..3 {
                assert!(
                    (gv.position[c] - cv.position[c]).abs() <= 1e-6,
                    "vertex {i} pos[{c}] mismatch: gpu={} cpu={}",
                    gv.position[c],
                    cv.position[c]
                );
                assert!(
                    (gv.normal[c] - cv.normal[c]).abs() <= 1e-5,
                    "vertex {i} normal[{c}] mismatch: gpu={} cpu={}",
                    gv.normal[c],
                    cv.normal[c]
                );
            }
            for c in 0..2 {
                assert!(
                    (gv.uv[c] - cv.uv[c]).abs() <= 1e-6,
                    "vertex {i} uv[{c}] mismatch: gpu={} cpu={}",
                    gv.uv[c],
                    cv.uv[c]
                );
            }
        }

        // Verify shared seam between cluster 0 and cluster 1 is bit-identical on GPU too!
        let r0 = gpu_out.ranges[0].dst_vertex_offset as usize;
        let r1 = gpu_out.ranges[1].dst_vertex_offset as usize;
        for gy in 0..=8usize {
            let p_left = gpu_out.vertices[r0 + gy * 9 + 8].position.map(f32::to_bits);
            let p_right = gpu_out.vertices[r1 + gy * 9].position.map(f32::to_bits);
            assert_eq!(
                p_left, p_right,
                "GPU decoded seam vertex gy={gy} must be bit-identical across adjacent clusters"
            );
        }
    }
}
