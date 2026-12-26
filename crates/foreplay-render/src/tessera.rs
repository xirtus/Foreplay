// SPDX-License-Identifier: MPL-2.0
//! **Tessera** — Unified Virtual Geometry, DGF-128 Block Codec, WorkGraph Stage &
//! Nested-Dielectric Visibility Resolve (`MPL-2.0`, zero `unsafe`, zero `todo!()`).
//!
//! Consolidates Foreplay's virtualized geometry subsystems into one coherent engine:
//! 1. **DGF-128 Block Codec ([`DgfBlock128`], [`DgfBlockPool`], [`DGF128_VISBUF_DECODE_WGSL`]):**
//!    - Inspired by MIT `AMD DGF-SDK` + [`crate::nanite_cluster_codec`].
//!    - Exact `128 B` (`align(16)`) block packing up to `64` delta-encoded quantized vertices
//!      (`11-11-10` global-grid snapped or tighter bit-widths) + up to `64` triangle strip
//!      indices at **`<= 3.5 B/tri`** with **`0 B` uncompressed vertex buffers in VRAM**.
//!    - Portable WGSL compute decoder (`cs_dgf128_visbuf_raster`) feeding `cs_compressed_sw_raster`-
//!      compatible 32-bit reverse-Z visibility buffers, validated with `wgpu::naga`.
//! 2. **Nested Dielectric IOR Priority Stack ([`NestedDielectricStack`], [`TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL`]):**
//!    - 8-deep IOR priority queue inside tile resolve for glass, water, ice, and nested liquids
//!      where UE5 Nanite's opaque-only visibility buffer fails.
//! 3. **Consolidated WorkGraph Stage ([`TesseraWorkGraphStage`]) & Migrated `VeloCluster`:**
//!    - Integrates [`VeloClusterEngine`], [`GpuFoliageCuller`], [`HardwareGpuGrassSystem`],
//!      [`ClusterDagBuilder`] / [`NaniteClusterCullerGpu`], and `Arbor` botanical WorkGraph
//!      synthesis (`SoftwareOmm64`, `CanopyGaussianSplat48`, `LightFieldKanTableGpu`,
//!      `TrCtsaManager`, `TetCageRestBind`).
//! 4. **Unified Orchestrator ([`TesseraClusterPipeline`]):**
//!    - Wires [`PackedClusterPool`], [`ResidentClusterPool`] (2-pass Hi-Z + O(1) LRU),
//!      [`VsmDirtyShadowClusterCuller`], [`GpuSparseSdfTree`], [`GpuMegaLight`],
//!      [`NaniteHardwareCapabilities`] / [`GpuClusterBonePalette`], and [`NestedDielectricStack`].

use std::collections::HashMap;
use std::mem::{align_of, size_of};
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

use crate::arbor_nanite_gpu::{
    CanopyGaussianSplat48, LightFieldKanTableGpu, SoftwareOmm64, SpeciesParamPool, TetCageDeformed,
    TetCageRestBind, TrCtsaManager, transform_ray_to_tet_rest,
};
use crate::gpu_foliage_cull::{
    FoliageCullResult, GpuCullUniforms, GpuFoliageInstance, cull_foliage_cpu,
};
use crate::gpu_grass_compute::{GpuGrassUniforms, GrassCpuResult, generate_and_cull_grass_cpu};
use crate::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use crate::meshlet::{GpuDrawIndexedIndirect, MAX_MESHLET_VERTICES};
use crate::nanite_breakthroughs::GpuMegaLight;
use crate::nanite_cluster_codec::{
    ClusterCodecError, ClusterEncodeOptions, ClusterVertexProfile, PackedClusterPool,
};
use crate::nanite_cluster_gpu::{
    ClusterDagBuilder, ClusteredMesh, GpuClusterBounds, GpuClusterDrawDesc, GpuClusterInstance,
};
use crate::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, GpuCityLight, GpuCompressedClusterWorkItem,
};
use crate::nanite_skinned_fastpath::{
    GpuClusterBonePalette, GpuSkinnedVertexBind, NaniteHardwareCapabilities,
    skin_nanite_clusters_cpu,
};
use crate::nanite_virtual_stream::{
    GpuVirtualCluster, NaniteHiZPyramid, NaniteStreamUniforms, NaniteTwoPassResult,
    PageStreamReceipt, ResidentClusterPool, VramPoolBudget, cull_nanite_two_pass_cpu,
};
use crate::nanite_vsm_sparse_sdf::{
    GpuSparseSdfTree, GpuVsmDirtyCullUniforms, VsmDirtyCullOutput, cull_vsm_dirty_clusters_cpu,
};
use crate::pipeline::Frustum;
use crate::vram_lean::{
    QUANTIZED_VERTEX_BYTES, QuantizedMeshletVertex, STANDARD_VERTEX_BYTES,
    bandwidth_savings_vs_standard_48b,
};
use crate::wgpu_backend::HardwareCapabilities;

mod causal_pages;
pub use causal_pages::{
    CausalActorPageRequest, CausalFineGripBound, CausalFootprintPlan, CausalGripCertificate,
    CausalGripDecision, CausalGripQuery, CausalPageError, CausalResponsePageKey,
    CausalResponseScope, CausalSweptFootprint, DgfCausalPageFault, build_causal_grip_certificate,
    causal_dgf_fault_page_id, invalidate_dgf_block_page, plan_causal_grip_footprint,
};

// ============================================================================
// 1. DGF-128 Block Codec (Exact 128 B, <= 3.5 B/tri, 0 B Uncompressed VRAM)
// ============================================================================

/// Maximum vertices packed into a single [`DgfBlock128`].
pub const DGF128_MAX_VERTS: usize = 64;

/// Maximum triangles packed into a single [`DgfBlock128`].
pub const DGF128_MAX_TRIS: usize = 64;

/// Payload word count (`28 * 4 = 112 B` + `16 B` header = `128 B` exact).
pub const DGF128_PAYLOAD_WORDS: usize = 28;

/// Payload bit capacity (`28 * 32 = 896 bits`).
pub const DGF128_PAYLOAD_BITS: usize = DGF128_PAYLOAD_WORDS * 32;

/// Default power-of-two global grid exponent (`2^-10 m ~= 0.976 mm`).
pub const DGF128_DEFAULT_GRID_EXP: i8 = -10;

/// Maximum IEEE-754 `f32` exact integer grid range (`2^24`).
const DGF128_MAX_EXACT_GRID_INT: i64 = 1 << 24;

/// 128-byte DGF-inspired dense geometry block (`#[repr(C, align(16))]`).
///
/// Layout:
/// - `anchor_grid: [i32; 3]` (`12 B`): global integer grid origin `(gx0, gy0, gz0)` so shared
///   boundary vertices across adjacent blocks snap and decode to bit-identical `f32` positions.
/// - `meta_word: u32` (`4 B`):
///   - `bits[0..6]`: `vert_count - 1` (`0..=63` -> `1..=64` vertices)
///   - `bits[6..12]`: `tri_count - 1` (`0..=63` -> `1..=64` triangles)
///   - `bits[12..16]`: `bx - 1` (`0..=10` -> `1..=11` bits per X delta)
///   - `bits[16..20]`: `by - 1` (`0..=10` -> `1..=11` bits per Y delta)
///   - `bits[20..24]`: `bz - 1` (`0..=9` -> `1..=10` bits per Z delta, `<= 11-11-10`)
///   - `bits[24..32]`: `quant_exp_biased` (`exp + 128`, default `-10 + 128 = 118`)
/// - `payload: [u32; 28]` (`112 B`): tightly packed `vert_count * (bx + by + bz)` delta-position
///   bits followed immediately by strip-encoded triangle topology bits.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct DgfBlock128 {
    pub anchor_grid: [i32; 3],
    pub meta_word: u32,
    pub payload: [u32; DGF128_PAYLOAD_WORDS],
}

const _: () = assert!(size_of::<DgfBlock128>() == 128);
const _: () = assert!(align_of::<DgfBlock128>() == 16);

impl Default for DgfBlock128 {
    fn default() -> Self {
        Self {
            anchor_grid: [0; 3],
            meta_word: 0,
            payload: [0; DGF128_PAYLOAD_WORDS],
        }
    }
}

/// Decoded geometry unpacked from a single [`DgfBlock128`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedDgfBlock {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u8; 3]>,
}

/// Contiguous GPU-ready pool of [`DgfBlock128`] geometry blocks (`0 B` uncompressed vertex buffers).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DgfBlockPool {
    pub blocks: Vec<DgfBlock128>,
    pub total_vertices: usize,
    pub total_triangles: usize,
}

impl DgfBlockPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode an arbitrary indexed meshlet into one or more `128 B` [`DgfBlock128`] blocks,
    /// splitting cleanly whenever a chunk exceeds `64` vertices, `64` triangles, or `896` payload bits.
    pub fn push_meshlet(
        &mut self,
        positions: &[[f32; 3]],
        triangles: &[[u32; 3]],
        grid_exponent: i8,
    ) -> Result<std::ops::Range<usize>, ClusterCodecError> {
        if triangles.is_empty() {
            return Err(ClusterCodecError::InvalidInput(
                "DgfBlockPool::push_meshlet requires at least one triangle".into(),
            ));
        }
        let start_block = self.blocks.len();
        let mut cursor = 0usize;

        while cursor < triangles.len() {
            // Binary/greedy shrink from up to 64 triangles down to what fits inside 128 B.
            let mut try_len = (triangles.len() - cursor).min(DGF128_MAX_TRIS);
            let mut packed_block: Option<(DgfBlock128, usize, usize)> = None;

            while try_len >= 1 {
                let slice = &triangles[cursor..cursor + try_len];
                if let Ok((block, v_cnt)) = DgfBlock128::try_encode(positions, slice, grid_exponent)
                {
                    packed_block = Some((block, v_cnt, try_len));
                    break;
                }
                if try_len == 1 {
                    break;
                }
                try_len = (try_len * 3 / 4).max(1).min(try_len - 1);
            }

            let (block, v_cnt, t_cnt) = packed_block.ok_or_else(|| {
                ClusterCodecError::GridOverflow(
                    "single triangle span exceeds DgfBlock128 11-11-10 payload capacity".into(),
                )
            })?;
            self.blocks.push(block);
            self.total_vertices += v_cnt;
            self.total_triangles += t_cnt;
            cursor += t_cnt;
        }

        Ok(start_block..self.blocks.len())
    }

    /// Encode a meshlet with the coarsest grid needed to respect a bytes-per-triangle budget.
    ///
    /// `finest_grid_exponent` is the maximum position precision (for example `-10` =
    /// 2^-10 m grid). If the exact-exponent split exceeds `max_bytes_per_triangle`, the
    /// method retries with exponents `finest+1 ..= finest+6`, accepting the first packing
    /// under budget. Each block stores the exponent actually used, so decoding stays exact
    /// for that block's chosen grid. On rejection every tentative block is rolled back and
    /// the pool is unchanged.
    ///
    /// This is the automatic exponent fallback required by the Tessera codec contract;
    /// [`Self::push_meshlet`] remains the explicit fixed-exponent path.
    pub fn push_meshlet_adaptive(
        &mut self,
        positions: &[[f32; 3]],
        triangles: &[[u32; 3]],
        finest_grid_exponent: i8,
        max_bytes_per_triangle: f64,
    ) -> Result<(std::ops::Range<usize>, i8), ClusterCodecError> {
        if triangles.is_empty() {
            return Err(ClusterCodecError::InvalidInput(
                "DgfBlockPool::push_meshlet_adaptive requires at least one triangle".into(),
            ));
        }
        if !(max_bytes_per_triangle.is_finite() && max_bytes_per_triangle > 0.0) {
            return Err(ClusterCodecError::InvalidInput(
                "max_bytes_per_triangle must be finite and positive".into(),
            ));
        }
        let saved_blocks = self.blocks.len();
        let saved_vertices = self.total_vertices;
        let saved_triangles = self.total_triangles;
        let mut last_error = None;
        for delta in 0..=6_i16 {
            let exponent = finest_grid_exponent.saturating_add(delta as i8);
            match self.push_meshlet(positions, triangles, exponent) {
                Ok(range) => {
                    let local_bpt =
                        (range.len() * size_of::<DgfBlock128>()) as f64 / triangles.len() as f64;
                    if local_bpt <= max_bytes_per_triangle + 1e-9 {
                        return Ok((range, exponent));
                    }
                }
                Err(error) => last_error = Some(error),
            }
            self.blocks.truncate(saved_blocks);
            self.total_vertices = saved_vertices;
            self.total_triangles = saved_triangles;
            if exponent == i8::MAX {
                break;
            }
        }
        let detail = last_error
            .map(|error| format!("; last error: {error}"))
            .unwrap_or_default();
        Err(ClusterCodecError::InvalidInput(format!(
            "no grid exponent in {}..={} met {:.3} B/tri{detail}",
            finest_grid_exponent,
            finest_grid_exponent.saturating_add(6),
            max_bytes_per_triangle
        )))
    }

    /// Total packed VRAM footprint in bytes (`blocks.len() * 128`).
    #[inline]
    #[must_use]
    pub const fn packed_bytes(&self) -> usize {
        self.blocks.len() * size_of::<DgfBlock128>()
    }

    /// Average compressed bytes per triangle across all blocks in the pool.
    #[inline]
    #[must_use]
    pub fn bytes_per_triangle(&self) -> f64 {
        if self.total_triangles == 0 {
            0.0
        } else {
            (self.packed_bytes() as f64) / (self.total_triangles as f64)
        }
    }

    /// Uncompressed vertex buffer bytes allocated in VRAM (`0 B` by construction).
    #[inline]
    #[must_use]
    pub const fn uncompressed_vertex_buffer_bytes(&self) -> usize {
        0
    }
}

struct BitWriter<'a> {
    words: &'a mut [u32; DGF128_PAYLOAD_WORDS],
    bit_pos: usize,
}

impl<'a> BitWriter<'a> {
    fn new(words: &'a mut [u32; DGF128_PAYLOAD_WORDS]) -> Self {
        *words = [0; DGF128_PAYLOAD_WORDS];
        Self { words, bit_pos: 0 }
    }

    fn write(&mut self, value: u32, bit_count: usize) -> bool {
        if bit_count == 0 {
            return true;
        }
        if self.bit_pos + bit_count > DGF128_PAYLOAD_BITS {
            return false;
        }
        let mask = if bit_count >= 32 {
            u32::MAX
        } else {
            (1u32 << bit_count) - 1
        };
        let v = value & mask;
        let word_idx = self.bit_pos >> 5;
        let bit_off = self.bit_pos & 31;
        self.words[word_idx] |= v << bit_off;
        if bit_off + bit_count > 32 {
            self.words[word_idx + 1] |= v >> (32 - bit_off);
        }
        self.bit_pos += bit_count;
        true
    }
}

#[inline]
fn read_payload_bits(words: &[u32; DGF128_PAYLOAD_WORDS], bit_pos: usize, bit_count: usize) -> u32 {
    if bit_count == 0 || bit_pos + bit_count > DGF128_PAYLOAD_BITS {
        return 0;
    }
    let word_idx = bit_pos >> 5;
    let bit_off = bit_pos & 31;
    let mut raw = words[word_idx] >> bit_off;
    if bit_off + bit_count > 32 {
        raw |= words[word_idx + 1] << (32 - bit_off);
    }
    let mask = if bit_count >= 32 {
        u32::MAX
    } else {
        (1u32 << bit_count) - 1
    };
    raw & mask
}

impl DgfBlock128 {
    /// Pack up to `64` delta-encoded quantized vertices and `64` strip-encoded triangles into 128 B.
    pub fn try_encode(
        global_positions: &[[f32; 3]],
        global_triangles: &[[u32; 3]],
        grid_exponent: i8,
    ) -> Result<(Self, usize), ClusterCodecError> {
        if global_triangles.is_empty() || global_triangles.len() > DGF128_MAX_TRIS {
            return Err(ClusterCodecError::InvalidInput(format!(
                "DgfBlock128 triangle count {} must be in 1..={DGF128_MAX_TRIS}",
                global_triangles.len()
            )));
        }

        // Reorder referenced vertices in first-visit strip order so triangle 0 is (0, 1, 2)
        // and sequential new vertices cost 0 index bits in strip continuation modes.
        let mut remap: HashMap<u32, u8> = HashMap::new();
        let mut local_pos: Vec<[f32; 3]> = Vec::new();
        let mut local_tris: Vec<[u8; 3]> = Vec::with_capacity(global_triangles.len());

        for tri in global_triangles {
            let mut ltri = [0u8; 3];
            for (k, &gi) in tri.iter().enumerate() {
                if let Some(&li) = remap.get(&gi) {
                    ltri[k] = li;
                } else {
                    let g_usize = gi as usize;
                    if g_usize >= global_positions.len() {
                        return Err(ClusterCodecError::InvalidInput(format!(
                            "vertex index {gi} out of range {}",
                            global_positions.len()
                        )));
                    }
                    if local_pos.len() >= DGF128_MAX_VERTS {
                        return Err(ClusterCodecError::InvalidInput(format!(
                            "DgfBlock128 vertex count exceeds {DGF128_MAX_VERTS}"
                        )));
                    }
                    let li = local_pos.len() as u8;
                    remap.insert(gi, li);
                    local_pos.push(global_positions[g_usize]);
                    ltri[k] = li;
                }
            }
            local_tris.push(ltri);
        }

        let step = 2.0_f32.powi(i32::from(grid_exponent));
        let inv_step = 1.0 / step;
        let mut g_min = [i64::MAX; 3];
        let mut g_max = [i64::MIN; 3];
        let mut q_coords = Vec::with_capacity(local_pos.len());

        for p in &local_pos {
            let gx = (p[0] * inv_step).round() as i64;
            let gy = (p[1] * inv_step).round() as i64;
            let gz = (p[2] * inv_step).round() as i64;
            if gx.abs() >= DGF128_MAX_EXACT_GRID_INT
                || gy.abs() >= DGF128_MAX_EXACT_GRID_INT
                || gz.abs() >= DGF128_MAX_EXACT_GRID_INT
            {
                return Err(ClusterCodecError::GridOverflow(
                    "grid coordinate exceeds exact f32 integer range".into(),
                ));
            }
            g_min[0] = g_min[0].min(gx);
            g_min[1] = g_min[1].min(gy);
            g_min[2] = g_min[2].min(gz);
            g_max[0] = g_max[0].max(gx);
            g_max[1] = g_max[1].max(gy);
            g_max[2] = g_max[2].max(gz);
            q_coords.push([gx, gy, gz]);
        }

        let bits_needed = |span: i64, max_bits: u32| -> Result<u32, ClusterCodecError> {
            let u = span.max(0) as u64;
            let b = if u == 0 { 1 } else { 64 - u.leading_zeros() };
            if b > max_bits {
                return Err(ClusterCodecError::GridOverflow(format!(
                    "delta span {u} requires {b} bits, exceeding 11-11-10 limit {max_bits}"
                )));
            }
            Ok(b.max(1))
        };

        let bx = bits_needed(g_max[0] - g_min[0], 11)?;
        let by = bits_needed(g_max[1] - g_min[1], 11)?;
        let bz = bits_needed(g_max[2] - g_min[2], 10)?;

        let mut payload = [0u32; DGF128_PAYLOAD_WORDS];
        let mut bw = BitWriter::new(&mut payload);

        // 1. Write delta-encoded quantized vertices relative to `anchor_grid = g_min`.
        for g in &q_coords {
            let dx = (g[0] - g_min[0]) as u32;
            let dy = (g[1] - g_min[1]) as u32;
            let dz = (g[2] - g_min[2]) as u32;
            if !bw.write(dx, bx as usize)
                || !bw.write(dy, by as usize)
                || !bw.write(dz, bz as usize)
            {
                return Err(ClusterCodecError::GridOverflow(
                    "vertex payload overflowed DgfBlock128".into(),
                ));
            }
        }

        // 2. Write strip-encoded triangle topology.
        // Triangle 0 is (0, 1, 2) if vertices were introduced in order (always true when
        // tri0 has 3 distinct indices), otherwise encode explicit restart.
        let mut next_v: u8 = if local_tris[0] == [0, 1, 2] {
            if !bw.write(0, 1) {
                return Err(ClusterCodecError::GridOverflow("strip overflow".into()));
            }
            3
        } else {
            if !bw.write(1, 1)
                || !bw.write(u32::from(local_tris[0][0]), 6)
                || !bw.write(u32::from(local_tris[0][1]), 6)
                || !bw.write(u32::from(local_tris[0][2]), 6)
            {
                return Err(ClusterCodecError::GridOverflow("strip overflow".into()));
            }
            (local_tris[0][0].max(local_tris[0][1]).max(local_tris[0][2]) + 1)
                .min(local_pos.len() as u8)
        };

        let mut prev = local_tris[0];
        for &tri in local_tris.iter().skip(1) {
            // Compact 4-edge + is_new strip encoding:
            // - edge 0b00: (prev[1], prev[2])
            // - edge 0b01: (prev[0], prev[2])
            // - edge 0b10: (prev[2], prev[1])
            // - edge 0b11 + sub 0: (prev[2], prev[0])
            // - edge 0b11 + sub 1: full restart (a6, b6, c6)
            // After selecting a shared edge, `1 bit` indicates `is_new` (1 => `next_v++`,
            // 0 => explicit `6-bit` vertex index).
            let write_edge_tri =
                |bw: &mut BitWriter<'_>, edge: u32, v2: u8, next_v: &mut u8| -> bool {
                    let ok_edge = if edge < 3 {
                        bw.write(edge, 2)
                    } else {
                        bw.write(0b11, 2) && bw.write(0, 1)
                    };
                    if !ok_edge {
                        return false;
                    }
                    if v2 == *next_v {
                        *next_v = next_v.saturating_add(1);
                        bw.write(1, 1)
                    } else {
                        bw.write(0, 1) && bw.write(u32::from(v2), 6)
                    }
                };

            let ok = if tri[0] == prev[1] && tri[1] == prev[2] {
                write_edge_tri(&mut bw, 0, tri[2], &mut next_v)
            } else if tri[0] == prev[0] && tri[1] == prev[2] {
                write_edge_tri(&mut bw, 1, tri[2], &mut next_v)
            } else if tri[0] == prev[2] && tri[1] == prev[1] {
                write_edge_tri(&mut bw, 2, tri[2], &mut next_v)
            } else if tri[0] == prev[2] && tri[1] == prev[0] {
                write_edge_tri(&mut bw, 3, tri[2], &mut next_v)
            } else {
                let hi = tri[0].max(tri[1]).max(tri[2]).saturating_add(1);
                if hi > next_v {
                    next_v = hi.min(local_pos.len() as u8);
                }
                bw.write(0b11, 2)
                    && bw.write(1, 1)
                    && bw.write(u32::from(tri[0]), 6)
                    && bw.write(u32::from(tri[1]), 6)
                    && bw.write(u32::from(tri[2]), 6)
            };
            if !ok {
                return Err(ClusterCodecError::GridOverflow(
                    "strip topology overflowed DgfBlock128 896-bit payload".into(),
                ));
            }
            prev = tri;
        }

        let exp_biased = ((i32::from(grid_exponent) + 128).clamp(0, 255)) as u32;
        let meta_word = ((local_pos.len() as u32 - 1) & 0x3F)
            | (((local_tris.len() as u32 - 1) & 0x3F) << 6)
            | (((bx - 1) & 0xF) << 12)
            | (((by - 1) & 0xF) << 16)
            | (((bz - 1) & 0xF) << 20)
            | ((exp_biased & 0xFF) << 24);

        Ok((
            Self {
                anchor_grid: [g_min[0] as i32, g_min[1] as i32, g_min[2] as i32],
                meta_word,
                payload,
            },
            local_pos.len(),
        ))
    }

    /// Number of vertices stored in this block (`1..=64`).
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        ((self.meta_word & 0x3F) + 1) as usize
    }

    /// Number of triangles stored in this block (`1..=64`).
    #[inline]
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        (((self.meta_word >> 6) & 0x3F) + 1) as usize
    }

    /// Delta bit-widths `(bx, by, bz)` for X, Y, Z quantized coordinates (`<= 11, 11, 10`).
    #[inline]
    #[must_use]
    pub const fn delta_bit_widths(&self) -> (usize, usize, usize) {
        (
            (((self.meta_word >> 12) & 0xF) + 1) as usize,
            (((self.meta_word >> 16) & 0xF) + 1) as usize,
            (((self.meta_word >> 20) & 0xF) + 1) as usize,
        )
    }

    /// Global grid step size in meters (`2^exp`).
    #[inline]
    #[must_use]
    pub fn grid_step_m(&self) -> f32 {
        let exp = ((self.meta_word >> 24) & 0xFF) as i32 - 128;
        2.0_f32.powi(exp)
    }

    /// Exact compressed bytes per triangle inside this 128 B block.
    #[inline]
    #[must_use]
    pub fn bytes_per_triangle(&self) -> f64 {
        128.0 / (self.triangle_count().max(1) as f64)
    }

    /// Decode all quantized positions and strip triangle indices on CPU (bit-exact with WGSL).
    #[must_use]
    pub fn decode_cpu(&self) -> DecodedDgfBlock {
        let v_cnt = self.vertex_count();
        let t_cnt = self.triangle_count();
        let (bx, by, bz) = self.delta_bit_widths();
        let step = self.grid_step_m();

        let mut bit_pos = 0usize;
        let mut positions = Vec::with_capacity(v_cnt);
        for _ in 0..v_cnt {
            let dx = read_payload_bits(&self.payload, bit_pos, bx) as i32;
            bit_pos += bx;
            let dy = read_payload_bits(&self.payload, bit_pos, by) as i32;
            bit_pos += by;
            let dz = read_payload_bits(&self.payload, bit_pos, bz) as i32;
            bit_pos += bz;
            positions.push([
                ((self.anchor_grid[0] + dx) as f32) * step,
                ((self.anchor_grid[1] + dy) as f32) * step,
                ((self.anchor_grid[2] + dz) as f32) * step,
            ]);
        }

        let mut triangles = Vec::with_capacity(t_cnt);
        let tri0_explicit = read_payload_bits(&self.payload, bit_pos, 1);
        bit_pos += 1;
        let (tri0, mut next_v) = if tri0_explicit == 0 {
            ([0u8, 1u8, 2u8], 3u8)
        } else {
            let a = read_payload_bits(&self.payload, bit_pos, 6) as u8;
            bit_pos += 6;
            let b = read_payload_bits(&self.payload, bit_pos, 6) as u8;
            bit_pos += 6;
            let c = read_payload_bits(&self.payload, bit_pos, 6) as u8;
            bit_pos += 6;
            ([a, b, c], a.max(b).max(c).saturating_add(1))
        };
        triangles.push(tri0);

        let mut prev = tri0;
        for _ in 1..t_cnt {
            let mode = read_payload_bits(&self.payload, bit_pos, 2);
            bit_pos += 2;
            let tri = if mode < 3 {
                let is_new = read_payload_bits(&self.payload, bit_pos, 1);
                bit_pos += 1;
                let c = if is_new != 0 {
                    let v = next_v;
                    next_v = next_v.saturating_add(1);
                    v
                } else {
                    let v = read_payload_bits(&self.payload, bit_pos, 6) as u8;
                    bit_pos += 6;
                    v
                };
                match mode {
                    0 => [prev[1], prev[2], c],
                    1 => [prev[0], prev[2], c],
                    _ => [prev[2], prev[1], c],
                }
            } else {
                let restart = read_payload_bits(&self.payload, bit_pos, 1);
                bit_pos += 1;
                if restart == 0 {
                    let is_new = read_payload_bits(&self.payload, bit_pos, 1);
                    bit_pos += 1;
                    let c = if is_new != 0 {
                        let v = next_v;
                        next_v = next_v.saturating_add(1);
                        v
                    } else {
                        let v = read_payload_bits(&self.payload, bit_pos, 6) as u8;
                        bit_pos += 6;
                        v
                    };
                    [prev[2], prev[0], c]
                } else {
                    let a = read_payload_bits(&self.payload, bit_pos, 6) as u8;
                    bit_pos += 6;
                    let b = read_payload_bits(&self.payload, bit_pos, 6) as u8;
                    bit_pos += 6;
                    let c = read_payload_bits(&self.payload, bit_pos, 6) as u8;
                    bit_pos += 6;
                    let hi = a.max(b).max(c).saturating_add(1);
                    if hi > next_v {
                        next_v = hi;
                    }
                    [a, b, c]
                }
            };
            triangles.push(tri);
            prev = tri;
        }

        DecodedDgfBlock {
            positions,
            triangles,
        }
    }
}

/// WGSL compute decoder + zero-uncompressed-VRAM reverse-Z visibility-buffer SW rasterizer
/// for [`DgfBlock128`] (`cs_dgf128_visbuf_raster`), validated with `wgpu::naga`.
///
/// Each `@workgroup_size(64, 1, 1)` workgroup stages one `128 B` `DgfBlock128` into
/// `var<workgroup> wg_block`, unpacks up to `64` delta-encoded global-grid vertices in parallel,
/// decodes the strip topology into `wg_tris`, and rasterizes surviving triangles via `atomicMax`
/// reverse-Z directly into the visibility buffer without allocating any uncompressed vertex buffer.
pub const DGF128_VISBUF_DECODE_WGSL: &str = r#"
struct DgfBlock128Gpu {
    anchor_grid: vec3<i32>,
    meta_word: u32,
    payload: array<u32, 28>,
};

struct DgfRasterUniforms {
    view_proj: mat4x4<f32>,
    viewport_params: vec4<f32>, // x: width, y: height, z: block_count, w: instance_id
};

@group(0) @binding(0) var<uniform> u_dgf: DgfRasterUniforms;
@group(0) @binding(1) var<storage, read> dgf_blocks: array<DgfBlock128Gpu>;
@group(0) @binding(2) var<storage, read_write> vis_depth: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> vis_payload: array<atomic<u32>>;

var<workgroup> wg_anchor: vec3<i32>;
var<workgroup> wg_meta: u32;
var<workgroup> wg_payload: array<u32, 28>;
var<workgroup> wg_verts: array<vec3<f32>, 64>;
var<workgroup> wg_tris: array<u32, 64>;

fn wg_read_bits(bit_pos: u32, bit_count: u32) -> u32 {
    if (bit_count == 0u || bit_pos + bit_count > 896u) {
        return 0u;
    }
    let word_idx = bit_pos >> 5u;
    let bit_off = bit_pos & 31u;
    var raw = wg_payload[word_idx] >> bit_off;
    if (bit_off + bit_count > 32u) {
        raw = raw | (wg_payload[word_idx + 1u] << (32u - bit_off));
    }
    let mask = select((1u << bit_count) - 1u, 0xFFFFFFFFu, bit_count >= 32u);
    return raw & mask;
}

@compute @workgroup_size(64, 1, 1)
fn cs_dgf128_visbuf_raster(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let block_id = wgid.x;
    if (block_id >= u32(u_dgf.viewport_params.z) || block_id >= arrayLength(&dgf_blocks)) {
        return;
    }

    if (tid == 0u) {
        wg_anchor = dgf_blocks[block_id].anchor_grid;
        wg_meta = dgf_blocks[block_id].meta_word;
    }
    if (tid < 28u) {
        wg_payload[tid] = dgf_blocks[block_id].payload[tid];
    }
    workgroupBarrier();

    let v_cnt = (wg_meta & 0x3Fu) + 1u;
    let t_cnt = ((wg_meta >> 6u) & 0x3Fu) + 1u;
    let bx = ((wg_meta >> 12u) & 0xFu) + 1u;
    let by = ((wg_meta >> 16u) & 0xFu) + 1u;
    let bz = ((wg_meta >> 20u) & 0xFu) + 1u;
    let exp_i = i32((wg_meta >> 24u) & 0xFFu) - 128;
    let step = exp2(f32(exp_i));
    let bits_per_vert = bx + by + bz;

    // Parallel per-vertex delta decode across the 64-thread workgroup.
    if (tid < v_cnt) {
        let base_bit = tid * bits_per_vert;
        let dx = i32(wg_read_bits(base_bit, bx));
        let dy = i32(wg_read_bits(base_bit + bx, by));
        let dz = i32(wg_read_bits(base_bit + bx + by, bz));
        wg_verts[tid] = vec3<f32>(
            f32(wg_anchor.x + dx) * step,
            f32(wg_anchor.y + dy) * step,
            f32(wg_anchor.z + dz) * step,
        );
    }

    // Decode strip indices for up to 64 triangles in SRAM.
    if (tid == 0u) {
        var bpos = v_cnt * bits_per_vert;
        let explicit0 = wg_read_bits(bpos, 1u);
        bpos = bpos + 1u;
        var a0 = 0u;
        var b0 = 1u;
        var c0 = 2u;
        var next_v = 3u;
        if (explicit0 != 0u) {
            a0 = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
            b0 = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
            c0 = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
            next_v = max(max(a0, b0), c0) + 1u;
        }
        wg_tris[0] = a0 | (b0 << 8u) | (c0 << 16u);
        var pa = a0;
        var pb = b0;
        var pc = c0;
        for (var ti = 1u; ti < t_cnt; ti = ti + 1u) {
            let mode = wg_read_bits(bpos, 2u);
            bpos = bpos + 2u;
            var na = 0u;
            var nb = 0u;
            var nc = 0u;
            if (mode < 3u) {
                let is_new = wg_read_bits(bpos, 1u);
                bpos = bpos + 1u;
                var c_idx = 0u;
                if (is_new != 0u) {
                    c_idx = next_v;
                    next_v = next_v + 1u;
                } else {
                    c_idx = wg_read_bits(bpos, 6u);
                    bpos = bpos + 6u;
                }
                if (mode == 0u) {
                    na = pb; nb = pc; nc = c_idx;
                } else if (mode == 1u) {
                    na = pa; nb = pc; nc = c_idx;
                } else {
                    na = pc; nb = pb; nc = c_idx;
                }
            } else {
                let restart = wg_read_bits(bpos, 1u);
                bpos = bpos + 1u;
                if (restart == 0u) {
                    let is_new = wg_read_bits(bpos, 1u);
                    bpos = bpos + 1u;
                    var c_idx = 0u;
                    if (is_new != 0u) {
                        c_idx = next_v;
                        next_v = next_v + 1u;
                    } else {
                        c_idx = wg_read_bits(bpos, 6u);
                        bpos = bpos + 6u;
                    }
                    na = pc; nb = pa; nc = c_idx;
                } else {
                    na = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
                    nb = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
                    nc = wg_read_bits(bpos, 6u); bpos = bpos + 6u;
                    next_v = max(next_v, max(max(na, nb), nc) + 1u);
                }
            }
            wg_tris[ti] = na | (nb << 8u) | (nc << 16u);
            pa = na; pb = nb; pc = nc;
        }
    }
    workgroupBarrier();

    if (tid >= t_cnt) {
        return;
    }

    let packed_tri = wg_tris[tid];
    let p0 = wg_verts[min(packed_tri & 0xFFu, 63u)];
    let p1 = wg_verts[min((packed_tri >> 8u) & 0xFFu, 63u)];
    let p2 = wg_verts[min((packed_tri >> 16u) & 0xFFu, 63u)];

    let c0 = u_dgf.view_proj * vec4<f32>(p0, 1.0);
    let c1 = u_dgf.view_proj * vec4<f32>(p1, 1.0);
    let c2 = u_dgf.view_proj * vec4<f32>(p2, 1.0);
    if (c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4) {
        return;
    }

    let w_px = u_dgf.viewport_params.x;
    let h_px = u_dgf.viewport_params.y;
    let s0 = vec3<f32>((c0.x / c0.w * 0.5 + 0.5) * w_px, (0.5 - c0.y / c0.w * 0.5) * h_px, clamp(1.0 - c0.z / c0.w, 0.0, 1.0));
    let s1 = vec3<f32>((c1.x / c1.w * 0.5 + 0.5) * w_px, (0.5 - c1.y / c1.w * 0.5) * h_px, clamp(1.0 - c1.z / c1.w, 0.0, 1.0));
    let s2 = vec3<f32>((c2.x / c2.w * 0.5 + 0.5) * w_px, (0.5 - c2.y / c2.w * 0.5) * h_px, clamp(1.0 - c2.z / c2.w, 0.0, 1.0));

    let area = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
    if (abs(area) < 1e-5) {
        return;
    }
    let inv_area = 1.0 / area;

    let min_x = max(i32(floor(min(min(s0.x, s1.x), s2.x))), 0);
    let max_x = min(i32(ceil(max(max(s0.x, s1.x), s2.x))), i32(w_px) - 1);
    let min_y = max(i32(floor(min(min(s0.y, s1.y), s2.y))), 0);
    let max_y = min(i32(ceil(max(max(s0.y, s1.y), s2.y))), i32(h_px) - 1);
    if (max_x - min_x > 64 || max_y - min_y > 64) {
        return;
    }

    let inst_bits = (u32(u_dgf.viewport_params.w) & 0x3FFFu) << 18u;
    let blk_bits = (block_id & 0xFFFu) << 6u;
    let payload_val = inst_bits | blk_bits | (tid & 0x3Fu);
    let iw = u32(w_px);

    for (var py = min_y; py <= max_y; py = py + 1) {
        for (var px = min_x; px <= max_x; px = px + 1) {
            let fx = f32(px) + 0.5;
            let fy = f32(py) + 0.5;
            let w0 = ((s1.x - fx) * (s2.y - fy) - (s1.y - fy) * (s2.x - fx)) * inv_area;
            let w1 = ((s2.x - fx) * (s0.y - fy) - (s2.y - fy) * (s0.x - fx)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) {
                let z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
                let z_u = u32(clamp(z, 0.0, 1.0) * 4294967040.0);
                let pidx = u32(py) * iw + u32(px);
                let prev = atomicMax(&vis_depth[pidx], z_u);
                if (z_u > prev) {
                    atomicStore(&vis_payload[pidx], payload_val);
                }
            }
        }
    }
}
"#;

// ============================================================================
// 2. NestedDielectricStack (8-Deep IOR Priority Queue in Tile Resolve)
// ============================================================================

/// Maximum nested dielectric media depth supported inside Tessera tile resolve.
pub const MAX_DIELECTRIC_DEPTH: usize = 8;

/// Physical optical medium entry inside [`NestedDielectricStack`] (`32 B`, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DielectricMedium {
    /// Medium identifier (`0` = air/vacuum).
    pub medium_id: u32,
    /// Priority rank (higher value wins when volumes overlap, e.g. glass=20 > ice=15 > water=10).
    pub priority: u32,
    /// Index of refraction (air=1.0, water=1.333, ice=1.31, crown glass=1.52, diamond=2.417).
    pub ior: f32,
    /// Interface roughness `[0, 1]`.
    pub roughness: f32,
    /// Beer-Lambert RGB absorption coefficient sigma_a (1/m).
    pub absorption_rgb: [f32; 3],
    /// Alignment padding.
    pub _pad: f32,
}

impl Default for DielectricMedium {
    fn default() -> Self {
        Self::air()
    }
}

impl DielectricMedium {
    #[must_use]
    pub const fn air() -> Self {
        Self {
            medium_id: 0,
            priority: 0,
            ior: 1.0,
            roughness: 0.0,
            absorption_rgb: [0.0, 0.0, 0.0],
            _pad: 0.0,
        }
    }

    #[must_use]
    pub const fn water(medium_id: u32, priority: u32) -> Self {
        Self {
            medium_id,
            priority,
            ior: 1.333,
            roughness: 0.02,
            absorption_rgb: [0.35, 0.08, 0.03],
            _pad: 0.0,
        }
    }

    #[must_use]
    pub const fn glass(medium_id: u32, priority: u32) -> Self {
        Self {
            medium_id,
            priority,
            ior: 1.52,
            roughness: 0.01,
            absorption_rgb: [0.04, 0.02, 0.02],
            _pad: 0.0,
        }
    }

    #[must_use]
    pub const fn ice(medium_id: u32, priority: u32) -> Self {
        Self {
            medium_id,
            priority,
            ior: 1.31,
            roughness: 0.08,
            absorption_rgb: [0.12, 0.05, 0.02],
            _pad: 0.0,
        }
    }
}

const _: () = assert!(size_of::<DielectricMedium>() == 32);

/// Optical evaluation result of crossing a dielectric boundary in [`NestedDielectricStack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DielectricBoundaryResult {
    /// True if this boundary is optically active (not occluded by a higher-priority medium).
    pub is_real_interface: bool,
    /// Incident IOR before crossing.
    pub eta_i: f32,
    /// Transmitted IOR after crossing.
    pub eta_t: f32,
    /// Exact unpolarized dielectric Fresnel reflectance `F` in `[0, 1]`.
    pub fresnel: f32,
    /// Beer-Lambert transmittance over `segment_distance_m` through the preceding active medium.
    pub transmittance_rgb: [f32; 3],
}

/// 8-deep IOR priority queue resolving nested glass/water/ice/liquids inside Tessera tile resolve.
#[derive(Clone, Debug, PartialEq)]
pub struct NestedDielectricStack {
    entries: [DielectricMedium; MAX_DIELECTRIC_DEPTH],
    len: usize,
}

impl Default for NestedDielectricStack {
    fn default() -> Self {
        Self::new()
    }
}

impl NestedDielectricStack {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: [DielectricMedium::air(); MAX_DIELECTRIC_DEPTH],
            len: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.len
    }

    /// Return the currently active highest-priority medium (or air if stack is empty).
    #[must_use]
    pub fn active_medium(&self) -> DielectricMedium {
        let mut best = DielectricMedium::air();
        for m in self.entries.iter().take(self.len) {
            if m.priority >= best.priority {
                best = *m;
            }
        }
        best
    }

    /// Compute exact unpolarized dielectric Fresnel reflectance for incident cosine `cos_theta_i`
    /// and IOR ratio `eta_i -> eta_t` (returns `1.0` on total internal reflection).
    #[must_use]
    pub fn fresnel_dielectric(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
        let cos_i = cos_theta_i.abs().clamp(0.0, 1.0);
        let eta = eta_i / eta_t.max(1e-4);
        let sin2_t = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
        if sin2_t >= 1.0 {
            return 1.0; // Total internal reflection
        }
        let cos_t = (1.0 - sin2_t).sqrt();
        let r_par = (eta_t * cos_i - eta_i * cos_t) / (eta_t * cos_i + eta_i * cos_t).max(1e-6);
        let r_perp = (eta_i * cos_i - eta_t * cos_t) / (eta_i * cos_i + eta_t * cos_t).max(1e-6);
        0.5 * (r_par * r_par + r_perp * r_perp)
    }

    /// Compute Beer-Lambert transmittance `exp(-sigma_a * dist)` for `medium`.
    #[must_use]
    pub fn beer_lambert(medium: &DielectricMedium, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        [
            (-medium.absorption_rgb[0] * d).exp(),
            (-medium.absorption_rgb[1] * d).exp(),
            (-medium.absorption_rgb[2] * d).exp(),
        ]
    }

    /// Step across a dielectric hit (`entering == true` on front-face, `false` on back-face).
    pub fn step_boundary(
        &mut self,
        medium: DielectricMedium,
        entering: bool,
        cos_theta_i: f32,
        segment_distance_m: f32,
    ) -> DielectricBoundaryResult {
        let prev_active = self.active_medium();
        let transmittance_rgb = Self::beer_lambert(&prev_active, segment_distance_m);

        if entering {
            let is_real = medium.priority >= prev_active.priority;
            if self.len < MAX_DIELECTRIC_DEPTH {
                self.entries[self.len] = medium;
                self.len += 1;
            }
            let (eta_i, eta_t) = if is_real {
                (prev_active.ior, medium.ior)
            } else {
                (prev_active.ior, prev_active.ior)
            };
            let fresnel = if is_real {
                Self::fresnel_dielectric(cos_theta_i, eta_i, eta_t)
            } else {
                0.0
            };
            DielectricBoundaryResult {
                is_real_interface: is_real,
                eta_i,
                eta_t,
                fresnel,
                transmittance_rgb,
            }
        } else {
            // Exiting `medium`: remove latest matching entry if present.
            if let Some(pos) = (0..self.len)
                .rev()
                .find(|&i| self.entries[i].medium_id == medium.medium_id)
            {
                for j in pos..(self.len - 1) {
                    self.entries[j] = self.entries[j + 1];
                }
                self.len -= 1;
            }
            let next_active = self.active_medium();
            let is_real = prev_active.medium_id == medium.medium_id;
            let (eta_i, eta_t) = if is_real {
                (medium.ior, next_active.ior)
            } else {
                (prev_active.ior, prev_active.ior)
            };
            let fresnel = if is_real {
                Self::fresnel_dielectric(cos_theta_i, eta_i, eta_t)
            } else {
                0.0
            };
            DielectricBoundaryResult {
                is_real_interface: is_real,
                eta_i,
                eta_t,
                fresnel,
                transmittance_rgb,
            }
        }
    }
}

/// WGSL 8-deep IOR priority queue tile-resolve shader for nested glass/water/ice boundaries,
/// validated with `wgpu::naga`.
pub const TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL: &str = r#"
struct DielectricMediumGpu {
    medium_id: u32,
    priority: u32,
    ior: f32,
    roughness: f32,
    absorption_rgb: vec3<f32>,
    _pad: f32,
};

struct DielectricHitLayer {
    medium_idx: u32,
    entering: u32,
    cos_theta: f32,
    segment_dist_m: f32,
};

@group(0) @binding(0) var<storage, read> media: array<DielectricMediumGpu>;
@group(0) @binding(1) var<storage, read> hit_layers: array<DielectricHitLayer>;
@group(0) @binding(2) var<storage, read_write> resolved_ior_trans: array<vec4<f32>>;

fn fresnel_dielectric(cos_i_in: f32, eta_i: f32, eta_t: f32) -> f32 {
    let cos_i = clamp(abs(cos_i_in), 0.0, 1.0);
    let eta = eta_i / max(eta_t, 1e-4);
    let sin2_t = eta * eta * max(1.0 - cos_i * cos_i, 0.0);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(1.0 - sin2_t);
    let r_par = (eta_t * cos_i - eta_i * cos_t) / max(eta_t * cos_i + eta_i * cos_t, 1e-6);
    let r_perp = (eta_i * cos_i - eta_t * cos_t) / max(eta_i * cos_i + eta_t * cos_t, 1e-6);
    return 0.5 * (r_par * r_par + r_perp * r_perp);
}

@compute @workgroup_size(8, 8, 1)
fn cs_tessera_nested_dielectric_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.y * 64u + gid.x;
    if (px >= arrayLength(&resolved_ior_trans)) {
        return;
    }
    let base = px * 8u;
    if (base + 8u > arrayLength(&hit_layers)) {
        return;
    }

    var stack_id: array<u32, 8>;
    var stack_prio: array<u32, 8>;
    var stack_ior: array<f32, 8>;
    var stack_abs: array<vec3<f32>, 8>;
    var depth: u32 = 0u;
    var accum_trans = vec3<f32>(1.0);
    var last_ior = 1.0;

    for (var s = 0u; s < 8u; s = s + 1u) {
        let hit = hit_layers[base + s];
        if (hit.medium_idx == 0u || hit.medium_idx >= arrayLength(&media)) {
            break;
        }
        let m = media[hit.medium_idx];

        // Find current top-priority medium in the 8-deep stack.
        var top_prio = 0u;
        var top_ior = 1.0;
        var top_abs = vec3<f32>(0.0);
        for (var k = 0u; k < depth; k = k + 1u) {
            if (stack_prio[k] >= top_prio) {
                top_prio = stack_prio[k];
                top_ior = stack_ior[k];
                top_abs = stack_abs[k];
            }
        }
        accum_trans = accum_trans * exp(-top_abs * max(hit.segment_dist_m, 0.0));

        if (hit.entering != 0u) {
            if (m.priority >= top_prio) {
                let f = fresnel_dielectric(hit.cos_theta, top_ior, m.ior);
                accum_trans = accum_trans * (1.0 - f);
                last_ior = m.ior;
            }
            if (depth < 8u) {
                stack_id[depth] = m.medium_id;
                stack_prio[depth] = m.priority;
                stack_ior[depth] = m.ior;
                stack_abs[depth] = m.absorption_rgb;
                depth = depth + 1u;
            }
        } else {
            for (var k = depth; k > 0u; k = k - 1u) {
                let idx = k - 1u;
                if (stack_id[idx] == m.medium_id) {
                    for (var j = idx; j + 1u < depth; j = j + 1u) {
                        stack_id[j] = stack_id[j + 1u];
                        stack_prio[j] = stack_prio[j + 1u];
                        stack_ior[j] = stack_ior[j + 1u];
                        stack_abs[j] = stack_abs[j + 1u];
                    }
                    depth = depth - 1u;
                    break;
                }
            }
        }
    }

    resolved_ior_trans[px] = vec4<f32>(accum_trans, last_ior);
}
"#;

// ============================================================================
// 3. Migrated `VeloCluster` LOD & Live-Mutable Engine (Retired from silo)
// ============================================================================

/// Exact quantized vertex stride in bytes used by `VeloCluster` meshlets (`12` bytes).
pub const VELOCLUSTER_VERTEX_BYTES: usize = QUANTIZED_VERTEX_BYTES;

/// Triangle reduction divisor applied to mid-range [`VeloLodRepresentation::CoarseMeshletMathMat`].
pub const VELOCLUSTER_COARSE_TRIANGLE_DIVISOR: u32 = 4;

/// Triangle count of a single [`VeloLodRepresentation::OctahedralImpostorQuad`] (1 quad = 2 tris).
pub const VELOCLUSTER_IMPOSTOR_TRIANGLES: u32 = 2;

/// Index count of a single impostor quad (`2` triangles × `3` indices).
pub const VELOCLUSTER_IMPOSTOR_INDICES: u32 = VELOCLUSTER_IMPOSTOR_TRIANGLES * 3;

/// Maximum indirect draw calls emitted per frame by [`VeloClusterEngine`].
pub const VELOCLUSTER_MAX_INDIRECT_DRAWS: usize = 2;

const _: () = assert!(VELOCLUSTER_VERTEX_BYTES == 12);
const _: () = assert!(size_of::<QuantizedMeshletVertex>() == VELOCLUSTER_VERTEX_BYTES);
const _: () = assert!(STANDARD_VERTEX_BYTES == 48);

/// Screen-space LOD representation chosen per instance by [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VeloLodRepresentation {
    FullMeshlet12B,
    CoarseMeshletMathMat,
    OctahedralImpostorQuad,
    Culled,
}

/// Configurable screen-space pixel diameter thresholds for [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VeloClusterConfig {
    pub full_meshlet_min_px: f32,
    pub coarse_meshlet_min_px: f32,
    pub impostor_min_px: f32,
}

impl Default for VeloClusterConfig {
    fn default() -> Self {
        Self {
            full_meshlet_min_px: 128.0,
            coarse_meshlet_min_px: 36.0,
            impostor_min_px: 1.0,
        }
    }
}

/// Per-instance spatial, geometry, and live-mutability descriptor evaluated by [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VeloClusterInstance {
    pub id: u32,
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    pub full_triangle_count: u32,
    pub full_meshlet_count: u16,
    pub live_mutable_generation: u32,
    pub is_destructible: bool,
}

/// Per-frame telemetry and reduction summary returned by [`VeloClusterEngine::select_lods`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VeloClusterFramePlan {
    pub instances_evaluated: usize,
    pub full_meshlet_instances: usize,
    pub coarse_math_mat_instances: usize,
    pub impostor_quad_instances: usize,
    pub culled_instances: usize,
    pub naive_triangles: u64,
    pub effective_triangles: u64,
    pub triangle_reduction_ratio: f32,
    pub vertex_memory_savings_ratio: f32,
    pub draw_calls_issued: u32,
    pub dirty_mutable_rebuilds: usize,
    pub elapsed_us: u64,
}

/// Snapshot of pre-allocated internal bucket capacities for zero-allocation steady-state verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VeloClusterBucketCapacities {
    pub full_meshlet_ids: usize,
    pub coarse_math_mat_ids: usize,
    pub impostor_quad_ids: usize,
    pub dirty_rebuild_ids: usize,
    pub lod_assignments: usize,
    pub indirect_draws: usize,
    pub tracked_generations: usize,
}

/// Zero-allocation steady-state LOD selector, live-mutation tracker, and 2-draw indirect planner.
#[derive(Clone, Debug)]
pub struct VeloClusterEngine {
    config: VeloClusterConfig,
    full_meshlet_ids: Vec<u32>,
    coarse_math_mat_ids: Vec<u32>,
    impostor_quad_ids: Vec<u32>,
    dirty_rebuild_ids: Vec<u32>,
    lod_assignments: Vec<VeloLodRepresentation>,
    indirect_draws: Vec<GpuDrawIndexedIndirect>,
    tracked_generations: HashMap<u32, u32>,
}

impl Default for VeloClusterEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VeloClusterEngine {
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(VeloClusterConfig::default(), 0)
    }

    #[must_use]
    pub fn with_capacity(expected_instances: usize) -> Self {
        Self::with_config(VeloClusterConfig::default(), expected_instances)
    }

    #[must_use]
    pub fn with_config(config: VeloClusterConfig, expected_instances: usize) -> Self {
        Self {
            config,
            full_meshlet_ids: Vec::with_capacity(expected_instances),
            coarse_math_mat_ids: Vec::with_capacity(expected_instances),
            impostor_quad_ids: Vec::with_capacity(expected_instances),
            dirty_rebuild_ids: Vec::with_capacity(expected_instances),
            lod_assignments: Vec::with_capacity(expected_instances),
            indirect_draws: Vec::with_capacity(VELOCLUSTER_MAX_INDIRECT_DRAWS),
            tracked_generations: HashMap::with_capacity(expected_instances),
        }
    }

    #[must_use]
    pub const fn config(&self) -> VeloClusterConfig {
        self.config
    }

    #[inline]
    #[must_use]
    pub fn projected_diameter_px(
        bounds_center: Vec3,
        bounds_radius: f32,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
    ) -> f32 {
        let radius = bounds_radius.max(0.0);
        if radius <= 0.0 {
            return 0.0;
        }
        let dist = camera_pos.distance(bounds_center);
        if dist <= radius {
            return f32::INFINITY;
        }
        let half_fov = (fov_y_radians * 0.5).clamp(1e-3, std::f32::consts::FRAC_PI_2 - 1e-3);
        let proj_scale = viewport_height_px.max(1.0) / (2.0 * half_fov.tan());
        ((2.0 * radius) / dist) * proj_scale
    }

    #[inline]
    #[must_use]
    pub const fn estimate_quantized_vertex_bytes(meshlet_count: u32) -> u64 {
        (meshlet_count as u64) * (MAX_MESHLET_VERTICES as u64) * (VELOCLUSTER_VERTEX_BYTES as u64)
    }

    pub fn select_lods(
        &mut self,
        instances: &[VeloClusterInstance],
        frustum: &Frustum,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
    ) -> VeloClusterFramePlan {
        let start = Instant::now();

        self.full_meshlet_ids.clear();
        self.coarse_math_mat_ids.clear();
        self.impostor_quad_ids.clear();
        self.dirty_rebuild_ids.clear();
        self.lod_assignments.clear();
        self.indirect_draws.clear();

        let half_fov = (fov_y_radians * 0.5).clamp(1e-3, std::f32::consts::FRAC_PI_2 - 1e-3);
        let proj_scale = viewport_height_px.max(1.0) / (2.0 * half_fov.tan());

        let mut culled_instances = 0usize;
        let mut naive_triangles = 0u64;
        let mut effective_triangles = 0u64;
        let mut meshlet_triangles = 0u64;
        let mut active_meshlet_clusters = 0usize;

        for inst in instances {
            naive_triangles = naive_triangles.saturating_add(u64::from(inst.full_triangle_count));

            if inst.is_destructible {
                match self.tracked_generations.get_mut(&inst.id) {
                    Some(prev_gen) => {
                        if *prev_gen != inst.live_mutable_generation {
                            *prev_gen = inst.live_mutable_generation;
                            self.dirty_rebuild_ids.push(inst.id);
                        }
                    }
                    None => {
                        self.tracked_generations
                            .insert(inst.id, inst.live_mutable_generation);
                        if inst.live_mutable_generation > 0 {
                            self.dirty_rebuild_ids.push(inst.id);
                        }
                    }
                }
            }

            let radius = inst.bounds_radius.max(0.0);
            let mut inside_frustum = true;
            for plane in &frustum.planes {
                if plane.distance_to(inst.bounds_center) < -radius {
                    inside_frustum = false;
                    break;
                }
            }
            if !inside_frustum {
                culled_instances += 1;
                self.lod_assignments.push(VeloLodRepresentation::Culled);
                continue;
            }

            let diameter_px = if radius <= 0.0 {
                0.0
            } else {
                let dist = camera_pos.distance(inst.bounds_center);
                if dist <= radius {
                    f32::INFINITY
                } else {
                    ((2.0 * radius) / dist) * proj_scale
                }
            };

            if diameter_px >= self.config.full_meshlet_min_px {
                self.full_meshlet_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::FullMeshlet12B);
                let tris = u64::from(inst.full_triangle_count);
                effective_triangles = effective_triangles.saturating_add(tris);
                meshlet_triangles = meshlet_triangles.saturating_add(tris);
                active_meshlet_clusters =
                    active_meshlet_clusters.saturating_add(usize::from(inst.full_meshlet_count));
            } else if diameter_px >= self.config.coarse_meshlet_min_px {
                self.coarse_math_mat_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::CoarseMeshletMathMat);
                let coarse_tris = if inst.full_triangle_count == 0 {
                    0
                } else {
                    inst.full_triangle_count
                        .div_ceil(VELOCLUSTER_COARSE_TRIANGLE_DIVISOR)
                        .max(1)
                };
                let tris = u64::from(coarse_tris);
                effective_triangles = effective_triangles.saturating_add(tris);
                meshlet_triangles = meshlet_triangles.saturating_add(tris);
                let coarse_meshlets = usize::from(inst.full_meshlet_count)
                    .div_ceil(VELOCLUSTER_COARSE_TRIANGLE_DIVISOR as usize);
                active_meshlet_clusters = active_meshlet_clusters.saturating_add(coarse_meshlets);
            } else if diameter_px >= self.config.impostor_min_px {
                self.impostor_quad_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::OctahedralImpostorQuad);
                effective_triangles =
                    effective_triangles.saturating_add(u64::from(VELOCLUSTER_IMPOSTOR_TRIANGLES));
            } else {
                culled_instances += 1;
                self.lod_assignments.push(VeloLodRepresentation::Culled);
            }
        }

        let meshlet_instance_count = self.full_meshlet_ids.len() + self.coarse_math_mat_ids.len();
        if meshlet_instance_count > 0 {
            let meshlet_indices =
                meshlet_triangles.saturating_mul(3).min(u64::from(u32::MAX)) as u32;
            self.indirect_draws.push(GpuDrawIndexedIndirect {
                index_count: meshlet_indices,
                instance_count: meshlet_instance_count.min(u32::MAX as usize) as u32,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            });
        }

        if !self.impostor_quad_ids.is_empty() {
            self.indirect_draws.push(GpuDrawIndexedIndirect {
                index_count: VELOCLUSTER_IMPOSTOR_INDICES,
                instance_count: self.impostor_quad_ids.len().min(u32::MAX as usize) as u32,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            });
        }

        let triangle_reduction_ratio = if effective_triangles == 0 {
            if naive_triangles == 0 {
                1.0
            } else {
                naive_triangles as f32
            }
        } else {
            (naive_triangles as f64 / effective_triangles as f64) as f32
        };

        let estimated_vertices = active_meshlet_clusters.saturating_mul(MAX_MESHLET_VERTICES);
        let vertex_memory_savings_ratio = bandwidth_savings_vs_standard_48b(estimated_vertices);
        let elapsed_us = start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;

        VeloClusterFramePlan {
            instances_evaluated: instances.len(),
            full_meshlet_instances: self.full_meshlet_ids.len(),
            coarse_math_mat_instances: self.coarse_math_mat_ids.len(),
            impostor_quad_instances: self.impostor_quad_ids.len(),
            culled_instances,
            naive_triangles,
            effective_triangles,
            triangle_reduction_ratio,
            vertex_memory_savings_ratio,
            draw_calls_issued: self.indirect_draws.len() as u32,
            dirty_mutable_rebuilds: self.dirty_rebuild_ids.len(),
            elapsed_us,
        }
    }

    #[must_use]
    pub fn full_meshlet_ids(&self) -> &[u32] {
        &self.full_meshlet_ids
    }

    #[must_use]
    pub fn coarse_math_mat_ids(&self) -> &[u32] {
        &self.coarse_math_mat_ids
    }

    #[must_use]
    pub fn impostor_quad_ids(&self) -> &[u32] {
        &self.impostor_quad_ids
    }

    #[must_use]
    pub fn dirty_rebuild_ids(&self) -> &[u32] {
        &self.dirty_rebuild_ids
    }

    #[must_use]
    pub fn lod_assignments(&self) -> &[VeloLodRepresentation] {
        &self.lod_assignments
    }

    #[must_use]
    pub fn indirect_draws(&self) -> &[GpuDrawIndexedIndirect] {
        &self.indirect_draws
    }

    #[must_use]
    pub fn bucket_capacities(&self) -> VeloClusterBucketCapacities {
        VeloClusterBucketCapacities {
            full_meshlet_ids: self.full_meshlet_ids.capacity(),
            coarse_math_mat_ids: self.coarse_math_mat_ids.capacity(),
            impostor_quad_ids: self.impostor_quad_ids.capacity(),
            dirty_rebuild_ids: self.dirty_rebuild_ids.capacity(),
            lod_assignments: self.lod_assignments.capacity(),
            indirect_draws: self.indirect_draws.capacity(),
            tracked_generations: self.tracked_generations.capacity(),
        }
    }
}

// ============================================================================
// 4. TesseraWorkGraphStage & TesseraClusterPipeline Orchestrator
// ============================================================================

/// Consolidated GPU-driven WorkGraph stage unifying `VeloCluster`, Foliage, Grass,
/// Cluster-DAG (`nanite_cluster_gpu`), and `Arbor` botanical synthesis.
#[derive(Clone, Debug)]
pub struct TesseraWorkGraphStage {
    pub velo_engine: VeloClusterEngine,
    pub species_pool: Box<SpeciesParamPool>,
    pub tr_ctsa: TrCtsaManager,
    pub canopy_splats: Vec<CanopyGaussianSplat48>,
    pub light_field_kan: Vec<LightFieldKanTableGpu>,
}

impl Default for TesseraWorkGraphStage {
    fn default() -> Self {
        Self::new(64, 4)
    }
}

impl TesseraWorkGraphStage {
    #[must_use]
    pub fn new(expected_instances: usize, archetype_count: usize) -> Self {
        Self {
            velo_engine: VeloClusterEngine::with_capacity(expected_instances),
            species_pool: Box::new(SpeciesParamPool::default()),
            tr_ctsa: TrCtsaManager::new(archetype_count),
            canopy_splats: Vec::new(),
            light_field_kan: vec![
                LightFieldKanTableGpu::foliage_preset([0.18, 0.42, 0.14], 0.85);
                archetype_count.max(1)
            ],
        }
    }

    /// Evaluate a consolidated frame across `VeloCluster`, foliage LODs, and grass compute blades.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn evaluate_workgraph_cpu(
        &mut self,
        velo_instances: &[VeloClusterInstance],
        foliage_instances: &[GpuFoliageInstance],
        grass_uniforms: &GpuGrassUniforms,
        frustum: &Frustum,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
        wind_vec: Vec3,
        time_sec: f32,
    ) -> TesseraWorkGraphOutput {
        let velo_plan = self.velo_engine.select_lods(
            velo_instances,
            frustum,
            camera_pos,
            fov_y_radians,
            viewport_height_px,
        );

        let foliage_u = GpuCullUniforms::from_frustum(
            frustum,
            camera_pos,
            foliage_instances.len() as u32,
            wind_vec,
            time_sec,
        );
        let foliage_templates = foliage_u.default_indirect_templates([64, 32, 6]);
        let foliage_result = cull_foliage_cpu(foliage_instances, &foliage_u, &foliage_templates);
        let grass_result = generate_and_cull_grass_cpu(grass_uniforms, &[]);

        self.tr_ctsa.advance_frame();

        TesseraWorkGraphOutput {
            velo_plan,
            foliage_result,
            grass_result,
            tr_ctsa_vram_bytes: self.tr_ctsa.total_vram_bytes(),
        }
    }

    /// Build a clustered mesh DAG via the consolidated [`ClusterDagBuilder`].
    #[must_use]
    pub fn build_cluster_dag(
        vertices: &[crate::nanite_cluster_gpu::ClusterVertex],
        indices: &[u32],
    ) -> crate::nanite_cluster_gpu::ClusteredMesh {
        let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.pos).collect();
        let normals: Vec<[f32; 3]> = vertices.iter().map(|v| v.normal).collect();
        let uvs: Vec<[f32; 2]> = vertices.iter().map(|v| v.uv).collect();
        ClusterDagBuilder::build(&positions, &normals, &uvs, indices)
    }

    /// Map a wind-deformed ray into static CWBVH8 rest space via [`TetCageRestBind`].
    #[must_use]
    pub fn map_ray_tet_rest(
        ray_origin: Vec3,
        ray_dir: Vec3,
        rest: &TetCageRestBind,
        deformed: &TetCageDeformed,
    ) -> Option<(Vec3, Vec3)> {
        transform_ray_to_tet_rest(ray_origin, ray_dir, rest, deformed)
    }
}

// ============================================================================
// 3b. DAG cluster selection -> compressed VisBuf work-item bridge
// ============================================================================

/// DAG-selected clusters encoded into the compressed-VisBuf work-item form.
///
/// This is the bridge between a [`ClusteredMesh`] hierarchy (built by [`ClusterDagBuilder`]) and
/// [`crate::nanite_compressed_visbuf::HardwareCompressedVisBufRenderer`]: the caller supplies the
/// cluster indices an LOD / visibility selection produced (for example the
/// `GpuVisibleClusterDraw::cluster_index` values read back from
/// [`crate::nanite_cluster_gpu::NaniteClusterCullerGpu::readback_indirect_draws`]) and gets one
/// encoded `PackedClusterPool` cluster plus one `GpuCompressedClusterWorkItem` per entry.
///
/// The selection is validated: the cluster index and its `index_count` range must be in range
/// and the cluster must fit the codec limits ([`crate::nanite_cluster_codec::MAX_CODEC_CLUSTER_TRIS`]
/// triangles, [`crate::nanite_cluster_codec::MAX_CODEC_CLUSTER_VERTS`] vertices — always true
/// for `ClusterDagBuilder` output). Emitted work-item count is reported so the caller can check
/// the adapter capacity ([`crate::nanite_compressed_visbuf::max_work_items_for_device`]) before
/// building a renderer; this bridge does **not** silently clip a selection. (`MAX_COMPRESSED_WORK_ITEMS`
/// is only the legacy 12-bit payload width, no longer a renderer work-item limit.)
#[derive(Clone, Debug, Default)]
pub struct TesseraDagVisBufSelection {
    /// One encoded cluster per selected DAG cluster, in selection order. The pool header index
    /// equals the emitted `GpuCompressedClusterWorkItem::cluster_id`.
    pub packed_pool: PackedClusterPool,
    /// One work item per selection entry (`instance_id` from the entry; zero constant overrides).
    pub work_items: Vec<GpuCompressedClusterWorkItem>,
    /// Source `ClusteredMesh::clusters` index for each emitted work item.
    pub source_cluster_indices: Vec<u32>,
    /// Source DAG LOD level for each emitted work item.
    pub lod_levels: Vec<u32>,
    /// The `instance_id` supplied with each selection entry.
    pub instance_ids: Vec<u32>,
    /// Exact sum of `index_count` over the selected source clusters.
    pub index_count: u64,
    /// Number of selected clusters per LOD level (index `0` = LOD0).
    pub clusters_per_lod: Vec<u32>,
}

impl TesseraDagVisBufSelection {
    /// Encode `selection` = `(cluster_index, instance_id)` pairs against `mesh`.
    ///
    /// Order is preserved: work item `i` corresponds to selection entry `i`. Duplicate entries
    /// are encoded as given (they are counted, not de-duplicated); a caller that needs a
    /// watertight DAG cut must validate its cluster set (the `tessera_dag_first_slice` proof
    /// does: no selected cluster may have a selected ancestor).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterCodecError::InvalidInput`] for an out-of-range cluster index, an
    /// `index_count` that is not a multiple of 3, an out-of-range source vertex, or a cluster
    /// that exceeds the codec's vertex / triangle budget. Codec encoding errors are propagated.
    pub fn from_dag_selection(
        mesh: &ClusteredMesh,
        selection: &[(u32, u32)],
    ) -> Result<Self, ClusterCodecError> {
        Self::from_dag_selection_with_options(
            mesh,
            selection,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::Full12B,
                global_grid_snap: None,
            },
        )
    }

    /// Encode `selection` = `(cluster_index, instance_id)` pairs with explicit
    /// [`ClusterEncodeOptions`].
    ///
    /// Passing `global_grid_snap: Some(GlobalGridSnap { .. })` snaps every cluster's vertices to
    /// the same world-space grid (step in metres), so a boundary vertex shared by two
    /// independently encoded clusters quantizes to the identical integer grid cell and decodes
    /// bit-identically (removing sub-pixel quantization cracks at cluster seams). With `None`
    /// each cluster uses its own tight AABB quantization, which is finer per cluster but can
    /// place a shared boundary vertex at two slightly different positions.
    pub fn from_dag_selection_with_options(
        mesh: &ClusteredMesh,
        selection: &[(u32, u32)],
        encode_options: ClusterEncodeOptions,
    ) -> Result<Self, ClusterCodecError> {
        let mut out = Self::default();
        for &(cluster_index, instance_id) in selection {
            let cluster = mesh.clusters.get(cluster_index as usize).ok_or_else(|| {
                ClusterCodecError::InvalidInput(format!(
                    "DAG selection cluster index {cluster_index} out of range ({} clusters)",
                    mesh.clusters.len()
                ))
            })?;
            let start = cluster.first_index as usize;
            let end = start
                .checked_add(cluster.index_count as usize)
                .ok_or_else(|| {
                    ClusterCodecError::InvalidInput(format!(
                        "DAG cluster {cluster_index} index range overflows"
                    ))
                })?;
            let tri_indices = mesh.indices.get(start..end).ok_or_else(|| {
                ClusterCodecError::InvalidInput(format!(
                    "DAG cluster {cluster_index} index range {start}..{end} is out of bounds ({} indices)",
                    mesh.indices.len()
                ))
            })?;
            if tri_indices.is_empty() || !tri_indices.len().is_multiple_of(3) {
                return Err(ClusterCodecError::InvalidInput(format!(
                    "DAG cluster {cluster_index} has {} indices, not a positive multiple of 3",
                    tri_indices.len()
                )));
            }
            let mut local_of_global: HashMap<u32, u8> = HashMap::new();
            let mut local_vertices: Vec<GpuVisBufVertex> = Vec::new();
            let mut local_triangles: Vec<[u8; 3]> = Vec::with_capacity(tri_indices.len() / 3);
            for tri in tri_indices.chunks_exact(3) {
                let mut local = [0u8; 3];
                for (slot, &g) in tri.iter().enumerate() {
                    if let Some(&index) = local_of_global.get(&g) {
                        local[slot] = index;
                        continue;
                    }
                    let vertex = mesh.vertices.get(g as usize).ok_or_else(|| {
                        ClusterCodecError::InvalidInput(format!(
                            "DAG cluster {cluster_index} references vertex {g} out of bounds ({} vertices)",
                            mesh.vertices.len()
                        ))
                    })?;
                    let index = u8::try_from(local_vertices.len()).map_err(|_| {
                        ClusterCodecError::InvalidInput(format!(
                            "DAG cluster {cluster_index} has more than 255 unique source vertices"
                        ))
                    })?;
                    local_of_global.insert(g, index);
                    local_vertices.push(GpuVisBufVertex::new(vertex.pos, vertex.normal, vertex.uv));
                    local[slot] = index;
                }
                local_triangles.push(local);
            }
            if local_triangles.len() > crate::nanite_cluster_codec::MAX_CODEC_CLUSTER_TRIS {
                return Err(ClusterCodecError::InvalidInput(format!(
                    "DAG cluster {cluster_index} has {} triangles, above MAX_CODEC_CLUSTER_TRIS",
                    local_triangles.len()
                )));
            }
            let cid = out.packed_pool.push_cluster(
                &local_vertices,
                &local_triangles,
                encode_options,
            )?;
            debug_assert_eq!(cid, out.work_items.len());
            out.work_items
                .push(GpuCompressedClusterWorkItem::new(instance_id, cid as u32));
            out.source_cluster_indices.push(cluster_index);
            out.lod_levels.push(cluster.lod_level);
            out.instance_ids.push(instance_id);
            out.index_count += cluster.index_count as u64;
            let lod = cluster.lod_level as usize;
            if out.clusters_per_lod.len() <= lod {
                out.clusters_per_lod.resize(lod + 1, 0);
            }
            out.clusters_per_lod[lod] += 1;
        }
        out.clusters_per_lod.resize(mesh.lod_count as usize, 0);
        Ok(out)
    }
}

/// Output of [`TesseraWorkGraphStage::evaluate_workgraph_cpu`].
#[derive(Clone, Debug)]
pub struct TesseraWorkGraphOutput {
    pub velo_plan: VeloClusterFramePlan,
    pub foliage_result: FoliageCullResult,
    pub grass_result: GrassCpuResult,
    pub tr_ctsa_vram_bytes: usize,
}

/// Complete frame execution report produced by [`TesseraClusterPipeline::execute_frame_plan`].
#[derive(Clone, Debug)]
pub struct TesseraFramePlan {
    pub dgf_block_count: usize,
    pub dgf_bytes_per_triangle: f64,
    pub packed_cluster_count: usize,
    pub uncompressed_vertex_vram_bytes: usize,
    pub virtual_cull: NaniteTwoPassResult,
    pub page_stream: PageStreamReceipt,
    pub vsm_dirty_cull: VsmDirtyCullOutput,
    pub workgraph: TesseraWorkGraphOutput,
    pub skinned_vertex_count: usize,
    pub dielectric_active_ior: f32,
    pub dielectric_transmittance: [f32; 3],
    pub total_megalights: usize,
    pub elapsed_ms: f64,
}

/// Unified **Tessera** Virtual Geometry & Material Resolve Orchestrator.
///
/// Wires together:
/// - [`DgfBlockPool`] (`DgfBlock128` at `<= 3.5 B/tri`, `0 B` uncompressed VRAM)
/// - [`PackedClusterPool`] (`nanite_cluster_codec`) + [`GpuCompressedClusterWorkItem`] / [`CompressedVisBufShadeConfig`]
/// - [`ResidentClusterPool`] (2-pass Hi-Z + O(1) LRU streaming)
/// - [`GpuSparseSdfTree`] & [`VsmDirtyShadowClusterCuller`] (`nanite_vsm_sparse_sdf`)
/// - [`GpuMegaLight`] (`nanite_breakthroughs`) & [`GpuCityLight`]
/// - [`NaniteHardwareCapabilities`] / [`GpuClusterBonePalette`] (`nanite_skinned_fastpath`)
/// - [`TesseraWorkGraphStage`] (`VeloCluster` + Foliage + Grass + Arbor WorkGraph + `SoftwareOmm64`)
/// - [`NestedDielectricStack`] (8-deep IOR priority queue)
#[derive(Clone, Debug)]
pub struct TesseraClusterPipeline {
    pub dgf_pool: DgfBlockPool,
    pub packed_pool: PackedClusterPool,
    pub resident_pool: ResidentClusterPool,
    pub workgraph: TesseraWorkGraphStage,
    pub dielectric_stack: NestedDielectricStack,
    pub hardware_caps: NaniteHardwareCapabilities,
    pub shade_config: CompressedVisBufShadeConfig,
    pub megalights: Vec<GpuMegaLight>,
    pub city_lights: Vec<GpuCityLight>,
    pub sparse_sdf: Option<GpuSparseSdfTree>,
    pub omm_masks: Vec<SoftwareOmm64>,
}

impl TesseraClusterPipeline {
    /// Create a new Tessera virtual geometry pipeline with probed [`HardwareCapabilities`].
    #[must_use]
    pub fn new(caps: &HardwareCapabilities, vram_budget: VramPoolBudget) -> Self {
        let nanite_caps =
            NaniteHardwareCapabilities::from_features(caps.enabled_features, &caps.limits, None);
        Self {
            dgf_pool: DgfBlockPool::new(),
            packed_pool: PackedClusterPool::new(),
            resident_pool: ResidentClusterPool::new(vram_budget),
            workgraph: TesseraWorkGraphStage::new(64, 4),
            dielectric_stack: NestedDielectricStack::new(),
            hardware_caps: nanite_caps,
            shade_config: CompressedVisBufShadeConfig::default(),
            megalights: Vec::new(),
            city_lights: Vec::new(),
            sparse_sdf: None,
            omm_masks: Vec::new(),
        }
    }

    /// Encode a cluster into both [`DgfBlockPool`] (`DgfBlock128`) and [`PackedClusterPool`],
    /// attaching an optional [`SoftwareOmm64`] opacity mask and [`GpuCompressedClusterWorkItem`].
    pub fn register_cluster(
        &mut self,
        vertices: &[GpuVisBufVertex],
        local_triangles: &[[u8; 3]],
        encode_options: ClusterEncodeOptions,
        grid_exponent: i8,
        omm: Option<SoftwareOmm64>,
    ) -> Result<(usize, std::ops::Range<usize>, GpuCompressedClusterWorkItem), ClusterCodecError>
    {
        let cluster_id =
            self.packed_pool
                .push_cluster(vertices, local_triangles, encode_options)?;
        let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        let tris_u32: Vec<[u32; 3]> = local_triangles
            .iter()
            .map(|t| [u32::from(t[0]), u32::from(t[1]), u32::from(t[2])])
            .collect();
        let dgf_range = self
            .dgf_pool
            .push_meshlet(&positions, &tris_u32, grid_exponent)?;

        let mut work_item = GpuCompressedClusterWorkItem::new(0, cluster_id as u32);
        if let Some(mask) = omm {
            self.omm_masks.push(mask);
            work_item = work_item.with_software_omm(mask);
        }
        Ok((cluster_id, dgf_range, work_item))
    }

    /// Execute one end-to-end Tessera virtual geometry + WorkGraph + VSM + dielectric frame plan.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_frame_plan(
        &mut self,
        clusters: &mut [GpuVirtualCluster],
        cluster_parents: &[u32],
        page_clusters: &[Vec<u32>],
        pass1_uniforms: &NaniteStreamUniforms,
        pass1_hiz: Option<&NaniteHiZPyramid>,
        pass2_hiz: Option<&NaniteHiZPyramid>,
        vsm_uniforms: &GpuVsmDirtyCullUniforms,
        vsm_dirty_bitmask: &[u32],
        vsm_bounds: &[GpuClusterBounds],
        vsm_instances: &[GpuClusterInstance],
        vsm_descs: &[GpuClusterDrawDesc],
        skinned_binds: &[GpuSkinnedVertexBind],
        bone_palettes: &[GpuClusterBonePalette],
        morph_weights: &[f32],
        velo_instances: &[VeloClusterInstance],
        foliage_instances: &[GpuFoliageInstance],
        grass_uniforms: &GpuGrassUniforms,
        frustum: &Frustum,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
        wind_vec: Vec3,
        time_sec: f32,
    ) -> TesseraFramePlan {
        let t0 = Instant::now();
        self.resident_pool.begin_frame();

        // 1. 2-Pass Hi-Z Virtual Cluster Cull + O(1) LRU Streaming
        let virtual_cull = cull_nanite_two_pass_cpu(
            clusters,
            cluster_parents,
            pass1_uniforms,
            pass1_hiz,
            pass2_hiz,
            128,
        );
        let page_stream = self.resident_pool.service_page_faults(
            &virtual_cull.page_faults,
            clusters,
            page_clusters,
            8,
        );

        // 2. VSM Dirty-Page Shadow Cluster Culling
        let vsm_dirty_cull = cull_vsm_dirty_clusters_cpu(
            vsm_uniforms,
            vsm_dirty_bitmask,
            vsm_bounds,
            vsm_instances,
            vsm_descs,
        );

        // 3. GPU Skinned Cluster Fast-Path Evaluation
        let skinned_verts = skin_nanite_clusters_cpu(skinned_binds, bone_palettes, morph_weights);

        // 4. Consolidated WorkGraph Stage (VeloCluster + Foliage + Grass + Arbor TR-CTSA)
        let workgraph = self.workgraph.evaluate_workgraph_cpu(
            velo_instances,
            foliage_instances,
            grass_uniforms,
            frustum,
            camera_pos,
            fov_y_radians,
            viewport_height_px,
            wind_vec,
            time_sec,
        );

        // 5. Nested Dielectric Active Medium Check
        let active_med = self.dielectric_stack.active_medium();
        let dielectric_transmittance = NestedDielectricStack::beer_lambert(&active_med, 0.25);

        TesseraFramePlan {
            dgf_block_count: self.dgf_pool.blocks.len(),
            dgf_bytes_per_triangle: self.dgf_pool.bytes_per_triangle(),
            packed_cluster_count: self.packed_pool.headers.len(),
            uncompressed_vertex_vram_bytes: self.dgf_pool.uncompressed_vertex_buffer_bytes(),
            virtual_cull,
            page_stream,
            vsm_dirty_cull,
            workgraph,
            skinned_vertex_count: skinned_verts.len(),
            dielectric_active_ior: active_med.ior,
            dielectric_transmittance,
            total_megalights: self.megalights.len() + self.city_lights.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

// ============================================================================
// 5. Unit Tests (DGF-128, NestedDielectricStack, Naga Validation, VeloCluster)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;
    use crate::nanite_cluster_codec::ClusterVertexProfile;

    fn make_strip_grid_mesh(cols: usize, rows: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        // 6x6 grid = 36 vertices, 50 triangles in a boustrophedon (snake) triangle strip layout.
        let mut positions = Vec::with_capacity(cols * rows);
        let step = 0.015_f32; // 1.5 cm spacing -> 5*0.015 = 0.075 m span (7-bit delta at 2^-10 m)
        for r in 0..rows {
            for c in 0..cols {
                let x = (c as f32) * step;
                let z = (r as f32) * step;
                let y = ((c ^ r) & 1) as f32 * 0.005;
                positions.push([x, y, z]);
            }
        }
        let mut triangles = Vec::with_capacity((rows - 1) * (cols - 1) * 2);
        for r in 0..(rows - 1) {
            if r % 2 == 0 {
                for c in 0..(cols - 1) {
                    let tl = (r * cols + c) as u32;
                    let tr = tl + 1;
                    let bl = ((r + 1) * cols + c) as u32;
                    let br = bl + 1;
                    if r > 0 && c == 0 {
                        // Connect cleanly from odd-row left end `(prev[0]=tr, prev[2]=tl)` without restart.
                        triangles.push([tr, tl, bl]);
                        triangles.push([tr, bl, br]);
                    } else {
                        triangles.push([tl, bl, tr]);
                        triangles.push([tr, bl, br]);
                    }
                }
            } else {
                for c in (0..(cols - 1)).rev() {
                    let tl = (r * cols + c) as u32;
                    let tr = tl + 1;
                    let bl = ((r + 1) * cols + c) as u32;
                    let br = bl + 1;
                    if c == cols - 2 {
                        // Connect cleanly from even-row right end `(prev[2]=tr, prev[1]=tl)` without restart.
                        triangles.push([tr, tl, br]);
                        triangles.push([br, tl, bl]);
                    } else {
                        triangles.push([br, tr, tl]);
                        triangles.push([br, tl, bl]);
                    }
                }
            }
        }
        (positions, triangles)
    }

    #[test]
    fn dgf128_block_size_alignment_and_sub_3_5_bytes_per_tri() {
        assert_eq!(size_of::<DgfBlock128>(), 128);
        assert_eq!(align_of::<DgfBlock128>(), 16);

        // 6x6 grid = 36 vertices, 50 triangles in a single 128 B DgfBlock128 -> 2.56 B/tri!
        let (positions, triangles) = make_strip_grid_mesh(6, 6);
        assert_eq!(triangles.len(), 50);

        let mut pool = DgfBlockPool::new();
        let range = pool
            .push_meshlet(&positions, &triangles, DGF128_DEFAULT_GRID_EXP)
            .expect("encode 50-tri strip meshlet into DgfBlock128");
        assert_eq!(
            range.len(),
            1,
            "50-tri meshlet must pack into 1 DgfBlock128"
        );
        assert_eq!(pool.uncompressed_vertex_buffer_bytes(), 0);
        let bpt = pool.bytes_per_triangle();
        assert!(
            bpt <= 3.5,
            "DgfBlock128 must achieve <= 3.5 B/tri, got {bpt:.3} B/tri"
        );

        let decoded = pool.blocks[0].decode_cpu();
        assert_eq!(decoded.triangles.len(), triangles.len());
        for (ti, dec_tri) in decoded.triangles.iter().enumerate() {
            let orig = triangles[ti];
            for k in 0..3 {
                let p_dec = Vec3::from_array(decoded.positions[dec_tri[k] as usize]);
                let p_orig = Vec3::from_array(positions[orig[k] as usize]);
                assert!(
                    p_dec.distance(p_orig) <= 0.002,
                    "decoded vertex drift too large at tri {ti}: {p_dec:?} vs {p_orig:?}"
                );
            }
        }
    }

    #[test]
    fn dgf128_crack_free_global_grid_snap_across_adjacent_blocks() {
        // Two neighboring triangles sharing edge (p1, p2) in separate DgfBlock128 blocks.
        let p0 = [0.000, 0.000, 0.000];
        let p1 = [0.1234, 0.0456, 0.0789];
        let p2 = [0.2345, 0.0987, 0.0123];
        let p3 = [0.3500, 0.1100, 0.0900];

        let (b0, _) =
            DgfBlock128::try_encode(&[p0, p1, p2], &[[0, 1, 2]], DGF128_DEFAULT_GRID_EXP).unwrap();
        let (b1, _) =
            DgfBlock128::try_encode(&[p1, p2, p3], &[[0, 1, 2]], DGF128_DEFAULT_GRID_EXP).unwrap();

        let d0 = b0.decode_cpu();
        let d1 = b1.decode_cpu();
        // Shared vertices must decode bit-for-bit identically across separate blocks.
        assert_eq!(d0.positions[1], d1.positions[0]);
        assert_eq!(d0.positions[2], d1.positions[1]);
    }

    #[test]
    fn tessera_wgsl_shaders_validate_with_naga() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        for (label, src) in [
            ("DGF128_VISBUF_DECODE_WGSL", DGF128_VISBUF_DECODE_WGSL),
            (
                "TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL",
                TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL,
            ),
        ] {
            let module =
                wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} WGSL parse failed: {e:?}"));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn nested_dielectric_stack_8_deep_resolves_glass_ice_water_priorities() {
        let mut stack = NestedDielectricStack::new();
        let glass = DielectricMedium::glass(1, 30);
        let water = DielectricMedium::water(2, 20);
        let ice = DielectricMedium::ice(3, 15);
        let air_bubble = DielectricMedium {
            medium_id: 4,
            priority: 10,
            ior: 1.0,
            roughness: 0.0,
            absorption_rgb: [0.0; 3],
            _pad: 0.0,
        };

        // 1. Air -> Glass (priority 30 > 0): real optical interface (1.0 -> 1.52)
        let r1 = stack.step_boundary(glass, true, 0.9, 0.0);
        assert!(r1.is_real_interface);
        assert_eq!((r1.eta_i, r1.eta_t), (1.0, 1.52));

        // 2. Inside Glass, enter Water (priority 20 < 30): occluded false interface!
        let r2 = stack.step_boundary(water, true, 0.85, 0.05);
        assert!(!r2.is_real_interface);
        assert_eq!(stack.active_medium().medium_id, glass.medium_id);

        // 3. Exit Glass into Water: real interface (1.52 -> 1.333)!
        let r3 = stack.step_boundary(glass, false, 0.85, 0.02);
        assert!(r3.is_real_interface);
        assert_eq!((r3.eta_i, r3.eta_t), (1.52, 1.333));
        assert_eq!(stack.active_medium().medium_id, water.medium_id);

        // 4. Inside Water, enter Ice (priority 15 < 20) and Air bubble (10 < 20)
        let r4 = stack.step_boundary(ice, true, 0.7, 0.10);
        assert!(!r4.is_real_interface);
        let r5 = stack.step_boundary(air_bubble, true, 0.7, 0.05);
        assert!(!r5.is_real_interface);
        assert!(stack.depth() <= MAX_DIELECTRIC_DEPTH);

        // 5. Exit Water -> Ice becomes active medium (1.333 -> 1.31)!
        let r6 = stack.step_boundary(water, false, 0.7, 0.05);
        assert!(r6.is_real_interface);
        assert_eq!((r6.eta_i, r6.eta_t), (1.333, 1.31));
        assert_eq!(stack.active_medium().medium_id, ice.medium_id);
    }

    #[test]
    fn tessera_pipeline_orchestrates_dgf128_codec_streaming_vsm_and_workgraph() {
        let caps = HardwareCapabilities::default();
        let mut tessera = TesseraClusterPipeline::new(&caps, VramPoolBudget::default());

        let (positions, triangles) = make_strip_grid_mesh(6, 6);
        let verts: Vec<GpuVisBufVertex> = positions
            .iter()
            .map(|&p| GpuVisBufVertex::new(p, [0.0, 1.0, 0.0], [p[0], p[2]]))
            .collect();
        let tris_u8: Vec<[u8; 3]> = triangles
            .iter()
            .map(|t| [t[0] as u8, t[1] as u8, t[2] as u8])
            .collect();

        let (cid, dgf_range, work_item) = tessera
            .register_cluster(
                &verts,
                &tris_u8,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
                DGF128_DEFAULT_GRID_EXP,
                Some(SoftwareOmm64::all_opaque()),
            )
            .expect("register cluster in Tessera");
        assert_eq!(cid, 0);
        assert_eq!(dgf_range, 0..1);
        assert_ne!(work_item.const_attr_mask, 0);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 10.0), 60.0, 16.0 / 9.0);
        cam.near = 0.5;
        cam.far = 1000.0;
        let vp = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);

        let mut clusters = vec![GpuVirtualCluster::new(
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
            0.0,
            100.0,
            0,
            0,
            50,
            0,
            0,
            0,
        )];
        let stream_u = NaniteStreamUniforms::new(
            &frustum,
            vp,
            proj,
            cam.position,
            cam.near,
            1280,
            720,
            1.0,
            1,
            1,
            0,
            None,
        );
        let vsm_u = GpuVsmDirtyCullUniforms::default();
        let grass_u = GpuGrassUniforms::from_frustum(
            &frustum,
            cam.position,
            25.0,
            0.5,
            8,
            64,
            0,
            0.5,
            1.0 / 60.0,
            bevy_math::Vec2::X,
        );

        let plan = tessera.execute_frame_plan(
            &mut clusters,
            &[crate::nanite_virtual_stream::NO_PARENT_CLUSTER],
            &[vec![0]],
            &stream_u,
            None,
            None,
            &vsm_u,
            &[0],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[VeloClusterInstance {
                id: 1,
                bounds_center: Vec3::new(0.0, 0.0, -10.0),
                bounds_radius: 1.5,
                full_triangle_count: 1000,
                full_meshlet_count: 10,
                live_mutable_generation: 0,
                is_destructible: false,
            }],
            &[GpuFoliageInstance::new([0.0, 0.0, -12.0], 1.0, 1.5, 0.0, 0)],
            &grass_u,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            720.0,
            Vec3::new(2.0, 0.0, 0.0),
            0.5,
        );

        assert_eq!(plan.dgf_block_count, 1);
        assert!(plan.dgf_bytes_per_triangle <= 3.5);
        assert_eq!(plan.uncompressed_vertex_vram_bytes, 0);
        assert_eq!(plan.packed_cluster_count, 1);
        assert_eq!(plan.workgraph.foliage_result.total_visible(), 1);
    }

    #[test]
    fn migrated_velocluster_achieves_over_10x_triangle_reduction_and_zero_steady_allocs() {
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.5;
        cam.far = 1000.0;
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let count = 500usize;
        let mut instances = Vec::with_capacity(count);
        for i in 0..count {
            let t = (i as f32) / ((count - 1) as f32);
            let dist_m = 5.0 + t * (600.0 - 5.0);
            instances.push(VeloClusterInstance {
                id: i as u32,
                bounds_center: Vec3::new(0.0, 0.0, -dist_m),
                bounds_radius: 1.5,
                full_triangle_count: 4_000,
                full_meshlet_count: 36,
                live_mutable_generation: 0,
                is_destructible: false,
            });
        }

        let mut engine = VeloClusterEngine::with_capacity(count);
        let _p1 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            1080.0,
        );
        let caps1 = engine.bucket_capacities();
        let p2 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            1080.0,
        );
        let caps2 = engine.bucket_capacities();

        assert!(p2.triangle_reduction_ratio > 10.0);
        assert_eq!(p2.vertex_memory_savings_ratio, 4.0);
        assert_eq!(p2.draw_calls_issued, 2);
        assert_eq!(caps1, caps2);
    }

    #[test]
    fn adaptive_exponent_dense_grid_meets_3_5_bytes_per_tri() {
        let (nx, nz) = (8_u32, 8_u32);
        let step_m = 0.0625_f32;
        let mut positions = Vec::new();
        for z in 0..=nz {
            for x in 0..=nx {
                let fx = x as f32 * step_m;
                let fz = z as f32 * step_m;
                let fy = ((fx * 3.1).sin() * (fz * 2.7).cos()) * 0.04;
                positions.push([fx, fy, fz]);
            }
        }
        let mut tris = Vec::new();
        let stride = nx + 1;
        for z in 0..nz {
            for x in 0..nx {
                let i00 = z * stride + x;
                tris.push([i00, i00 + stride, i00 + 1]);
                tris.push([i00 + 1, i00 + stride, i00 + stride + 1]);
            }
        }
        let mut fixed = DgfBlockPool::new();
        fixed
            .push_meshlet(&positions, &tris, -10)
            .expect("fixed exponent encodes, though over budget");
        assert!(
            fixed.bytes_per_triangle() > 3.5,
            "this is the reviewer-observed fixed -10 over-budget case"
        );
        let mut pool = DgfBlockPool::new();
        let (range, exponent) = pool
            .push_meshlet_adaptive(&positions, &tris, -10, 3.5)
            .expect("adaptive exponent must meet the budget");
        assert_eq!(pool.total_triangles, tris.len());
        assert!(
            pool.bytes_per_triangle() <= 3.5,
            "{:.3} B/tri",
            pool.bytes_per_triangle()
        );
        assert!(
            exponent > -10,
            "coarsening should be automatic, got {exponent}"
        );
        let mut decoded_tris = 0;
        let tolerance = 0.5 * 2f32.powi(i32::from(exponent)) + 1e-6;
        for block in &pool.blocks[range] {
            let decoded = block.decode_cpu();
            decoded_tris += decoded.triangles.len();
            for p in decoded.positions {
                let nearest = positions
                    .iter()
                    .map(|q| {
                        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2))
                            .sqrt()
                    })
                    .fold(f32::INFINITY, f32::min);
                assert!(nearest <= tolerance, "decode drift {nearest} > {tolerance}");
            }
        }
        assert_eq!(decoded_tris, tris.len());
    }

    #[test]
    fn adaptive_exponent_failure_rolls_back_the_pool() {
        let positions = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let triangles = [[0_u32, 1, 2]];
        let mut pool = DgfBlockPool::new();
        assert!(
            pool.push_meshlet_adaptive(&positions, &triangles, -10, 0.01)
                .is_err()
        );
        assert!(pool.blocks.is_empty());
        assert_eq!(pool.total_triangles, 0);
        assert_eq!(pool.total_vertices, 0);
    }

    #[test]
    fn dag_selection_bridge_encodes_a_mixed_lod_cut_into_visbuf_work_items() {
        let (positions, triangles) = make_strip_grid_mesh(40, 40);
        let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
        let uvs: Vec<[f32; 2]> = positions.iter().map(|p| [p[0], p[2]]).collect();
        let indices: Vec<u32> = triangles.iter().flat_map(|t| t.iter().copied()).collect();
        let mesh = ClusterDagBuilder::build(&positions, &normals, &uvs, &indices);
        assert!(mesh.lod_count >= 2, "test mesh must produce a multi-level DAG");
        assert!(mesh.clusters.len() > 2);

        // Pick one cluster from LOD0 and root-level clusters from the coarser level(s): a set
        // that is deliberately not a cut, to check the bridge preserves whatever it is given.
        let mut selection: Vec<(u32, u32)> = vec![(0, 0)];
        for (i, c) in mesh.clusters.iter().enumerate() {
            if c.lod_level >= 1 && selection.len() < 4 {
                selection.push((i as u32, 0));
            }
        }
        let expected_index_count: u64 = selection
            .iter()
            .map(|&(ci, _)| mesh.clusters[ci as usize].index_count as u64)
            .sum();

        let bridge = TesseraDagVisBufSelection::from_dag_selection(&mesh, &selection)
            .expect("encode selected DAG clusters");
        assert_eq!(bridge.work_items.len(), selection.len());
        assert_eq!(bridge.packed_pool.headers.len(), selection.len());
        assert_eq!(bridge.index_count, expected_index_count);
        for (i, &(cluster_index, instance_id)) in selection.iter().enumerate() {
            let src = &mesh.clusters[cluster_index as usize];
            assert_eq!(bridge.work_items[i].cluster_id, i as u32);
            assert_eq!(bridge.work_items[i].instance_id, instance_id);
            assert_eq!(bridge.source_cluster_indices[i], cluster_index);
            assert_eq!(bridge.lod_levels[i], src.lod_level);
            assert_eq!(bridge.instance_ids[i], instance_id);
            assert_eq!(
                bridge.packed_pool.headers[i].triangle_count(),
                src.index_count / 3
            );
            assert_eq!(
                bridge.packed_pool.headers[i].vertex_count(),
                src.unique_vertex_count
            );
        }
        let mut per_lod = vec![0u32; mesh.lod_count as usize];
        for &(ci, _) in &selection {
            per_lod[mesh.clusters[ci as usize].lod_level as usize] += 1;
        }
        assert_eq!(bridge.clusters_per_lod, per_lod);

        // Out-of-range cluster index is a typed error, never a silent clip.
        let bad = TesseraDagVisBufSelection::from_dag_selection(
            &mesh,
            &[(mesh.clusters.len() as u32, 0)],
        );
        assert!(matches!(bad, Err(ClusterCodecError::InvalidInput(_))));
    }

    #[test]
    fn dag_selection_bridge_global_grid_snap_shared_boundary_is_bit_identical() {
        use crate::nanite_cluster_codec::{
            ClusterEncodeOptions, GlobalGridSnap, decode_cluster_vertex_cpu,
        };
        let (positions, triangles) = make_strip_grid_mesh(16, 16);
        let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
        let uvs: Vec<[f32; 2]> = positions.iter().map(|p| [p[0], p[2]]).collect();
        let indices: Vec<u32> = triangles.iter().flat_map(|t| t.iter().copied()).collect();
        let mesh = ClusterDagBuilder::build(&positions, &normals, &uvs, &indices);
        assert!(mesh.lod_count >= 2);

        let selection: Vec<(u32, u32)> = mesh
            .clusters
            .iter()
            .enumerate()
            .filter(|(_, c)| c.lod_level == 0)
            .map(|(i, _)| (i as u32, 0))
            .collect();
        assert!(selection.len() >= 2);

        // Largest selected-cluster axis span -> smallest valid 16-16-16 grid step.
        let mut max_span = 0.0_f32;
        for &(ci, _) in &selection {
            let c = &mesh.clusters[ci as usize];
            let s = c.first_index as usize;
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for &vi in &mesh.indices[s..s + c.index_count as usize] {
                let p = mesh.vertices[vi as usize].pos;
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            for a in 0..3 {
                max_span = max_span.max(hi[a] - lo[a]);
            }
        }
        let exp = (max_span / 65535.0).max(1e-12).log2().ceil() as i32;
        let step = 2.0_f32.powi(exp);
        let opts = ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(exp)),
        };
        let bridge =
            TesseraDagVisBufSelection::from_dag_selection_with_options(&mesh, &selection, opts)
                .expect("grid-snap bridge encode");

        // Find a vertex referenced by more than one selected LOD0 cluster.
        let mut per_vertex_clusters: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
        for (k, &(ci, _)) in selection.iter().enumerate() {
            let c = &mesh.clusters[ci as usize];
            let s = c.first_index as usize;
            for &vi in &mesh.indices[s..s + c.index_count as usize] {
                let e = &mut per_vertex_clusters[vi as usize];
                if !e.contains(&k) {
                    e.push(k);
                }
            }
        }
        let (shared_vi, holders) = per_vertex_clusters
            .iter()
            .enumerate()
            .find(|(_, v)| v.len() >= 2)
            .map(|(i, v)| (i, v.clone()))
            .expect("test mesh must have a shared cluster-boundary vertex");
        assert!(holders.len() >= 2);
        let target = positions[shared_vi];

        let mut decoded_for_holder: Vec<[u32; 3]> = Vec::new();
        for &k in &holders {
            let h = &bridge.packed_pool.headers[k];
            let mut best = (f32::INFINITY, [0u32; 3]);
            for v in 0..h.vertex_count() {
                let dv = decode_cluster_vertex_cpu(h, &bridge.packed_pool.vertex_words, v);
                let d = ((dv.position[0] - target[0]).powi(2)
                    + (dv.position[1] - target[1]).powi(2)
                    + (dv.position[2] - target[2]).powi(2))
                .sqrt();
                if d < best.0 {
                    best = (d, dv.position.map(f32::to_bits));
                }
            }
            assert!(
                best.0 < step,
                "shared vertex must survive quantization within one step (distance {})",
                best.0
            );
            decoded_for_holder.push(best.1);
        }
        for w in decoded_for_holder.windows(2) {
            assert_eq!(
                w[0], w[1],
                "shared boundary vertex must decode bit-identically with global grid snap"
            );
        }
    }
}
