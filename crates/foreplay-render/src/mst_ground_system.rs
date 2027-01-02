// SPDX-License-Identifier: MPL-2.0
//! Reusable GPU Ground, Deformable Causal Terrain, Foliage Indirect Scatter,
//! 4D Gaussian Causal Field + Niagara Emitters, and Nanite Batching System (`MPL-2.0`).
//!
//! Designed as five cleanly composable public subsystems ready to mount directly into
//! `mst_pro.rs`, Fernbank v2, or any Foreplay HDR `Rgba16Float` + `Depth32Float` renderer:
//!
//! 1. **[`GroundDeformField`]**: `256×256` world-anchored deformable ground height, compaction,
//!    wetness, and trail-age `Rgba16Float` texture with mass-conserving footprint depression +
//!    raised perimeter rim berms and weather/snow recovery.
//! 2. **[`GroundPbrTextureSet`]**: 6-layer `512×512` `Texture2DArray` (`Rgba8UnormSrgb` albedo
//!    with full mipmaps + `Rgba8Unorm` normal/height with renormalized mipmaps) plus a `512×512`
//!    macro mask texture (`R = GrassVsDirtMask`, `G = MacroVariation`, `B = micro_pebble_noise`),
//!    built from high-frequency tileable procedural micro-detail (this port never reads
//!    external texture manifests), plus [`GROUND_PBR_EVAL_WGSL`] (height-blended 6-layer PBR, POM
//!    within 25 m, footprints/berms, and `is_cave` wet cavern mode).
//! 3. **[`GroundFoliageScatterGpu`]**: Deterministic blue-noise/hashed Poisson scatter across up
//!    to 4 ground species (grass patches, forest ferns/debris, wildflowers, pebble clusters),
//!    directly reusing [`crate::gpu_foliage_cull::GpuFoliageCuller`] and [`GpuFoliageInstance`]
//!    with real-time wind gust waves, 4 radial player/teammate trample bend spheres, `.fpm` mesh
//!    hot-swap support, and `draw_indexed_indirect` HDR rendering.
//! 4. **[`CausalNiagaraFieldGpu`]**: Directly reuses [`crate::gaussian_causal_splats`]
//!    (`CAUSAL_GAUSSIAN_SPLATS_WGSL`, `CausalGaussianSplat`, `CausalFieldUniforms`,
//!    `CausalGaussianSplatPipeline`) with built-in emitter defaults
//!    for `NS_2DGasTorch`, `NS_Dusty`, `NS_Echo_Footstep_Dust`, and harvest/impact bursts, plus a
//!    depth-aware [`CausalNiagaraFieldGpu::composite_into_hdr`] pass respecting `Depth32Float`.
//! 5. **[`NaniteBatchingHelper`]**: Thin wrapper around [`crate::nanite_cluster_gpu::ClusterDagBuilder`]
//!    for mega-meshes (`> 8,000` tris) with cluster/compression stats plus a generic
//!    `(mesh_id, mat_hash) -> instance_range` GPU instancing batch sorter.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;

use bevy_math::{Mat4, Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gaussian_causal_splats::{
    f32_to_f16, CausalFieldUniforms, CausalGaussianSplat, CausalGaussianSplatPipeline,
    CausalMaterialKind, CausalSplatAnchor, CausalSplatFrameOutput, ProjectedCausalSplat,
    SplatCameraUniforms, SplatDepthKey, CAUSAL_GAUSSIAN_SPLATS_WGSL, CAUSAL_SPLAT_WORKGROUP_1D,
};
use crate::gpu_foliage_cull::{
    eval_foliage_wind_offset, GpuCullUniforms, GpuDrawIndexedIndirect, GpuFoliageCuller,
    GpuFoliageInstance, FOLIAGE_LOD_COUNT,
};
use crate::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuilder, ClusteredMesh, NaniteClusterError,
};
use crate::pipeline::Frustum;
use crate::wgpu_backend::RenderHardwareError;
use crate::PerspectiveCamera3D;

// ============================================================================
// Shared Deterministic Hashing & Tileable Micro-Noise Utilities
// ============================================================================

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_u64_to_f32(x: u64) -> f32 {
    let bits = (splitmix64(x) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn hash_2d_periodic(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let px = ix.rem_euclid(period) as u32;
    let py = iy.rem_euclid(period) as u32;
    let mut h = px.wrapping_mul(374_761_393)
        ^ py.wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_215.0)
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Seamless periodic 2D value noise over `u, v in [0, 1)` with integer frequency `freq`.
#[inline]
fn tileable_value_noise(u: f32, v: f32, freq: i32, seed: u32) -> f32 {
    let x = u * (freq as f32);
    let y = v * (freq as f32);
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = smoothstep01(x - ix as f32);
    let fy = smoothstep01(y - iy as f32);

    let v00 = hash_2d_periodic(ix, iy, freq, seed);
    let v10 = hash_2d_periodic(ix + 1, iy, freq, seed);
    let v01 = hash_2d_periodic(ix, iy + 1, freq, seed);
    let v11 = hash_2d_periodic(ix + 1, iy + 1, freq, seed);

    let a = lerp_f32(v00, v10, fx);
    let b = lerp_f32(v01, v11, fx);
    lerp_f32(a, b, fy)
}

/// Seamless multi-octave tileable fractal noise in `[0, 1]`.
#[inline]
fn tileable_fbm(u: f32, v: f32, base_freq: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut freq = base_freq.max(1);
    for oct in 0..octaves {
        sum += tileable_value_noise(u, v, freq, seed.wrapping_add(oct * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        freq = (freq * 2).min(512);
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

/// Seamless tileable cellular Worley F1/F2 edge distance in `[0, 1]` (crisp cobbles, pebbles, cracks).
#[inline]
fn tileable_worley(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32) {
    let x = u * (cells as f32);
    let y = v * (cells as f32);
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 10.0_f32;
    let mut f2 = 10.0_f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let jx = hash_2d_periodic(cx, cy, cells, seed);
            let jy = hash_2d_periodic(cx, cy, cells, seed.wrapping_add(7919));
            let px = (cx as f32) + 0.15 + 0.70 * jx;
            let py = (cy as f32) + 0.15 + 0.70 * jy;
            let d = ((px - x) * (px - x) + (py - y) * (py - y)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1.clamp(0.0, 1.0), (f2 - f1).clamp(0.0, 1.0))
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = (v as f32) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(lin: f32) -> u8 {
    let c = lin.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

// ============================================================================
// 1. GroundDeformField (256x256 Deformable Causal Ground Rgba16Float)
// ============================================================================

/// Resolution along X and Z of [`GroundDeformField`].
pub const GROUND_DEFORM_GRID_DIM: u32 = 256;

/// Total cell count (`256 * 256 = 65_536`).
pub const GROUND_DEFORM_CELL_COUNT: usize =
    (GROUND_DEFORM_GRID_DIM as usize) * (GROUND_DEFORM_GRID_DIM as usize);

/// Maximum depression depth in meters (`-0.35 m`).
pub const GROUND_DEFORM_MIN_HEIGHT_M: f32 = -0.35;

/// Maximum accumulated berm / snow height delta in meters (`+0.45 m`).
pub const GROUND_DEFORM_MAX_HEIGHT_M: f32 = 0.45;

/// World-anchored `256×256` deformable causal ground height & compaction texture.
///
/// Inspired by `xtricky_snow::SnowpackField`, every texel stores:
/// - `R`: `height_delta_m` (negative = depressed footprint/rut, positive = raised rim berm / snow)
/// - `G`: `compaction` (`0.0` = loose sand/powder -> `1.0` = tightly packed boot impression)
/// - `B`: `wetness` (`0.0` = bone dry -> `1.0` = standing puddle / wet mud)
/// - `A`: `trail_age` (seconds since last disturbance)
///
/// Uploaded lazily via [`Self::upload_if_dirty`] to a hardware `Rgba16Float` `wgpu::Texture`.
#[derive(Debug)]
pub struct GroundDeformField {
    origin_xz: [f32; 2],
    size_xz: [f32; 2],
    cells: Vec<[f32; 4]>,
    upload_scratch: Vec<u8>,
    berm_scratch: Vec<(usize, f32)>,
    dirty: bool,
    active_cells: bool,
    /// One bit per Z row (`gz in 0..256`), set on mutation and cleared once the whole row rests.
    active_rows: [u64; 4],
    last_uniform_wet: f32,
    dirty_z_range: Option<(u32, u32)>,
    last_upload_bytes: usize,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl GroundDeformField {
    /// Create a `256×256` world-anchored deformable ground field and allocate its `Rgba16Float` GPU texture.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        origin_xz: [f32; 2],
        size_xz: [f32; 2],
    ) -> Self {
        let safe_size = [size_xz[0].abs().max(1.0), size_xz[1].abs().max(1.0)];
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_ground_deform_rgba16f"),
            size: wgpu::Extent3d {
                width: GROUND_DEFORM_GRID_DIM,
                height: GROUND_DEFORM_GRID_DIM,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut field = Self {
            origin_xz,
            size_xz: safe_size,
            cells: vec![[0.0, 0.0, 0.0, 600.0]; GROUND_DEFORM_CELL_COUNT],
            upload_scratch: Vec::new(),
            berm_scratch: Vec::new(),
            dirty: true,
            active_cells: false,
            active_rows: [0; 4],
            last_uniform_wet: 0.0,
            dirty_z_range: Some((0, GROUND_DEFORM_GRID_DIM - 1)),
            last_upload_bytes: 0,
            texture,
            view,
        };
        field.upload_if_dirty(queue);
        field
    }

    #[inline]
    fn expand_dirty_z(&mut self, z0: u32, z1: u32) {
        let max_row = GROUND_DEFORM_GRID_DIM - 1;
        let lo = z0.min(max_row);
        let hi = z1.min(max_row);
        self.dirty_z_range = Some(match self.dirty_z_range {
            Some((prev_lo, prev_hi)) => (prev_lo.min(lo), prev_hi.max(hi)),
            None => (lo, hi),
        });
    }

    #[inline]
    fn set_active_row_range(&mut self, z0: usize, z1: usize) {
        let max_row = (GROUND_DEFORM_GRID_DIM - 1) as usize;
        let lo = z0.min(max_row);
        let hi = z1.min(max_row);
        for gz in lo..=hi {
            self.active_rows[gz >> 6] |= 1u64 << (gz & 63);
        }
    }

    #[inline]
    fn clear_active_row(&mut self, gz: usize) {
        self.active_rows[gz >> 6] &= !(1u64 << (gz & 63));
    }

    #[inline]
    fn any_active_row(&self) -> bool {
        (self.active_rows[0] | self.active_rows[1] | self.active_rows[2] | self.active_rows[3]) != 0
    }

    /// Inclusive dirty Z-row band `(z0, z1)` since the last upload or [`Self::clear_dirty`].
    #[inline]
    #[must_use]
    pub fn dirty_z_range(&self) -> Option<(u32, u32)> {
        self.dirty_z_range
    }

    /// Per-row active bitmask (`[u64; 4]` covering rows `0..256`).
    #[inline]
    #[must_use]
    pub fn active_row_mask(&self) -> [u64; 4] {
        self.active_rows
    }

    /// Zero-copy view of all `256×256` CPU cells (`[height_delta_m, compaction, wetness, trail_age]`).
    #[inline]
    #[must_use]
    pub fn cells(&self) -> &[[f32; 4]] {
        &self.cells
    }

    /// Mark the CPU field clean without issuing a GPU upload (e.g. after an external coalesced upload).
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
        self.dirty_z_range = None;
    }

    /// Exact byte payload uploaded by the most recent [`Self::upload_if_dirty`] call.
    #[inline]
    #[must_use]
    pub const fn last_upload_bytes(&self) -> usize {
        self.last_upload_bytes
    }

    /// World-space `[origin_x, origin_z, 1.0 / size_x, 1.0 / size_z]` uniform for WGSL sampling.
    #[inline]
    #[must_use]
    pub fn bounds_uniform(&self) -> [f32; 4] {
        [
            self.origin_xz[0],
            self.origin_xz[1],
            1.0 / self.size_xz[0],
            1.0 / self.size_xz[1],
        ]
    }

    /// Hardware `Rgba16Float` texture view for binding into terrain/ground shaders.
    #[inline]
    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Underlying `wgpu::Texture`.
    #[inline]
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Whether CPU cells have been modified since the last GPU upload.
    #[inline]
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Grid origin `(origin_x, origin_z)` in world meters.
    #[inline]
    #[must_use]
    pub fn origin_xz(&self) -> [f32; 2] {
        self.origin_xz
    }

    /// World-space footprint `(size_x, size_z)` in meters.
    #[inline]
    #[must_use]
    pub fn size_xz(&self) -> [f32; 2] {
        self.size_xz
    }

    /// Sum of `height_delta_m` across all `256×256` cells (for mass-conservation checks).
    #[must_use]
    pub fn total_height_mass(&self) -> f32 {
        self.cells.iter().map(|c| c[0]).sum()
    }

    /// Bilinearly sample `[height_delta_m, compaction, wetness, trail_age]` at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_cpu(&self, world_x: f32, world_z: f32) -> [f32; 4] {
        let u = (world_x - self.origin_xz[0]) / self.size_xz[0];
        let v = (world_z - self.origin_xz[1]) / self.size_xz[1];
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return [0.0, 0.0, 0.0, 600.0];
        }
        let max_i = (GROUND_DEFORM_GRID_DIM - 1) as f32;
        let gx = (u * max_i).clamp(0.0, max_i);
        let gz = (v * max_i).clamp(0.0, max_i);
        let x0 = gx.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min((GROUND_DEFORM_GRID_DIM - 1) as usize);
        let z1 = (z0 + 1).min((GROUND_DEFORM_GRID_DIM - 1) as usize);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let dim = GROUND_DEFORM_GRID_DIM as usize;
        let c00 = self.cells[z0 * dim + x0];
        let c10 = self.cells[z0 * dim + x1];
        let c01 = self.cells[z1 * dim + x0];
        let c11 = self.cells[z1 * dim + x1];

        let mut out = [0.0_f32; 4];
        for ch in 0..4 {
            let a = lerp_f32(c00[ch], c10[ch], tx);
            let b = lerp_f32(c01[ch], c11[ch], tx);
            out[ch] = lerp_f32(a, b, tz);
        }
        out
    }

    /// Physically depress a footprint at `(world_x, world_z)` and displace the removed material
    /// into a raised perimeter rim berm (strictly mass-conserving within interior bounds), while
    /// boosting compaction, wetness, and resetting `trail_age`.
    ///
    /// Returns the total displaced height-cell sum (`>= 0.0`).
    pub fn stamp_footprint(
        &mut self,
        world_x: f32,
        world_z: f32,
        radius_m: f32,
        depth_m: f32,
        velocity_xz: [f32; 2],
        is_snow_or_mud: bool,
    ) -> f32 {
        if !world_x.is_finite()
            || !world_z.is_finite()
            || !radius_m.is_finite()
            || !depth_m.is_finite()
            || !velocity_xz[0].is_finite()
            || !velocity_xz[1].is_finite()
        {
            return 0.0;
        }
        let radius = radius_m.max(0.05);
        let depth = depth_m.clamp(0.0, 0.30);
        if depth <= 1e-6 {
            return 0.0;
        }

        let dim = GROUND_DEFORM_GRID_DIM as usize;
        let cell_dx = self.size_xz[0] / (dim as f32);
        let cell_dz = self.size_xz[1] / (dim as f32);
        let outer_radius = radius * 1.85;

        let min_x = (((world_x - outer_radius - self.origin_xz[0]) / cell_dx).floor() as isize)
            .clamp(0, (dim - 1) as isize) as usize;
        let max_x = (((world_x + outer_radius - self.origin_xz[0]) / cell_dx).ceil() as isize)
            .clamp(0, (dim - 1) as isize) as usize;
        let min_z = (((world_z - outer_radius - self.origin_xz[1]) / cell_dz).floor() as isize)
            .clamp(0, (dim - 1) as isize) as usize;
        let max_z = (((world_z + outer_radius - self.origin_xz[1]) / cell_dz).ceil() as isize)
            .clamp(0, (dim - 1) as isize) as usize;

        if min_x > max_x || min_z > max_z {
            return 0.0;
        }

        let vel_len = (velocity_xz[0] * velocity_xz[0] + velocity_xz[1] * velocity_xz[1]).sqrt();
        let vel_dir = if vel_len > 1e-4 {
            [velocity_xz[0] / vel_len, velocity_xz[1] / vel_len]
        } else {
            [0.0, 0.0]
        };
        let speed_bias = (vel_len * 0.15).clamp(0.0, 0.40);

        let mut total_displaced = 0.0_f32;
        let mut touched = false;
        self.berm_scratch.clear();
        let mut berm_weight_sum = 0.0_f32;

        // Pass 1: depress inner bowl and collect outer rim berm weights.
        for gz in min_z..=max_z {
            let cz = self.origin_xz[1] + ((gz as f32) + 0.5) * cell_dz;
            let dz = cz - world_z;
            for gx in min_x..=max_x {
                let cx = self.origin_xz[0] + ((gx as f32) + 0.5) * cell_dx;
                let dx = cx - world_x;
                let r = (dx * dx + dz * dz).sqrt();
                let idx = gz * dim + gx;

                if r < radius {
                    touched = true;
                    let q = 1.0 - (r / radius) * (r / radius);
                    let bowl = q * q;
                    let cell = &mut self.cells[idx];
                    // Already-compacted ground resists further compression slightly
                    let resistance = 1.0 - 0.35 * cell[1].clamp(0.0, 1.0);
                    let target_drop = depth * bowl * resistance;
                    let new_h = (cell[0] - target_drop).max(GROUND_DEFORM_MIN_HEIGHT_M);
                    let actual_drop = (cell[0] - new_h).max(0.0);
                    cell[0] = new_h;
                    total_displaced += actual_drop;

                    let comp_boost = if is_snow_or_mud { 0.60 } else { 0.38 };
                    let wet_boost = if is_snow_or_mud { 0.32 } else { 0.08 };
                    cell[1] = (cell[1] + comp_boost * bowl).clamp(0.0, 1.0);
                    cell[2] = (cell[2] + wet_boost * bowl).clamp(0.0, 1.0);
                    cell[3] = 0.0;
                } else if r < outer_radius {
                    let ring_t = (r - radius) / (outer_radius - radius);
                    let bell = (ring_t * PI).sin();
                    let base_w = bell * bell;
                    let dir_bias = if r > 1e-4 && speed_bias > 0.0 {
                        let dot_v = (dx / r) * vel_dir[0] + (dz / r) * vel_dir[1];
                        1.0 + speed_bias * dot_v.max(-0.5)
                    } else {
                        1.0
                    };
                    let w = (base_w * dir_bias).max(0.0);
                    if w > 1e-6 {
                        self.berm_scratch.push((idx, w));
                        berm_weight_sum += w;
                    }
                }
            }
        }

        // Pass 2: deposit exact displaced volume onto perimeter rim berm (mass-conserving).
        if total_displaced > 0.0 && berm_weight_sum > 1e-6 {
            let mut remaining = total_displaced;
            // Two redistribution passes guarantee mass conservation even if a berm cell hits cap.
            for _ in 0..2 {
                if remaining <= 1e-7 {
                    break;
                }
                let mut avail_weight = 0.0_f32;
                for &(idx, w) in &self.berm_scratch {
                    if self.cells[idx][0] < GROUND_DEFORM_MAX_HEIGHT_M - 1e-6 {
                        avail_weight += w;
                    }
                }
                if avail_weight <= 1e-6 {
                    break;
                }
                let mut deposited = 0.0_f32;
                for &(idx, w) in &self.berm_scratch {
                    let cell = &mut self.cells[idx];
                    let headroom = (GROUND_DEFORM_MAX_HEIGHT_M - cell[0]).max(0.0);
                    if headroom <= 1e-6 {
                        continue;
                    }
                    let share = remaining * (w / avail_weight);
                    let add = share.min(headroom);
                    cell[0] += add;
                    deposited += add;
                    // Displaced rim material is looser and freshly disturbed
                    if is_snow_or_mud {
                        cell[1] = (cell[1] * 0.85).clamp(0.0, 1.0);
                        cell[2] = (cell[2] + 0.10 * (w / avail_weight)).clamp(0.0, 1.0);
                    }
                    cell[3] = cell[3].min(0.5);
                }
                remaining = (remaining - deposited).max(0.0);
            }
        }

        if total_displaced > 0.0 || touched {
            self.dirty = true;
            self.active_cells = true;
            self.set_active_row_range(min_z, max_z);
            self.expand_dirty_z(min_z as u32, max_z as u32);
        }
        total_displaced
    }

    /// Advance ground relaxation, snow accumulation, wetness convergence, and puddle pooling.
    pub fn step_recovery(&mut self, dt: f32, weather_wetness: f32, snow_rate: f32) {
        let dt = dt.max(0.0);
        if dt <= 1e-6 {
            return;
        }
        let target_wet = weather_wetness.clamp(0.0, 1.0);
        let snow_add = snow_rate.max(0.0) * dt;
        let global_weather = snow_add > 0.0 || (target_wet - self.last_uniform_wet).abs() > 1e-4;
        // O(1) steady-state fast path once all cells have converged and weather is stationary.
        if !self.active_cells && !global_weather {
            return;
        }
        if global_weather {
            self.active_rows = [!0u64; 4];
        }

        let wet_blend = (dt * 0.35).clamp(0.0, 1.0);
        let snow_comp_blend = (snow_add * 3.0).clamp(0.0, 1.0);
        let comp_decay = (-0.015 * dt).exp();

        let dim = GROUND_DEFORM_GRID_DIM as usize;
        let mut any_changed = false;
        let mut min_dirty_z = u32::MAX;
        let mut max_dirty_z = 0u32;

        for word_idx in 0..4 {
            let mut word = self.active_rows[word_idx];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let gz = word_idx * 64 + bit;
                let row_start = gz * dim;
                let mut row_changed = false;
                let mut row_still_active = false;
                for cell in &mut self.cells[row_start..row_start + dim] {
                    let h = cell[0];
                    let comp = cell[1];
                    let wet = cell[2];
                    let age = cell[3];

                    if h == 0.0
                        && comp == 0.0
                        && snow_add == 0.0
                        && (wet - target_wet).abs() <= 1e-4
                        && age >= 600.0
                    {
                        if wet != target_wet {
                            cell[2] = target_wet;
                            row_changed = true;
                        }
                        continue;
                    }

                    // Dry uncompacted sand/grass relaxes faster; compacted mud/snow holds tracks longer.
                    let relax_rate = lerp_f32(0.055, 0.008, comp.clamp(0.0, 1.0))
                        * lerp_f32(1.0, 0.45, wet.clamp(0.0, 1.0));
                    let decay = (-relax_rate * dt).exp();
                    let mut new_h = h * decay;

                    // Snowfall accumulates evenly and gently fills depressed footprints via drift.
                    let mut new_comp = comp * comp_decay;
                    if snow_add > 0.0 {
                        let fill_bonus = if new_h < 0.0 {
                            (-new_h * 0.6).min(snow_add)
                        } else {
                            0.0
                        };
                        new_h = (new_h + snow_add + fill_bonus).clamp(
                            GROUND_DEFORM_MIN_HEIGHT_M,
                            GROUND_DEFORM_MAX_HEIGHT_M,
                        );
                        new_comp = lerp_f32(new_comp, 0.08, snow_comp_blend);
                    } else {
                        if new_h.abs() < 1e-5 {
                            new_h = 0.0;
                        }
                        if new_comp < 1e-4 {
                            new_comp = 0.0;
                        }
                    }
                    new_comp = new_comp.clamp(0.0, 1.0);

                    // Rain & dampness pool into depressed footprints/ruts.
                    let puddle_bonus = if new_h < -0.008 && target_wet > 0.15 {
                        ((-new_h) * 6.5 * target_wet).clamp(0.0, 0.65)
                    } else {
                        0.0
                    };
                    let desired_wet = (target_wet + puddle_bonus).clamp(0.0, 1.0);
                    let mut new_wet = lerp_f32(wet, desired_wet, wet_blend);
                    if puddle_bonus == 0.0 && (new_wet - target_wet).abs() < 1e-4 {
                        new_wet = target_wet;
                    }
                    let new_age = (age + dt).min(600.0);

                    if new_h != h || new_comp != comp || new_wet != wet || new_age != age {
                        cell[0] = new_h;
                        cell[1] = new_comp;
                        cell[2] = new_wet;
                        cell[3] = new_age;
                        row_changed = true;
                    }

                    if new_h != 0.0
                        || new_comp != 0.0
                        || (new_wet - target_wet).abs() > 1e-4
                        || new_age < 600.0
                    {
                        row_still_active = true;
                    }
                }
                if row_changed {
                    any_changed = true;
                    let z_u32 = gz as u32;
                    min_dirty_z = min_dirty_z.min(z_u32);
                    max_dirty_z = max_dirty_z.max(z_u32);
                }
                if !row_still_active {
                    self.clear_active_row(gz);
                }
            }
        }

        if any_changed {
            self.dirty = true;
            self.expand_dirty_z(min_dirty_z, max_dirty_z);
        }
        let any_still_active = self.any_active_row();
        self.active_cells = any_still_active;
        if !any_still_active && snow_add == 0.0 {
            self.last_uniform_wet = target_wet;
        }
    }

    /// Re-anchor the `256×256` window around `center_xz` whenever the camera/player moves farther
    /// than `snap_step_m`, shifting existing footprints cell-accurately in-place with zero heap
    /// allocation and without blurring.
    pub fn recenter_if_needed(&mut self, center_xz: [f32; 2], snap_step_m: f32) -> bool {
        let cur_cx = self.origin_xz[0] + 0.5 * self.size_xz[0];
        let cur_cz = self.origin_xz[1] + 0.5 * self.size_xz[1];
        let step = snap_step_m.max(1.0);
        let dx = center_xz[0] - cur_cx;
        let dz = center_xz[1] - cur_cz;
        if dx.abs() < step && dz.abs() < step {
            return false;
        }

        let dim = GROUND_DEFORM_GRID_DIM as isize;
        let cell_dx = self.size_xz[0] / (dim as f32);
        let cell_dz = self.size_xz[1] / (dim as f32);
        let shift_x = (dx / cell_dx).round() as isize;
        let shift_z = (dz / cell_dz).round() as isize;
        if shift_x == 0 && shift_z == 0 {
            return false;
        }

        const DEFAULT_CELL: [f32; 4] = [0.0, 0.0, 0.0, 600.0];
        let old_active_rows = self.active_rows;
        let mut new_active_rows = [0u64; 4];
        if shift_x.abs() >= dim || shift_z.abs() >= dim {
            self.cells.fill(DEFAULT_CELL);
            if self.last_uniform_wet.abs() > 1e-4 {
                new_active_rows = [!0u64; 4];
            }
        } else {
            let dim_u = dim as usize;
            let mut shift_row = |nz: isize| {
                let oz = nz + shift_z;
                let dst_row = (nz as usize) * dim_u;
                if oz < 0 || oz >= dim {
                    self.cells[dst_row..dst_row + dim_u].fill(DEFAULT_CELL);
                    if self.last_uniform_wet.abs() > 1e-4 {
                        let nz_u = nz as usize;
                        new_active_rows[nz_u >> 6] |= 1u64 << (nz_u & 63);
                    }
                    return;
                }
                let oz_u = oz as usize;
                if (old_active_rows[oz_u >> 6] & (1u64 << (oz_u & 63))) != 0 {
                    let nz_u = nz as usize;
                    new_active_rows[nz_u >> 6] |= 1u64 << (nz_u & 63);
                }
                let src_row = oz_u * dim_u;
                if shift_x >= 0 {
                    for nx in 0..dim {
                        let ox = nx + shift_x;
                        self.cells[dst_row + nx as usize] = if ox < dim {
                            self.cells[src_row + ox as usize]
                        } else {
                            if self.last_uniform_wet.abs() > 1e-4 {
                                let nz_u = nz as usize;
                                new_active_rows[nz_u >> 6] |= 1u64 << (nz_u & 63);
                            }
                            DEFAULT_CELL
                        };
                    }
                } else {
                    for nx in (0..dim).rev() {
                        let ox = nx + shift_x;
                        self.cells[dst_row + nx as usize] = if ox >= 0 {
                            self.cells[src_row + ox as usize]
                        } else {
                            if self.last_uniform_wet.abs() > 1e-4 {
                                let nz_u = nz as usize;
                                new_active_rows[nz_u >> 6] |= 1u64 << (nz_u & 63);
                            }
                            DEFAULT_CELL
                        };
                    }
                }
            };
            if shift_z >= 0 {
                for nz in 0..dim {
                    shift_row(nz);
                }
            } else {
                for nz in (0..dim).rev() {
                    shift_row(nz);
                }
            }
        }
        self.origin_xz[0] += (shift_x as f32) * cell_dx;
        self.origin_xz[1] += (shift_z as f32) * cell_dz;
        self.dirty = true;
        self.active_rows = new_active_rows;
        self.active_cells = self.any_active_row();
        self.dirty_z_range = Some((0, GROUND_DEFORM_GRID_DIM - 1));
        true
    }

    /// Upload ONLY the dirty Z-row band of CPU cells to the hardware `Rgba16Float` texture if dirty.
    /// Returns `true` if a texture write was issued.
    pub fn upload_if_dirty(&mut self, queue: &wgpu::Queue) -> bool {
        if !self.dirty {
            return false;
        }
        let max_row = GROUND_DEFORM_GRID_DIM - 1;
        let (z0, z1) = match self.dirty_z_range {
            Some((a, b)) if a <= b => (a.min(max_row), b.min(max_row)),
            _ => (0, max_row),
        };
        let dim = GROUND_DEFORM_GRID_DIM as usize;
        let row_count = (z1 - z0 + 1) as usize;
        let byte_count = row_count * dim * 8;
        self.upload_scratch.clear();
        if self.upload_scratch.capacity() < byte_count {
            self.upload_scratch
                .reserve(byte_count - self.upload_scratch.capacity());
        }
        let start_cell = (z0 as usize) * dim;
        let end_cell = ((z1 as usize) + 1) * dim;
        for cell in &self.cells[start_cell..end_cell] {
            self.upload_scratch
                .extend_from_slice(&f32_to_f16(cell[0]).to_le_bytes());
            self.upload_scratch
                .extend_from_slice(&f32_to_f16(cell[1]).to_le_bytes());
            self.upload_scratch
                .extend_from_slice(&f32_to_f16(cell[2]).to_le_bytes());
            self.upload_scratch
                .extend_from_slice(&f32_to_f16(cell[3]).to_le_bytes());
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: z0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &self.upload_scratch,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(GROUND_DEFORM_GRID_DIM * 8), // 256 * 8 = 2048 B (aligned)
                rows_per_image: Some(z1 - z0 + 1),
            },
            wgpu::Extent3d {
                width: GROUND_DEFORM_GRID_DIM,
                height: z1 - z0 + 1,
                depth_or_array_layers: 1,
            },
        );
        self.last_upload_bytes = byte_count;
        self.dirty = false;
        self.dirty_z_range = None;
        true
    }
}

// ============================================================================
// 2. GroundPbrTextureSet (6-Layer 512x512 Texture2DArray + Macro Mask + WGSL)
// ============================================================================

/// Number of UE 5.9 AutoLandscape PBR layers in [`GroundPbrTextureSet`].
pub const GROUND_PBR_LAYER_COUNT: u32 = 6;

/// Uniform texel resolution (`512×512`) of every layer and macro mask texture.
pub const GROUND_PBR_TEX_SIZE: u32 = 512;

/// Full mipmap chain count for `512×512` (`log2(512) + 1 = 10`).
pub const GROUND_PBR_MIP_LEVELS: u32 = 10;

/// Semantic indices of the 6 layers in [`GroundPbrTextureSet`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GroundPbrLayer {
    /// Layer 0: Coastal Sand (`sand_albedo`, `sand_normal`, `sand_disp`).
    CoastalSand = 0,
    /// Layer 1: Forest Meadow Grass (`forest_albedo` / `grass_albedo`, `forest_normal`).
    ForestMeadowGrass = 1,
    /// Layer 2: Brown Mud & Fallen Leaves (`mud_albedo`, `mud_normal`).
    BrownMudLeaves = 2,
    /// Layer 3: Leafy Stone Path (`path_albedo`, `path_normal`).
    LeafyStonePath = 3,
    /// Layer 4: Triplanar Cliff / Cave Rock (`cliff_albedo`, `cliff_normal`, `cliff_disp`).
    TriplanarCliffRock = 4,
    /// Layer 5: Alpine Snow / Cave Pebble Gravel (`snow_albedo`, `sandstone_albedo`).
    AlpineSnowCavePebble = 5,
}

/// GPU uniform block paired with [`GROUND_PBR_EVAL_WGSL`] (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GroundPbrUniforms {
    /// `[origin_x, origin_z, 1.0 / size_x, 1.0 / size_z]` from [`GroundDeformField::bounds_uniform`].
    pub deform_bounds: [f32; 4],
    /// `[water_level_y, snow_line_y, is_cave (0.0 or 1.0), weather_wetness (0..1)]`.
    pub biome_params: [f32; 4],
    /// `[uv_scale, pom_max_dist_m (25.0), pom_height_scale (0.045), triplanar_sharpness (4.0)]`.
    pub pom_uv_params: [f32; 4],
    /// `[cave_moss_strength, cave_puddle_strength, macro_contrast, deform_normal_strength]`.
    pub cave_tint_rough: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GroundPbrUniforms>() == 64);

impl Default for GroundPbrUniforms {
    fn default() -> Self {
        Self {
            deform_bounds: [-64.0, -64.0, 1.0 / 128.0, 1.0 / 128.0],
            biome_params: [0.0, 68.0, 0.0, 0.15],
            pom_uv_params: [0.22, 25.0, 0.045, 4.0],
            cave_tint_rough: [0.55, 0.65, 0.32, 2.2],
        }
    }
}

impl GroundPbrUniforms {
    /// Construct uniforms anchored to a live [`GroundDeformField`].
    #[must_use]
    pub fn from_deform(
        deform: &GroundDeformField,
        water_level_y: f32,
        snow_line_y: f32,
        is_cave: bool,
        weather_wetness: f32,
    ) -> Self {
        Self {
            deform_bounds: deform.bounds_uniform(),
            biome_params: [
                water_level_y,
                snow_line_y,
                if is_cave { 1.0 } else { 0.0 },
                weather_wetness.clamp(0.0, 1.0),
            ],
            ..Self::default()
        }
    }
}

/// Reusable WGSL helper evaluating height-blended 6-layer PBR terrain + close-range Parallax
/// Occlusion Mapping (POM within 25 m) + [`GroundDeformField`] footprints/berms + wet cavern mode.
///
/// Expected caller bindings (pass texture/sampler handles directly into `eval_ground_pbr`):
/// - `albedo_arr`: `texture_2d_array<f32>` (6 layers, `Rgba8UnormSrgb`)
/// - `norm_h_arr`: `texture_2d_array<f32>` (6 layers, `Rgba8Unorm`: RGB = normal, A = height)
/// - `macro_tex`: `texture_2d<f32>` (`R = GrassVsDirtMask`, `G = MacroVariation`, `B = micro_pebble`)
/// - `deform_tex`: `texture_2d<f32>` (`Rgba16Float`: `[height_delta, compaction, wetness, age]`)
/// Maximum storage buffers bound by any shader stage in `mst_ground_system` (WebGPU core limit is 8).
pub const MST_GROUND_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 4;

const _: () = assert!(MST_GROUND_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

pub const GROUND_PBR_EVAL_WGSL: &str = r#"
struct GroundPbrUniforms {
    deform_bounds: vec4<f32>,
    biome_params: vec4<f32>,
    pom_uv_params: vec4<f32>,
    cave_tint_rough: vec4<f32>,
};

struct GroundPbrSurface {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    ao: f32,
    wetness: f32,
    height_delta: f32,
};

fn ground_unpack_normal(enc: vec3<f32>) -> vec3<f32> {
    let n = enc * 2.0 - vec3<f32>(1.0, 1.0, 1.0);
    return normalize(vec3<f32>(n.x, n.y, max(n.z, 0.15)));
}

fn ground_height_weights_6(raw_w: array<f32, 6>, heights: array<f32, 6>, contrast: f32) -> array<f32, 6> {
    var max_h = -1e6;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let score = raw_w[i] + heights[i] * contrast;
        if (raw_w[i] > 1e-4 && score > max_h) {
            max_h = score;
        }
    }
    var out_w: array<f32, 6>;
    var sum_w = 0.0;
    let sharpness = 0.22;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let score = raw_w[i] + heights[i] * contrast;
        let w = select(0.0, max(score - (max_h - sharpness), 0.0) * raw_w[i], raw_w[i] > 1e-4);
        out_w[i] = w;
        sum_w = sum_w + w;
    }
    if (sum_w <= 1e-5) {
        out_w[1] = 1.0;
        return out_w;
    }
    let inv = 1.0 / sum_w;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        out_w[i] = out_w[i] * inv;
    }
    return out_w;
}

fn ground_pom_offset(
    base_uv: vec2<f32>,
    layer: i32,
    view_dir_ts: vec3<f32>,
    cam_dist: f32,
    pom_max_dist: f32,
    height_scale: f32,
    norm_h_arr: texture_2d_array<f32>,
    tex_samp: sampler,
) -> vec2<f32> {
    if (cam_dist >= pom_max_dist || height_scale <= 1e-4) {
        return base_uv;
    }
    let fade = clamp(1.0 - cam_dist / max(pom_max_dist, 1.0), 0.0, 1.0);
    let eff_scale = height_scale * fade * fade;
    let steps = 8;
    let layer_step = 1.0 / f32(steps);
    let p_dir = (view_dir_ts.xy / max(abs(view_dir_ts.z), 0.25)) * eff_scale;
    let delta_uv = p_dir * layer_step;

    var cur_uv = base_uv;
    var cur_depth = 0.0;
    var cur_h = 1.0 - textureSampleLevel(norm_h_arr, tex_samp, cur_uv, layer, 0.0).a;
    var prev_uv = cur_uv;
    var prev_h = cur_h;

    for (var s: i32 = 0; s < steps; s = s + 1) {
        if (cur_depth >= cur_h) {
            break;
        }
        prev_uv = cur_uv;
        prev_h = cur_h;
        cur_uv = cur_uv - delta_uv;
        cur_depth = cur_depth + layer_step;
        cur_h = 1.0 - textureSampleLevel(norm_h_arr, tex_samp, cur_uv, layer, 0.0).a;
    }

    let after_d = cur_h - cur_depth;
    let before_d = prev_h - (cur_depth - layer_step);
    let w = clamp(after_d / max(after_d - before_d, 1e-4), 0.0, 1.0);
    return mix(cur_uv, prev_uv, w);
}

fn eval_ground_pbr(
    world_pos: vec3<f32>,
    world_normal_in: vec3<f32>,
    camera_pos: vec3<f32>,
    u: GroundPbrUniforms,
    albedo_arr: texture_2d_array<f32>,
    norm_h_arr: texture_2d_array<f32>,
    macro_tex: texture_2d<f32>,
    deform_tex: texture_2d<f32>,
    tex_samp: sampler,
) -> GroundPbrSurface {
    let wn = normalize(world_normal_in);
    let to_cam = camera_pos - world_pos;
    let cam_dist = length(to_cam);
    let view_dir = to_cam / max(cam_dist, 1e-4);

    // 1. Sample GroundDeformField (footprints, raised rim berms, compaction, wetness)
    let deform_uv = (world_pos.xz - u.deform_bounds.xy) * u.deform_bounds.zw;
    let in_deform = deform_uv.x >= 0.0 && deform_uv.x <= 1.0 && deform_uv.y >= 0.0 && deform_uv.y <= 1.0;
    let deform = select(
        vec4<f32>(0.0, 0.0, 0.0, 600.0),
        textureSampleLevel(deform_tex, tex_samp, clamp(deform_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0),
        in_deform,
    );

    // Finite-difference footprint / berm normal perturbation
    var deform_normal_delta = vec3<f32>(0.0, 0.0, 0.0);
    if (in_deform) {
        let texel = 1.0 / 256.0;
        let h_px = textureSampleLevel(deform_tex, tex_samp, clamp(deform_uv + vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let h_nx = textureSampleLevel(deform_tex, tex_samp, clamp(deform_uv - vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let h_pz = textureSampleLevel(deform_tex, tex_samp, clamp(deform_uv + vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let h_nz = textureSampleLevel(deform_tex, tex_samp, clamp(deform_uv - vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        deform_normal_delta = vec3<f32>((h_nx - h_px) * u.cave_tint_rough.w, 0.0, (h_nz - h_pz) * u.cave_tint_rough.w);
    }

    // 2. Macro mask sampling (R = GrassVsDirt, G = MacroVariation, B = MicroPebble)
    let macro_s = textureSample(macro_tex, tex_samp, world_pos.xz * 0.014);
    let grass_vs_dirt = macro_s.r;
    let macro_var = macro_s.g;
    let micro_pebble = macro_s.b;

    // 3. Base biome layer weights (Outdoor AutoLandscape vs Cave Wet Cavern mode)
    let water_y = u.biome_params.x;
    let snow_y = u.biome_params.y;
    let is_cave = u.biome_params.z > 0.5;
    let slope = clamp(1.0 - wn.y, 0.0, 1.0);

    var raw_w: array<f32, 6>;
    if (is_cave) {
        // Cave mode: wet dark cavern mud (2), mossy leafy stone path (3), triplanar cave rock (4), cave pebbles (5)
        let cliff_w = smoothstep(0.24, 0.55, slope);
        let floor_w = 1.0 - cliff_w;
        let mud_w = floor_w * (0.42 + 0.30 * (1.0 - grass_vs_dirt));
        let path_w = floor_w * (0.28 + 0.25 * macro_var);
        let pebble_w = floor_w * (0.30 + 0.35 * micro_pebble);
        raw_w[0] = 0.0; // Never coastal tan sand inside caves
        raw_w[1] = floor_w * 0.16 * u.cave_tint_rough.x * grass_vs_dirt; // Damp cave moss accents
        raw_w[2] = mud_w;
        raw_w[3] = path_w;
        raw_w[4] = cliff_w + floor_w * 0.12;
        raw_w[5] = pebble_w;
    } else {
        let sand_w = 1.0 - smoothstep(water_y + 0.4, water_y + 4.8, world_pos.y);
        let cliff_w = smoothstep(0.28, 0.62, slope);
        let snow_base = smoothstep(snow_y - 6.0, snow_y + 8.0, world_pos.y) * (1.0 - cliff_w * 0.65);
        let snow_deform = smoothstep(0.03, 0.18, deform.r);
        let snow_w = clamp(max(snow_base, snow_deform), 0.0, 1.0);
        let flat_land = max(1.0 - cliff_w, 0.0) * (1.0 - sand_w) * (1.0 - snow_w);
        let path_mask = smoothstep(0.62, 0.85, macro_var) * (1.0 - smoothstep(0.08, 0.22, slope));
        let grass_w = flat_land * smoothstep(0.30, 0.72, grass_vs_dirt) * (1.0 - path_mask * 0.75);
        let mud_w = flat_land * (1.0 - smoothstep(0.30, 0.72, grass_vs_dirt)) * (1.0 - path_mask * 0.6);
        raw_w[0] = sand_w * (1.0 - cliff_w * 0.8);
        raw_w[1] = grass_w;
        raw_w[2] = mud_w;
        raw_w[3] = flat_land * path_mask;
        raw_w[4] = cliff_w;
        raw_w[5] = snow_w;
    }

    // Determine dominant planar layer for close-range POM (< 25 m)
    var dom_layer: i32 = 1;
    var dom_w: f32 = -1.0;
    for (var i: i32 = 0; i < 6; i = i + 1) {
        if (raw_w[i] > dom_w) {
            dom_w = raw_w[i];
            dom_layer = i;
        }
    }

    // Build ground tangent basis for POM and normal perturbation
    let tangent = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), wn) + vec3<f32>(1e-4, 0.0, 0.0));
    let bitangent = normalize(cross(wn, tangent));
    let view_ts = vec3<f32>(dot(view_dir, tangent), dot(view_dir, bitangent), dot(view_dir, wn));

    let base_uv = world_pos.xz * u.pom_uv_params.x;
    let pom_uv = ground_pom_offset(
        base_uv,
        dom_layer,
        view_ts,
        cam_dist,
        u.pom_uv_params.y,
        u.pom_uv_params.z,
        norm_h_arr,
        tex_samp,
    );

    // 4. Sample all 6 layers (Layer 4 uses true triplanar projection for vertical cliffs/cave walls)
    var albedos: array<vec3<f32>, 6>;
    var normals_ts: array<vec3<f32>, 6>;
    var heights: array<f32, 6>;

    for (var i: i32 = 0; i < 6; i = i + 1) {
        if (i == 4) {
            let tri_w = pow(abs(wn), vec3<f32>(u.pom_uv_params.w));
            let tri_n = tri_w / max(tri_w.x + tri_w.y + tri_w.z, 1e-4);
            let uv_x = world_pos.zy * u.pom_uv_params.x * 0.85;
            let uv_y = pom_uv * 0.85;
            let uv_z = world_pos.xy * u.pom_uv_params.x * 0.85;
            let a_x = textureSample(albedo_arr, tex_samp, uv_x, 4).rgb;
            let a_y = textureSample(albedo_arr, tex_samp, uv_y, 4).rgb;
            let a_z = textureSample(albedo_arr, tex_samp, uv_z, 4).rgb;
            let nh_x = textureSample(norm_h_arr, tex_samp, uv_x, 4);
            let nh_y = textureSample(norm_h_arr, tex_samp, uv_y, 4);
            let nh_z = textureSample(norm_h_arr, tex_samp, uv_z, 4);
            albedos[4] = a_x * tri_n.x + a_y * tri_n.y + a_z * tri_n.z;
            normals_ts[4] = normalize(
                ground_unpack_normal(nh_x.rgb) * tri_n.x
                + ground_unpack_normal(nh_y.rgb) * tri_n.y
                + ground_unpack_normal(nh_z.rgb) * tri_n.z
            );
            heights[4] = nh_x.a * tri_n.x + nh_y.a * tri_n.y + nh_z.a * tri_n.z;
        } else {
            albedos[i] = textureSample(albedo_arr, tex_samp, pom_uv, i).rgb;
            let nh = textureSample(norm_h_arr, tex_samp, pom_uv, i);
            normals_ts[i] = ground_unpack_normal(nh.rgb);
            heights[i] = nh.a;
        }
    }

    // In cave mode, re-tint Layer 5 from alpine snow into dark wet basalt cave pebbles
    if (is_cave) {
        albedos[5] = albedos[5] * vec3<f32>(0.24, 0.26, 0.29);
        albedos[1] = albedos[1] * vec3<f32>(0.55, 0.72, 0.48);
    }

    let w = ground_height_weights_6(raw_w, heights, 0.65);

    var blend_albedo = vec3<f32>(0.0);
    var blend_nts = vec3<f32>(0.0);
    var blend_h = 0.0;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        blend_albedo = blend_albedo + albedos[i] * w[i];
        blend_nts = blend_nts + normals_ts[i] * w[i];
        blend_h = blend_h + heights[i] * w[i];
    }

    // Macro variation breaks up tiling over large distances
    let macro_tint = mix(1.0 - u.cave_tint_rough.z, 1.0 + u.cave_tint_rough.z * 0.75, macro_var);
    blend_albedo = blend_albedo * macro_tint;

    // Compaction & wetness darkening + smooth puddle sheen
    let cave_wet_floor = select(0.0, u.cave_tint_rough.y * (0.45 + 0.55 * (1.0 - slope)), is_cave);
    let total_wet = clamp(max(max(u.biome_params.w, deform.b), cave_wet_floor), 0.0, 1.0);
    let compact_darken = 1.0 - 0.24 * deform.g;
    let wet_darken = mix(1.0, 0.52, total_wet);
    blend_albedo = blend_albedo * compact_darken * wet_darken;

    let base_rough = w[0] * 0.86 + w[1] * 0.78 + w[2] * 0.74 + w[3] * 0.72 + w[4] * 0.82 + w[5] * select(0.68, 0.46, is_cave);
    let final_rough = mix(base_rough, 0.10, total_wet * total_wet);

    let nts = normalize(blend_nts);
    let world_n_detail = normalize(
        tangent * nts.x + bitangent * nts.y + wn * nts.z + deform_normal_delta
    );
    // Standing puddles flatten micro-normal to mirror-flat water plane
    let puddle_flat = smoothstep(0.62, 0.92, total_wet) * (1.0 - slope);
    let final_n = normalize(mix(world_n_detail, vec3<f32>(0.0, 1.0, 0.0), puddle_flat * 0.85));

    let ao = clamp(0.65 + 0.35 * blend_h - 0.22 * max(-deform.r * 4.0, 0.0), 0.25, 1.0);

    var out: GroundPbrSurface;
    out.albedo = blend_albedo;
    out.normal = final_n;
    out.roughness = clamp(final_rough, 0.06, 0.98);
    out.ao = ao;
    out.wetness = total_wet;
    out.height_delta = deform.r;
    return out;
}
"#;

/// Decoded and GPU-resident 6-layer `512×512` AutoLandscape `Texture2DArray` + macro mask set.
#[derive(Debug)]
pub struct GroundPbrTextureSet {
    albedo_array: wgpu::Texture,
    albedo_array_view: wgpu::TextureView,
    normal_height_array: wgpu::Texture,
    normal_height_array_view: wgpu::TextureView,
    macro_mask: wgpu::Texture,
    macro_mask_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    loaded_png_layers: [bool; 6],
    loaded_png_count: usize,
    layer_luma_stddev: [f32; 6],
}

impl GroundPbrTextureSet {
    /// Build immediately from high-frequency tileable procedural micro-detail layers (no disk I/O).
    #[must_use]
    pub fn procedural_default(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::build_procedural(device, queue)
    }

    fn build_procedural(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = GROUND_PBR_TEX_SIZE;
        let mips = GROUND_PBR_MIP_LEVELS;

        let albedo_array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_ground_pbr_albedo_array"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: GROUND_PBR_LAYER_COUNT,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let albedo_array_view = albedo_array.create_view(&wgpu::TextureViewDescriptor {
            label: Some("mst_ground_pbr_albedo_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let normal_height_array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_ground_pbr_normal_height_array"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: GROUND_PBR_LAYER_COUNT,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let normal_height_array_view =
            normal_height_array.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mst_ground_pbr_normal_height_array_view"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });

        let macro_mask = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_ground_pbr_macro_mask"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let macro_mask_view = macro_mask.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mst_ground_pbr_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });


        let mut loaded_png_layers = [false; 6];
        let mut loaded_png_count = 0usize;
        let mut layer_luma_stddev = [0.0_f32; 6];

        for layer_idx in 0..GROUND_PBR_LAYER_COUNT as usize {
            let png_alb: Option<Vec<u8>> = None;
            let png_norm: Option<Vec<u8>> = None;
            let png_disp: Option<Vec<u8>> = None;

            if png_alb.is_some() {
                loaded_png_layers[layer_idx] = true;
                loaded_png_count += 1;
            }
            if png_norm.is_some() {
                loaded_png_count += 1;
            }
            if png_disp.is_some() {
                loaded_png_count += 1;
            }

            let (proc_alb, proc_nh) = if png_alb.is_none() || (png_norm.is_none() && png_disp.is_none()) {
                generate_procedural_ground_layer(layer_idx, size)
            } else {
                (Vec::new(), Vec::new())
            };

            let albedo_base = png_alb.unwrap_or(proc_alb);
            layer_luma_stddev[layer_idx] = compute_rgba_luma_stddev(&albedo_base);

            let nh_base = compose_normal_height_rgba8(
                size,
                png_norm.as_deref(),
                png_disp.as_deref(),
                &albedo_base,
                if proc_nh.is_empty() { None } else { Some(&proc_nh) },
            );

            upload_rgba8_layer_with_mips(
                queue,
                &albedo_array,
                layer_idx as u32,
                size,
                albedo_base,
                MipKind::SrgbAlbedo,
            );
            upload_rgba8_layer_with_mips(
                queue,
                &normal_height_array,
                layer_idx as u32,
                size,
                nh_base,
                MipKind::NormalHeight,
            );
        }

        // Macro mask texture: R = GrassVsDirtMask, G = MacroVariation, B = micro_pebble_noise, A = 1.0
        let macro_r: Option<Vec<u8>> = None;
        let macro_g: Option<Vec<u8>> = None;
        let macro_b: Option<Vec<u8>> = None;
        loaded_png_count += usize::from(macro_r.is_some())
            + usize::from(macro_g.is_some())
            + usize::from(macro_b.is_some());

        let macro_base = build_macro_mask_rgba8(
            size,
            macro_r.as_deref(),
            macro_g.as_deref(),
            macro_b.as_deref(),
        );
        upload_rgba8_layer_with_mips(queue, &macro_mask, 0, size, macro_base, MipKind::Linear);

        Self {
            albedo_array,
            albedo_array_view,
            normal_height_array,
            normal_height_array_view,
            macro_mask,
            macro_mask_view,
            sampler,
            loaded_png_layers,
            loaded_png_count,
            layer_luma_stddev,
        }
    }

    /// 6-layer `512×512` `Rgba8UnormSrgb` albedo `Texture2DArray` view.
    #[inline]
    #[must_use]
    pub fn albedo_array_view(&self) -> &wgpu::TextureView {
        &self.albedo_array_view
    }

    /// 6-layer `512×512` `Rgba8Unorm` normal (RGB) + height/displacement (A) `Texture2DArray` view.
    #[inline]
    #[must_use]
    pub fn normal_height_array_view(&self) -> &wgpu::TextureView {
        &self.normal_height_array_view
    }

    /// `512×512` `Rgba8Unorm` macro mask view (`R = GrassVsDirt`, `G = MacroVariation`, `B = Pebble`).
    #[inline]
    #[must_use]
    pub fn macro_mask_view(&self) -> &wgpu::TextureView {
        &self.macro_mask_view
    }

    /// Anisotropic trilinear repeat sampler shared by all ground PBR textures.
    #[inline]
    #[must_use]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Underlying `Texture2DArray` for albedo layers.
    #[inline]
    #[must_use]
    pub fn albedo_array_texture(&self) -> &wgpu::Texture {
        &self.albedo_array
    }

    /// Underlying `Texture2DArray` for normal+height layers.
    #[inline]
    #[must_use]
    pub fn normal_height_array_texture(&self) -> &wgpu::Texture {
        &self.normal_height_array
    }

    /// Underlying `512×512` macro mask texture.
    #[inline]
    #[must_use]
    pub fn macro_mask_texture(&self) -> &wgpu::Texture {
        &self.macro_mask
    }

    /// Flags indicating which of the 6 layers decoded their albedo from an on-disk PNG.
    #[inline]
    #[must_use]
    pub fn loaded_png_layers(&self) -> [bool; 6] {
        self.loaded_png_layers
    }

    /// Always 0 in this port: every layer is procedural.
    #[inline]
    #[must_use]
    pub fn loaded_png_count(&self) -> usize {
        self.loaded_png_count
    }

    /// Luminance standard deviation of each layer's `512×512` albedo (guarantees micro-detail, never flat).
    #[inline]
    #[must_use]
    pub fn layer_luma_stddev(&self) -> [f32; 6] {
        self.layer_luma_stddev
    }
}

#[derive(Clone, Copy)]
enum MipKind {
    SrgbAlbedo,
    NormalHeight,
    Linear,
}

fn compute_rgba_luma_stddev(rgba: &[u8]) -> f32 {
    let count = (rgba.len() / 4).max(1) as f64;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for px in rgba.chunks_exact(4) {
        let y = (0.2126 * (px[0] as f64) + 0.7152 * (px[1] as f64) + 0.0722 * (px[2] as f64))
            / 255.0;
        sum += y;
        sum_sq += y * y;
    }
    let mean = sum / count;
    let var = (sum_sq / count - mean * mean).max(0.0);
    var.sqrt() as f32
}

/// High-frequency tileable procedural micro-detail generator for the 6 AutoLandscape layers.
/// Returns `(albedo_rgba8_srgb, normal_height_rgba8)`.
fn generate_procedural_ground_layer(layer_idx: usize, size: u32) -> (Vec<u8>, Vec<u8>) {
    let n = (size as usize) * (size as usize);
    let mut albedo = vec![0u8; n * 4];
    let mut height_f = vec![0.5_f32; n];
    let inv = 1.0 / (size as f32);

    for py in 0..size {
        let v = (py as f32) * inv;
        for px in 0..size {
            let u = (px as f32) * inv;
            let idx = (py as usize) * (size as usize) + (px as usize);

            let (rgb, h) = match layer_idx {
                // 0: Coastal Sand (wind-rippled dunes + sparkling quartz/shell micro-grains)
                0 => {
                    let warp = tileable_fbm(u, v, 8, 3, 101) * 0.35;
                    let ripple = 0.5 + 0.5 * ((v * 14.0 + u * 2.0 + warp * 2.5) * TAU).sin();
                    let grain = tileable_value_noise(u, v, 128, 137);
                    let micro = tileable_value_noise(u, v, 256, 173);
                    let h = (0.35 * ripple + 0.40 * grain + 0.25 * micro).clamp(0.0, 1.0);
                    let base_r = lerp_f32(0.58, 0.78, h);
                    let base_g = lerp_f32(0.50, 0.69, h);
                    let base_b = lerp_f32(0.36, 0.52, h);
                    let speckle = if micro > 0.86 { 0.08 } else if micro < 0.14 { -0.07 } else { 0.0 };
                    ([base_r + speckle, base_g + speckle * 0.9, base_b + speckle * 0.7], h)
                }
                // 1: Forest Meadow Grass (crisp tufted grass blades, clover highlights, deep soil root cavities)
                1 => {
                    let macro_g = tileable_fbm(u, v, 8, 3, 211);
                    let blades_raw = tileable_fbm(u * 2.0, v, 32, 3, 251);
                    let (tuft_d, tuft_edge) = tileable_worley(u, v, 28, 277);
                    let micro = tileable_value_noise(u, v, 128, 293);
                    let blades = smoothstep01((blades_raw - 0.24) / 0.52);
                    let tuft = smoothstep01(tuft_edge * 5.0) * (1.0 - tuft_d * 0.55);
                    let h = (0.25 * macro_g + 0.35 * blades + 0.25 * tuft + 0.15 * micro).clamp(0.0, 1.0);
                    let contrast_h = smoothstep01((h - 0.22) / 0.56);
                    let dry = smoothstep01((macro_g - 0.52) * 3.0);
                    let r = lerp_f32(lerp_f32(0.07, 0.34, contrast_h), 0.44, dry * 0.45);
                    let g = lerp_f32(lerp_f32(0.14, 0.54, contrast_h), 0.48, dry * 0.35);
                    let b = lerp_f32(lerp_f32(0.05, 0.19, contrast_h), 0.14, dry * 0.30);
                    ([r, g, b], h)
                }
                // 2: Brown Mud & Fallen Leaves (clumped dark loam + crisp russet leaf litter)
                2 => {
                    let loam = tileable_fbm(u, v, 12, 4, 307);
                    let (leaf_d, leaf_edge) = tileable_worley(u, v, 18, 349);
                    let grit = tileable_value_noise(u, v, 128, 389);
                    let leaf_mask = smoothstep01((0.36 - leaf_d) * 5.0) * smoothstep01(leaf_edge * 6.0);
                    let h = (0.50 * loam + 0.30 * grit + 0.28 * leaf_mask).clamp(0.0, 1.0);
                    let mud_r = lerp_f32(0.14, 0.28, loam);
                    let mud_g = lerp_f32(0.10, 0.20, loam);
                    let mud_b = lerp_f32(0.07, 0.13, loam);
                    let leaf_tint = tileable_value_noise(u, v, 16, 401);
                    let lr = lerp_f32(0.36, 0.49, leaf_tint);
                    let lg = lerp_f32(0.21, 0.30, leaf_tint);
                    let lb = lerp_f32(0.09, 0.14, leaf_tint);
                    (
                        [
                            lerp_f32(mud_r, lr, leaf_mask * 0.72),
                            lerp_f32(mud_g, lg, leaf_mask * 0.72),
                            lerp_f32(mud_b, lb, leaf_mask * 0.72),
                        ],
                        h,
                    )
                }
                // 3: Leafy Stone Path (worn cobblestones + dark mossy mortar crevices)
                3 => {
                    let (c_d, c_edge) = tileable_worley(u, v, 10, 461);
                    let stone_mask = smoothstep01((c_edge - 0.05) * 9.0);
                    let chip = tileable_fbm(u, v, 24, 3, 499);
                    let grit = tileable_value_noise(u, v, 128, 541);
                    let h = lerp_f32(
                        0.15 + 0.15 * chip,
                        0.55 + 0.35 * (1.0 - c_d * 0.6) + 0.10 * grit,
                        stone_mask,
                    )
                    .clamp(0.0, 1.0);
                    let stone_v = lerp_f32(0.32, 0.56, 0.55 * chip + 0.45 * grit);
                    let moss_r = 0.16 + 0.08 * chip;
                    let moss_g = 0.24 + 0.11 * chip;
                    let moss_b = 0.11 + 0.05 * chip;
                    (
                        [
                            lerp_f32(moss_r, stone_v * 0.98, stone_mask),
                            lerp_f32(moss_g, stone_v * 0.96, stone_mask),
                            lerp_f32(moss_b, stone_v * 0.92, stone_mask),
                        ],
                        h,
                    )
                }
                // 4: Triplanar Cliff / Cave Rock (stratified sedimentary fractures + sharp crevices)
                4 => {
                    let strata = 0.5
                        + 0.5
                            * ((v * 10.0 + tileable_fbm(u, v, 8, 3, 601) * 1.4) * TAU).sin();
                    let (_, crack_edge) = tileable_worley(u, v, 8, 647);
                    let crack = smoothstep01(crack_edge * 8.5);
                    let rough = tileable_fbm(u, v, 24, 4, 683);
                    let micro = tileable_value_noise(u, v, 128, 727);
                    let h = (crack * (0.35 * strata + 0.40 * rough + 0.25 * micro)).clamp(0.0, 1.0);
                    let base = lerp_f32(0.14, 0.44, h);
                    ([base * 0.96, base * 0.97, base * 1.02], h)
                }
                // 5: Alpine Snow / Cave Pebble Gravel (crystalline drifts + faceted pebble micro-detail)
                _ => {
                    let drift = tileable_fbm(u, v, 8, 3, 809);
                    let (peb_d, peb_edge) = tileable_worley(u, v, 22, 853);
                    let sparkle = tileable_value_noise(u, v, 192, 887);
                    let peb = smoothstep01(peb_edge * 6.0) * (1.0 - peb_d * 0.45);
                    let h = (0.42 * drift + 0.40 * peb + 0.18 * sparkle).clamp(0.0, 1.0);
                    let hi = lerp_f32(0.70, 0.94, h);
                    let glint = if sparkle > 0.92 { 0.06 } else { 0.0 };
                    ([hi * 0.95 + glint, hi * 0.98 + glint, (hi * 1.03 + glint).min(1.0)], h)
                }
            };

            height_f[idx] = h;
            let o = idx * 4;
            albedo[o] = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            albedo[o + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            albedo[o + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            albedo[o + 3] = 255;
        }
    }

    let nh = height_field_to_normal_height_rgba8(&height_f, size, 3.2);
    (albedo, nh)
}

fn height_field_to_normal_height_rgba8(heights: &[f32], size: u32, strength: f32) -> Vec<u8> {
    let s = size as usize;
    let mut out = vec![0u8; s * s * 4];
    for y in 0..s {
        let ym = (y + s - 1) % s;
        let yp = (y + 1) % s;
        for x in 0..s {
            let xm = (x + s - 1) % s;
            let xp = (x + 1) % s;
            let h_l = heights[y * s + xm];
            let h_r = heights[y * s + xp];
            let h_d = heights[ym * s + x];
            let h_u = heights[yp * s + x];
            let n = Vec3::new((h_l - h_r) * strength, (h_d - h_u) * strength, 1.0).normalize();
            let o = (y * s + x) * 4;
            out[o] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 3] = (heights[y * s + x].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

fn compose_normal_height_rgba8(
    size: u32,
    png_norm: Option<&[u8]>,
    png_disp: Option<&[u8]>,
    albedo: &[u8],
    proc_nh: Option<&[u8]>,
) -> Vec<u8> {
    let n = (size as usize) * (size as usize);
    if png_norm.is_none() && png_disp.is_none() {
        if let Some(p) = proc_nh {
            return p.to_vec();
        }
    }

    // Derive height from disp PNG if present, otherwise from albedo luminance
    let heights: Vec<f32> = if let Some(disp) = png_disp {
        disp.chunks_exact(4).map(|p| (p[0] as f32) / 255.0).collect()
    } else if let Some(p) = proc_nh {
        p.chunks_exact(4).map(|c| (c[3] as f32) / 255.0).collect()
    } else {
        albedo
            .chunks_exact(4)
            .map(|p| {
                (0.299 * (p[0] as f32) + 0.587 * (p[1] as f32) + 0.114 * (p[2] as f32)) / 255.0
            })
            .collect()
    };

    let derived = if png_norm.is_none() {
        Some(height_field_to_normal_height_rgba8(&heights, size, 2.8))
    } else {
        None
    };

    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let o = i * 4;
        if let Some(norm) = png_norm {
            out[o] = norm[o];
            out[o + 1] = norm[o + 1];
            out[o + 2] = norm[o + 2];
        } else if let Some(ref d) = derived {
            out[o] = d[o];
            out[o + 1] = d[o + 1];
            out[o + 2] = d[o + 2];
        }
        out[o + 3] = (heights[i].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    out
}

fn build_macro_mask_rgba8(
    size: u32,
    r_src: Option<&[u8]>,
    g_src: Option<&[u8]>,
    b_src: Option<&[u8]>,
) -> Vec<u8> {
    let n = (size as usize) * (size as usize);
    let mut out = vec![0u8; n * 4];
    let inv = 1.0 / (size as f32);

    for py in 0..size {
        let v = (py as f32) * inv;
        for px in 0..size {
            let u = (px as f32) * inv;
            let idx = (py as usize) * (size as usize) + (px as usize);
            let o = idx * 4;

            let r = if let Some(src) = r_src {
                src[o]
            } else {
                let gvd = tileable_fbm(u, v, 6, 4, 911);
                (gvd.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let g = if let Some(src) = g_src {
                src[o]
            } else {
                let mv = tileable_fbm(u, v, 4, 4, 953);
                (mv.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let b = if let Some(src) = b_src {
                src[o]
            } else {
                let (d, edge) = tileable_worley(u, v, 32, 991);
                let peb = (1.0 - d) * smoothstep01(edge * 5.0);
                (peb.clamp(0.0, 1.0) * 255.0).round() as u8
            };

            out[o] = r;
            out[o + 1] = g;
            out[o + 2] = b;
            out[o + 3] = 255;
        }
    }
    out
}

fn downsample_rgba8_mip(src: &[u8], w: u32, h: u32, kind: MipKind) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw as usize) * (nh as usize) * 4];

    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let dst_o = ((y * nw + x) as usize) * 4;

            match kind {
                MipKind::SrgbAlbedo => {
                    let mut sum = [0.0_f32; 4];
                    for (cx, cy) in coords {
                        let o = ((cy * w + cx) as usize) * 4;
                        sum[0] += srgb_u8_to_linear(src[o]);
                        sum[1] += srgb_u8_to_linear(src[o + 1]);
                        sum[2] += srgb_u8_to_linear(src[o + 2]);
                        sum[3] += (src[o + 3] as f32) / 255.0;
                    }
                    dst[dst_o] = linear_to_srgb_u8(sum[0] * 0.25);
                    dst[dst_o + 1] = linear_to_srgb_u8(sum[1] * 0.25);
                    dst[dst_o + 2] = linear_to_srgb_u8(sum[2] * 0.25);
                    dst[dst_o + 3] = ((sum[3] * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                MipKind::NormalHeight => {
                    let mut n_sum = Vec3::ZERO;
                    let mut h_sum = 0.0_f32;
                    for (cx, cy) in coords {
                        let o = ((cy * w + cx) as usize) * 4;
                        let nx = (src[o] as f32) / 127.5 - 1.0;
                        let ny = (src[o + 1] as f32) / 127.5 - 1.0;
                        let nz = (src[o + 2] as f32) / 127.5 - 1.0;
                        n_sum += Vec3::new(nx, ny, nz);
                        h_sum += src[o + 3] as f32;
                    }
                    let n = if n_sum.length_squared() > 1e-6 {
                        n_sum.normalize()
                    } else {
                        Vec3::Z
                    };
                    dst[dst_o] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[dst_o + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[dst_o + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[dst_o + 3] = (h_sum * 0.25).round().clamp(0.0, 255.0) as u8;
                }
                MipKind::Linear => {
                    let mut sum = [0u32; 4];
                    for (cx, cy) in coords {
                        let o = ((cy * w + cx) as usize) * 4;
                        for ch in 0..4 {
                            sum[ch] += src[o + ch] as u32;
                        }
                    }
                    for ch in 0..4 {
                        dst[dst_o + ch] = ((sum[ch] + 2) / 4) as u8;
                    }
                }
            }
        }
    }
    (dst, nw, nh)
}

fn upload_rgba8_layer_with_mips(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    array_layer: u32,
    base_size: u32,
    mut cur_data: Vec<u8>,
    kind: MipKind,
) {
    let mut w = base_size;
    let mut h = base_size;
    for mip in 0..GROUND_PBR_MIP_LEVELS {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: array_layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &cur_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < GROUND_PBR_MIP_LEVELS {
            let (next, nw, nh) = downsample_rgba8_mip(&cur_data, w, h, kind);
            cur_data = next;
            w = nw;
            h = nh;
        }
    }
}

// ============================================================================
// 3. GroundFoliageScatterGpu (Blue-Noise Scatter + GpuFoliageCuller + Trample)
// ============================================================================

/// Number of supported ground scatter species.
pub const GROUND_FOLIAGE_SPECIES_COUNT: usize = 4;

/// Maximum simultaneous radial trample spheres bending grass (hero feet, vehicle wheels).
pub const MAX_TRAMPLE_SPHERES: usize = 8;

/// Semantic ground scatter species slots for [`GroundFoliageScatterGpu`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GroundFoliageSpecies {
    /// Lush meadow / woodland grass tufts.
    GrassPatch = 0,
    /// Forest floor debris, bracken, and cave ferns.
    ForestFernDebris = 1,
    /// Sunlit wildflowers & forest blossoms.
    Wildflower = 2,
    /// Small ground rock & wet cave pebble clusters (zero wind/trample bend).
    PebbleCluster = 3,
}

impl GroundFoliageSpecies {
    /// All four species in canonical index order `0..4`.
    pub const ALL: [Self; GROUND_FOLIAGE_SPECIES_COUNT] = [
        Self::GrassPatch,
        Self::ForestFernDebris,
        Self::Wildflower,
        Self::PebbleCluster,
    ];

    /// Index in `0..4`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// 32-byte interleaved vertex for real extracted `.fpm` or procedural ground foliage meshes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GroundFoliageVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<GroundFoliageVertex>() == 32);

impl GroundFoliageVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 3] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x2,
        },
    ];

    /// Vertex buffer layout (locations 0 = pos, 1 = normal, 2 = uv).
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

/// Configuration for deterministic blue-noise / hashed Poisson ground scatter generation.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundScatterConfig {
    /// World-space minimum `(x, z)` corner in meters.
    pub bounds_min_xz: [f32; 2],
    /// World-space maximum `(x, z)` corner in meters.
    pub bounds_max_xz: [f32; 2],
    /// Water surface height `Y` in meters (grass/flowers stay above shoreline; pebbles tolerate shallow wet zones).
    pub water_level_y: f32,
    /// Cave biome toggle (shifts mix toward cave ferns, moss debris, and wet pebbles).
    pub is_cave: bool,
    /// Target total scatter count (typically `40_000..=180_000`).
    pub target_count: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Relative species weights `[Grass, FernDebris, Wildflower, Pebble]`.
    pub species_weights: [f32; GROUND_FOLIAGE_SPECIES_COUNT],
    /// Minimum surface `normal.y` for botanical scatter (`0.72` ≈ 44° slope limit).
    pub max_slope_cos: f32,
}

impl Default for GroundScatterConfig {
    fn default() -> Self {
        Self {
            bounds_min_xz: [-120.0, -120.0],
            bounds_max_xz: [120.0, 120.0],
            water_level_y: 0.0,
            is_cave: false,
            target_count: 60_000,
            seed: 0x5EED_F011_A6E0_2026,
            species_weights: [0.58, 0.16, 0.14, 0.12],
            max_slope_cos: 0.72,
        }
    }
}

impl GroundScatterConfig {
    /// Preset tuned for dark wet cavern floors (abundant ferns, damp debris, and cave pebbles).
    #[must_use]
    pub fn cave_preset(
        bounds_min_xz: [f32; 2],
        bounds_max_xz: [f32; 2],
        water_level_y: f32,
        target_count: usize,
    ) -> Self {
        Self {
            bounds_min_xz,
            bounds_max_xz,
            water_level_y,
            is_cave: true,
            target_count,
            species_weights: [0.10, 0.38, 0.04, 0.48],
            max_slope_cos: 0.64,
            ..Self::default()
        }
    }
}

/// Generated per-species [`GpuFoliageInstance`] arrays ready for [`GroundFoliageScatterGpu`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroundScatterSet {
    pub per_species: [Vec<GpuFoliageInstance>; GROUND_FOLIAGE_SPECIES_COUNT],
}

impl GroundScatterSet {
    /// Total instances across all 4 species.
    #[must_use]
    pub fn total_instances(&self) -> usize {
        self.per_species.iter().map(Vec::len).sum()
    }

    /// Instance counts `[grass, fern_debris, wildflower, pebble]`.
    #[must_use]
    pub fn species_counts(&self) -> [usize; GROUND_FOLIAGE_SPECIES_COUNT] {
        [
            self.per_species[0].len(),
            self.per_species[1].len(),
            self.per_species[2].len(),
            self.per_species[3].len(),
        ]
    }
}

/// Deterministic blue-noise / stratified hashed Poisson scatter generator.
///
/// Uses an R2-jittered stratified grid with golden-ratio sub-cell blue-noise offsets and low-frequency
/// clumping modulation so grass, ferns, wildflowers, and pebbles distribute organically in `O(N)`
/// time with zero grid artifacts.
#[must_use]
pub fn generate_ground_scatter<F>(
    config: &GroundScatterConfig,
    height_normal_sampler: F,
) -> GroundScatterSet
where
    F: Fn(f32, f32) -> (f32, Vec3),
{
    let mut out = GroundScatterSet::default();
    if config.target_count == 0 {
        return out;
    }

    let min_x = config.bounds_min_xz[0].min(config.bounds_max_xz[0]);
    let max_x = config.bounds_min_xz[0].max(config.bounds_max_xz[0]);
    let min_z = config.bounds_min_xz[1].min(config.bounds_max_xz[1]);
    let max_z = config.bounds_min_xz[1].max(config.bounds_max_xz[1]);
    let span_x = (max_x - min_x).max(0.1);
    let span_z = (max_z - min_z).max(0.1);

    // Normalize species CDF
    let mut w = config.species_weights;
    let w_sum: f32 = w.iter().map(|v| v.max(0.0)).sum();
    if w_sum <= 1e-6 {
        w = [0.58, 0.16, 0.14, 0.12];
    } else {
        for v in &mut w {
            *v = v.max(0.0) / w_sum;
        }
    }
    let cdf = [w[0], w[0] + w[1], w[0] + w[1] + w[2], 1.0];

    // Oversample stratified cells slightly to compensate for shoreline / cliff rejections.
    let oversample = (config.target_count as f64 * 1.45).ceil() as usize;
    let aspect = (span_x / span_z) as f64;
    let nx = ((oversample as f64 * aspect).sqrt().ceil() as usize).max(1);
    let nz = (oversample.div_ceil(nx)).max(1);
    let cell_x = span_x / (nx as f32);
    let cell_z = span_z / (nz as f32);

    // Plastic-constant R2 quasirandom increments for low-discrepancy blue-noise sub-cell jitter.
    const G2_X: f64 = 0.754_877_666_246_692_7;
    const G2_Y: f64 = 0.569_840_290_998_053_2;

    let mut total_emitted = 0usize;
    let mut ordinal = 0u64;

    'outer: for cz in 0..nz {
        for cx in 0..nx {
            if total_emitted >= config.target_count {
                break 'outer;
            }
            ordinal = ordinal.wrapping_add(1);
            let cell_hash = splitmix64(
                config.seed
                    ^ (cx as u64).wrapping_mul(0x9E37_79B9)
                    ^ (cz as u64).wrapping_mul(0x85EB_CA6B),
            );

            // Blue-noise R2 + hashed Poisson sub-cell offset kept inside [0.12, 0.88] to avoid clumping overlaps.
            let r2_x = ((ordinal as f64) * G2_X).fract() as f32;
            let r2_y = ((ordinal as f64) * G2_Y).fract() as f32;
            let hx = hash_u64_to_f32(cell_hash ^ 0x1111);
            let hz = hash_u64_to_f32(cell_hash ^ 0x2222);
            let jx = 0.12 + 0.76 * (0.65 * r2_x + 0.35 * hx);
            let jz = 0.12 + 0.76 * (0.65 * r2_y + 0.35 * hz);

            let wx = min_x + ((cx as f32) + jx) * cell_x;
            let wz = min_z + ((cz as f32) + jz) * cell_z;

            let (wy, raw_n) = height_normal_sampler(wx, wz);
            let n = if raw_n.length_squared() > 1e-6 {
                raw_n.normalize()
            } else {
                Vec3::Y
            };

            let sp_roll = hash_u64_to_f32(cell_hash ^ 0x3333);
            let species = if sp_roll < cdf[0] {
                GroundFoliageSpecies::GrassPatch
            } else if sp_roll < cdf[1] {
                GroundFoliageSpecies::ForestFernDebris
            } else if sp_roll < cdf[2] {
                GroundFoliageSpecies::Wildflower
            } else {
                GroundFoliageSpecies::PebbleCluster
            };

            // Shoreline and slope filters
            let min_y = match species {
                GroundFoliageSpecies::PebbleCluster => config.water_level_y - 0.15,
                _ => config.water_level_y + 0.12,
            };
            if wy < min_y {
                continue;
            }
            let slope_lim = match species {
                GroundFoliageSpecies::PebbleCluster => (config.max_slope_cos - 0.14).max(0.45),
                _ => config.max_slope_cos,
            };
            if n.y < slope_lim {
                continue;
            }

            // Organic meadow clumping modulation (keeps flowers in patches, grass lush)
            let patch = tileable_value_noise(
                (wx * 0.025).rem_euclid(1.0),
                (wz * 0.025).rem_euclid(1.0),
                16,
                (config.seed as u32) ^ 0xCAFE,
            );
            let keep_prob = match species {
                GroundFoliageSpecies::Wildflower => 0.35 + 0.65 * smoothstep01((patch - 0.35) * 2.2),
                GroundFoliageSpecies::ForestFernDebris => 0.55 + 0.45 * patch,
                _ => 0.78 + 0.22 * patch,
            };
            if hash_u64_to_f32(cell_hash ^ 0x4444) > keep_prob {
                continue;
            }

            let scale_u = hash_u64_to_f32(cell_hash ^ 0x5555);
            let yaw = hash_u64_to_f32(cell_hash ^ 0x6666) * TAU;
            let wind_phase = hash_u64_to_f32(cell_hash ^ 0x7777) * TAU;

            let (scale, bound_r, wind_flex) = match species {
                GroundFoliageSpecies::GrassPatch => (lerp_f32(0.75, 1.45, scale_u), 0.65, 1.0),
                GroundFoliageSpecies::ForestFernDebris => (lerp_f32(0.80, 1.55, scale_u), 0.90, 0.72),
                GroundFoliageSpecies::Wildflower => (lerp_f32(0.65, 1.25, scale_u), 0.50, 1.15),
                GroundFoliageSpecies::PebbleCluster => (lerp_f32(0.60, 1.65, scale_u), 0.45, 0.0),
            };

            let palette_id = ((cell_hash >> 12) & 0xFF) as u32;
            let flags = u32::from(config.is_cave);
            let seed_u32 = (cell_hash & 0xFFFF_FFFF) as u32;

            out.per_species[species.index()].push(GpuFoliageInstance {
                pos_scale: [wx, wy, wz, scale],
                bounds_wind: [bound_r * scale, yaw, wind_flex, wind_phase],
                species_flags: [species as u32, palette_id, flags, seed_u32],
            });
            total_emitted += 1;
        }
    }

    out
}

/// Terrain and per-species density of one candidate site for [`generate_ground_scatter_masked`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundScatterSite {
    /// Ground height `Y` in meters.
    pub height: f32,
    /// Surface normal (informational; hosts may tilt instances with it).
    pub normal: Vec3,
    /// Density of each species `[Grass, FernDebris, Wildflower, Pebble]` as a fraction of the
    /// config's full stratified density (`target_count` over the bounds). The sum should stay
    /// `<= 1`; the remainder is bare ground.
    pub density: [f32; GROUND_FOLIAGE_SPECIES_COUNT],
    /// Extra uniform scale for instances placed here (tall meadow vs short lawn, ...).
    pub scale: f32,
    /// Host bits stored in `species_flags[2]` (bit 0 is reserved for the cave flag).
    pub flags: u32,
}

/// Mask-driven variant of [`generate_ground_scatter`]: the same R2-jittered stratified grid,
/// hashed Poisson sub-cell offsets, meadow clumping and per-species scale/wind ranges, but
/// the species mix and the keep probability come from a per-site `sampler` (land masks,
/// biomes) instead of fixed weights and water/slope limits. `sampler` returning `None`
/// (or zero density) leaves the site bare. `config.target_count` is the number of
/// stratified cells (the density at `density == 1`); `species_weights`, `water_level_y` and
/// `max_slope_cos` are unused.
#[must_use]
pub fn generate_ground_scatter_masked<F>(config: &GroundScatterConfig, mut sampler: F) -> GroundScatterSet
where
    F: FnMut(f32, f32) -> Option<GroundScatterSite>,
{
    let mut out = GroundScatterSet::default();
    if config.target_count == 0 {
        return out;
    }
    let min_x = config.bounds_min_xz[0].min(config.bounds_max_xz[0]);
    let max_x = config.bounds_min_xz[0].max(config.bounds_max_xz[0]);
    let min_z = config.bounds_min_xz[1].min(config.bounds_max_xz[1]);
    let max_z = config.bounds_min_xz[1].max(config.bounds_max_xz[1]);
    let span_x = (max_x - min_x).max(0.1);
    let span_z = (max_z - min_z).max(0.1);
    let aspect = (span_x / span_z) as f64;
    let nx = (((config.target_count as f64) * aspect).sqrt().ceil() as usize).max(1);
    let nz = (config.target_count.div_ceil(nx)).max(1);
    let cell_x = span_x / (nx as f32);
    let cell_z = span_z / (nz as f32);
    const G2_X: f64 = 0.754_877_666_246_692_7;
    const G2_Y: f64 = 0.569_840_290_998_053_2;
    let mut ordinal = 0u64;
    for cz in 0..nz {
        for cx in 0..nx {
            ordinal = ordinal.wrapping_add(1);
            let cell_hash = splitmix64(
                config.seed ^ (cx as u64).wrapping_mul(0x9E37_79B9) ^ (cz as u64).wrapping_mul(0x85EB_CA6B),
            );
            let r2_x = ((ordinal as f64) * G2_X).fract() as f32;
            let r2_y = ((ordinal as f64) * G2_Y).fract() as f32;
            let hx = hash_u64_to_f32(cell_hash ^ 0x1111);
            let hz = hash_u64_to_f32(cell_hash ^ 0x2222);
            let jx = 0.12 + 0.76 * (0.65 * r2_x + 0.35 * hx);
            let jz = 0.12 + 0.76 * (0.65 * r2_y + 0.35 * hz);
            let wx = min_x + ((cx as f32) + jx) * cell_x;
            let wz = min_z + ((cz as f32) + jz) * cell_z;

            let Some(site) = sampler(wx, wz) else { continue };
            let total: f32 = site.density.iter().map(|d| d.max(0.0)).sum();
            if total <= 1e-5 {
                continue;
            }
            // species roll against the local (absolute) density CDF; the rest is bare ground
            let sp_roll = hash_u64_to_f32(cell_hash ^ 0x3333) * total.max(1.0);
            let mut acc = 0.0;
            let mut picked = None;
            for (k, d) in site.density.iter().enumerate() {
                acc += d.max(0.0);
                if sp_roll < acc {
                    picked = Some(GroundFoliageSpecies::ALL[k]);
                    break;
                }
            }
            let Some(species) = picked else { continue };

            let patch = tileable_value_noise(
                (wx * 0.025).rem_euclid(1.0),
                (wz * 0.025).rem_euclid(1.0),
                16,
                (config.seed as u32) ^ 0xCAFE,
            );
            let keep_prob = match species {
                GroundFoliageSpecies::Wildflower => 0.35 + 0.65 * smoothstep01((patch - 0.35) * 2.2),
                GroundFoliageSpecies::ForestFernDebris => 0.55 + 0.45 * patch,
                _ => 0.78 + 0.22 * patch,
            };
            if hash_u64_to_f32(cell_hash ^ 0x4444) > keep_prob {
                continue;
            }
            let scale_u = hash_u64_to_f32(cell_hash ^ 0x5555);
            let yaw = hash_u64_to_f32(cell_hash ^ 0x6666) * TAU;
            let wind_phase = hash_u64_to_f32(cell_hash ^ 0x7777) * TAU;
            let (scale, bound_r, wind_flex) = match species {
                GroundFoliageSpecies::GrassPatch => (lerp_f32(0.75, 1.45, scale_u), 0.65, 1.0),
                GroundFoliageSpecies::ForestFernDebris => (lerp_f32(0.80, 1.55, scale_u), 0.90, 0.72),
                GroundFoliageSpecies::Wildflower => (lerp_f32(0.65, 1.25, scale_u), 0.50, 1.15),
                GroundFoliageSpecies::PebbleCluster => (lerp_f32(0.60, 1.65, scale_u), 0.45, 0.0),
            };
            let scale = scale * site.scale.max(0.0);
            out.per_species[species.index()].push(GpuFoliageInstance {
                pos_scale: [wx, site.height, wz, scale],
                bounds_wind: [bound_r * scale.max(1.0), yaw, wind_flex, wind_phase],
                species_flags: [
                    species as u32,
                    ((cell_hash >> 12) & 0xFF) as u32,
                    (site.flags & !1) | u32::from(config.is_cave),
                    (cell_hash & 0xFFFF_FFFF) as u32,
                ],
            });
        }
    }
    out
}

/// CPU reference radial trample bend offset matching [`ground_foliage_render_wgsl`] 1:1.
///
/// Up to 4 player/teammate spheres `[x, y, z, radius]` smoothly push grass blades radially outward
/// and slightly downward underfoot while keeping roots (`height_factor == 0`) strictly pinned.
#[must_use]
pub fn eval_trample_bend_offset(
    world_root: Vec3,
    height_factor: f32,
    wind_flex: f32,
    trample_spheres: &[[f32; 4]; MAX_TRAMPLE_SPHERES],
) -> Vec3 {
    let h = height_factor.clamp(0.0, 1.0);
    let flex = wind_flex.clamp(0.0, 2.0);
    if h <= 0.0 || flex <= 1e-4 {
        return Vec3::ZERO;
    }

    let mut total = Vec3::ZERO;
    for sphere in trample_spheres {
        let radius = sphere[3];
        if radius <= 1e-4 {
            continue;
        }
        let dy = (world_root.y - sphere[1]).abs();
        if dy > radius * 1.8 {
            continue;
        }
        let dx = world_root.x - sphere[0];
        let dz = world_root.z - sphere[2];
        let dist_xz = (dx * dx + dz * dz).sqrt();
        if dist_xz >= radius {
            continue;
        }
        let t = (1.0 - dist_xz / radius).clamp(0.0, 1.0);
        let t2 = t * t;
        let dir_xz = if dist_xz > 1e-4 {
            Vec2::new(dx / dist_xz, dz / dist_xz)
        } else {
            Vec2::new(1.0, 0.0)
        };
        let push_h = t2 * radius * 0.72 * h * flex;
        let push_y = -t2 * radius * 0.45 * h * flex;
        total += Vec3::new(dir_xz.x * push_h, push_y, dir_xz.y * push_h);
    }
    total
}

/// Combined CPU reference wind + radial trample displacement (reusing [`eval_foliage_wind_offset`]).
#[must_use]
pub fn eval_ground_foliage_displacement(
    world_root: Vec3,
    height_factor: f32,
    wind_flex: f32,
    wind_vec: Vec3,
    time_sec: f32,
    trample_spheres: &[[f32; 4]; MAX_TRAMPLE_SPHERES],
) -> Vec3 {
    let wind = eval_foliage_wind_offset(world_root, height_factor, wind_vec, time_sec)
        * wind_flex.clamp(0.0, 2.0);
    let trample = eval_trample_bend_offset(world_root, height_factor, wind_flex, trample_spheres);
    wind + trample
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GroundFoliageFrameUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos_time: [f32; 4],
    wind_vec_strength: [f32; 4],
    sun_dir_is_cave: [f32; 4],
    sun_color_ambient: [f32; 4],
    trample_spheres: [[f32; 4]; MAX_TRAMPLE_SPHERES],
}

const _: () = assert!(std::mem::size_of::<GroundFoliageFrameUniforms>() == 256);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SpeciesLodDrawUniforms {
    lod_base_offset: u32,
    species_id: u32,
    lod_index: u32,
    _pad1: u32,
    inv_mesh_height_tint: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SpeciesLodDrawUniforms>() == 32);

/// WGSL struct declarations shared by every ground foliage shader (instance,
/// per-frame and per-species/LOD uniforms).
pub const GROUND_FOLIAGE_TYPES_WGSL: &str = r#"
struct GpuFoliageInstance {
    pos_scale: vec4<f32>,
    bounds_wind: vec4<f32>,
    species_flags: vec4<u32>,
};

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    wind_vec_strength: vec4<f32>,
    sun_dir_is_cave: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    trample_spheres: array<vec4<f32>, 8>,
};

struct SpeciesDrawUniforms {
    lod_base_offset: u32,
    species_id: u32,
    lod_index: u32,
    _pad1: u32,
    inv_mesh_height_tint: vec4<f32>,
};

"#;

/// WGSL bindings of [`GroundFoliageScatterGpu`] for a pipeline that places the frame
/// group at `frame_group` and the species/LOD group at `species_group` (types included).
/// Use with [`GroundFoliageScatterGpu::frame_bind_group_layout`] and
/// [`GroundFoliageScatterGpu::species_bind_group_layout`] in a host renderer.
#[must_use]
pub fn ground_foliage_bindings_wgsl(frame_group: u32, species_group: u32) -> String {
    let b = r#"
@group({FRAME}) @binding(0) var<uniform> u_frame: FrameUniforms;
@group({SPECIES}) @binding(0) var<uniform> u_species: SpeciesDrawUniforms;
@group({SPECIES}) @binding(1) var<storage, read> instances: array<GpuFoliageInstance>;
@group({SPECIES}) @binding(2) var<storage, read> visible_indices: array<u32>;

"#;
    let b = b.replace("{FRAME}", &frame_group.to_string()).replace("{SPECIES}", &species_group.to_string());
    format!("{GROUND_FOLIAGE_TYPES_WGSL}\n{b}")
}

/// WGSL wind gust wave + radial trample bend functions (`eval_wind_gust`,
/// `eval_trample`); they read `u_frame` from [`ground_foliage_bindings_wgsl`].
pub const GROUND_FOLIAGE_MOTION_WGSL: &str = r#"
fn eval_wind_gust(world_pos: vec3<f32>, height_factor: f32, wind_vec: vec3<f32>, time: f32, phase: f32) -> vec3<f32> {
    let h = clamp(height_factor, 0.0, 1.0);
    if (h <= 0.0) {
        return vec3<f32>(0.0);
    }
    let wh = vec3<f32>(wind_vec.x, 0.0, wind_vec.z);
    let raw_speed = length(wh);
    if (raw_speed <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let wind_speed = min(raw_speed, 40.0);
    let wind_dir = wh / raw_speed;
    let wind_perp = vec3<f32>(-wind_dir.z, 0.0, wind_dir.x);
    let strength = min(wind_speed / 12.0, 2.5);
    let h2 = h * h;

    let spatial_proj = world_pos.x * wind_dir.x + world_pos.z * wind_dir.z;
    let inst_phase = world_pos.x * 0.37 + world_pos.z * 0.53 + phase;
    let gust_wave = 0.5 + 0.5 * sin(spatial_proj * 0.08 - time * 1.4);

    let trunk_amp = (0.18 + 0.14 * sin(time * 1.15 + inst_phase) + 0.22 * gust_wave) * strength * h2;
    let flutter_p = time * 4.7 + inst_phase * 2.3 + world_pos.y * 1.1;
    let flutter_in = sin(flutter_p) * 0.045 * strength * h;
    let flutter_cr = cos(flutter_p * 1.31 + 1.2) * 0.055 * strength * h;

    let horiz = wind_dir * (trunk_amp + flutter_in) + wind_perp * flutter_cr;
    let droop = -0.15 * min(dot(horiz.xz, horiz.xz), 2.0) * h;
    return vec3<f32>(horiz.x, droop, horiz.z);
}

fn eval_trample(world_root: vec3<f32>, height_factor: f32, wind_flex: f32) -> vec3<f32> {
    let h = clamp(height_factor, 0.0, 1.0);
    let flex = clamp(wind_flex, 0.0, 2.0);
    if (h <= 0.0 || flex <= 1e-4) {
        return vec3<f32>(0.0);
    }
    var total = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let sp = u_frame.trample_spheres[i];
        let radius = sp.w;
        if (radius <= 1e-4) {
            continue;
        }
        if (abs(world_root.y - sp.y) > radius * 1.8) {
            continue;
        }
        let d_xz = world_root.xz - sp.xz;
        let dist = length(d_xz);
        if (dist >= radius) {
            continue;
        }
        let t = clamp(1.0 - dist / radius, 0.0, 1.0);
        let t2 = t * t;
        let dir_xz = select(vec2<f32>(1.0, 0.0), d_xz / dist, dist > 1e-4);
        let push_h = t2 * radius * 0.72 * h * flex;
        let push_y = -t2 * radius * 0.45 * h * flex;
        total = total + vec3<f32>(dir_xz.x * push_h, push_y, dir_xz.y * push_h);
    }
    return total;
}

"#;

const GROUND_FOLIAGE_SHADING_WGSL: &str = r#"
struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) instance_idx: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tip_factor: f32,
    @location(4) color_var: f32,
    @location(5) species_id: f32,
};

@vertex
fn vs_ground_foliage(v: VsIn) -> VsOut {
    let vis_idx = visible_indices[u_species.lod_base_offset + v.instance_idx];
    let inst = instances[vis_idx];
    let root_pos = inst.pos_scale.xyz;
    let scale = inst.pos_scale.w;
    let yaw = inst.bounds_wind.y;
    let wind_flex = inst.bounds_wind.z;
    let wind_phase = inst.bounds_wind.w;

    let cy = cos(yaw);
    let sy = sin(yaw);
    let local_p = v.pos * scale;
    let rot_p = vec3<f32>(
        local_p.x * cy - local_p.z * sy,
        local_p.y,
        local_p.x * sy + local_p.z * cy,
    );
    let rot_n = normalize(vec3<f32>(
        v.normal.x * cy - v.normal.z * sy,
        v.normal.y,
        v.normal.x * sy + v.normal.z * cy,
    ));

    let height_factor = clamp(v.pos.y * u_species.inv_mesh_height_tint.x, 0.0, 1.0);
    let wind_off = eval_wind_gust(
        root_pos,
        height_factor,
        u_frame.wind_vec_strength.xyz,
        u_frame.camera_pos_time.w,
        wind_phase,
    ) * wind_flex;
    let trample_off = eval_trample(root_pos, height_factor, wind_flex);

    let world_pos = root_pos + rot_p + wind_off + trample_off;
    let color_var = f32(inst.species_flags.y & 255u) / 255.0;

    var out: VsOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = rot_n;
    out.uv = v.uv;
    out.tip_factor = height_factor;
    out.color_var = color_var;
    out.species_id = f32(u_species.species_id);
    return out;
}

@fragment
fn fs_ground_foliage(in: VsOut) -> @location(0) vec4<f32> {
    let sun_dir = normalize(u_frame.sun_dir_is_cave.xyz);
    let is_cave = u_frame.sun_dir_is_cave.w > 0.5;
    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let n = normalize(in.world_normal);

    let sp = u32(in.species_id + 0.5);
    var base_col: vec3<f32>;
    if (sp == 0u) {
        // Natural forest-olive grass blade gradient matching UE 5.9 T_forest_ground_04
        let root_c = vec3<f32>(0.045, 0.065, 0.025);
        let tip_c = mix(vec3<f32>(0.12, 0.21, 0.055), vec3<f32>(0.21, 0.24, 0.085), in.color_var);
        base_col = mix(root_c, tip_c, in.tip_factor);
    } else if (sp == 1u) {
        // Forest fern / damp cave bracken
        let fern_a = vec3<f32>(0.045, 0.10, 0.035);
        let fern_b = vec3<f32>(0.10, 0.18, 0.055);
        base_col = mix(fern_a, fern_b, 0.35 + 0.65 * in.tip_factor) * (0.80 + 0.35 * in.color_var);
    } else if (sp == 2u) {
        // Wildflower stem + natural heather / yarrow blossom tip
        let stem = vec3<f32>(0.07, 0.14, 0.045);
        let petal = select(
            mix(vec3<f32>(0.68, 0.58, 0.22), vec3<f32>(0.54, 0.30, 0.52), in.color_var),
            vec3<f32>(0.22, 0.42, 0.36),
            is_cave,
        );
        base_col = mix(stem, petal, smoothstep(0.62, 0.88, in.tip_factor));
    } else {
        // Faceted ground rock / wet cave pebble cluster
        let rock = mix(vec3<f32>(0.16, 0.16, 0.17), vec3<f32>(0.30, 0.28, 0.26), in.color_var);
        base_col = select(rock, rock * vec3<f32>(0.42, 0.46, 0.52), is_cave);
    }

    if (is_cave && sp != 3u) {
        base_col = base_col * vec3<f32>(0.48, 0.58, 0.46);
    }

    let ndl = max(dot(n, sun_dir), 0.0) * 0.75 + max(dot(-n, sun_dir), 0.0) * 0.25;
    let backlit = pow(max(dot(view_dir, -sun_dir), 0.0), 3.0) * in.tip_factor * select(0.45, 0.0, sp == 3u);
    let ao = mix(0.42, 1.0, in.tip_factor);
    let ambient = u_frame.sun_color_ambient.w * select(1.0, 0.65, is_cave);
    let lit = base_col * (u_frame.sun_color_ambient.rgb * (ndl + backlit) + vec3<f32>(ambient)) * ao;
    return vec4<f32>(lit, 1.0);
}
"#;

/// Full WGSL of the built-in instanced GPU-indirect ground foliage shader with real-time
/// wind gust waves, radial trample bend spheres, backlit blade translucency, and cave mode.
#[must_use]
pub fn ground_foliage_render_wgsl() -> String {
    format!("{}\n{GROUND_FOLIAGE_MOTION_WGSL}\n{GROUND_FOLIAGE_SHADING_WGSL}", ground_foliage_bindings_wgsl(0, 1))
}

#[derive(Debug)]
struct SpeciesGpuBatch {
    culler: GpuFoliageCuller,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    inv_mesh_height: f32,
    instance_count: u32,
    lod_stride: u32,
    lod_templates: [GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
    lod_uniform_buffers: [wgpu::Buffer; FOLIAGE_LOD_COUNT],
    lod_bind_groups: [wgpu::BindGroup; FOLIAGE_LOD_COUNT],
}

/// GPU-indirect ground grass, fern, wildflower, and pebble scatter system built directly on top of
/// [`crate::gpu_foliage_cull::GpuFoliageCuller`].
#[derive(Debug)]
pub struct GroundFoliageScatterGpu {
    frame_bgl: wgpu::BindGroupLayout,
    species_bgl: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    frame_uniform_buf: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    batches: [Option<SpeciesGpuBatch>; GROUND_FOLIAGE_SPECIES_COUNT],
    trample_spheres: [[f32; 4]; MAX_TRAMPLE_SPHERES],
    total_instances: u32,
}

impl GroundFoliageScatterGpu {
    /// Upload scatter instances across up to 4 species and compile the HDR indirect render pipeline.
    ///
    /// Built-in procedural meshes (multi-blade grass tuft, arched fern fronds, wildflower stem +
    /// petals, faceted pebble cluster) are generated automatically and can be hot-swapped with real
    /// extracted `.fpm` meshes via [`Self::upload_species_mesh`].
    pub fn new(
        device: &wgpu::Device,
        scatter: &GroundScatterSet,
    ) -> Result<Self, RenderHardwareError> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mst_ground_foliage_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(ground_foliage_render_wgsl().into()),
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_ground_foliage_frame_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let species_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_ground_foliage_species_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mst_ground_foliage_pipe_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&species_bgl)],
            immediate_size: 0,
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mst_ground_foliage_hdr_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ground_foliage"),
                compilation_options: Default::default(),
                buffers: &[Some(GroundFoliageVertex::LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // Double-sided foliage blades & ferns
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ground_foliage"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let init_frame = GroundFoliageFrameUniforms {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_time: [0.0, 2.0, 5.0, 0.0],
            wind_vec_strength: [2.5, 0.0, 1.0, 1.0],
            sun_dir_is_cave: [0.4, 0.85, 0.35, 0.0],
            sun_color_ambient: [1.3, 1.2, 1.0, 0.28],
            trample_spheres: [[0.0; 4]; MAX_TRAMPLE_SPHERES],
        };
        let frame_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_ground_foliage_frame_u"),
            contents: bytemuck::bytes_of(&init_frame),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_ground_foliage_frame_bg"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            }],
        });

        let mut batches: [Option<SpeciesGpuBatch>; GROUND_FOLIAGE_SPECIES_COUNT] =
            [None, None, None, None];
        let mut total_instances = 0u32;

        let default_frustum = Frustum::from_view_projection(&Mat4::IDENTITY);
        for species in GroundFoliageSpecies::ALL {
            let list = &scatter.per_species[species.index()];
            if list.is_empty() {
                continue;
            }
            let (verts, indices) = build_procedural_species_mesh(species);
            let inv_h = compute_inv_mesh_height(&verts);
            let index_count = indices.len() as u32;
            let count_u32 = list.len() as u32;
            let lod_stride = count_u32.max(1);

            let init_cull = GpuCullUniforms::from_frustum(
                &default_frustum,
                Vec3::ZERO,
                count_u32,
                Vec3::new(2.5, 0.0, 1.0),
                0.0,
            );
            // Set first_instance = 0 across all LODs for universal wgpu compatibility without INDIRECT_FIRST_INSTANCE.
            let lod_templates = [
                GpuDrawIndexedIndirect::template(index_count, 0, 0, 0),
                GpuDrawIndexedIndirect::template(index_count, 0, 0, 0),
                GpuDrawIndexedIndirect::template(index_count, 0, 0, 0),
            ];

            let culler = GpuFoliageCuller::new(device, list, &init_cull, &lod_templates)?;
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mst_ground_foliage_vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mst_ground_foliage_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });

            let (lod_uniform_buffers, lod_bind_groups) =
                build_species_lod_bind_groups(device, &species_bgl, &culler, species, lod_stride, inv_h);

            batches[species.index()] = Some(SpeciesGpuBatch {
                culler,
                vb,
                ib,
                index_count,
                inv_mesh_height: inv_h,
                instance_count: count_u32,
                lod_stride,
                lod_templates,
                lod_uniform_buffers,
                lod_bind_groups,
            });
            total_instances = total_instances.saturating_add(count_u32);
        }

        Ok(Self {
            frame_bgl,
            species_bgl,
            render_pipeline,
            frame_uniform_buf,
            frame_bind_group,
            batches,
            trample_spheres: [[0.0; 4]; MAX_TRAMPLE_SPHERES],
            total_instances,
        })
    }

    /// Replace a species' mesh with custom geometry (vertex + index buffers), drawn whole at every LOD.
    pub fn upload_species_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        species: GroundFoliageSpecies,
        vertices: &[GroundFoliageVertex],
        indices: &[u32],
    ) {
        let all = (0, indices.len() as u32);
        self.upload_species_mesh_lods(device, queue, species, vertices, indices, [all; FOLIAGE_LOD_COUNT]);
    }

    /// Replace a species' mesh with custom geometry whose LOD tiers are index ranges
    /// `(first_index, index_count)` of one shared index buffer (e.g. full per-blade tufts
    /// near the camera, a few coarse blades in the far tier).
    pub fn upload_species_mesh_lods(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        species: GroundFoliageSpecies,
        vertices: &[GroundFoliageVertex],
        indices: &[u32],
        lod_ranges: [(u32, u32); FOLIAGE_LOD_COUNT],
    ) {
        if vertices.is_empty() || indices.len() < 3 {
            return;
        }
        let lod_ranges = lod_ranges.map(|(first, count)| {
            let first = first.min(indices.len() as u32);
            (first, count.min(indices.len() as u32 - first))
        });
        let Some(batch) = self.batches[species.index()].as_mut() else {
            return;
        };
        let inv_h = compute_inv_mesh_height(vertices);
        let index_count = indices.len() as u32;
        batch.vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_ground_foliage_custom_vb"),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        batch.ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_ground_foliage_custom_ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });
        batch.index_count = index_count;
        batch.inv_mesh_height = inv_h;
        batch.lod_templates = [
            GpuDrawIndexedIndirect::template(lod_ranges[0].1, lod_ranges[0].0, 0, 0),
            GpuDrawIndexedIndirect::template(lod_ranges[1].1, lod_ranges[1].0, 0, 0),
            GpuDrawIndexedIndirect::template(lod_ranges[2].1, lod_ranges[2].0, 0, 0),
        ];
        for lod in 0..FOLIAGE_LOD_COUNT {
            let u = SpeciesLodDrawUniforms {
                lod_base_offset: (lod as u32) * batch.lod_stride,
                species_id: species as u32,
                lod_index: lod as u32,
                _pad1: 0,
                inv_mesh_height_tint: [inv_h, 1.0, 1.0, 1.0],
            };
            queue.write_buffer(&batch.lod_uniform_buffers[lod], 0, bytemuck::bytes_of(&u));
        }
        let _ = &self.species_bgl;
    }

    /// Update up to [`MAX_TRAMPLE_SPHERES`] radial trample bend spheres `[x, y, z, radius]`.
    pub fn set_trample_spheres(&mut self, spheres: [[f32; 4]; MAX_TRAMPLE_SPHERES]) {
        self.trample_spheres = spheres;
    }

    /// Allocate empty per-species instance storage for camera-local streaming
    /// (see [`Self::update_species_instances`]); a zero capacity leaves the species off.
    pub fn with_capacity(
        device: &wgpu::Device,
        capacities: [u32; GROUND_FOLIAGE_SPECIES_COUNT],
    ) -> Result<Self, RenderHardwareError> {
        let mut placeholder = GroundScatterSet::default();
        for (list, &cap) in placeholder.per_species.iter_mut().zip(capacities.iter()) {
            list.resize(cap as usize, GpuFoliageInstance::zeroed());
        }
        let mut out = Self::new(device, &placeholder)?;
        for batch in out.batches.iter_mut().flatten() {
            batch.instance_count = 0;
        }
        out.total_instances = 0;
        Ok(out)
    }

    /// Replace a species' resident instances (camera-local streaming). Instances beyond the
    /// species' capacity are dropped; returns how many are resident.
    pub fn update_species_instances(
        &mut self,
        queue: &wgpu::Queue,
        species: GroundFoliageSpecies,
        instances: &[GpuFoliageInstance],
    ) -> u32 {
        let Some(batch) = self.batches[species.index()].as_mut() else {
            return 0;
        };
        let n = batch.culler.write_instances(queue, instances);
        batch.instance_count = n;
        self.total_instances = self.batches.iter().flatten().map(|b| b.instance_count).sum();
        n
    }

    /// Resident instance capacity of each species (0 = species off).
    #[must_use]
    pub fn species_capacities(&self) -> [u32; GROUND_FOLIAGE_SPECIES_COUNT] {
        [0, 1, 2, 3].map(|k| self.batches[k].as_ref().map_or(0, |b| b.culler.instance_capacity()))
    }

    /// Index count of each LOD tier of a species' mesh (0 when the species is off).
    #[must_use]
    pub fn species_lod_index_counts(&self, species: GroundFoliageSpecies) -> [u32; FOLIAGE_LOD_COUNT] {
        self.batches[species.index()].as_ref().map_or([0; FOLIAGE_LOD_COUNT], |b| b.lod_templates.map(|t| t.index_count))
    }

    /// Layout of the per-frame group (binding 0: frame uniforms with wind and trample spheres),
    /// for host renderers that draw the scatter with their own pipeline.
    #[must_use]
    pub fn frame_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.frame_bgl
    }

    /// Layout of the per-species/LOD group (binding 0: species/LOD uniforms, 1: instances,
    /// 2: LOD-partitioned visible indices).
    #[must_use]
    pub fn species_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.species_bgl
    }

    /// Issue the indirect draws of every species and LOD with a host pipeline that is
    /// already set and whose layout places [`Self::frame_bind_group_layout`] at
    /// `frame_group` and [`Self::species_bind_group_layout`] at `species_group`
    /// (vertex buffer 0 = [`GroundFoliageVertex::LAYOUT`]). Call after [`Self::encode_cull`].
    pub fn draw_with_host_pipeline(&self, render_pass: &mut wgpu::RenderPass<'_>, frame_group: u32, species_group: u32) {
        render_pass.set_bind_group(frame_group, &self.frame_bind_group, &[]);
        let indirect_stride = std::mem::size_of::<GpuDrawIndexedIndirect>() as u64;
        for batch in self.batches.iter().flatten() {
            if batch.instance_count == 0 {
                continue;
            }
            render_pass.set_vertex_buffer(0, batch.vb.slice(..));
            render_pass.set_index_buffer(batch.ib.slice(..), wgpu::IndexFormat::Uint32);
            for lod in 0..FOLIAGE_LOD_COUNT {
                if batch.lod_templates[lod].index_count == 0 {
                    continue;
                }
                render_pass.set_bind_group(species_group, &batch.lod_bind_groups[lod], &[]);
                render_pass.draw_indexed_indirect(batch.culler.indirect_buffer(), (lod as u64) * indirect_stride);
            }
        }
    }

    /// Total GPU-resident foliage instances across all active species.
    #[inline]
    #[must_use]
    pub fn total_instances(&self) -> u32 {
        self.total_instances
    }

    /// Per-species instance counts `[grass, fern_debris, wildflower, pebble]`.
    #[must_use]
    pub fn species_instance_counts(&self) -> [u32; GROUND_FOLIAGE_SPECIES_COUNT] {
        [
            self.batches[0].as_ref().map_or(0, |b| b.instance_count),
            self.batches[1].as_ref().map_or(0, |b| b.instance_count),
            self.batches[2].as_ref().map_or(0, |b| b.instance_count),
            self.batches[3].as_ref().map_or(0, |b| b.instance_count),
        ]
    }

    /// Encode `cs_cull_foliage_lods` compute passes for every active species using [`GpuFoliageCuller`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frustum: &Frustum,
        camera_pos: Vec3,
        wind_vec: Vec3,
        time_sec: f32,
        lod_distances: [f32; 3],
    ) {
        for batch in self.batches.iter().flatten() {
            let mut u = GpuCullUniforms::from_frustum(
                frustum,
                camera_pos,
                batch.instance_count,
                wind_vec,
                time_sec,
            );
            u.lod_distances = [lod_distances[0], lod_distances[1], lod_distances[2], 0.0];
            u.camera_pos_max_dist[3] = lod_distances[2];
            batch
                .culler
                .encode_cull_pass(queue, encoder, &u, &batch.lod_templates);
        }
    }

    /// Update per-frame camera, wind, lighting, and trample uniforms before beginning the HDR pass.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        camera_pos: Vec3,
        wind_vec: Vec3,
        time_sec: f32,
        sun_dir: Vec3,
        sun_color: [f32; 3],
        ambient_strength: f32,
        is_cave: bool,
    ) {
        let u = GroundFoliageFrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_time: [camera_pos.x, camera_pos.y, camera_pos.z, time_sec],
            wind_vec_strength: [wind_vec.x, wind_vec.y, wind_vec.z, wind_vec.length()],
            sun_dir_is_cave: [sun_dir.x, sun_dir.y, sun_dir.z, if is_cave { 1.0 } else { 0.0 }],
            sun_color_ambient: [sun_color[0], sun_color[1], sun_color[2], ambient_strength],
            trample_spheres: self.trample_spheres,
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Issue instanced GPU indirect draws (`draw_indexed_indirect`) for all active species and LODs
    /// directly into any HDR `Rgba16Float` + `Depth32Float` render pass.
    pub fn draw_into_hdr_pass<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        render_pass.set_pipeline(&self.render_pipeline);
        render_pass.set_bind_group(0, &self.frame_bind_group, &[]);

        let indirect_stride = std::mem::size_of::<GpuDrawIndexedIndirect>() as u64;
        for batch in self.batches.iter().flatten() {
            render_pass.set_vertex_buffer(0, batch.vb.slice(..));
            render_pass.set_index_buffer(batch.ib.slice(..), wgpu::IndexFormat::Uint32);
            for lod in 0..FOLIAGE_LOD_COUNT {
                render_pass.set_bind_group(1, &batch.lod_bind_groups[lod], &[]);
                render_pass.draw_indexed_indirect(
                    batch.culler.indirect_buffer(),
                    (lod as u64) * indirect_stride,
                );
            }
        }
    }
}

fn compute_inv_mesh_height(vertices: &[GroundFoliageVertex]) -> f32 {
    let max_y = vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(0.0_f32, f32::max);
    if max_y > 1e-4 {
        1.0 / max_y
    } else {
        1.0
    }
}

fn build_species_lod_bind_groups(
    device: &wgpu::Device,
    species_bgl: &wgpu::BindGroupLayout,
    culler: &GpuFoliageCuller,
    species: GroundFoliageSpecies,
    lod_stride: u32,
    inv_mesh_height: f32,
) -> (
    [wgpu::Buffer; FOLIAGE_LOD_COUNT],
    [wgpu::BindGroup; FOLIAGE_LOD_COUNT],
) {
    let mut bufs = Vec::with_capacity(FOLIAGE_LOD_COUNT);
    let mut bgs = Vec::with_capacity(FOLIAGE_LOD_COUNT);

    for lod in 0..FOLIAGE_LOD_COUNT {
        let u = SpeciesLodDrawUniforms {
            lod_base_offset: (lod as u32) * lod_stride,
            species_id: species as u32,
            lod_index: lod as u32,
            _pad1: 0,
            inv_mesh_height_tint: [inv_mesh_height, 1.0, 1.0, 1.0],
        };
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_ground_foliage_species_lod_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_ground_foliage_species_lod_bg"),
            layout: species_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: culler.instance_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: culler.visible_indices_buffer().as_entire_binding(),
                },
            ],
        });
        bufs.push(u_buf);
        bgs.push(bg);
    }

    let [b0, b1, b2] = bufs
        .try_into()
        .unwrap_or_else(|_| unreachable!("exactly 3 LOD buffers"));
    let [g0, g1, g2] = bgs
        .try_into()
        .unwrap_or_else(|_| unreachable!("exactly 3 LOD bind groups"));
    ([b0, b1, b2], [g0, g1, g2])
}

/// Procedural fallback meshes for all 4 ground species (used when `.fpm` meshes aren't uploaded).
fn build_procedural_species_mesh(
    species: GroundFoliageSpecies,
) -> (Vec<GroundFoliageVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    match species {
        GroundFoliageSpecies::GrassPatch => {
            // 5 tapered, slightly arched blades arranged in a natural tuft
            for b in 0..5u32 {
                let angle = (b as f32) * (TAU / 5.0) + 0.3;
                let ca = angle.cos();
                let sa = angle.sin();
                let r_off = 0.08;
                let cx = ca * r_off;
                let cz = sa * r_off;
                let h = 0.42 + 0.14 * ((b % 3) as f32 * 0.5);
                let w = 0.045;
                let lean = 0.11;
                let n = [-sa, 0.35, ca];
                let base = verts.len() as u32;
                verts.push(GroundFoliageVertex {
                    pos: [cx - sa * w, 0.0, cz + ca * w],
                    normal: n,
                    uv: [0.0, 0.0],
                });
                verts.push(GroundFoliageVertex {
                    pos: [cx + sa * w, 0.0, cz - ca * w],
                    normal: n,
                    uv: [1.0, 0.0],
                });
                verts.push(GroundFoliageVertex {
                    pos: [cx - sa * (w * 0.55) + ca * (lean * 0.4), h * 0.55, cz + ca * (w * 0.55) + sa * (lean * 0.4)],
                    normal: n,
                    uv: [0.15, 0.55],
                });
                verts.push(GroundFoliageVertex {
                    pos: [cx + sa * (w * 0.55) + ca * (lean * 0.4), h * 0.55, cz - ca * (w * 0.55) + sa * (lean * 0.4)],
                    normal: n,
                    uv: [0.85, 0.55],
                });
                verts.push(GroundFoliageVertex {
                    pos: [cx + ca * lean, h, cz + sa * lean],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.5, 1.0],
                });
                indices.extend_from_slice(&[
                    base, base + 1, base + 2,
                    base + 1, base + 3, base + 2,
                    base + 2, base + 3, base + 4,
                ]);
            }
        }
        GroundFoliageSpecies::ForestFernDebris => {
            // 6 arched fern fronds radiating outward
            for f in 0..6u32 {
                let angle = (f as f32) * (TAU / 6.0);
                let ca = angle.cos();
                let sa = angle.sin();
                let base = verts.len() as u32;
                let n_up = [ca * 0.2, 0.96, sa * 0.2];
                let w_mid = 0.14;
                verts.push(GroundFoliageVertex {
                    pos: [0.0, 0.02, 0.0],
                    normal: n_up,
                    uv: [0.5, 0.0],
                });
                verts.push(GroundFoliageVertex {
                    pos: [ca * 0.30 - sa * w_mid, 0.28, sa * 0.30 + ca * w_mid],
                    normal: n_up,
                    uv: [0.0, 0.55],
                });
                verts.push(GroundFoliageVertex {
                    pos: [ca * 0.30 + sa * w_mid, 0.28, sa * 0.30 - ca * w_mid],
                    normal: n_up,
                    uv: [1.0, 0.55],
                });
                verts.push(GroundFoliageVertex {
                    pos: [ca * 0.62, 0.18, sa * 0.62],
                    normal: [ca * 0.4, 0.85, sa * 0.4],
                    uv: [0.5, 1.0],
                });
                indices.extend_from_slice(&[
                    base, base + 1, base + 2,
                    base + 1, base + 3, base + 2,
                ]);
            }
        }
        GroundFoliageSpecies::Wildflower => {
            // 3 crossed stems + star blossom crowns
            for s in 0..3u32 {
                let a = (s as f32) * (TAU / 3.0);
                let ox = a.cos() * 0.06;
                let oz = a.sin() * 0.06;
                let h = 0.38 + 0.07 * (s as f32);
                let base = verts.len() as u32;
                verts.push(GroundFoliageVertex {
                    pos: [ox - 0.015, 0.0, oz],
                    normal: [0.0, 0.3, 1.0],
                    uv: [0.0, 0.0],
                });
                verts.push(GroundFoliageVertex {
                    pos: [ox + 0.015, 0.0, oz],
                    normal: [0.0, 0.3, 1.0],
                    uv: [1.0, 0.0],
                });
                verts.push(GroundFoliageVertex {
                    pos: [ox, h * 0.85, oz],
                    normal: [0.0, 0.5, 0.85],
                    uv: [0.5, 0.85],
                });
                indices.extend_from_slice(&[base, base + 1, base + 2]);

                // Blossom disc (4-petal diamond)
                let c_idx = verts.len() as u32;
                verts.push(GroundFoliageVertex {
                    pos: [ox, h, oz],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.5, 1.0],
                });
                let r = 0.065;
                for p in 0..4u32 {
                    let pa = (p as f32) * (PI * 0.5) + a;
                    verts.push(GroundFoliageVertex {
                        pos: [ox + pa.cos() * r, h - 0.015, oz + pa.sin() * r],
                        normal: [pa.cos() * 0.2, 0.98, pa.sin() * 0.2],
                        uv: [0.5, 1.0],
                    });
                }
                for p in 0..4u32 {
                    let next = (p + 1) % 4;
                    indices.extend_from_slice(&[c_idx, c_idx + 1 + p, c_idx + 1 + next]);
                }
            }
        }
        GroundFoliageSpecies::PebbleCluster => {
            // 3 low faceted pebbles (octahedral domes sitting flush on terrain)
            let offsets = [
                ([0.0_f32, 0.0, 0.0], 0.14_f32, 0.09_f32),
                ([0.16, 0.0, 0.08], 0.09, 0.06),
                ([-0.12, 0.0, 0.13], 0.11, 0.07),
            ];
            for (c, r, h) in offsets {
                let top_idx = verts.len() as u32;
                verts.push(GroundFoliageVertex {
                    pos: [c[0], h, c[2]],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.5, 1.0],
                });
                for k in 0..6u32 {
                    let a = (k as f32) * (TAU / 6.0);
                    let n = Vec3::new(a.cos(), 0.55, a.sin()).normalize();
                    verts.push(GroundFoliageVertex {
                        pos: [c[0] + a.cos() * r, 0.0, c[2] + a.sin() * r],
                        normal: n.to_array(),
                        uv: [0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()],
                    });
                }
                for k in 0..6u32 {
                    let next = (k + 1) % 6;
                    indices.extend_from_slice(&[top_idx, top_idx + 1 + k, top_idx + 1 + next]);
                }
            }
        }
    }

    (verts, indices)
}

// ============================================================================
// 4. CausalNiagaraFieldGpu (4D Gaussian Causal Splats + MST Niagara Emitters)
// ============================================================================

/// Minimum power-of-2 splat pool capacity for [`CausalNiagaraFieldGpu`].
pub const MIN_NIAGARA_SPLAT_CAPACITY: usize = 4_096;

/// Maximum power-of-2 splat pool capacity for [`CausalNiagaraFieldGpu`].
pub const MAX_NIAGARA_SPLAT_CAPACITY: usize = 16_384;

/// Dynamic uniform alignment stride required by `wgpu` for bitonic sort step parameters.
const NIAGARA_SORT_STEP_STRIDE: usize = 256;

/// Anchor for a campfire / torch emitter (`NS_2DGasTorch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorchEmitterAnchor {
    pub position: Vec3,
    pub intensity: f32,
    pub radius: f32,
}

impl TorchEmitterAnchor {
    #[must_use]
    pub const fn new(position: Vec3, intensity: f32, radius: f32) -> Self {
        Self {
            position,
            intensity,
            radius,
        }
    }
}

/// Niagara emitter tuning loaded from `scene/niagara_specs.json` (with exact MST defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct MstNiagaraSpecs {
    /// `NS_2DGasTorch`: smoke puffs emitted per second per campfire/torch.
    pub torch_smoke_rate: f32,
    /// `NS_2DGasTorch`: glowing embers emitted per second per campfire/torch.
    pub torch_ember_rate: f32,
    pub torch_smoke_lifetime: f32,
    pub torch_ember_lifetime: f32,
    pub torch_rise_speed: f32,
    pub torch_smoke_color_hdr: [f32; 3],
    pub torch_ember_color_hdr: [f32; 3],

    /// `NS_Dusty`: target atmospheric cave spores / sunlit forest motes around camera.
    pub dusty_target_motes: usize,
    pub dusty_volume_radius_m: f32,
    pub dusty_lifetime: f32,
    pub dusty_drift_speed: f32,
    pub dusty_outdoor_color_hdr: [f32; 3],
    pub dusty_cave_spore_color_hdr: [f32; 3],

    /// `NS_Echo_Footstep_Dust`: footstep dust / mud / snow burst settings.
    pub footstep_burst_count: usize,
    pub footstep_lifetime: f32,
    pub footstep_spread_speed: f32,
    pub footstep_dust_color_hdr: [f32; 3],
    pub footstep_mud_color_hdr: [f32; 3],
    pub footstep_snow_color_hdr: [f32; 3],

    /// Harvest wood-chip / ore-spark impact burst defaults.
    pub impact_lifetime: f32,
    pub impact_spread_speed: f32,
}

impl Default for MstNiagaraSpecs {
    fn default() -> Self {
        Self {
            torch_smoke_rate: 28.0,
            torch_ember_rate: 18.0,
            torch_smoke_lifetime: 2.8,
            torch_ember_lifetime: 1.6,
            torch_rise_speed: 1.45,
            torch_smoke_color_hdr: [0.34, 0.30, 0.27],
            torch_ember_color_hdr: [4.2, 1.35, 0.22],

            dusty_target_motes: 1_024,
            dusty_volume_radius_m: 18.0,
            dusty_lifetime: 6.5,
            dusty_drift_speed: 0.22,
            dusty_outdoor_color_hdr: [1.35, 1.25, 0.92],
            dusty_cave_spore_color_hdr: [0.55, 1.45, 1.15],

            footstep_burst_count: 14,
            footstep_lifetime: 0.85,
            footstep_spread_speed: 1.35,
            footstep_dust_color_hdr: [0.68, 0.58, 0.46],
            footstep_mud_color_hdr: [0.24, 0.17, 0.11],
            footstep_snow_color_hdr: [1.45, 1.55, 1.70],

            impact_lifetime: 0.75,
            impact_spread_speed: 3.4,
        }
    }
}

impl MstNiagaraSpecs {
    /// Built-in emitter tuning (no file I/O).
    #[must_use]
    pub fn load_from_scene_dir(_scene_dir: Option<&Path>) -> Self {
        Self::default()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct NiagaraBitonicSortParams {
    k: u32,
    j: u32,
    padded_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct NiagaraCompositeUniforms {
    viewport_near_far: [f32; 4],
    splat_count_soft_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<NiagaraCompositeUniforms>() == 32);

/// Depth-aware EWA Gaussian splat composite shader respecting the scene `Depth32Float` buffer.
///
/// Consumes `ProjectedCausalSplat` and `SplatDepthKey` generated directly by
/// `foreplay_render::gaussian_causal_splats::CAUSAL_GAUSSIAN_SPLATS_WGSL` (`cs_advect_causal_splats`,
/// `cs_project_splats`, `cs_bitonic_sort_splats`), renders sorted quads back-to-front into an
/// `Rgba16Float` HDR target with exact per-pixel `Depth32Float` occlusion and soft-particle fade.
const NIAGARA_DEPTH_COMPOSITE_WGSL: &str = r#"
struct CausalGaussianSplat {
    pos_age: vec4<f32>,
    vel_damping: vec4<f32>,
    scale_opacity: vec4<f32>,
    rot_color_mat: vec4<u32>,
};

struct ProjectedCausalSplat {
    screen_pos_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_valid: vec4<f32>,
    tile_bounds: vec4<u32>,
};

struct SplatDepthKey {
    depth_bits: u32,
    splat_index: u32,
};

struct CompositeUniforms {
    viewport_near_far: vec4<f32>,
    splat_count_soft_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_comp: CompositeUniforms;
@group(0) @binding(1) var<storage, read> projected_ro: array<ProjectedCausalSplat>;
@group(0) @binding(2) var<storage, read> sorted_keys_ro: array<SplatDepthKey>;
@group(0) @binding(3) var<storage, read> splats_ro: array<CausalGaussianSplat>;
@group(0) @binding(4) var<storage, read> lifetimes_ro: array<f32>;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) center_px: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color_rgb: vec3<f32>,
    @location(3) depth_opacity_emissive: vec3<f32>,
};

@vertex
fn vs_composite_splat(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.center_px = vec2<f32>(0.0);
    out.conic = vec3<f32>(1.0, 0.0, 1.0);
    out.color_rgb = vec3<f32>(0.0);
    out.depth_opacity_emissive = vec3<f32>(0.0);

    let total = u32(u_comp.splat_count_soft_pad.x);
    if (iid >= total) {
        return out;
    }

    // sorted_keys_ro is front-to-back with culled keys (0xFFFFFFFF) at the end; iterate back-to-front.
    let key = sorted_keys_ro[total - 1u - iid];
    if (key.depth_bits == 0xFFFFFFFFu || key.splat_index >= total) {
        return out;
    }

    let sp = projected_ro[key.splat_index];
    if (sp.color_valid.w < 0.5) {
        return out;
    }

    let max_life = lifetimes_ro[key.splat_index];
    if (max_life <= 1e-4) {
        return out;
    }
    let age = splats_ro[key.splat_index].pos_age.w;
    if (age >= max_life) {
        return out;
    }

    let life_frac = clamp(age / max_life, 0.0, 1.0);
    let fade_in = smoothstep(0.0, 0.12, life_frac);
    let fade_out = 1.0 - smoothstep(0.68, 1.0, life_frac);
    let eff_opacity = sp.conic_opacity.w * fade_in * fade_out;
    if (eff_opacity < 1.0 / 255.0) {
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[vid];
    let radius = sp.screen_pos_depth_radius.w;
    let px = sp.screen_pos_depth_radius.xy + c * radius;

    let wf = max(u_comp.viewport_near_far.x, 1.0);
    let hf = max(u_comp.viewport_near_far.y, 1.0);
    let ndc_x = (px.x / wf) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / hf) * 2.0;

    let rgb = sp.color_valid.xyz;
    let peak_hdr = max(rgb.x, max(rgb.y, rgb.z));
    // Emissive HDR embers (> 1.2) blend mostly additively; smoke attenuates background transmittance.
    let emissive_w = clamp((peak_hdr - 1.1) * 0.65, 0.0, 0.85);

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.center_px = sp.screen_pos_depth_radius.xy;
    out.conic = sp.conic_opacity.xyz;
    out.color_rgb = rgb;
    out.depth_opacity_emissive = vec3<f32>(sp.screen_pos_depth_radius.z, eff_opacity, emissive_w);
    return out;
}

@fragment
fn fs_composite_splat(in: VsOut) -> @location(0) vec4<f32> {
    let d = in.clip_pos.xy - in.center_px;
    let power = -0.5 * (in.conic.x * d.x * d.x + in.conic.z * d.y * d.y) - in.conic.y * d.x * d.y;
    if (power > 0.0 || power < -10.0) {
        discard;
    }
    let alpha = min(0.98, in.depth_opacity_emissive.y * exp(power));
    if (alpha < 1.0 / 255.0) {
        discard;
    }

    // Exact per-pixel Depth32Float occlusion & soft-particle feathering
    let dims = vec2<i32>(textureDimensions(scene_depth_tex));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    let z_ndc = textureLoad(scene_depth_tex, coord, 0);
    let near = u_comp.viewport_near_far.z;
    let far = u_comp.viewport_near_far.w;
    let scene_depth = (near * far) / max(far - z_ndc * (far - near), 1e-6);

    let splat_depth = in.depth_opacity_emissive.x;
    let depth_diff = scene_depth - splat_depth;
    if (depth_diff <= 0.0) {
        discard;
    }
    let soft_range = max(u_comp.splat_count_soft_pad.y, 0.05);
    let soft_fade = clamp(depth_diff / soft_range, 0.0, 1.0);
    let final_alpha = alpha * soft_fade;
    if (final_alpha < 1.0 / 255.0) {
        discard;
    }

    // Premultiplied output: (One, OneMinusSrcAlpha). Lowering alpha channel for HDR embers adds glow.
    let out_rgb = in.color_rgb * final_alpha;
    let out_attenuation = final_alpha * (1.0 - in.depth_opacity_emissive.z);
    return vec4<f32>(out_rgb, out_attenuation);
}
"#;

/// Live GPU 4D Gaussian Causal Field + Niagara emitter manager directly reusing
/// [`crate::gaussian_causal_splats`].
#[derive(Debug)]
pub struct CausalNiagaraFieldGpu {
    specs: MstNiagaraSpecs,
    capacity: usize,
    splats: Vec<CausalGaussianSplat>,
    anchors: Vec<CausalSplatAnchor>,
    lifetimes: Vec<f32>,
    remaining_life: Vec<f32>,
    dirty_slots: Vec<usize>,
    spawn_cursor: usize,
    rng_state: u64,
    torch_anchors: Vec<TorchEmitterAnchor>,
    torch_smoke_accum: f32,
    torch_ember_accum: f32,
    mote_spawn_accum: f32,
    field_uniforms: CausalFieldUniforms,

    // Direct reuse of gaussian_causal_splats pipeline & WGSL entry points
    diagnostic_pipeline: CausalGaussianSplatPipeline,
    pipe_advect: wgpu::ComputePipeline,
    pipe_project: wgpu::ComputePipeline,
    pipe_sort: wgpu::ComputePipeline,
    field_buf: wgpu::Buffer,
    cam_buf: wgpu::Buffer,
    splat_buf: wgpu::Buffer,
    anchor_buf: wgpu::Buffer,
    lifetimes_buf: wgpu::Buffer,
    projected_buf: wgpu::Buffer,
    depth_keys_buf: wgpu::Buffer,
    vis_counter_buf: wgpu::Buffer,
    sort_step_count: usize,
    advect_bg: wgpu::BindGroup,
    project_bg: wgpu::BindGroup,
    sort_bg: wgpu::BindGroup,

    // Depth-aware HDR composite pass
    composite_pipeline: wgpu::RenderPipeline,
    composite_u_buf: wgpu::Buffer,
    composite_data_bg: wgpu::BindGroup,
    composite_depth_bgl: wgpu::BindGroupLayout,
}

impl CausalNiagaraFieldGpu {
    /// Allocate a power-of-2 pool (`4,096..=16,384` active 4D causal splats), load `niagara_specs.json`
    /// if present in `scene_dir`, and compile the GPU advection/projection/sort/composite pipelines.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        scene_dir: Option<&Path>,
        requested_capacity: usize,
    ) -> Self {
        let capacity = requested_capacity
            .clamp(MIN_NIAGARA_SPLAT_CAPACITY, MAX_NIAGARA_SPLAT_CAPACITY)
            .next_power_of_two()
            .min(MAX_NIAGARA_SPLAT_CAPACITY);
        let specs = MstNiagaraSpecs::load_from_scene_dir(scene_dir);

        let splats = vec![CausalGaussianSplat::zeroed(); capacity];
        let anchors = vec![CausalSplatAnchor::free(); capacity];
        let lifetimes = vec![0.0_f32; capacity];
        let remaining_life = vec![0.0_f32; capacity];

        let mut field_uniforms = CausalFieldUniforms::default();
        field_uniforms.splat_count = capacity as u32;
        field_uniforms.wind_dir_gust = [2.4, 0.25, 0.8, 0.45];
        field_uniforms.wind_vortex_center_omega = [0.0, 1.5, 0.0, 1.8];
        field_uniforms.gravity_stretch = [0.0, -9.81, 0.0, 0.16];
        field_uniforms.scale_clamp = [0.015, 0.85, 2.8, 2.5];

        // Reuse CAUSAL_GAUSSIAN_SPLATS_WGSL directly from foreplay_render::gaussian_causal_splats!
        let diagnostic_pipeline = CausalGaussianSplatPipeline::new(device);
        let causal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mst_causal_niagara_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CAUSAL_GAUSSIAN_SPLATS_WGSL.into()),
        });

        let advect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_niagara_advect_bgl"),
            entries: &[
                compute_bgl_uniform(0, false),
                compute_bgl_storage(1, false),
                compute_bgl_storage(2, true),
            ],
        });
        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_niagara_project_bgl"),
            entries: &[
                compute_bgl_uniform(0, false),
                compute_bgl_storage(1, true),
                compute_bgl_storage(2, false),
                compute_bgl_storage(3, false),
                compute_bgl_storage(4, false),
            ],
        });
        let sort_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_niagara_sort_bgl"),
            entries: &[compute_bgl_uniform(0, true), compute_bgl_storage(1, false)],
        });

        let make_cs = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &causal_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_advect = make_cs("mst_cs_advect_causal_splats", "cs_advect_causal_splats", &advect_bgl);
        let pipe_project = make_cs("mst_cs_project_splats", "cs_project_splats", &project_bgl);
        let pipe_sort = make_cs("mst_cs_bitonic_sort_splats", "cs_bitonic_sort_splats", &sort_bgl);

        let field_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_field_u"),
            contents: bytemuck::bytes_of(&field_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let init_cam = SplatCameraUniforms::from_camera(
            &PerspectiveCamera3D::default(),
            1280,
            720,
            capacity as u32,
        );
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_cam_u"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_splats_ssbo"),
            contents: bytemuck::cast_slice(&splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_anchors_ssbo"),
            contents: bytemuck::cast_slice(&anchors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let lifetimes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_lifetimes_ssbo"),
            contents: bytemuck::cast_slice(&lifetimes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mst_niagara_projected_ssbo"),
            size: (capacity as u64) * (std::mem::size_of::<ProjectedCausalSplat>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let depth_keys_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mst_niagara_depth_keys_ssbo"),
            size: (capacity as u64) * (std::mem::size_of::<SplatDepthKey>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_counter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_vis_counter"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });

        // Precompute power-of-2 bitonic sort steps
        let padded_u32 = capacity as u32;
        let mut sort_steps = Vec::new();
        let mut k = 2u32;
        while k <= padded_u32 {
            let mut j = k >> 1;
            while j > 0 {
                sort_steps.push(NiagaraBitonicSortParams {
                    k,
                    j,
                    padded_count: padded_u32,
                    _pad: 0,
                });
                j >>= 1;
            }
            k <<= 1;
        }
        let sort_step_count = sort_steps.len();
        let mut sort_bytes = vec![0u8; sort_step_count.max(1) * NIAGARA_SORT_STEP_STRIDE];
        for (i, step) in sort_steps.iter().enumerate() {
            let off = i * NIAGARA_SORT_STEP_STRIDE;
            let raw = bytemuck::bytes_of(step);
            sort_bytes[off..off + raw.len()].copy_from_slice(raw);
        }
        let sort_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_sort_params"),
            contents: &sort_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let advect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_niagara_advect_bg"),
            layout: &advect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: field_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: anchor_buf.as_entire_binding(),
                },
            ],
        });
        let project_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_niagara_project_bg"),
            layout: &project_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: depth_keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: vis_counter_buf.as_entire_binding(),
                },
            ],
        });
        let sort_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_niagara_sort_bg"),
            layout: &sort_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &sort_params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(
                            std::mem::size_of::<NiagaraBitonicSortParams>() as u64,
                        ),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: depth_keys_buf.as_entire_binding(),
                },
            ],
        });

        // Depth-aware HDR composite pipeline
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mst_niagara_depth_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NIAGARA_DEPTH_COMPOSITE_WGSL.into()),
        });
        let composite_data_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_niagara_comp_data_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                vs_bgl_storage_ro(1),
                vs_bgl_storage_ro(2),
                vs_bgl_storage_ro(3),
                vs_bgl_storage_ro(4),
            ],
        });
        let composite_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_niagara_comp_depth_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        let comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mst_niagara_comp_pipe_layout"),
            bind_group_layouts: &[Some(&composite_data_bgl), Some(&composite_depth_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mst_niagara_depth_composite_pipeline"),
            layout: Some(&comp_layout),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: Some("vs_composite_splat"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None, // Depth is read explicitly via texture_depth_2d for soft-particle occlusion
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: Some("fs_composite_splat"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let composite_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mst_niagara_comp_u"),
            contents: bytemuck::bytes_of(&NiagaraCompositeUniforms {
                viewport_near_far: [1280.0, 720.0, 0.1, 1000.0],
                splat_count_soft_pad: [capacity as f32, 0.35, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let composite_data_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_niagara_comp_data_bg"),
            layout: &composite_data_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: depth_keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lifetimes_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            specs,
            capacity,
            splats,
            anchors,
            lifetimes,
            remaining_life,
            dirty_slots: Vec::with_capacity(256),
            spawn_cursor: 0,
            rng_state: 0x4D53_545F_4E49_4147,
            torch_anchors: Vec::new(),
            torch_smoke_accum: 0.0,
            torch_ember_accum: 0.0,
            mote_spawn_accum: 0.0,
            field_uniforms,
            diagnostic_pipeline,
            pipe_advect,
            pipe_project,
            pipe_sort,
            field_buf,
            cam_buf,
            splat_buf,
            anchor_buf,
            lifetimes_buf,
            projected_buf,
            depth_keys_buf,
            vis_counter_buf,
            sort_step_count,
            advect_bg,
            project_bg,
            sort_bg,
            composite_pipeline,
            composite_u_buf,
            composite_data_bg,
            composite_depth_bgl,
        }
    }

    /// Loaded Niagara specification parameters.
    #[inline]
    #[must_use]
    pub fn specs(&self) -> &MstNiagaraSpecs {
        &self.specs
    }

    /// Power-of-2 pool capacity (`4,096..=16,384`).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of currently alive splats in the pool.
    #[must_use]
    pub fn active_splat_count(&self) -> usize {
        self.remaining_life.iter().filter(|&&r| r > 0.0).count()
    }

    /// Mutable access to the physical [`CausalFieldUniforms`] (wind, vortices, waterfall currents, shockwaves).
    #[inline]
    pub fn field_uniforms_mut(&mut self) -> &mut CausalFieldUniforms {
        &mut self.field_uniforms
    }

    /// Read-only access to the physical [`CausalFieldUniforms`].
    #[inline]
    #[must_use]
    pub fn field_uniforms(&self) -> &CausalFieldUniforms {
        &self.field_uniforms
    }

    /// Projected screen-space 2D EWA splat buffer (`ProjectedCausalSplat[capacity]`).
    #[inline]
    #[must_use]
    pub fn projected_buffer(&self) -> &wgpu::Buffer {
        &self.projected_buf
    }

    /// GPU-sorted front-to-back depth key buffer (`SplatDepthKey[capacity]`).
    #[inline]
    #[must_use]
    pub fn depth_keys_buffer(&self) -> &wgpu::Buffer {
        &self.depth_keys_buf
    }

    /// Anchor campfire / torch emitters (`NS_2DGasTorch`) to active scene lights.
    pub fn set_torch_anchors(&mut self, anchors: &[TorchEmitterAnchor]) {
        self.torch_anchors.clear();
        self.torch_anchors.extend_from_slice(anchors);
    }

    #[inline]
    fn next_rand(&mut self) -> f32 {
        self.rng_state = splitmix64(self.rng_state);
        ((self.rng_state >> 40) as u32 as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn next_rand_signed(&mut self) -> f32 {
        self.next_rand() * 2.0 - 1.0
    }

    /// Allocate a slot in the power-of-2 ring buffer and enqueue it for GPU upload.
    pub fn spawn_splat(
        &mut self,
        splat: CausalGaussianSplat,
        anchor: CausalSplatAnchor,
        lifetime_sec: f32,
    ) -> usize {
        let life = lifetime_sec.max(0.05);
        // Prefer an expired slot near cursor to avoid overwriting young bursts.
        let mut chosen = self.spawn_cursor;
        for probe in 0..16 {
            let cand = (self.spawn_cursor + probe) % self.capacity;
            if self.remaining_life[cand] <= 0.0 {
                chosen = cand;
                break;
            }
        }
        self.spawn_cursor = (chosen + 1) % self.capacity;
        self.splats[chosen] = splat;
        self.anchors[chosen] = anchor;
        self.lifetimes[chosen] = life;
        self.remaining_life[chosen] = life;
        self.dirty_slots.push(chosen);
        chosen
    }

    /// Emit an `NS_Echo_Footstep_Dust` plume (dry dust, dark mud splatter, or bright powder snow).
    pub fn emit_footstep_burst(
        &mut self,
        pos: Vec3,
        vel: Vec3,
        is_snow: bool,
        is_wet: bool,
    ) -> usize {
        let count = self.specs.footstep_burst_count;
        let (color, mat, base_scale, opacity, damping) = if is_snow {
            (
                self.specs.footstep_snow_color_hdr,
                CausalMaterialKind::Snow,
                0.085,
                0.72,
                1.4,
            )
        } else if is_wet {
            (
                self.specs.footstep_mud_color_hdr,
                CausalMaterialKind::Debris,
                0.055,
                0.85,
                0.9,
            )
        } else {
            (
                self.specs.footstep_dust_color_hdr,
                CausalMaterialKind::Smoke,
                0.11,
                0.48,
                2.1,
            )
        };

        let spread = self.specs.footstep_spread_speed;
        let life = self.specs.footstep_lifetime;
        for _ in 0..count {
            let a = self.next_rand() * TAU;
            let spd = spread * (0.4 + 0.6 * self.next_rand());
            let lift = if is_wet {
                1.2 + 1.4 * self.next_rand()
            } else {
                0.55 + 0.75 * self.next_rand()
            };
            let p_vel = Vec3::new(
                a.cos() * spd - vel.x * 0.25,
                lift,
                a.sin() * spd - vel.z * 0.25,
            );
            let jitter = Vec3::new(
                self.next_rand_signed() * 0.14,
                0.06 + self.next_rand() * 0.08,
                self.next_rand_signed() * 0.14,
            );
            let s = base_scale * (0.7 + 0.65 * self.next_rand());
            let splat = CausalGaussianSplat::new(
                pos + jitter,
                p_vel,
                Vec3::splat(s),
                Quat::from_rotation_y(a),
                color,
                opacity,
                mat,
                0.85,
                damping,
                0.0,
            );
            let splat_life = life * (0.75 + 0.5 * self.next_rand());
            self.spawn_splat(splat, CausalSplatAnchor::free(), splat_life);
        }
        count
    }

    /// Emit a ballistic wood-chip or ore-spark harvest impact burst.
    pub fn emit_impact_burst(&mut self, pos: Vec3, color: [f32; 3], count: usize) -> usize {
        let clamped = count.min(self.capacity / 4);
        let spread = self.specs.impact_spread_speed;
        let life = self.specs.impact_lifetime;
        for _ in 0..clamped {
            let theta = self.next_rand() * TAU;
            let elev = 0.25 + 0.75 * self.next_rand();
            let spd = spread * (0.45 + 0.85 * self.next_rand());
            let dir = Vec3::new(
                theta.cos() * (1.0 - elev * elev).max(0.0).sqrt(),
                elev,
                theta.sin() * (1.0 - elev * elev).max(0.0).sqrt(),
            );
            let s = 0.032 + 0.035 * self.next_rand();
            let splat = CausalGaussianSplat::new(
                pos + dir * 0.08,
                dir * spd,
                Vec3::new(s * 1.4, s * 0.75, s * 0.75),
                Quat::from_rotation_y(theta),
                color,
                0.92,
                CausalMaterialKind::Debris,
                0.75,
                0.65,
                0.0,
            );
            let splat_life = life * (0.65 + 0.7 * self.next_rand());
            self.spawn_splat(splat, CausalSplatAnchor::free(), splat_life);
        }
        clamped
    }

    /// Advance continuous emitters (`NS_2DGasTorch` campfires/torches + `NS_Dusty` cave spores /
    /// forest motes) and expire dead slots on CPU before GPU advection.
    pub fn tick_emitters(&mut self, dt: f32, camera_pos: Vec3, is_cave: bool) {
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }

        // Expire finished slots
        for i in 0..self.capacity {
            if self.remaining_life[i] > 0.0 {
                self.remaining_life[i] -= dt;
                if self.remaining_life[i] <= 0.0 {
                    self.remaining_life[i] = 0.0;
                    self.lifetimes[i] = 0.0;
                    self.splats[i].scale_opacity[3] = 0.0;
                    self.dirty_slots.push(i);
                }
            }
        }

        // 1. NS_2DGasTorch: campfire & torch rising thermal smoke + glowing HDR embers
        if !self.torch_anchors.is_empty() {
            let anchors_snapshot = self.torch_anchors.clone();
            self.torch_smoke_accum += self.specs.torch_smoke_rate * dt;
            self.torch_ember_accum += self.specs.torch_ember_rate * dt;

            let smoke_n = self.torch_smoke_accum.floor() as usize;
            self.torch_smoke_accum -= smoke_n as f32;
            let ember_n = self.torch_ember_accum.floor() as usize;
            self.torch_ember_accum -= ember_n as f32;

            for anchor in &anchors_snapshot {
                let scale_int = anchor.intensity.clamp(0.25, 3.0);
                for _ in 0..smoke_n {
                    let a = self.next_rand() * TAU;
                    let r = anchor.radius * 0.45 * self.next_rand().sqrt();
                    let pos = anchor.position + Vec3::new(a.cos() * r, 0.18, a.sin() * r);
                    let vel = Vec3::new(
                        self.next_rand_signed() * 0.35,
                        self.specs.torch_rise_speed * (0.75 + 0.5 * self.next_rand()),
                        self.next_rand_signed() * 0.35,
                    );
                    let sc = (0.14 + 0.16 * self.next_rand()) * scale_int.sqrt();
                    let splat = CausalGaussianSplat::new(
                        pos,
                        vel,
                        Vec3::splat(sc),
                        Quat::from_rotation_y(a),
                        self.specs.torch_smoke_color_hdr,
                        0.42,
                        CausalMaterialKind::Smoke,
                        0.92,
                        0.85,
                        0.0,
                    );
                    let splat_life = self.specs.torch_smoke_lifetime * (0.75 + 0.5 * self.next_rand());
                    self.spawn_splat(splat, CausalSplatAnchor::free(), splat_life);
                }
                for _ in 0..ember_n {
                    let a = self.next_rand() * TAU;
                    let r = anchor.radius * 0.32 * self.next_rand().sqrt();
                    let pos = anchor.position + Vec3::new(a.cos() * r, 0.12, a.sin() * r);
                    let vel = Vec3::new(
                        self.next_rand_signed() * 0.65,
                        self.specs.torch_rise_speed * (1.25 + 0.85 * self.next_rand()),
                        self.next_rand_signed() * 0.65,
                    );
                    let col = [
                        self.specs.torch_ember_color_hdr[0] * scale_int,
                        self.specs.torch_ember_color_hdr[1] * scale_int,
                        self.specs.torch_ember_color_hdr[2] * scale_int,
                    ];
                    let sc = 0.024 + 0.022 * self.next_rand();
                    let splat = CausalGaussianSplat::new(
                        pos,
                        vel,
                        Vec3::new(sc * 1.4, sc, sc),
                        Quat::from_rotation_y(a),
                        col,
                        0.95,
                        CausalMaterialKind::Smoke, // Upward thermal buoyancy
                        0.85,
                        0.55,
                        0.0,
                    );
                    let splat_life = self.specs.torch_ember_lifetime * (0.65 + 0.7 * self.next_rand());
                    self.spawn_splat(splat, CausalSplatAnchor::free(), splat_life);
                }
            }
        }

        // 2. NS_Dusty: sunlit forest pollen motes & glowing cave spores floating around camera
        let target_motes = self.specs.dusty_target_motes.min(self.capacity / 2);
        let mote_rate = (target_motes as f32) / self.specs.dusty_lifetime.max(0.5);
        self.mote_spawn_accum += mote_rate * dt;
        let mote_n = (self.mote_spawn_accum.floor() as usize).min(64);
        self.mote_spawn_accum -= mote_n as f32;

        let vol_r = self.specs.dusty_volume_radius_m;
        let mote_col = if is_cave {
            self.specs.dusty_cave_spore_color_hdr
        } else {
            self.specs.dusty_outdoor_color_hdr
        };

        for _ in 0..mote_n {
            let offset = Vec3::new(
                self.next_rand_signed() * vol_r,
                self.next_rand_signed() * (vol_r * 0.45) + 1.2,
                self.next_rand_signed() * vol_r,
            );
            let vel = Vec3::new(
                self.next_rand_signed() * self.specs.dusty_drift_speed,
                self.next_rand_signed() * self.specs.dusty_drift_speed * 0.5,
                self.next_rand_signed() * self.specs.dusty_drift_speed,
            );
            let sc = if is_cave { 0.036 } else { 0.028 } * (0.7 + 0.65 * self.next_rand());
            let splat = CausalGaussianSplat::new(
                camera_pos + offset,
                vel,
                Vec3::splat(sc),
                Quat::IDENTITY,
                mote_col,
                if is_cave { 0.68 } else { 0.46 },
                CausalMaterialKind::WaterMist, // Gently buoyant micro-drift
                0.45,
                1.6,
                0.0,
            );
            let splat_life = self.specs.dusty_lifetime * (0.65 + 0.7 * self.next_rand());
            self.spawn_splat(splat, CausalSplatAnchor::free(), splat_life);
        }
    }

    /// Flush newly spawned / expired slots to GPU and encode the 4D causal advection, EWA
    /// projection, and full GPU bitonic depth sort passes (zero CPU readback stall).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gpu_step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        dt: f32,
        time: f32,
    ) {
        // Flush dirty slots (coalesce into full buffer upload if many slots changed)
        if !self.dirty_slots.is_empty() {
            if self.dirty_slots.len() > 256 {
                queue.write_buffer(&self.splat_buf, 0, bytemuck::cast_slice(&self.splats));
                queue.write_buffer(&self.anchor_buf, 0, bytemuck::cast_slice(&self.anchors));
                queue.write_buffer(&self.lifetimes_buf, 0, bytemuck::cast_slice(&self.lifetimes));
            } else {
                let splat_stride = std::mem::size_of::<CausalGaussianSplat>() as u64;
                let anchor_stride = std::mem::size_of::<CausalSplatAnchor>() as u64;
                for &slot in &self.dirty_slots {
                    let s_u64 = slot as u64;
                    queue.write_buffer(
                        &self.splat_buf,
                        s_u64 * splat_stride,
                        bytemuck::bytes_of(&self.splats[slot]),
                    );
                    queue.write_buffer(
                        &self.anchor_buf,
                        s_u64 * anchor_stride,
                        bytemuck::bytes_of(&self.anchors[slot]),
                    );
                    queue.write_buffer(
                        &self.lifetimes_buf,
                        s_u64 * 4,
                        bytemuck::bytes_of(&self.lifetimes[slot]),
                    );
                }
            }
            self.dirty_slots.clear();
        }

        let count_u32 = self.capacity as u32;
        self.field_uniforms.dt = dt.clamp(0.0, 0.05);
        self.field_uniforms.time = time;
        self.field_uniforms.splat_count = count_u32;
        queue.write_buffer(&self.field_buf, 0, bytemuck::bytes_of(&self.field_uniforms));

        let cam_u = SplatCameraUniforms::from_camera(camera, width, height, count_u32);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
        queue.write_buffer(&self.vis_counter_buf, 0, bytemuck::cast_slice(&[0u32; 4]));

        let comp_u = NiagaraCompositeUniforms {
            viewport_near_far: [width.max(1) as f32, height.max(1) as f32, camera.near, camera.far],
            splat_count_soft_pad: [count_u32 as f32, 0.35, 0.0, 0.0],
        };
        queue.write_buffer(&self.composite_u_buf, 0, bytemuck::bytes_of(&comp_u));

        let wg = count_u32.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mst_niagara_cs_advect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_advect);
            pass.set_bind_group(0, &self.advect_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mst_niagara_cs_project"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, &self.project_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        for step_idx in 0..self.sort_step_count {
            let dyn_off = (step_idx * NIAGARA_SORT_STEP_STRIDE) as u32;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mst_niagara_cs_bitonic_sort"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_sort);
            pass.set_bind_group(0, &self.sort_bg, &[dyn_off]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
    }

    /// Composite the sorted 4D Gaussian causal splats directly into an `Rgba16Float` HDR color
    /// target while respecting the scene `Depth32Float` buffer (occluding splats behind cave walls
    /// or cabins with soft-particle surface feathering).
    pub fn composite_into_hdr(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr_target_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
    ) {
        let depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mst_niagara_comp_depth_bg"),
            layout: &self.composite_depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_depth_view),
            }],
        });

        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mst_niagara_hdr_composite_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.composite_pipeline);
        rp.set_bind_group(0, &self.composite_data_bg, &[]);
        rp.set_bind_group(1, &depth_bg, &[]);
        rp.draw(0..6, 0..(self.capacity as u32));
    }

    /// Run a full diagnostic readback frame directly through [`CausalGaussianSplatPipeline::execute_frame`].
    pub fn execute_diagnostic_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> Result<CausalSplatFrameOutput, RenderHardwareError> {
        self.diagnostic_pipeline.execute_frame(
            device,
            queue,
            &self.splats,
            &self.anchors,
            &self.field_uniforms,
            camera,
            width,
            height,
        )
    }
}

fn compute_bgl_uniform(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

fn compute_bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn vs_bgl_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

// ============================================================================
// 5. NaniteBatchingHelper (ClusterDagBuilder Wrapper + Instance Batch Sorter)
// ============================================================================

/// Default triangle count threshold above which meshes build a Nanite cluster DAG (`> 8,000` tris).
pub const DEFAULT_MEGA_MESH_TRI_THRESHOLD: usize = 8_000;

/// Cluster count and LOD compression statistics reported by [`NaniteBatchingHelper`].
#[derive(Clone, Debug, PartialEq)]
pub struct MegaMeshClusterStats {
    pub mesh_name: String,
    pub original_triangles: u32,
    pub total_clusters: u32,
    pub lod_count: u32,
    pub lod_cluster_counts: Vec<u32>,
    pub lod_triangle_counts: Vec<u32>,
    pub coarsest_lod_compression_ratio: f32,
    pub avg_tris_per_lod0_cluster: f32,
    pub bounds_center: [f32; 3],
    pub bounds_radius: f32,
}

/// Clustered mega-mesh DAG paired with its compression statistics.
#[derive(Clone, Debug)]
pub struct BuiltMegaMesh {
    pub clustered: ClusteredMesh,
    pub stats: MegaMeshClusterStats,
}

/// Composite instancing sort key `(mesh_id, mat_hash)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstanceBatchKey {
    pub mesh_id: u32,
    pub mat_hash: u64,
}

/// Contiguous instanced draw range produced by [`NaniteBatchingHelper::sort_and_batch_instances`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceBatchRange {
    pub key: InstanceBatchKey,
    pub first_instance: u32,
    pub instance_count: u32,
}

/// Compacted GPU instancing plan collapsing repeated static draws into contiguous batches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceBatchPlan<T> {
    pub sorted_instances: Vec<T>,
    pub batches: Vec<InstanceBatchRange>,
    pub original_draw_calls: usize,
    pub compacted_draw_calls: usize,
}

impl<T> InstanceBatchPlan<T> {
    /// Draw call reduction factor (`original / compacted`, `>= 1.0` when non-empty).
    #[must_use]
    pub fn draw_call_reduction_ratio(&self) -> f32 {
        if self.compacted_draw_calls == 0 {
            1.0
        } else {
            (self.original_draw_calls as f32) / (self.compacted_draw_calls as f32)
        }
    }
}

/// Thin helper wrapping [`ClusterDagBuilder`] for mega-meshes (`> 8,000` tris like
/// `SM_Cave_Part_01/02/03`) plus a generic `(mesh_id, mat_hash) -> instance_range` batch sorter.
#[derive(Clone, Debug)]
pub struct NaniteBatchingHelper {
    pub mega_mesh_tri_threshold: usize,
    pub cluster_config: ClusterBuildConfig,
}

impl Default for NaniteBatchingHelper {
    fn default() -> Self {
        Self::new()
    }
}

impl NaniteBatchingHelper {
    /// Create a helper using [`DEFAULT_MEGA_MESH_TRI_THRESHOLD`] (`8,000` tris) and default cluster config.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mega_mesh_tri_threshold: DEFAULT_MEGA_MESH_TRI_THRESHOLD,
            cluster_config: ClusterBuildConfig::default(),
        }
    }

    /// Create a helper with a custom mega-mesh triangle threshold.
    #[must_use]
    pub fn with_threshold(mega_mesh_tri_threshold: usize) -> Self {
        Self {
            mega_mesh_tri_threshold,
            cluster_config: ClusterBuildConfig::default(),
        }
    }

    /// Whether `triangle_count` qualifies for Nanite cluster DAG partitioning.
    #[inline]
    #[must_use]
    pub fn is_mega_mesh(&self, triangle_count: usize) -> bool {
        triangle_count > self.mega_mesh_tri_threshold
    }

    /// Build a multi-level Nanite cluster DAG if `indices.len() / 3 > mega_mesh_tri_threshold`.
    /// Returns `Ok(None)` for smaller meshes better served by standard GPU instancing.
    pub fn build_mega_mesh_dag(
        &self,
        mesh_name: impl Into<String>,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<Option<BuiltMegaMesh>, NaniteClusterError> {
        let tri_count = indices.len() / 3;
        if !self.is_mega_mesh(tri_count) {
            return Ok(None);
        }
        self.build_cluster_dag_force(mesh_name, positions, normals, uvs, indices)
            .map(Some)
    }

    /// Unconditionally build a Nanite cluster DAG via [`ClusterDagBuilder::try_build_with_config`]
    /// and compute cluster & LOD compression statistics.
    pub fn build_cluster_dag_force(
        &self,
        mesh_name: impl Into<String>,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<BuiltMegaMesh, NaniteClusterError> {
        let clustered = ClusterDagBuilder::try_build_with_config(
            &self.cluster_config,
            positions,
            normals,
            uvs,
            indices,
        )?;
        let lod0_tris = clustered.lod0_triangle_count();
        let lod0_clusters = clustered.lod_cluster_counts.first().copied().unwrap_or(0);
        let coarsest_tris = clustered.lod_triangle_counts.last().copied().unwrap_or(lod0_tris);
        let compression = if coarsest_tris > 0 {
            (lod0_tris as f32) / (coarsest_tris as f32)
        } else {
            1.0
        };
        let avg_tris = if lod0_clusters > 0 {
            (lod0_tris as f32) / (lod0_clusters as f32)
        } else {
            0.0
        };

        let stats = MegaMeshClusterStats {
            mesh_name: mesh_name.into(),
            original_triangles: lod0_tris,
            total_clusters: clustered.total_clusters() as u32,
            lod_count: clustered.lod_count,
            lod_cluster_counts: clustered.lod_cluster_counts.clone(),
            lod_triangle_counts: clustered.lod_triangle_counts.clone(),
            coarsest_lod_compression_ratio: compression,
            avg_tris_per_lod0_cluster: avg_tris,
            bounds_center: clustered.mesh_center,
            bounds_radius: clustered.mesh_radius,
        };

        Ok(BuiltMegaMesh { clustered, stats })
    }

    /// Stably sort arbitrary static mesh instances by `(mesh_id, mat_hash)` and compact contiguous
    /// runs into GPU instancing ranges (`(mesh_id, mat_hash) -> instance_range`).
    #[must_use]
    pub fn sort_and_batch_instances<T, F>(items: Vec<T>, key_fn: F) -> InstanceBatchPlan<T>
    where
        F: Fn(&T) -> (u32, u64),
    {
        let original_draw_calls = items.len();
        if items.is_empty() {
            return InstanceBatchPlan {
                sorted_instances: items,
                batches: Vec::new(),
                original_draw_calls: 0,
                compacted_draw_calls: 0,
            };
        }

        let mut keyed: Vec<(InstanceBatchKey, T)> = items
            .into_iter()
            .map(|item| {
                let (mesh_id, mat_hash) = key_fn(&item);
                (InstanceBatchKey { mesh_id, mat_hash }, item)
            })
            .collect();
        keyed.sort_by_key(|(k, _)| *k);

        let mut sorted_instances = Vec::with_capacity(original_draw_calls);
        let mut batches = Vec::new();
        let mut current_key = keyed[0].0;
        let mut run_start = 0u32;
        let mut run_len = 0u32;

        for (idx, (key, item)) in keyed.into_iter().enumerate() {
            sorted_instances.push(item);
            if idx == 0 {
                current_key = key;
                run_start = 0;
                run_len = 1;
            } else if key == current_key {
                run_len += 1;
            } else {
                batches.push(InstanceBatchRange {
                    key: current_key,
                    first_instance: run_start,
                    instance_count: run_len,
                });
                current_key = key;
                run_start = idx as u32;
                run_len = 1;
            }
        }
        if run_len > 0 {
            batches.push(InstanceBatchRange {
                key: current_key,
                first_instance: run_start,
                instance_count: run_len,
            });
        }

        let compacted_draw_calls = batches.len();
        InstanceBatchPlan {
            sorted_instances,
            batches,
            original_draw_calls,
            compacted_draw_calls,
        }
    }

    /// Zero-clone index-indirection variant returning sorted original indices + batch ranges.
    #[must_use]
    pub fn sort_and_batch_indices(keys: &[(u32, u64)]) -> InstanceBatchPlan<usize> {
        let indices: Vec<usize> = (0..keys.len()).collect();
        Self::sort_and_batch_instances(indices, |&idx| keys[idx])
    }

    /// Build a quick lookup map `InstanceBatchKey -> InstanceBatchRange`.
    #[must_use]
    pub fn batch_range_map<T>(plan: &InstanceBatchPlan<T>) -> HashMap<InstanceBatchKey, InstanceBatchRange> {
        plan.batches.iter().copied().map(|b| (b.key, b)).collect()
    }
}

// ============================================================================
// 6. Comprehensive Unit & Live Hardware Metal `wgpu 30` Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_causal_splats::{advect_causal_splats_cpu, f16_to_f32};
    use crate::gpu_foliage_cull::cull_foliage_cpu;
    use crate::WgpuRenderDevice;

    fn readback_rgba16f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 4]> {
        let unpadded_row = width * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mst_test_hdr_readback"),
            size: (padded_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mst_test_hdr_copy"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
        complete_mst_mapped_read(poll_res, &rx).expect("MST HDR texture readback failed");

        let pixels = {
            let mapped = slice
                .get_mapped_range()
                .expect("mapped range must be available after Ok(Ok(()))");
            let mut pixels = Vec::with_capacity((width * height) as usize);
            for y in 0..(height as usize) {
                let base = y * (padded_row as usize);
                for x in 0..(width as usize) {
                    let o = base + x * 8;
                    let mut raw_u16 = [0u16; 4];
                    bytemuck::cast_slice_mut::<u16, u8>(&mut raw_u16)
                        .copy_from_slice(&mapped[o..o + 8]);
                    pixels.push([
                        f16_to_f32(raw_u16[0]),
                        f16_to_f32(raw_u16[1]),
                        f16_to_f32(raw_u16[2]),
                        f16_to_f32(raw_u16[3]),
                    ]);
                }
            }
            pixels
        };
        staging.unmap();
        pixels
    }

    #[derive(Debug, PartialEq, Eq)]
    enum MstReadbackError {
        Poll(String),
        ChannelClosed,
        MapAsync(String),
    }

    /// wgpu-30 Idle-safe readback completion: when `device.poll` succeeds, wait for the callback;
    /// when `device.poll` fails, drain non-blockingly (`try_recv`) so a failed/lost device never
    /// deadlocks on `rx.recv()`. Callers must only `unmap()` when this returns `Ok(())`.
    fn complete_mst_mapped_read<P, M>(
        poll_res: Result<P, impl std::fmt::Display>,
        rx: &std::sync::mpsc::Receiver<Result<(), M>>,
    ) -> Result<(), MstReadbackError>
    where
        M: std::fmt::Display,
    {
        match poll_res {
            Ok(_) => match rx.recv() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(MstReadbackError::MapAsync(e.to_string())),
                Err(_) => Err(MstReadbackError::ChannelClosed),
            },
            Err(poll_err) => match rx.try_recv() {
                Ok(Err(e)) => Err(MstReadbackError::MapAsync(e.to_string())),
                _ => Err(MstReadbackError::Poll(poll_err.to_string())),
            },
        }
    }

    #[test]
    fn ground_deform_mass_conservation_berm_and_gpu_upload() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
            return;
        };

        let mut field = GroundDeformField::new(device, queue, [-32.0, -32.0], [64.0, 64.0]);
        assert!(!field.is_dirty(), "initial upload clears dirty flag");
        assert_eq!(field.bounds_uniform(), [-32.0, -32.0, 1.0 / 64.0, 1.0 / 64.0]);

        let mass_before = field.total_height_mass();
        let displaced = field.stamp_footprint(0.0, 0.0, 0.75, 0.14, [2.0, 0.5], true);
        assert!(displaced > 0.2, "footprint must displace non-trivial volume (got {displaced})");
        assert!(field.is_dirty(), "stamp_footprint must set dirty flag");

        let center = field.sample_cpu(0.0, 0.0);
        let rim = field.sample_cpu(1.05, 0.0);
        assert!(
            center[0] < -0.08,
            "footprint center must be depressed (got {})",
            center[0]
        );
        assert!(
            rim[0] > 0.005,
            "footprint perimeter must form a raised rim berm (got {})",
            rim[0]
        );
        assert!(center[1] > 0.45, "center compaction must increase (got {})", center[1]);
        assert!(center[2] > 0.20, "snow/mud stamp must raise wetness (got {})", center[2]);
        assert!(center[3] < 0.05, "fresh footprint trail_age must reset near 0");

        let mass_after = field.total_height_mass();
        assert!(
            (mass_after - mass_before).abs() < 1e-4,
            "footprint stamp must conserve height mass (before={mass_before}, after={mass_after})"
        );

        // Upload dirty Rgba16Float texture to live Metal
        assert!(field.upload_if_dirty(queue));
        assert!(!field.is_dirty());
        assert!(!field.upload_if_dirty(queue), "clean field should skip redundant upload");

        // Step weather recovery with rain + snowfall
        let pre_center_h = field.sample_cpu(0.0, 0.0)[0];
        field.step_recovery(2.0, 0.8, 0.03);
        assert!(field.is_dirty());
        let post_center = field.sample_cpu(0.0, 0.0);
        assert!(
            post_center[0] > pre_center_h,
            "recovery + snow accumulation must raise footprint floor ({pre_center_h} -> {})",
            post_center[0]
        );
        assert!(post_center[2] > center[2], "rain wetness must pool into footprint bowl");
        assert!(field.upload_if_dirty(queue));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("ground deform upload poll failed");
    }

    #[test]
    fn ground_pbr_texture_set_6_layer_array_and_wgsl_validation_on_metal() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
            return;
        };

        let tex_set = GroundPbrTextureSet::procedural_default(device, queue);
        assert_eq!(tex_set.albedo_array_texture().size().width, GROUND_PBR_TEX_SIZE);
        assert_eq!(tex_set.albedo_array_texture().size().height, GROUND_PBR_TEX_SIZE);
        assert_eq!(
            tex_set.albedo_array_texture().size().depth_or_array_layers,
            GROUND_PBR_LAYER_COUNT
        );
        assert_eq!(tex_set.albedo_array_texture().mip_level_count(), GROUND_PBR_MIP_LEVELS);
        assert_eq!(
            tex_set.normal_height_array_texture().size().depth_or_array_layers,
            GROUND_PBR_LAYER_COUNT
        );

        // Guarantee every procedural fallback layer has real high-frequency micro-detail (never flat)
        for (i, stddev) in tex_set.layer_luma_stddev().iter().enumerate() {
            assert!(
                *stddev > 0.025,
                "layer {i} procedural albedo must have rich micro-detail variance, got stddev={stddev}"
            );
        }

        // Compile GROUND_PBR_EVAL_WGSL inside a real fragment shader on live Metal & evaluate outdoor vs cave mode!
        let deform = GroundDeformField::new(device, queue, [-64.0, -64.0], [128.0, 128.0]);
        let test_wgsl = format!(
            r#"
{GROUND_PBR_EVAL_WGSL}

@group(0) @binding(0) var<uniform> u_ground: GroundPbrUniforms;
@group(0) @binding(1) var albedo_arr: texture_2d_array<f32>;
@group(0) @binding(2) var norm_h_arr: texture_2d_array<f32>;
@group(0) @binding(3) var macro_tex: texture_2d<f32>;
@group(0) @binding(4) var deform_tex: texture_2d<f32>;
@group(0) @binding(5) var tex_samp: sampler;

struct VsOut {{
    @builtin(position) pos: vec4<f32>,
    @location(0) world_xz: vec2<f32>,
}};

@vertex
fn vs_ground_smoke(@builtin(vertex_index) vid: u32) -> VsOut {{
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.5, 1.0);
    out.world_xz = p * 8.0;
    return out;
}}

@fragment
fn fs_ground_smoke(in: VsOut) -> @location(0) vec4<f32> {{
    let surf = eval_ground_pbr(
        vec3<f32>(in.world_xz.x, 0.6, in.world_xz.y),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 4.0, 6.0),
        u_ground,
        albedo_arr,
        norm_h_arr,
        macro_tex,
        deform_tex,
        tex_samp,
    );
    return vec4<f32>(surf.albedo, surf.roughness);
}}
"#
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mst_ground_pbr_eval_smoke"),
            source: wgpu::ShaderSource::Wgsl(test_wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mst_ground_pbr_smoke_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mst_ground_pbr_smoke_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mst_ground_pbr_smoke_pipe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ground_smoke"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ground_smoke"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let rt = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_ground_pbr_smoke_rt"),
            size: wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let rt_view = rt.create_view(&Default::default());

        let mut avg_luma = [0.0_f32; 2];
        for (idx, is_cave) in [false, true].into_iter().enumerate() {
            let u = GroundPbrUniforms::from_deform(&deform, 0.0, 68.0, is_cave, 0.25);
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mst_ground_pbr_smoke_u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mst_ground_pbr_smoke_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tex_set.albedo_array_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            tex_set.normal_height_array_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(tex_set.macro_mask_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(deform.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(tex_set.sampler()),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mst_ground_pbr_smoke_enc"),
            });
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mst_ground_pbr_smoke_rp"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &rt_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&pipe);
                rp.set_bind_group(0, &bg, &[]);
                rp.draw(0..3, 0..1);
            }
            queue.submit(Some(enc.finish()));
            let px = readback_rgba16f_texture(device, queue, &rt, 32, 32);
            avg_luma[idx] = px
                .iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .sum::<f32>()
                / (px.len() as f32);
        }
        assert!(
            avg_luma[0] > avg_luma[1] * 2.0,
            "cave mode must render dark wet cavern ground instead of bright coastal tan sand (outdoor={:.4}, cave={:.4})",
            avg_luma[0],
            avg_luma[1]
        );
    }

    #[test]
    fn ground_foliage_scatter_determinism_trample_and_metal_indirect_draw() {
        let cfg = GroundScatterConfig {
            bounds_min_xz: [-40.0, -40.0],
            bounds_max_xz: [40.0, 40.0],
            water_level_y: 0.0,
            is_cave: false,
            target_count: 40_000,
            seed: 4242,
            ..GroundScatterConfig::default()
        };
        let sampler = |x: f32, z: f32| -> (f32, Vec3) {
            let h = 1.5 + 0.6 * (x * 0.08).sin() * (z * 0.08).cos();
            (h, Vec3::Y)
        };

        let s1 = generate_ground_scatter(&cfg, sampler);
        let s2 = generate_ground_scatter(&cfg, sampler);
        assert_eq!(s1, s2, "blue-noise scatter must be 100% deterministic");
        assert!(
            s1.total_instances() >= 30_000,
            "expected dense 40k-class scatter, got {}",
            s1.total_instances()
        );
        for (i, &c) in s1.species_counts().iter().enumerate() {
            assert!(c > 1_000, "species {i} should have ample instances (got {c})");
        }

        // Verify radial trample parting math
        let mut spheres = [[0.0; 4]; MAX_TRAMPLE_SPHERES];
        spheres[0] = [0.0, 1.5, 0.0, 1.5];
        let root_pinned = eval_trample_bend_offset(Vec3::new(0.5, 1.5, 0.0), 0.0, 1.0, &spheres);
        assert_eq!(root_pinned, Vec3::ZERO, "blade root must stay strictly pinned");

        let tip_right = eval_trample_bend_offset(Vec3::new(0.5, 1.5, 0.0), 1.0, 1.0, &spheres);
        assert!(tip_right.x > 0.25, "trample must bend grass radially +X (got {:?})", tip_right);
        assert!(tip_right.y < -0.1, "trample must depress bent blade tip downward (got {:?})", tip_right);

        let pebble_rigid = eval_trample_bend_offset(Vec3::new(0.5, 1.5, 0.0), 1.0, 0.0, &spheres);
        assert_eq!(pebble_rigid, Vec3::ZERO, "pebbles (wind_flex=0) must not bend");

        let far_unaffected = eval_trample_bend_offset(Vec3::new(4.0, 1.5, 0.0), 1.0, 1.0, &spheres);
        assert_eq!(far_unaffected, Vec3::ZERO, "grass outside trample sphere must be unaffected");

        // Verify CPU reference culling via gpu_foliage_cull on species 0
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 12.0), 60.0, 16.0 / 9.0);
        cam.look_at(Vec3::new(0.0, 1.5, -5.0), Vec3::Y);
        let vp = cam.view_projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);
        let grass_slice = &s1.per_species[0];
        let u_cull = GpuCullUniforms::from_frustum(
            &frustum,
            cam.position,
            grass_slice.len() as u32,
            Vec3::new(3.0, 0.0, 1.0),
            1.2,
        );
        let templates = [GpuDrawIndexedIndirect::template(15, 0, 0, 0); FOLIAGE_LOD_COUNT];
        let cpu_res = cull_foliage_cpu(grass_slice, &u_cull, &templates);
        assert!(
            cpu_res.total_visible() > 0 && cpu_res.total_visible() < grass_slice.len() as u32,
            "frustum culling must keep visible subset (visible={}, total={})",
            cpu_res.total_visible(),
            grass_slice.len()
        );

        // Live Metal GPU indirect culling + HDR Rgba16Float + Depth32Float render pass
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
            return;
        };

        let mut foliage_gpu = GroundFoliageScatterGpu::new(device, &s1)
            .expect("GroundFoliageScatterGpu initialization must succeed");
        foliage_gpu.set_trample_spheres(spheres);

        // Verify custom .fpm mesh hot-swap on Wildflower slot
        let (custom_v, custom_i) = build_procedural_species_mesh(GroundFoliageSpecies::Wildflower);
        foliage_gpu.upload_species_mesh(
            device,
            queue,
            GroundFoliageSpecies::Wildflower,
            &custom_v,
            &custom_i,
        );

        let w = 128u32;
        let h = 72u32;
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_test_foliage_hdr"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_test_foliage_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());

        foliage_gpu.update_frame_uniforms(
            queue,
            vp,
            cam.position,
            Vec3::new(3.5, 0.0, 1.2),
            1.5,
            Vec3::new(0.4, 0.85, 0.3).normalize(),
            [1.4, 1.3, 1.1],
            0.25,
            false,
        );

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mst_test_foliage_enc"),
        });
        foliage_gpu.encode_cull(
            queue,
            &mut enc,
            &frustum,
            cam.position,
            Vec3::new(3.5, 0.0, 1.2),
            1.5,
            [30.0, 75.0, 180.0],
        );
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mst_test_foliage_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            foliage_gpu.draw_into_hdr_pass(&mut rp);
        }
        queue.submit(Some(enc.finish()));

        let pixels = readback_rgba16f_texture(device, queue, &hdr_tex, w, h);
        let lit_pixels = pixels
            .iter()
            .filter(|p| p[0] + p[1] + p[2] > 0.02)
            .count();
        assert!(
            lit_pixels > 50,
            "GPU indirect ground foliage pass must draw visible pixels into HDR (got {lit_pixels})"
        );
    }

    #[test]
    fn causal_niagara_field_spawning_advection_and_depth_occluded_metal_composite() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
            return;
        };

        let mut field = CausalNiagaraFieldGpu::new(device, None, 4_096);
        assert_eq!(field.capacity(), 4_096);
        assert!(field.specs().torch_smoke_rate > 0.0);

        // Anchor campfire/torch in front of camera (z = -6.0)
        field.set_torch_anchors(&[TorchEmitterAnchor::new(Vec3::new(0.0, 0.5, -6.0), 1.5, 0.6)]);

        // Spawn bursts: footstep dust/snow + harvest sparks + continuous NS_2DGasTorch + NS_Dusty
        let n_step = field.emit_footstep_burst(Vec3::new(-0.8, 0.6, -5.0), Vec3::new(1.0, 0.0, 0.0), true, false);
        let n_hit = field.emit_impact_burst(Vec3::new(0.8, 1.0, -5.0), [3.5, 1.8, 0.4], 32);
        assert!(n_step >= 10);
        assert_eq!(n_hit, 32);

        for _ in 0..8 {
            field.tick_emitters(0.05, Vec3::new(0.0, 1.6, 0.0), true);
        }
        let active = field.active_splat_count();
        assert!(active > 60, "expected active torch/spore/burst splats, got {active}");

        // Verify CPU advection moves splats under causal field
        let mut cpu_copy = field.splats.clone();
        let mut u = *field.field_uniforms();
        u.dt = 1.0 / 30.0;
        u.time = 0.5;
        u.splat_count = field.capacity() as u32;
        let pre_pos = cpu_copy[0].position();
        advect_causal_splats_cpu(&mut cpu_copy, &field.anchors, &u);
        assert!(
            (cpu_copy[0].position() - pre_pos).length() > 1e-4,
            "causal field advection must move spawned splat"
        );

        // Spawn a bright test splat directly in front of camera at z = -4.0 (view depth = 4.0 m)
        field.spawn_splat(
            CausalGaussianSplat::new(
                Vec3::new(0.0, 1.5, -4.0),
                Vec3::ZERO,
                Vec3::splat(0.45),
                Quat::IDENTITY,
                [4.0, 2.0, 0.8],
                0.95,
                CausalMaterialKind::Smoke,
                0.1,
                0.5,
                0.25, // Past fade-in window so alpha is full
            ),
            CausalSplatAnchor::free(),
            5.0,
        );

        let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 0.0), 60.0, 16.0 / 9.0);
        camera.look_at(Vec3::new(0.0, 1.5, -6.0), Vec3::Y);

        let w = 128u32;
        let h = 72u32;
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_test_niagara_hdr"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mst_test_niagara_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());

        // Pass A: clear depth to 1.0 (unoccluded sky) -> splat must composite bright HDR energy!
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mst_test_niagara_unoccluded"),
        });
        {
            let _clear_rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mst_test_clear_unoccluded"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        field.encode_gpu_step(queue, &mut enc, &camera, w, h, 1.0 / 60.0, 0.5);
        field.composite_into_hdr(device, &mut enc, &hdr_view, &depth_view);
        queue.submit(Some(enc.finish()));

        let unoccluded_px = readback_rgba16f_texture(device, queue, &hdr_tex, w, h);
        let unoccluded_energy: f64 = unoccluded_px
            .iter()
            .map(|p| (p[0] as f64) + (p[1] as f64) + (p[2] as f64))
            .sum();
        assert!(
            unoccluded_energy > 25.0,
            "unoccluded 4D causal splats must render bright HDR energy (got {unoccluded_energy:.2})"
        );

        // Pass B: clear depth to 0.0 (opaque cave wall right at camera near plane!) -> splats must be occluded!
        let mut enc_occ = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mst_test_niagara_occluded"),
        });
        {
            let _clear_rp = enc_occ.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mst_test_clear_occluded"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        field.composite_into_hdr(device, &mut enc_occ, &hdr_view, &depth_view);
        queue.submit(Some(enc_occ.finish()));

        let occluded_px = readback_rgba16f_texture(device, queue, &hdr_tex, w, h);
        let occluded_energy: f64 = occluded_px
            .iter()
            .map(|p| (p[0] as f64) + (p[1] as f64) + (p[2] as f64))
            .sum();
        assert!(
            occluded_energy < 1e-3,
            "splats behind opaque cave wall depth buffer must be completely occluded (got {occluded_energy:.4})"
        );
    }

    #[test]
    fn nanite_batching_helper_mega_mesh_dag_and_instance_compaction() {
        let helper = NaniteBatchingHelper::new();
        assert!(!helper.is_mega_mesh(2_500));
        assert!(helper.is_mega_mesh(8_001));

        // Build a synthetic 9,800-triangle undulating cave wall mesh (> 8,000 threshold!)
        let grid_n = 71usize; // 70 * 70 * 2 = 9,800 triangles
        let mut positions = Vec::with_capacity(grid_n * grid_n);
        let mut normals = Vec::with_capacity(grid_n * grid_n);
        let mut uvs = Vec::with_capacity(grid_n * grid_n);
        for z in 0..grid_n {
            for x in 0..grid_n {
                let fx = (x as f32) * 0.4;
                let fz = (z as f32) * 0.4;
                let fy = 1.5 * (fx * 0.3).sin() * (fz * 0.25).cos();
                positions.push([fx, fy, fz]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([x as f32 / (grid_n as f32), z as f32 / (grid_n as f32)]);
            }
        }
        let mut indices = Vec::with_capacity((grid_n - 1) * (grid_n - 1) * 6);
        for z in 0..(grid_n - 1) {
            for x in 0..(grid_n - 1) {
                let i0 = (z * grid_n + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + (grid_n as u32);
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        assert_eq!(indices.len() / 3, 9_800);

        // Small mesh below threshold returns Ok(None)
        let small = helper
            .build_mega_mesh_dag("SM_Small_Fern", &positions, &normals, &uvs, &indices[..300])
            .expect("small mesh check must not error");
        assert!(small.is_none());

        // Mega-mesh > 8,000 tris builds full multi-LOD Cluster DAG via ClusterDagBuilder
        let built = helper
            .build_mega_mesh_dag("SM_Cave_Part_01", &positions, &normals, &uvs, &indices)
            .expect("mega mesh build must succeed")
            .expect("9,800-tri mesh must exceed 8,000 threshold");

        assert_eq!(built.stats.original_triangles, 9_800);
        assert!(built.stats.lod_count >= 2, "expected multi-LOD DAG, got {}", built.stats.lod_count);
        assert!(
            built.stats.total_clusters >= 80,
            "expected >= 80 clusters for 9,800 tris, got {}",
            built.stats.total_clusters
        );
        assert!(
            built.stats.coarsest_lod_compression_ratio > 1.5,
            "coarsest LOD must compress triangles (ratio={})",
            built.stats.coarsest_lod_compression_ratio
        );

        // Collapse 1,031 repeated static cave ferns/grass across 8 (mesh_id, mat_hash) buckets into 8 draws!
        #[derive(Clone, Debug)]
        struct CaveProp {
            mesh_id: u32,
            mat_hash: u64,
            world_idx: usize,
        }
        let buckets: [(u32, u64); 8] = [
            (101, 0xAAAA_0001),
            (101, 0xAAAA_0002),
            (102, 0xBBBB_0001),
            (103, 0xCCCC_0001),
            (104, 0xDDDD_0001),
            (105, 0xEEEE_0001),
            (106, 0xFFFF_0001),
            (107, 0x1111_0001),
        ];
        let mut props = Vec::with_capacity(1_031);
        for i in 0..1_031usize {
            let (mesh_id, mat_hash) = buckets[(i * 7 + 3) % buckets.len()];
            props.push(CaveProp {
                mesh_id,
                mat_hash,
                world_idx: i,
            });
        }

        let plan = NaniteBatchingHelper::sort_and_batch_instances(props, |p| (p.mesh_id, p.mat_hash));
        assert_eq!(plan.original_draw_calls, 1_031);
        assert_eq!(plan.compacted_draw_calls, 8);
        assert!(plan.draw_call_reduction_ratio() > 120.0);

        let mut covered = 0u32;
        for batch in &plan.batches {
            assert_eq!(batch.first_instance, covered);
            let slice = &plan.sorted_instances
                [batch.first_instance as usize..(batch.first_instance + batch.instance_count) as usize];
            for item in slice {
                assert_eq!(item.mesh_id, batch.key.mesh_id);
                assert_eq!(item.mat_hash, batch.key.mat_hash);
                let _ = item.world_idx;
            }
            covered += batch.instance_count;
        }
        assert_eq!(covered, 1_031);
    }

    #[test]
    fn mst_complete_mapped_read_handles_poll_map_and_disconnect_without_deadlock() {
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx.send(Ok(())).unwrap();
        assert_eq!(complete_mst_mapped_read(Ok::<(), &str>(()), &rx), Ok(()));

        // Poll error with empty channel must return Poll non-blockingly (no deadlock).
        let (_tx_hold, rx_empty) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        assert_eq!(
            complete_mst_mapped_read(Err::<(), _>("device lost"), &rx_empty),
            Err(MstReadbackError::Poll("device lost".into()))
        );

        // Poll error with already-queued map_async error surfaces MapAsync.
        let (tx_map_err, rx_map_err) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx_map_err.send(Err("aborted")).unwrap();
        assert_eq!(
            complete_mst_mapped_read(Err::<(), _>("poll failed"), &rx_map_err),
            Err(MstReadbackError::MapAsync("aborted".into()))
        );

        // Poll Ok + map_async error surfaces MapAsync.
        let (tx_err, rx_err) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx_err.send(Err("buffer destroyed")).unwrap();
        assert_eq!(
            complete_mst_mapped_read(Ok::<(), &str>(()), &rx_err),
            Err(MstReadbackError::MapAsync("buffer destroyed".into()))
        );

        // Poll Ok + disconnected sender surfaces ChannelClosed.
        let (tx_drop, rx_drop) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        drop(tx_drop);
        assert_eq!(
            complete_mst_mapped_read(Ok::<(), &str>(()), &rx_drop),
            Err(MstReadbackError::ChannelClosed)
        );
    }

    #[test]
    fn mst_ground_validates_under_strict_webgpu_default_limits_and_nan_deform_guard() {
        // Static WGSL storage-buffer budget check across all MST WGSL modules.
        for (name, src, expected) in [
            ("GROUND_PBR_EVAL_WGSL", GROUND_PBR_EVAL_WGSL, 0usize),
            ("GROUND_FOLIAGE_TYPES_WGSL", GROUND_FOLIAGE_TYPES_WGSL, 0usize),
            ("NIAGARA_DEPTH_COMPOSITE_WGSL", NIAGARA_DEPTH_COMPOSITE_WGSL, 4usize),
        ] {
            let count = src.matches("var<storage").count();
            assert_eq!(count, expected, "{name} storage buffer count drifted");
            assert!(count <= MST_GROUND_MAX_STORAGE_BUFFERS_PER_STAGE as usize);
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mst_ground_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut field = GroundDeformField::new(&device, &queue, [-32.0, -32.0], [64.0, 64.0]);
        // Poisoned NaN / Inf footprint stamps must be rejected cleanly without corrupting the grid.
        assert_eq!(field.stamp_footprint(f32::NAN, 0.0, 0.5, 0.1, [0.0, 0.0], true), 0.0);
        assert_eq!(field.stamp_footprint(0.0, 0.0, f32::INFINITY, 0.1, [0.0, 0.0], true), 0.0);
        assert_eq!(field.stamp_footprint(0.0, 0.0, 0.5, f32::NAN, [0.0, 0.0], true), 0.0);
        assert_eq!(field.stamp_footprint(0.0, 0.0, 0.5, 0.1, [f32::NAN, 0.0], true), 0.0);
        assert!(!field.is_dirty(), "rejected non-finite stamps must not mark field dirty");
        assert!(field.total_height_mass().is_finite());

        // Valid stamp + procedural texture set + Niagara depth composite shader validate on strict limits.
        let displaced = field.stamp_footprint(0.0, 0.0, 0.75, 0.12, [1.0, 0.0], true);
        assert!(displaced > 0.1);
        assert!(field.upload_if_dirty(&queue));
        let _tex_set = GroundPbrTextureSet::procedural_default(&device, &queue);
        let _niagara_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mst_strict_niagara_depth_composite"),
            source: wgpu::ShaderSource::Wgsl(NIAGARA_DEPTH_COMPOSITE_WGSL.into()),
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("strict limits MST poll failed");

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default() MST ground validation error: {err:?}"
        );
    }
}
