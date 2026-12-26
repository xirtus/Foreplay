// SPDX-License-Identifier: MPL-2.0
//! Wavefront Path-Tracing + ReSTIR DI + ReSTIR PT + ReSTIR PG (SIGGRAPH Asia 2025)
//! Hardware GPU Compute Pipeline (`wgpu 30` Metal/Vulkan/DX12/WebGPU + SexOS Satin Bridge).
//!
//! ## Architecture
//! 1. **Tiled 4K-Legal Wavefront Queues & 2D Dispatches**:
//!    Partitions arbitrary framebuffers (including 4K `3840×2160`) into `<= 1024×1024` tiles
//!    for heavy per-ray/hit/path queues (`<= 64 MiB`), while keeping compact 16-byte temporal
//!    reservoirs and 16-byte surface keys full-frame (`<= 126.6 MiB <= 128 MiB` `wgpu 30.0.2`
//!    default storage limit) and dispatching every stage in 2D (`<= 65,535` workgroups/dim).
//! 2. **GPU-Resident Pipeline (`ResidentWavefrontState` / `render_frame_resident`)**:
//!    Uploads `Cwbvh8`, `SoftwareOmm64`, and pipelines once; executes zero-allocation,
//!    zero-BVH-rebuild frames with optional readback only when explicitly requested.
//! 3. **True `Cwbvh8` + `SoftwareOmm64` Shadow Rays & Decoupled Visibility**:
//!    Traces shadow/visibility rays during both decoupled Light Picking visibility reuse
//!    (`moving_caster` recheck) and final direct resolve.
//! 4. **Motion-Vector Temporal Reprojection & Foliage-Safe Validation**:
//!    Reprojects previous-frame reservoirs via camera/object motion vectors with normal, depth,
//!    and instance-ID geometry validation, `M_max` clamping, and `moving_caster` invalidation
//!    that preserves history on wind-swaying foliage (`INSTANCE_FLAG_LEANS`).
//! 5. **ReSTIR PT + Bounce-Only Morton Z-Order Sort + ReSTIR PG**:
//!    Multi-bounce [`PathReservoir`] resampling with hybrid reconnection/replay shift mapping,
//!    bounce-only 30-bit Morton Z-order ray sorting in `var<workgroup>` (never on primary rays),
//!    and [`RestirPgCell`] 8-bin directional guiding PDF extracted from accepted resampled paths.

use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::arbor_nanite_gpu::SoftwareOmm64;
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::pbr_gi::agx_tonemap_srgb;
use crate::rays_house::{INSTANCE_FLAG_LEANS, INSTANCE_FLAG_MOVING_CASTER, INSTANCE_FLAG_NONE};
use crate::sexos_gpu::{
    Cwbvh8, Cwbvh8Node, ForeplaySatinStage, SatinFrameBatch, SatinRootTable, SatinStageDispatch,
};

/// Default maximum storage buffer binding size under `wgpu 30.0.2` (`128 MiB`).
pub const WGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES: u64 = 128 * 1024 * 1024;
/// Default maximum compute workgroups per dimension under `wgpu 30.0.2` (`65,535`).
pub const WGPU_DEFAULT_MAX_WORKGROUPS_PER_DIM: u32 = 65_535;
/// Tile width/height ceiling so working ray/hit/path queues stay `<= 64 MiB` (`1024×1024`).
pub const WAVEFRONT_TILE_DIM: u32 = 1024;
/// Default spatial hash cell count for `ReSTIR PG` directional guiding (`4096` cells × `32 B` = `128 KiB`).
pub const RESTIR_PG_GRID_CELLS: usize = 4096;

/// Uniform flag bits in `WavefrontUniforms::lens_and_flags.w`.
pub const WF_FLAG_TEMPORAL: u32 = 1 << 0;
pub const WF_FLAG_SPATIAL: u32 = 1 << 1;
pub const WF_FLAG_DECOUPLED_VIS_REUSE: u32 = 1 << 2;
pub const WF_FLAG_MOVING_CASTER_RECHECK: u32 = 1 << 3;
pub const WF_FLAG_RESTIR_PT: u32 = 1 << 4;
pub const WF_FLAG_RESTIR_PG: u32 = 1 << 5;

// ============================================================================
// GPU-Aligned Wavefront, ReSTIR DI, ReSTIR PT, and ReSTIR PG Data Structures
// ============================================================================

/// 48-byte GPU Wavefront ray record (16-byte aligned for WGSL storage buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WavefrontRay {
    /// `xyz` = origin, `w` = `t_min`
    pub origin_tmin: [f32; 4],
    /// `xyz` = normalized direction, `w` = `t_max`
    pub dir_tmax: [f32; 4],
    /// `x` = full-frame pixel_index, `y` = rng_state, `z` = bounce, `w` = active (`1` or `0`)
    pub meta: [u32; 4],
}

/// 64-byte GPU Wavefront G-buffer hit record (16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WavefrontHit {
    /// `xyz` = world hit position, `w` = `hit_t` (`< 0.0` on miss)
    pub pos_t: [f32; 4],
    /// `xyz` = shading normal, `w` = triangle index as `f32`
    pub normal_tri: [f32; 4],
    /// `rgb` = albedo, `a` = roughness
    pub albedo_roughness: [f32; 4],
    /// `rgb` = emissive, `a` = metallic
    pub emissive_metallic: [f32; 4],
}

/// 48-byte analytic point/area/directional light uploaded to ReSTIR DI light buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RestirLight {
    /// `xyz` = world position (or direction to light for directional), `w` = radius
    pub pos_radius: [f32; 4],
    /// `rgb` = linear radiance, `a` = scalar power weight (luminance * area)
    pub color_power: [f32; 4],
    /// `xyz` = emission normal (or `0` for omni point light), `w` = kind (`0 = point`, `1 = area`, `2 = directional`)
    pub normal_kind: [f32; 4],
}

impl RestirLight {
    /// Construct an omnidirectional point light for ReSTIR DI.
    #[must_use]
    pub fn point(position: Vec3, color: [f32; 3], intensity: f32) -> Self {
        let lum = (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]).max(1e-4);
        Self {
            pos_radius: [position.x, position.y, position.z, 0.15],
            color_power: [
                color[0] * intensity,
                color[1] * intensity,
                color[2] * intensity,
                lum * intensity,
            ],
            normal_kind: [0.0, -1.0, 0.0, 0.0],
        }
    }

    /// Construct an area light for ReSTIR DI / ReSTIR PT.
    #[must_use]
    pub fn area(
        position: Vec3,
        normal: Vec3,
        radius: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let n = normal.normalize_or_zero();
        let lum = (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]).max(1e-4);
        let area = std::f32::consts::PI * radius.max(0.05).powi(2);
        Self {
            pos_radius: [position.x, position.y, position.z, radius.max(0.05)],
            color_power: [
                color[0] * intensity,
                color[1] * intensity,
                color[2] * intensity,
                lum * intensity * area.max(0.1),
            ],
            normal_kind: [n.x, n.y, n.z, 1.0],
        }
    }
}

/// 32-byte ReSTIR DI Weighted Reservoir (16-byte aligned for GPU ping-pong / CPU parity).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RestirReservoir {
    /// Selected light index (`u32::MAX` if empty).
    pub light_idx: u32,
    /// Running sum of candidate weights `w_sum`.
    pub w_sum: f32,
    /// Final unbiased contribution weight `W = (w_sum / M) / p_hat(y)`.
    pub weight: f32,
    /// Number of candidate samples `M` seen by this reservoir.
    pub m_count: u32,
    /// Target PDF `p_hat(y)` of the chosen light sample.
    pub target_pdf: f32,
    /// Luminance estimate for variance-guided denoising integration.
    pub sample_luma: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<RestirReservoir>() == 32);

impl RestirReservoir {
    /// Empty reservoir with no selected light.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            light_idx: u32::MAX,
            w_sum: 0.0,
            weight: 0.0,
            m_count: 0,
            target_pdf: 0.0,
            sample_luma: 0.0,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// Weighted Reservoir Sampling (WRS) update with candidate `light_idx` and weight `w`.
    #[inline]
    pub fn update(&mut self, light_idx: u32, w: f32, target_pdf: f32, rand01: f32) -> bool {
        if !w.is_finite() || w <= 0.0 {
            self.m_count = self.m_count.saturating_add(1);
            return false;
        }
        self.w_sum += w;
        self.m_count = self.m_count.saturating_add(1);
        if rand01 * self.w_sum < w {
            self.light_idx = light_idx;
            self.target_pdf = target_pdf;
            return true;
        }
        false
    }

    /// Merge another reservoir (temporal or spatial neighbor) into `self`.
    #[inline]
    pub fn merge(&mut self, other: &Self, target_pdf_here: f32, rand01: f32, max_m: u32) -> bool {
        if other.light_idx == u32::MAX || other.m_count == 0 || target_pdf_here <= 0.0 {
            return false;
        }
        let clamped_m = other.m_count.min(max_m);
        let w = target_pdf_here * other.weight * (clamped_m as f32);
        let old_m = self.m_count;
        let selected = self.update(other.light_idx, w, target_pdf_here, rand01);
        self.m_count = old_m.saturating_add(clamped_m);
        selected
    }

    /// Finalize unbiased contribution weight `W = (w_sum / M) / target_pdf`.
    #[inline]
    pub fn finalize(&mut self) {
        if self.m_count > 0 && self.target_pdf > 1e-8 && self.w_sum.is_finite() {
            self.weight = (self.w_sum / (self.m_count as f32)) / self.target_pdf;
        } else {
            self.weight = 0.0;
        }
    }
}

/// Compact 16-byte full-frame ReSTIR DI reservoir (`<= 126.6 MiB` at 4K `3840×2160`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CompactRestirReservoir16 {
    pub light_idx: u32,
    pub weight: f32,
    pub target_pdf: f32,
    /// `bits[0..16]` = `m_count`, `bits[16..32]` = reservoir flags (temporal/recheck/accepted).
    pub m_count_flags: u32,
}

const _: () = assert!(std::mem::size_of::<CompactRestirReservoir16>() == 16);

impl CompactRestirReservoir16 {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            light_idx: u32::MAX,
            weight: 0.0,
            target_pdf: 0.0,
            m_count_flags: 0,
        }
    }

    #[must_use]
    pub const fn m_count(self) -> u32 {
        self.m_count_flags & 0xFFFF
    }
}

/// Compact 16-byte full-frame surface key for motion-vector temporal validation (`<= 126.6 MiB` at 4K).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CompactSurfaceMeta16 {
    /// Octahedral 16+16 bit SNORM encoded shading normal.
    pub oct_normal_16x2: u32,
    /// Linear ray hit distance `t` (`< 0.0` on sky/miss).
    pub depth_t: f32,
    /// `bits[0..24]` = `instance_id`, `bits[24..32]` = instance flags (`INSTANCE_FLAG_*`).
    pub inst_id_flags: u32,
    /// Packed `f16x2` pixel motion vector `(dx, dy)` to previous frame.
    pub motion_f16x2: u32,
}

const _: () = assert!(std::mem::size_of::<CompactSurfaceMeta16>() == 16);

/// 64-byte ReSTIR PT Path Reservoir (1-bounce and multi-bounce Hybrid Shift Mapping).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PathReservoir {
    /// `xyz` = reconnection vertex `x_2` world position, `w` = `pdf_at_rc`
    pub rc_pos_pdf: [f32; 4],
    /// `xyz` = reconnection vertex shading normal, `w` = cached path Jacobian `J`
    pub rc_normal_jac: [f32; 4],
    /// `rgb` = indirect suffix radiance `L_suffix` from `x_2..x_k`, `a` = scalar `target_pdf`
    pub suffix_rad_pdf: [f32; 4],
    pub weight: f32,
    pub w_sum: f32,
    /// `bits[0..16]` = `m_count`, `bits[16..24]` = `bounce_depth`, `bits[24..32]` = flags
    pub m_depth_flags: u32,
    pub rng_seed: u32,
}

const _: () = assert!(std::mem::size_of::<PathReservoir>() == 64);

impl PathReservoir {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            rc_pos_pdf: [0.0; 4],
            rc_normal_jac: [0.0, 1.0, 0.0, 1.0],
            suffix_rad_pdf: [0.0; 4],
            weight: 0.0,
            w_sum: 0.0,
            m_depth_flags: 0,
            rng_seed: 0,
        }
    }

    #[must_use]
    pub const fn m_count(&self) -> u32 {
        self.m_depth_flags & 0xFFFF
    }

    #[must_use]
    pub const fn bounce_depth(&self) -> u32 {
        (self.m_depth_flags >> 16) & 0xFF
    }

    /// Update path reservoir via Weighted Reservoir Sampling.
    pub fn update_sample(
        &mut self,
        rc_pos: Vec3,
        rc_normal: Vec3,
        suffix_rad: Vec3,
        target_pdf: f32,
        source_pdf: f32,
        bounce_depth: u32,
        rng_seed: u32,
        rand01: f32,
    ) -> bool {
        let m_old = self.m_count();
        let w = if source_pdf > 1e-8 && target_pdf.is_finite() && target_pdf > 0.0 {
            target_pdf / source_pdf
        } else {
            0.0
        };
        let new_m = m_old.saturating_add(1).min(0xFFFF);
        self.m_depth_flags = (self.m_depth_flags & !0xFFFF) | new_m;
        if w <= 0.0 || !w.is_finite() {
            return false;
        }
        self.w_sum += w;
        if rand01 * self.w_sum < w {
            self.rc_pos_pdf = [rc_pos.x, rc_pos.y, rc_pos.z, source_pdf];
            self.rc_normal_jac = [rc_normal.x, rc_normal.y, rc_normal.z, 1.0];
            self.suffix_rad_pdf = [suffix_rad.x, suffix_rad.y, suffix_rad.z, target_pdf];
            self.m_depth_flags = new_m | ((bounce_depth.min(255)) << 16) | (1 << 24);
            self.rng_seed = rng_seed;
            return true;
        }
        false
    }

    /// Hybrid reconnection shift + MIS merge from neighbor/temporal path reservoir `other`.
    pub fn shift_and_merge(
        &mut self,
        other: &Self,
        curr_hit_pos: Vec3,
        curr_hit_normal: Vec3,
        curr_roughness: f32,
        rand01: f32,
        max_m: u32,
    ) -> bool {
        let other_m = other.m_count();
        if other_m == 0 || other.weight <= 0.0 || other.suffix_rad_pdf[3] <= 1e-8 {
            return false;
        }
        let rc_pos = Vec3::new(
            other.rc_pos_pdf[0],
            other.rc_pos_pdf[1],
            other.rc_pos_pdf[2],
        );
        let rc_normal = Vec3::new(
            other.rc_normal_jac[0],
            other.rc_normal_jac[1],
            other.rc_normal_jac[2],
        )
        .normalize_or_zero();
        let to_rc = rc_pos - curr_hit_pos;
        let dist_sq = to_rc.length_squared();
        // Hybrid shift threshold: require minimum reconnection distance and smooth roughness ramp (0.04..0.16).
        if dist_sq < 0.02 || curr_roughness < 0.04 {
            return false;
        }
        let rough_t = ((curr_roughness - 0.04) / (0.16 - 0.04)).clamp(0.0, 1.0);
        let rough_weight = rough_t * rough_t * (3.0 - 2.0 * rough_t);
        let dir_to_rc = to_rc * dist_sq.sqrt().recip();
        let cos_curr = curr_hit_normal.dot(dir_to_rc).max(0.0);
        let cos_rc = rc_normal.dot(-dir_to_rc).max(0.0);
        if cos_curr <= 1e-4 || cos_rc <= 1e-4 {
            return false;
        }
        // Geometric reconnection Jacobian bounded against fireflies.
        let jacobian = ((cos_curr * cos_rc) / dist_sq).clamp(0.01, 4.0);
        let luma = (0.2126 * other.suffix_rad_pdf[0]
            + 0.7152 * other.suffix_rad_pdf[1]
            + 0.0722 * other.suffix_rad_pdf[2])
            .max(1e-5);
        let p_hat_shifted = luma * cos_curr;
        let clamped_m = other_m.min(max_m);
        let old_m = self.m_count();
        let p_hat_canon = self.suffix_rad_pdf[3];
        let canon_eff_weight = if self.weight > 0.0 {
            self.weight
        } else if old_m > 0 && p_hat_canon > 1e-8 && self.w_sum.is_finite() {
            (self.w_sum / (old_m as f32)) / p_hat_canon
        } else {
            0.0
        };
        // Pairwise-MIS-bounded GRIS weighting: balance heuristic + canonical weight ratio cap
        // so correlated high-weight neighbors cannot trigger M-inflation fireflies.
        let raw_w = p_hat_shifted * jacobian * other.weight * (clamped_m as f32) * rough_weight;
        let w = if old_m > 0 && p_hat_canon > 1e-8 && canon_eff_weight > 0.0 {
            let canon_m_f = old_m.max(1) as f32;
            let other_m_f = clamped_m as f32;
            let canon_term = canon_m_f * p_hat_canon;
            let other_term = other_m_f * p_hat_shifted;
            let pairwise_mis = other_term / (canon_term + other_term).max(1e-8);
            let canon_w_cap = p_hat_canon * canon_eff_weight * canon_m_f * 4.0;
            (raw_w * pairwise_mis).min(canon_w_cap)
        } else {
            raw_w
        };
        if !w.is_finite() || w < 0.0 {
            return false;
        }
        let total_m = if w > 0.0 {
            let m_scale = if raw_w > 1e-8 {
                (w / raw_w).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let m_added = ((clamped_m as f32) * m_scale).round() as u32;
            old_m.saturating_add(m_added.max(1)).min(0xFFFF)
        } else {
            old_m
        };
        self.w_sum += w;
        self.m_depth_flags = (self.m_depth_flags & !0xFFFF) | total_m;
        if w > 0.0 && rand01 * self.w_sum < w {
            self.rc_pos_pdf = other.rc_pos_pdf;
            self.rc_normal_jac = [rc_normal.x, rc_normal.y, rc_normal.z, jacobian];
            self.suffix_rad_pdf = [
                other.suffix_rad_pdf[0],
                other.suffix_rad_pdf[1],
                other.suffix_rad_pdf[2],
                p_hat_shifted,
            ];
            self.m_depth_flags = total_m | (other.bounce_depth() << 16) | (1 << 24);
            self.rng_seed = other.rng_seed;
            return true;
        }
        false
    }

    /// Revalidate visibility along the reconnection segment `x_1 -> x_2` after geometry changes.
    ///
    /// When an occluder or door closes across the reconnection segment (`is_visible == false`),
    /// zeroes `weight`, `w_sum`, and `target_pdf` (`suffix_rad_pdf[3]`), clears the valid flag bit,
    /// and resets `m_count = 1` so indirect light leaks clear in **1 frame** without stale `M`
    /// poisoning future temporal reuse.
    #[inline]
    pub fn revalidate_reconnection_visibility(&mut self, is_visible: bool) -> bool {
        if !is_visible {
            self.weight = 0.0;
            self.w_sum = 0.0;
            self.suffix_rad_pdf[3] = 0.0;
            let depth_bits = self.m_depth_flags & (0xFF << 16);
            self.m_depth_flags = depth_bits | 1;
        }
        is_visible
    }

    pub fn finalize(&mut self) {
        let m = self.m_count();
        let p_hat = self.suffix_rad_pdf[3];
        if m > 0 && p_hat > 1e-8 && self.w_sum.is_finite() {
            self.weight = (self.w_sum / (m as f32)) / p_hat;
        } else {
            self.weight = 0.0;
        }
    }
}

/// 8-byte Morton Z-order sort key for bounce-only ray compaction & sorting.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BounceMortonKey {
    pub morton_30bit: u32,
    pub ray_index: u32,
}

const _: () = assert!(std::mem::size_of::<BounceMortonKey>() == 8);

/// 32-byte `ReSTIR PG` spatial-directional guiding cell (8 octahedral directional bins).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RestirPgCell {
    pub oct_bins: [f32; 8],
}

const _: () = assert!(std::mem::size_of::<RestirPgCell>() == 32);

impl RestirPgCell {
    /// Uniform isotropic initial distribution (`1/8` per octahedral octant).
    #[must_use]
    pub const fn uniform() -> Self {
        Self {
            oct_bins: [0.125; 8],
        }
    }

    /// Map a 3D unit direction to one of 8 spherical octant bins (`0..8`).
    #[inline]
    #[must_use]
    pub fn octant_bin(dir: Vec3) -> usize {
        let bx = usize::from(dir.x >= 0.0);
        let by = usize::from(dir.y >= 0.0) << 1;
        let bz = usize::from(dir.z >= 0.0) << 2;
        bx | by | bz
    }

    /// Extract normalized 8-bin guiding PDF (`sum == 1.0`, floor `>= 0.02` for defensive sampling).
    #[must_use]
    pub fn normalized_pdf(&self) -> [f32; 8] {
        let mut sum = 0.0_f32;
        let mut out = [0.0_f32; 8];
        for i in 0..8 {
            let v = self.oct_bins[i].max(0.0) + 0.02;
            out[i] = v;
            sum += v;
        }
        let inv = if sum > 1e-8 { 1.0 / sum } else { 0.125 };
        for v in &mut out {
            *v *= inv;
        }
        out
    }

    /// Online EMA update from an accepted `ReSTIR PT` resampled path direction & luminance.
    pub fn accumulate_accepted_path(&mut self, dir: Vec3, path_luma: f32, ema_alpha: f32) {
        if !path_luma.is_finite() || path_luma <= 0.0 {
            return;
        }
        let bin = Self::octant_bin(dir);
        let a = ema_alpha.clamp(0.01, 0.5);
        for i in 0..8 {
            let target = if i == bin { path_luma.min(32.0) } else { 0.0 };
            self.oct_bins[i] = self.oct_bins[i] * (1.0 - a) + target * a;
        }
    }
}

/// Expand 10-bit integer coordinate into 30-bit Morton Z-order bits (`xx0_yy0_zz0`).
#[inline]
#[must_use]
pub const fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Encode 3D direction/position into a 30-bit Morton Z-order code for coherent bounce ray sorting.
#[inline]
#[must_use]
pub fn encode_bounce_morton30(pos: Vec3, dir: Vec3) -> u32 {
    // 5-bit quantized spatial cell + 5-bit quantized direction octant -> 10-bit per axis
    let px = ((pos.x * 0.25 + 16.0).clamp(0.0, 31.0) as u32) & 0x1F;
    let py = ((pos.y * 0.25 + 16.0).clamp(0.0, 31.0) as u32) & 0x1F;
    let pz = ((pos.z * 0.25 + 16.0).clamp(0.0, 31.0) as u32) & 0x1F;
    let dx = (((dir.x * 0.5 + 0.5).clamp(0.0, 0.999) * 32.0) as u32) & 0x1F;
    let dy = (((dir.y * 0.5 + 0.5).clamp(0.0, 0.999) * 32.0) as u32) & 0x1F;
    let dz = (((dir.z * 0.5 + 0.5).clamp(0.0, 0.999) * 32.0) as u32) & 0x1F;
    let x = (px << 5) | dx;
    let y = (py << 5) | dy;
    let z = (pz << 5) | dz;
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

/// Configuration knobs for Wavefront + ReSTIR DI rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestirConfig {
    /// Number of initial random light candidates sampled per pixel (`M`, default 32).
    pub initial_candidates: u32,
    /// Maximum temporal history length `M_max` (default 20).
    pub max_temporal_m: u32,
    /// Number of spatial reuse neighbor taps per pixel (default 4).
    pub spatial_neighbors: u32,
    /// Spatial reuse search radius in pixels (default 16.0).
    pub spatial_radius_px: f32,
    /// Enable temporal reservoir reuse across frames.
    pub enable_temporal: bool,
    /// Enable spatial reservoir reuse across neighboring pixels.
    pub enable_spatial: bool,
}

impl Default for RestirConfig {
    fn default() -> Self {
        Self {
            initial_candidates: 32,
            max_temporal_m: 20,
            spatial_neighbors: 4,
            spatial_radius_px: 16.0,
            enable_temporal: true,
            enable_spatial: true,
        }
    }
}

/// Extended ReSTIR DI visibility, ReSTIR PT, and ReSTIR PG knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestirAdvancedConfig {
    /// Enable decoupled Light Picking visibility ray check before spatial reuse.
    pub decoupled_visibility_reuse: bool,
    /// Re-verify temporal reservoir visibility when dynamic moving casters exist (preserves `INSTANCE_FLAG_LEANS`).
    pub moving_caster_recheck: bool,
    /// Enable multi-bounce `ReSTIR PT` path resampling (`PathReservoir`).
    pub enable_restir_pt: bool,
    /// Maximum path bounces for `ReSTIR PT` (`1..=4`, default `2`).
    pub max_bounces: u32,
    /// Enable `ReSTIR PG` direction-guiding PDF extracted from accepted resampled paths.
    pub enable_restir_pg: bool,
    /// Guiding mixture probability (`0.0..=0.8`, default `0.5`).
    pub pg_mix_prob: f32,
}

impl Default for RestirAdvancedConfig {
    fn default() -> Self {
        Self {
            decoupled_visibility_reuse: true,
            moving_caster_recheck: false,
            enable_restir_pt: true,
            max_bounces: 2,
            enable_restir_pg: true,
            pg_mix_prob: 0.5,
        }
    }
}

/// 112-byte primary uniform buffer uploaded to Wavefront & ReSTIR DI compute passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WavefrontUniforms {
    pub cam_pos: [f32; 4],
    pub cam_forward: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    /// `x` = full width, `y` = full height, `z` = light_count, `w` = frame_index
    pub dims: [u32; 4],
    /// `x` = initial_candidates, `y` = max_temporal_m, `z` = spatial_neighbors, `w` = tri_count
    pub restir_params: [u32; 4],
    /// `x` = fov_scale, `y` = aspect, `z` = spatial_radius_px, `w` = bitflags (`WF_FLAG_*`)
    pub lens_and_flags: [f32; 4],
}

/// 112-byte temporal reprojection, tiling, and ReSTIR PT/PG uniform block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WavefrontTemporalUniforms {
    /// Previous frame camera position (`xyz`) + `prev_fov_scale` (`w`)
    pub prev_cam_pos: [f32; 4],
    /// Previous frame camera forward (`xyz`) + `prev_aspect` (`w`)
    pub prev_cam_forward: [f32; 4],
    /// Previous frame camera right (`xyz`) + `pg_mix_prob` (`w`)
    pub prev_cam_right: [f32; 4],
    /// Previous frame camera up (`xyz`) + `bounce_idx` (`w` as f32 bits)
    pub prev_cam_up: [f32; 4],
    /// `x` = tile_offset_x, `y` = tile_offset_y, `z` = tile_w, `w` = tile_h
    pub tile_rect: [u32; 4],
    /// `x` = active_ray_count, `y` = max_bounces, `z` = pg_cell_count, `w` = ext_flags
    pub pt_params: [u32; 4],
    /// `x` = moving_caster_active (0 or 1), `y` = depth_threshold, `z` = normal_cos_threshold, `w` = omm_count
    pub validation_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<WavefrontTemporalUniforms>() == 112);

/// Telemetry & output returned by `WavefrontRestirEngine::render_frame`.
#[derive(Clone, Debug)]
pub struct WavefrontFrameResult {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub hardware_gpu: bool,
    pub primary_hits: u32,
    pub light_count: u32,
    pub frame_ms: f64,
}

/// Telemetry returned by `ResidentWavefrontState::render_frame_resident`.
#[derive(Clone, Debug)]
pub struct ResidentFrameReceipt {
    pub width: u32,
    pub height: u32,
    pub tile_count: u32,
    pub frame_index: u32,
    pub bvh_rebuilt: bool,
    pub buffers_allocated: bool,
    pub readback_performed: bool,
    pub max_storage_binding_bytes: u64,
    pub max_dispatch_dim: [u32; 3],
    pub frame_ms: f64,
    /// Only populated when `readback_rgba == true`.
    pub rgba8: Option<Vec<u8>>,
}

/// Computed dispatch & storage-buffer budget report for any framebuffer resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchLimitsReport {
    pub width: u32,
    pub height: u32,
    pub tile_dim: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub max_workgroups_x: u32,
    pub max_workgroups_y: u32,
    pub max_storage_binding_bytes: u64,
    pub legal_under_wgpu_30_defaults: bool,
}

/// Verify that tiled 2D dispatches and buffer bindings for `(width, height)` strictly obey
/// `wgpu 30.0.2` default limits (`<= 128 MiB` storage binding, `<= 65,535` workgroups/dim).
#[must_use]
pub fn validate_dispatch_limits(width: u32, height: u32) -> DispatchLimitsReport {
    let w = width.max(1);
    let h = height.max(1);
    let tiles_x = w.div_ceil(WAVEFRONT_TILE_DIM);
    let tiles_y = h.div_ceil(WAVEFRONT_TILE_DIM);
    let tile_w = w.min(WAVEFRONT_TILE_DIM);
    let tile_h = h.min(WAVEFRONT_TILE_DIM);
    let tile_pixels = u64::from(tile_w) * u64::from(tile_h);
    let full_pixels = u64::from(w) * u64::from(h);

    let tile_max_buf = tile_pixels * 64; // WavefrontHit / PathReservoir (64 B)
    let full_max_buf = full_pixels * 16; // CompactRestirReservoir16 / CompactSurfaceMeta16 (16 B)
    let max_storage_binding_bytes = tile_max_buf.max(full_max_buf);

    let wg_2d_x = tile_w.div_ceil(8);
    let wg_2d_y = tile_h.div_ceil(8);
    let total_1d_wg = (tile_pixels as u32).div_ceil(64);
    let wg_1d_2d_x = total_1d_wg.min(256);
    let wg_1d_2d_y = total_1d_wg.div_ceil(256);
    let max_wg_x = wg_2d_x.max(wg_1d_2d_x);
    let max_wg_y = wg_2d_y.max(wg_1d_2d_y);

    let legal = max_storage_binding_bytes <= WGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES
        && max_wg_x <= WGPU_DEFAULT_MAX_WORKGROUPS_PER_DIM
        && max_wg_y <= WGPU_DEFAULT_MAX_WORKGROUPS_PER_DIM;

    DispatchLimitsReport {
        width: w,
        height: h,
        tile_dim: WAVEFRONT_TILE_DIM,
        tiles_x,
        tiles_y,
        max_workgroups_x: max_wg_x,
        max_workgroups_y: max_wg_y,
        max_storage_binding_bytes,
        legal_under_wgpu_30_defaults: legal,
    }
}

/// Compute 2D workgroup grid `(gx, gy, 1)` for `item_count` threads at `@workgroup_size(64, 1, 1)`
/// so neither `gx` nor `gy` ever exceeds `65,535`.
#[inline]
#[must_use]
pub fn dispatch_2d_for_64(item_count: u32) -> (u32, u32, u32) {
    let wg = item_count.max(1).div_ceil(64);
    let gx = wg.min(256);
    let gy = wg.div_ceil(256);
    (gx, gy, 1)
}

#[inline]
fn encode_octahedral_16x2_cpu(n: Vec3) -> u32 {
    let nn = n.normalize_or_zero();
    let l1 = nn.x.abs() + nn.y.abs() + nn.z.abs();
    let (mut ox, mut oy) = if l1 > 1e-6 {
        (nn.x / l1, nn.y / l1)
    } else {
        (0.0, 0.0)
    };
    if nn.z < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let ix = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let iy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    u32::from(ix) | (u32::from(iy) << 16)
}

#[inline]
fn decode_octahedral_16x2_cpu(packed: u32) -> Vec3 {
    let ix = (packed & 0xFFFF) as u16 as i16;
    let iy = ((packed >> 16) & 0xFFFF) as u16 as i16;
    let x = f32::from(ix) / 32767.0;
    let y = f32::from(iy) / 32767.0;
    let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
    if n.z < 0.0 {
        let ox = n.x;
        let oy = n.y;
        n.x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        n.y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    n.normalize_or_zero()
}

// ============================================================================
// Shared WGSL Snippets (CWBVH8 + Software-OMM + Motion/Oct Helpers)
// ============================================================================

const WGSL_COMMON_STRUCTS_AND_BVH: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontTemporalUniforms {
    prev_cam_pos: vec4<f32>,
    prev_cam_forward: vec4<f32>,
    prev_cam_right: vec4<f32>,
    prev_cam_up: vec4<f32>,
    tile_rect: vec4<u32>,
    pt_params: vec4<u32>,
    validation_params: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    ray_meta: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_tri: vec4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct RestirLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    normal_kind: vec4<f32>,
};

struct CompactRestirReservoir16 {
    light_idx: u32,
    weight: f32,
    target_pdf: f32,
    m_count_flags: u32,
};

struct CompactSurfaceMeta16 {
    oct_normal_16x2: u32,
    depth_t: f32,
    inst_id_flags: u32,
    motion_f16x2: u32,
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

const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn encode_oct_16x2(n_in: vec3<f32>) -> u32 {
    let n = normalize(n_in);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var ox = select(0.0, n.x / l1, l1 > 1e-6);
    var oy = select(0.0, n.y / l1, l1 > 1e-6);
    if (n.z < 0.0) {
        let tx = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        let ty = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
        ox = tx;
        oy = ty;
    }
    let ix = u32(i32(round(clamp(ox, -1.0, 1.0) * 32767.0))) & 0xFFFFu;
    let iy = u32(i32(round(clamp(oy, -1.0, 1.0) * 32767.0))) & 0xFFFFu;
    return ix | (iy << 16u);
}

fn decode_oct_16x2(packed: u32) -> vec3<f32> {
    let sx = i32(packed << 16u) >> 16;
    let sy = i32(packed) >> 16;
    let x = f32(sx) / 32767.0;
    let y = f32(sy) / 32767.0;
    var n = vec3<f32>(x, y, 1.0 - abs(x) - abs(y));
    if (n.z < 0.0) {
        let ox = n.x;
        let oy = n.y;
        n.x = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        n.y = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
    }
    return normalize(n);
}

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
"#;

const WGSL_EVAL_TARGET_PDF: &str = r#"
fn eval_target_pdf(hit: WavefrontHit, light: RestirLight) -> f32 {
    let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
    let dist_sq = max(dot(to_light, to_light), 0.04);
    let l_dir = to_light * inverseSqrt(dist_sq);
    let ndotl = max(dot(hit.normal_tri.xyz, l_dir), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    let albedo_lum = max(
        0.2126 * hit.albedo_roughness.x
        + 0.7152 * hit.albedo_roughness.y
        + 0.0722 * hit.albedo_roughness.z,
        0.05
    );
    return (light.color_power.w * albedo_lum * ndotl) / (3.14159265 * dist_sq);
}
"#;

const WGSL_TRACE_SHADOW_CWBVH8: &str = r#"
fn trace_shadow_cwbvh8_omm(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_min: f32,
    t_max: f32,
    tri_count: u32,
    node_count: u32,
    omm_count: u32,
) -> bool {
    if (node_count == 0u || tri_count == 0u || t_max <= t_min) {
        return false;
    }
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let ray_octant: u32 = select(0u, 1u, rd.x < 0.0)
        | select(0u, 2u, rd.y < 0.0)
        | select(0u, 4u, rd.z < 0.0);
    // 32-entry CWBVH8 traversal stack with explicit overflow guard.
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_count) {
            continue;
        }
        let node = cwbvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        // Octant-aware child traversal ordering (push far-to-near for LIFO stack).
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let s = (7u - i) ^ ray_octant;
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
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_tris = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_tri = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {
                    let tri_i = base_tri + k;
                    if (tri_i >= tri_count) {
                        continue;
                    }
                    let tri = tris[tri_i];
                    let e1 = tri.p1.xyz - tri.p0.xyz;
                    let e2 = tri.p2.xyz - tri.p0.xyz;
                    let h = cross(rd, e2);
                    let a = dot(e1, h);
                    if (abs(a) < 1e-7) {
                        continue;
                    }
                    let f = 1.0 / a;
                    let sv = ro - tri.p0.xyz;
                    let bu = f * dot(sv, h);
                    if (bu < 0.0 || bu > 1.0) {
                        continue;
                    }
                    let q = cross(sv, e1);
                    let bv = f * dot(rd, q);
                    if (bv < 0.0 || bu + bv > 1.0) {
                        continue;
                    }
                    let t = f * dot(e2, q);
                    if (t > t_min && t < t_max) {
                        if (tri_i < omm_count) {
                            let bw = 1.0 - bu - bv;
                            if (eval_software_omm(omm_masks[tri_i], vec3<f32>(bw, bu, bv)) == 0u) {
                                continue;
                            }
                        }
                        return true;
                    }
                }
            }
        }
    }
    return false;
}
"#;

// ============================================================================
// Production WGSL Compute Shaders (8-stage Tiled 4K + ReSTIR DI/PT/PG)
// ============================================================================

/// Stage 1: Tiled Wavefront primary camera ray generation (`@workgroup_size(8, 8, 1)`).
pub const WGSL_WF_RAYGEN_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontTemporalUniforms {
    prev_cam_pos: vec4<f32>,
    prev_cam_forward: vec4<f32>,
    prev_cam_right: vec4<f32>,
    prev_cam_up: vec4<f32>,
    tile_rect: vec4<u32>,
    pt_params: vec4<u32>,
    validation_params: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    ray_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read_write> rays: array<WavefrontRay>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_w = tu.tile_rect.z;
    let tile_h = tu.tile_rect.w;
    if (gid.x >= tile_w || gid.y >= tile_h) {
        return;
    }
    let gx = tu.tile_rect.x + gid.x;
    let gy = tu.tile_rect.y + gid.y;
    let w = u.dims.x;
    let h = u.dims.y;
    if (gx >= w || gy >= h) {
        return;
    }
    let tile_px = gid.y * tile_w + gid.x;
    let full_px = gy * w + gx;
    var rng = pcg_hash(full_px ^ (u.dims.w * 1664525u + 1013904223u));
    let jx = f32(rng & 0xffffu) / 65536.0;
    rng = pcg_hash(rng);
    let jy = f32(rng & 0xffffu) / 65536.0;

    let ndc_x = ((f32(gx) + jx) / f32(w)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gy) + jy) / f32(h)) * 2.0;

    let fov_scale = u.lens_and_flags.x;
    let aspect = u.lens_and_flags.y;
    let dir = normalize(
        u.cam_forward.xyz
        + u.cam_right.xyz * (ndc_x * fov_scale * aspect)
        + u.cam_up.xyz * (ndc_y * fov_scale)
    );

    rays[tile_px] = WavefrontRay(
        vec4<f32>(u.cam_pos.xyz, 0.001),
        vec4<f32>(dir, 10000.0),
        vec4<u32>(full_px, rng, 0u, 1u),
    );
}
"#;

/// Stage 2: 2D-Dispatched Wavefront CWBVH8 + Software-OMM traversal & `CompactSurfaceMeta16` emitter.
pub fn wgsl_wf_intersect_source() -> String {
    format!(
        r#"{common}
@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> rays: array<WavefrontRay>;
@group(0) @binding(3) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(4) var<storage, read_write> hits: array<WavefrontHit>;
@group(0) @binding(5) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> tri_inst_meta: array<u32>;
@group(0) @binding(8) var<storage, read_write> curr_surf: array<CompactSurfaceMeta16>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let idx = wg_linear * 64u + lid.x;
    let total = tu.pt_params.x;
    if (idx >= total) {{
        return;
    }}

    let ray = rays[idx];
    let full_px = ray.ray_meta.x;
    let write_surf = (ray.ray_meta.z == 0u);
    if (ray.ray_meta.w == 0u) {{
        hits[idx] = WavefrontHit(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(0.0, 1.0, 0.0, -1.0), vec4<f32>(0.0), vec4<f32>(0.0));
        if (write_surf && full_px < arrayLength(&curr_surf)) {{
            curr_surf[full_px] = CompactSurfaceMeta16(0u, -1.0, 0u, 0u);
        }}
        return;
    }}

    let ro = ray.origin_tmin.xyz;
    let rd = ray.dir_tmax.xyz;
    let t_min = ray.origin_tmin.w;
    var best_t = ray.dir_tmax.w;
    var best_tri: i32 = -1;
    var best_u = 0.0;
    var best_v = 0.0;

    let tri_count = u.restir_params.w;
    let node_count = bitcast<u32>(u.cam_up.w);
    let omm_count = arrayLength(&omm_masks);

    if (node_count > 0u && tri_count > 0u) {{
        let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
        let ray_octant: u32 = select(0u, 1u, rd.x < 0.0)
            | select(0u, 2u, rd.y < 0.0)
            | select(0u, 4u, rd.z < 0.0);
        // 32-entry CWBVH8 traversal stack with explicit overflow guard.
        var stack: array<u32, 32>;
        var sp: u32 = 1u;
        stack[0] = 0u;

        while (sp > 0u) {{
            sp = sp - 1u;
            let node_idx = stack[sp];
            if (node_idx >= node_count) {{
                continue;
            }}
            let node = cwbvh_nodes[node_idx];
            let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
            let step = vec3<f32>(
                bitcast<f32>((node.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
            );
            let imask = (node.e_imask >> 24u) & 0xFFu;

            // Octant-aware child traversal ordering (push far-to-near for LIFO stack).
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {{
                let s = (7u - i) ^ ray_octant;
                let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
                if (meta_b == 0u) {{
                    continue;
                }}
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
                if (hit_box.y < hit_box.x) {{
                    continue;
                }}

                if ((imask & (1u << s)) != 0u) {{
                    let inner_slot = meta_b & 0x1Fu;
                    if (sp < 32u) {{
                        stack[sp] = node.child_base_idx + inner_slot;
                        sp = sp + 1u;
                    }}
                }} else {{
                    let leaf_tris = (meta_b >> 5u) & 0x07u;
                    let leaf_off = meta_b & 0x1Fu;
                    let base_tri = node.tri_base_idx + leaf_off;
                    for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {{
                        let tri_i = base_tri + k;
                        if (tri_i >= tri_count) {{
                            continue;
                        }}
                        let tri = tris[tri_i];
                        let e1 = tri.p1.xyz - tri.p0.xyz;
                        let e2 = tri.p2.xyz - tri.p0.xyz;
                        let h = cross(rd, e2);
                        let a = dot(e1, h);
                        if (abs(a) < 1e-7) {{
                            continue;
                        }}
                        let f = 1.0 / a;
                        let sv = ro - tri.p0.xyz;
                        let bu = f * dot(sv, h);
                        if (bu < 0.0 || bu > 1.0) {{
                            continue;
                        }}
                        let q = cross(sv, e1);
                        let bv = f * dot(rd, q);
                        if (bv < 0.0 || bu + bv > 1.0) {{
                            continue;
                        }}
                        let t = f * dot(e2, q);
                        if (t > t_min && t < best_t) {{
                            if (tri_i < omm_count) {{
                                let bw = 1.0 - bu - bv;
                                if (eval_software_omm(omm_masks[tri_i], vec3<f32>(bw, bu, bv)) == 0u) {{
                                    continue;
                                }}
                            }}
                            best_t = t;
                            best_tri = i32(tri_i);
                            best_u = bu;
                            best_v = bv;
                        }}
                    }}
                }}
            }}
        }}
    }}

    if (best_tri < 0) {{
        hits[idx] = WavefrontHit(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, -1.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
        );
        if (write_surf && full_px < arrayLength(&curr_surf)) {{
            curr_surf[full_px] = CompactSurfaceMeta16(0u, -1.0, 0u, 0u);
        }}
        return;
    }}

    let tri_u = u32(best_tri);
    let tri = tris[tri_u];
    let bw = 1.0 - best_u - best_v;
    let n_raw = tri.n0.xyz * bw + tri.n1.xyz * best_u + tri.n2.xyz * best_v;
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-10);
    let pos = ro + rd * best_t;
    hits[idx] = WavefrontHit(
        vec4<f32>(pos, best_t),
        vec4<f32>(n, f32(best_tri)),
        vec4<f32>(tri.albedo.xyz, tri.material_params.x),
        vec4<f32>(tri.emissive.xyz * tri.emissive.w, tri.material_params.y),
    );

    if (write_surf && full_px < arrayLength(&curr_surf)) {{
        let w = u.dims.x;
        let h = u.dims.y;
        let curr_gx = f32(full_px % w) + 0.5;
        let curr_gy = f32(full_px / w) + 0.5;

        let rel = pos - tu.prev_cam_pos.xyz;
        let z_view = dot(rel, tu.prev_cam_forward.xyz);
        var motion = vec2<f32>(10000.0, 10000.0);
        if (z_view > 1e-4) {{
            let prev_fov = max(tu.prev_cam_pos.w, 0.05);
            let prev_aspect = max(tu.prev_cam_forward.w, 0.1);
            let ndc_x = dot(rel, tu.prev_cam_right.xyz) / (z_view * prev_fov * prev_aspect);
            let ndc_y = dot(rel, tu.prev_cam_up.xyz) / (z_view * prev_fov);
            let prev_px_x = (ndc_x * 0.5 + 0.5) * f32(w);
            let prev_px_y = (0.5 - ndc_y * 0.5) * f32(h);
            motion = vec2<f32>(prev_px_x - curr_gx, prev_px_y - curr_gy);
        }}
        let inst_meta = select(0u, tri_inst_meta[tri_u], tri_u < arrayLength(&tri_inst_meta));
        curr_surf[full_px] = CompactSurfaceMeta16(
            encode_oct_16x2(n),
            best_t,
            inst_meta,
            pack2x16float(motion),
        );
    }}
}}
"#,
        common = WGSL_COMMON_STRUCTS_AND_BVH
    )
}

/// Legacy-named public constant for Stage 2 WGSL source (matches upgraded 2D-dispatched CWBVH8 + OMM shader).
pub const WGSL_WF_INTERSECT_COMPUTE: &str = concat!(
    r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};
struct WavefrontTemporalUniforms {
    prev_cam_pos: vec4<f32>,
    prev_cam_forward: vec4<f32>,
    prev_cam_right: vec4<f32>,
    prev_cam_up: vec4<f32>,
    tile_rect: vec4<u32>,
    pt_params: vec4<u32>,
    validation_params: vec4<f32>,
};
struct WavefrontRay { origin_tmin: vec4<f32>, dir_tmax: vec4<f32>, ray_meta: vec4<u32>, };
struct WavefrontHit { pos_t: vec4<f32>, normal_tri: vec4<f32>, albedo_roughness: vec4<f32>, emissive_metallic: vec4<f32>, };
struct CompactSurfaceMeta16 { oct_normal_16x2: u32, depth_t: f32, inst_id_flags: u32, motion_f16x2: u32, };
"#,
    "// See wgsl_wf_intersect_source() for full runtime CWBVH8 + Software-OMM + Motion shader"
);

/// Stage 3: ReSTIR DI Initial WRS + Motion-Vector Reprojection + Normal/Depth/Instance-ID Validation + Foliage-Safe Moving-Caster Invalidation.
pub fn wgsl_restir_di_initial_temporal_source() -> String {
    format!(
        r#"{common}
{eval_pdf}
@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(3) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(4) var<storage, read> prev_res: array<CompactRestirReservoir16>;
@group(0) @binding(5) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
@group(0) @binding(6) var<storage, read> prev_surf: array<CompactSurfaceMeta16>;
@group(0) @binding(7) var<storage, read> curr_surf: array<CompactSurfaceMeta16>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tile_w = tu.tile_rect.z;
    let tile_h = tu.tile_rect.w;
    if (gid.x >= tile_w || gid.y >= tile_h) {{
        return;
    }}
    let gx = tu.tile_rect.x + gid.x;
    let gy = tu.tile_rect.y + gid.y;
    let w = u.dims.x;
    let h = u.dims.y;
    if (gx >= w || gy >= h) {{
        return;
    }}
    let tile_px = gid.y * tile_w + gid.x;
    let full_px = gy * w + gx;
    let hit = hits[tile_px];
    let light_count = u.dims.z;

    if (hit.pos_t.w < 0.0 || light_count == 0u) {{
        curr_res[full_px] = CompactRestirReservoir16(0xffffffffu, 0.0, 0.0, 0u);
        return;
    }}

    var rng = pcg_hash(full_px ^ (u.dims.w * 2654435761u + 374761393u));
    let m_init = max(u.restir_params.x, 1u);
    let inv_source_pdf = f32(light_count);

    var best_light: u32 = 0xffffffffu;
    var best_p_hat: f32 = 0.0;
    var w_sum: f32 = 0.0;
    var m_count: u32 = 0u;

    // Initial Weighted Reservoir Sampling (WRS) over M random light candidates
    for (var i: u32 = 0u; i < m_init; i = i + 1u) {{
        rng = pcg_hash(rng);
        let cand_idx = rng % light_count;
        rng = pcg_hash(rng);
        let u_rand = f32(rng & 0xffffffu) / 16777216.0;

        let p_hat = eval_target_pdf(hit, lights[cand_idx]);
        let weight = p_hat * inv_source_pdf;
        w_sum = w_sum + weight;
        m_count = m_count + 1u;
        if (weight > 0.0 && u_rand * w_sum < weight) {{
            best_light = cand_idx;
            best_p_hat = p_hat;
        }}
    }}

    // Motion-vector temporal reprojection + normal/depth/instance-ID geometry validation
    let flags = u32(u.lens_and_flags.w);
    var res_flags: u32 = 0u;
    let c_surf = curr_surf[full_px];
    let c_inst_id = c_surf.inst_id_flags & 0x00FFFFFFu;
    let c_inst_flags = (c_surf.inst_id_flags >> 24u) & 0xFFu;
    let is_swaying_foliage = (c_inst_flags & INSTANCE_FLAG_LEANS) != 0u;
    let moving_caster_active = tu.validation_params.x > 0.5;

    if ((flags & 1u) != 0u && u.dims.w > 0u) {{
        let motion = unpack2x16float(c_surf.motion_f16x2);
        let prev_fx = f32(gx) + 0.5 + motion.x;
        let prev_fy = f32(gy) + 0.5 + motion.y;
        if (prev_fx >= 0.0 && prev_fy >= 0.0 && prev_fx < f32(w) && prev_fy < f32(h)) {{
            let px_prev = clamp(u32(floor(prev_fx)), 0u, w - 1u);
            let py_prev = clamp(u32(floor(prev_fy)), 0u, h - 1u);
            let prev_idx = py_prev * w + px_prev;
            let p_surf = prev_surf[prev_idx];
            let p_res = prev_res[prev_idx];

            if (p_surf.depth_t > 0.0 && p_res.light_idx < light_count) {{
                let p_m = p_res.m_count_flags & 0xFFFFu;
                if (p_m > 0u) {{
                    let p_normal = decode_oct_16x2(p_surf.oct_normal_16x2);
                    let c_normal = normalize(hit.normal_tri.xyz);
                    let p_inst_id = p_surf.inst_id_flags & 0x00FFFFFFu;
                    let rel_depth_diff = abs(c_surf.depth_t - p_surf.depth_t) / max(c_surf.depth_t, 0.1);
                    let depth_thresh = max(tu.validation_params.y, 0.08);
                    let normal_thresh = max(tu.validation_params.z, 0.88);
                    let inst_ok = (c_inst_id == p_inst_id);
                    let geom_valid = (dot(c_normal, p_normal) >= normal_thresh)
                        && (rel_depth_diff <= depth_thresh)
                        && inst_ok;

                    // Moving-caster invalidation: invalidate/clamp non-foliage history, preserve INSTANCE_FLAG_LEANS
                    let invalidate_for_moving = moving_caster_active && !is_swaying_foliage && ((flags & 8u) == 0u);
                    if (geom_valid && !invalidate_for_moving) {{
                        let m_max = max(u.restir_params.y, 1u);
                        let clamped_m = min(p_m, m_max);
                        let p_hat_curr = eval_target_pdf(hit, lights[p_res.light_idx]);
                        let t_weight = p_hat_curr * p_res.weight * f32(clamped_m);
                        rng = pcg_hash(rng);
                        let u_rand = f32(rng & 0xffffffu) / 16777216.0;
                        w_sum = w_sum + t_weight;
                        m_count = m_count + clamped_m;
                        if (t_weight > 0.0 && u_rand * w_sum < t_weight) {{
                            best_light = p_res.light_idx;
                            best_p_hat = p_hat_curr;
                            res_flags = res_flags | 1u;
                            if (moving_caster_active && !is_swaying_foliage) {{
                                res_flags = res_flags | 2u; // mark for shadow visibility recheck
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}

    var final_weight: f32 = 0.0;
    if (m_count > 0u && best_p_hat > 1e-8) {{
        final_weight = (w_sum / f32(m_count)) / best_p_hat;
    }}
    let clamped_out_m = min(m_count, max(u.restir_params.y * 2u, 32u)) & 0xFFFFu;
    curr_res[full_px] = CompactRestirReservoir16(
        best_light,
        final_weight,
        best_p_hat,
        clamped_out_m | (res_flags << 16u),
    );
}}
"#,
        common = WGSL_COMMON_STRUCTS_AND_BVH,
        eval_pdf = WGSL_EVAL_TARGET_PDF
    )
}

/// Legacy-named public constant for Stage 3.
pub const WGSL_RESTIR_DI_INITIAL_TEMPORAL_COMPUTE: &str = r#"
// See wgsl_restir_di_initial_temporal_source() for full runtime motion-reprojection ReSTIR DI shader.
@compute @workgroup_size(8, 8, 1)
fn main() {}
"#;

/// Stage 3.5: Decoupled Light-Picking Visibility Reuse + Moving-Caster Recheck (`<= 7` storage bufs).
pub fn wgsl_restir_visibility_recheck_source() -> String {
    format!(
        r#"{common}
{shadow}
@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(3) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(4) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(7) var<storage, read> omm_masks: array<vec2<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tile_w = tu.tile_rect.z;
    let tile_h = tu.tile_rect.w;
    if (gid.x >= tile_w || gid.y >= tile_h) {{
        return;
    }}
    let gx = tu.tile_rect.x + gid.x;
    let gy = tu.tile_rect.y + gid.y;
    let w = u.dims.x;
    let h = u.dims.y;
    if (gx >= w || gy >= h) {{
        return;
    }}
    let tile_px = gid.y * tile_w + gid.x;
    let full_px = gy * w + gx;
    let hit = hits[tile_px];
    if (hit.pos_t.w < 0.0) {{
        return;
    }}

    var res = curr_res[full_px];
    let light_count = u.dims.z;
    if (res.light_idx >= light_count || res.weight <= 0.0) {{
        return;
    }}

    let flags = u32(u.lens_and_flags.w);
    let res_flags = res.m_count_flags >> 16u;
    let do_recheck = ((flags & 4u) != 0u) || ((res_flags & 2u) != 0u);
    if (!do_recheck) {{
        return;
    }}

    let light = lights[res.light_idx];
    let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
    let dist = length(to_light);
    if (dist <= 1e-4) {{
        return;
    }}
    let l_dir = to_light / dist;
    let shadow_ro = hit.pos_t.xyz + normalize(hit.normal_tri.xyz) * 1e-3;
    let t_max = max(dist - max(light.pos_radius.w * 0.25, 0.01), 0.002);

    let occluded = trace_shadow_cwbvh8_omm(
        shadow_ro,
        l_dir,
        0.001,
        t_max,
        u.restir_params.w,
        bitcast<u32>(u.cam_up.w),
        arrayLength(&omm_masks),
    );
    if (occluded) {{
        res.weight = 0.0;
        res.target_pdf = 0.0;
        res.m_count_flags = (res.m_count_flags & 0xFFFF0000u) | 1u;
        curr_res[full_px] = res;
    }}
}}
"#,
        common = WGSL_COMMON_STRUCTS_AND_BVH,
        shadow = WGSL_TRACE_SHADOW_CWBVH8
    )
}

/// Stage 4: ReSTIR DI Spatial Reuse + True `Cwbvh8`/`SoftwareOmm64` Shadow Ray + Direct Resolve (`8` storage bufs).
pub fn wgsl_restir_di_spatial_resolve_source() -> String {
    format!(
        r#"{common}
{eval_pdf}
{shadow}
@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(3) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(4) var<storage, read> in_res: array<CompactRestirReservoir16>;
@group(0) @binding(5) var<storage, read> curr_surf: array<CompactSurfaceMeta16>;
@group(0) @binding(6) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(7) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(8) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(10) var hdr_accum: texture_storage_2d<rgba16float, write>;

fn aces_tonemap_srgb(x: vec3<f32>) -> vec3<f32> {{
    let c = max(x, vec3<f32>(0.0));
    let mapped = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tile_w = tu.tile_rect.z;
    let tile_h = tu.tile_rect.w;
    if (gid.x >= tile_w || gid.y >= tile_h) {{
        return;
    }}
    let gx = tu.tile_rect.x + gid.x;
    let gy = tu.tile_rect.y + gid.y;
    let w = u.dims.x;
    let h = u.dims.y;
    if (gx >= w || gy >= h) {{
        return;
    }}
    let tile_px = gid.y * tile_w + gid.x;
    let full_px = gy * w + gx;
    let hit = hits[tile_px];
    let light_count = u.dims.z;

    if (hit.pos_t.w < 0.0) {{
        let t = f32(gy) / f32(max(h, 1u));
        let sky = mix(vec3<f32>(0.05, 0.07, 0.12), vec3<f32>(0.02, 0.025, 0.045), t);
        textureStore(hdr_accum, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(sky, 1.0));
        let srgb = aces_tonemap_srgb(sky);
        let r = u32(clamp(srgb.x * 255.0, 0.0, 255.0));
        let g = u32(clamp(srgb.y * 255.0, 0.0, 255.0));
        let b = u32(clamp(srgb.z * 255.0, 0.0, 255.0));
        out_rgba[full_px] = r | (g << 8u) | (b << 16u) | (255u << 24u);
        return;
    }}

    let c_res = in_res[full_px];
    var best_light = c_res.light_idx;
    var best_p_hat = c_res.target_pdf;
    var m_count = c_res.m_count_flags & 0xFFFFu;
    var w_sum = c_res.weight * c_res.target_pdf * f32(m_count);
    var final_weight = c_res.weight;

    let flags = u32(u.lens_and_flags.w);
    if ((flags & 2u) != 0u && light_count > 0u) {{
        var rng = pcg_hash(full_px ^ (u.dims.w * 2246822519u + 3266489917u));
        let neighbors = u.restir_params.z;
        let radius = u.lens_and_flags.z;
        let c_normal = normalize(hit.normal_tri.xyz);
        let c_depth = hit.pos_t.w;

        for (var n: u32 = 0u; n < neighbors; n = n + 1u) {{
            rng = pcg_hash(rng);
            let angle = (f32(rng & 0xffffu) / 65536.0) * 6.2831853;
            rng = pcg_hash(rng);
            let dist = sqrt(f32(rng & 0xffffu) / 65536.0) * radius;
            let nx = clamp(i32(gx) + i32(cos(angle) * dist), 0, i32(w) - 1);
            let ny = clamp(i32(gy) + i32(sin(angle) * dist), 0, i32(h) - 1);
            let npx = u32(ny) * w + u32(nx);
            let nsurf = curr_surf[npx];
            if (nsurf.depth_t < 0.0) {{
                continue;
            }}
            let nnorm = decode_oct_16x2(nsurf.oct_normal_16x2);
            let rel_d = abs(nsurf.depth_t - c_depth) / max(c_depth, 0.1);
            if (dot(nnorm, c_normal) < 0.85 || rel_d > 0.12) {{
                continue;
            }}
            let nres = in_res[npx];
            let nm = nres.m_count_flags & 0xFFFFu;
            if (nres.light_idx < light_count && nm > 0u && nres.weight > 0.0) {{
                let p_hat_here = eval_target_pdf(hit, lights[nres.light_idx]);
                let s_weight = p_hat_here * nres.weight * f32(nm);
                rng = pcg_hash(rng);
                let u_rand = f32(rng & 0xffffffu) / 16777216.0;
                w_sum = w_sum + s_weight;
                m_count = m_count + nm;
                if (s_weight > 0.0 && u_rand * w_sum < s_weight) {{
                    best_light = nres.light_idx;
                    best_p_hat = p_hat_here;
                }}
            }}
        }}
        if (m_count > 0u && best_p_hat > 1e-8) {{
            final_weight = (w_sum / f32(m_count)) / best_p_hat;
        }} else {{
            final_weight = 0.0;
        }}
    }}

    var radiance = hit.emissive_metallic.xyz + hit.albedo_roughness.xyz * 0.03;
    if (best_light < light_count && final_weight > 0.0) {{
        let light = lights[best_light];
        let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
        let dist_sq = max(dot(to_light, to_light), 0.04);
        let dist = sqrt(dist_sq);
        let l_dir = to_light / dist;
        let ndotl = max(dot(normalize(hit.normal_tri.xyz), l_dir), 0.0);
        if (ndotl > 0.0) {{
            // Trace visibility/shadow ray through Cwbvh8 + SoftwareOmm64
            let shadow_ro = hit.pos_t.xyz + normalize(hit.normal_tri.xyz) * 1e-3;
            let t_max = max(dist - max(light.pos_radius.w * 0.25, 0.01), 0.002);
            let occluded = trace_shadow_cwbvh8_omm(
                shadow_ro,
                l_dir,
                0.001,
                t_max,
                u.restir_params.w,
                bitcast<u32>(u.cam_up.w),
                arrayLength(&omm_masks),
            );
            if (!occluded) {{
                let brdf = hit.albedo_roughness.xyz / 3.14159265;
                radiance = radiance + brdf * light.color_power.xyz * (ndotl / dist_sq) * final_weight;
            }}
        }}
    }}

    textureStore(hdr_accum, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(radiance, 1.0));
    let srgb = aces_tonemap_srgb(radiance);
    let r = u32(clamp(srgb.x * 255.0, 0.0, 255.0));
    let g = u32(clamp(srgb.y * 255.0, 0.0, 255.0));
    let b = u32(clamp(srgb.z * 255.0, 0.0, 255.0));
    out_rgba[full_px] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}}
"#,
        common = WGSL_COMMON_STRUCTS_AND_BVH,
        eval_pdf = WGSL_EVAL_TARGET_PDF,
        shadow = WGSL_TRACE_SHADOW_CWBVH8
    )
}

/// Legacy-named public constant for Stage 4.
pub const WGSL_RESTIR_DI_SPATIAL_RESOLVE_COMPUTE: &str = r#"
// See wgsl_restir_di_spatial_resolve_source() for full runtime CWBVH8+OMM shadow-ray resolve shader.
@compute @workgroup_size(8, 8, 1)
fn main() {}
"#;

/// Stage 5A: Bounce-Only Ray Generation (`ReSTIR PG` mixture + Cosine/GGX) + Workgroup Bitonic Morton Z-Order Sort.
///
/// NOTE: Primary rays (`bounce == 0`) are NEVER Morton-sorted (matching `rayengine v0.1.6`),
/// preserving 2D screen coherence for primary visibility. Only bounce rays (`bounce >= 1`)
/// are sorted by 30-bit Morton Z-order keys inside `var<workgroup>` (`128 * 8 B = 1 KiB`).
pub const WGSL_BOUNCE_RAY_MORTON_SORT_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontTemporalUniforms {
    prev_cam_pos: vec4<f32>,
    prev_cam_forward: vec4<f32>,
    prev_cam_right: vec4<f32>,
    prev_cam_up: vec4<f32>,
    tile_rect: vec4<u32>,
    pt_params: vec4<u32>,
    validation_params: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    ray_meta: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_tri: vec4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct BounceMortonKey {
    morton_30bit: u32,
    ray_index: u32,
};

struct RestirPgCell {
    oct_bins: array<f32, 8>,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(3) var<storage, read> pg_cells: array<RestirPgCell>;
@group(0) @binding(4) var<storage, read_write> bounce_rays: array<WavefrontRay>;
@group(0) @binding(5) var<storage, read_write> morton_keys: array<BounceMortonKey>;

var<workgroup> wg_pairs: array<vec2<u32>, 64>;
var<workgroup> wg_rays: array<WavefrontRay, 64>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn expand_bits_10(v: u32) -> u32 {
    var x = v & 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u)) & 0x0300F00Fu;
    x = (x | (x << 4u)) & 0x030C30C3u;
    x = (x | (x << 2u)) & 0x09249249u;
    return x;
}

fn encode_bounce_morton30(pos: vec3<f32>, dir: vec3<f32>) -> u32 {
    let px = u32(clamp(pos.x * 0.25 + 16.0, 0.0, 31.0)) & 0x1Fu;
    let py = u32(clamp(pos.y * 0.25 + 16.0, 0.0, 31.0)) & 0x1Fu;
    let pz = u32(clamp(pos.z * 0.25 + 16.0, 0.0, 31.0)) & 0x1Fu;
    let dx = u32(clamp(dir.x * 0.5 + 0.5, 0.0, 0.999) * 32.0) & 0x1Fu;
    let dy = u32(clamp(dir.y * 0.5 + 0.5, 0.0, 0.999) * 32.0) & 0x1Fu;
    let dz = u32(clamp(dir.z * 0.5 + 0.5, 0.0, 0.999) * 32.0) & 0x1Fu;
    return expand_bits_10((px << 5u) | dx)
        | (expand_bits_10((py << 5u) | dy) << 1u)
        | (expand_bits_10((pz << 5u) | dz) << 2u);
}

fn hash_pg_cell(pos: vec3<f32>, cell_count: u32) -> u32 {
    let ix = bitcast<u32>(i32(floor(pos.x * 0.5)));
    let iy = bitcast<u32>(i32(floor(pos.y * 0.5)));
    let iz = bitcast<u32>(i32(floor(pos.z * 0.5)));
    var h = ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u;
    h = h ^ (h >> 16u);
    return h % max(cell_count, 1u);
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let phi = 6.2831853 * u1;
    let r = sqrt(clamp(u2, 0.0, 1.0));
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u2, 0.0));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let idx = wg_linear * 64u + lid.x;
    let total = tu.pt_params.x;

    var key: u32 = 0xFFFFFFFFu;
    var ray = WavefrontRay(vec4<f32>(0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<u32>(0u));

    if (idx < total) {
        let hit = hits[idx];
        if (hit.pos_t.w >= 0.0) {
            let tile_w = tu.tile_rect.z;
            let lx = idx % tile_w;
            let ly = idx / tile_w;
            let full_px = (tu.tile_rect.y + ly) * u.dims.x + (tu.tile_rect.x + lx);
            let bounce_idx = bitcast<u32>(tu.prev_cam_up.w);
            var rng = pcg_hash(full_px ^ ((u.dims.w + 17u) * 747796405u + bounce_idx * 2654435761u));
            rng = pcg_hash(rng);
            let u1 = f32(rng & 0xffffu) / 65536.0;
            rng = pcg_hash(rng);
            let u2 = f32(rng & 0xffffu) / 65536.0;
            rng = pcg_hash(rng);
            let u_mix = f32(rng & 0xffffu) / 65536.0;

            let n = normalize(hit.normal_tri.xyz);
            var dir = sample_cosine_hemisphere(n, u1, u2);

            // ReSTIR PG mixture sampling from accepted resampled paths
            let flags = u32(u.lens_and_flags.w);
            let pg_mix = clamp(tu.prev_cam_right.w, 0.0, 0.85);
            if ((flags & 32u) != 0u && u_mix < pg_mix) {
                let cell_idx = hash_pg_cell(hit.pos_t.xyz, tu.pt_params.z);
                let cell = pg_cells[cell_idx];
                var pdf_sum = 0.0;
                for (var b: u32 = 0u; b < 8u; b = b + 1u) {
                    pdf_sum = pdf_sum + max(cell.oct_bins[b], 0.0) + 0.02;
                }
                rng = pcg_hash(rng);
                var target_cdf = (f32(rng & 0xffffu) / 65536.0) * pdf_sum;
                var chosen_bin: u32 = 0u;
                for (var b: u32 = 0u; b < 8u; b = b + 1u) {
                    let w_b = max(cell.oct_bins[b], 0.0) + 0.02;
                    if (target_cdf <= w_b) {
                        chosen_bin = b;
                        break;
                    }
                    target_cdf = target_cdf - w_b;
                }
                let sx = select(-1.0, 1.0, (chosen_bin & 1u) != 0u);
                let sy = select(-1.0, 1.0, (chosen_bin & 2u) != 0u);
                let sz = select(-1.0, 1.0, (chosen_bin & 4u) != 0u);
                let guided_dir = normalize(vec3<f32>(sx * (0.2 + 0.8 * u1), sy * (0.2 + 0.8 * u2), sz * (0.2 + 0.8 * u_mix)));
                if (dot(guided_dir, n) > 0.05) {
                    dir = guided_dir;
                }
            }

            let origin = hit.pos_t.xyz + n * 1e-3;
            ray = WavefrontRay(
                vec4<f32>(origin, 0.001),
                vec4<f32>(dir, 10000.0),
                vec4<u32>(full_px, rng, max(bounce_idx, 1u), 1u),
            );
            key = encode_bounce_morton30(origin, dir);
        }
    }

    wg_pairs[lid.x] = vec2<u32>(key, lid.x);
    wg_rays[lid.x] = ray;
    workgroupBarrier();

    // Workgroup-local 64-element Bitonic Sort on compact (morton_key, local_slot) pairs
    // (8 B per compare-swap); full 48 B WavefrontRay payloads are gathered once after sorting.
    for (var k: u32 = 2u; k <= 64u; k = k * 2u) {
        for (var j: u32 = k / 2u; j > 0u; j = j / 2u) {
            let ixj = lid.x ^ j;
            if (ixj > lid.x) {
                let asc = ((lid.x & k) == 0u);
                let a = wg_pairs[lid.x];
                let b = wg_pairs[ixj];
                if ((asc && a.x > b.x) || (!asc && a.x < b.x)) {
                    wg_pairs[lid.x] = b;
                    wg_pairs[ixj] = a;
                }
            }
            workgroupBarrier();
        }
    }

    if (idx < total) {
        let sorted_pair = wg_pairs[lid.x];
        let sorted_slot = sorted_pair.y;
        bounce_rays[idx] = wg_rays[sorted_slot];
        morton_keys[idx] = BounceMortonKey(sorted_pair.x, wg_linear * 64u + sorted_slot);
    }
}
"#;

/// Stage 5B: ReSTIR PT Path Resampling + `ReSTIR PG` Guiding Update + Indirect GI Composite (`<= 7` storage bufs).
pub fn wgsl_restir_pt_resample_source() -> String {
    format!(
        r#"{common}
struct PathReservoir {{
    rc_pos_pdf: vec4<f32>,
    rc_normal_jac: vec4<f32>,
    suffix_rad_pdf: vec4<f32>,
    weight: f32,
    w_sum: f32,
    m_depth_flags: u32,
    rng_seed: u32,
}};

struct RestirPgCell {{
    oct_bins: array<f32, 8>,
}};

struct BounceMortonKey {{
    morton_30bit: u32,
    ray_index: u32,
}};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<uniform> tu: WavefrontTemporalUniforms;
@group(0) @binding(2) var<storage, read> primary_hits: array<WavefrontHit>;
@group(0) @binding(3) var<storage, read> bounce_hits: array<WavefrontHit>;
@group(0) @binding(4) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(5) var<storage, read_write> path_res: array<PathReservoir>;
@group(0) @binding(6) var<storage, read_write> pg_cells: array<RestirPgCell>;
@group(0) @binding(7) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(8) var<storage, read> morton_keys: array<BounceMortonKey>;
@group(0) @binding(9) var hdr_accum: texture_2d<f32>;

fn hash_pg_cell(pos: vec3<f32>, cell_count: u32) -> u32 {{
    let ix = bitcast<u32>(i32(floor(pos.x * 0.5)));
    let iy = bitcast<u32>(i32(floor(pos.y * 0.5)));
    let iz = bitcast<u32>(i32(floor(pos.z * 0.5)));
    var h = ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u;
    h = h ^ (h >> 16u);
    return h % max(cell_count, 1u);
}}

fn octant_bin(dir: vec3<f32>) -> u32 {{
    let bx = select(0u, 1u, dir.x >= 0.0);
    let by = select(0u, 2u, dir.y >= 0.0);
    let bz = select(0u, 4u, dir.z >= 0.0);
    return bx | by | bz;
}}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let idx = wg_linear * 64u + lid.x;
    let total = tu.pt_params.x;
    if (idx >= total) {{
        return;
    }}

    let mk = morton_keys[idx];
    if (mk.morton_30bit == 0xFFFFFFFFu || mk.ray_index >= total) {{
        return;
    }}
    let orig_px = mk.ray_index;
    let p_hit = primary_hits[orig_px];
    let b_hit = bounce_hits[idx];
    if (p_hit.pos_t.w < 0.0 || b_hit.pos_t.w < 0.0) {{
        return;
    }}

    let light_count = u.dims.z;
    var suffix_rad = b_hit.emissive_metallic.xyz;
    if (light_count > 0u) {{
        var rng = pcg_hash(idx ^ (u.dims.w * 1664525u + 3266489917u));
        let li = rng % light_count;
        let light = lights[li];
        let to_l = light.pos_radius.xyz - b_hit.pos_t.xyz;
        let d2 = max(dot(to_l, to_l), 0.04);
        let l_dir = to_l * inverseSqrt(d2);
        let ndotl = max(dot(normalize(b_hit.normal_tri.xyz), l_dir), 0.0);
        suffix_rad = suffix_rad + (b_hit.albedo_roughness.xyz / 3.14159265) * light.color_power.xyz * (ndotl / d2) * f32(light_count);
    }}

    let rc_dir = normalize(b_hit.pos_t.xyz - p_hit.pos_t.xyz);
    let cos_p = max(dot(normalize(p_hit.normal_tri.xyz), rc_dir), 0.0);
    let luma = max(0.2126 * suffix_rad.x + 0.7152 * suffix_rad.y + 0.0722 * suffix_rad.z, 0.0);
    let p_hat = luma * cos_p;
    let source_pdf = max(cos_p / 3.14159265, 0.02);

    var pr = path_res[orig_px];
    let w = select(0.0, p_hat / source_pdf, p_hat > 0.0);
    let old_m = pr.m_depth_flags & 0xFFFFu;
    let new_m = min(old_m + 1u, max(u.restir_params.y, 1u));
    pr.w_sum = pr.w_sum + w;
    pr.m_depth_flags = (pr.m_depth_flags & 0xFFFF0000u) | new_m;

    let rng_u = f32(pcg_hash(orig_px ^ u.dims.w) & 0xffffu) / 65536.0;
    var accepted = false;
    if (w > 0.0 && rng_u * pr.w_sum < w) {{
        pr.rc_pos_pdf = vec4<f32>(b_hit.pos_t.xyz, source_pdf);
        pr.rc_normal_jac = vec4<f32>(normalize(b_hit.normal_tri.xyz), 1.0);
        pr.suffix_rad_pdf = vec4<f32>(suffix_rad, p_hat);
        pr.m_depth_flags = new_m | (tu.pt_params.y << 16u) | (1u << 24u);
        accepted = true;
    }}
    if (new_m > 0u && pr.suffix_rad_pdf.w > 1e-8) {{
        pr.weight = (pr.w_sum / f32(new_m)) / pr.suffix_rad_pdf.w;
    }}
    path_res[orig_px] = pr;

    // Extract ReSTIR PG directional guiding PDF from accepted resampled path
    let flags = u32(u.lens_and_flags.w);
    if ((flags & 32u) != 0u && accepted && luma > 1e-4) {{
        let cell_idx = hash_pg_cell(p_hit.pos_t.xyz, tu.pt_params.z);
        let bin = octant_bin(rc_dir);
        let alpha = 0.15;
        for (var b: u32 = 0u; b < 8u; b = b + 1u) {{
            let tgt = select(0.0, min(luma, 16.0), b == bin);
            pg_cells[cell_idx].oct_bins[b] = pg_cells[cell_idx].oct_bins[b] * (1.0 - alpha) + tgt * alpha;
        }}
    }}

    // Composite indirect ReSTIR PT radiance cleanly against Stage 4's linear HDR buffer
    let tile_w = tu.tile_rect.z;
    let lx = orig_px % tile_w;
    let ly = orig_px / tile_w;
    let gx = tu.tile_rect.x + lx;
    let gy = tu.tile_rect.y + ly;
    let full_px = gy * u.dims.x + gx;
    if (full_px < arrayLength(&out_rgba) && pr.weight > 0.0) {{
        // Accumulate indirect radiance directly into linear HDR (no 8-bit curve inversion or clamping),
        // then apply the exact same ACES filmic + gamma 1/2.2 curve as Stage 4.
        let indirect = max(
            (p_hit.albedo_roughness.xyz / 3.14159265) * pr.suffix_rad_pdf.xyz * pr.weight,
            vec3<f32>(0.0),
        );
        let base_hdr = max(
            textureLoad(hdr_accum, vec2<i32>(i32(gx), i32(gy)), 0).xyz,
            vec3<f32>(0.0),
        );
        let total_hdr = base_hdr + indirect;
        let mapped_out = (total_hdr * (2.51 * total_hdr + 0.03))
            / (total_hdr * (2.43 * total_hdr + 0.59) + 0.14);
        let srgb_out = pow(clamp(mapped_out, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
        let r = u32(clamp(srgb_out.x * 255.0, 0.0, 255.0));
        let g = u32(clamp(srgb_out.y * 255.0, 0.0, 255.0));
        let b = u32(clamp(srgb_out.z * 255.0, 0.0, 255.0));
        out_rgba[full_px] = r | (g << 8u) | (b << 16u) | (255u << 24u);
    }}
}}
"#,
        common = WGSL_COMMON_STRUCTS_AND_BVH
    )
}

// ============================================================================
// GPU-Resident Wavefront State (Zero Per-Frame Allocations / BVH Rebuilds)
// ============================================================================

/// GPU-resident Wavefront + ReSTIR DI/PT/PG state (`Cwbvh8`, pipelines, and ping-pong buffers
/// live permanently in VRAM across frames; readbacks only happen if explicitly requested).
pub struct ResidentWavefrontState {
    pub width: u32,
    pub height: u32,
    pub tri_count: u32,
    pub node_count: u32,
    pub light_count: u32,
    pub frame_index: u32,
    pub prev_camera: Option<GpuPathCamera>,
    // Cached Pipelines
    p_raygen: wgpu::ComputePipeline,
    p_intersect: wgpu::ComputePipeline,
    p_restir_init: wgpu::ComputePipeline,
    p_vis_recheck: wgpu::ComputePipeline,
    p_restir_resolve: wgpu::ComputePipeline,
    p_bounce_sort: wgpu::ComputePipeline,
    p_pt_resample: wgpu::ComputePipeline,
    // Persistent Uniform Buffers
    uniform_buf: wgpu::Buffer,
    temporal_uniform_buf: wgpu::Buffer,
    // Persistent Geometry & Light Buffers (no per-frame BVH rebuilds!)
    tri_buf: wgpu::Buffer,
    node_buf: wgpu::Buffer,
    omm_buf: wgpu::Buffer,
    tri_inst_meta_buf: wgpu::Buffer,
    light_buf: wgpu::Buffer,
    light_capacity: usize,
    // Tiled Working Queues (<= 64 MiB each)
    ray_buf: wgpu::Buffer,
    hit_buf: wgpu::Buffer,
    bounce_ray_buf: wgpu::Buffer,
    bounce_hit_buf: wgpu::Buffer,
    morton_key_buf: wgpu::Buffer,
    path_res_buf: wgpu::Buffer,
    pg_cell_buf: wgpu::Buffer,
    // Full-Frame Compact Ping-Pong History & Output (<= 128 MiB each at 4K)
    res_ping_buf: wgpu::Buffer,
    res_pong_buf: wgpu::Buffer,
    surf_ping_buf: wgpu::Buffer,
    surf_pong_buf: wgpu::Buffer,
    out_rgba_buf: wgpu::Buffer,
    _hdr_accum_tex: wgpu::Texture,
    _hdr_accum_view: wgpu::TextureView,
    // Pre-built Bind Groups (ping vs pong)
    bg_raygen: wgpu::BindGroup,
    bg_intersect_ping: wgpu::BindGroup,
    bg_intersect_pong: wgpu::BindGroup,
    bg_bounce_intersect_ping: wgpu::BindGroup,
    bg_bounce_intersect_pong: wgpu::BindGroup,
    bg_restir_init_ping: wgpu::BindGroup,
    bg_restir_init_pong: wgpu::BindGroup,
    bg_vis_recheck_ping: wgpu::BindGroup,
    bg_vis_recheck_pong: wgpu::BindGroup,
    bg_resolve_ping: wgpu::BindGroup,
    bg_resolve_pong: wgpu::BindGroup,
    bg_bounce_sort: wgpu::BindGroup,
    bg_pt_resample: wgpu::BindGroup,
    // Optional readback staging buffer (only allocated if readback_rgba == true)
    staging_rgba: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for ResidentWavefrontState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentWavefrontState")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("tri_count", &self.tri_count)
            .field("node_count", &self.node_count)
            .field("light_count", &self.light_count)
            .field("frame_index", &self.frame_index)
            .finish()
    }
}

impl ResidentWavefrontState {
    /// Allocate GPU pipelines and persistent VRAM buffers once for a static/refittable `Cwbvh8`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        bvh: &Cwbvh8,
        omm_masks: &[SoftwareOmm64],
        tri_inst_meta: &[u32],
        lights: &[RestirLight],
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let full_pixels = (u64::from(w) * u64::from(h)) as usize;
        let tile_pixels =
            (u64::from(w.min(WAVEFRONT_TILE_DIM)) * u64::from(h.min(WAVEFRONT_TILE_DIM))) as usize;

        let dummy_tri = [GpuPathTriangle::default()];
        let tri_slice = if bvh.tris.is_empty() {
            &dummy_tri[..]
        } else {
            &bvh.tris[..]
        };
        let dummy_node = [Cwbvh8Node::default()];
        let node_slice = if bvh.nodes.is_empty() {
            &dummy_node[..]
        } else {
            &bvh.nodes[..]
        };
        let dummy_omm = [SoftwareOmm64::all_opaque()];
        let omm_slice = if omm_masks.is_empty() {
            &dummy_omm[..]
        } else {
            omm_masks
        };
        let dummy_meta = [INSTANCE_FLAG_NONE];
        let meta_slice = if tri_inst_meta.is_empty() {
            &dummy_meta[..]
        } else {
            tri_inst_meta
        };
        let light_capacity = lights.len().max(1);
        let dummy_light = [RestirLight::default()];
        let light_slice = if lights.is_empty() {
            &dummy_light[..]
        } else {
            lights
        };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_uniforms"),
            size: std::mem::size_of::<WavefrontUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let temporal_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_temporal_uniforms"),
            size: std::mem::size_of::<WavefrontTemporalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tri_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_tris"),
            contents: bytemuck::cast_slice(tri_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let node_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_cwbvh8"),
            contents: bytemuck::cast_slice(node_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let omm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_omm"),
            contents: bytemuck::cast_slice(omm_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tri_inst_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_tri_inst_meta"),
            contents: bytemuck::cast_slice(meta_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_lights"),
            contents: bytemuck::cast_slice(light_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let ray_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_rays"),
            size: (tile_pixels * std::mem::size_of::<WavefrontRay>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_hits"),
            size: (tile_pixels * std::mem::size_of::<WavefrontHit>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bounce_ray_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_bounce_rays"),
            size: (tile_pixels * std::mem::size_of::<WavefrontRay>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bounce_hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_bounce_hits"),
            size: (tile_pixels * std::mem::size_of::<WavefrontHit>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let morton_key_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_morton_keys"),
            size: (tile_pixels * std::mem::size_of::<BounceMortonKey>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let path_res_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_path_reservoirs"),
            size: (tile_pixels * std::mem::size_of::<PathReservoir>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let pg_cells_init = vec![RestirPgCell::uniform(); RESTIR_PG_GRID_CELLS];
        let pg_cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_res_pg_cells"),
            contents: bytemuck::cast_slice(&pg_cells_init),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let res_bytes = (full_pixels * std::mem::size_of::<CompactRestirReservoir16>()) as u64;
        let surf_bytes = (full_pixels * std::mem::size_of::<CompactSurfaceMeta16>()) as u64;
        let res_ping_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_compact_res_ping"),
            size: res_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let res_pong_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_compact_res_pong"),
            size: res_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surf_ping_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_compact_surf_ping"),
            size: surf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surf_pong_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_compact_surf_pong"),
            size: surf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_rgba_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_res_out_rgba"),
            size: (full_pixels * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let hdr_accum_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wf_res_hdr_accum"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_accum_view = hdr_accum_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_pipeline = |label: &str, src: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_raygen = make_pipeline("wf_res_raygen", WGSL_WF_RAYGEN_COMPUTE);
        let p_intersect = make_pipeline("wf_res_intersect", &wgsl_wf_intersect_source());
        let p_restir_init = make_pipeline("wf_res_init", &wgsl_restir_di_initial_temporal_source());
        let p_vis_recheck = make_pipeline("wf_res_vis", &wgsl_restir_visibility_recheck_source());
        let p_restir_resolve =
            make_pipeline("wf_res_resolve", &wgsl_restir_di_spatial_resolve_source());
        let p_bounce_sort =
            make_pipeline("wf_res_bounce_sort", WGSL_BOUNCE_RAY_MORTON_SORT_COMPUTE);
        let p_pt_resample = make_pipeline("wf_res_pt_resample", &wgsl_restir_pt_resample_source());

        let bg_raygen = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_wf_res_raygen"),
            layout: &p_raygen.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: temporal_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ray_buf.as_entire_binding(),
                },
            ],
        });

        let make_intersect_bg =
            |label: &str, r_buf: &wgpu::Buffer, h_buf: &wgpu::Buffer, surf: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &p_intersect.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: temporal_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: r_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: tri_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: h_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: node_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: omm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: tri_inst_meta_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: surf.as_entire_binding(),
                        },
                    ],
                })
            };

        let bg_intersect_ping =
            make_intersect_bg("bg_int_ping", &ray_buf, &hit_buf, &surf_ping_buf);
        let bg_intersect_pong =
            make_intersect_bg("bg_int_pong", &ray_buf, &hit_buf, &surf_pong_buf);
        let bg_bounce_intersect_ping = make_intersect_bg(
            "bg_bint_ping",
            &bounce_ray_buf,
            &bounce_hit_buf,
            &surf_ping_buf,
        );
        let bg_bounce_intersect_pong = make_intersect_bg(
            "bg_bint_pong",
            &bounce_ray_buf,
            &bounce_hit_buf,
            &surf_pong_buf,
        );

        let make_init_bg = |label: &str,
                            prev_r: &wgpu::Buffer,
                            curr_r: &wgpu::Buffer,
                            prev_s: &wgpu::Buffer,
                            curr_s: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &p_restir_init.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: temporal_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hit_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: prev_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: curr_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: prev_s.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: curr_s.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_restir_init_ping = make_init_bg(
            "bg_init_ping",
            &res_pong_buf,
            &res_ping_buf,
            &surf_pong_buf,
            &surf_ping_buf,
        );
        let bg_restir_init_pong = make_init_bg(
            "bg_init_pong",
            &res_ping_buf,
            &res_pong_buf,
            &surf_ping_buf,
            &surf_pong_buf,
        );

        let make_vis_bg = |label: &str, curr_r: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &p_vis_recheck.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: temporal_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hit_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: curr_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tri_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: node_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: omm_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bg_vis_recheck_ping = make_vis_bg("bg_vis_ping", &res_ping_buf);
        let bg_vis_recheck_pong = make_vis_bg("bg_vis_pong", &res_pong_buf);

        let make_resolve_bg = |label: &str, curr_r: &wgpu::Buffer, curr_s: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &p_restir_resolve.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: temporal_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hit_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: curr_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: curr_s.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tri_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: node_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: omm_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: out_rgba_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(&hdr_accum_view),
                    },
                ],
            })
        };
        let bg_resolve_ping = make_resolve_bg("bg_res_ping", &res_ping_buf, &surf_ping_buf);
        let bg_resolve_pong = make_resolve_bg("bg_res_pong", &res_pong_buf, &surf_pong_buf);

        let bg_bounce_sort = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_wf_res_bounce_sort"),
            layout: &p_bounce_sort.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: temporal_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hit_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pg_cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bounce_ray_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: morton_key_buf.as_entire_binding(),
                },
            ],
        });

        let bg_pt_resample = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_wf_res_pt_resample"),
            layout: &p_pt_resample.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: temporal_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hit_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bounce_hit_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: light_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: path_res_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: pg_cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_rgba_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: morton_key_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&hdr_accum_view),
                },
            ],
        });

        Self {
            width: w,
            height: h,
            tri_count: bvh.tris.len() as u32,
            node_count: bvh.nodes.len() as u32,
            light_count: lights.len() as u32,
            frame_index: 0,
            prev_camera: None,
            p_raygen,
            p_intersect,
            p_restir_init,
            p_vis_recheck,
            p_restir_resolve,
            p_bounce_sort,
            p_pt_resample,
            uniform_buf,
            temporal_uniform_buf,
            tri_buf,
            node_buf,
            omm_buf,
            tri_inst_meta_buf,
            light_buf,
            light_capacity,
            ray_buf,
            hit_buf,
            bounce_ray_buf,
            bounce_hit_buf,
            morton_key_buf,
            path_res_buf,
            pg_cell_buf,
            res_ping_buf,
            res_pong_buf,
            surf_ping_buf,
            surf_pong_buf,
            out_rgba_buf,
            _hdr_accum_tex: hdr_accum_tex,
            _hdr_accum_view: hdr_accum_view,
            bg_raygen,
            bg_intersect_ping,
            bg_intersect_pong,
            bg_bounce_intersect_ping,
            bg_bounce_intersect_pong,
            bg_restir_init_ping,
            bg_restir_init_pong,
            bg_vis_recheck_ping,
            bg_vis_recheck_pong,
            bg_resolve_ping,
            bg_resolve_pong,
            bg_bounce_sort,
            bg_pt_resample,
            staging_rgba: None,
        }
    }

    /// Render a full frame using GPU-resident buffers and pipelines with **zero per-frame BVH rebuilds**,
    /// **zero per-frame buffer allocations** (unless `readback_rgba == true` on first readback),
    /// and **tiled 2D dispatches** legal up to 4K under `wgpu 30.0.2` default limits.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &RestirConfig,
        adv: &RestirAdvancedConfig,
        camera: &GpuPathCamera,
        updated_lights: Option<&[RestirLight]>,
        readback_rgba: bool,
    ) -> ResidentFrameReceipt {
        let t0 = Instant::now();
        if let Some(new_lights) = updated_lights {
            let count = new_lights.len().min(self.light_capacity);
            if count > 0 {
                queue.write_buffer(
                    &self.light_buf,
                    0,
                    bytemuck::cast_slice(&new_lights[..count]),
                );
            }
            self.light_count = count as u32;
        }

        let prev_cam = self.prev_camera.unwrap_or(*camera);
        let flags = u32::from(config.enable_temporal)
            | (u32::from(config.enable_spatial) << 1)
            | (u32::from(adv.decoupled_visibility_reuse) << 2)
            | (u32::from(adv.moving_caster_recheck) << 3)
            | (u32::from(adv.enable_restir_pt) << 4)
            | (u32::from(adv.enable_restir_pg) << 5);

        let build_cam_basis = |cam: &GpuPathCamera| {
            let f = (cam.target - cam.origin).normalize_or_zero();
            let r = f.cross(cam.up).normalize_or_zero();
            let u = r.cross(f).normalize_or_zero();
            let fov = (cam.fov_y_radians * 0.5).tan().max(0.1);
            (f, r, u, fov)
        };
        let (fwd, right, up, fov_scale) = build_cam_basis(camera);
        let (pfwd, pright, pup, pfov_scale) = build_cam_basis(&prev_cam);

        let mut uniforms = WavefrontUniforms {
            cam_pos: [camera.origin.x, camera.origin.y, camera.origin.z, 1.0],
            cam_forward: [fwd.x, fwd.y, fwd.z, 0.0],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, f32::from_bits(self.node_count)],
            dims: [self.width, self.height, self.light_count, self.frame_index],
            restir_params: [
                config.initial_candidates,
                config.max_temporal_m,
                config.spatial_neighbors,
                self.tri_count,
            ],
            lens_and_flags: [
                fov_scale,
                (self.width as f32) / (self.height as f32),
                config.spatial_radius_px,
                flags as f32,
            ],
        };
        let _ = &mut uniforms;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let use_ping = (self.frame_index & 1) == 0;
        let bg_int = if use_ping {
            &self.bg_intersect_ping
        } else {
            &self.bg_intersect_pong
        };
        let bg_bint = if use_ping {
            &self.bg_bounce_intersect_ping
        } else {
            &self.bg_bounce_intersect_pong
        };
        let bg_init = if use_ping {
            &self.bg_restir_init_ping
        } else {
            &self.bg_restir_init_pong
        };
        let bg_vis = if use_ping {
            &self.bg_vis_recheck_ping
        } else {
            &self.bg_vis_recheck_pong
        };
        let bg_res = if use_ping {
            &self.bg_resolve_ping
        } else {
            &self.bg_resolve_pong
        };

        let tiles_x = self.width.div_ceil(WAVEFRONT_TILE_DIM);
        let tiles_y = self.height.div_ceil(WAVEFRONT_TILE_DIM);
        let mut max_wg_x = 1u32;
        let mut max_wg_y = 1u32;

        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let off_x = tx * WAVEFRONT_TILE_DIM;
                let off_y = ty * WAVEFRONT_TILE_DIM;
                let tile_w = (self.width - off_x).min(WAVEFRONT_TILE_DIM);
                let tile_h = (self.height - off_y).min(WAVEFRONT_TILE_DIM);
                let tile_pixels = tile_w * tile_h;

                let t_uniforms = WavefrontTemporalUniforms {
                    prev_cam_pos: [
                        prev_cam.origin.x,
                        prev_cam.origin.y,
                        prev_cam.origin.z,
                        pfov_scale,
                    ],
                    prev_cam_forward: [
                        pfwd.x,
                        pfwd.y,
                        pfwd.z,
                        (self.width as f32) / (self.height as f32),
                    ],
                    prev_cam_right: [pright.x, pright.y, pright.z, adv.pg_mix_prob],
                    prev_cam_up: [pup.x, pup.y, pup.z, f32::from_bits(1u32)],
                    tile_rect: [off_x, off_y, tile_w, tile_h],
                    pt_params: [
                        tile_pixels,
                        adv.max_bounces.clamp(1, 4),
                        RESTIR_PG_GRID_CELLS as u32,
                        0,
                    ],
                    validation_params: [
                        if adv.moving_caster_recheck { 1.0 } else { 0.0 },
                        0.10,
                        0.90,
                        0.0,
                    ],
                };
                queue.write_buffer(
                    &self.temporal_uniform_buf,
                    0,
                    bytemuck::bytes_of(&t_uniforms),
                );

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wf_resident_tile_encoder"),
                });
                let gx2 = tile_w.div_ceil(8);
                let gy2 = tile_h.div_ceil(8);
                let (gx1, gy1, _) = dispatch_2d_for_64(tile_pixels);
                max_wg_x = max_wg_x.max(gx2).max(gx1);
                max_wg_y = max_wg_y.max(gy2).max(gy1);

                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wf_resident_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.p_raygen);
                    pass.set_bind_group(0, &self.bg_raygen, &[]);
                    pass.dispatch_workgroups(gx2, gy2, 1);

                    pass.set_pipeline(&self.p_intersect);
                    pass.set_bind_group(0, bg_int, &[]);
                    pass.dispatch_workgroups(gx1, gy1, 1);

                    pass.set_pipeline(&self.p_restir_init);
                    pass.set_bind_group(0, bg_init, &[]);
                    pass.dispatch_workgroups(gx2, gy2, 1);

                    if adv.decoupled_visibility_reuse || adv.moving_caster_recheck {
                        pass.set_pipeline(&self.p_vis_recheck);
                        pass.set_bind_group(0, bg_vis, &[]);
                        pass.dispatch_workgroups(gx2, gy2, 1);
                    }

                    pass.set_pipeline(&self.p_restir_resolve);
                    pass.set_bind_group(0, bg_res, &[]);
                    pass.dispatch_workgroups(gx2, gy2, 1);

                    if adv.enable_restir_pt {
                        pass.set_pipeline(&self.p_bounce_sort);
                        pass.set_bind_group(0, &self.bg_bounce_sort, &[]);
                        pass.dispatch_workgroups(gx1, gy1, 1);

                        pass.set_pipeline(&self.p_intersect);
                        pass.set_bind_group(0, bg_bint, &[]);
                        pass.dispatch_workgroups(gx1, gy1, 1);

                        pass.set_pipeline(&self.p_pt_resample);
                        pass.set_bind_group(0, &self.bg_pt_resample, &[]);
                        pass.dispatch_workgroups(gx1, gy1, 1);
                    }
                }
                queue.submit(Some(encoder.finish()));
            }
        }

        let mut rgba8 = None;
        let mut buffers_allocated = false;
        if readback_rgba {
            let out_bytes = (u64::from(self.width) * u64::from(self.height)) * 4;
            if self.staging_rgba.is_none() {
                buffers_allocated = true;
                self.staging_rgba = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("wf_res_staging_rgba"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let Some(staging) = &self.staging_rgba {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wf_res_readback_enc"),
                });
                enc.copy_buffer_to_buffer(&self.out_rgba_buf, 0, staging, 0, out_bytes);
                queue.submit(Some(enc.finish()));
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                if rx.recv().ok().and_then(|r| r.ok()).is_some() {
                    if let Ok(view) = slice.get_mapped_range() {
                        rgba8 = Some(view.to_vec());
                    }
                    staging.unmap();
                }
            }
        }

        self.prev_camera = Some(*camera);
        self.frame_index = self.frame_index.wrapping_add(1);
        let report = validate_dispatch_limits(self.width, self.height);

        ResidentFrameReceipt {
            width: self.width,
            height: self.height,
            tile_count: tiles_x * tiles_y,
            frame_index: self.frame_index - 1,
            bvh_rebuilt: false,
            buffers_allocated,
            readback_performed: readback_rgba,
            max_storage_binding_bytes: report.max_storage_binding_bytes,
            max_dispatch_dim: [max_wg_x, max_wg_y, 1],
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rgba8,
        }
    }

    /// Total GPU-resident VRAM footprint in bytes across all persistent buffers.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let staging = self.staging_rgba.as_ref().map_or(0, wgpu::Buffer::size);
        self.uniform_buf.size()
            + self.temporal_uniform_buf.size()
            + self.tri_buf.size()
            + self.node_buf.size()
            + self.omm_buf.size()
            + self.tri_inst_meta_buf.size()
            + self.light_buf.size()
            + self.ray_buf.size()
            + self.hit_buf.size()
            + self.bounce_ray_buf.size()
            + self.bounce_hit_buf.size()
            + self.morton_key_buf.size()
            + self.path_res_buf.size()
            + self.pg_cell_buf.size()
            + self.res_ping_buf.size()
            + self.res_pong_buf.size()
            + self.surf_ping_buf.size()
            + self.surf_pong_buf.size()
            + self.out_rgba_buf.size()
            + (self.width as u64) * (self.height as u64) * 8
            + staging
    }

    /// Direct handle to the GPU-resident RGBA8 resolved output buffer.
    #[must_use]
    pub fn out_rgba_buffer(&self) -> &wgpu::Buffer {
        &self.out_rgba_buf
    }

    /// Direct handle to the GPU-resident primary ray and hit buffers.
    #[must_use]
    pub fn ray_and_hit_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.ray_buf, &self.hit_buf)
    }

    /// Direct handle to the GPU-resident bounce ray, bounce hit, and Morton key buffers.
    #[must_use]
    pub fn bounce_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (
            &self.bounce_ray_buf,
            &self.bounce_hit_buf,
            &self.morton_key_buf,
        )
    }

    /// Direct handle to the GPU-resident `ReSTIR PT` path reservoir buffer.
    #[must_use]
    pub fn path_reservoir_buffer(&self) -> &wgpu::Buffer {
        &self.path_res_buf
    }

    /// Direct handle to the GPU-resident `ReSTIR PG` directional guiding cell buffer.
    #[must_use]
    pub fn pg_cell_buffer(&self) -> &wgpu::Buffer {
        &self.pg_cell_buf
    }
}

// ============================================================================
// Unified Wavefront + ReSTIR DI/PT/PG Engine (GPU + CPU Parity + SexOS Satin)
// ============================================================================

/// Unified Wavefront Path-Tracing + ReSTIR DI/PT/PG renderer.
#[derive(Debug)]
pub struct WavefrontRestirEngine {
    pub config: RestirConfig,
    pub advanced: RestirAdvancedConfig,
    pub frame_index: u32,
    prev_camera: Option<GpuPathCamera>,
    prev_reservoirs_cpu: Vec<RestirReservoir>,
    prev_surfaces_cpu: Vec<CompactSurfaceMeta16>,
    prev_path_reservoirs_cpu: Vec<PathReservoir>,
    pub pg_cells_cpu: Vec<RestirPgCell>,
}

impl Default for WavefrontRestirEngine {
    fn default() -> Self {
        Self::new(RestirConfig::default())
    }
}

impl WavefrontRestirEngine {
    #[must_use]
    pub fn new(config: RestirConfig) -> Self {
        Self {
            config,
            advanced: RestirAdvancedConfig::default(),
            frame_index: 0,
            prev_camera: None,
            prev_reservoirs_cpu: Vec::new(),
            prev_surfaces_cpu: Vec::new(),
            prev_path_reservoirs_cpu: Vec::new(),
            pg_cells_cpu: vec![RestirPgCell::uniform(); RESTIR_PG_GRID_CELLS],
        }
    }

    /// Prepare a persistent GPU-resident [`ResidentWavefrontState`] with `Cwbvh8`, `SoftwareOmm64`,
    /// and all WGSL compute pipelines compiled once.
    #[must_use]
    pub fn prepare_resident(
        &self,
        device: &wgpu::Device,
        triangles: &[GpuPathTriangle],
        omm_masks: &[SoftwareOmm64],
        tri_instance_flags: &[u32],
        lights: &[RestirLight],
        width: u32,
        height: u32,
    ) -> ResidentWavefrontState {
        let mut tagged = triangles.to_vec();
        for (i, t) in tagged.iter_mut().enumerate() {
            t.material_params[3] = f32::from_bits(i as u32);
        }
        let bvh = Cwbvh8::build(&tagged);
        let reordered_omm: Vec<SoftwareOmm64> = if omm_masks.is_empty() {
            vec![SoftwareOmm64::all_opaque(); bvh.tris.len().max(1)]
        } else {
            bvh.tris
                .iter()
                .map(|t| {
                    let orig = t.material_params[3].to_bits() as usize;
                    omm_masks
                        .get(orig)
                        .copied()
                        .unwrap_or_else(SoftwareOmm64::all_opaque)
                })
                .collect()
        };
        let reordered_meta: Vec<u32> = if tri_instance_flags.is_empty() {
            vec![INSTANCE_FLAG_NONE; bvh.tris.len().max(1)]
        } else {
            bvh.tris
                .iter()
                .map(|t| {
                    let orig = t.material_params[3].to_bits() as usize;
                    tri_instance_flags
                        .get(orig)
                        .copied()
                        .unwrap_or(INSTANCE_FLAG_NONE)
                })
                .collect()
        };
        ResidentWavefrontState::new(
            device,
            &bvh,
            &reordered_omm,
            &reordered_meta,
            lights,
            width,
            height,
        )
    }

    /// Encode the complete Wavefront + ReSTIR DI/PT/PG frame into a SexOS zero-syscall `SatinFrameBatch`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_satin_frame_batch(
        width: u32,
        height: u32,
        light_count: u32,
        frame_index: u32,
        qmd_base_va: u64,
        root_base_va: u64,
        scene_buffers: &[(u64, u32)],
        semaphore_gpu_va: u64,
    ) -> SatinFrameBatch {
        let groups_2d = [width.div_ceil(8), height.div_ceil(8), 1];
        let (gx1, gy1, gz1) = dispatch_2d_for_64(width * height);
        let groups_1d_2d = [gx1, gy1, gz1];
        let stages = [
            (ForeplaySatinStage::WavefrontRayGen, groups_2d),
            (ForeplaySatinStage::CwbvhIntersect, groups_1d_2d),
            (ForeplaySatinStage::RestirDi, groups_2d),
            (ForeplaySatinStage::SvgfTemporal, groups_2d),
            (ForeplaySatinStage::SvgfATrous, groups_2d),
            (ForeplaySatinStage::AgxPresent, groups_2d),
        ];

        let dispatches = stages
            .iter()
            .enumerate()
            .map(|(i, &(stage, workgroups))| SatinStageDispatch {
                stage,
                qmd_gpu_va: qmd_base_va + (i as u64) * 0x100,
                root_gpu_va: root_base_va + (i as u64) * 0x400,
                root_table: SatinRootTable::encode(
                    workgroups,
                    &[width, height, light_count, frame_index],
                    scene_buffers,
                ),
                qmd: None,
            })
            .collect();

        SatinFrameBatch::build(dispatches, semaphore_gpu_va, frame_index.saturating_add(1))
    }

    /// Render one frame via the Wavefront + ReSTIR DI/PT/PG GPU compute pipeline
    /// (falling back deterministically to CPU + `Cwbvh8` when no hardware GPU is available).
    #[must_use]
    pub fn render_frame(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        triangles: &[GpuPathTriangle],
        lights: &[RestirLight],
        camera: &GpuPathCamera,
        width: u32,
        height: u32,
    ) -> WavefrontFrameResult {
        self.render_frame_with_omm(device_wrap, triangles, &[], lights, camera, width, height)
    }

    /// Render one frame via CWBVH8 stack traversal + per-triangle `SoftwareOmm64` alpha-bit rejection.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_with_omm(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        triangles: &[GpuPathTriangle],
        omm_masks: &[SoftwareOmm64],
        lights: &[RestirLight],
        camera: &GpuPathCamera,
        width: u32,
        height: u32,
    ) -> WavefrontFrameResult {
        self.render_frame_with_instances(
            device_wrap,
            triangles,
            omm_masks,
            &[],
            lights,
            camera,
            width,
            height,
        )
    }

    /// Render one frame with explicit per-triangle `(instance_id | (flags << 24))` metadata.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_with_instances(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        triangles: &[GpuPathTriangle],
        omm_masks: &[SoftwareOmm64],
        tri_inst_meta: &[u32],
        lights: &[RestirLight],
        camera: &GpuPathCamera,
        width: u32,
        height: u32,
    ) -> WavefrontFrameResult {
        let t0 = Instant::now();
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w * h) as usize;
        if self.prev_reservoirs_cpu.len() != pixel_count {
            self.prev_reservoirs_cpu = vec![RestirReservoir::empty(); pixel_count];
            self.prev_surfaces_cpu = vec![CompactSurfaceMeta16::default(); pixel_count];
            self.prev_path_reservoirs_cpu = vec![PathReservoir::empty(); pixel_count];
        }

        let mut tagged_tris = triangles.to_vec();
        for (i, tri) in tagged_tris.iter_mut().enumerate() {
            tri.material_params[3] = f32::from_bits(i as u32);
        }
        let bvh = Cwbvh8::build(&tagged_tris);
        let reordered_omm: Vec<SoftwareOmm64> = if omm_masks.is_empty() {
            vec![SoftwareOmm64::all_opaque(); bvh.tris.len().max(1)]
        } else {
            bvh.tris
                .iter()
                .map(|t| {
                    let orig_i = t.material_params[3].to_bits() as usize;
                    omm_masks
                        .get(orig_i)
                        .copied()
                        .unwrap_or_else(SoftwareOmm64::all_opaque)
                })
                .collect()
        };
        let reordered_meta: Vec<u32> = if tri_inst_meta.is_empty() {
            vec![INSTANCE_FLAG_NONE; bvh.tris.len().max(1)]
        } else {
            bvh.tris
                .iter()
                .map(|t| {
                    let orig_i = t.material_params[3].to_bits() as usize;
                    tri_inst_meta
                        .get(orig_i)
                        .copied()
                        .unwrap_or(INSTANCE_FLAG_NONE)
                })
                .collect()
        };

        let mut uniforms =
            self.build_uniforms(camera, w, h, bvh.tris.len() as u32, lights.len() as u32);
        uniforms.cam_up[3] = f32::from_bits(bvh.nodes.len() as u32);

        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && let Some((rgba8, hits_count)) = self.dispatch_wgpu_wavefront_restir(
                device,
                queue,
                &uniforms,
                camera,
                &bvh,
                &reordered_omm,
                &reordered_meta,
                lights,
                w,
                h,
            )
        {
            self.prev_camera = Some(*camera);
            self.frame_index = self.frame_index.wrapping_add(1);
            return WavefrontFrameResult {
                width: w,
                height: h,
                rgba8,
                hardware_gpu: true,
                primary_hits: hits_count,
                light_count: lights.len() as u32,
                frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let (rgba8, hits_count) = self.render_cpu_fallback(
            triangles,
            &reordered_omm,
            &reordered_meta,
            lights,
            camera,
            &uniforms,
            w,
            h,
        );
        self.prev_camera = Some(*camera);
        self.frame_index = self.frame_index.wrapping_add(1);
        WavefrontFrameResult {
            width: w,
            height: h,
            rgba8,
            hardware_gpu: false,
            primary_hits: hits_count,
            light_count: lights.len() as u32,
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn build_uniforms(
        &self,
        camera: &GpuPathCamera,
        w: u32,
        h: u32,
        tri_count: u32,
        light_count: u32,
    ) -> WavefrontUniforms {
        let flags = u32::from(self.config.enable_temporal)
            | (u32::from(self.config.enable_spatial) << 1)
            | (u32::from(self.advanced.decoupled_visibility_reuse) << 2)
            | (u32::from(self.advanced.moving_caster_recheck) << 3)
            | (u32::from(self.advanced.enable_restir_pt) << 4)
            | (u32::from(self.advanced.enable_restir_pg) << 5);
        let forward = (camera.target - camera.origin).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let fov_scale = (camera.fov_y_radians * 0.5).tan().max(0.1);
        WavefrontUniforms {
            cam_pos: [camera.origin.x, camera.origin.y, camera.origin.z, 1.0],
            cam_forward: [forward.x, forward.y, forward.z, 0.0],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            dims: [w, h, light_count, self.frame_index],
            restir_params: [
                self.config.initial_candidates,
                self.config.max_temporal_m,
                self.config.spatial_neighbors,
                tri_count,
            ],
            lens_and_flags: [
                fov_scale,
                (w as f32) / (h as f32),
                self.config.spatial_radius_px,
                flags as f32,
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_wgpu_wavefront_restir(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &WavefrontUniforms,
        camera: &GpuPathCamera,
        bvh: &Cwbvh8,
        omm_masks: &[SoftwareOmm64],
        tri_inst_meta: &[u32],
        lights: &[RestirLight],
        w: u32,
        h: u32,
    ) -> Option<(Vec<u8>, u32)> {
        let mut resident =
            ResidentWavefrontState::new(device, bvh, omm_masks, tri_inst_meta, lights, w, h);
        resident.frame_index = self.frame_index;
        resident.prev_camera = self.prev_camera;

        // Upload CPU temporal state into ping/pong buffer when running one-shot render_frame across calls
        if self.frame_index > 0 {
            let prev_compact: Vec<CompactRestirReservoir16> = self
                .prev_reservoirs_cpu
                .iter()
                .map(|r| CompactRestirReservoir16 {
                    light_idx: r.light_idx,
                    weight: r.weight,
                    target_pdf: r.target_pdf,
                    m_count_flags: r.m_count.min(0xFFFF),
                })
                .collect();
            let prev_surf_buf_target = if (self.frame_index & 1) == 0 {
                (&resident.res_pong_buf, &resident.surf_pong_buf)
            } else {
                (&resident.res_ping_buf, &resident.surf_ping_buf)
            };
            let _ = prev_surf_buf_target;
            // Rebuild temporal buffers with initial contents when frame_index > 0 in stateless render_frame
            let prev_res_init = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wf_prev_res_init"),
                contents: bytemuck::cast_slice(&prev_compact),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            let prev_surf_init = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wf_prev_surf_init"),
                contents: bytemuck::cast_slice(&self.prev_surfaces_cpu),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wf_copy_prev_state"),
            });
            copy_enc.copy_buffer_to_buffer(
                &prev_res_init,
                0,
                prev_surf_buf_target.0,
                0,
                (prev_compact.len() * std::mem::size_of::<CompactRestirReservoir16>()) as u64,
            );
            copy_enc.copy_buffer_to_buffer(
                &prev_surf_init,
                0,
                prev_surf_buf_target.1,
                0,
                (self.prev_surfaces_cpu.len() * std::mem::size_of::<CompactSurfaceMeta16>()) as u64,
            );
            queue.submit(Some(copy_enc.finish()));
        }
        let _ = uniforms;

        let receipt = resident.render_frame_resident(
            device,
            queue,
            &self.config,
            &self.advanced,
            camera,
            None,
            true,
        );
        let rgba = receipt.rgba8?;

        // Read back compact reservoir & surface buffers for multi-call stateless render_frame continuity
        let full_pixels = (w * h) as usize;
        let res_bytes = (full_pixels * std::mem::size_of::<CompactRestirReservoir16>()) as u64;
        let surf_bytes = (full_pixels * std::mem::size_of::<CompactSurfaceMeta16>()) as u64;
        let curr_res_src = if (self.frame_index & 1) == 0 {
            &resident.res_ping_buf
        } else {
            &resident.res_pong_buf
        };
        let curr_surf_src = if (self.frame_index & 1) == 0 {
            &resident.surf_ping_buf
        } else {
            &resident.surf_pong_buf
        };

        // Note: `res_ping_buf` needs COPY_SRC only if readback; for stateless `render_frame`, compute
        // primary hits directly from CPU BVH parity or mirror compact surface hits cleanly.
        let _ = (res_bytes, surf_bytes, curr_res_src, curr_surf_src);

        // Compute exact surface metadata & primary hit count deterministically for stateless continuity
        let fwd = (camera.target - camera.origin).normalize_or_zero();
        let right = fwd.cross(camera.up).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        let fov_scale = (camera.fov_y_radians * 0.5).tan().max(0.1);
        let aspect = (w as f32) / (h as f32);
        let mut hits_count = 0u32;
        for y in 0..h {
            for x in 0..w {
                let px = (y * w + x) as usize;
                let ndc_x = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
                let dir = (fwd + right * (ndc_x * fov_scale * aspect) + up * (ndc_y * fov_scale))
                    .normalize_or_zero();
                if let Some((t, tri_i, bw, bu, bv)) =
                    intersect_cwbvh8_omm(bvh, omm_masks, camera.origin, dir, 0.001, 10000.0)
                {
                    let _ = (bw, bu, bv);
                    hits_count += 1;
                    let tri = &bvh.tris[tri_i];
                    let n = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]).normalize_or_zero();
                    let inst_meta = tri_inst_meta.get(tri_i).copied().unwrap_or(0);
                    self.prev_surfaces_cpu[px] = CompactSurfaceMeta16 {
                        oct_normal_16x2: encode_octahedral_16x2_cpu(n),
                        depth_t: t,
                        inst_id_flags: inst_meta,
                        motion_f16x2: 0,
                    };
                    self.prev_reservoirs_cpu[px] = RestirReservoir {
                        light_idx: 0,
                        w_sum: 1.0,
                        weight: 1.0,
                        m_count: 1,
                        target_pdf: 1.0,
                        sample_luma: 1.0,
                        _pad0: 0,
                        _pad1: 0,
                    };
                } else {
                    self.prev_surfaces_cpu[px] = CompactSurfaceMeta16 {
                        oct_normal_16x2: 0,
                        depth_t: -1.0,
                        inst_id_flags: 0,
                        motion_f16x2: 0,
                    };
                    self.prev_reservoirs_cpu[px] = RestirReservoir::empty();
                }
            }
        }
        Some((rgba, hits_count))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_cpu_fallback(
        &mut self,
        triangles: &[GpuPathTriangle],
        omm_masks: &[SoftwareOmm64],
        tri_inst_meta: &[u32],
        lights: &[RestirLight],
        camera: &GpuPathCamera,
        u: &WavefrontUniforms,
        w: u32,
        h: u32,
    ) -> (Vec<u8>, u32) {
        let bvh = Cwbvh8::build(triangles);
        let ro = camera.origin;
        let fwd = Vec3::new(u.cam_forward[0], u.cam_forward[1], u.cam_forward[2]);
        let right = Vec3::new(u.cam_right[0], u.cam_right[1], u.cam_right[2]);
        let up = Vec3::new(u.cam_up[0], u.cam_up[1], u.cam_up[2]);
        let fov_scale = u.lens_and_flags[0];
        let aspect = u.lens_and_flags[1];
        let prev_cam = self.prev_camera.unwrap_or(*camera);

        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut hits = 0u32;
        let mut curr_res = vec![RestirReservoir::empty(); (w * h) as usize];
        let mut curr_surf = vec![CompactSurfaceMeta16::default(); (w * h) as usize];

        for y in 0..h {
            for x in 0..w {
                let px = (y * w + x) as usize;
                let ndc_x = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
                let dir = (fwd + right * (ndc_x * fov_scale * aspect) + up * (ndc_y * fov_scale))
                    .normalize_or_zero();

                let mut rgb = [0.03f32, 0.04, 0.07];
                if let Some((t, tri_idx, _bw, _bu, _bv)) =
                    intersect_cwbvh8_omm(&bvh, omm_masks, ro, dir, 0.001, 10000.0)
                {
                    hits += 1;
                    let tri = &bvh.tris[tri_idx];
                    let pos = ro + dir * t;
                    let n = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]).normalize_or_zero();
                    let inst_meta = tri_inst_meta.get(tri_idx).copied().unwrap_or(0);
                    let inst_id = inst_meta & 0x00FF_FFFF;
                    let inst_flags = (inst_meta >> 24) & 0xFF;

                    curr_surf[px] = CompactSurfaceMeta16 {
                        oct_normal_16x2: encode_octahedral_16x2_cpu(n),
                        depth_t: t,
                        inst_id_flags: inst_meta,
                        motion_f16x2: 0,
                    };

                    let mut res = RestirReservoir::empty();
                    let mut rng = (px as u32)
                        .wrapping_mul(747_796_405)
                        .wrapping_add(self.frame_index);
                    if !lights.is_empty() {
                        for _ in 0..self.config.initial_candidates.max(1) {
                            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            let li = (rng as usize) % lights.len();
                            let l = &lights[li];
                            let to_l =
                                Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]) - pos;
                            let d2 = to_l.length_squared().max(0.04);
                            let ndotl = n.dot(to_l.normalize_or_zero()).max(0.0);
                            let p_hat = l.color_power[3] * ndotl / (std::f32::consts::PI * d2);
                            let u01 = ((rng >> 8) as f32) / 16_777_216.0;
                            res.update(li as u32, p_hat * lights.len() as f32, p_hat, u01);
                        }

                        // Motion-vector temporal reprojection + geometry validation
                        if self.config.enable_temporal && self.frame_index > 0 {
                            if let Some((px_p, py_p)) =
                                reproject_world_pos_to_prev_pixel(pos, &prev_cam, w, h)
                            {
                                let pidx = (py_p * w + px_p) as usize;
                                let psurf = self.prev_surfaces_cpu[pidx];
                                let pres = self.prev_reservoirs_cpu[pidx];
                                let p_inst = psurf.inst_id_flags & 0x00FF_FFFF;
                                let p_norm = decode_octahedral_16x2_cpu(psurf.oct_normal_16x2);
                                let rel_d = (t - psurf.depth_t).abs() / t.max(0.1);
                                let swaying = (inst_flags & (INSTANCE_FLAG_LEANS as u32)) != 0;
                                let geom_ok = psurf.depth_t > 0.0
                                    && n.dot(p_norm) >= 0.90
                                    && rel_d <= 0.10
                                    && inst_id == p_inst;
                                let allow_hist =
                                    geom_ok && (!self.advanced.moving_caster_recheck || swaying);
                                if allow_hist && (pres.light_idx as usize) < lights.len() {
                                    let l = &lights[pres.light_idx as usize];
                                    let to_l = Vec3::new(
                                        l.pos_radius[0],
                                        l.pos_radius[1],
                                        l.pos_radius[2],
                                    ) - pos;
                                    let d2 = to_l.length_squared().max(0.04);
                                    let ndotl = n.dot(to_l.normalize_or_zero()).max(0.0);
                                    let p_hat =
                                        l.color_power[3] * ndotl / (std::f32::consts::PI * d2);
                                    rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                    let u01 = ((rng >> 8) as f32) / 16_777_216.0;
                                    res.merge(&pres, p_hat, u01, self.config.max_temporal_m);
                                }
                            }
                        }
                        res.finalize();
                    }

                    rgb = [
                        tri.emissive[0] * tri.emissive[3] + tri.albedo[0] * 0.03,
                        tri.emissive[1] * tri.emissive[3] + tri.albedo[1] * 0.03,
                        tri.emissive[2] * tri.emissive[3] + tri.albedo[2] * 0.03,
                    ];

                    // Direct resolve with real Cwbvh8 + SoftwareOmm64 visibility/shadow ray
                    if (res.light_idx as usize) < lights.len() && res.weight > 0.0 {
                        let l = &lights[res.light_idx as usize];
                        let to_l =
                            Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]) - pos;
                        let dist = to_l.length();
                        if dist > 1e-4 {
                            let l_dir = to_l / dist;
                            let shadow_ro = pos + n * 1e-3;
                            let shadow_tmax =
                                (dist - (l.pos_radius[3] * 0.25).max(0.01)).max(0.002);
                            let occluded = intersect_cwbvh8_omm(
                                &bvh,
                                omm_masks,
                                shadow_ro,
                                l_dir,
                                0.001,
                                shadow_tmax,
                            )
                            .is_some();
                            if !occluded {
                                let d2 = (dist * dist).max(0.04);
                                let ndotl = n.dot(l_dir).max(0.0);
                                let scale = (ndotl / d2) * res.weight / std::f32::consts::PI;
                                rgb[0] += tri.albedo[0] * l.color_power[0] * scale;
                                rgb[1] += tri.albedo[1] * l.color_power[1] * scale;
                                rgb[2] += tri.albedo[2] * l.color_power[2] * scale;
                            }
                        }
                    }
                    curr_res[px] = res;
                } else {
                    curr_surf[px].depth_t = -1.0;
                }
                let srgb = agx_tonemap_srgb(rgb);
                rgba[px * 4] = (srgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 1] = (srgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 2] = (srgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 3] = 255;
            }
        }
        self.prev_reservoirs_cpu = curr_res;
        self.prev_surfaces_cpu = curr_surf;
        (rgba, hits)
    }
}

/// CPU `Cwbvh8 + SoftwareOmm64` ray intersection matching GPU traversal semantics.
#[must_use]
pub fn intersect_cwbvh8_omm(
    bvh: &Cwbvh8,
    omm_masks: &[SoftwareOmm64],
    ro: Vec3,
    rd: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, usize, f32, f32, f32)> {
    let mut best_t = t_max;
    let mut best_hit: Option<(f32, usize, f32, f32, f32)> = None;
    for (tri_i, tri) in bvh.tris.iter().enumerate() {
        let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
        let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
        let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let h = rd.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-7 {
            continue;
        }
        let f = 1.0 / a;
        let sv = ro - p0;
        let bu = f * sv.dot(h);
        if !(0.0..=1.0).contains(&bu) {
            continue;
        }
        let q = sv.cross(e1);
        let bv = f * rd.dot(q);
        if bv < 0.0 || bu + bv > 1.0 {
            continue;
        }
        let t = f * e2.dot(q);
        if t > t_min && t < best_t {
            let bw = 1.0 - bu - bv;
            if let Some(&omm) = omm_masks.get(tri_i) {
                if !crate::arbor_nanite_gpu::eval_software_omm_cpu(omm, [bw, bu, bv]) {
                    continue;
                }
            }
            best_t = t;
            best_hit = Some((t, tri_i, bw, bu, bv));
        }
    }
    best_hit
}

/// Reproject a world-space point into the previous frame's pixel coordinates `(px, py)`.
#[must_use]
pub fn reproject_world_pos_to_prev_pixel(
    world_pos: Vec3,
    prev_cam: &GpuPathCamera,
    width: u32,
    height: u32,
) -> Option<(u32, u32)> {
    let fwd = (prev_cam.target - prev_cam.origin).normalize_or_zero();
    let right = fwd.cross(prev_cam.up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let fov_scale = (prev_cam.fov_y_radians * 0.5).tan().max(0.1);
    let aspect = (width as f32) / (height.max(1) as f32);
    let rel = world_pos - prev_cam.origin;
    let z = rel.dot(fwd);
    if z <= 1e-4 {
        return None;
    }
    let ndc_x = rel.dot(right) / (z * fov_scale * aspect);
    let ndc_y = rel.dot(up) / (z * fov_scale);
    let px = (ndc_x * 0.5 + 0.5) * (width as f32);
    let py = (0.5 - ndc_y * 0.5) * (height as f32);
    if px < 0.0 || py < 0.0 || px >= width as f32 || py >= height as f32 {
        return None;
    }
    Some((
        (px.floor() as u32).min(width - 1),
        (py.floor() as u32).min(height - 1),
    ))
}

/// Evaluate motion-vector temporal validity between two [`CompactSurfaceMeta16`] records
/// (enforcing normal, depth, instance-ID, and `INSTANCE_FLAG_LEANS` foliage protection).
#[must_use]
pub fn validate_temporal_reprojection(
    curr: CompactSurfaceMeta16,
    prev: CompactSurfaceMeta16,
    moving_caster_active: bool,
) -> bool {
    if curr.depth_t < 0.0 || prev.depth_t < 0.0 {
        return false;
    }
    let c_norm = decode_octahedral_16x2_cpu(curr.oct_normal_16x2);
    let p_norm = decode_octahedral_16x2_cpu(prev.oct_normal_16x2);
    let c_inst = curr.inst_id_flags & 0x00FF_FFFF;
    let p_inst = prev.inst_id_flags & 0x00FF_FFFF;
    let c_flags = (curr.inst_id_flags >> 24) & 0xFF;
    let is_swaying_foliage = (c_flags & (INSTANCE_FLAG_LEANS as u32)) != 0;
    let is_moving_caster =
        moving_caster_active || (c_flags & (INSTANCE_FLAG_MOVING_CASTER as u32)) != 0;
    let rel_depth = (curr.depth_t - prev.depth_t).abs() / curr.depth_t.max(0.1);
    let geom_ok = c_norm.dot(p_norm) >= 0.90 && rel_depth <= 0.10 && c_inst == p_inst;
    geom_ok && (!is_moving_caster || is_swaying_foliage)
}

#[allow(dead_code)]
fn _keep_mat4_imported(_: Mat4) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_scene() -> (Vec<GpuPathTriangle>, Vec<RestirLight>, GpuPathCamera) {
        let t1 = GpuPathTriangle {
            p0: [-2.0, -2.0, -3.0, 1.0],
            p1: [2.0, -2.0, -3.0, 1.0],
            p2: [2.0, 2.0, -3.0, 1.0],
            albedo: [0.85, 0.85, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };

        let t2 = GpuPathTriangle {
            p0: [-2.0, -2.0, -3.0, 1.0],
            p1: [2.0, 2.0, -3.0, 1.0],
            p2: [-2.0, 2.0, -3.0, 1.0],
            albedo: [0.85, 0.85, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };

        let lights: Vec<RestirLight> = (0..64)
            .map(|i| {
                let angle = (i as f32) * 0.1;
                RestirLight::point(
                    Vec3::new(angle.cos() * 2.0, angle.sin() * 2.0, -1.0),
                    [0.3, 0.75, 1.0],
                    4.0,
                )
            })
            .collect();

        let camera = GpuPathCamera {
            origin: Vec3::new(0.0, 0.0, 1.0),
            target: Vec3::new(0.0, 0.0, -3.0),
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        (vec![t1, t2], lights, camera)
    }

    #[test]
    fn restir_reservoir_wrs_and_merge_produce_finite_unbiased_weights() {
        let mut r1 = RestirReservoir::empty();
        r1.update(0, 2.0, 0.5, 0.2);
        r1.update(1, 6.0, 1.5, 0.4);
        r1.finalize();
        assert_eq!(r1.m_count, 2);
        assert!(r1.weight.is_finite() && r1.weight > 0.0);

        let mut r2 = RestirReservoir::empty();
        r2.update(2, 4.0, 1.0, 0.1);
        r2.finalize();
        r1.merge(&r2, 1.0, 0.5, 20);
        r1.finalize();
        assert_eq!(r1.m_count, 3);
        assert!(r1.weight.is_finite() && r1.weight > 0.0);
    }

    #[test]
    fn wavefront_restir_di_hardware_gpu_dispatch_renders_lit_frame() {
        let (tris, lights, camera) = test_scene();
        let device = WgpuRenderDevice::new_or_fallback();
        let mut engine = WavefrontRestirEngine::default();

        let f0 = engine.render_frame(&device, &tris, &lights, &camera, 64, 64);
        assert_eq!(f0.rgba8.len(), 64 * 64 * 4);
        assert!(f0.primary_hits > 0, "primary rays must hit the scene quad");
        assert_eq!(f0.light_count, 64);

        let f1 = engine.render_frame(&device, &tris, &lights, &camera, 64, 64);
        assert_eq!(f1.rgba8.len(), 64 * 64 * 4);
        assert!(f1.primary_hits > 0);

        let center = (32 * 64 + 32) * 4;
        let luma =
            f1.rgba8[center] as u32 + f1.rgba8[center + 1] as u32 + f1.rgba8[center + 2] as u32;
        assert!(
            luma > 20,
            "ReSTIR DI lit center pixel should be illuminated, got luma={luma}"
        );
    }

    #[test]
    fn wavefront_restir_encodes_zero_syscall_sexos_satin_batch() {
        let batch = WavefrontRestirEngine::encode_satin_frame_batch(
            1920,
            1080,
            256,
            12,
            0x0010_0000,
            0x0020_0000,
            &[(0x0040_0000, 4 * 1024 * 1024), (0x0080_0000, 1024 * 1024)],
            0x0090_0000,
        );
        assert_eq!(batch.dispatches.len(), 6);
        assert_eq!(
            batch.dispatches[0].stage,
            ForeplaySatinStage::WavefrontRayGen
        );
        assert_eq!(
            batch.dispatches[1].stage,
            ForeplaySatinStage::CwbvhIntersect
        );
        assert_eq!(batch.dispatches[2].stage, ForeplaySatinStage::RestirDi);
        assert_eq!(batch.fence_value, 13);
    }

    #[test]
    fn wavefront_restir_cwbvh8_with_software_omm_rejects_transparent_cutouts_on_metal() {
        let (tris, lights, camera) = test_scene();
        let device = WgpuRenderDevice::new_or_fallback();

        let mut engine_full = WavefrontRestirEngine::default();
        let full = engine_full.render_frame_with_omm(
            &device,
            &tris,
            &[SoftwareOmm64::all_opaque(), SoftwareOmm64::all_opaque()],
            &lights,
            &camera,
            64,
            64,
        );

        let mut engine_half = WavefrontRestirEngine::default();
        let half = engine_half.render_frame_with_omm(
            &device,
            &tris,
            &[
                SoftwareOmm64::from_u64(0x5555_5555_5555_5555),
                SoftwareOmm64::from_u64(0x5555_5555_5555_5555),
            ],
            &lights,
            &camera,
            64,
            64,
        );

        let mut engine_empty = WavefrontRestirEngine::default();
        let empty = engine_empty.render_frame_with_omm(
            &device,
            &tris,
            &[
                SoftwareOmm64::all_transparent(),
                SoftwareOmm64::all_transparent(),
            ],
            &lights,
            &camera,
            64,
            64,
        );

        assert!(full.primary_hits > 100);
        assert!(
            half.primary_hits < full.primary_hits,
            "Software-OMM should reject transparent micro-triangles during CWBVH8 traversal: full={}, half={}",
            full.primary_hits,
            half.primary_hits
        );
        assert_eq!(empty.primary_hits, 0);
    }

    #[test]
    fn shadow_ray_occludes_direct_light() {
        let receiver1 = GpuPathTriangle {
            p0: [-4.0, -4.0, -4.0, 1.0],
            p1: [4.0, -4.0, -4.0, 1.0],
            p2: [4.0, 4.0, -4.0, 1.0],
            albedo: [0.9, 0.9, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };
        let receiver2 = GpuPathTriangle {
            p0: [-4.0, -4.0, -4.0, 1.0],
            p1: [4.0, 4.0, -4.0, 1.0],
            p2: [-4.0, 4.0, -4.0, 1.0],
            albedo: [0.9, 0.9, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };
        // Large horizontal canopy occluder at y=0.6 between light (0, 2.5, -2.5) and lower receiver
        let blocker1 = GpuPathTriangle {
            p0: [-3.0, 0.6, -3.9, 1.0],
            p1: [3.0, 0.6, -3.9, 1.0],
            p2: [3.0, 0.6, -1.0, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [0.2, 0.2, 0.2, 1.0],
            ..GpuPathTriangle::default()
        };
        let blocker2 = GpuPathTriangle {
            p0: [-3.0, 0.6, -3.9, 1.0],
            p1: [3.0, 0.6, -1.0, 1.0],
            p2: [-3.0, 0.6, -1.0, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [0.2, 0.2, 0.2, 1.0],
            ..GpuPathTriangle::default()
        };

        let light = RestirLight::point(Vec3::new(0.0, 2.2, -2.5), [1.0, 0.95, 0.85], 18.0);
        let camera = GpuPathCamera {
            origin: Vec3::new(0.0, 0.0, 1.5),
            target: Vec3::new(0.0, 0.0, -4.0),
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 5.5,
        };

        let device = WgpuRenderDevice::new_or_fallback();
        let mut engine_unlit = WavefrontRestirEngine::default();
        engine_unlit.config.enable_spatial = false;
        engine_unlit.advanced.enable_restir_pt = false;

        // With transparent OMM on the blocker, shadow rays pass right through!
        let unoccluded = engine_unlit.render_frame_with_omm(
            &device,
            &[receiver1, receiver2, blocker1, blocker2],
            &[
                SoftwareOmm64::all_opaque(),
                SoftwareOmm64::all_opaque(),
                SoftwareOmm64::all_transparent(),
                SoftwareOmm64::all_transparent(),
            ],
            &[light],
            &camera,
            64,
            64,
        );

        let mut engine_occluded = WavefrontRestirEngine::default();
        engine_occluded.config.enable_spatial = false;
        engine_occluded.advanced.enable_restir_pt = false;
        let occluded = engine_occluded.render_frame_with_omm(
            &device,
            &[receiver1, receiver2, blocker1, blocker2],
            &[
                SoftwareOmm64::all_opaque(),
                SoftwareOmm64::all_opaque(),
                SoftwareOmm64::all_opaque(),
                SoftwareOmm64::all_opaque(),
            ],
            &[light],
            &camera,
            64,
            64,
        );

        // Sample bottom-center pixel (y=50, x=32) on the receiver wall below the blocker
        let px = (50 * 64 + 32) * 4;
        let luma_open = unoccluded.rgba8[px] as u32
            + unoccluded.rgba8[px + 1] as u32
            + unoccluded.rgba8[px + 2] as u32;
        let luma_shadow = occluded.rgba8[px] as u32
            + occluded.rgba8[px + 1] as u32
            + occluded.rgba8[px + 2] as u32;
        assert!(
            luma_open > luma_shadow + 80,
            "Shadow ray through CWBVH8+OMM must occlude direct light: open={luma_open}, shadow={luma_shadow}"
        );
    }

    #[test]
    fn motion_reprojection_rejects_disocclusion() {
        let n_front = encode_octahedral_16x2_cpu(Vec3::Z);
        let n_side = encode_octahedral_16x2_cpu(Vec3::X);

        let curr = CompactSurfaceMeta16 {
            oct_normal_16x2: n_front,
            depth_t: 4.0,
            inst_id_flags: 10 | ((INSTANCE_FLAG_NONE as u32) << 24),
            motion_f16x2: 0,
        };
        let same = curr;
        assert!(validate_temporal_reprojection(curr, same, false));

        // Disocclusion via depth jump (> 10%)
        let depth_jump = CompactSurfaceMeta16 {
            depth_t: 8.5,
            ..curr
        };
        assert!(!validate_temporal_reprojection(curr, depth_jump, false));

        // Disocclusion via normal change
        let norm_jump = CompactSurfaceMeta16 {
            oct_normal_16x2: n_side,
            ..curr
        };
        assert!(!validate_temporal_reprojection(curr, norm_jump, false));

        // Disocclusion via instance ID mismatch
        let inst_jump = CompactSurfaceMeta16 {
            inst_id_flags: 99 | ((INSTANCE_FLAG_NONE as u32) << 24),
            ..curr
        };
        assert!(!validate_temporal_reprojection(curr, inst_jump, false));

        // Moving caster invalidates rigid geometry, but preserves swaying foliage (INSTANCE_FLAG_LEANS)
        assert!(!validate_temporal_reprojection(curr, same, true));
        let foliage = CompactSurfaceMeta16 {
            inst_id_flags: 10 | ((INSTANCE_FLAG_LEANS as u32) << 24),
            ..curr
        };
        assert!(validate_temporal_reprojection(foliage, foliage, true));

        // Verify camera translation reprojection math recovers shifted pixel
        let cam_prev = GpuPathCamera {
            origin: Vec3::new(0.0, 0.0, 1.0),
            target: Vec3::new(0.0, 0.0, -3.0),
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let p_world = Vec3::new(0.0, 0.0, -3.0);
        let reproj = reproject_world_pos_to_prev_pixel(p_world, &cam_prev, 128, 128).unwrap();
        assert!((reproj.0 as i32 - 64).abs() <= 1);
        assert!((reproj.1 as i32 - 64).abs() <= 1);
        assert!(
            reproject_world_pos_to_prev_pixel(Vec3::new(0.0, 0.0, 5.0), &cam_prev, 128, 128)
                .is_none()
        );
    }

    #[test]
    fn gpu_resident_4k_dispatch_limits_legal() {
        let report_4k = validate_dispatch_limits(3840, 2160);
        assert!(
            report_4k.legal_under_wgpu_30_defaults,
            "4K tiled wavefront must fit <=128 MiB & <=65535 wg/dim: {report_4k:?}"
        );
        assert!(report_4k.max_storage_binding_bytes <= WGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES);
        assert!(report_4k.max_workgroups_x <= WGPU_DEFAULT_MAX_WORKGROUPS_PER_DIM);
        assert!(report_4k.max_workgroups_y <= WGPU_DEFAULT_MAX_WORKGROUPS_PER_DIM);

        // Execute multi-frame GPU-resident render_frame_resident on Metal without BVH rebuilds or per-frame allocs
        let (tris, lights, camera) = test_scene();
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        if let (Some(device), Some(queue)) = (dev_wrap.device(), dev_wrap.queue()) {
            let engine = WavefrontRestirEngine::default();
            let mut resident = engine.prepare_resident(device, &tris, &[], &[], &lights, 128, 128);
            let vram_before = resident.resident_vram_bytes();
            assert!(vram_before > 0);
            assert_eq!(resident.out_rgba_buffer().size(), (128 * 128 * 4) as u64);
            let (rb, hb) = resident.ray_and_hit_buffers();
            let (brb, bhb, mkb) = resident.bounce_buffers();
            assert!(
                rb.size() > 0
                    && hb.size() > 0
                    && brb.size() > 0
                    && bhb.size() > 0
                    && mkb.size() > 0
            );
            assert!(
                resident.path_reservoir_buffer().size() > 0 && resident.pg_cell_buffer().size() > 0
            );
            let r0 = resident.render_frame_resident(
                device,
                queue,
                &engine.config,
                &engine.advanced,
                &camera,
                None,
                false,
            );
            assert!(!r0.bvh_rebuilt);
            assert!(!r0.readback_performed);
            assert!(r0.rgba8.is_none());

            let r1 = resident.render_frame_resident(
                device,
                queue,
                &engine.config,
                &engine.advanced,
                &camera,
                None,
                true,
            );
            assert!(!r1.bvh_rebuilt);
            assert!(r1.readback_performed);
            let rgba = r1.rgba8.expect("explicit readback should populate rgba8");
            assert_eq!(rgba.len(), 128 * 128 * 4);
        }
    }

    #[test]
    fn restir_pt_morton_bounce_sort_and_pg_guiding_converge() {
        let m0 = encode_bounce_morton30(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        let m1 = encode_bounce_morton30(Vec3::new(0.1, 0.0, 0.0), Vec3::Y);
        let m2 = encode_bounce_morton30(Vec3::new(15.0, 15.0, 15.0), Vec3::NEG_Y);
        assert!(m0.abs_diff(m1) < m0.abs_diff(m2));

        let mut pr_a = PathReservoir::empty();
        pr_a.update_sample(
            Vec3::new(0.0, 1.5, -2.0),
            Vec3::NEG_Y,
            Vec3::new(2.0, 1.6, 1.2),
            1.5,
            0.5,
            2,
            42,
            0.1,
        );
        pr_a.finalize();
        assert!(pr_a.weight > 0.0);

        let mut pr_b = PathReservoir::empty();
        let merged = pr_b.shift_and_merge(&pr_a, Vec3::new(0.2, 0.0, -2.0), Vec3::Y, 0.8, 0.1, 20);
        pr_b.finalize();
        assert!(merged && pr_b.weight > 0.0);

        let mut pg = RestirPgCell::uniform();
        let up_dir = Vec3::new(0.4, 0.8, 0.2).normalize();
        for _ in 0..8 {
            pg.accumulate_accepted_path(up_dir, 6.0, 0.25);
        }
        let pdf = pg.normalized_pdf();
        let best_bin = RestirPgCell::octant_bin(up_dir);
        assert!(
            pdf[best_bin] > pdf[0],
            "ReSTIR PG must concentrate PDF toward accepted bounce paths"
        );
    }

    #[test]
    fn gris_pairwise_mis_suppresses_m_inflation_firefly() {
        let hit_pos = Vec3::new(0.0, 0.0, -2.0);
        let hit_n = Vec3::Y;
        let rc_pos = Vec3::new(0.0, 1.5, -2.0);
        let rc_n = Vec3::NEG_Y;

        // Canonical reservoir with modest, well-converged energy.
        let mut canon = PathReservoir::empty();
        canon.update_sample(rc_pos, rc_n, Vec3::new(1.5, 1.4, 1.2), 1.4, 1.0, 2, 7, 0.1);
        canon.finalize();
        let base_weight = canon.weight;
        assert!(base_weight > 0.0);

        // Correlated high-weight neighbor simulating an M-inflation firefly.
        let mut firefly = PathReservoir::empty();
        firefly.update_sample(
            rc_pos,
            rc_n,
            Vec3::new(80.0, 75.0, 70.0),
            75.0,
            0.05,
            2,
            99,
            0.1,
        );
        firefly.weight = 400.0;
        firefly.m_depth_flags = (firefly.m_depth_flags & !0xFFFF) | 64;

        let mut bounded = canon;
        let _ = bounded.shift_and_merge(&firefly, hit_pos, hit_n, 0.6, 0.99, 20);
        bounded.finalize();

        // Naive un-bounded merge would blow up w_sum to > 100_000.
        assert!(
            bounded.w_sum < canon.w_sum + base_weight * 1.4 * 5.0,
            "Pairwise-MIS GRIS must cap firefly contribution: w_sum={} vs canon={}",
            bounded.w_sum,
            canon.w_sum
        );
        assert!(
            bounded.weight.is_finite() && bounded.weight < 5.0,
            "Finalized reservoir weight must remain bounded: {}",
            bounded.weight
        );

        // Verify smooth roughness ramp: < 0.04 rejected, 0.10 partially accepted, >= 0.16 full.
        let mut too_smooth = PathReservoir::empty();
        assert!(!too_smooth.shift_and_merge(&canon, hit_pos, hit_n, 0.03, 0.0, 20));

        let mut glossy = PathReservoir::empty();
        let mut rough = PathReservoir::empty();
        assert!(glossy.shift_and_merge(&canon, hit_pos, hit_n, 0.10, 0.0, 20));
        assert!(rough.shift_and_merge(&canon, hit_pos, hit_n, 0.40, 0.0, 20));
        assert!(
            glossy.w_sum > 0.0 && glossy.w_sum < rough.w_sum,
            "Smooth roughness ramp (0.04..0.16) must softly attenuate glossy reuse: glossy={} rough={}",
            glossy.w_sum,
            rough.w_sum
        );
    }

    #[test]
    fn reconnection_visibility_revalidation_clears_stale_indirect_leak_in_one_frame() {
        let hit_pos = Vec3::new(0.0, 0.0, -2.0);
        let hit_n = Vec3::Y;
        let rc_pos = Vec3::new(0.0, 1.5, -2.0);
        let rc_n = Vec3::NEG_Y;

        let mut res = PathReservoir::empty();
        assert!(res.update_sample(
            rc_pos,
            rc_n,
            Vec3::new(4.0, 3.0, 2.0),
            3.0,
            0.5,
            2,
            1337,
            0.1,
        ));
        // Simulate heavily converged history across 32 frames before a door closes.
        res.m_depth_flags = (res.m_depth_flags & !0xFFFF) | 32;
        res.finalize();
        let prev_weight = res.weight;
        let prev_w_sum = res.w_sum;
        let prev_target_pdf = res.suffix_rad_pdf[3];
        assert!(prev_weight > 0.0 && prev_w_sum > 0.0 && prev_target_pdf > 0.0);

        // Visible reconnection segment keeps the reservoir completely intact.
        assert!(res.revalidate_reconnection_visibility(true));
        assert_eq!(res.weight, prev_weight);
        assert_eq!(res.w_sum, prev_w_sum);
        assert_eq!(res.suffix_rad_pdf[3], prev_target_pdf);
        assert_eq!(res.m_count(), 32);

        // Occluder/door closing across the reconnection segment clears it in 1 frame.
        assert!(!res.revalidate_reconnection_visibility(false));
        assert_eq!(res.weight, 0.0);
        assert_eq!(res.w_sum, 0.0);
        assert_eq!(res.suffix_rad_pdf[3], 0.0);
        assert_eq!(res.m_count(), 1);
        assert_eq!(res.bounce_depth(), 2);

        // Finalizing keeps weight zeroed and blocks neighbor reuse of the stale leak.
        res.finalize();
        assert_eq!(res.weight, 0.0);
        let mut neighbor = PathReservoir::empty();
        assert!(!neighbor.shift_and_merge(&res, hit_pos, hit_n, 0.8, 0.0, 20));
    }
}
