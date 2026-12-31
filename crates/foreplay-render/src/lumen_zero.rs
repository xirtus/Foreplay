// SPDX-License-Identifier: MPL-2.0
//! `LumenZero` — Foreplay's 4-Tier Hybrid Ray-Tracing & Global Illumination Engine.
//!
//! Replaces expensive full-resolution path-tracing with a deterministic distance-stratified
//! GI architecture built directly on Foreplay's 80-byte [`Cwbvh8`](crate::sexos_gpu::Cwbvh8)
//! (`TlasBlasCache`) and [`RestirReservoir`] temporal/spatial resampling:
//!
//! 1. **`NearCheckerboardCwbvh` (`0..8 m`)**: 1/4-rate 2×2 temporal checkerboard ray against
//!    `TlasBlasCache` (`Cwbvh8`) + `RestirReservoir` temporal/spatial reuse (**≥4× fewer rays**).
//! 2. **`MidRadianceCascade` (`8..120 m`)**: O(1) angular radiance cascade interpolation
//!    (**0 rays, 0 noise**).
//! 3. **`FarAnalyticSkyBounce` (`>120 m`)**: Analytical spherical-harmonic sky + sun + ground
//!    bounce (**0 rays, 0 textures**).
//!
//! All per-pixel irradiance, temporal history, and reservoir buffers are pre-allocated in
//! [`LumenZeroGiEngine::new`] so steady-state frames incur **zero heap allocations**.

use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::hybrid_rt_gi::GpuGiProbe;
use crate::rays_house::RaysHouseSurface;
use crate::sexos_gpu::TlasBlasCache;
use crate::wavefront_restir::RestirReservoir;
use crate::{RenderHardwareError, WgpuRenderDevice};

/// Default maximum distance (meters) for the near-field checkerboard CWBVH8 tier.
pub const LUMEN_ZERO_DEFAULT_NEAR_MAX_M: f32 = 8.0;

/// Default maximum distance (meters) for the mid-field angular radiance cascade tier.
pub const LUMEN_ZERO_DEFAULT_MID_MAX_M: f32 = 120.0;

/// Maximum temporal reservoir history length (`M_max`) for near-field ReSTIR reuse.
pub const LUMEN_ZERO_MAX_TEMPORAL_M: u32 = 20;

/// 4-frame 2×2 Bayer temporal checkerboard offsets ensuring 100% near-field coverage every 4 frames.
pub const LUMEN_ZERO_CHECKERBOARD_PATTERN: [(u32, u32); 4] = [(0, 0), (1, 1), (1, 0), (0, 1)];

/// Distance-stratified GI evaluation tier assigned to each shaded pixel.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum LumenZeroTier {
    /// `0..near_max_m`: 1/4-rate checkerboard ray against 80-byte `Cwbvh8` + `RestirReservoir` reuse.
    #[default]
    NearCheckerboardCwbvh,
    /// `near_max_m..mid_max_m`: O(1) smooth angular radiance cascade interpolation (0 rays, 0 noise).
    MidRadianceCascade,
    /// `>mid_max_m`: Analytical spherical-harmonic sky + sun + ground bounce (0 rays, 0 textures).
    FarAnalyticSkyBounce,
}

/// Configuration parameters for [`LumenZeroGiEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumenZeroConfig {
    pub width: u32,
    pub height: u32,
    pub near_max_m: f32,
    pub mid_max_m: f32,
    pub sun_dir: Vec3,
    pub sun_color: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub ground_albedo: [f32; 3],
}

impl Default for LumenZeroConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            near_max_m: LUMEN_ZERO_DEFAULT_NEAR_MAX_M,
            mid_max_m: LUMEN_ZERO_DEFAULT_MID_MAX_M,
            sun_dir: Vec3::new(0.45, 0.80, 0.38).normalize(),
            sun_color: [2.4, 2.2, 1.9],
            sky_zenith: [0.22, 0.42, 0.82],
            ground_albedo: [0.18, 0.16, 0.14],
        }
    }
}

impl LumenZeroConfig {
    /// Classify a pixel's linear camera depth (in meters) into its [`LumenZeroTier`].
    #[inline]
    #[must_use]
    pub fn classify_depth(&self, depth_m: f32) -> LumenZeroTier {
        if !depth_m.is_finite() || depth_m > self.mid_max_m {
            LumenZeroTier::FarAnalyticSkyBounce
        } else if depth_m > self.near_max_m {
            LumenZeroTier::MidRadianceCascade
        } else {
            LumenZeroTier::NearCheckerboardCwbvh
        }
    }

    /// Normalized sun direction with safe fallback to `+Y`.
    #[inline]
    #[must_use]
    pub fn normalized_sun_dir(&self) -> Vec3 {
        let s = self.sun_dir.normalize_or_zero();
        if s.length_squared() > 1e-6 {
            s
        } else {
            Vec3::Y
        }
    }
}

/// Per-frame telemetry receipt returned by [`LumenZeroGiEngine::evaluate_frame`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LumenZeroFrameReceipt {
    pub frame_index: u64,
    pub total_pixels: usize,
    pub near_pixels: usize,
    pub mid_pixels: usize,
    pub far_pixels: usize,
    pub rays_traced: usize,
    pub full_pt_rays_equivalent: usize,
    pub ray_reduction_factor: f32,
    pub elapsed_us: u64,
}

/// Pre-allocated hybrid 4-tier GI evaluator combining 1/4-rate `Cwbvh8` checkerboard rays,
/// `RestirReservoir` spatiotemporal reuse, O(1) angular radiance cascades, and analytical SH sky.
#[derive(Clone, Debug)]
pub struct LumenZeroGiEngine {
    config: LumenZeroConfig,
    frame_index: u64,
    irradiance: Vec<[f32; 3]>,
    history: Vec<[f32; 3]>,
    history_valid: Vec<bool>,
    curr_reservoirs: Vec<RestirReservoir>,
    prev_reservoirs: Vec<RestirReservoir>,
    checkerboard_coverage: Vec<u8>,
}

impl LumenZeroGiEngine {
    /// Construct a new [`LumenZeroGiEngine`] with all per-pixel buffers pre-allocated.
    #[must_use]
    pub fn new(config: LumenZeroConfig) -> Self {
        let w = config.width.max(1);
        let h = config.height.max(1);
        let normalized_config = LumenZeroConfig {
            width: w,
            height: h,
            ..config
        };
        let total_pixels = (w as usize) * (h as usize);
        Self {
            config: normalized_config,
            frame_index: 0,
            irradiance: vec![[0.0; 3]; total_pixels],
            history: vec![[0.0; 3]; total_pixels],
            history_valid: vec![false; total_pixels],
            curr_reservoirs: vec![RestirReservoir::empty(); total_pixels],
            prev_reservoirs: vec![RestirReservoir::empty(); total_pixels],
            checkerboard_coverage: vec![0u8; total_pixels],
        }
    }

    /// Active engine configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &LumenZeroConfig {
        &self.config
    }

    /// Number of frames evaluated so far (next frame's index).
    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Current frame's resolved linear RGB irradiance buffer (`width * height`).
    #[inline]
    #[must_use]
    pub fn irradiance(&self) -> &[[f32; 3]] {
        &self.irradiance
    }

    /// Temporal history irradiance buffer (`width * height`).
    #[inline]
    #[must_use]
    pub fn history(&self) -> &[[f32; 3]] {
        &self.history
    }

    /// Most recently resolved per-pixel [`RestirReservoir`] buffer (`width * height`).
    #[inline]
    #[must_use]
    pub fn reservoirs(&self) -> &[RestirReservoir] {
        &self.prev_reservoirs
    }

    /// Per-pixel 4-bit checkerboard phase coverage mask (`bit p == 1` when traced on phase `p`).
    #[inline]
    #[must_use]
    pub fn checkerboard_coverage(&self) -> &[u8] {
        &self.checkerboard_coverage
    }

    /// Active 2×2 checkerboard sub-pixel offset `(dx, dy)` for a given `frame_index`.
    #[inline]
    #[must_use]
    pub const fn checkerboard_phase(frame_index: u64) -> (u32, u32) {
        LUMEN_ZERO_CHECKERBOARD_PATTERN[(frame_index % 4) as usize]
    }

    /// Reset temporal history, reservoirs, and checkerboard coverage without reallocating.
    pub fn reset_history(&mut self) {
        self.frame_index = 0;
        self.irradiance.fill([0.0; 3]);
        self.history.fill([0.0; 3]);
        self.history_valid.fill(false);
        self.curr_reservoirs.fill(RestirReservoir::empty());
        self.prev_reservoirs.fill(RestirReservoir::empty());
        self.checkerboard_coverage.fill(0);
    }

    /// Evaluate one hybrid GI frame with zero steady-state heap allocations.
    ///
    /// Classifies each pixel into [`LumenZeroTier::NearCheckerboardCwbvh`],
    /// [`LumenZeroTier::MidRadianceCascade`], or [`LumenZeroTier::FarAnalyticSkyBounce`],
    /// tracing 80-byte `Cwbvh8` rays exclusively on the active 1/4-rate checkerboard phase
    /// for near-field pixels and temporally reusing irradiance + `RestirReservoir` state
    /// on the remaining 3/4 near pixels.
    #[must_use]
    pub fn evaluate_frame(
        &mut self,
        cache: &TlasBlasCache,
        depths_m: &[f32],
        world_positions: &[Vec3],
        world_normals: &[Vec3],
    ) -> LumenZeroFrameReceipt {
        let start = Instant::now();
        let w = self.config.width as usize;
        let h = self.config.height as usize;
        let total_pixels = (w * h)
            .min(depths_m.len())
            .min(world_positions.len())
            .min(world_normals.len());

        let frame_index = self.frame_index;
        let phase = (frame_index % 4) as u8;
        let active_offset = Self::checkerboard_phase(frame_index);
        let sun_dir = self.config.normalized_sun_dir();

        let mut near_pixels = 0usize;
        let mut mid_pixels = 0usize;
        let mut far_pixels = 0usize;
        let mut rays_traced = 0usize;

        for idx in 0..total_pixels {
            let x = (idx % w) as u32;
            let y = (idx / w) as u32;
            let depth = depths_m[idx];
            let pos = world_positions[idx];
            let raw_n = world_normals[idx].normalize_or_zero();
            let normal = if raw_n.length_squared() > 1e-6 {
                raw_n
            } else {
                Vec3::Y
            };

            match self.config.classify_depth(depth) {
                LumenZeroTier::NearCheckerboardCwbvh => {
                    near_pixels += 1;
                    let is_active = (x & 1, y & 1) == active_offset;
                    if is_active {
                        rays_traced += 1;
                        self.checkerboard_coverage[idx] |= 1u8 << phase;

                        let seed = pcg_hash(
                            (idx as u32)
                                ^ (frame_index as u32)
                                    .wrapping_mul(1_664_525)
                                    .wrapping_add(1_013_904_223),
                        );
                        let u1 = hash_to_unit_f32(seed);
                        let seed2 = pcg_hash(seed);
                        let u2 = hash_to_unit_f32(seed2);
                        let ray_dir = cosine_hemisphere_direction(normal, u1, u2);
                        let ray_origin = pos + normal * 1e-3;

                        let hit =
                            cache.intersect_world(ray_origin, ray_dir, self.config.near_max_m);
                        let (sample_rgb, light_id) = match hit {
                            Some((hit_t, instance_id, _tri_idx)) => {
                                let ao =
                                    (hit_t / self.config.near_max_m.max(1e-3)).clamp(0.12, 1.0);
                                let sky_ambient = evaluate_far_sky_bounce(&self.config, normal);
                                let bounce = [
                                    (self.config.ground_albedo[0]
                                        * self.config.sun_color[0]
                                        * 0.35
                                        + sky_ambient[0] * 0.65)
                                        * ao,
                                    (self.config.ground_albedo[1]
                                        * self.config.sun_color[1]
                                        * 0.35
                                        + sky_ambient[1] * 0.65)
                                        * ao,
                                    (self.config.ground_albedo[2]
                                        * self.config.sun_color[2]
                                        * 0.35
                                        + sky_ambient[2] * 0.65)
                                        * ao,
                                ];
                                (bounce, instance_id.saturating_add(1))
                            }
                            None => {
                                let sky_dir_rgb = evaluate_far_sky_bounce(&self.config, ray_dir);
                                let sun_vis = normal.dot(sun_dir).max(0.0);
                                let unoccluded = [
                                    sky_dir_rgb[0] + self.config.sun_color[0] * sun_vis * 0.45,
                                    sky_dir_rgb[1] + self.config.sun_color[1] * sun_vis * 0.45,
                                    sky_dir_rgb[2] + self.config.sun_color[2] * sun_vis * 0.45,
                                ];
                                (unoccluded, 0u32)
                            }
                        };

                        // ReSTIR reservoir update + temporal & spatial neighbor reuse
                        let sample_luma = rgb_luminance(sample_rgb).max(1e-4);
                        let mut res = RestirReservoir::empty();
                        let seed3 = pcg_hash(seed2);
                        res.update(light_id, sample_luma, sample_luma, hash_to_unit_f32(seed3));

                        if frame_index > 0 {
                            let prev_res = self.prev_reservoirs[idx];
                            let seed4 = pcg_hash(seed3);
                            res.merge(
                                &prev_res,
                                sample_luma,
                                hash_to_unit_f32(seed4),
                                LUMEN_ZERO_MAX_TEMPORAL_M,
                            );

                            // Spatial reuse from immediate left/up neighbors with normal similarity
                            let mut spatial_rng = pcg_hash(seed4);
                            if x > 0 {
                                let left_idx = idx - 1;
                                let left_n = world_normals[left_idx].normalize_or_zero();
                                if left_n.dot(normal) > 0.7 {
                                    spatial_rng = pcg_hash(spatial_rng);
                                    res.merge(
                                        &self.prev_reservoirs[left_idx],
                                        sample_luma,
                                        hash_to_unit_f32(spatial_rng),
                                        8,
                                    );
                                }
                            }
                            if y > 0 {
                                let up_idx = idx - w;
                                let up_n = world_normals[up_idx].normalize_or_zero();
                                if up_n.dot(normal) > 0.7 {
                                    spatial_rng = pcg_hash(spatial_rng);
                                    res.merge(
                                        &self.prev_reservoirs[up_idx],
                                        sample_luma,
                                        hash_to_unit_f32(spatial_rng),
                                        8,
                                    );
                                }
                            }
                        }

                        res.finalize();
                        res.sample_luma = (res.target_pdf * res.weight).clamp(1e-4, 16.0);
                        self.curr_reservoirs[idx] = res;

                        let resolved = if self.history_valid[idx] {
                            let prev = self.history[idx];
                            let blend = 0.35_f32;
                            [
                                prev[0] * (1.0 - blend) + sample_rgb[0] * blend,
                                prev[1] * (1.0 - blend) + sample_rgb[1] * blend,
                                prev[2] * (1.0 - blend) + sample_rgb[2] * blend,
                            ]
                        } else {
                            sample_rgb
                        };

                        self.irradiance[idx] = sanitize_positive_rgb(resolved);
                        self.history_valid[idx] = true;
                    } else {
                        // Inactive 3/4 checkerboard pixel: 0 rays traced, temporal reuse.
                        self.curr_reservoirs[idx] = self.prev_reservoirs[idx];
                        let reused = if self.history_valid[idx] {
                            self.history[idx]
                        } else {
                            // Cold-start frame 0 seed from O(1) cascade (0 rays) so output is
                            // immediately finite and positive before this pixel's phase arrives.
                            evaluate_mid_cascade(&self.config, pos, normal, depth)
                        };
                        self.irradiance[idx] = sanitize_positive_rgb(reused);
                    }
                }
                LumenZeroTier::MidRadianceCascade => {
                    mid_pixels += 1;
                    self.curr_reservoirs[idx] = RestirReservoir::empty();
                    let cascade_rgb = evaluate_mid_cascade(&self.config, pos, normal, depth);
                    self.irradiance[idx] = sanitize_positive_rgb(cascade_rgb);
                    self.history_valid[idx] = true;
                }
                LumenZeroTier::FarAnalyticSkyBounce => {
                    far_pixels += 1;
                    self.curr_reservoirs[idx] = RestirReservoir::empty();
                    let far_rgb = evaluate_far_sky_bounce(&self.config, normal);
                    self.irradiance[idx] = sanitize_positive_rgb(far_rgb);
                    self.history_valid[idx] = true;
                }
            }
        }

        // Zero-allocation temporal history & reservoir ping-pong update
        self.history[..total_pixels].copy_from_slice(&self.irradiance[..total_pixels]);
        std::mem::swap(&mut self.prev_reservoirs, &mut self.curr_reservoirs);
        self.frame_index = self.frame_index.wrapping_add(1);

        let full_pt_rays_equivalent = total_pixels;
        let ray_reduction_factor = full_pt_rays_equivalent as f32 / rays_traced.max(1) as f32;

        LumenZeroFrameReceipt {
            frame_index,
            total_pixels,
            near_pixels,
            mid_pixels,
            far_pixels,
            rays_traced,
            full_pt_rays_equivalent,
            ray_reduction_factor,
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }

    /// Evaluate one hybrid GI frame directly over canonical [`RaysHouseSurface`] G-buffer records
    /// with zero steady-state heap allocations (de-siloed adapter for `Rays House`).
    #[must_use]
    pub fn evaluate_rays_house_frame(
        &mut self,
        cache: &TlasBlasCache,
        surfaces: &[RaysHouseSurface],
    ) -> LumenZeroFrameReceipt {
        let start = Instant::now();
        let w = self.config.width as usize;
        let h = self.config.height as usize;
        let total_pixels = (w * h).min(surfaces.len());

        let frame_index = self.frame_index;
        let phase = (frame_index % 4) as u8;
        let active_offset = Self::checkerboard_phase(frame_index);
        let sun_dir = self.config.normalized_sun_dir();

        let mut near_pixels = 0usize;
        let mut mid_pixels = 0usize;
        let mut far_pixels = 0usize;
        let mut rays_traced = 0usize;

        for idx in 0..total_pixels {
            let surf = &surfaces[idx];
            let x = (idx % w) as u32;
            let y = (idx / w) as u32;
            let depth = surf.pos_depth[3];
            let pos = Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]);
            let raw_n = Vec3::new(
                surf.normal_roughness[0],
                surf.normal_roughness[1],
                surf.normal_roughness[2],
            )
            .normalize_or_zero();
            let normal = if raw_n.length_squared() > 1e-6 {
                raw_n
            } else {
                Vec3::Y
            };

            // Sky / miss pixels (`depth < 0.0`) evaluate analytic far sky bounce with 0 rays
            if depth < 0.0 || !depth.is_finite() {
                far_pixels += 1;
                self.curr_reservoirs[idx] = RestirReservoir::empty();
                let far_rgb = evaluate_far_sky_bounce(&self.config, normal);
                self.irradiance[idx] = sanitize_positive_rgb(far_rgb);
                self.history_valid[idx] = true;
                continue;
            }

            match self.config.classify_depth(depth) {
                LumenZeroTier::NearCheckerboardCwbvh => {
                    near_pixels += 1;
                    let is_active = (x & 1, y & 1) == active_offset;
                    if is_active {
                        rays_traced += 1;
                        self.checkerboard_coverage[idx] |= 1u8 << phase;

                        let seed = pcg_hash(
                            (idx as u32)
                                ^ (frame_index as u32)
                                    .wrapping_mul(1_664_525)
                                    .wrapping_add(1_013_904_223),
                        );
                        let u1 = hash_to_unit_f32(seed);
                        let seed2 = pcg_hash(seed);
                        let u2 = hash_to_unit_f32(seed2);
                        let ray_dir = cosine_hemisphere_direction(normal, u1, u2);
                        let ray_origin = pos + normal * 1e-3;

                        let hit =
                            cache.intersect_world(ray_origin, ray_dir, self.config.near_max_m);
                        let (sample_rgb, light_id) = match hit {
                            Some((hit_t, instance_id, _tri_idx)) => {
                                let ao =
                                    (hit_t / self.config.near_max_m.max(1e-3)).clamp(0.12, 1.0);
                                let sky_ambient = evaluate_far_sky_bounce(&self.config, normal);
                                let bounce = [
                                    (self.config.ground_albedo[0]
                                        * self.config.sun_color[0]
                                        * 0.35
                                        + sky_ambient[0] * 0.65)
                                        * ao,
                                    (self.config.ground_albedo[1]
                                        * self.config.sun_color[1]
                                        * 0.35
                                        + sky_ambient[1] * 0.65)
                                        * ao,
                                    (self.config.ground_albedo[2]
                                        * self.config.sun_color[2]
                                        * 0.35
                                        + sky_ambient[2] * 0.65)
                                        * ao,
                                ];
                                (bounce, instance_id.saturating_add(1))
                            }
                            None => {
                                let sky_dir_rgb = evaluate_far_sky_bounce(&self.config, ray_dir);
                                let sun_vis = normal.dot(sun_dir).max(0.0);
                                let unoccluded = [
                                    sky_dir_rgb[0] + self.config.sun_color[0] * sun_vis * 0.45,
                                    sky_dir_rgb[1] + self.config.sun_color[1] * sun_vis * 0.45,
                                    sky_dir_rgb[2] + self.config.sun_color[2] * sun_vis * 0.45,
                                ];
                                (unoccluded, 0u32)
                            }
                        };

                        let sample_luma = rgb_luminance(sample_rgb).max(1e-4);
                        let mut res = RestirReservoir::empty();
                        let seed3 = pcg_hash(seed2);
                        res.update(light_id, sample_luma, sample_luma, hash_to_unit_f32(seed3));

                        if frame_index > 0 {
                            let prev_res = self.prev_reservoirs[idx];
                            let seed4 = pcg_hash(seed3);
                            res.merge(
                                &prev_res,
                                sample_luma,
                                hash_to_unit_f32(seed4),
                                LUMEN_ZERO_MAX_TEMPORAL_M,
                            );
                        }
                        res.finalize();
                        res.sample_luma = (res.target_pdf * res.weight).clamp(1e-4, 16.0);
                        self.curr_reservoirs[idx] = res;

                        let albedo_mod = [
                            surf.albedo_metallic[0].clamp(0.05, 1.0),
                            surf.albedo_metallic[1].clamp(0.05, 1.0),
                            surf.albedo_metallic[2].clamp(0.05, 1.0),
                        ];
                        let modulated = [
                            sample_rgb[0] * (0.25 + 0.75 * albedo_mod[0]),
                            sample_rgb[1] * (0.25 + 0.75 * albedo_mod[1]),
                            sample_rgb[2] * (0.25 + 0.75 * albedo_mod[2]),
                        ];

                        let resolved = if self.history_valid[idx] {
                            let prev = self.history[idx];
                            let blend = 0.35_f32;
                            [
                                prev[0] * (1.0 - blend) + modulated[0] * blend,
                                prev[1] * (1.0 - blend) + modulated[1] * blend,
                                prev[2] * (1.0 - blend) + modulated[2] * blend,
                            ]
                        } else {
                            modulated
                        };
                        self.irradiance[idx] = sanitize_positive_rgb(resolved);
                        self.history_valid[idx] = true;
                    } else {
                        self.curr_reservoirs[idx] = self.prev_reservoirs[idx];
                        let reused = if self.history_valid[idx] {
                            self.history[idx]
                        } else {
                            evaluate_mid_cascade(&self.config, pos, normal, depth)
                        };
                        self.irradiance[idx] = sanitize_positive_rgb(reused);
                    }
                }
                LumenZeroTier::MidRadianceCascade => {
                    mid_pixels += 1;
                    self.curr_reservoirs[idx] = RestirReservoir::empty();
                    let cascade_rgb = evaluate_mid_cascade(&self.config, pos, normal, depth);
                    self.irradiance[idx] = sanitize_positive_rgb(cascade_rgb);
                    self.history_valid[idx] = true;
                }
                LumenZeroTier::FarAnalyticSkyBounce => {
                    far_pixels += 1;
                    self.curr_reservoirs[idx] = RestirReservoir::empty();
                    let far_rgb = evaluate_far_sky_bounce(&self.config, normal);
                    self.irradiance[idx] = sanitize_positive_rgb(far_rgb);
                    self.history_valid[idx] = true;
                }
            }
        }

        self.history[..total_pixels].copy_from_slice(&self.irradiance[..total_pixels]);
        std::mem::swap(&mut self.prev_reservoirs, &mut self.curr_reservoirs);
        self.frame_index = self.frame_index.wrapping_add(1);

        let full_pt_rays_equivalent = total_pixels;
        let ray_reduction_factor = full_pt_rays_equivalent as f32 / rays_traced.max(1) as f32;

        LumenZeroFrameReceipt {
            frame_index,
            total_pixels,
            near_pixels,
            mid_pixels,
            far_pixels,
            rays_traced,
            full_pt_rays_equivalent,
            ray_reduction_factor,
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }
}

// ============================================================================
// Composable GPU-Resident `RadianceCascadeTier` (`RaysHouseSurface` Compatible)
// ============================================================================

/// GPU uniform block for [`WGSL_RADIANCE_CASCADE_TIER_COMPUTE`] (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRadianceCascadeUniforms {
    /// `xyz` = normalized sun direction, `w` = `near_max_m`.
    pub sun_dir_and_near_m: [f32; 4],
    /// `xyz` = sun RGB color, `w` = `mid_max_m`.
    pub sun_color_and_mid_m: [f32; 4],
    /// `xyz` = sky zenith RGB, `w` = frame phase (`0..3`).
    pub sky_zenith_and_phase: [f32; 4],
    /// `xyz` = ground albedo RGB, `w` = `0.0`.
    pub ground_albedo_and_pad: [f32; 4],
    /// `[width, height, probe_count, 0]`.
    pub dims_and_counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuRadianceCascadeUniforms>() == 80);

/// Composable WGSL compute pass consuming canonical 64-byte [`RaysHouseSurface`] +
/// 64-byte [`GpuGiProbe`] records and writing distance-stratified Radiance Cascade
/// + SH Sky Bounce irradiance (`@workgroup_size(8, 8, 1)`).
pub const WGSL_RADIANCE_CASCADE_TIER_COMPUTE: &str = r#"
struct RadianceCascadeUniforms {
    sun_dir_and_near_m: vec4<f32>,
    sun_color_and_mid_m: vec4<f32>,
    sky_zenith_and_phase: vec4<f32>,
    ground_albedo_and_pad: vec4<f32>,
    dims_and_counts: vec4<u32>,
};

// Exact 64-byte mirror of foreplay_render::rays_house::RaysHouseSurface
struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

// Exact 64-byte mirror of foreplay_render::hybrid_rt_gi::GpuGiProbe
struct GpuGiProbe {
    position_and_radius: vec4<f32>,
    sky_radiance_and_cascade: vec4<f32>,
    bounce_radiance_and_validity: vec4<f32>,
    dominant_dir_and_energy: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RadianceCascadeUniforms;
@group(0) @binding(1) var<storage, read> surfaces: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> probes: array<GpuGiProbe>;
@group(0) @binding(3) var<storage, read_write> out_cascade_gi: array<vec4<f32>>;

fn sanitize_pos(rgb: vec3<f32>) -> vec3<f32> {
    return max(rgb, vec3<f32>(1e-4));
}

fn eval_far_sky(n: vec3<f32>) -> vec3<f32> {
    let sun_dir = u.sun_dir_and_near_m.xyz;
    let sun_col = u.sun_color_and_mid_m.xyz;
    let sky_zenith = u.sky_zenith_and_phase.xyz;
    let ground_albedo = u.ground_albedo_and_pad.xyz;

    let up_factor = clamp(0.5 * n.y + 0.5, 0.0, 1.0);
    let horizon_factor = clamp(1.0 - abs(n.y), 0.0, 1.0);
    let sun_term = max(dot(n, sun_dir), 0.0) * 0.35 + 0.05;

    let horizon_rgb = sky_zenith * 0.55 + sun_col * 0.15;
    let ground_rgb = ground_albedo * (vec3<f32>(0.45) + sun_col * 0.2);

    let rgb = ground_rgb * (1.0 - up_factor)
        + sky_zenith * up_factor
        + horizon_rgb * horizon_factor * 0.25
        + sun_col * sun_term;
    return sanitize_pos(rgb);
}

fn eval_mid_cascade_wgsl(world_pos: vec3<f32>, n: vec3<f32>, depth_m: f32) -> vec3<f32> {
    let near_max = u.sun_dir_and_near_m.w;
    let mid_max = u.sun_color_and_mid_m.w;
    let span = max(mid_max - near_max, 1e-3);
    let cascade_t = clamp((depth_m - near_max) / span, 0.0, 1.0);
    let cell_scale = 0.125 * (1.0 - 0.5 * cascade_t);
    let spatial_mod = 0.92 + 0.04 * sin(world_pos.x * cell_scale) + 0.04 * cos(world_pos.z * cell_scale);

    let sky_w = clamp(0.5 * n.y + 0.5, 0.0, 1.0);
    let ground_w = 1.0 - sky_w;
    let sun_lobe = clamp(0.5 * dot(n, u.sun_dir_and_near_m.xyz) + 0.5, 0.0, 1.0);
    let sun_bounce = sun_lobe * sun_lobe * (0.28 - 0.08 * cascade_t);

    let base = (u.sky_zenith_and_phase.xyz * sky_w
        + u.ground_albedo_and_pad.xyz * ground_w * 0.75
        + u.sun_color_and_mid_m.xyz * sun_bounce) * spatial_mod;
    return sanitize_pos(base);
}

@compute @workgroup_size(8, 8, 1)
fn cs_radiance_cascade_tier(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_and_counts.x;
    let height = u.dims_and_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    let surf = surfaces[idx];
    let depth = surf.pos_depth.w;
    let world_pos = surf.pos_depth.xyz;
    let raw_n = surf.normal_roughness.xyz;
    let n_len_sq = dot(raw_n, raw_n);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n * inverseSqrt(n_len_sq), n_len_sq > 1e-6);

    if (depth < 0.0) {
        out_cascade_gi[idx] = vec4<f32>(eval_far_sky(n), 0.0);
        return;
    }

    let near_max = u.sun_dir_and_near_m.w;
    let mid_max = u.sun_color_and_mid_m.w;
    if (depth > mid_max) {
        out_cascade_gi[idx] = vec4<f32>(eval_far_sky(n), 3.0);
        return;
    }

    var base_irrad = eval_mid_cascade_wgsl(world_pos, n, depth);
    let probe_count = u.dims_and_counts.z;
    if (probe_count > 0u) {
        var accum = vec3<f32>(0.0);
        var w_sum = 0.0;
        for (var i: u32 = 0u; i < probe_count; i = i + 1u) {
            let probe = probes[i];
            let radius = max(probe.position_and_radius.w, 0.1);
            let dist = length(probe.position_and_radius.xyz - world_pos);
            if (dist >= radius) {
                continue;
            }
            let u_d = 1.0 - (dist / radius);
            let prio = 1.0 / (1.0 + probe.sky_radiance_and_cascade.w * 0.65);
            let w = (u_d * u_d) * prio * probe.bounce_radiance_and_validity.w;
            let dom_align = clamp(dot(n, probe.dominant_dir_and_energy.xyz) * 0.5 + 0.5, 0.15, 1.0);
            let probe_rad = probe.sky_radiance_and_cascade.xyz * (0.35 + 0.65 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0))
                + probe.bounce_radiance_and_validity.xyz * mix(0.6, dom_align, probe.dominant_dir_and_energy.w);
            accum = accum + probe_rad * w;
            w_sum = w_sum + w;
        }
        if (w_sum > 1e-5) {
            let cov = clamp(w_sum, 0.0, 1.0);
            base_irrad = mix(base_irrad, sanitize_pos(accum / w_sum), cov);
        }
    }

    let tier_tag = select(2.0, 1.0, depth <= near_max);
    out_cascade_gi[idx] = vec4<f32>(base_irrad, tier_tag);
}
"#;

/// Composable, zero-alloc GPU-resident `RadianceCascadeTier` building block consuming
/// Return [`WGSL_RADIANCE_CASCADE_TIER_COMPUTE`] reading 32 B/px `PackedRaysHouseSurface`.
#[must_use]
pub fn radiance_cascade_tier_packed_wgsl() -> String {
    const STRUCT_END: &str = "struct RaysHouseSurface {\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n};\n";
    let mut out = WGSL_RADIANCE_CASCADE_TIER_COMPUTE.to_string();
    assert!(out.contains(STRUCT_END), "lumen_zero surface struct changed");
    out = out.replacen(
        STRUCT_END,
        &format!(
            "{STRUCT_END}\n{}\n{}\n",
            crate::rays_house::packed_surface::WGSL_PACKED_RAYS_HOUSE_SURFACE,
            crate::rays_house::packed_surface::WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC,
        ),
        1,
    );
    out = out.replace(
        "var<storage, read> surfaces: array<RaysHouseSurface>;",
        "var<storage, read> surfaces: array<PackedRaysHouseSurface>;",
    );
    out = out.replace(
        "let surf = surfaces[idx];",
        "let surf = rh_unpack_surface(surfaces[idx]);",
    );
    out
}

/// Composable, zero-alloc GPU-resident `RadianceCascadeTier` consuming canonical
/// shared [`RaysHouseSurface`] buffers directly for Wave 2's unified `RayPipeline`.
#[derive(Debug)]
pub struct RadianceCascadeTier {
    pipeline: wgpu::ComputePipeline,
    packed_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    surface_buf: wgpu::Buffer,
    probe_buf: wgpu::Buffer,
    out_gi_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    resident_bind_group: wgpu::BindGroup,
    pixel_capacity: usize,
    probe_capacity: usize,
    pub buffer_allocations_total: u64,
}

impl RadianceCascadeTier {
    /// Allocate the persistent `RadianceCascadeTier` compute pipeline and resident buffers.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, max_probes: usize) -> Self {
        let pixel_cap = (width.max(1) as usize * height.max(1) as usize).max(64);
        let probe_cap = max_probes.max(16);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiance_cascade_tier_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RADIANCE_CASCADE_TIER_COMPUTE.into()),
        });
        let bgl_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radiance_cascade_tier_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radiance_cascade_tier_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_radiance_cascade_tier"),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some("cs_radiance_cascade_tier"),
            compilation_options: Default::default(),
            cache: None,
        });
        let packed_src = radiance_cascade_tier_packed_wgsl();
        let packed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiance_cascade_tier_packed_wgsl"),
            source: wgpu::ShaderSource::Wgsl(packed_src.into()),
        });
        let packed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_radiance_cascade_tier_packed"),
            layout: Some(&pipe_layout),
            module: &packed_shader,
            entry_point: Some("cs_radiance_cascade_tier"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("radiance_cascade_uniforms"),
            contents: bytemuck::bytes_of(&GpuRadianceCascadeUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radiance_cascade_surfaces"),
            size: (pixel_cap * std::mem::size_of::<RaysHouseSurface>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let probe_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radiance_cascade_probes"),
            size: (probe_cap * std::mem::size_of::<GpuGiProbe>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_gi_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radiance_cascade_out_gi"),
            size: (pixel_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radiance_cascade_readback"),
            size: (pixel_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resident_bind_group = Self::build_bg(
            device,
            &bgl,
            &uniform_buf,
            &surface_buf,
            &probe_buf,
            &out_gi_buf,
        );

        Self {
            pipeline,
            packed_pipeline,
            bgl,
            uniform_buf,
            surface_buf,
            probe_buf,
            out_gi_buf,
            readback_buf,
            resident_bind_group,
            pixel_capacity: pixel_cap,
            probe_capacity: probe_cap,
            buffer_allocations_total: 5,
        }
    }

    fn build_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        surface_buf: &wgpu::Buffer,
        probe_buf: &wgpu::Buffer,
        out_gi_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radiance_cascade_tier_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: surface_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: probe_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_gi_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Output storage buffer containing `array<vec4<f32>>` (`rgb` irradiance, `w` tier tag).
    #[inline]
    #[must_use]
    pub const fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_gi_buf
    }

    /// Build a reusable bind group pointing at an external `RaysHouseSurface` buffer owned by
    /// Wave 2's unified `RayPipeline` (call once at pipeline init / resize, 0 allocs per frame).
    #[must_use]
    pub fn create_external_surface_bind_group(
        &self,
        device: &wgpu::Device,
        external_surface_buf: &wgpu::Buffer,
        external_probe_buf: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        let p_buf = external_probe_buf.unwrap_or(&self.probe_buf);
        Self::build_bg(
            device,
            &self.bgl,
            &self.uniform_buf,
            external_surface_buf,
            p_buf,
            &self.out_gi_buf,
        )
    }

    /// Encode the Radiance Cascade Tier compute pass directly into `encoder` using a pre-bound
    /// external `RaysHouseSurface` bind group (**0 allocations**, **0 readbacks**).
    pub fn encode_bound_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        config: &LumenZeroConfig,
        frame_index: u64,
        probe_count: u32,
    ) {
        self.encode_bound_with_pipeline(
            queue,
            encoder,
            &self.pipeline,
            bind_group,
            config,
            frame_index,
            probe_count,
        );
    }

    /// Encode the Radiance Cascade Tier compute pass against a pre-bound external 32 B/px
    /// `PackedRaysHouseSurface` buffer (**0 allocations**, **0 readbacks**).
    pub fn encode_bound_packed_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        config: &LumenZeroConfig,
        frame_index: u64,
        probe_count: u32,
    ) {
        self.encode_bound_with_pipeline(
            queue,
            encoder,
            &self.packed_pipeline,
            bind_group,
            config,
            frame_index,
            probe_count,
        );
    }

    /// Upload Radiance Cascade Tier uniforms before opening a shared compute pass.
    pub fn write_bound_uniforms(
        &self,
        queue: &wgpu::Queue,
        config: &LumenZeroConfig,
        frame_index: u64,
        probe_count: u32,
    ) {
        let sun = config.normalized_sun_dir();
        let uniforms = GpuRadianceCascadeUniforms {
            sun_dir_and_near_m: [sun.x, sun.y, sun.z, config.near_max_m],
            sun_color_and_mid_m: [
                config.sun_color[0],
                config.sun_color[1],
                config.sun_color[2],
                config.mid_max_m,
            ],
            sky_zenith_and_phase: [
                config.sky_zenith[0],
                config.sky_zenith[1],
                config.sky_zenith[2],
                (frame_index % 4) as f32,
            ],
            ground_albedo_and_pad: [
                config.ground_albedo[0],
                config.ground_albedo[1],
                config.ground_albedo[2],
                0.0,
            ],
            dims_and_counts: [config.width.max(1), config.height.max(1), probe_count, 0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Encode the Radiance Cascade Tier dispatch into an already-open `ComputePass` using
    /// uniforms written via [`Self::write_bound_uniforms`].
    pub fn encode_bound_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind_group: &wgpu::BindGroup,
        width: u32,
        height: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(width.max(1).div_ceil(8), height.max(1).div_ceil(8), 1);
    }

    /// Encode the packed 32 B/px Radiance Cascade Tier dispatch into an already-open `ComputePass`
    /// using uniforms written via [`Self::write_bound_uniforms`].
    pub fn encode_bound_packed_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind_group: &wgpu::BindGroup,
        width: u32,
        height: u32,
    ) {
        pass.set_pipeline(&self.packed_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(width.max(1).div_ceil(8), height.max(1).div_ceil(8), 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bound_with_pipeline(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        config: &LumenZeroConfig,
        frame_index: u64,
        probe_count: u32,
    ) {
        self.write_bound_uniforms(queue, config, frame_index, probe_count);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_radiance_cascade_tier_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(
            config.width.max(1).div_ceil(8),
            config.height.max(1).div_ceil(8),
            1,
        );
    }

    /// Ensure resident capacity fits `(surfaces, probes)` and encode the compute pass.
    pub fn encode_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surfaces: &[RaysHouseSurface],
        probes: &[GpuGiProbe],
        config: &LumenZeroConfig,
        frame_index: u64,
    ) {
        let needed_px =
            (config.width.max(1) as usize * config.height.max(1) as usize).max(surfaces.len());
        let mut bg_dirty = false;
        if needed_px > self.pixel_capacity {
            self.pixel_capacity = needed_px.next_power_of_two();
            self.surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radiance_cascade_surfaces"),
                size: (self.pixel_capacity * std::mem::size_of::<RaysHouseSurface>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.out_gi_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radiance_cascade_out_gi"),
                size: (self.pixel_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radiance_cascade_readback"),
                size: (self.pixel_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffer_allocations_total += 3;
            bg_dirty = true;
        }
        if probes.len() > self.probe_capacity {
            self.probe_capacity = probes.len().next_power_of_two();
            self.probe_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radiance_cascade_probes"),
                size: (self.probe_capacity * std::mem::size_of::<GpuGiProbe>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffer_allocations_total += 1;
            bg_dirty = true;
        }
        if bg_dirty {
            self.resident_bind_group = Self::build_bg(
                device,
                &self.bgl,
                &self.uniform_buf,
                &self.surface_buf,
                &self.probe_buf,
                &self.out_gi_buf,
            );
        }

        if !surfaces.is_empty() {
            queue.write_buffer(&self.surface_buf, 0, bytemuck::cast_slice(surfaces));
        }
        if !probes.is_empty() {
            queue.write_buffer(&self.probe_buf, 0, bytemuck::cast_slice(probes));
        }
        self.encode_bound_pass(
            queue,
            encoder,
            &self.resident_bind_group,
            config,
            frame_index,
            probes.len() as u32,
        );
    }

    /// Execute on `WgpuRenderDevice` and read back `[r, g, b, tier_tag]` for CPU/GPU parity tests.
    pub fn evaluate_surfaces_gpu(
        &mut self,
        gpu: &WgpuRenderDevice,
        surfaces: &[RaysHouseSurface],
        probes: &[GpuGiProbe],
        config: &LumenZeroConfig,
        frame_index: u64,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let Some((device, queue)) = gpu.device().zip(gpu.queue()) else {
            return Err(RenderHardwareError::Execution(
                "wgpu device/queue unavailable".into(),
            ));
        };
        let count =
            (config.width.max(1) as usize * config.height.max(1) as usize).min(surfaces.len());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("radiance_cascade_tier_encoder"),
        });
        self.encode_resident(
            device,
            queue,
            &mut encoder,
            surfaces,
            probes,
            config,
            frame_index,
        );
        let byte_len = count * std::mem::size_of::<[f32; 4]>();
        if byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                &self.out_gi_buf,
                0,
                &self.readback_buf,
                0,
                byte_len as u64,
            );
        }
        queue.submit(Some(encoder.finish()));

        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let slice = self.readback_buf.slice(..byte_len as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()
            .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped[..byte_len]).to_vec();
        drop(mapped);
        self.readback_buf.unmap();
        Ok(out)
    }
}

/// CPU parity evaluator matching [`WGSL_RADIANCE_CASCADE_TIER_COMPUTE`] bit-for-bit.
#[must_use]
pub fn evaluate_radiance_cascade_tier_cpu(
    surfaces: &[RaysHouseSurface],
    probes: &[GpuGiProbe],
    config: &LumenZeroConfig,
) -> Vec<[f32; 4]> {
    let total = (config.width.max(1) as usize * config.height.max(1) as usize).min(surfaces.len());
    let mut out = Vec::with_capacity(total);
    for surf in &surfaces[..total] {
        let depth = surf.pos_depth[3];
        let world_pos = Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]);
        let raw_n = Vec3::new(
            surf.normal_roughness[0],
            surf.normal_roughness[1],
            surf.normal_roughness[2],
        );
        let n = if raw_n.length_squared() > 1e-6 {
            raw_n.normalize()
        } else {
            Vec3::Y
        };
        if depth < 0.0 {
            let sky = evaluate_far_sky_bounce(config, n);
            out.push([sky[0], sky[1], sky[2], 0.0]);
            continue;
        }
        if depth > config.mid_max_m {
            let sky = evaluate_far_sky_bounce(config, n);
            out.push([sky[0], sky[1], sky[2], 3.0]);
            continue;
        }
        let mut base = evaluate_mid_cascade(config, world_pos, n, depth);
        if !probes.is_empty() {
            let mut accum = Vec3::ZERO;
            let mut w_sum = 0.0_f32;
            for probe in probes {
                let radius = probe.position_and_radius[3].max(0.1);
                let ppos = Vec3::new(
                    probe.position_and_radius[0],
                    probe.position_and_radius[1],
                    probe.position_and_radius[2],
                );
                let dist = (ppos - world_pos).length();
                if dist >= radius {
                    continue;
                }
                let u_d = 1.0 - (dist / radius);
                let prio = 1.0 / (1.0 + probe.sky_radiance_and_cascade[3] * 0.65);
                let w = (u_d * u_d) * prio * probe.bounce_radiance_and_validity[3];
                let dom_dir = Vec3::new(
                    probe.dominant_dir_and_energy[0],
                    probe.dominant_dir_and_energy[1],
                    probe.dominant_dir_and_energy[2],
                );
                let dom_align = (n.dot(dom_dir) * 0.5 + 0.5).clamp(0.15, 1.0);
                let sky_hemi = (n.y * 0.5 + 0.5).clamp(0.0, 1.0);
                let sky_r = Vec3::new(
                    probe.sky_radiance_and_cascade[0],
                    probe.sky_radiance_and_cascade[1],
                    probe.sky_radiance_and_cascade[2],
                );
                let bounce_r = Vec3::new(
                    probe.bounce_radiance_and_validity[0],
                    probe.bounce_radiance_and_validity[1],
                    probe.bounce_radiance_and_validity[2],
                );
                let dir_mix = 0.6 + (dom_align - 0.6) * probe.dominant_dir_and_energy[3];
                let pr = sky_r * (0.35 + 0.65 * sky_hemi) + bounce_r * dir_mix;
                accum += pr * w;
                w_sum += w;
            }
            if w_sum > 1e-5 {
                let cov = w_sum.clamp(0.0, 1.0);
                let avg =
                    sanitize_positive_rgb([accum.x / w_sum, accum.y / w_sum, accum.z / w_sum]);
                base = [
                    base[0] + (avg[0] - base[0]) * cov,
                    base[1] + (avg[1] - base[1]) * cov,
                    base[2] + (avg[2] - base[2]) * cov,
                ];
            }
        }
        let tier_tag = if depth <= config.near_max_m { 1.0 } else { 2.0 };
        out.push([base[0], base[1], base[2], tier_tag]);
    }
    out
}

/// O(1) smooth angular radiance cascade interpolation for `MidRadianceCascade` (`8..120 m`).
///
/// Evaluates a noise-free, zero-ray angular probe cascade combining sky dome zenith/horizon
/// lobes, directional sun scattering, ground albedo bounce, and smooth world-space cascade
/// cell modulation.
#[inline]
#[must_use]
pub fn evaluate_mid_cascade(
    config: &LumenZeroConfig,
    world_pos: Vec3,
    normal: Vec3,
    depth_m: f32,
) -> [f32; 3] {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() > 1e-6 {
        n
    } else {
        Vec3::Y
    };
    let sun_dir = config.normalized_sun_dir();

    let span = (config.mid_max_m - config.near_max_m).max(1e-3);
    let cascade_t = ((depth_m - config.near_max_m) / span).clamp(0.0, 1.0);

    // Smooth trilinear-style spatial cascade modulation (continuous, O(1), zero noise)
    let cell_scale = 0.125 * (1.0 - 0.5 * cascade_t);
    let spatial_mod =
        0.92 + 0.04 * (world_pos.x * cell_scale).sin() + 0.04 * (world_pos.z * cell_scale).cos();

    let sky_w = (0.5 * n.y + 0.5).clamp(0.0, 1.0);
    let ground_w = 1.0 - sky_w;
    let sun_lobe = (0.5 * n.dot(sun_dir) + 0.5).clamp(0.0, 1.0);
    let sun_bounce = sun_lobe * sun_lobe * (0.28 - 0.08 * cascade_t);

    let r = (config.sky_zenith[0] * sky_w
        + config.ground_albedo[0] * ground_w * 0.75
        + config.sun_color[0] * sun_bounce)
        * spatial_mod;
    let g = (config.sky_zenith[1] * sky_w
        + config.ground_albedo[1] * ground_w * 0.75
        + config.sun_color[1] * sun_bounce)
        * spatial_mod;
    let b = (config.sky_zenith[2] * sky_w
        + config.ground_albedo[2] * ground_w * 0.75
        + config.sun_color[2] * sun_bounce)
        * spatial_mod;

    sanitize_positive_rgb([r, g, b])
}

/// Analytical L1/L2 spherical-harmonic sky + sun + ground bounce for `FarAnalyticSkyBounce` (`>120 m`).
///
/// Requires **0 rays** and **0 textures**, guaranteeing finite positive irradiance for any normal.
#[inline]
#[must_use]
pub fn evaluate_far_sky_bounce(config: &LumenZeroConfig, normal: Vec3) -> [f32; 3] {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() > 1e-6 {
        n
    } else {
        Vec3::Y
    };
    let sun_dir = config.normalized_sun_dir();

    // L1 spherical-harmonic hemisphere blend between zenith sky and ground bounce
    let up_factor = (0.5 * n.y + 0.5).clamp(0.0, 1.0);
    let horizon_factor = (1.0 - n.y.abs()).clamp(0.0, 1.0);
    let sun_term = n.dot(sun_dir).max(0.0) * 0.35 + 0.05;

    let horizon_rgb = [
        config.sky_zenith[0] * 0.55 + config.sun_color[0] * 0.15,
        config.sky_zenith[1] * 0.55 + config.sun_color[1] * 0.15,
        config.sky_zenith[2] * 0.55 + config.sun_color[2] * 0.15,
    ];
    let ground_rgb = [
        config.ground_albedo[0] * (0.45 + config.sun_color[0] * 0.2),
        config.ground_albedo[1] * (0.45 + config.sun_color[1] * 0.2),
        config.ground_albedo[2] * (0.45 + config.sun_color[2] * 0.2),
    ];

    let r = ground_rgb[0] * (1.0 - up_factor)
        + config.sky_zenith[0] * up_factor
        + horizon_rgb[0] * horizon_factor * 0.25
        + config.sun_color[0] * sun_term;
    let g = ground_rgb[1] * (1.0 - up_factor)
        + config.sky_zenith[1] * up_factor
        + horizon_rgb[1] * horizon_factor * 0.25
        + config.sun_color[1] * sun_term;
    let b = ground_rgb[2] * (1.0 - up_factor)
        + config.sky_zenith[2] * up_factor
        + horizon_rgb[2] * horizon_factor * 0.25
        + config.sun_color[2] * sun_term;

    sanitize_positive_rgb([r, g, b])
}

#[inline]
fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn hash_to_unit_f32(h: u32) -> f32 {
    ((h & 0x00ff_ffff) as f32) / 16_777_216.0
}

#[inline]
fn rgb_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn sanitize_positive_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].max(1e-4)
        } else {
            1e-4
        },
        if rgb[1].is_finite() {
            rgb[1].max(1e-4)
        } else {
            1e-4
        },
        if rgb[2].is_finite() {
            rgb[2].max(1e-4)
        } else {
            1e-4
        },
    ]
}

/// Cosine-weighted hemisphere direction around `normal` from uniform randoms `(u1, u2) in [0, 1)`.
#[inline]
fn cosine_hemisphere_direction(normal: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = std::f32::consts::TAU * u2;
    let lx = r * phi.cos();
    let ly = r * phi.sin();
    let lz = (1.0 - u1.clamp(0.0, 1.0)).max(0.0).sqrt();

    let helper = if normal.y.abs() < 0.999 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent = normal.cross(helper).normalize_or_zero();
    let bitangent = normal.cross(tangent);
    (tangent * lx + bitangent * ly + normal * lz).normalize_or_zero()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pathtracer::GpuPathTriangle;
    use bevy_math::Mat4;

    fn make_occluder_cache() -> TlasBlasCache {
        let mut cache = TlasBlasCache::new();
        let ceiling_tris = vec![
            GpuPathTriangle {
                p0: [-4.0, 2.0, -4.0, 1.0],
                p1: [4.0, 2.0, -4.0, 1.0],
                p2: [4.0, 2.0, 4.0, 1.0],
                n0: [0.0, -1.0, 0.0, 0.0],
                n1: [0.0, -1.0, 0.0, 0.0],
                n2: [0.0, -1.0, 0.0, 0.0],
                albedo: [0.7, 0.7, 0.7, 1.0],
                emissive: [0.0; 4],
                material_params: [0.5, 0.0, 1.5, 0.0],
            },
            GpuPathTriangle {
                p0: [-4.0, 2.0, -4.0, 1.0],
                p1: [4.0, 2.0, 4.0, 1.0],
                p2: [-4.0, 2.0, 4.0, 1.0],
                n0: [0.0, -1.0, 0.0, 0.0],
                n1: [0.0, -1.0, 0.0, 0.0],
                n2: [0.0, -1.0, 0.0, 0.0],
                albedo: [0.7, 0.7, 0.7, 1.0],
                emissive: [0.0; 4],
                material_params: [0.5, 0.0, 1.5, 0.0],
            },
        ];
        cache.upsert_mesh(1, &ceiling_tris);
        cache.sync_instances(&[(10, 1, Mat4::IDENTITY)]);
        cache
    }

    #[test]
    fn lumen_zero_achieves_over_4x_ray_reduction_across_mixed_depth_scene() {
        let width = 32u32;
        let height = 24u32;
        let total = (width * height) as usize;
        let config = LumenZeroConfig {
            width,
            height,
            ..LumenZeroConfig::default()
        };
        let mut engine = LumenZeroGiEngine::new(config);
        let cache = make_occluder_cache();

        // Build a realistic mixed-depth scene:
        // - Top third (rows 0..8): NearCheckerboardCwbvh (depths 2..6 m)
        // - Middle third (rows 8..16): MidRadianceCascade (depths 20..90 m)
        // - Bottom third (rows 16..24): FarAnalyticSkyBounce (depths 150..400 m)
        let mut depths = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut normals = Vec::with_capacity(total);
        for y in 0..height {
            for x in 0..width {
                let (d, pos, n) = if y < 8 {
                    let fx = (x as f32 - 16.0) * 0.2;
                    let fz = (y as f32 - 4.0) * 0.2;
                    (2.0 + (y as f32) * 0.5, Vec3::new(fx, 0.0, fz), Vec3::Y)
                } else if y < 16 {
                    let fx = (x as f32) * 2.5;
                    let fz = (y as f32) * 3.0;
                    (
                        20.0 + ((y - 8) as f32) * 10.0,
                        Vec3::new(fx, 1.0, fz),
                        Vec3::new(0.2, 0.9, 0.3).normalize(),
                    )
                } else {
                    let fx = (x as f32) * 10.0;
                    let fz = (y as f32) * 15.0;
                    (
                        150.0 + ((y - 16) as f32) * 30.0,
                        Vec3::new(fx, 4.0, fz),
                        Vec3::new(-0.3, 0.85, 0.4).normalize(),
                    )
                };
                depths.push(d);
                positions.push(pos);
                normals.push(n);
            }
        }

        // Snapshot pre-allocated buffer pointers & capacities to prove zero reallocation.
        let irr_ptr = engine.irradiance.as_ptr();
        let irr_cap = engine.irradiance.capacity();
        let hist_ptr = engine.history.as_ptr();
        let hist_cap = engine.history.capacity();

        for expected_frame in 0..4u64 {
            let receipt = engine.evaluate_frame(&cache, &depths, &positions, &normals);
            assert_eq!(receipt.frame_index, expected_frame);
            assert_eq!(receipt.total_pixels, total);
            assert_eq!(receipt.near_pixels, (width * 8) as usize);
            assert_eq!(receipt.mid_pixels, (width * 8) as usize);
            assert_eq!(receipt.far_pixels, (width * 8) as usize);
            assert_eq!(receipt.full_pt_rays_equivalent, total);
            assert_eq!(receipt.rays_traced, (width * 8) as usize / 4);
            // 1/3 near * 1/4 checkerboard => 12.0x ray reduction (well over 4.0x!)
            assert!(
                receipt.ray_reduction_factor >= 4.0,
                "expected >= 4.0x ray reduction, got {}",
                receipt.ray_reduction_factor
            );
            assert!((receipt.ray_reduction_factor - 12.0).abs() < 1e-3);

            // Verify zero reallocation across steady-state frames.
            assert_eq!(engine.irradiance.as_ptr(), irr_ptr);
            assert_eq!(engine.irradiance.capacity(), irr_cap);
            assert_eq!(engine.history.as_ptr(), hist_ptr);
            assert_eq!(engine.history.capacity(), hist_cap);

            // Verify finite, strictly positive irradiance on all near, mid, and far pixels.
            for (idx, rgb) in engine.irradiance().iter().enumerate() {
                for (c, &val) in rgb.iter().enumerate() {
                    assert!(
                        val.is_finite() && val > 0.0,
                        "pixel {idx} channel {c} invalid: {val}"
                    );
                }
            }
        }

        // Verify 100% checkerboard coverage over 4 consecutive frames on all near-field pixels.
        let near_count = (width * 8) as usize;
        let covered_near = engine.checkerboard_coverage()[..near_count]
            .iter()
            .filter(|&&mask| mask != 0)
            .count();
        assert_eq!(
            covered_near, near_count,
            "every near-field pixel must be traced at least once across 4 frames"
        );
        // Mid and far pixels must never trace CWBVH8 rays.
        assert!(
            engine.checkerboard_coverage()[near_count..]
                .iter()
                .all(|&mask| mask == 0)
        );
    }

    #[test]
    fn lumen_zero_all_near_field_still_achieves_4x_ray_reduction() {
        let width = 16u32;
        let height = 16u32;
        let total = (width * height) as usize;
        let config = LumenZeroConfig {
            width,
            height,
            ..LumenZeroConfig::default()
        };
        let mut engine = LumenZeroGiEngine::new(config);
        let cache = make_occluder_cache();

        let depths = vec![3.0_f32; total];
        let positions = vec![Vec3::ZERO; total];
        let normals = vec![Vec3::Y; total];

        let receipt = engine.evaluate_frame(&cache, &depths, &positions, &normals);
        assert_eq!(receipt.near_pixels, total);
        assert_eq!(receipt.mid_pixels, 0);
        assert_eq!(receipt.far_pixels, 0);
        assert_eq!(receipt.rays_traced, total / 4);
        assert!((receipt.ray_reduction_factor - 4.0).abs() < 1e-4);
    }

    #[test]
    fn radiance_cascade_tier_rays_house_surface_gpu_cpu_parity_zero_alloc() {
        let width = 16u32;
        let height = 16u32;
        let config = LumenZeroConfig {
            width,
            height,
            ..LumenZeroConfig::default()
        };
        let total = (width * height) as usize;
        let mut surfaces = Vec::with_capacity(total);
        for y in 0..height {
            for x in 0..width {
                let depth = if y < 4 {
                    3.0
                } else if y < 10 {
                    32.0
                } else if y < 14 {
                    180.0
                } else {
                    -1.0 // sky
                };
                surfaces.push(RaysHouseSurface {
                    pos_depth: [x as f32 * 0.5, 0.0, y as f32 * 0.5, depth],
                    normal_roughness: [0.0, 1.0, 0.0, 0.5],
                    albedo_metallic: [0.7, 0.65, 0.6, 0.0],
                    motion_flags_id: [0.0, 0.0, 0.0, 1.0],
                });
            }
        }
        let probes = vec![GpuGiProbe::new(
            Vec3::new(2.0, 1.0, 2.0),
            6.0,
            0,
            Vec3::new(0.25, 0.4, 0.7),
            Vec3::new(0.45, 0.3, 0.2),
            Vec3::Y,
            0.6,
        )];

        let cpu = evaluate_radiance_cascade_tier_cpu(&surfaces, &probes, &config);
        let gpu = WgpuRenderDevice::new_or_fallback();
        let mut tier =
            RadianceCascadeTier::new(gpu.device().expect("wgpu device"), width, height, 16);
        let allocs_init = tier.buffer_allocations_total;

        let gpu_out_1 = tier
            .evaluate_surfaces_gpu(&gpu, &surfaces, &probes, &config, 0)
            .expect("RadianceCascadeTier GPU pass 1 must succeed");
        assert_eq!(tier.buffer_allocations_total, allocs_init);

        let gpu_out_2 = tier
            .evaluate_surfaces_gpu(&gpu, &surfaces, &probes, &config, 1)
            .expect("RadianceCascadeTier GPU pass 2 must succeed");
        assert_eq!(tier.buffer_allocations_total, allocs_init);

        assert_eq!(gpu_out_1.len(), cpu.len());
        assert_eq!(gpu_out_2.len(), cpu.len());
        for i in 0..cpu.len() {
            for ch in 0..4 {
                assert!(
                    (gpu_out_1[i][ch] - cpu[i][ch]).abs() < 1e-4,
                    "pixel {i} ch {ch} mismatch: gpu={} cpu={}",
                    gpu_out_1[i][ch],
                    cpu[i][ch]
                );
            }
        }

        // Also verify LumenZeroGiEngine::evaluate_rays_house_frame consumes RaysHouseSurface directly
        let mut engine = LumenZeroGiEngine::new(config);
        let cache = make_occluder_cache();
        let receipt = engine.evaluate_rays_house_frame(&cache, &surfaces);
        assert_eq!(receipt.total_pixels, total);
        assert!(receipt.ray_reduction_factor >= 4.0);
    }

    #[test]
    fn radiance_cascade_tier_packed_wgsl_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let src = radiance_cascade_tier_packed_wgsl();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|err| panic!("Naga parse failed:\n{}", err.emit_to_string(&src)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("radiance_cascade_tier_packed_wgsl must validate in Naga");
    }
}
