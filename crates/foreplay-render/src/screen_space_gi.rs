// SPDX-License-Identifier: MPL-2.0
//! Unified Hi-Z Depth Pyramid, Visibility-Bitmask GTAO+SSIL & Cone-Traced Hi-Z SSR (`MPL-2.0`).
//!
//! `Mirrors screen_space_ao.glsl / screen_space_indirect_lighting.glsl / screen_space_reflection.glsl`
//! (`servers/rendering/renderer_rd/effects/ss_effects.cpp`), improving on Godot's multi-pass
//! design in three GPU-first ways:
//! 1. **Single Dual-Extrema Hi-Z Pyramid (`HiZDepthPyramid` + [`HIZ_PYRAMID_WGSL`]):**
//!    Downsamples `[0, 1]` NDC depth into `[min_z, max_z]` mip levels in one pass so both
//!    conservative occlusion (`max_z`) and Hi-Z reflection raymarching (`min_z`) share one pyramid.
//! 2. **Unified Visibility-Bitmask GTAO + SSIL ([`VISIBILITY_BITMASK_GI_WGSL`]):**
//!    Replaces separate SSAO and SSIL passes with a 32-bit cosine-weighted horizon bitmask
//!    per slice (`new_bits = sector_mask & ~bitmask`). Each directional sector contributes
//!    ambient occlusion and indirect bounce radiance at most once, guaranteeing strict energy
//!    conservation (`AO in [0, 1]`, bounded bounce irradiance) and eliminating thin-occluder
//!    over-darkening.
//! 3. **Hi-Z Raymarched SSR with Roughness Cone Tracing & Temporal Variance Clamp ([`HIZ_SSR_WGSL`]):**
//!    Traverses the `min_z` Hi-Z hierarchy, integrates a roughness-widened specular cone at the
//!    hit point, and applies `3x3` neighborhood variance clipping to reprojected history.

use std::f32::consts::PI;
use std::time::Instant;

use crate::PerspectiveCamera3D;
use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuAllocMetrics, GpuBufferPool, copy_mapped_pod_into,
    create_compute_bgl, create_compute_pipelines, linearize_depth_ndc as linear_depth_from_ndc_cpu,
    map_and_wait_read_buffers,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

const SKY_DEPTH_THRESHOLD: f32 = 0.99999;

/// Per-pixel G-buffer surface sample for [`ScreenSpaceGiInput`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ScreenSpaceGiSurface {
    /// World-space unit normal (`xyz`) and geometry validity (`w > 0.5` = valid surface, `<= 0.5` = sky).
    pub normal_and_valid: [f32; 4],
    /// Linear base albedo RGB (`xyz`) and perceptual roughness (`w` in `[0.04, 1.0]`).
    pub albedo_and_roughness: [f32; 4],
    /// Current-frame direct+sky HDR scene radiance RGB (`xyz`) and metallic factor (`w` in `[0.0, 1.0]`).
    pub radiance_and_metallic: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ScreenSpaceGiSurface>() == 48);
const _: () = assert!(std::mem::align_of::<ScreenSpaceGiSurface>() == 4);

impl Default for ScreenSpaceGiSurface {
    fn default() -> Self {
        Self::sky()
    }
}

impl ScreenSpaceGiSurface {
    /// Sky / background pixel excluded from screen-space occlusion and reflection shading.
    #[must_use]
    pub const fn sky() -> Self {
        Self {
            normal_and_valid: [0.0, 1.0, 0.0, 0.0],
            albedo_and_roughness: [0.0, 0.0, 0.0, 1.0],
            radiance_and_metallic: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Valid opaque surface pixel with world-space normal, albedo, PBR factors, and scene radiance.
    #[must_use]
    pub fn opaque(
        normal_world: Vec3,
        albedo: Vec3,
        roughness: f32,
        metallic: f32,
        radiance: Vec3,
    ) -> Self {
        let n = normal_world.normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            Vec3::Y
        };
        Self {
            normal_and_valid: [n.x, n.y, n.z, 1.0],
            albedo_and_roughness: [
                albedo.x.max(0.0),
                albedo.y.max(0.0),
                albedo.z.max(0.0),
                roughness.clamp(0.04, 1.0),
            ],
            radiance_and_metallic: [
                radiance.x.max(0.0),
                radiance.y.max(0.0),
                radiance.z.max(0.0),
                metallic.clamp(0.0, 1.0),
            ],
        }
    }
}

/// Configuration for unified Visibility-Bitmask GTAO+SSIL and Hi-Z SSR.
///
/// `Mirrors ScreenSpaceIndirectLighting / SSAO / SSR environment settings`
/// (`servers/rendering/renderer_rd/effects/ss_effects.h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenSpaceGiConfig {
    pub width: u32,
    pub height: u32,
    pub near: f32,
    pub far: f32,
    pub fov_y_radians: f32,
    /// Number of azimuthal horizon slices per pixel (`2..=16`).
    pub slice_count: u32,
    /// Number of march steps per side of each horizon slice (`2..=24`).
    pub step_count: u32,
    /// World-space horizon search radius in meters.
    pub radius_m: f32,
    /// Assumed surface thickness in meters for visibility bitmask angular span.
    pub thickness_m: f32,
    /// Power exponent applied to final ambient occlusion in `[0.25, 4.0]`.
    pub ao_power: f32,
    /// Indirect diffuse bounce multiplier.
    pub gi_intensity: f32,
    /// Maximum Hi-Z traversal iterations per SSR ray.
    pub ssr_max_steps: u32,
    /// Maximum world-space reflection ray length in meters.
    pub ssr_max_distance_m: f32,
    /// Linear depth hit thickness tolerance in meters for SSR intersection.
    pub ssr_thickness_m: f32,
    /// Surfaces rougher than this skip SSR raymarching.
    pub ssr_max_roughness: f32,
    /// Specular reflection intensity multiplier.
    pub ssr_intensity: f32,
    /// Temporal history blend factor (`0.0` = current frame only, `0.85` = smooth history).
    pub temporal_blend: f32,
    /// Neighborhood standard-deviation multiplier for temporal variance clamping.
    pub variance_clamp_gamma: f32,
    /// Frame counter driving spatiotemporal slice rotation jitter.
    pub frame_index: u32,
}

impl Default for ScreenSpaceGiConfig {
    fn default() -> Self {
        Self {
            width: 128,
            height: 128,
            near: 0.1,
            far: 200.0,
            fov_y_radians: 60.0_f32.to_radians(),
            slice_count: 4,
            step_count: 8,
            radius_m: 2.5,
            thickness_m: 0.45,
            ao_power: 1.0,
            gi_intensity: 1.0,
            ssr_max_steps: 48,
            ssr_max_distance_m: 40.0,
            ssr_thickness_m: 0.35,
            ssr_max_roughness: 0.65,
            ssr_intensity: 1.0,
            temporal_blend: 0.85,
            variance_clamp_gamma: 1.25,
            frame_index: 0,
        }
    }
}

/// Complete scene input for CPU or GPU [`evaluate_screen_space_gi_cpu`] / [`evaluate_screen_space_gi_gpu`].
#[derive(Clone, Debug)]
pub struct ScreenSpaceGiInput {
    pub config: ScreenSpaceGiConfig,
    pub view_mat: Mat4,
    pub proj_mat: Mat4,
    pub inv_proj_mat: Mat4,
    pub inv_view_mat: Mat4,
    pub prev_view_proj_mat: Mat4,
    /// `[0.0, 1.0]` NDC depth buffer of length `width * height`.
    pub depth_ndc: Vec<f32>,
    /// Surface attributes of length `width * height`.
    pub surfaces: Vec<ScreenSpaceGiSurface>,
    /// Optional previous-frame SSR RGBA history of length `width * height`.
    pub prev_ssr_rgba: Vec<[f32; 4]>,
}

impl ScreenSpaceGiInput {
    /// Create a new screen-space GI input initialized from a [`PerspectiveCamera3D`].
    #[must_use]
    pub fn from_camera(camera: &PerspectiveCamera3D, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w as usize).saturating_mul(h as usize);
        let view_mat = camera.view_matrix();
        let proj_mat = camera.projection_matrix();
        let vp = proj_mat * view_mat;
        Self {
            config: ScreenSpaceGiConfig {
                width: w,
                height: h,
                near: camera.near,
                far: camera.far,
                fov_y_radians: camera.fov_y_radians,
                ..Default::default()
            },
            view_mat,
            proj_mat,
            inv_proj_mat: proj_mat.inverse(),
            inv_view_mat: view_mat.inverse(),
            prev_view_proj_mat: vp,
            depth_ndc: vec![1.0; pixel_count],
            surfaces: vec![ScreenSpaceGiSurface::sky(); pixel_count],
            prev_ssr_rgba: Vec::new(),
        }
    }
}

/// Output buffers produced by unified Visibility-Bitmask GI + Hi-Z SSR.
#[derive(Clone, Debug, PartialEq)]
pub struct ScreenSpaceGiOutput {
    pub width: u32,
    pub height: u32,
    /// Ambient occlusion per pixel in `[0.0, 1.0]` (`1.0` = unoccluded).
    pub ao: Vec<f32>,
    /// Screen-space indirect diffuse bounce lighting RGB per pixel.
    pub ssil_rgb: Vec<[f32; 3]>,
    /// Screen-space specular reflection RGBA (`rgb` = radiance, `a` = confidence/Fresnel blend).
    pub ssr_rgba: Vec<[f32; 4]>,
    /// Combined indirect lighting (`ssil_rgb + ssr_rgba.rgb * ssr_rgba.a`) per pixel.
    pub combined_indirect_rgb: Vec<[f32; 3]>,
    /// Total pass execution time in milliseconds.
    pub dispatch_ms: f64,
    /// Whether execution ran on a live hardware `wgpu::Device`.
    pub used_hardware_gpu: bool,
}

/// Dual `[min_z, max_z]` hierarchical depth pyramid over `[0.0, 1.0]` NDC depth.
///
/// `Mirrors HZB / Hi-Z depth pyramid generation` (`servers/rendering/renderer_rd/effects/copy_effects.cpp`).
#[derive(Clone, Debug, PartialEq)]
pub struct HiZDepthPyramid {
    pub base_width: u32,
    pub base_height: u32,
    pub mip_dims: Vec<(u32, u32)>,
    /// Starting texel offset in [`Self::nodes`] for each mip level.
    pub mip_offsets: Vec<u32>,
    /// Packed `[min_z, max_z]` entries across all mip levels.
    pub nodes: Vec<[f32; 2]>,
    pub used_hardware_gpu: bool,
}

impl HiZDepthPyramid {
    /// Compute mip dimensions and flat offsets for a pyramid starting at `width x height`.
    #[must_use]
    pub fn layout_for(width: u32, height: u32) -> (Vec<(u32, u32)>, Vec<u32>, usize) {
        let mut cur_w = width.max(1);
        let mut cur_h = height.max(1);
        let mut dims = Vec::new();
        let mut offsets = Vec::new();
        let mut total = 0usize;
        loop {
            dims.push((cur_w, cur_h));
            offsets.push(total as u32);
            total = total.saturating_add((cur_w as usize).saturating_mul(cur_h as usize));
            if cur_w == 1 && cur_h == 1 {
                break;
            }
            cur_w = cur_w.div_ceil(2);
            cur_h = cur_h.div_ceil(2);
        }
        (dims, offsets, total)
    }

    /// Build a conservative `[min_z, max_z]` Hi-Z pyramid on the CPU.
    #[must_use]
    pub fn build_cpu(depth_ndc: &[f32], width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let (mip_dims, mip_offsets, total_nodes) = Self::layout_for(w, h);
        let mut nodes = vec![[1.0_f32, 1.0_f32]; total_nodes];

        let base_count = (w as usize).saturating_mul(h as usize);
        let copy_len = depth_ndc.len().min(base_count);
        for i in 0..copy_len {
            let d = if depth_ndc[i].is_finite() {
                depth_ndc[i].clamp(0.0, 1.0)
            } else {
                1.0
            };
            nodes[i] = [d, d];
        }

        for mip in 1..mip_dims.len() {
            let (sw, sh) = mip_dims[mip - 1];
            let (dw, dh) = mip_dims[mip];
            let s_off = mip_offsets[mip - 1] as usize;
            let d_off = mip_offsets[mip] as usize;

            for y in 0..dh {
                let sy0 = y * 2;
                let sy1 = (sy0 + 1).min(sh - 1);
                let sy2 = if sh > 2 && sh % 2 == 1 && y + 1 == dh {
                    sh - 1
                } else {
                    sy1
                };
                for x in 0..dw {
                    let sx0 = x * 2;
                    let sx1 = (sx0 + 1).min(sw - 1);
                    let sx2 = if sw > 2 && sw % 2 == 1 && x + 1 == dw {
                        sw - 1
                    } else {
                        sx1
                    };
                    let mut min_z = 1.0_f32;
                    let mut max_z = 0.0_f32;
                    for sy in [sy0, sy1, sy2] {
                        let row = s_off + (sy as usize) * (sw as usize);
                        for sx in [sx0, sx1, sx2] {
                            let n = nodes[row + (sx as usize)];
                            min_z = min_z.min(n[0]);
                            max_z = max_z.max(n[1]);
                        }
                    }
                    nodes[d_off + (y as usize) * (dw as usize) + (x as usize)] = [min_z, max_z];
                }
            }
        }

        Self {
            base_width: w,
            base_height: h,
            mip_dims,
            mip_offsets,
            nodes,
            used_hardware_gpu: false,
        }
    }

    /// Build the Hi-Z pyramid on a live `wgpu::Device` using [`HIZ_PYRAMID_WGSL`],
    /// falling back to [`Self::build_cpu`] if no hardware device is available.
    pub fn build_gpu(
        device_wrap: Option<&WgpuRenderDevice>,
        depth_ndc: &[f32],
        width: u32,
        height: u32,
    ) -> Result<Self, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            return Ok(Self::build_cpu(depth_ndc, width, height));
        };
        SsgiGpuRunner::new(device, None).build_hiz(device, queue, depth_ndc, width, height)
    }

    /// Number of mip levels in the pyramid.
    #[must_use]
    pub fn mip_count(&self) -> usize {
        self.mip_dims.len()
    }

    /// Sample `[min_z, max_z]` at mip `level` and integer texel `(x, y)`.
    #[must_use]
    pub fn sample_mip(&self, level: usize, x: u32, y: u32) -> [f32; 2] {
        let Some(&(mw, mh)) = self.mip_dims.get(level) else {
            return [1.0, 1.0];
        };
        let off = self.mip_offsets[level] as usize;
        let cx = x.min(mw - 1) as usize;
        let cy = y.min(mh - 1) as usize;
        self.nodes[off + cy * (mw as usize) + cx]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct HiZMipUniforms {
    src_dims_and_offset: [u32; 4],
    dst_dims_and_offset: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SsGiUniforms {
    view_mat: [[f32; 4]; 4],
    proj_mat: [[f32; 4]; 4],
    inv_proj_mat: [[f32; 4]; 4],
    inv_view_mat: [[f32; 4]; 4],
    prev_view_proj_mat: [[f32; 4]; 4],
    /// x: width, y: height, z: slice_count, w: step_count
    dims_and_samples: [u32; 4],
    /// x: ssr_max_steps, y: max_mip, z: frame_index, w: has_prev_history (0/1)
    ssr_and_temporal: [u32; 4],
    /// x: near, y: far, z: fov_y_radians, w: radius_m
    camera_and_radius: [f32; 4],
    /// x: thickness_m, y: ao_power, z: gi_intensity, w: ssr_max_distance_m
    gi_params: [f32; 4],
    /// x: ssr_thickness_m, y: ssr_max_roughness, z: ssr_intensity, w: temporal_blend
    ssr_params: [f32; 4],
    /// x: variance_clamp_gamma, y..w: reserved
    misc_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SsGiUniforms>() == 416);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuMipMeta {
    width: u32,
    height: u32,
    offset: u32,
    _pad: u32,
}

impl ScreenSpaceGiInput {
    fn to_uniforms(&self, mip_count: usize) -> SsGiUniforms {
        let cfg = &self.config;
        let w = cfg.width.max(1);
        let h = cfg.height.max(1);
        let expected = (w as usize).saturating_mul(h as usize);
        let has_prev = u32::from(self.prev_ssr_rgba.len() >= expected && cfg.temporal_blend > 0.0);
        SsGiUniforms {
            view_mat: self.view_mat.to_cols_array_2d(),
            proj_mat: self.proj_mat.to_cols_array_2d(),
            inv_proj_mat: self.inv_proj_mat.to_cols_array_2d(),
            inv_view_mat: self.inv_view_mat.to_cols_array_2d(),
            prev_view_proj_mat: self.prev_view_proj_mat.to_cols_array_2d(),
            dims_and_samples: [
                w,
                h,
                cfg.slice_count.clamp(1, 16),
                cfg.step_count.clamp(1, 32),
            ],
            ssr_and_temporal: [
                cfg.ssr_max_steps.clamp(1, 128),
                (mip_count.saturating_sub(1)) as u32,
                cfg.frame_index,
                has_prev,
            ],
            camera_and_radius: [
                cfg.near.max(1e-4),
                cfg.far.max(cfg.near + 0.1),
                cfg.fov_y_radians.clamp(0.05, PI - 0.05),
                cfg.radius_m.max(0.05),
            ],
            gi_params: [
                cfg.thickness_m.max(0.01),
                cfg.ao_power.clamp(0.1, 8.0),
                cfg.gi_intensity.max(0.0),
                cfg.ssr_max_distance_m.max(0.1),
            ],
            ssr_params: [
                cfg.ssr_thickness_m.max(0.005),
                cfg.ssr_max_roughness.clamp(0.04, 1.0),
                cfg.ssr_intensity.max(0.0),
                cfg.temporal_blend.clamp(0.0, 0.99),
            ],
            misc_params: [cfg.variance_clamp_gamma.clamp(0.1, 5.0), 0.0, 0.0, 0.0],
        }
    }
}

// ============================================================================
// CPU Reference Implementation (Bit-Tight Parity with WGSL Compute Kernels)
// ============================================================================

#[inline]
fn hash_u32_01(x: u32, y: u32, frame: u32) -> f32 {
    let mut h = x
        .wrapping_mul(1_597_334_677)
        .wrapping_add(y.wrapping_mul(3_812_015_801))
        .wrapping_add(frame.wrapping_mul(2_654_435_761));
    h ^= h >> 15;
    h = h.wrapping_mul(2_246_822_519);
    h ^= h >> 13;
    h = h.wrapping_mul(3_266_489_917);
    h ^= h >> 16;
    ((h >> 8) as f32) / 16_777_216.0
}

#[inline]
fn bitmask_range_u32(b0: u32, count: u32) -> u32 {
    if count == 0 || b0 >= 32 {
        return 0;
    }
    let c = count.min(32 - b0);
    if c >= 32 {
        0xFFFF_FFFF_u32 << b0
    } else {
        ((1_u32 << c) - 1) << b0
    }
}

#[inline]
fn reconstruct_view_pos_cpu(uv: Vec2, depth_ndc: f32, inv_proj: &Mat4) -> Vec3 {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let clip = Vec4::new(ndc_x, ndc_y, depth_ndc, 1.0);
    let view_h = *inv_proj * clip;
    if view_h.w.abs() > 1e-7 {
        view_h.truncate() / view_h.w
    } else {
        Vec3::new(0.0, 0.0, -1.0)
    }
}

#[inline]
fn project_view_to_uv_z_cpu(view_pos: Vec3, proj: &Mat4) -> Option<(Vec2, f32)> {
    let clip = *proj * Vec4::new(view_pos.x, view_pos.y, view_pos.z, 1.0);
    if clip.w <= 1e-6 {
        return None;
    }
    let inv_w = 1.0 / clip.w;
    let ndc_x = clip.x * inv_w;
    let ndc_y = clip.y * inv_w;
    let ndc_z = clip.z * inv_w;
    Some((Vec2::new(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5), ndc_z))
}

#[inline]
fn bit_cosine_weight_integral(bit_idx: u32) -> f32 {
    let t0 = ((bit_idx as f32) / 32.0 - 0.5) * PI;
    let t1 = (((bit_idx + 1) as f32) / 32.0 - 0.5) * PI;
    0.5 * (t1.sin() - t0.sin())
}

fn eval_visibility_bitmask_pixel_cpu(
    px: u32,
    py: u32,
    input: &ScreenSpaceGiInput,
    u: &SsGiUniforms,
) -> (f32, [f32; 3]) {
    let w = u.dims_and_samples[0];
    let h = u.dims_and_samples[1];
    let idx = (py as usize) * (w as usize) + (px as usize);
    let depth_c = input.depth_ndc[idx];
    let surf_c = input.surfaces[idx];
    if surf_c.normal_and_valid[3] <= 0.5 || depth_c >= SKY_DEPTH_THRESHOLD {
        return (1.0, [0.0; 3]);
    }

    let uv_c = Vec2::new((px as f32 + 0.5) / w as f32, (py as f32 + 0.5) / h as f32);
    let p_view = reconstruct_view_pos_cpu(uv_c, depth_c, &input.inv_proj_mat);
    let v_dir = (-p_view).normalize_or_zero();
    if v_dir.length_squared() < 1e-6 {
        return (1.0, [0.0; 3]);
    }

    let n_world = Vec3::new(
        surf_c.normal_and_valid[0],
        surf_c.normal_and_valid[1],
        surf_c.normal_and_valid[2],
    );
    let n_view = (input.view_mat * Vec4::new(n_world.x, n_world.y, n_world.z, 0.0))
        .truncate()
        .normalize_or_zero();
    if n_view.length_squared() < 1e-6 {
        return (1.0, [0.0; 3]);
    }

    let radius_m = u.camera_and_radius[3];
    let thickness_m = u.gi_params[0];
    let ao_power = u.gi_params[1];
    let gi_intensity = u.gi_params[2];
    let slice_count = u.dims_and_samples[2];
    let step_count = u.dims_and_samples[3];

    // Estimate projected radius in pixels at `p_view`
    let probe_end = p_view + Vec3::new(radius_m, 0.0, 0.0);
    let mut radius_uv = 0.25_f32;
    if let Some((uv_r, _)) = project_view_to_uv_z_cpu(probe_end, &input.proj_mat) {
        radius_uv = (uv_r.x - uv_c.x).abs().clamp(2.0 / w as f32, 0.45);
    }

    let jitter_phi = hash_u32_01(px, py, u.ssr_and_temporal[2]);
    let jitter_step = hash_u32_01(px ^ 0x9E37, py ^ 0x7F4A, u.ssr_and_temporal[2]);

    let mut ao_sum = 0.0_f32;
    let mut gi_sum = Vec3::ZERO;
    let mut weight_sum = 0.0_f32;

    for s_idx in 0..slice_count {
        let phi = ((s_idx as f32) + jitter_phi) * (PI / slice_count as f32);
        let dir_uv = Vec2::new(phi.cos(), phi.sin());

        let p_probe = reconstruct_view_pos_cpu(
            uv_c + dir_uv * Vec2::new(1.0 / w as f32, 1.0 / h as f32),
            depth_c,
            &input.inv_proj_mat,
        );
        let b_slice = v_dir.cross(p_probe - p_view).normalize_or_zero();
        if b_slice.length_squared() < 1e-6 {
            continue;
        }
        let t_slice = b_slice.cross(v_dir).normalize_or_zero();

        let n_proj = n_view - b_slice * n_view.dot(b_slice);
        let n_proj_len = n_proj.length();
        if n_proj_len < 1e-5 {
            continue;
        }
        let n_unit = n_proj / n_proj_len;
        let t_hemi =
            (t_slice * n_unit.dot(v_dir) - v_dir * n_unit.dot(t_slice)).normalize_or_zero();

        let mut bitmask = 0_u32;
        let mut slice_occ = 0.0_f32;
        let mut slice_gi = Vec3::ZERO;

        for side in 0..2 {
            let side_sign = if side == 0 { 1.0_f32 } else { -1.0_f32 };
            for step_idx in 0..step_count {
                let frac = ((step_idx as f32) + 0.35 + 0.5 * jitter_step) / (step_count as f32);
                let s_uv = uv_c + dir_uv * (side_sign * radius_uv * frac);
                if s_uv.x < 0.0 || s_uv.x >= 1.0 || s_uv.y < 0.0 || s_uv.y >= 1.0 {
                    continue;
                }
                let sx = ((s_uv.x * w as f32) as u32).min(w - 1);
                let sy = ((s_uv.y * h as f32) as u32).min(h - 1);
                if sx == px && sy == py {
                    continue;
                }
                let s_idx_px = (sy as usize) * (w as usize) + (sx as usize);
                let s_depth = input.depth_ndc[s_idx_px];
                let s_surf = input.surfaces[s_idx_px];
                if s_surf.normal_and_valid[3] <= 0.5 || s_depth >= SKY_DEPTH_THRESHOLD {
                    continue;
                }

                let s_view = reconstruct_view_pos_cpu(s_uv, s_depth, &input.inv_proj_mat);
                let delta = s_view - p_view;
                let dist = delta.length();
                if dist < 1e-4 || dist > radius_m {
                    continue;
                }

                let d_front = delta / dist;
                let d_back = (s_view - v_dir * thickness_m - p_view).normalize_or_zero();

                let theta_f = d_front.dot(t_hemi).atan2(d_front.dot(n_unit));
                let theta_b = d_back.dot(t_hemi).atan2(d_back.dot(n_unit));
                let lo = theta_f.min(theta_b).max(-PI * 0.5);
                let hi = theta_f.max(theta_b).min(PI * 0.5);
                if hi <= lo + 1e-5 {
                    continue;
                }

                let b0 = (((lo + PI * 0.5) / PI).clamp(0.0, 1.0) * 32.0).floor() as u32;
                let b1 = (((hi + PI * 0.5) / PI).clamp(0.0, 1.0) * 32.0).ceil() as u32;
                let b0 = b0.min(31);
                let count = b1.saturating_sub(b0).min(32 - b0);
                let sector_mask = bitmask_range_u32(b0, count);
                let new_bits = sector_mask & !bitmask;
                if new_bits == 0 {
                    continue;
                }
                bitmask |= new_bits;

                let mut sector_cos = 0.0_f32;
                let mut rem = new_bits;
                while rem != 0 {
                    let b = rem.trailing_zeros();
                    rem &= rem - 1;
                    sector_cos += bit_cosine_weight_integral(b);
                }

                let ratio = (dist / radius_m).clamp(0.0, 1.0);
                let falloff = (1.0 - ratio * ratio).powi(2);
                slice_occ += sector_cos * falloff;

                // Indirect bounce radiance from newly visible emitter sector
                let sn_world = Vec3::new(
                    s_surf.normal_and_valid[0],
                    s_surf.normal_and_valid[1],
                    s_surf.normal_and_valid[2],
                );
                let sn_view = (input.view_mat * Vec4::new(sn_world.x, sn_world.y, sn_world.z, 0.0))
                    .truncate()
                    .normalize_or_zero();
                let emit_cos = sn_view.dot(-d_front).max(0.0);
                let sample_rad = Vec3::new(
                    s_surf.radiance_and_metallic[0],
                    s_surf.radiance_and_metallic[1],
                    s_surf.radiance_and_metallic[2],
                );
                slice_gi += sample_rad * (sector_cos * falloff * emit_cos);
            }
        }

        let slice_ao = (1.0 - slice_occ).clamp(0.0, 1.0);
        ao_sum += n_proj_len * slice_ao;
        gi_sum += slice_gi * n_proj_len;
        weight_sum += n_proj_len;
    }

    if weight_sum <= 1e-6 {
        return (1.0, [0.0; 3]);
    }
    let ao = (ao_sum / weight_sum).clamp(0.0, 1.0).powf(ao_power);
    let albedo = Vec3::new(
        surf_c.albedo_and_roughness[0],
        surf_c.albedo_and_roughness[1],
        surf_c.albedo_and_roughness[2],
    );
    let gi = (gi_sum / weight_sum) * albedo * gi_intensity;
    (ao, [gi.x.max(0.0), gi.y.max(0.0), gi.z.max(0.0)])
}

fn sample_cone_radiance_cpu(uv: Vec2, cone_radius_px: f32, input: &ScreenSpaceGiInput) -> Vec3 {
    let w = input.config.width.max(1);
    let h = input.config.height.max(1);
    let r = cone_radius_px.clamp(0.0, 6.0);
    if r <= 0.25 {
        let px = ((uv.x * w as f32) as u32).min(w - 1);
        let py = ((uv.y * h as f32) as u32).min(h - 1);
        let s = input.surfaces[(py as usize) * (w as usize) + (px as usize)];
        return Vec3::new(
            s.radiance_and_metallic[0],
            s.radiance_and_metallic[1],
            s.radiance_and_metallic[2],
        );
    }

    let offsets = [
        Vec2::ZERO,
        Vec2::new(r, 0.0),
        Vec2::new(-r, 0.0),
        Vec2::new(0.0, r),
        Vec2::new(0.0, -r),
    ];
    let weights = [0.4_f32, 0.15, 0.15, 0.15, 0.15];
    let mut accum = Vec3::ZERO;
    let mut w_sum = 0.0_f32;
    for i in 0..5 {
        let suv = uv + Vec2::new(offsets[i].x / w as f32, offsets[i].y / h as f32);
        if suv.x >= 0.0 && suv.x < 1.0 && suv.y >= 0.0 && suv.y < 1.0 {
            let px = ((suv.x * w as f32) as u32).min(w - 1);
            let py = ((suv.y * h as f32) as u32).min(h - 1);
            let s = input.surfaces[(py as usize) * (w as usize) + (px as usize)];
            if s.normal_and_valid[3] > 0.5 {
                accum += Vec3::new(
                    s.radiance_and_metallic[0],
                    s.radiance_and_metallic[1],
                    s.radiance_and_metallic[2],
                ) * weights[i];
                w_sum += weights[i];
            }
        }
    }
    if w_sum > 1e-5 {
        accum / w_sum
    } else {
        Vec3::ZERO
    }
}

fn eval_hiz_ssr_pixel_cpu(
    px: u32,
    py: u32,
    input: &ScreenSpaceGiInput,
    hiz: &HiZDepthPyramid,
    u: &SsGiUniforms,
) -> [f32; 4] {
    let w = u.dims_and_samples[0];
    let h = u.dims_and_samples[1];
    let idx = (py as usize) * (w as usize) + (px as usize);
    let depth_c = input.depth_ndc[idx];
    let surf_c = input.surfaces[idx];
    let roughness = surf_c.albedo_and_roughness[3];
    let ssr_max_roughness = u.ssr_params[1];
    if surf_c.normal_and_valid[3] <= 0.5
        || depth_c >= SKY_DEPTH_THRESHOLD
        || roughness > ssr_max_roughness
    {
        return [0.0; 4];
    }

    let uv_c = Vec2::new((px as f32 + 0.5) / w as f32, (py as f32 + 0.5) / h as f32);
    let p_view = reconstruct_view_pos_cpu(uv_c, depth_c, &input.inv_proj_mat);
    let v_dir = (-p_view).normalize_or_zero();
    let n_world = Vec3::new(
        surf_c.normal_and_valid[0],
        surf_c.normal_and_valid[1],
        surf_c.normal_and_valid[2],
    );
    let n_view = (input.view_mat * Vec4::new(n_world.x, n_world.y, n_world.z, 0.0))
        .truncate()
        .normalize_or_zero();
    let r_view = (-v_dir) - 2.0 * (-v_dir).dot(n_view) * n_view;
    let r_view = r_view.normalize_or_zero();
    if r_view.length_squared() < 1e-6 {
        return [0.0; 4];
    }

    let near = u.camera_and_radius[0];
    let far = u.camera_and_radius[1];
    let fov_y = u.camera_and_radius[2];
    let max_dist = u.gi_params[3];
    let ssr_thickness = u.ssr_params[0];
    let ssr_intensity = u.ssr_params[2];
    let max_steps = u.ssr_and_temporal[0];
    let max_mip = u.ssr_and_temporal[1].min(5) as i32;

    let p_start = p_view + n_view * 0.03;
    let mut ray_len = max_dist;
    if r_view.z > 1e-5 {
        let max_to_near = ((-near * 1.05) - p_start.z) / r_view.z;
        if max_to_near <= 0.02 {
            return [0.0; 4];
        }
        ray_len = ray_len.min(max_to_near);
    }
    let p_end = p_start + r_view * ray_len;
    let Some((uv0, z0)) = project_view_to_uv_z_cpu(p_start, &input.proj_mat) else {
        return [0.0; 4];
    };
    let Some((uv1, z1)) = project_view_to_uv_z_cpu(p_end, &input.proj_mat) else {
        return [0.0; 4];
    };
    let duv = uv1 - uv0;
    let dz = z1 - z0;
    let uv_len = duv.length();
    if uv_len < 1e-6 {
        return [0.0; 4];
    }

    let texel_step_t = (1.5 / (w.max(h) as f32)) / uv_len;
    let min_dt = (0.5 / (w.max(h) as f32)) / uv_len;
    let mut t = texel_step_t.min(0.95);
    let mut mip = 0_i32;
    let mut hit_uv = Vec2::ZERO;
    let mut hit_t = 0.0_f32;
    let mut found = false;

    for _ in 0..max_steps {
        if t >= 1.0 {
            break;
        }
        let pos_uv = uv0 + duv * t;
        let pos_z = z0 + dz * t;
        if pos_uv.x < 0.0
            || pos_uv.x >= 1.0
            || pos_uv.y < 0.0
            || pos_uv.y >= 1.0
            || pos_z <= 0.0
            || pos_z >= 1.0
        {
            break;
        }

        let (mw, mh) = hiz.mip_dims[mip as usize];
        let cx = ((pos_uv.x * mw as f32).floor() as i32).clamp(0, mw as i32 - 1) as u32;
        let cy = ((pos_uv.y * mh as f32).floor() as i32).clamp(0, mh as i32 - 1) as u32;

        let tx = if duv.x > 1e-7 {
            (((cx + 1) as f32 / mw as f32) - uv0.x) / duv.x
        } else if duv.x < -1e-7 {
            ((cx as f32 / mw as f32) - uv0.x) / duv.x
        } else {
            2.0
        };
        let ty = if duv.y > 1e-7 {
            (((cy + 1) as f32 / mh as f32) - uv0.y) / duv.y
        } else if duv.y < -1e-7 {
            ((cy as f32 / mh as f32) - uv0.y) / duv.y
        } else {
            2.0
        };
        let t_exit = tx.min(ty).max(t + min_dt).min(1.0);
        let z_exit = z0 + dz * t_exit;
        let z_seg_min = pos_z.min(z_exit);
        let z_seg_max = pos_z.max(z_exit);

        let hiz_min_z = hiz.sample_mip(mip as usize, cx, cy)[0];
        if z_seg_max < hiz_min_z {
            t = t_exit + 1e-5;
            mip = (mip + 1).min(max_mip);
        } else if mip > 0 {
            mip -= 1;
        } else {
            if hiz_min_z < SKY_DEPTH_THRESHOLD {
                let d_surf = linear_depth_from_ndc_cpu(hiz_min_z, near, far);
                let d_min = linear_depth_from_ndc_cpu(z_seg_min, near, far);
                let d_max = linear_depth_from_ndc_cpu(z_seg_max, near, far);
                if d_max >= d_surf - 0.02 && d_min <= d_surf + ssr_thickness {
                    let t_mid = 0.5 * (t + t_exit);
                    hit_uv = uv0 + duv * t_mid;
                    hit_t = t_mid;
                    found = true;
                    break;
                }
            }
            t = t_exit + 1e-5;
        }
    }

    if !found {
        return [0.0; 4];
    }

    let hit_dist = (hit_t * ray_len).max(0.05);
    let hit_px = ((hit_uv.x * w as f32) as u32).min(w - 1);
    let hit_py = ((hit_uv.y * h as f32) as u32).min(h - 1);
    let hit_z = input.depth_ndc[(hit_py as usize) * (w as usize) + (hit_px as usize)];
    let hit_linear_depth = linear_depth_from_ndc_cpu(hit_z, near, far).max(0.05);

    // Roughness cone tracing footprint in pixels
    let cone_half_angle = roughness * roughness * 0.45;
    let cone_radius_world = hit_dist * cone_half_angle.tan();
    let cone_radius_px =
        cone_radius_world * (h as f32 * 0.5) / (hit_linear_depth * (fov_y * 0.5).tan().max(1e-4));
    let refl_rad = sample_cone_radiance_cpu(hit_uv, cone_radius_px, input);

    // Edge vignette + roughness fade + Schlick Fresnel
    let edge_x = (hit_uv.x.min(1.0 - hit_uv.x) * 8.0).clamp(0.0, 1.0);
    let edge_y = (hit_uv.y.min(1.0 - hit_uv.y) * 8.0).clamp(0.0, 1.0);
    let rough_fade = (1.0 - (roughness / ssr_max_roughness)).clamp(0.0, 1.0);
    let ndotv = n_view.dot(v_dir).clamp(0.0, 1.0);
    let albedo = Vec3::new(
        surf_c.albedo_and_roughness[0],
        surf_c.albedo_and_roughness[1],
        surf_c.albedo_and_roughness[2],
    );
    let metallic = surf_c.radiance_and_metallic[3];
    let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
    let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - ndotv).powi(5);
    let conf = (edge_x * edge_y * rough_fade).clamp(0.0, 1.0);
    let final_rgb = refl_rad * fresnel * ssr_intensity;
    [
        final_rgb.x.max(0.0),
        final_rgb.y.max(0.0),
        final_rgb.z.max(0.0),
        conf,
    ]
}

fn temporal_resolve_ssr_pixel_cpu(
    px: u32,
    py: u32,
    raw_ssr: &[[f32; 4]],
    input: &ScreenSpaceGiInput,
    u: &SsGiUniforms,
) -> [f32; 4] {
    let w = u.dims_and_samples[0];
    let h = u.dims_and_samples[1];
    let idx = (py as usize) * (w as usize) + (px as usize);
    let cur = raw_ssr[idx];
    if u.ssr_and_temporal[3] == 0 {
        return cur;
    }

    let depth_c = input.depth_ndc[idx];
    if input.surfaces[idx].normal_and_valid[3] <= 0.5 || depth_c >= SKY_DEPTH_THRESHOLD {
        return cur;
    }

    let uv_c = Vec2::new((px as f32 + 0.5) / w as f32, (py as f32 + 0.5) / h as f32);
    let p_view = reconstruct_view_pos_cpu(uv_c, depth_c, &input.inv_proj_mat);
    let p_world = (input.inv_view_mat * Vec4::new(p_view.x, p_view.y, p_view.z, 1.0)).truncate();
    let prev_clip = input.prev_view_proj_mat * Vec4::new(p_world.x, p_world.y, p_world.z, 1.0);
    if prev_clip.w <= 1e-6 {
        return cur;
    }
    let prev_ndc = prev_clip.truncate() / prev_clip.w;
    let prev_uv = Vec2::new(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0 {
        return cur;
    }

    let hist_x = ((prev_uv.x * w as f32) as u32).min(w - 1);
    let hist_y = ((prev_uv.y * h as f32) as u32).min(h - 1);
    let hist =
        Vec4::from_array(input.prev_ssr_rgba[(hist_y as usize) * (w as usize) + (hist_x as usize)]);

    // 3x3 neighborhood variance clamp
    let mut m1 = Vec4::ZERO;
    let mut m2 = Vec4::ZERO;
    for dy in -1_i32..=1 {
        let ny = (py as i32 + dy).clamp(0, h as i32 - 1) as u32;
        for dx in -1_i32..=1 {
            let nx = (px as i32 + dx).clamp(0, w as i32 - 1) as u32;
            let s = Vec4::from_array(raw_ssr[(ny as usize) * (w as usize) + (nx as usize)]);
            m1 += s;
            m2 += s * s;
        }
    }
    let mean = m1 / 9.0;
    let var = (m2 / 9.0 - mean * mean).max(Vec4::ZERO);
    let sigma = Vec4::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt(), var.w.sqrt());
    let gamma = u.misc_params[0];
    let lo = (mean - sigma * gamma).max(Vec4::ZERO);
    let hi = mean + sigma * gamma;
    let clamped_hist = hist.clamp(lo, hi);

    let alpha = u.ssr_params[3];
    let blended = Vec4::from_array(cur) * (1.0 - alpha) + clamped_hist * alpha;
    [
        blended.x.max(0.0),
        blended.y.max(0.0),
        blended.z.max(0.0),
        blended.w.clamp(0.0, 1.0),
    ]
}

/// Evaluate Hi-Z Pyramid + Visibility-Bitmask GTAO+SSIL + Hi-Z Cone-Traced SSR on the CPU.
#[must_use]
pub fn evaluate_screen_space_gi_cpu(input: &ScreenSpaceGiInput) -> ScreenSpaceGiOutput {
    let t0 = Instant::now();
    let w = input.config.width.max(1);
    let h = input.config.height.max(1);
    let pixel_count = (w as usize).saturating_mul(h as usize);

    let hiz = HiZDepthPyramid::build_cpu(&input.depth_ndc, w, h);
    let u = input.to_uniforms(hiz.mip_count());

    let mut ao = vec![1.0_f32; pixel_count];
    let mut ssil_rgb = vec![[0.0_f32; 3]; pixel_count];
    let mut raw_ssr = vec![[0.0_f32; 4]; pixel_count];

    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let (px_ao, px_gi) = eval_visibility_bitmask_pixel_cpu(px, py, input, &u);
            ao[idx] = px_ao;
            ssil_rgb[idx] = px_gi;
            raw_ssr[idx] = eval_hiz_ssr_pixel_cpu(px, py, input, &hiz, &u);
        }
    }

    let mut ssr_rgba = vec![[0.0_f32; 4]; pixel_count];
    let mut combined_indirect_rgb = vec![[0.0_f32; 3]; pixel_count];
    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let ssr = temporal_resolve_ssr_pixel_cpu(px, py, &raw_ssr, input, &u);
            ssr_rgba[idx] = ssr;
            let conf = ssr[3];
            combined_indirect_rgb[idx] = [
                ssil_rgb[idx][0] + ssr[0] * conf,
                ssil_rgb[idx][1] + ssr[1] * conf,
                ssil_rgb[idx][2] + ssr[2] * conf,
            ];
        }
    }

    ScreenSpaceGiOutput {
        width: w,
        height: h,
        ao,
        ssil_rgb,
        ssr_rgba,
        combined_indirect_rgb,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

/// Reusable cached GPU runner for Hi-Z Pyramid + Visibility-Bitmask GTAO/SSIL + Hi-Z SSR.
/// Keeps all pipelines, dynamic-offset Hi-Z UBO, VRAM pyramid, and staging buffers resident
/// (0 GPU allocs in steady state and 0 redundant Hi-Z CPU readback/re-upload roundtrips).
#[derive(Debug)]
pub(crate) struct SsgiGpuRunner {
    hiz_bgl: wgpu::BindGroupLayout,
    hiz_init_pipe: wgpu::ComputePipeline,
    hiz_down_pipe: wgpu::ComputePipeline,
    gi_bgl: wgpu::BindGroupLayout,
    gi_pipe: wgpu::ComputePipeline,
    ssr_bgl: wgpu::BindGroupLayout,
    ssr_trace_pipe: wgpu::ComputePipeline,
    ssr_resolve_pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    depth_scratch: Vec<f32>,
    surf_scratch: Vec<ScreenSpaceGiSurface>,
    prev_ssr_scratch: Vec<[f32; 4]>,
    hiz_u_bytes: Vec<u8>,
    mip_meta_scratch: Vec<GpuMipMeta>,
    gi_vec4_scratch: Vec<[f32; 4]>,
}

impl SsgiGpuRunner {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let hiz_u_sz = std::mem::size_of::<HiZMipUniforms>() as u64;
        let hiz_bgl = create_compute_bgl(
            device,
            "hiz_pyramid_bgl",
            &[B::UniformDynamic(hiz_u_sz), B::StorageRo, B::StorageRw],
        );
        let mut hiz_pipes = create_compute_pipelines(
            device,
            "hiz_pyramid_wgsl",
            HIZ_PYRAMID_WGSL,
            &hiz_bgl,
            &["cs_hiz_init", "cs_hiz_downsample"],
            cache,
        );
        let hiz_down_pipe = hiz_pipes.pop().expect("hiz_down");
        let hiz_init_pipe = hiz_pipes.pop().expect("hiz_init");

        let gi_bgl = create_compute_bgl(
            device,
            "visibility_bitmask_gi_bgl",
            &[B::Uniform, B::StorageRo, B::StorageRo, B::StorageRw],
        );
        let gi_pipe = create_compute_pipelines(
            device,
            "visibility_bitmask_gi_wgsl",
            VISIBILITY_BITMASK_GI_WGSL,
            &gi_bgl,
            &["cs_visibility_bitmask_gi"],
            cache,
        )
        .pop()
        .expect("gi");

        let ssr_bgl = create_compute_bgl(
            device,
            "hiz_ssr_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let mut ssr_pipes = create_compute_pipelines(
            device,
            "hiz_ssr_wgsl",
            HIZ_SSR_WGSL,
            &ssr_bgl,
            &["cs_hiz_ssr", "cs_ssr_temporal_resolve"],
            cache,
        );
        let ssr_resolve_pipe = ssr_pipes.pop().expect("ssr_resolve");
        let ssr_trace_pipe = ssr_pipes.pop().expect("ssr_trace");

        Self {
            hiz_bgl,
            hiz_init_pipe,
            hiz_down_pipe,
            gi_bgl,
            gi_pipe,
            ssr_bgl,
            ssr_trace_pipe,
            ssr_resolve_pipe,
            pool: GpuBufferPool::new(),
            depth_scratch: Vec::new(),
            surf_scratch: Vec::new(),
            prev_ssr_scratch: Vec::new(),
            hiz_u_bytes: Vec::new(),
            mip_meta_scratch: Vec::new(),
            gi_vec4_scratch: Vec::new(),
        }
    }

    pub(crate) fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    fn prepare_and_encode_hiz(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut ComputeEncoderHelper,
        depth_ndc: &[f32],
        w: u32,
        h: u32,
    ) -> (Vec<(u32, u32)>, Vec<u32>, usize) {
        let base_count = (w as usize).saturating_mul(h as usize);
        self.depth_scratch.clear();
        self.depth_scratch.resize(base_count, 1.0_f32);
        for (dst, &src) in self.depth_scratch.iter_mut().zip(depth_ndc.iter()) {
            *dst = if src.is_finite() {
                src.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }

        let (mip_dims, mip_offsets, total_nodes) = HiZDepthPyramid::layout_for(w, h);
        let ubo_align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let u_size = std::mem::size_of::<HiZMipUniforms>();
        self.hiz_u_bytes.clear();
        self.hiz_u_bytes.resize(mip_dims.len() * ubo_align, 0u8);

        let u0 = HiZMipUniforms {
            src_dims_and_offset: [w, h, 0, 0],
            dst_dims_and_offset: [w, h, 0, 0],
        };
        self.hiz_u_bytes[..u_size].copy_from_slice(bytemuck::bytes_of(&u0));
        for mip in 1..mip_dims.len() {
            let (sw, sh) = mip_dims[mip - 1];
            let (dw, dh) = mip_dims[mip];
            let u = HiZMipUniforms {
                src_dims_and_offset: [sw, sh, mip_offsets[mip - 1], 0],
                dst_dims_and_offset: [dw, dh, mip_offsets[mip], 0],
            };
            let off = mip * ubo_align;
            self.hiz_u_bytes[off..off + u_size].copy_from_slice(bytemuck::bytes_of(&u));
        }

        let node_bytes = (total_nodes * std::mem::size_of::<[f32; 2]>()).max(16) as u64;
        self.pool.write_bytes(
            device,
            queue,
            "hiz_u",
            &self.hiz_u_bytes,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "ssgi_depth",
            &self.depth_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "hiz_nodes",
            node_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let hiz_gen = self
            .pool
            .generation_hash(&["hiz_u", "ssgi_depth", "hiz_nodes"], &[], &[]);
        let hiz_bgl = &self.hiz_bgl;
        let _ = self.pool.ensure_bind_group_with("hiz_bg", hiz_gen, |v| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hiz_bg"),
                layout: hiz_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: v.buf("hiz_u"),
                            offset: 0,
                            size: wgpu::BufferSize::new(u_size as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: v.buf("ssgi_depth").as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: v.buf("hiz_nodes").as_entire_binding(),
                    },
                ],
            })
        });
        let hiz_bg = self.pool.bind_group("hiz_bg");
        enc.dispatch_dynamic(
            "cs_hiz_init_pass",
            &self.hiz_init_pipe,
            hiz_bg,
            &[0],
            [w.div_ceil(8), h.div_ceil(8), 1],
        );
        for (mip, &(dw, dh)) in mip_dims.iter().enumerate().skip(1) {
            enc.dispatch_dynamic(
                "cs_hiz_downsample_pass",
                &self.hiz_down_pipe,
                hiz_bg,
                &[(mip * ubo_align) as u32],
                [dw.div_ceil(8), dh.div_ceil(8), 1],
            );
        }
        (mip_dims, mip_offsets, total_nodes)
    }

    pub(crate) fn build_hiz(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        depth_ndc: &[f32],
        width: u32,
        height: u32,
    ) -> Result<HiZDepthPyramid, RenderHardwareError> {
        let (w, h) = (width.max(1), height.max(1));
        let mut enc = ComputeEncoderHelper::new(device, "hiz_pyramid_enc");
        let (mip_dims, mip_offsets, total_nodes) =
            self.prepare_and_encode_hiz(device, queue, &mut enc, depth_ndc, w, h);
        let copy_bytes = (total_nodes * std::mem::size_of::<[f32; 2]>()) as u64;
        self.pool.ensure_readback(device, "hiz_rb", copy_bytes);
        enc.copy_buf(
            self.pool.buffer("hiz_nodes"),
            self.pool.buffer("hiz_rb"),
            copy_bytes,
        );
        enc.submit(queue);

        let rb = self.pool.buffer("hiz_rb");
        map_and_wait_read_buffers(device, &[rb])?;
        let mut nodes = Vec::with_capacity(total_nodes);
        copy_mapped_pod_into(rb, total_nodes, &mut nodes)?;
        Ok(HiZDepthPyramid {
            base_width: w,
            base_height: h,
            mip_dims,
            mip_offsets,
            nodes,
            used_hardware_gpu: true,
        })
    }

    pub(crate) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ScreenSpaceGiInput,
    ) -> Result<(ScreenSpaceGiOutput, usize), RenderHardwareError> {
        let t0 = Instant::now();
        let (w, h) = (input.config.width.max(1), input.config.height.max(1));
        let pixel_count = (w as usize).saturating_mul(h as usize);

        let mut enc = ComputeEncoderHelper::new(device, "ssgi_encoder");
        let (mip_dims, mip_offsets, _) =
            self.prepare_and_encode_hiz(device, queue, &mut enc, &input.depth_ndc, w, h);
        let mip_count = mip_dims.len();
        let u = input.to_uniforms(mip_count);

        self.surf_scratch.clear();
        self.surf_scratch
            .resize(pixel_count, ScreenSpaceGiSurface::sky());
        let copy_s = pixel_count.min(input.surfaces.len());
        self.surf_scratch[..copy_s].copy_from_slice(&input.surfaces[..copy_s]);

        self.prev_ssr_scratch.clear();
        self.prev_ssr_scratch.resize(pixel_count, [0.0_f32; 4]);
        let copy_h = pixel_count.min(input.prev_ssr_rgba.len());
        self.prev_ssr_scratch[..copy_h].copy_from_slice(&input.prev_ssr_rgba[..copy_h]);

        self.mip_meta_scratch.clear();
        self.mip_meta_scratch
            .extend(
                mip_dims
                    .iter()
                    .zip(mip_offsets.iter())
                    .map(|(&(mw, mh), &off)| GpuMipMeta {
                        width: mw,
                        height: mh,
                        offset: off,
                        _pad: 0,
                    }),
            );

        let out_bytes = pixel_count * std::mem::size_of::<[f32; 4]>();
        self.pool
            .write_pod(device, queue, "ssgi_u", &u, wgpu::BufferUsages::UNIFORM);
        self.pool.write_slice(
            device,
            queue,
            "ssgi_surf",
            &self.surf_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "ssgi_mip_meta",
            &self.mip_meta_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "ssgi_prev_ssr",
            &self.prev_ssr_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "ssgi_gi_out",
            out_bytes as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "ssgi_raw_ssr",
            out_bytes as u64,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "ssgi_final_ssr",
            out_bytes as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool
            .ensure_readback(device, "ssgi_rb_gi", out_bytes as u64);
        self.pool
            .ensure_readback(device, "ssgi_rb_ssr", out_bytes as u64);

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "ssgi_gi_bg",
            &self.gi_bgl,
            &["ssgi_u", "ssgi_depth", "ssgi_surf", "ssgi_gi_out"],
        );
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "ssgi_ssr_bg",
            &self.ssr_bgl,
            &[
                "ssgi_u",
                "ssgi_depth",
                "ssgi_surf",
                "hiz_nodes",
                "ssgi_mip_meta",
                "ssgi_prev_ssr",
                "ssgi_raw_ssr",
                "ssgi_final_ssr",
            ],
        );

        let (wg_x, wg_y) = (w.div_ceil(8), h.div_ceil(8));
        enc.dispatch(
            "cs_visibility_bitmask_gi_pass",
            &self.gi_pipe,
            self.pool.bind_group("ssgi_gi_bg"),
            [wg_x, wg_y, 1],
        );
        enc.dispatch(
            "cs_hiz_ssr_pass",
            &self.ssr_trace_pipe,
            self.pool.bind_group("ssgi_ssr_bg"),
            [wg_x, wg_y, 1],
        );
        enc.dispatch(
            "cs_ssr_temporal_resolve_pass",
            &self.ssr_resolve_pipe,
            self.pool.bind_group("ssgi_ssr_bg"),
            [wg_x, wg_y, 1],
        );
        enc.copy_buf(
            self.pool.buffer("ssgi_gi_out"),
            self.pool.buffer("ssgi_rb_gi"),
            out_bytes as u64,
        );
        enc.copy_buf(
            self.pool.buffer("ssgi_final_ssr"),
            self.pool.buffer("ssgi_rb_ssr"),
            out_bytes as u64,
        );
        enc.submit(queue);

        let (rb_gi, rb_ssr) = (
            self.pool.buffer("ssgi_rb_gi"),
            self.pool.buffer("ssgi_rb_ssr"),
        );
        map_and_wait_read_buffers(device, &[rb_gi, rb_ssr])?;
        copy_mapped_pod_into(rb_gi, pixel_count, &mut self.gi_vec4_scratch)?;
        let mut ssr_rgba: Vec<[f32; 4]> = Vec::with_capacity(pixel_count);
        copy_mapped_pod_into(rb_ssr, pixel_count, &mut ssr_rgba)?;

        let mut ao = Vec::with_capacity(pixel_count);
        let mut ssil_rgb = Vec::with_capacity(pixel_count);
        let mut combined_indirect_rgb = Vec::with_capacity(pixel_count);
        for (gi, ssr) in self.gi_vec4_scratch.iter().zip(ssr_rgba.iter()) {
            ssil_rgb.push([gi[0], gi[1], gi[2]]);
            ao.push(gi[3]);
            let conf = ssr[3];
            combined_indirect_rgb.push([
                gi[0] + ssr[0] * conf,
                gi[1] + ssr[1] * conf,
                gi[2] + ssr[2] * conf,
            ]);
        }

        Ok((
            ScreenSpaceGiOutput {
                width: w,
                height: h,
                ao,
                ssil_rgb,
                ssr_rgba,
                combined_indirect_rgb,
                dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
                used_hardware_gpu: true,
            },
            mip_count,
        ))
    }
}

/// Execute the full Hi-Z + Visibility-Bitmask GTAO/SSIL + Hi-Z SSR compute pipeline on a live `wgpu::Device`.
///
/// Falls back cleanly to [`evaluate_screen_space_gi_cpu`] when no hardware GPU is present.
pub fn evaluate_screen_space_gi_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    input: &ScreenSpaceGiInput,
) -> Result<ScreenSpaceGiOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(evaluate_screen_space_gi_cpu(input));
    };
    SsgiGpuRunner::new(device, None)
        .run(device, queue, input)
        .map(|(out, _)| out)
}

// ============================================================================
// WGSL Compute Shaders
// ============================================================================

/// WGSL compute shader building a conservative `[min_z, max_z]` Hi-Z depth pyramid.
pub const HIZ_PYRAMID_WGSL: &str = r#"
struct HiZMipUniforms {
    src_dims_and_offset: vec4<u32>,
    dst_dims_and_offset: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: HiZMipUniforms;
@group(0) @binding(1) var<storage, read> depth_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> hiz_nodes: array<vec2<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dst_dims_and_offset.x;
    let h = params.dst_dims_and_offset.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let d = clamp(depth_in[idx], 0.0, 1.0);
    hiz_nodes[params.dst_dims_and_offset.z + idx] = vec2<f32>(d, d);
}

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = params.src_dims_and_offset.x;
    let sh = params.src_dims_and_offset.y;
    let s_off = params.src_dims_and_offset.z;
    let dw = params.dst_dims_and_offset.x;
    let dh = params.dst_dims_and_offset.y;
    let d_off = params.dst_dims_and_offset.z;

    if gid.x >= dw || gid.y >= dh {
        return;
    }

    let sx0 = gid.x * 2u;
    let sx1 = min(sx0 + 1u, sw - 1u);
    let sx2 = select(sx1, sw - 1u, sw > 2u && (sw % 2u) == 1u && gid.x + 1u == dw);

    let sy0 = gid.y * 2u;
    let sy1 = min(sy0 + 1u, sh - 1u);
    let sy2 = select(sy1, sh - 1u, sh > 2u && (sh % 2u) == 1u && gid.y + 1u == dh);

    var min_z = 1.0;
    var max_z = 0.0;

    let ys = array<u32, 3>(sy0, sy1, sy2);
    let xs = array<u32, 3>(sx0, sx1, sx2);
    for (var j = 0u; j < 3u; j = j + 1u) {
        let row = s_off + ys[j] * sw;
        for (var i = 0u; i < 3u; i = i + 1u) {
            let n = hiz_nodes[row + xs[i]];
            min_z = min(min_z, n.x);
            max_z = max(max_z, n.y);
        }
    }

    hiz_nodes[d_off + gid.y * dw + gid.x] = vec2<f32>(min_z, max_z);
}
"#;

/// WGSL compute shader unifying Visibility-Bitmask GTAO and SSIL bounce gathering.
pub const VISIBILITY_BITMASK_GI_WGSL: &str = r#"
struct SsGiUniforms {
    view_mat: mat4x4<f32>,
    proj_mat: mat4x4<f32>,
    inv_proj_mat: mat4x4<f32>,
    inv_view_mat: mat4x4<f32>,
    prev_view_proj_mat: mat4x4<f32>,
    dims_and_samples: vec4<u32>,
    ssr_and_temporal: vec4<u32>,
    camera_and_radius: vec4<f32>,
    gi_params: vec4<f32>,
    ssr_params: vec4<f32>,
    misc_params: vec4<f32>,
};

struct SurfacePixel {
    normal_and_valid: vec4<f32>,
    albedo_and_roughness: vec4<f32>,
    radiance_and_metallic: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsGiUniforms;
@group(0) @binding(1) var<storage, read> depth_ndc: array<f32>;
@group(0) @binding(2) var<storage, read> surfaces: array<SurfacePixel>;
@group(0) @binding(3) var<storage, read_write> out_gi_ao: array<vec4<f32>>;

const PI_F: f32 = 3.14159265359;
const SKY_Z: f32 = 0.99999;

fn hash_u32_01(x: u32, y: u32, frame: u32) -> f32 {
    var h = x * 1597334677u + y * 3812015801u + frame * 2654435761u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

fn bitmask_range(b0: u32, cnt: u32) -> u32 {
    if cnt == 0u || b0 >= 32u {
        return 0u;
    }
    let c = min(cnt, 32u - b0);
    if c >= 32u {
        return 0xFFFFFFFFu << b0;
    }
    return ((1u << c) - 1u) << b0;
}

fn reconstruct_view_pos(uv: vec2<f32>, z_ndc: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let vh = u.inv_proj_mat * vec4<f32>(ndc_x, ndc_y, z_ndc, 1.0);
    if abs(vh.w) > 1e-7 {
        return vh.xyz / vh.w;
    }
    return vec3<f32>(0.0, 0.0, -1.0);
}

fn bit_cos_weight(bit_idx: u32) -> f32 {
    let t0 = (f32(bit_idx) / 32.0 - 0.5) * PI_F;
    let t1 = (f32(bit_idx + 1u) / 32.0 - 0.5) * PI_F;
    return 0.5 * (sin(t1) - sin(t0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_visibility_bitmask_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_and_samples.x;
    let h = u.dims_and_samples.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth_c = depth_ndc[idx];
    let surf_c = surfaces[idx];
    if surf_c.normal_and_valid.w <= 0.5 || depth_c >= SKY_Z {
        out_gi_ao[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let uv_c = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let p_view = reconstruct_view_pos(uv_c, depth_c);
    let v_len = length(p_view);
    if v_len < 1e-6 {
        out_gi_ao[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let v_dir = -p_view / v_len;

    let n_view_raw = (u.view_mat * vec4<f32>(surf_c.normal_and_valid.xyz, 0.0)).xyz;
    let n_len = length(n_view_raw);
    if n_len < 1e-6 {
        out_gi_ao[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let n_view = n_view_raw / n_len;

    let radius_m = u.camera_and_radius.w;
    let thickness_m = u.gi_params.x;
    let ao_power = u.gi_params.y;
    let gi_intensity = u.gi_params.z;
    let slice_count = u.dims_and_samples.z;
    let step_count = u.dims_and_samples.w;

    var radius_uv = 0.25;
    let probe_clip = u.proj_mat * vec4<f32>(p_view + vec3<f32>(radius_m, 0.0, 0.0), 1.0);
    if probe_clip.w > 1e-6 {
        let uv_rx = (probe_clip.x / probe_clip.w) * 0.5 + 0.5;
        radius_uv = clamp(abs(uv_rx - uv_c.x), 2.0 / f32(w), 0.45);
    }

    let frame = u.ssr_and_temporal.z;
    let jitter_phi = hash_u32_01(gid.x, gid.y, frame);
    let jitter_step = hash_u32_01(gid.x ^ 0x9E37u, gid.y ^ 0x7F4Au, frame);

    var ao_sum = 0.0;
    var gi_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    for (var s_idx = 0u; s_idx < slice_count; s_idx = s_idx + 1u) {
        let phi = (f32(s_idx) + jitter_phi) * (PI_F / f32(slice_count));
        let dir_uv = vec2<f32>(cos(phi), sin(phi));

        let p_probe = reconstruct_view_pos(uv_c + dir_uv * vec2<f32>(1.0 / f32(w), 1.0 / f32(h)), depth_c);
        let b_raw = cross(v_dir, p_probe - p_view);
        let b_len = length(b_raw);
        if b_len < 1e-6 {
            continue;
        }
        let b_slice = b_raw / b_len;
        let t_slice = normalize(cross(b_slice, v_dir));

        let n_proj = n_view - b_slice * dot(n_view, b_slice);
        let n_proj_len = length(n_proj);
        if n_proj_len < 1e-5 {
            continue;
        }
        let n_unit = n_proj / n_proj_len;
        let t_hemi = normalize(t_slice * dot(n_unit, v_dir) - v_dir * dot(n_unit, t_slice));

        var bitmask = 0u;
        var slice_occ = 0.0;
        var slice_gi = vec3<f32>(0.0);

        for (var side = 0u; side < 2u; side = side + 1u) {
            let side_sign = select(-1.0, 1.0, side == 0u);
            for (var step_i = 0u; step_i < step_count; step_i = step_i + 1u) {
                let frac = (f32(step_i) + 0.35 + 0.5 * jitter_step) / f32(step_count);
                let s_uv = uv_c + dir_uv * (side_sign * radius_uv * frac);
                if s_uv.x < 0.0 || s_uv.x >= 1.0 || s_uv.y < 0.0 || s_uv.y >= 1.0 {
                    continue;
                }
                let sx = min(u32(s_uv.x * f32(w)), w - 1u);
                let sy = min(u32(s_uv.y * f32(h)), h - 1u);
                if sx == gid.x && sy == gid.y {
                    continue;
                }
                let s_px = sy * w + sx;
                let s_depth = depth_ndc[s_px];
                let s_surf = surfaces[s_px];
                if s_surf.normal_and_valid.w <= 0.5 || s_depth >= SKY_Z {
                    continue;
                }

                let s_view = reconstruct_view_pos(s_uv, s_depth);
                let delta = s_view - p_view;
                let dist = length(delta);
                if dist < 1e-4 || dist > radius_m {
                    continue;
                }

                let d_front = delta / dist;
                let d_back = normalize(s_view - v_dir * thickness_m - p_view);

                let theta_f = atan2(dot(d_front, t_hemi), dot(d_front, n_unit));
                let theta_b = atan2(dot(d_back, t_hemi), dot(d_back, n_unit));
                let lo = max(min(theta_f, theta_b), -PI_F * 0.5);
                let hi = min(max(theta_f, theta_b), PI_F * 0.5);
                if hi <= lo + 1e-5 {
                    continue;
                }

                let b0 = min(u32(floor(clamp((lo + PI_F * 0.5) / PI_F, 0.0, 1.0) * 32.0)), 31u);
                let b1 = u32(ceil(clamp((hi + PI_F * 0.5) / PI_F, 0.0, 1.0) * 32.0));
                let cnt = min(select(0u, b1 - b0, b1 > b0), 32u - b0);
                let sector_mask = bitmask_range(b0, cnt);
                let new_bits = sector_mask & (~bitmask);
                if new_bits == 0u {
                    continue;
                }
                bitmask |= new_bits;

                var sector_cos = 0.0;
                var rem = new_bits;
                while rem != 0u {
                    let b = countTrailingZeros(rem);
                    rem = rem & (rem - 1u);
                    sector_cos += bit_cos_weight(b);
                }

                let ratio = clamp(dist / radius_m, 0.0, 1.0);
                let r2 = 1.0 - ratio * ratio;
                let falloff = r2 * r2;
                slice_occ += sector_cos * falloff;

                let sn_view_raw = (u.view_mat * vec4<f32>(s_surf.normal_and_valid.xyz, 0.0)).xyz;
                let sn_len = length(sn_view_raw);
                var emit_cos = 0.0;
                if sn_len > 1e-6 {
                    emit_cos = max(dot(sn_view_raw / sn_len, -d_front), 0.0);
                }
                slice_gi += s_surf.radiance_and_metallic.xyz * (sector_cos * falloff * emit_cos);
            }
        }

        let slice_ao = clamp(1.0 - slice_occ, 0.0, 1.0);
        ao_sum += n_proj_len * slice_ao;
        gi_sum += slice_gi * n_proj_len;
        weight_sum += n_proj_len;
    }

    if weight_sum <= 1e-6 {
        out_gi_ao[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let ao = pow(clamp(ao_sum / weight_sum, 0.0, 1.0), ao_power);
    let gi = max((gi_sum / weight_sum) * surf_c.albedo_and_roughness.xyz * gi_intensity, vec3<f32>(0.0));
    out_gi_ao[idx] = vec4<f32>(gi, ao);
}
"#;

/// WGSL compute shader performing Hi-Z raymarched SSR with roughness cone tracing
/// and `3x3` temporal variance-clamp history resolution.
pub const HIZ_SSR_WGSL: &str = r#"
struct SsGiUniforms {
    view_mat: mat4x4<f32>,
    proj_mat: mat4x4<f32>,
    inv_proj_mat: mat4x4<f32>,
    inv_view_mat: mat4x4<f32>,
    prev_view_proj_mat: mat4x4<f32>,
    dims_and_samples: vec4<u32>,
    ssr_and_temporal: vec4<u32>,
    camera_and_radius: vec4<f32>,
    gi_params: vec4<f32>,
    ssr_params: vec4<f32>,
    misc_params: vec4<f32>,
};

struct SurfacePixel {
    normal_and_valid: vec4<f32>,
    albedo_and_roughness: vec4<f32>,
    radiance_and_metallic: vec4<f32>,
};

struct MipMeta {
    width: u32,
    height: u32,
    offset: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: SsGiUniforms;
@group(0) @binding(1) var<storage, read> depth_ndc: array<f32>;
@group(0) @binding(2) var<storage, read> surfaces: array<SurfacePixel>;
@group(0) @binding(3) var<storage, read> hiz_nodes: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> mip_meta: array<MipMeta>;
@group(0) @binding(5) var<storage, read> prev_ssr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> raw_ssr: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> final_ssr: array<vec4<f32>>;

const SKY_Z: f32 = 0.99999;

fn reconstruct_view_pos(uv: vec2<f32>, z_ndc: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let vh = u.inv_proj_mat * vec4<f32>(ndc_x, ndc_y, z_ndc, 1.0);
    if abs(vh.w) > 1e-7 {
        return vh.xyz / vh.w;
    }
    return vec3<f32>(0.0, 0.0, -1.0);
}

fn linear_depth_from_ndc(z_ndc: f32) -> f32 {
    let near = u.camera_and_radius.x;
    let far = u.camera_and_radius.y;
    let denom = far - z_ndc * (far - near);
    if abs(denom) > 1e-6 {
        return (near * far) / denom;
    }
    return far;
}

fn sample_cone_radiance(uv: vec2<f32>, cone_radius_px: f32) -> vec3<f32> {
    let w = u.dims_and_samples.x;
    let h = u.dims_and_samples.y;
    let r = clamp(cone_radius_px, 0.0, 6.0);
    if r <= 0.25 {
        let px = min(u32(uv.x * f32(w)), w - 1u);
        let py = min(u32(uv.y * f32(h)), h - 1u);
        return surfaces[py * w + px].radiance_and_metallic.xyz;
    }

    let offsets = array<vec2<f32>, 5>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(r, 0.0),
        vec2<f32>(-r, 0.0),
        vec2<f32>(0.0, r),
        vec2<f32>(0.0, -r)
    );
    let weights = array<f32, 5>(0.4, 0.15, 0.15, 0.15, 0.15);
    var accum = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var i = 0u; i < 5u; i = i + 1u) {
        let suv = uv + vec2<f32>(offsets[i].x / f32(w), offsets[i].y / f32(h));
        if suv.x >= 0.0 && suv.x < 1.0 && suv.y >= 0.0 && suv.y < 1.0 {
            let px = min(u32(suv.x * f32(w)), w - 1u);
            let py = min(u32(suv.y * f32(h)), h - 1u);
            let s = surfaces[py * w + px];
            if s.normal_and_valid.w > 0.5 {
                accum += s.radiance_and_metallic.xyz * weights[i];
                w_sum += weights[i];
            }
        }
    }
    if w_sum > 1e-5 {
        return accum / w_sum;
    }
    return vec3<f32>(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_ssr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_and_samples.x;
    let h = u.dims_and_samples.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth_c = depth_ndc[idx];
    let surf_c = surfaces[idx];
    let roughness = surf_c.albedo_and_roughness.w;
    let ssr_max_roughness = u.ssr_params.y;

    if surf_c.normal_and_valid.w <= 0.5 || depth_c >= SKY_Z || roughness > ssr_max_roughness {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }

    let uv_c = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let p_view = reconstruct_view_pos(uv_c, depth_c);
    let v_len = length(p_view);
    if v_len < 1e-6 {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }
    let v_dir = -p_view / v_len;

    let n_raw = (u.view_mat * vec4<f32>(surf_c.normal_and_valid.xyz, 0.0)).xyz;
    let n_len = length(n_raw);
    if n_len < 1e-6 {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }
    let n_view = n_raw / n_len;
    let r_raw = (-v_dir) - 2.0 * dot(-v_dir, n_view) * n_view;
    let r_len = length(r_raw);
    if r_len < 1e-6 {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }
    let r_view = r_raw / r_len;

    let near = u.camera_and_radius.x;
    let fov_y = u.camera_and_radius.z;
    let max_dist = u.gi_params.w;
    let ssr_thickness = u.ssr_params.x;
    let ssr_intensity = u.ssr_params.z;
    let max_steps = u.ssr_and_temporal.x;
    let max_mip = i32(min(u.ssr_and_temporal.y, 5u));

    let p_start = p_view + n_view * 0.03;
    var ray_len = max_dist;
    if r_view.z > 1e-5 {
        let max_to_near = ((-near * 1.05) - p_start.z) / r_view.z;
        if max_to_near <= 0.02 {
            raw_ssr[idx] = vec4<f32>(0.0);
            return;
        }
        ray_len = min(ray_len, max_to_near);
    }
    let p_end = p_start + r_view * ray_len;

    let c0 = u.proj_mat * vec4<f32>(p_start, 1.0);
    let c1 = u.proj_mat * vec4<f32>(p_end, 1.0);
    if c0.w <= 1e-6 || c1.w <= 1e-6 {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }
    let ndc0 = c0.xyz / c0.w;
    let ndc1 = c1.xyz / c1.w;
    let uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
    let uv1 = vec2<f32>(ndc1.x * 0.5 + 0.5, 0.5 - ndc1.y * 0.5);
    let z0 = ndc0.z;
    let z1 = ndc1.z;
    let duv = uv1 - uv0;
    let dz = z1 - z0;
    let uv_len = length(duv);
    if uv_len < 1e-6 {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }

    let max_dim = f32(max(w, h));
    let texel_step_t = (1.5 / max_dim) / uv_len;
    let min_dt = (0.5 / max_dim) / uv_len;
    var t = min(texel_step_t, 0.95);
    var mip = 0;
    var hit_uv = vec2<f32>(0.0);
    var hit_t = 0.0;
    var found = false;

    for (var iter = 0u; iter < max_steps; iter = iter + 1u) {
        if t >= 1.0 {
            break;
        }
        let pos_uv = uv0 + duv * t;
        let pos_z = z0 + dz * t;
        if pos_uv.x < 0.0 || pos_uv.x >= 1.0 || pos_uv.y < 0.0 || pos_uv.y >= 1.0 || pos_z <= 0.0 || pos_z >= 1.0 {
            break;
        }

        let mip_info = mip_meta[u32(mip)];
        let mw = mip_info.width;
        let mh = mip_info.height;
        let cx = u32(clamp(i32(floor(pos_uv.x * f32(mw))), 0, i32(mw) - 1));
        let cy = u32(clamp(i32(floor(pos_uv.y * f32(mh))), 0, i32(mh) - 1));

        var tx = 2.0;
        if duv.x > 1e-7 {
            tx = ((f32(cx + 1u) / f32(mw)) - uv0.x) / duv.x;
        } else if duv.x < -1e-7 {
            tx = ((f32(cx) / f32(mw)) - uv0.x) / duv.x;
        }

        var ty = 2.0;
        if duv.y > 1e-7 {
            ty = ((f32(cy + 1u) / f32(mh)) - uv0.y) / duv.y;
        } else if duv.y < -1e-7 {
            ty = ((f32(cy) / f32(mh)) - uv0.y) / duv.y;
        }

        let t_exit = min(max(min(tx, ty), t + min_dt), 1.0);
        let z_exit = z0 + dz * t_exit;
        let z_seg_min = min(pos_z, z_exit);
        let z_seg_max = max(pos_z, z_exit);

        let hiz_min_z = hiz_nodes[mip_info.offset + cy * mw + cx].x;
        if z_seg_max < hiz_min_z {
            t = t_exit + 1e-5;
            mip = min(mip + 1, max_mip);
        } else if mip > 0 {
            mip = mip - 1;
        } else {
            if hiz_min_z < SKY_Z {
                let d_surf = linear_depth_from_ndc(hiz_min_z);
                let d_min = linear_depth_from_ndc(z_seg_min);
                let d_max = linear_depth_from_ndc(z_seg_max);
                if d_max >= d_surf - 0.02 && d_min <= d_surf + ssr_thickness {
                    let t_mid = 0.5 * (t + t_exit);
                    hit_uv = uv0 + duv * t_mid;
                    hit_t = t_mid;
                    found = true;
                    break;
                }
            }
            t = t_exit + 1e-5;
        }
    }

    if !found {
        raw_ssr[idx] = vec4<f32>(0.0);
        return;
    }

    let hit_dist = max(hit_t * ray_len, 0.05);
    let hit_px = min(u32(hit_uv.x * f32(w)), w - 1u);
    let hit_py = min(u32(hit_uv.y * f32(h)), h - 1u);
    let hit_z = depth_ndc[hit_py * w + hit_px];
    let hit_linear_depth = max(linear_depth_from_ndc(hit_z), 0.05);

    let cone_half_angle = roughness * roughness * 0.45;
    let cone_radius_world = hit_dist * tan(cone_half_angle);
    let cone_radius_px = cone_radius_world * (f32(h) * 0.5) / (hit_linear_depth * max(tan(fov_y * 0.5), 1e-4));
    let refl_rad = sample_cone_radiance(hit_uv, cone_radius_px);

    let edge_x = clamp(min(hit_uv.x, 1.0 - hit_uv.x) * 8.0, 0.0, 1.0);
    let edge_y = clamp(min(hit_uv.y, 1.0 - hit_uv.y) * 8.0, 0.0, 1.0);
    let rough_fade = clamp(1.0 - (roughness / ssr_max_roughness), 0.0, 1.0);
    let ndotv = clamp(dot(n_view, v_dir), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), surf_c.albedo_and_roughness.xyz, surf_c.radiance_and_metallic.w);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndotv, 5.0);
    let conf = clamp(edge_x * edge_y * rough_fade, 0.0, 1.0);
    let final_rgb = max(refl_rad * fresnel * ssr_intensity, vec3<f32>(0.0));
    raw_ssr[idx] = vec4<f32>(final_rgb, conf);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ssr_temporal_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_and_samples.x;
    let h = u.dims_and_samples.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let cur = raw_ssr[idx];
    if u.ssr_and_temporal.w == 0u {
        final_ssr[idx] = cur;
        return;
    }

    let depth_c = depth_ndc[idx];
    if surfaces[idx].normal_and_valid.w <= 0.5 || depth_c >= SKY_Z {
        final_ssr[idx] = cur;
        return;
    }

    let uv_c = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let p_view = reconstruct_view_pos(uv_c, depth_c);
    let p_world = (u.inv_view_mat * vec4<f32>(p_view, 1.0)).xyz;
    let prev_clip = u.prev_view_proj_mat * vec4<f32>(p_world, 1.0);
    if prev_clip.w <= 1e-6 {
        final_ssr[idx] = cur;
        return;
    }
    let prev_ndc = prev_clip.xyz / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0 {
        final_ssr[idx] = cur;
        return;
    }

    let hx = min(u32(prev_uv.x * f32(w)), w - 1u);
    let hy = min(u32(prev_uv.y * f32(h)), h - 1u);
    let hist = prev_ssr[hy * w + hx];

    var m1 = vec4<f32>(0.0);
    var m2 = vec4<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ny = u32(clamp(i32(gid.y) + dy, 0, i32(h) - 1));
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nx = u32(clamp(i32(gid.x) + dx, 0, i32(w) - 1));
            let s = raw_ssr[ny * w + nx];
            m1 += s;
            m2 += s * s;
        }
    }
    let mean = m1 / 9.0;
    let var_v = max(m2 / 9.0 - mean * mean, vec4<f32>(0.0));
    let sigma = sqrt(var_v);
    let gamma = u.misc_params.x;
    let lo = max(mean - sigma * gamma, vec4<f32>(0.0));
    let hi = mean + sigma * gamma;
    let clamped_hist = clamp(hist, lo, hi);

    let alpha = u.ssr_params.w;
    let blended = cur * (1.0 - alpha) + clamped_hist * alpha;
    final_ssr[idx] = vec4<f32>(max(blended.xyz, vec3<f32>(0.0)), clamp(blended.w, 0.0, 1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn build_corner_room_scene(w: u32, h: u32) -> ScreenSpaceGiInput {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 60.0, w as f32 / h as f32);
        cam.near = 0.1;
        cam.far = 60.0;
        cam.look_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y);

        let mut input = ScreenSpaceGiInput::from_camera(&cam, w, h);
        input.config.slice_count = 4;
        input.config.step_count = 8;
        input.config.radius_m = 3.0;
        input.config.ssr_max_steps = 48;

        let vp = cam.view_projection_matrix();
        for py in 0..h {
            for px in 0..w {
                let ray = cam.viewport_to_ray(
                    Vec2::new(px as f32 + 0.5, py as f32 + 0.5),
                    w as f32,
                    h as f32,
                );
                let idx = (py as usize) * (w as usize) + (px as usize);

                // Raycast against floor y = 0 and glowing back wall z = -2.0
                let mut best_t = f32::INFINITY;
                let mut best_n = Vec3::Y;
                let mut best_alb = Vec3::splat(0.75);
                let mut best_rough = 0.12_f32;
                let mut best_met = 0.8_f32;
                let mut best_rad = Vec3::splat(0.45);

                if ray.direction.y < -1e-4 {
                    let t_floor = -ray.origin.y / ray.direction.y;
                    let hit = ray.origin + ray.direction * t_floor;
                    if t_floor > 0.0 && hit.x.abs() < 6.0 && hit.z > -2.0 && hit.z < 6.0 {
                        best_t = t_floor;
                    }
                }
                if ray.direction.z < -1e-4 {
                    let t_wall = (-2.0 - ray.origin.z) / ray.direction.z;
                    let hit = ray.origin + ray.direction * t_wall;
                    if t_wall > 0.0
                        && t_wall < best_t
                        && hit.x.abs() < 5.0
                        && hit.y >= 0.0
                        && hit.y <= 4.0
                    {
                        best_t = t_wall;
                        best_n = Vec3::Z;
                        best_alb = Vec3::new(0.95, 0.35, 0.12);
                        best_rough = 0.7;
                        best_met = 0.0;
                        best_rad = Vec3::new(3.5, 1.2, 0.3);
                    }
                }

                if best_t.is_finite() {
                    let hit_p = ray.origin + ray.direction * best_t;
                    let clip = vp * Vec4::new(hit_p.x, hit_p.y, hit_p.z, 1.0);
                    let ndc_z = (clip.z / clip.w).clamp(0.0, 1.0);
                    input.depth_ndc[idx] = ndc_z;
                    input.surfaces[idx] = ScreenSpaceGiSurface::opaque(
                        best_n, best_alb, best_rough, best_met, best_rad,
                    );
                }
            }
        }
        input
    }

    #[test]
    fn visibility_bitmask_flat_plane_unoccluded_and_corner_occluded_with_gi_bounce() {
        // 1. Flat open ground plane has AO ~ 1.0 and zero bounce
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 0.01), 60.0, 1.0);
        cam.near = 0.1;
        cam.far = 50.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut flat = ScreenSpaceGiInput::from_camera(&cam, 24, 24);
        flat.config.slice_count = 4;
        flat.config.step_count = 6;
        let vp = cam.view_projection_matrix();
        for py in 0..24 {
            for px in 0..24 {
                let ray =
                    cam.viewport_to_ray(Vec2::new(px as f32 + 0.5, py as f32 + 0.5), 24.0, 24.0);
                let t = -ray.origin.y / ray.direction.y;
                let hp = ray.origin + ray.direction * t;
                let clip = vp * Vec4::new(hp.x, hp.y, hp.z, 1.0);
                let idx = (py * 24 + px) as usize;
                flat.depth_ndc[idx] = clip.z / clip.w;
                flat.surfaces[idx] =
                    ScreenSpaceGiSurface::opaque(Vec3::Y, Vec3::splat(0.8), 0.5, 0.0, Vec3::ONE);
            }
        }
        let flat_out = evaluate_screen_space_gi_cpu(&flat);
        let center_ao = flat_out.ao[12 * 24 + 12];
        assert!(
            center_ao > 0.95,
            "open flat plane should have near-1.0 AO, got {center_ao}"
        );

        // 2. Corner room: floor near glowing wall shows crease AO < 0.85 and warm orange SSIL bounce
        let corner = build_corner_room_scene(32, 32);
        let corner_out = evaluate_screen_space_gi_cpu(&corner);
        let mut min_ao = 1.0_f32;
        let mut max_gi_r = 0.0_f32;
        let mut ssr_hits = 0usize;
        for (i, s) in corner.surfaces.iter().enumerate() {
            if s.normal_and_valid[3] > 0.5 && s.normal_and_valid[1] > 0.9 {
                min_ao = min_ao.min(corner_out.ao[i]);
                max_gi_r = max_gi_r.max(corner_out.ssil_rgb[i][0]);
                if corner_out.ssr_rgba[i][3] > 0.01 && corner_out.ssr_rgba[i][0] > 0.1 {
                    ssr_hits += 1;
                }
            }
        }
        assert!(
            min_ao < 0.85,
            "wall-floor corner must produce crevice AO < 0.85, got {min_ao}"
        );
        assert!(
            max_gi_r > 0.05,
            "emissive wall must inject warm SSIL bounce into floor, got {max_gi_r}"
        );
        assert!(
            ssr_hits > 0,
            "glossy floor must capture Hi-Z SSR reflection from wall"
        );
    }

    #[test]
    fn visibility_bitmask_energy_conservation_furnace_bound() {
        // Surround a center pixel with maximum radiance = 1.0 walls and albedo = 1.0:
        // SSIL bounce cannot exceed radiance_wall * albedo = 1.0 thanks to non-overlapping bitmask!
        let mut scene = build_corner_room_scene(16, 16);
        for s in &mut scene.surfaces {
            if s.normal_and_valid[3] > 0.5 {
                s.albedo_and_roughness[0] = 1.0;
                s.albedo_and_roughness[1] = 1.0;
                s.albedo_and_roughness[2] = 1.0;
                s.radiance_and_metallic[0] = 1.0;
                s.radiance_and_metallic[1] = 1.0;
                s.radiance_and_metallic[2] = 1.0;
            }
        }
        scene.config.gi_intensity = 1.0;
        let out = evaluate_screen_space_gi_cpu(&scene);
        for (i, rgb) in out.ssil_rgb.iter().enumerate() {
            assert!(
                out.ao[i] >= 0.0 && out.ao[i] <= 1.0,
                "AO out of [0,1] at {i}"
            );
            for (ch, &val) in rgb.iter().enumerate() {
                assert!(
                    (0.0..=1.0001).contains(&val),
                    "SSIL energy conservation violated at {i}[{ch}]: {val}"
                );
            }
        }
    }

    #[test]
    fn ssr_temporal_variance_clamp_suppresses_spike_history() {
        let mut scene = build_corner_room_scene(16, 16);
        let n = scene.depth_ndc.len();
        // Inject an extreme outlier spike in previous history
        scene.prev_ssr_rgba = vec![[100.0, 100.0, 100.0, 1.0]; n];
        scene.config.temporal_blend = 0.85;
        scene.config.variance_clamp_gamma = 1.0;

        let out = evaluate_screen_space_gi_cpu(&scene);
        for px in &out.ssr_rgba {
            assert!(
                px[0] < 10.0 && px[1] < 10.0 && px[2] < 10.0,
                "temporal variance clamp must suppress ghost spike, got {px:?}"
            );
        }
    }

    #[test]
    fn wgsl_screen_space_gi_validates_and_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let scene = build_corner_room_scene(32, 32);

        let hiz_cpu = HiZDepthPyramid::build_cpu(&scene.depth_ndc, 32, 32);
        let hiz_gpu = HiZDepthPyramid::build_gpu(Some(&gpu), &scene.depth_ndc, 32, 32)
            .expect("HiZ pyramid build");
        assert_eq!(hiz_cpu.mip_dims, hiz_gpu.mip_dims);
        for (a, b) in hiz_cpu.nodes.iter().zip(hiz_gpu.nodes.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        }

        let cpu_out = evaluate_screen_space_gi_cpu(&scene);
        let gpu_out =
            evaluate_screen_space_gi_gpu(Some(&gpu), &scene).expect("GPU screen-space GI dispatch");

        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
            assert!(hiz_gpu.used_hardware_gpu);
        }

        let mut max_ao_err = 0.0_f32;
        let mut max_gi_err = 0.0_f32;
        let mut max_ssr_err = 0.0_f32;
        for i in 0..cpu_out.ao.len() {
            max_ao_err = max_ao_err.max((cpu_out.ao[i] - gpu_out.ao[i]).abs());
            for ch in 0..3 {
                max_gi_err =
                    max_gi_err.max((cpu_out.ssil_rgb[i][ch] - gpu_out.ssil_rgb[i][ch]).abs());
                max_ssr_err =
                    max_ssr_err.max((cpu_out.ssr_rgba[i][ch] - gpu_out.ssr_rgba[i][ch]).abs());
            }
            max_ssr_err = max_ssr_err.max((cpu_out.ssr_rgba[i][3] - gpu_out.ssr_rgba[i][3]).abs());
        }
        assert!(max_ao_err < 1e-3, "AO parity err={max_ao_err}");
        assert!(max_gi_err < 5e-3, "SSIL parity err={max_gi_err}");
        assert!(max_ssr_err < 5e-3, "SSR parity err={max_ssr_err}");

        // Exercise temporal reprojection + 3x3 variance clamp on GPU & CPU (Frame 1)
        let mut frame1 = scene.clone();
        frame1.config.frame_index = 1;
        frame1.config.temporal_blend = 0.75;
        frame1.prev_ssr_rgba = cpu_out.ssr_rgba.clone();
        let cpu_f1 = evaluate_screen_space_gi_cpu(&frame1);
        let gpu_f1 =
            evaluate_screen_space_gi_gpu(Some(&gpu), &frame1).expect("GPU frame 1 temporal SSGI");
        let mut max_f1_err = 0.0_f32;
        for (a, b) in cpu_f1.ssr_rgba.iter().zip(gpu_f1.ssr_rgba.iter()) {
            for ch in 0..4 {
                max_f1_err = max_f1_err.max((a[ch] - b[ch]).abs());
            }
        }
        assert!(max_f1_err < 5e-3, "temporal SSR parity err={max_f1_err}");
    }
}
