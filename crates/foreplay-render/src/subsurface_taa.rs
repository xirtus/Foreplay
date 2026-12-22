// SPDX-License-Identifier: MPL-2.0
//! Separable Screen-Space Subsurface Scattering & Reactive TAA + RCAS (`MPL-2.0`).
//!
//! `Mirrors SubsurfaceScattering / TemporalAA`
//! (`servers/rendering/renderer_rd/effects/ss_effects.cpp`, `subsurface_scattering.glsl`,
//! `taa.cpp`, Jimenez et al. 2015 Separable SSS, Karis Catmull-Rom TAA + YCoCg clipping,
//! and FidelityFX RCAS sharpening):
//! 1. **Dual-Pass Separable Subsurface Scattering ([`SubsurfaceScattering`], [`SUBSURFACE_SCATTERING_WGSL`]):**
//!    Applies horizontal + vertical Jimenez-style RGB Gaussian diffusion kernels (`Skin`,
//!    `Foliage`, `Wax`, or custom profiles) weighted by linear-depth discontinuity rejection and
//!    follow-surface energy renormalization so silhouette edges never bleed and uniform irradiance
//!    is conserved (`sum(weights) == 1.0` per RGB channel).
//! 2. **Reactive Temporal Anti-Aliasing & Upscaling ([`TemporalAA`], [`TEMPORAL_AA_WGSL`]):**
//!    Combines Halton `(2, 3)` subpixel jitter (`crate::halton_jitter_2_3`), 5-tap Catmull-Rom
//!    bicubic history resampling, `3x3` YCoCg variance AABB clipping, per-pixel reactive mask
//!    blending (for particles/water/transparencies), and a feedback-safe FidelityFX-style RCAS
//!    sharpening pass (`cs_taa_rcas`).

use std::f32::consts::PI;
use std::time::Instant;

use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuAllocMetrics, GpuBufferPool, copy_mapped_pod_into,
    create_compute_bgl, create_compute_pipelines, linearize_depth_ndc, map_and_wait_read_buffers,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use crate::{halton_jitter_2_3, rgb_to_ycocg, ycocg_to_rgb};
use bevy_math::Mat4;
use bytemuck::{Pod, Zeroable};

const SKY_DEPTH_THRESHOLD: f32 = 0.99999;
/// Number of symmetric kernel taps in [`SssProfile`].
pub const SSS_KERNEL_TAPS: usize = 11;

// ============================================================================
// 1. Separable Screen-Space Subsurface Scattering (SSS)
// ============================================================================

/// Built-in physical material subsurface scattering presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SssProfilePreset {
    #[default]
    Skin = 0,
    Foliage = 1,
    Wax = 2,
}

/// 11-tap normalized RGB diffusion profile for dual-pass Separable SSS.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SssProfile {
    /// Each entry is `[r_weight, g_weight, b_weight, offset_mm_normalized]`.
    pub kernel: [[f32; 4]; SSS_KERNEL_TAPS],
}

impl Default for SssProfile {
    fn default() -> Self {
        Self::from_preset(SssProfilePreset::Skin)
    }
}

impl SssProfile {
    /// Construct an energy-conserving 11-tap Separable SSS kernel from per-channel falloff variances (`sigma_mm`).
    #[must_use]
    pub fn from_variances(sigma_rgb_mm: [f32; 3], max_radius_mm: f32) -> Self {
        let offsets_norm = [
            -1.0_f32, -0.75, -0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5, 0.75, 1.0,
        ];
        let mut raw = [[0.0_f32; 4]; SSS_KERNEL_TAPS];
        let mut sums = [0.0_f32; 3];
        let max_r = max_radius_mm.max(0.5);

        for (i, &on) in offsets_norm.iter().enumerate() {
            let d = on * max_r;
            raw[i][3] = on;
            for ch in 0..3 {
                let sig = sigma_rgb_mm[ch].max(0.05);
                let g = (-0.5 * (d * d) / (sig * sig)).exp();
                raw[i][ch] = g;
                sums[ch] += g;
            }
        }
        for entry in &mut raw {
            for ch in 0..3 {
                entry[ch] /= sums[ch].max(1e-6);
            }
        }
        Self { kernel: raw }
    }

    /// Preset diffusion kernel (`Skin`, `Foliage`, or `Wax`).
    /// As [`Self::from_variances`], but only `strength_rgb` of each channel
    /// diffuses; the rest stays on the centre tap (Jimenez's separable SSS
    /// strength). A full-strength kernel replaces every skin pixel with its
    /// blurred neighbourhood, which at portrait range reads as an
    /// out-of-focus face instead of soft skin.
    #[must_use]
    pub fn from_variances_with_strength(
        sigma_rgb_mm: [f32; 3],
        max_radius_mm: f32,
        strength_rgb: [f32; 3],
    ) -> Self {
        let mut profile = Self::from_variances(sigma_rgb_mm, max_radius_mm);
        let centre = SSS_KERNEL_TAPS / 2;
        for ch in 0..3 {
            let s = strength_rgb[ch].clamp(0.0, 1.0);
            for (i, tap) in profile.kernel.iter_mut().enumerate() {
                tap[ch] *= s;
                if i == centre {
                    tap[ch] += 1.0 - s;
                }
            }
        }
        profile
    }

    #[must_use]
    pub fn from_preset(preset: SssProfilePreset) -> Self {
        match preset {
            // Wide dermal red scattering, medium green, tight blue
            SssProfilePreset::Skin => Self::from_variances([2.4, 0.95, 0.42], 6.0),
            // Leaf/foliage chlorophyll green-yellow scattering
            SssProfilePreset::Foliage => Self::from_variances([1.1, 2.3, 0.45], 5.0),
            // Warm translucent candle/wax profile
            SssProfilePreset::Wax => Self::from_variances([2.6, 1.6, 0.8], 7.0),
        }
    }
}

/// Per-pixel input surface sample for [`SubsurfaceScattering`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SssSurfacePixel {
    /// Linear HDR diffuse+irradiance color (`rgba`).
    pub color_hdr: [f32; 4],
    /// `[depth_ndc, sss_strength (0..=1), follow_surface (0..=1), profile_index_f32]`.
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SssSurfacePixel>() == 32);

impl Default for SssSurfacePixel {
    fn default() -> Self {
        Self {
            color_hdr: [0.0; 4],
            params: [1.0, 0.0, 1.0, 0.0],
        }
    }
}

impl SssSurfacePixel {
    /// Construct an active SSS surface pixel.
    #[must_use]
    pub fn active(
        color_hdr: [f32; 4],
        depth_ndc: f32,
        sss_strength: f32,
        profile_index: u32,
    ) -> Self {
        Self {
            color_hdr,
            params: [
                depth_ndc.clamp(0.0, 1.0),
                sss_strength.clamp(0.0, 1.0),
                1.0,
                profile_index as f32,
            ],
        }
    }
}

/// Configuration for [`SubsurfaceScattering`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubsurfaceScatteringConfig {
    pub width: u32,
    pub height: u32,
    pub near: f32,
    pub far: f32,
    pub fov_y_radians: f32,
    /// World scatter width multiplier in millimeters (`6.0..=18.0`).
    pub scatter_width_mm: f32,
    /// Depth discontinuity rejection sharpness (`m^-1`).
    pub depth_falloff: f32,
}

impl Default for SubsurfaceScatteringConfig {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            near: 0.1,
            far: 100.0,
            fov_y_radians: 60.0_f32.to_radians(),
            scatter_width_mm: 12.0,
            depth_falloff: 18.0,
        }
    }
}

/// Scene input for [`SubsurfaceScattering::evaluate_cpu`] / [`SubsurfaceScattering::evaluate_gpu`].
#[derive(Clone, Debug)]
pub struct SubsurfaceScatteringInput {
    pub config: SubsurfaceScatteringConfig,
    pub profiles: Vec<SssProfile>,
    pub pixels: Vec<SssSurfacePixel>,
}

/// Output of dual-pass Separable Subsurface Scattering.
#[derive(Clone, Debug, PartialEq)]
pub struct SubsurfaceScatteringOutput {
    pub width: u32,
    pub height: u32,
    pub scattered_hdr: Vec<[f32; 4]>,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SssUniforms {
    /// `[width, height, profile_count, pass_axis (0=X, 1=Y)]`
    dims_and_pass: [u32; 4],
    /// `[near, far, tan_half_fov_y, scatter_width_m]`
    camera_and_scale: [f32; 4],
    /// `[depth_falloff, 0, 0, 0]`
    misc: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SssUniforms>() == 48);

/// Dual-pass Separable Screen-Space Subsurface Scattering solver.
///
/// `Mirrors SubsurfaceScattering (servers/rendering/renderer_rd/effects/ss_effects.cpp)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SubsurfaceScattering;

impl SubsurfaceScattering {
    #[inline]
    fn linear_depth(z_ndc: f32, near: f32, far: f32) -> f32 {
        linearize_depth_ndc(z_ndc, near, far)
    }

    fn run_axis_pass_cpu(
        src: &[[f32; 4]],
        meta_pixels: &[SssSurfacePixel],
        profiles: &[SssProfile],
        cfg: &SubsurfaceScatteringConfig,
        axis: u32,
    ) -> Vec<[f32; 4]> {
        let w = cfg.width.max(1);
        let h = cfg.height.max(1);
        let near = cfg.near.max(1e-4);
        let far = cfg.far.max(near + 0.1);
        let tan_half_fov = (cfg.fov_y_radians.clamp(0.05, PI - 0.05) * 0.5)
            .tan()
            .max(1e-4);
        let width_m = cfg.scatter_width_mm.max(0.1) * 0.001;
        let depth_falloff = cfg.depth_falloff.max(0.0);

        let mut dst = vec![[0.0_f32; 4]; (w as usize) * (h as usize)];

        for py in 0..h {
            for px in 0..w {
                let idx = (py as usize) * (w as usize) + (px as usize);
                let center_col = src[idx];
                let p_meta = meta_pixels[idx];
                let z_c = p_meta.params[0];
                let strength = p_meta.params[1].clamp(0.0, 1.0);
                if strength <= 1e-4 || z_c >= SKY_DEPTH_THRESHOLD {
                    dst[idx] = center_col;
                    continue;
                }

                let prof_idx = (p_meta.params[3] as usize).min(profiles.len().saturating_sub(1));
                let profile = &profiles[prof_idx];
                let follow_surface = p_meta.params[2].clamp(0.0, 1.0);
                let d_c = Self::linear_depth(z_c, near, far).max(0.05);

                // World-to-UV scatter radius at linear depth d_c
                let step_uv = (width_m * strength) / (2.0 * d_c * tan_half_fov);
                let step_px = step_uv * if axis == 0 { w as f32 } else { h as f32 };

                let mut accum = [0.0_f32; 3];
                let mut missing_w = [0.0_f32; 3];

                for tap in &profile.kernel {
                    let off_px = tap[3] * step_px;
                    let sx_f = px as f32 + if axis == 0 { off_px } else { 0.0 };
                    let sy_f = py as f32 + if axis == 1 { off_px } else { 0.0 };
                    let sx = (sx_f.round() as i32).clamp(0, w as i32 - 1) as u32;
                    let sy = (sy_f.round() as i32).clamp(0, h as i32 - 1) as u32;
                    let s_idx = (sy as usize) * (w as usize) + (sx as usize);
                    let s_col = src[s_idx];
                    let s_meta = meta_pixels[s_idx];

                    let d_s = Self::linear_depth(s_meta.params[0], near, far);
                    let same_prof = if (s_meta.params[3] as u32) == (p_meta.params[3] as u32)
                        && s_meta.params[1] > 1e-4
                    {
                        1.0
                    } else {
                        0.0
                    };
                    let dw =
                        (-((d_s - d_c).abs() * depth_falloff * follow_surface)).exp() * same_prof;
                    for ch in 0..3 {
                        let w_eff = tap[ch] * dw;
                        accum[ch] += s_col[ch] * w_eff;
                        missing_w[ch] += tap[ch] * (1.0 - dw);
                    }
                }

                for ch in 0..3 {
                    accum[ch] += center_col[ch] * missing_w[ch];
                }
                dst[idx] = [
                    accum[0].max(0.0),
                    accum[1].max(0.0),
                    accum[2].max(0.0),
                    center_col[3],
                ];
            }
        }
        dst
    }

    /// Execute dual-pass Separable SSS on the CPU.
    #[must_use]
    pub fn evaluate_cpu(input: &SubsurfaceScatteringInput) -> SubsurfaceScatteringOutput {
        let t0 = Instant::now();
        let w = input.config.width.max(1);
        let h = input.config.height.max(1);
        let count = (w as usize) * (h as usize);
        let profiles = if input.profiles.is_empty() {
            vec![SssProfile::default()]
        } else {
            input.profiles.clone()
        };
        let mut pixels = vec![SssSurfacePixel::default(); count];
        let copy_n = count.min(input.pixels.len());
        pixels[..copy_n].copy_from_slice(&input.pixels[..copy_n]);

        let src_colors: Vec<[f32; 4]> = pixels.iter().map(|p| p.color_hdr).collect();
        let pass_x = Self::run_axis_pass_cpu(&src_colors, &pixels, &profiles, &input.config, 0);
        let pass_y = Self::run_axis_pass_cpu(&pass_x, &pixels, &profiles, &input.config, 1);

        SubsurfaceScatteringOutput {
            width: w,
            height: h,
            scattered_hdr: pass_y,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: false,
        }
    }

    /// Execute dual-pass Separable SSS (`SUBSURFACE_SCATTERING_WGSL`) on a live `wgpu::Device`.
    ///
    /// Falls back cleanly to [`Self::evaluate_cpu`] if no hardware device is available.
    pub fn evaluate_gpu(
        device_wrap: Option<&WgpuRenderDevice>,
        input: &SubsurfaceScatteringInput,
    ) -> Result<SubsurfaceScatteringOutput, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            return Ok(Self::evaluate_cpu(input));
        };
        SssGpuRunner::new(device, None).run(device, queue, input)
    }
}

/// Reusable cached GPU runner for dual-pass Separable SSS (0 GPU allocs in steady state).
#[derive(Debug)]
pub(crate) struct SssGpuRunner {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    pixels_scratch: Vec<SssSurfacePixel>,
    src_colors_scratch: Vec<[f32; 4]>,
}

impl SssGpuRunner {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "sss_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
            ],
        );
        let pipe = create_compute_pipelines(
            device,
            "subsurface_scattering_wgsl",
            SUBSURFACE_SCATTERING_WGSL,
            &bgl,
            &["cs_sss_separable"],
            cache,
        )
        .pop()
        .expect("sss pipe");
        Self {
            bgl,
            pipe,
            pool: GpuBufferPool::new(),
            pixels_scratch: Vec::new(),
            src_colors_scratch: Vec::new(),
        }
    }

    pub(crate) fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    pub(crate) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &SubsurfaceScatteringInput,
    ) -> Result<SubsurfaceScatteringOutput, RenderHardwareError> {
        let t0 = Instant::now();
        let (w, h) = (input.config.width.max(1), input.config.height.max(1));
        let count = (w as usize) * (h as usize);
        let dummy_prof = [SssProfile::default()];
        let profiles: &[SssProfile] = if input.profiles.is_empty() {
            &dummy_prof
        } else {
            &input.profiles
        };

        self.pixels_scratch.clear();
        self.pixels_scratch
            .resize(count, SssSurfacePixel::default());
        let copy_n = count.min(input.pixels.len());
        self.pixels_scratch[..copy_n].copy_from_slice(&input.pixels[..copy_n]);
        self.src_colors_scratch.clear();
        self.src_colors_scratch
            .extend(self.pixels_scratch.iter().map(|p| p.color_hdr));

        let near = input.config.near.max(1e-4);
        let far = input.config.far.max(near + 0.1);
        let tan_half = (input.config.fov_y_radians.clamp(0.05, PI - 0.05) * 0.5)
            .tan()
            .max(1e-4);
        let width_m = input.config.scatter_width_mm.max(0.1) * 0.001;
        let u_x = SssUniforms {
            dims_and_pass: [w, h, profiles.len() as u32, 0],
            camera_and_scale: [near, far, tan_half, width_m],
            misc: [input.config.depth_falloff.max(0.0), 0.0, 0.0, 0.0],
        };
        let u_y = SssUniforms {
            dims_and_pass: [w, h, profiles.len() as u32, 1],
            ..u_x
        };

        let copy_len = count * std::mem::size_of::<[f32; 4]>();
        self.pool
            .write_pod(device, queue, "sss_ux", &u_x, wgpu::BufferUsages::UNIFORM);
        self.pool
            .write_pod(device, queue, "sss_uy", &u_y, wgpu::BufferUsages::UNIFORM);
        self.pool.write_slice(
            device,
            queue,
            "sss_meta",
            &self.pixels_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "sss_prof",
            profiles,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "sss_src",
            &self.src_colors_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "sss_mid",
            copy_len as u64,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "sss_out",
            copy_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_readback(device, "sss_rb", copy_len as u64);

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "sss_bg_x",
            &self.bgl,
            &["sss_ux", "sss_meta", "sss_prof", "sss_src", "sss_mid"],
        );
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "sss_bg_y",
            &self.bgl,
            &["sss_uy", "sss_meta", "sss_prof", "sss_mid", "sss_out"],
        );

        let (wg_x, wg_y) = (w.div_ceil(8), h.div_ceil(8));
        let mut enc = ComputeEncoderHelper::new(device, "sss_enc");
        enc.dispatch(
            "cs_sss_horiz",
            &self.pipe,
            self.pool.bind_group("sss_bg_x"),
            [wg_x, wg_y, 1],
        );
        enc.dispatch(
            "cs_sss_vert",
            &self.pipe,
            self.pool.bind_group("sss_bg_y"),
            [wg_x, wg_y, 1],
        );
        enc.copy_buf(
            self.pool.buffer("sss_out"),
            self.pool.buffer("sss_rb"),
            copy_len as u64,
        );
        enc.submit(queue);

        let rb = self.pool.buffer("sss_rb");
        map_and_wait_read_buffers(device, &[rb])?;
        let mut scattered_hdr = Vec::with_capacity(count);
        copy_mapped_pod_into(rb, count, &mut scattered_hdr)?;

        Ok(SubsurfaceScatteringOutput {
            width: w,
            height: h,
            scattered_hdr,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

// ============================================================================
// 2. Temporal Anti-Aliasing & Reactive Upscaling + RCAS
// ============================================================================

/// Configuration for [`TemporalAA`] supporting native 1:1 TAA and temporal upscaling.
///
/// `Mirrors TemporalAA / FSR2-style Reactive Mask + RCAS (servers/rendering/renderer_rd/effects/taa.cpp)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalAaConfig {
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    /// `3x3` YCoCg neighborhood standard-deviation multiplier (`gamma`, `1.0..=1.5`).
    pub variance_clip_gamma: f32,
    /// Base current-frame blend weight when `reactive_mask == 0.0` (`0.05..=0.25`).
    pub base_blend_alpha: f32,
    /// FidelityFX-style RCAS edge-adaptive sharpening strength in `[0.0, 1.0]`.
    pub rcas_sharpness: f32,
    /// Frame index selecting Halton `(2, 3)` camera subpixel jitter.
    pub frame_index: u32,
}

impl Default for TemporalAaConfig {
    fn default() -> Self {
        Self {
            render_width: 64,
            render_height: 64,
            output_width: 64,
            output_height: 64,
            variance_clip_gamma: 1.25,
            base_blend_alpha: 0.12,
            rcas_sharpness: 0.6,
            frame_index: 0,
        }
    }
}

impl TemporalAaConfig {
    /// Halton `(2, 3)` subpixel camera jitter offset in `(-0.5, +0.5)` render pixels.
    #[must_use]
    pub fn jitter_offset_px(&self) -> [f32; 2] {
        halton_jitter_2_3(self.frame_index)
    }

    /// Apply Halton `(2, 3)` subpixel jitter directly to a perspective projection matrix.
    #[must_use]
    pub fn jitter_projection_matrix(&self, proj: Mat4) -> Mat4 {
        let [jx, jy] = self.jitter_offset_px();
        let mut cols = proj.to_cols_array_2d();
        cols[2][0] += (2.0 * jx) / (self.render_width.max(1) as f32);
        cols[2][1] += (-2.0 * jy) / (self.render_height.max(1) as f32);
        Mat4::from_cols_array_2d(&cols)
    }
}

/// Complete frame input for [`TemporalAA::resolve_cpu`] / [`TemporalAA::resolve_gpu`].
#[derive(Clone, Debug)]
pub struct TemporalAaInput {
    pub config: TemporalAaConfig,
    /// Current-frame jittered HDR color buffer (`render_width * render_height`).
    pub current_color_hdr: Vec<[f32; 4]>,
    /// Per-render-pixel screen-space UV motion vector `[du, dv]` (`cur_uv - prev_uv`).
    pub motion_uv: Vec<[f32; 2]>,
    /// Per-render-pixel reactive weight in `[0.0, 1.0]` boosting current-frame responsiveness.
    pub reactive_mask: Vec<f32>,
    /// Previous-frame pre-RCAS resolved HDR color buffer (`output_width * output_height`).
    pub history_color_hdr: Vec<[f32; 4]>,
}

/// Output of [`TemporalAA`] containing both pre-RCAS temporal history and sharpened RCAS output.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalAaOutput {
    pub output_width: u32,
    pub output_height: u32,
    /// Unsharpened temporally resolved buffer to persist as next frame's `history_color_hdr`.
    pub resolved_pre_rcas: Vec<[f32; 4]>,
    /// Contrast-adaptive sharpened HDR frame after RCAS pass.
    pub final_rcas: Vec<[f32; 4]>,
    pub jitter_px: [f32; 2],
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct TaaUniforms {
    /// `[render_w, render_h, output_w, output_h]`
    dims: [u32; 4],
    /// `[has_history (0/1), frame_index, 0, 0]`
    flags: [u32; 4],
    /// `[jitter_x_px, jitter_y_px, variance_clip_gamma, base_blend_alpha]`
    taa_params: [f32; 4],
    /// `[rcas_sharpness, 0, 0, 0]`
    rcas_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TaaUniforms>() == 64);

/// Temporal Anti-Aliasing with 5-tap Catmull-Rom history, YCoCg clipping, reactive mask,
/// and FidelityFX-style RCAS sharpening.
#[derive(Clone, Copy, Debug, Default)]
pub struct TemporalAA;

impl TemporalAA {
    /// Sample an HDR buffer at `uv` using Karis 5-tap reduced Catmull-Rom bicubic filtering.
    #[must_use]
    pub fn sample_catmull_rom_5tap(
        buf: &[[f32; 4]],
        width: u32,
        height: u32,
        uv: [f32; 2],
    ) -> [f32; 4] {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let sample_pos = [uv[0].clamp(0.0, 1.0) * w, uv[1].clamp(0.0, 1.0) * h];
        let tc = [
            (sample_pos[0] - 0.5).floor() + 0.5,
            (sample_pos[1] - 0.5).floor() + 0.5,
        ];
        let f = [sample_pos[0] - tc[0], sample_pos[1] - tc[1]];
        let f2 = [f[0] * f[0], f[1] * f[1]];

        let w0 = [
            f[0] * (-0.5 + f[0] * (1.0 - 0.5 * f[0])),
            f[1] * (-0.5 + f[1] * (1.0 - 0.5 * f[1])),
        ];
        let w1 = [
            1.0 + f2[0] * (-2.5 + 1.5 * f[0]),
            1.0 + f2[1] * (-2.5 + 1.5 * f[1]),
        ];
        let w2 = [
            f[0] * (0.5 + f[0] * (2.0 - 1.5 * f[0])),
            f[1] * (0.5 + f[1] * (2.0 - 1.5 * f[1])),
        ];
        let w3 = [f2[0] * (-0.5 + 0.5 * f[0]), f2[1] * (-0.5 + 0.5 * f[1])];

        let w12 = [w1[0] + w2[0], w1[1] + w2[1]];
        let off12 = [w2[0] / w12[0].max(1e-5), w2[1] / w12[1].max(1e-5)];

        let tc0 = [(tc[0] - 1.0) / w, (tc[1] - 1.0) / h];
        let tc3 = [(tc[0] + 2.0) / w, (tc[1] + 2.0) / h];
        let tc12 = [(tc[0] + off12[0]) / w, (tc[1] + off12[1]) / h];

        let s_bilinear = |u: f32, v: f32| -> [f32; 4] {
            let fx = (u.clamp(0.0, 1.0) * w - 0.5).clamp(0.0, w - 1.0);
            let fy = (v.clamp(0.0, 1.0) * h - 0.5).clamp(0.0, h - 1.0);
            let x0 = fx.floor() as u32;
            let y0 = fy.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let r = |x: u32, y: u32| buf[(y as usize) * (width as usize) + (x as usize)];
            let c00 = r(x0, y0);
            let c10 = r(x1, y0);
            let c01 = r(x0, y1);
            let c11 = r(x1, y1);
            let mut out = [0.0; 4];
            for ch in 0..4 {
                let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
                let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
                out[ch] = top + (bot - top) * ty;
            }
            out
        };

        let taps = [
            (s_bilinear(tc12[0], tc0[1]), w12[0] * w0[1]),
            (s_bilinear(tc0[0], tc12[1]), w0[0] * w12[1]),
            (s_bilinear(tc12[0], tc12[1]), w12[0] * w12[1]),
            (s_bilinear(tc3[0], tc12[1]), w3[0] * w12[1]),
            (s_bilinear(tc12[0], tc3[1]), w12[0] * w3[1]),
        ];
        let mut accum = [0.0_f32; 4];
        let mut w_sum = 0.0_f32;
        for (c, wt) in taps {
            for ch in 0..4 {
                accum[ch] += c[ch] * wt;
            }
            w_sum += wt;
        }
        let inv = 1.0 / w_sum.max(1e-5);
        [
            (accum[0] * inv).max(0.0),
            (accum[1] * inv).max(0.0),
            (accum[2] * inv).max(0.0),
            (accum[3] * inv).clamp(0.0, 1.0),
        ]
    }

    #[inline]
    fn rcas_luma(rgb: [f32; 4]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    /// Resolve TAA + reactive mask + FidelityFX-style RCAS sharpening on CPU.
    #[must_use]
    pub fn resolve_cpu(input: &TemporalAaInput) -> TemporalAaOutput {
        let t0 = Instant::now();
        let cfg = &input.config;
        let rw = cfg.render_width.max(1);
        let rh = cfg.render_height.max(1);
        let ow = cfg.output_width.max(1);
        let oh = cfg.output_height.max(1);
        let out_count = (ow as usize) * (oh as usize);
        let ren_count = (rw as usize) * (rh as usize);

        let jitter = cfg.jitter_offset_px();
        let has_history = input.history_color_hdr.len() >= out_count;

        let mut cur_buf = vec![[0.0_f32; 4]; ren_count];
        let copy_c = ren_count.min(input.current_color_hdr.len());
        cur_buf[..copy_c].copy_from_slice(&input.current_color_hdr[..copy_c]);

        let mut resolved_pre_rcas = vec![[0.0_f32; 4]; out_count];
        let gamma = cfg.variance_clip_gamma.clamp(0.25, 3.0);
        let base_alpha = cfg.base_blend_alpha.clamp(0.02, 1.0);

        for oy in 0..oh {
            for ox in 0..ow {
                let out_idx = (oy as usize) * (ow as usize) + (ox as usize);
                let out_uv = [(ox as f32 + 0.5) / ow as f32, (oy as f32 + 0.5) / oh as f32];

                // Map output UV to unjittered render coordinates
                let r_fx = (out_uv[0] * rw as f32 - 0.5 - jitter[0]).clamp(0.0, (rw - 1) as f32);
                let r_fy = (out_uv[1] * rh as f32 - 0.5 - jitter[1]).clamp(0.0, (rh - 1) as f32);
                let rx = (r_fx.round() as u32).min(rw - 1);
                let ry = (r_fy.round() as u32).min(rh - 1);
                let r_idx = (ry as usize) * (rw as usize) + (rx as usize);

                // Bilinear sample current frame at unjittered coordinate
                let x0 = r_fx.floor() as u32;
                let y0 = r_fy.floor() as u32;
                let x1 = (x0 + 1).min(rw - 1);
                let y1 = (y0 + 1).min(rh - 1);
                let tx = r_fx - x0 as f32;
                let ty = r_fy - y0 as f32;
                let c00 = cur_buf[(y0 as usize) * (rw as usize) + (x0 as usize)];
                let c10 = cur_buf[(y0 as usize) * (rw as usize) + (x1 as usize)];
                let c01 = cur_buf[(y1 as usize) * (rw as usize) + (x0 as usize)];
                let c11 = cur_buf[(y1 as usize) * (rw as usize) + (x1 as usize)];
                let mut cur_col = [0.0_f32; 4];
                for ch in 0..4 {
                    let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
                    let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
                    cur_col[ch] = (top + (bot - top) * ty).max(0.0);
                }

                if !has_history {
                    resolved_pre_rcas[out_idx] = cur_col;
                    continue;
                }

                let mot = input.motion_uv.get(r_idx).copied().unwrap_or([0.0, 0.0]);
                let prev_uv = [out_uv[0] - mot[0], out_uv[1] - mot[1]];
                if prev_uv[0] < 0.0 || prev_uv[0] >= 1.0 || prev_uv[1] < 0.0 || prev_uv[1] >= 1.0 {
                    resolved_pre_rcas[out_idx] = cur_col;
                    continue;
                }

                let hist = Self::sample_catmull_rom_5tap(&input.history_color_hdr, ow, oh, prev_uv);

                // 3x3 YCoCg variance clipping around (rx, ry)
                let mut m1 = [0.0_f32; 3];
                let mut m2 = [0.0_f32; 3];
                for dy in -1_i32..=1 {
                    let ny = (ry as i32 + dy).clamp(0, rh as i32 - 1) as u32;
                    for dx in -1_i32..=1 {
                        let nx = (rx as i32 + dx).clamp(0, rw as i32 - 1) as u32;
                        let s = cur_buf[(ny as usize) * (rw as usize) + (nx as usize)];
                        let yc = rgb_to_ycocg([s[0], s[1], s[2]]);
                        for c in 0..3 {
                            m1[c] += yc[c];
                            m2[c] += yc[c] * yc[c];
                        }
                    }
                }
                let mut mean = [0.0_f32; 3];
                let mut sigma = [0.0_f32; 3];
                for c in 0..3 {
                    mean[c] = m1[c] / 9.0;
                    sigma[c] = (m2[c] / 9.0 - mean[c] * mean[c]).max(0.0).sqrt();
                }

                let hist_yc = rgb_to_ycocg([hist[0], hist[1], hist[2]]);
                let mut clipped_yc = [0.0_f32; 3];
                for c in 0..3 {
                    let lo = mean[c] - gamma * sigma[c];
                    let hi = mean[c] + gamma * sigma[c];
                    clipped_yc[c] = hist_yc[c].clamp(lo, hi);
                }
                let clipped_rgb = ycocg_to_rgb(clipped_yc);

                let reactive = input
                    .reactive_mask
                    .get(r_idx)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                let alpha = base_alpha + (1.0 - base_alpha) * reactive;

                resolved_pre_rcas[out_idx] = [
                    (clipped_rgb[0].max(0.0) * (1.0 - alpha) + cur_col[0] * alpha).max(0.0),
                    (clipped_rgb[1].max(0.0) * (1.0 - alpha) + cur_col[1] * alpha).max(0.0),
                    (clipped_rgb[2].max(0.0) * (1.0 - alpha) + cur_col[2] * alpha).max(0.0),
                    cur_col[3],
                ];
            }
        }

        // Pass 2: FidelityFX-style RCAS sharpening
        let sharp = cfg.rcas_sharpness.clamp(0.0, 1.0);
        let mut final_rcas = vec![[0.0_f32; 4]; out_count];
        for oy in 0..oh {
            for ox in 0..ow {
                let idx = (oy as usize) * (ow as usize) + (ox as usize);
                let c = resolved_pre_rcas[idx];
                if sharp <= 1e-4 {
                    final_rcas[idx] = c;
                    continue;
                }
                let n = resolved_pre_rcas
                    [(oy.saturating_sub(1) as usize) * (ow as usize) + (ox as usize)];
                let s = resolved_pre_rcas
                    [((oy + 1).min(oh - 1) as usize) * (ow as usize) + (ox as usize)];
                let w_px = resolved_pre_rcas
                    [(oy as usize) * (ow as usize) + (ox.saturating_sub(1) as usize)];
                let e = resolved_pre_rcas
                    [(oy as usize) * (ow as usize) + ((ox + 1).min(ow - 1) as usize)];

                let lc = Self::rcas_luma(c);
                let ln = Self::rcas_luma(n);
                let ls = Self::rcas_luma(s);
                let lw = Self::rcas_luma(w_px);
                let le = Self::rcas_luma(e);

                let mn4 = ln.min(ls).min(lw).min(le);
                let mx4 = ln.max(ls).max(lw).max(le);
                let mn = mn4.min(lc);
                let mx = mx4.max(lc);

                let hit_min = mn / (4.0 * mx4).max(1e-5);
                let hit_max = (1.0 - mx) / (4.0 * mn4 - 4.0).min(-1e-5);
                let lobe = (-hit_min.max(hit_max)).clamp(-0.1875, 0.0) * sharp;
                let norm = 1.0 / (1.0 + 4.0 * lobe);

                let mut out = [0.0_f32; 4];
                for ch in 0..3 {
                    let sum = c[ch] + (n[ch] + s[ch] + w_px[ch] + e[ch]) * lobe;
                    out[ch] = (sum * norm).max(0.0);
                }
                out[3] = c[3];
                final_rcas[idx] = out;
            }
        }

        TemporalAaOutput {
            output_width: ow,
            output_height: oh,
            resolved_pre_rcas,
            final_rcas,
            jitter_px: jitter,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: false,
        }
    }

    /// Execute the 2-pass Reactive TAA + RCAS compute pipeline (`TEMPORAL_AA_WGSL`) on a live `wgpu::Device`.
    ///
    /// Falls back cleanly to [`Self::resolve_cpu`] if no hardware device is available.
    pub fn resolve_gpu(
        device_wrap: Option<&WgpuRenderDevice>,
        input: &TemporalAaInput,
    ) -> Result<TemporalAaOutput, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            return Ok(Self::resolve_cpu(input));
        };
        TaaGpuRunner::new(device, None).run(device, queue, input)
    }
}

/// Reusable cached GPU runner for 2-pass Reactive TAA + RCAS (0 GPU allocs in steady state).
#[derive(Debug)]
pub(crate) struct TaaGpuRunner {
    bgl: wgpu::BindGroupLayout,
    resolve_pipe: wgpu::ComputePipeline,
    rcas_pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    cur_scratch: Vec<[f32; 4]>,
    mot_scratch: Vec<[f32; 2]>,
    react_scratch: Vec<f32>,
    hist_scratch: Vec<[f32; 4]>,
}

impl TaaGpuRunner {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "taa_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let mut pipes = create_compute_pipelines(
            device,
            "temporal_aa_wgsl",
            TEMPORAL_AA_WGSL,
            &bgl,
            &["cs_taa_resolve", "cs_taa_rcas"],
            cache,
        );
        let rcas_pipe = pipes.pop().expect("rcas");
        let resolve_pipe = pipes.pop().expect("resolve");
        Self {
            bgl,
            resolve_pipe,
            rcas_pipe,
            pool: GpuBufferPool::new(),
            cur_scratch: Vec::new(),
            mot_scratch: Vec::new(),
            react_scratch: Vec::new(),
            hist_scratch: Vec::new(),
        }
    }

    pub(crate) fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    pub(crate) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &TemporalAaInput,
    ) -> Result<TemporalAaOutput, RenderHardwareError> {
        let t0 = Instant::now();
        let cfg = &input.config;
        let (rw, rh) = (cfg.render_width.max(1), cfg.render_height.max(1));
        let (ow, oh) = (cfg.output_width.max(1), cfg.output_height.max(1));
        let ren_count = (rw as usize) * (rh as usize);
        let out_count = (ow as usize) * (oh as usize);

        let jitter = cfg.jitter_offset_px();
        let has_history = u32::from(input.history_color_hdr.len() >= out_count);

        self.cur_scratch.clear();
        self.cur_scratch.resize(ren_count, [0.0_f32; 4]);
        let copy_c = ren_count.min(input.current_color_hdr.len());
        self.cur_scratch[..copy_c].copy_from_slice(&input.current_color_hdr[..copy_c]);

        self.mot_scratch.clear();
        self.mot_scratch.resize(ren_count, [0.0_f32; 2]);
        let copy_m = ren_count.min(input.motion_uv.len());
        self.mot_scratch[..copy_m].copy_from_slice(&input.motion_uv[..copy_m]);

        self.react_scratch.clear();
        self.react_scratch.resize(ren_count, 0.0_f32);
        let copy_r = ren_count.min(input.reactive_mask.len());
        self.react_scratch[..copy_r].copy_from_slice(&input.reactive_mask[..copy_r]);

        let hist_slice: &[[f32; 4]] = if has_history == 1 {
            &input.history_color_hdr[..out_count]
        } else {
            self.hist_scratch.clear();
            self.hist_scratch.resize(out_count, [0.0_f32; 4]);
            &self.hist_scratch
        };

        let u = TaaUniforms {
            dims: [rw, rh, ow, oh],
            flags: [has_history, cfg.frame_index, 0, 0],
            taa_params: [
                jitter[0],
                jitter[1],
                cfg.variance_clip_gamma.clamp(0.25, 3.0),
                cfg.base_blend_alpha.clamp(0.02, 1.0),
            ],
            rcas_params: [cfg.rcas_sharpness.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
        };

        let copy_len = out_count * std::mem::size_of::<[f32; 4]>();
        self.pool
            .write_pod(device, queue, "taa_u", &u, wgpu::BufferUsages::UNIFORM);
        self.pool.write_slice(
            device,
            queue,
            "taa_cur",
            &self.cur_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "taa_mot",
            &self.mot_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "taa_react",
            &self.react_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "taa_hist",
            hist_slice,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "taa_pre",
            copy_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "taa_rcas",
            copy_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool
            .ensure_readback(device, "taa_rb_pre", copy_len as u64);
        self.pool
            .ensure_readback(device, "taa_rb_rcas", copy_len as u64);

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "taa_bg",
            &self.bgl,
            &[
                "taa_u",
                "taa_cur",
                "taa_mot",
                "taa_react",
                "taa_hist",
                "taa_pre",
                "taa_rcas",
            ],
        );
        let bg = self.pool.bind_group("taa_bg");

        let (wg_x, wg_y) = (ow.div_ceil(8), oh.div_ceil(8));
        let mut enc = ComputeEncoderHelper::new(device, "taa_enc");
        enc.dispatch(
            "cs_taa_resolve_pass",
            &self.resolve_pipe,
            bg,
            [wg_x, wg_y, 1],
        );
        enc.dispatch("cs_taa_rcas_pass", &self.rcas_pipe, bg, [wg_x, wg_y, 1]);
        enc.copy_buf(
            self.pool.buffer("taa_pre"),
            self.pool.buffer("taa_rb_pre"),
            copy_len as u64,
        );
        enc.copy_buf(
            self.pool.buffer("taa_rcas"),
            self.pool.buffer("taa_rb_rcas"),
            copy_len as u64,
        );
        enc.submit(queue);

        let (rb_pre, rb_rcas) = (
            self.pool.buffer("taa_rb_pre"),
            self.pool.buffer("taa_rb_rcas"),
        );
        map_and_wait_read_buffers(device, &[rb_pre, rb_rcas])?;
        let mut resolved_pre_rcas = Vec::with_capacity(out_count);
        let mut final_rcas = Vec::with_capacity(out_count);
        copy_mapped_pod_into(rb_pre, out_count, &mut resolved_pre_rcas)?;
        copy_mapped_pod_into(rb_rcas, out_count, &mut final_rcas)?;

        Ok(TemporalAaOutput {
            output_width: ow,
            output_height: oh,
            resolved_pre_rcas,
            final_rcas,
            jitter_px: jitter,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

/// WGSL compute shader for dual-pass Separable Screen-Space Subsurface Scattering.
pub const SUBSURFACE_SCATTERING_WGSL: &str = r#"
struct SssUniforms {
    dims_and_pass: vec4<u32>,
    camera_and_scale: vec4<f32>,
    misc: vec4<f32>,
};

struct SssSurfacePixel {
    color_hdr: vec4<f32>,
    params: vec4<f32>,
};

struct SssProfile {
    kernel: array<vec4<f32>, 11>,
};

@group(0) @binding(0) var<uniform> u: SssUniforms;
@group(0) @binding(1) var<storage, read> meta_pixels: array<SssSurfacePixel>;
@group(0) @binding(2) var<storage, read> profiles: array<SssProfile>;
@group(0) @binding(3) var<storage, read> src_colors: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_colors: array<vec4<f32>>;

const SKY_Z: f32 = 0.99999;

fn linear_depth(z_ndc: f32) -> f32 {
    let near = u.camera_and_scale.x;
    let far = u.camera_and_scale.y;
    let denom = far - z_ndc * (far - near);
    if abs(denom) > 1e-6 {
        return (near * far) / denom;
    }
    return far;
}

@compute @workgroup_size(8, 8, 1)
fn cs_sss_separable(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_and_pass.x;
    let h = u.dims_and_pass.y;
    if gid.x >= w || gid.y >= h {
        return;
    }

    let idx = gid.y * w + gid.x;
    let center_col = src_colors[idx];
    let p_info = meta_pixels[idx];
    let z_c = p_info.params.x;
    let strength = clamp(p_info.params.y, 0.0, 1.0);
    if strength <= 1e-4 || z_c >= SKY_Z {
        dst_colors[idx] = center_col;
        return;
    }

    let prof_count = max(u.dims_and_pass.z, 1u);
    let prof_idx = min(u32(p_info.params.w), prof_count - 1u);
    let profile = profiles[prof_idx];
    let follow_surface = clamp(p_info.params.z, 0.0, 1.0);
    let d_c = max(linear_depth(z_c), 0.05);

    let axis = u.dims_and_pass.w;
    let tan_half = u.camera_and_scale.z;
    let width_m = u.camera_and_scale.w;
    let depth_falloff = u.misc.x;

    let step_uv = (width_m * strength) / (2.0 * d_c * tan_half);
    let step_px = step_uv * select(f32(h), f32(w), axis == 0u);

    var accum = vec3<f32>(0.0);
    var missing_w = vec3<f32>(0.0);

    for (var ti = 0u; ti < 11u; ti = ti + 1u) {
        let tap = profile.kernel[ti];
        let off_px = tap.w * step_px;
        let sx_f = f32(gid.x) + select(0.0, off_px, axis == 0u);
        let sy_f = f32(gid.y) + select(0.0, off_px, axis == 1u);
        let sx = u32(clamp(i32(round(sx_f)), 0, i32(w) - 1));
        let sy = u32(clamp(i32(round(sy_f)), 0, i32(h) - 1));
        let s_idx = sy * w + sx;
        let s_col = src_colors[s_idx];
        let s_info = meta_pixels[s_idx];

        let d_s = linear_depth(s_info.params.x);
        let same_prof = select(0.0, 1.0, u32(s_info.params.w) == u32(p_info.params.w) && s_info.params.y > 1e-4);
        let dw = exp(-abs(d_s - d_c) * depth_falloff * follow_surface) * same_prof;
        let w_eff = tap.xyz * dw;
        accum += s_col.xyz * w_eff;
        missing_w += tap.xyz * (1.0 - dw);
    }

    accum += center_col.xyz * missing_w;
    dst_colors[idx] = vec4<f32>(max(accum, vec3<f32>(0.0)), center_col.w);
}
"#;

/// 2-pass WGSL compute shader for Reactive TAA (`cs_taa_resolve` with 5-tap Catmull-Rom
/// + YCoCg `3x3` variance clipping + reactive mask) and FidelityFX RCAS (`cs_taa_rcas`).
pub const TEMPORAL_AA_WGSL: &str = r#"
struct TaaUniforms {
    dims: vec4<u32>,
    flags: vec4<u32>,
    taa_params: vec4<f32>,
    rcas_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(1) var<storage, read> cur_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> motion_uv: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> reactive_mask: array<f32>;
@group(0) @binding(4) var<storage, read> hist_color: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> resolved_pre_rcas: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> final_rcas: array<vec4<f32>>;

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let y = 0.25 * rgb.x + 0.5 * rgb.y + 0.25 * rgb.z;
    let co = 0.5 * rgb.x - 0.5 * rgb.z;
    let cg = -0.25 * rgb.x + 0.5 * rgb.y - 0.25 * rgb.z;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(yc: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(yc.x + yc.y - yc.z, yc.x + yc.z, yc.x - yc.y - yc.z);
}

fn sample_hist_bilinear(uv: vec2<f32>, ow: u32, oh: u32) -> vec4<f32> {
    let wf = f32(ow);
    let hf = f32(oh);
    let fx = clamp(clamp(uv.x, 0.0, 1.0) * wf - 0.5, 0.0, wf - 1.0);
    let fy = clamp(clamp(uv.y, 0.0, 1.0) * hf - 0.5, 0.0, hf - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, ow - 1u);
    let y1 = min(y0 + 1u, oh - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = hist_color[y0 * ow + x0];
    let c10 = hist_color[y0 * ow + x1];
    let c01 = hist_color[y1 * ow + x0];
    let c11 = hist_color[y1 * ow + x1];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn sample_catmull_rom_5tap(uv: vec2<f32>, ow: u32, oh: u32) -> vec4<f32> {
    let wf = f32(ow);
    let hf = f32(oh);
    let sample_pos = vec2<f32>(clamp(uv.x, 0.0, 1.0) * wf, clamp(uv.y, 0.0, 1.0) * hf);
    let tc = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - tc;
    let f2 = f * f;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f2 * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let off12 = w2 / max(w12, vec2<f32>(1e-5));

    let tc0 = (tc - vec2<f32>(1.0)) / vec2<f32>(wf, hf);
    let tc3 = (tc + vec2<f32>(2.0)) / vec2<f32>(wf, hf);
    let tc12 = (tc + off12) / vec2<f32>(wf, hf);

    var accum = vec4<f32>(0.0);
    var w_sum = 0.0;

    let wt0 = w12.x * w0.y;
    accum += sample_hist_bilinear(vec2<f32>(tc12.x, tc0.y), ow, oh) * wt0;
    w_sum += wt0;

    let wt1 = w0.x * w12.y;
    accum += sample_hist_bilinear(vec2<f32>(tc0.x, tc12.y), ow, oh) * wt1;
    w_sum += wt1;

    let wt2 = w12.x * w12.y;
    accum += sample_hist_bilinear(tc12, ow, oh) * wt2;
    w_sum += wt2;

    let wt3 = w3.x * w12.y;
    accum += sample_hist_bilinear(vec2<f32>(tc3.x, tc12.y), ow, oh) * wt3;
    w_sum += wt3;

    let wt4 = w12.x * w3.y;
    accum += sample_hist_bilinear(vec2<f32>(tc12.x, tc3.y), ow, oh) * wt4;
    w_sum += wt4;

    let res = accum / max(w_sum, 1e-5);
    return vec4<f32>(max(res.xyz, vec3<f32>(0.0)), clamp(res.w, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rw = u.dims.x;
    let rh = u.dims.y;
    let ow = u.dims.z;
    let oh = u.dims.w;
    if gid.x >= ow || gid.y >= oh {
        return;
    }

    let out_idx = gid.y * ow + gid.x;
    let out_uv = vec2<f32>((f32(gid.x) + 0.5) / f32(ow), (f32(gid.y) + 0.5) / f32(oh));

    let r_fx = clamp(out_uv.x * f32(rw) - 0.5 - u.taa_params.x, 0.0, f32(rw - 1u));
    let r_fy = clamp(out_uv.y * f32(rh) - 0.5 - u.taa_params.y, 0.0, f32(rh - 1u));
    let rx = min(u32(round(r_fx)), rw - 1u);
    let ry = min(u32(round(r_fy)), rh - 1u);
    let r_idx = ry * rw + rx;

    let x0 = u32(floor(r_fx));
    let y0 = u32(floor(r_fy));
    let x1 = min(x0 + 1u, rw - 1u);
    let y1 = min(y0 + 1u, rh - 1u);
    let tx = r_fx - f32(x0);
    let ty = r_fy - f32(y0);
    let cur_col = max(
        mix(
            mix(cur_color[y0 * rw + x0], cur_color[y0 * rw + x1], tx),
            mix(cur_color[y1 * rw + x0], cur_color[y1 * rw + x1], tx),
            ty
        ),
        vec4<f32>(0.0)
    );

    if u.flags.x == 0u {
        resolved_pre_rcas[out_idx] = cur_col;
        return;
    }

    let mot = motion_uv[r_idx];
    let prev_uv = out_uv - mot;
    if prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0 {
        resolved_pre_rcas[out_idx] = cur_col;
        return;
    }

    let hist = sample_catmull_rom_5tap(prev_uv, ow, oh);

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ny = u32(clamp(i32(ry) + dy, 0, i32(rh) - 1));
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nx = u32(clamp(i32(rx) + dx, 0, i32(rw) - 1));
            let s = cur_color[ny * rw + nx];
            let yc = rgb_to_ycocg(s.xyz);
            m1 += yc;
            m2 += yc * yc;
        }
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let gamma = u.taa_params.z;

    let hist_yc = rgb_to_ycocg(hist.xyz);
    let clipped_yc = clamp(hist_yc, mean - sigma * gamma, mean + sigma * gamma);
    let clipped_rgb = max(ycocg_to_rgb(clipped_yc), vec3<f32>(0.0));

    let reactive = clamp(reactive_mask[r_idx], 0.0, 1.0);
    let base_alpha = u.taa_params.w;
    let alpha = base_alpha + (1.0 - base_alpha) * reactive;
    let blended = mix(clipped_rgb, cur_col.xyz, alpha);
    resolved_pre_rcas[out_idx] = vec4<f32>(max(blended, vec3<f32>(0.0)), cur_col.w);
}

fn rcas_luma(c: vec4<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa_rcas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ow = u.dims.z;
    let oh = u.dims.w;
    if gid.x >= ow || gid.y >= oh {
        return;
    }

    let idx = gid.y * ow + gid.x;
    let c = resolved_pre_rcas[idx];
    let sharp = u.rcas_params.x;
    if sharp <= 1e-4 {
        final_rcas[idx] = c;
        return;
    }

    let n = resolved_pre_rcas[select(0u, gid.y - 1u, gid.y > 0u) * ow + gid.x];
    let s = resolved_pre_rcas[min(gid.y + 1u, oh - 1u) * ow + gid.x];
    let w_px = resolved_pre_rcas[gid.y * ow + select(0u, gid.x - 1u, gid.x > 0u)];
    let e = resolved_pre_rcas[gid.y * ow + min(gid.x + 1u, ow - 1u)];

    let lc = rcas_luma(c);
    let ln = rcas_luma(n);
    let ls = rcas_luma(s);
    let lw = rcas_luma(w_px);
    let le = rcas_luma(e);

    let mn4 = min(min(ln, ls), min(lw, le));
    let mx4 = max(max(ln, ls), max(lw, le));
    let mn = min(mn4, lc);
    let mx = max(mx4, lc);

    let hit_min = mn / max(4.0 * mx4, 1e-5);
    let hit_max = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-5);
    let lobe = clamp(-max(hit_min, hit_max), -0.1875, 0.0) * sharp;
    let norm = 1.0 / (1.0 + 4.0 * lobe);

    let out_rgb = max((c.xyz + (n.xyz + s.xyz + w_px.xyz + e.xyz) * lobe) * norm, vec3<f32>(0.0));
    final_rcas[idx] = vec4<f32>(out_rgb, c.w);
}
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn strength_keeps_energy_and_leaves_the_rest_sharp() {
        let full = SssProfile::from_variances([2.4, 0.95, 0.42], 6.0);
        let mixed = SssProfile::from_variances_with_strength([2.4, 0.95, 0.42], 6.0, [0.48, 0.41, 0.28]);
        let centre = SSS_KERNEL_TAPS / 2;
        for (ch, s) in [0.48_f32, 0.41, 0.28].into_iter().enumerate() {
            let sum: f32 = mixed.kernel.iter().map(|t| t[ch]).sum();
            assert!((sum - 1.0).abs() < 1e-5);
            let expect = 1.0 - s + s * full.kernel[centre][ch];
            assert!((mixed.kernel[centre][ch] - expect).abs() < 1e-6);
        }
        assert_eq!(mixed.kernel[0][3], full.kernel[0][3]);
    }

    use super::*;

    #[test]
    fn separable_sss_conserves_energy_and_diffuses_warm_skin_across_shadow_edge() {
        let profile = SssProfile::from_preset(SssProfilePreset::Skin);
        // Verify kernel weights sum to 1.0 per RGB channel
        for ch in 0..3 {
            let sum: f32 = profile.kernel.iter().map(|t| t[ch]).sum();
            assert!((sum - 1.0).abs() < 1e-5, "channel {ch} sum={sum}");
        }

        // Uniform lit patch must preserve exact irradiance (energy conservation)
        let (w, h) = (24u32, 24u32);
        let uniform_in = SubsurfaceScatteringInput {
            config: SubsurfaceScatteringConfig {
                width: w,
                height: h,
                ..Default::default()
            },
            profiles: vec![profile],
            pixels: vec![
                SssSurfacePixel::active([0.8, 0.5, 0.4, 1.0], 0.5, 1.0, 0);
                (w * h) as usize
            ],
        };
        let uniform_out = SubsurfaceScattering::evaluate_cpu(&uniform_in);
        let center = uniform_out.scattered_hdr[12 * 24 + 12];
        assert!(
            (center[0] - 0.8).abs() < 1e-4
                && (center[1] - 0.5).abs() < 1e-4
                && (center[2] - 0.4).abs() < 1e-4
        );

        // Sharp lit/shadowed step: red channel scatters farther into shadow than blue (warm skin bleed!)
        let mut step_pixels =
            vec![SssSurfacePixel::active([0.0, 0.0, 0.0, 1.0], 0.3, 1.0, 0); (w * h) as usize];
        for py in 0..h {
            for px in 0..(w / 2) {
                step_pixels[(py * w + px) as usize] =
                    SssSurfacePixel::active([2.0, 2.0, 2.0, 1.0], 0.3, 1.0, 0);
            }
        }
        let step_out = SubsurfaceScattering::evaluate_cpu(&SubsurfaceScatteringInput {
            config: SubsurfaceScatteringConfig {
                width: w,
                height: h,
                scatter_width_mm: 24.0,
                ..Default::default()
            },
            profiles: vec![profile],
            pixels: step_pixels,
        });
        // Check pixel inside shadowed side near boundary
        let shadow_edge = step_out.scattered_hdr[12 * 24 + 13];
        assert!(
            shadow_edge[0] > shadow_edge[2] && shadow_edge[0] > 0.01,
            "warm red skin channel must diffuse farther into shadow than blue: {shadow_edge:?}"
        );
    }

    #[test]
    fn wgsl_separable_sss_validates_and_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (w, h) = (32u32, 32u32);
        let mut pixels = vec![SssSurfacePixel::default(); (w * h) as usize];
        for py in 4..28 {
            for px in 4..28 {
                let col = if px < 16 {
                    [1.6, 1.1, 0.9, 1.0]
                } else {
                    [0.15, 0.12, 0.10, 1.0]
                };
                // Step in depth between left and right halves to test depth-discontinuity guard
                let depth = if py < 16 { 0.35 } else { 0.85 };
                pixels[(py * w + px) as usize] = SssSurfacePixel::active(col, depth, 1.0, 0);
            }
        }

        let input = SubsurfaceScatteringInput {
            config: SubsurfaceScatteringConfig {
                width: w,
                height: h,
                scatter_width_mm: 18.0,
                depth_falloff: 20.0,
                ..Default::default()
            },
            profiles: vec![
                SssProfile::from_preset(SssProfilePreset::Skin),
                SssProfile::from_preset(SssProfilePreset::Foliage),
            ],
            pixels,
        };

        let cpu_out = SubsurfaceScattering::evaluate_cpu(&input);
        let gpu_out =
            SubsurfaceScattering::evaluate_gpu(Some(&gpu), &input).expect("GPU SSS dispatch");
        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        let mut max_err = 0.0_f32;
        for (a, b) in cpu_out
            .scattered_hdr
            .iter()
            .zip(gpu_out.scattered_hdr.iter())
        {
            for c in 0..4 {
                max_err = max_err.max((a[c] - b[c]).abs());
            }
        }
        assert!(max_err < 1e-4, "SSS GPU/CPU parity err={max_err}");
    }

    #[test]
    fn wgsl_taa_reactive_mask_ycocg_clip_and_rcas_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (rw, rh, ow, oh) = (32u32, 32u32, 48u32, 48u32);
        let ren_n = (rw * rh) as usize;
        let out_n = (ow * oh) as usize;

        let mut current = vec![[0.2, 0.25, 0.3, 1.0]; ren_n];
        for py in 10..22 {
            for px in 10..22 {
                current[(py * rw + px) as usize] = [0.9, 0.85, 0.75, 1.0];
            }
        }
        // Inject a stale bright ghost outlier in history, plus a reactive particle region
        let mut history = vec![[0.2, 0.25, 0.3, 1.0]; out_n];
        for py in 0..10 {
            for px in 0..10 {
                history[(py * ow + px) as usize] = [50.0, 50.0, 50.0, 1.0];
            }
        }
        let mut reactive = vec![0.0_f32; ren_n];
        reactive[16 * rw as usize + 16] = 1.0;

        let input = TemporalAaInput {
            config: TemporalAaConfig {
                render_width: rw,
                render_height: rh,
                output_width: ow,
                output_height: oh,
                variance_clip_gamma: 1.25,
                base_blend_alpha: 0.12,
                rcas_sharpness: 0.7,
                frame_index: 3,
            },
            current_color_hdr: current,
            motion_uv: vec![[0.0, 0.0]; ren_n],
            reactive_mask: reactive,
            history_color_hdr: history,
        };

        let cpu_out = TemporalAA::resolve_cpu(&input);
        let gpu_out = TemporalAA::resolve_gpu(Some(&gpu), &input).expect("GPU TAA dispatch");
        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        // YCoCg variance clipping must reject the 50.0 ghost in history
        assert!(gpu_out.resolved_pre_rcas[2 * ow as usize + 2][0] < 1.0);
        assert!(gpu_out.final_rcas[2 * ow as usize + 2][0] < 1.0);

        let mut max_pre_err = 0.0_f32;
        let mut max_rcas_err = 0.0_f32;
        for (a, b) in cpu_out
            .resolved_pre_rcas
            .iter()
            .zip(gpu_out.resolved_pre_rcas.iter())
        {
            for c in 0..4 {
                max_pre_err = max_pre_err.max((a[c] - b[c]).abs());
            }
        }
        for (a, b) in cpu_out.final_rcas.iter().zip(gpu_out.final_rcas.iter()) {
            for c in 0..4 {
                max_rcas_err = max_rcas_err.max((a[c] - b[c]).abs());
            }
        }
        assert!(max_pre_err < 1e-4, "TAA pre-RCAS parity err={max_pre_err}");
        assert!(max_rcas_err < 1e-4, "TAA RCAS parity err={max_rcas_err}");
    }
}
