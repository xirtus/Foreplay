// SPDX-License-Identifier: MPL-2.0
//! Vendor-neutral late-stage frame warp / depth-aware reprojection (`MPL-2.0`).
//!
//! Implements `PLAN.md` §13 (**Deferred — vendor-neutral late-stage frame warp/reprojection**)
//! as a 100% original, vendor-agnostic `wgpu 30` compute pass (Metal / Vulkan / WebGPU,
//! zero NVIDIA/D3D12 binaries or dependencies, zero `unsafe`).
//!
//! ## Architecture
//! Right before swapchain presentation, the engine samples the latest head/mouse camera
//! orientation (`new_camera`) and warps the already-rendered color + depth buffer from
//! `old_camera` into `new_camera`:
//! 1. **Depth Splat (`cs_warp_depth_splat`):** Unprojects each non-HUD source pixel via
//!    `inv_old_view_proj`, reprojects via `new_view_proj`, and resolves closest-surface
//!    visibility with an atomic 24-bit `atomicMin` Z-buffer.
//! 2. **Deterministic Source Scatter (`cs_warp_color_scatter`):** Source pixels matching the
//!    winning depth atomically record their source index (`atomicMin` tie-break for bit-exact
//!    CPU/GPU determinism).
//! 3. **HUD Preservation & Disocclusion Inpainting (`cs_resolve_inpaint`):**
//!    - HUD-masked pixels (`hud_mask > 0.5`) bypass warping and copy `old_color` verbatim.
//!    - Valid warped pixels sample their winning source pixel color.
//!    - Disoccluded hole pixels (exposed borders or regions behind foreground occluders)
//!      search a `[-inpaint_radius, +inpaint_radius]` neighborhood and blend only valid
//!      non-HUD neighbors within `disocclusion_depth_thresh` of the **farthest** (background)
//!      neighbor depth, preventing foreground color bleeding and guaranteeing finite output.

use std::time::Instant;

use bevy_math::{EulerRot, Mat4, Quat, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::PerspectiveCamera3D;
use crate::wgpu_backend::RenderHardwareError;

/// Compute workgroup dimension (`8x8x1` = 64 threads per workgroup).
pub const LATE_FRAME_WARP_WORKGROUP_DIM: u32 = 8;

/// Sentinel value stored in the atomic warp depth / source-index buffers for empty (hole) pixels.
pub const WARP_INVALID_U32: u32 = 0xFFFF_FFFF;

/// Maximum quantized 24-bit depth integer (`2^24 - 1`, strictly less than [`WARP_INVALID_U32`]).
pub const WARP_DEPTH_SCALE: f32 = 16_777_215.0;

/// Default maximum late-stage yaw correction in radians (~15 degrees).
pub const DEFAULT_MAX_YAW_WARP_RAD: f32 = 0.261_799_4;

/// Default maximum late-stage pitch correction in radians (~10 degrees).
pub const DEFAULT_MAX_PITCH_WARP_RAD: f32 = 0.174_532_92;

/// Default neighborhood inpainting radius in pixels.
pub const DEFAULT_INPAINT_RADIUS: u32 = 4;

/// Maximum supported neighborhood inpainting radius in pixels.
pub const MAX_INPAINT_RADIUS: u32 = 16;

/// Default NDC depth threshold separating background from foreground during disocclusion inpaint.
pub const DEFAULT_DISOCCLUSION_DEPTH_THRESH: f32 = 0.02;

/// Default present / compositor scanout overhead in milliseconds used in latency comparisons.
pub const DEFAULT_PRESENT_OVERHEAD_MS: f32 = 4.0;

// ============================================================================
// 1. Configuration, Uniforms & Latency Budget Types
// ============================================================================

/// Runtime configuration for vendor-neutral late-stage frame warp.
///
/// Setting `enabled = false` activates a zero-cost bypass path that returns the rendered
/// color buffer untouched without dispatching any compute shader.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameWarpConfig {
    /// Master toggle; `false` performs a zero-cost fallback bypass.
    pub enabled: bool,
    /// Maximum allowed late-stage yaw delta in radians (excess rotation is clamped).
    pub max_yaw_warp_rad: f32,
    /// Maximum allowed late-stage pitch delta in radians (excess rotation is clamped).
    pub max_pitch_warp_rad: f32,
    /// Neighborhood search radius (pixels) for depth-aware disocclusion inpainting.
    pub inpaint_radius: u32,
    /// When `true`, pixels with `hud_mask > 0.5` remain 100% unwarped and do not smear into 3D.
    pub hud_mask_enabled: bool,
    /// Depth difference threshold (`[0, 1]` NDC) for filtering foreground occluders out of
    /// disocclusion hole inpainting.
    pub disocclusion_depth_thresh: f32,
}

impl Default for FrameWarpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_yaw_warp_rad: DEFAULT_MAX_YAW_WARP_RAD,
            max_pitch_warp_rad: DEFAULT_MAX_PITCH_WARP_RAD,
            inpaint_radius: DEFAULT_INPAINT_RADIUS,
            hud_mask_enabled: true,
            disocclusion_depth_thresh: DEFAULT_DISOCCLUSION_DEPTH_THRESH,
        }
    }
}

impl FrameWarpConfig {
    /// Zero-cost disabled configuration (platform opt-out / VR / deterministic replay fallback).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            max_yaw_warp_rad: DEFAULT_MAX_YAW_WARP_RAD,
            max_pitch_warp_rad: DEFAULT_MAX_PITCH_WARP_RAD,
            inpaint_radius: DEFAULT_INPAINT_RADIUS,
            hud_mask_enabled: true,
            disocclusion_depth_thresh: DEFAULT_DISOCCLUSION_DEPTH_THRESH,
        }
    }

    /// Clamp a late-sampled `new_camera` orientation relative to `old_camera` so yaw and pitch
    /// deltas stay within `[ -max_yaw_warp_rad, max_yaw_warp_rad ]` and
    /// `[ -max_pitch_warp_rad, max_pitch_warp_rad ]`.
    #[must_use]
    pub fn clamp_new_camera(
        &self,
        old_camera: &PerspectiveCamera3D,
        new_camera: &PerspectiveCamera3D,
    ) -> PerspectiveCamera3D {
        let max_yaw = self.max_yaw_warp_rad.max(0.0);
        let max_pitch = self.max_pitch_warp_rad.max(0.0);
        let delta = old_camera.rotation.conjugate() * new_camera.rotation;
        let (yaw, pitch, roll) = delta.to_euler(EulerRot::YXZ);
        let clamped_yaw = yaw.clamp(-max_yaw, max_yaw);
        let clamped_pitch = pitch.clamp(-max_pitch, max_pitch);

        let mut clamped = *new_camera;
        clamped.rotation = (old_camera.rotation
            * Quat::from_euler(EulerRot::YXZ, clamped_yaw, clamped_pitch, roll))
        .normalize();
        clamped
    }
}

/// 16-byte aligned GPU uniform buffer for [`LATE_FRAME_WARP_WGSL`] (160 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameWarpUniforms {
    /// Inverse view-projection matrix of the rendered (`old`) camera (64 bytes).
    pub inv_old_view_proj: [[f32; 4]; 4],
    /// View-projection matrix of the late-sampled (`new`) camera (64 bytes).
    pub new_view_proj: [[f32; 4]; 4],
    /// Render target width in pixels.
    pub width: u32,
    /// Render target height in pixels.
    pub height: u32,
    /// NDC depth threshold separating background from foreground during disocclusion inpainting.
    pub disocclusion_depth_thresh: f32,
    /// Neighborhood inpaint search radius in pixels.
    pub inpaint_radius: u32,
    /// `1` when HUD-masked pixels (`hud_mask > 0.5`) remain unwarped, `0` otherwise.
    pub hud_mask_enabled: u32,
    /// Explicit 16-byte alignment padding.
    pub _pad: [u32; 3],
}

impl FrameWarpUniforms {
    /// Build 16-byte aligned warp uniforms from an `old_camera`, late-sampled `new_camera`,
    /// target dimensions, and [`FrameWarpConfig`].
    #[must_use]
    pub fn from_cameras(
        old_camera: &PerspectiveCamera3D,
        new_camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        config: &FrameWarpConfig,
    ) -> Self {
        let clamped_new = config.clamp_new_camera(old_camera, new_camera);
        let inv_old_vp = old_camera.view_projection_matrix().inverse();
        let new_vp = clamped_new.view_projection_matrix();

        Self {
            inv_old_view_proj: inv_old_vp.to_cols_array_2d(),
            new_view_proj: new_vp.to_cols_array_2d(),
            width: width.max(1),
            height: height.max(1),
            disocclusion_depth_thresh: config.disocclusion_depth_thresh.clamp(0.0, 1.0),
            inpaint_radius: config.inpaint_radius.clamp(1, MAX_INPAINT_RADIUS),
            hud_mask_enabled: u32::from(config.hud_mask_enabled),
            _pad: [0; 3],
        }
    }
}

/// Output framebuffer and per-pixel telemetry from a late-stage frame warp pass.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameWarpOutput {
    /// Warped RGBA32F color buffer (`width * height` pixels).
    pub color: Vec<[f32; 4]>,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Count of pixels directly populated by depth-tested reprojection.
    pub warped_pixels: u32,
    /// Count of disoccluded hole pixels filled by depth-aware background inpainting.
    pub inpainted_pixels: u32,
    /// Count of HUD-masked pixels copied unwarped.
    pub hud_preserved_pixels: u32,
    /// `true` when `FrameWarpConfig::enabled == false` triggered the zero-cost bypass.
    pub bypassed: bool,
    /// Measured GPU compute submission/completion time in milliseconds (`0.0` on CPU or bypass).
    pub gpu_elapsed_ms: f64,
}

/// Input-to-photon latency comparison between baseline rendering and late-stage frame warp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatencyBudgetComparison {
    /// Scene render frame rate in frames per second (e.g. `30.0` or `60.0`).
    pub render_fps: f32,
    /// Base render frame period (`1000.0 / render_fps`) in milliseconds.
    pub render_frame_ms: f32,
    /// Compositor / scanout overhead after rendering completes in milliseconds.
    pub present_overhead_ms: f32,
    /// Measured late-stage frame warp compute pass cost in milliseconds.
    pub warp_pass_ms: f32,
    /// Baseline input-to-photon latency without late-stage warp (`render_frame_ms + present_overhead_ms`).
    pub baseline_input_to_photon_ms: f32,
    /// Late-warped orientation-to-photon latency (`warp_pass_ms + present_overhead_ms`).
    pub warped_input_to_photon_ms: f32,
    /// Net input-to-photon latency saved in milliseconds.
    pub saved_ms: f32,
    /// Percentage reduction in orientation input-to-photon latency.
    pub reduction_percent: f32,
}

impl LatencyBudgetComparison {
    /// Compute the input-to-photon latency budget at `render_fps` given a measured `warp_pass_ms`
    /// and `present_overhead_ms`.
    #[must_use]
    pub fn measure(render_fps: f32, warp_pass_ms: f32, present_overhead_ms: f32) -> Self {
        let safe_fps = render_fps.max(1.0);
        let render_frame_ms = 1_000.0 / safe_fps;
        let safe_warp = warp_pass_ms.max(0.0);
        let safe_present = present_overhead_ms.max(0.0);
        let baseline = render_frame_ms + safe_present;
        let warped = safe_warp + safe_present;
        let saved_ms = (baseline - warped).max(0.0);
        let reduction_percent = if baseline > 0.0 {
            (saved_ms / baseline) * 100.0
        } else {
            0.0
        };

        Self {
            render_fps: safe_fps,
            render_frame_ms,
            present_overhead_ms: safe_present,
            warp_pass_ms: safe_warp,
            baseline_input_to_photon_ms: baseline,
            warped_input_to_photon_ms: warped,
            saved_ms,
            reduction_percent,
        }
    }

    /// Standard comparison pair for 30 FPS and 60 FPS scene render rates.
    #[must_use]
    pub fn standard_30_60_report(warp_pass_ms: f32) -> [Self; 2] {
        [
            Self::measure(30.0, warp_pass_ms, DEFAULT_PRESENT_OVERHEAD_MS),
            Self::measure(60.0, warp_pass_ms, DEFAULT_PRESENT_OVERHEAD_MS),
        ]
    }
}

// ============================================================================
// 2. Vendor-Neutral WGSL Compute Shader (`@workgroup_size(8, 8, 1)`)
// ============================================================================

/// Vendor-neutral `wgpu 30` WGSL compute shader implementing 3-stage late-stage frame warp:
/// - `cs_warp_depth_splat`: forward-reprojects non-HUD source pixels into an atomic 24-bit Z-buffer.
/// - `cs_warp_color_scatter`: deterministically records the winning source pixel index.
/// - `cs_resolve_inpaint`: preserves HUD-masked pixels unwarped, copies valid warped pixels, and
///   fills disoccluded holes via depth-aware background neighborhood inpainting.
pub const LATE_FRAME_WARP_WGSL: &str = r#"
struct FrameWarpUniforms {
    inv_old_view_proj: mat4x4<f32>,
    new_view_proj: mat4x4<f32>,
    width: u32,
    height: u32,
    disocclusion_depth_thresh: f32,
    inpaint_radius: u32,
    hud_mask_enabled: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

const WARP_INVALID_U32: u32 = 0xFFFFFFFFu;
const WARP_DEPTH_SCALE: f32 = 16777215.0;

@group(0) @binding(0) var<uniform> u: FrameWarpUniforms;
@group(0) @binding(1) var<storage, read> old_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> old_depth: array<f32>;
@group(0) @binding(3) var<storage, read> hud_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> warp_depth: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> warp_src_idx: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> out_color: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;

struct ReprojResult {
    valid: bool,
    dst_idx: u32,
    depth_u32: u32,
};

fn reproject_pixel(sx: u32, sy: u32, depth: f32) -> ReprojResult {
    var res: ReprojResult;
    res.valid = false;
    res.dst_idx = 0u;
    res.depth_u32 = WARP_INVALID_U32;

    let wf = f32(u.width);
    let hf = f32(u.height);
    let ndc_x = ((f32(sx) + 0.5) / wf) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(sy) + 0.5) / hf) * 2.0;

    let world_h = u.inv_old_view_proj * vec4<f32>(ndc_x, ndc_y, depth, 1.0);
    if (abs(world_h.w) < 1e-6) {
        return res;
    }
    let world_pos = world_h.xyz / world_h.w;

    let clip_new = u.new_view_proj * vec4<f32>(world_pos, 1.0);
    if (clip_new.w <= 1e-6) {
        return res;
    }
    let new_ndc = clip_new.xyz / clip_new.w;
    if (new_ndc.z < 0.0 || new_ndc.z > 1.0) {
        return res;
    }

    let dst_x = i32(floor((new_ndc.x * 0.5 + 0.5) * wf));
    let dst_y = i32(floor((1.0 - (new_ndc.y * 0.5 + 0.5)) * hf));
    if (dst_x < 0 || dst_x >= i32(u.width) || dst_y < 0 || dst_y >= i32(u.height)) {
        return res;
    }

    res.valid = true;
    res.dst_idx = u32(dst_y) * u.width + u32(dst_x);
    res.depth_u32 = u32(clamp(new_ndc.z, 0.0, 1.0) * WARP_DEPTH_SCALE);
    return res;
}

@compute @workgroup_size(8, 8, 1)
fn cs_warp_depth_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let src_idx = gid.y * u.width + gid.x;
    if (u.hud_mask_enabled != 0u && hud_mask[src_idx] > 0.5) {
        return;
    }

    let rp = reproject_pixel(gid.x, gid.y, old_depth[src_idx]);
    if (!rp.valid) {
        return;
    }
    atomicMin(&warp_depth[rp.dst_idx], rp.depth_u32);
}

@compute @workgroup_size(8, 8, 1)
fn cs_warp_color_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let src_idx = gid.y * u.width + gid.x;
    if (u.hud_mask_enabled != 0u && hud_mask[src_idx] > 0.5) {
        return;
    }

    let rp = reproject_pixel(gid.x, gid.y, old_depth[src_idx]);
    if (!rp.valid) {
        return;
    }
    let winning_depth = atomicLoad(&warp_depth[rp.dst_idx]);
    if (rp.depth_u32 == winning_depth) {
        atomicMin(&warp_src_idx[rp.dst_idx], src_idx);
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_inpaint(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let dst_idx = gid.y * u.width + gid.x;

    // 1. Preserve HUD-masked pixels unwarped.
    if (u.hud_mask_enabled != 0u && hud_mask[dst_idx] > 0.5) {
        out_color[dst_idx] = old_color[dst_idx];
        atomicAdd(&stats[2], 1u);
        return;
    }

    // 2. Direct hit from depth-tested forward reprojection.
    let d_u32 = atomicLoad(&warp_depth[dst_idx]);
    if (d_u32 != WARP_INVALID_U32) {
        let src_idx = atomicLoad(&warp_src_idx[dst_idx]);
        if (src_idx != WARP_INVALID_U32) {
            out_color[dst_idx] = old_color[src_idx];
            atomicAdd(&stats[0], 1u);
            return;
        }
    }

    // 3. Disoccluded hole: depth-aware background neighborhood inpainting.
    let r = i32(u.inpaint_radius);
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let wi = i32(u.width);
    let hi = i32(u.height);

    // Pass A: identify the farthest (background) valid non-HUD neighbor depth.
    var max_bg_depth: f32 = -1.0;
    for (var oy: i32 = -r; oy <= r; oy = oy + 1) {
        let ny = iy + oy;
        if (ny < 0 || ny >= hi) {
            continue;
        }
        for (var ox: i32 = -r; ox <= r; ox = ox + 1) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            let nx = ix + ox;
            if (nx < 0 || nx >= wi) {
                continue;
            }
            let n_idx = u32(ny) * u.width + u32(nx);
            if (u.hud_mask_enabled != 0u && hud_mask[n_idx] > 0.5) {
                continue;
            }
            let n_depth_u32 = atomicLoad(&warp_depth[n_idx]);
            if (n_depth_u32 == WARP_INVALID_U32) {
                continue;
            }
            let n_src = atomicLoad(&warp_src_idx[n_idx]);
            if (n_src == WARP_INVALID_U32) {
                continue;
            }
            let n_depth = f32(n_depth_u32) / WARP_DEPTH_SCALE;
            if (n_depth > max_bg_depth) {
                max_bg_depth = n_depth;
            }
        }
    }

    // Pass B: inverse-distance weighted blend of background-layer neighbors only.
    var accum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var weight_sum: f32 = 0.0;
    if (max_bg_depth >= 0.0) {
        let min_accept_depth = max_bg_depth - u.disocclusion_depth_thresh;
        for (var oy: i32 = -r; oy <= r; oy = oy + 1) {
            let ny = iy + oy;
            if (ny < 0 || ny >= hi) {
                continue;
            }
            for (var ox: i32 = -r; ox <= r; ox = ox + 1) {
                if (ox == 0 && oy == 0) {
                    continue;
                }
                let nx = ix + ox;
                if (nx < 0 || nx >= wi) {
                    continue;
                }
                let n_idx = u32(ny) * u.width + u32(nx);
                if (u.hud_mask_enabled != 0u && hud_mask[n_idx] > 0.5) {
                    continue;
                }
                let n_depth_u32 = atomicLoad(&warp_depth[n_idx]);
                if (n_depth_u32 == WARP_INVALID_U32) {
                    continue;
                }
                let n_src = atomicLoad(&warp_src_idx[n_idx]);
                if (n_src == WARP_INVALID_U32) {
                    continue;
                }
                let n_depth = f32(n_depth_u32) / WARP_DEPTH_SCALE;
                if (n_depth >= min_accept_depth) {
                    let dist = sqrt(f32(ox * ox + oy * oy));
                    let w = 1.0 / (dist + 0.5);
                    accum = accum + old_color[n_src] * w;
                    weight_sum = weight_sum + w;
                }
            }
        }
    }

    if (weight_sum > 0.0) {
        out_color[dst_idx] = accum / weight_sum;
    } else {
        out_color[dst_idx] = old_color[dst_idx];
    }
    atomicAdd(&stats[1], 1u);
}
"#;

// ============================================================================
// 3. Deterministic CPU Reference Evaluator
// ============================================================================

#[inline]
fn reproject_pixel_cpu(
    sx: u32,
    sy: u32,
    depth: f32,
    inv_old_vp: &Mat4,
    new_vp: &Mat4,
    width: u32,
    height: u32,
) -> Option<(usize, u32)> {
    let wf = width as f32;
    let hf = height as f32;
    let ndc_x = ((sx as f32 + 0.5) / wf) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((sy as f32 + 0.5) / hf) * 2.0;

    let world_h = *inv_old_vp * Vec4::new(ndc_x, ndc_y, depth, 1.0);
    if world_h.w.abs() < 1e-6 {
        return None;
    }
    let world_pos = world_h.truncate() / world_h.w;

    let clip_new = *new_vp * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip_new.w <= 1e-6 {
        return None;
    }
    let new_ndc = clip_new.truncate() / clip_new.w;
    if !(0.0..=1.0).contains(&new_ndc.z) {
        return None;
    }

    let dst_x = ((new_ndc.x * 0.5 + 0.5) * wf).floor() as i32;
    let dst_y = ((1.0 - (new_ndc.y * 0.5 + 0.5)) * hf).floor() as i32;
    if dst_x < 0 || dst_x >= width as i32 || dst_y < 0 || dst_y >= height as i32 {
        return None;
    }

    let dst_idx = (dst_y as usize) * (width as usize) + (dst_x as usize);
    let depth_u32 = (new_ndc.z.clamp(0.0, 1.0) * WARP_DEPTH_SCALE) as u32;
    Some((dst_idx, depth_u32))
}

/// Deterministic CPU reference implementation of late-stage frame warp and depth-aware
/// disocclusion inpainting, mirroring [`LATE_FRAME_WARP_WGSL`] stage-for-stage.
#[must_use]
pub fn eval_late_frame_warp_cpu(
    old_color: &[[f32; 4]],
    old_depth: &[f32],
    hud_mask: &[f32],
    uniforms: &FrameWarpUniforms,
    config: &FrameWarpConfig,
) -> FrameWarpOutput {
    let width = uniforms.width.max(1);
    let height = uniforms.height.max(1);
    let pixel_count = (width as usize) * (height as usize);
    debug_assert_eq!(old_color.len(), pixel_count);
    debug_assert_eq!(old_depth.len(), pixel_count);
    debug_assert_eq!(hud_mask.len(), pixel_count);

    if !config.enabled {
        return FrameWarpOutput {
            color: old_color.to_vec(),
            width,
            height,
            warped_pixels: 0,
            inpainted_pixels: 0,
            hud_preserved_pixels: 0,
            bypassed: true,
            gpu_elapsed_ms: 0.0,
        };
    }

    let inv_old_vp = Mat4::from_cols_array_2d(&uniforms.inv_old_view_proj);
    let new_vp = Mat4::from_cols_array_2d(&uniforms.new_view_proj);
    let hud_enabled = uniforms.hud_mask_enabled != 0;

    let mut warp_depth = vec![WARP_INVALID_U32; pixel_count];
    let mut warp_src_idx = vec![WARP_INVALID_U32; pixel_count];

    // Stage 1: Depth splat (closest surface wins).
    for sy in 0..height {
        for sx in 0..width {
            let src_idx = (sy as usize) * (width as usize) + (sx as usize);
            if hud_enabled && hud_mask[src_idx] > 0.5 {
                continue;
            }
            if let Some((dst_idx, depth_u32)) = reproject_pixel_cpu(
                sx,
                sy,
                old_depth[src_idx],
                &inv_old_vp,
                &new_vp,
                width,
                height,
            ) && depth_u32 < warp_depth[dst_idx]
            {
                warp_depth[dst_idx] = depth_u32;
            }
        }
    }

    // Stage 2: Deterministic source index scatter (minimum src_idx breaks exact depth ties).
    for sy in 0..height {
        for sx in 0..width {
            let src_idx = (sy as usize) * (width as usize) + (sx as usize);
            if hud_enabled && hud_mask[src_idx] > 0.5 {
                continue;
            }
            if let Some((dst_idx, depth_u32)) = reproject_pixel_cpu(
                sx,
                sy,
                old_depth[src_idx],
                &inv_old_vp,
                &new_vp,
                width,
                height,
            ) && depth_u32 == warp_depth[dst_idx]
                && (src_idx as u32) < warp_src_idx[dst_idx]
            {
                warp_src_idx[dst_idx] = src_idx as u32;
            }
        }
    }

    // Stage 3: HUD preservation + valid copy + depth-aware background disocclusion inpainting.
    let mut out_color = vec![[0.0_f32; 4]; pixel_count];
    let mut warped_pixels = 0u32;
    let mut inpainted_pixels = 0u32;
    let mut hud_preserved_pixels = 0u32;

    let r = uniforms.inpaint_radius as i32;
    let wi = width as i32;
    let hi = height as i32;

    for dy in 0..height {
        for dx in 0..width {
            let dst_idx = (dy as usize) * (width as usize) + (dx as usize);

            if hud_enabled && hud_mask[dst_idx] > 0.5 {
                out_color[dst_idx] = old_color[dst_idx];
                hud_preserved_pixels += 1;
                continue;
            }

            if warp_depth[dst_idx] != WARP_INVALID_U32 && warp_src_idx[dst_idx] != WARP_INVALID_U32
            {
                out_color[dst_idx] = old_color[warp_src_idx[dst_idx] as usize];
                warped_pixels += 1;
                continue;
            }

            let ix = dx as i32;
            let iy = dy as i32;

            let mut max_bg_depth = -1.0_f32;
            for oy in -r..=r {
                let ny = iy + oy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for ox in -r..=r {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let nx = ix + ox;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let n_idx = (ny as usize) * (width as usize) + (nx as usize);
                    if hud_enabled && hud_mask[n_idx] > 0.5 {
                        continue;
                    }
                    let n_depth_u32 = warp_depth[n_idx];
                    if n_depth_u32 == WARP_INVALID_U32 || warp_src_idx[n_idx] == WARP_INVALID_U32 {
                        continue;
                    }
                    let n_depth = (n_depth_u32 as f32) / WARP_DEPTH_SCALE;
                    if n_depth > max_bg_depth {
                        max_bg_depth = n_depth;
                    }
                }
            }

            let mut accum = [0.0_f32; 4];
            let mut weight_sum = 0.0_f32;
            if max_bg_depth >= 0.0 {
                let min_accept = max_bg_depth - uniforms.disocclusion_depth_thresh;
                for oy in -r..=r {
                    let ny = iy + oy;
                    if ny < 0 || ny >= hi {
                        continue;
                    }
                    for ox in -r..=r {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let nx = ix + ox;
                        if nx < 0 || nx >= wi {
                            continue;
                        }
                        let n_idx = (ny as usize) * (width as usize) + (nx as usize);
                        if hud_enabled && hud_mask[n_idx] > 0.5 {
                            continue;
                        }
                        let n_depth_u32 = warp_depth[n_idx];
                        if n_depth_u32 == WARP_INVALID_U32 {
                            continue;
                        }
                        let n_src = warp_src_idx[n_idx];
                        if n_src == WARP_INVALID_U32 {
                            continue;
                        }
                        let n_depth = (n_depth_u32 as f32) / WARP_DEPTH_SCALE;
                        if n_depth >= min_accept {
                            let dist = ((ox * ox + oy * oy) as f32).sqrt();
                            let w = 1.0 / (dist + 0.5);
                            let c = old_color[n_src as usize];
                            accum[0] += c[0] * w;
                            accum[1] += c[1] * w;
                            accum[2] += c[2] * w;
                            accum[3] += c[3] * w;
                            weight_sum += w;
                        }
                    }
                }
            }

            if weight_sum > 0.0 {
                out_color[dst_idx] = [
                    accum[0] / weight_sum,
                    accum[1] / weight_sum,
                    accum[2] / weight_sum,
                    accum[3] / weight_sum,
                ];
            } else {
                out_color[dst_idx] = old_color[dst_idx];
            }
            inpainted_pixels += 1;
        }
    }

    FrameWarpOutput {
        color: out_color,
        width,
        height,
        warped_pixels,
        inpainted_pixels,
        hud_preserved_pixels,
        bypassed: false,
        gpu_elapsed_ms: 0.0,
    }
}

// ============================================================================
// 4. Hardware `wgpu 30` Compute Dispatcher (Metal / Vulkan / WebGPU)
// ============================================================================

fn readback_gpu_buffer(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv().map_err(|_| {
        RenderHardwareError::Execution("late frame warp readback channel closed".into())
    })??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("late frame warp map failed: {e}")))?;
    let bytes = mapped[..byte_len].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(bytes)
}

/// Dispatch [`LATE_FRAME_WARP_WGSL`] on any `wgpu 30` hardware adapter (Metal / Vulkan / WebGPU).
///
/// When `config.enabled == false`, immediately returns the input color buffer with zero GPU work.
pub fn eval_late_frame_warp_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    old_color: &[[f32; 4]],
    old_depth: &[f32],
    hud_mask: &[f32],
    uniforms: &FrameWarpUniforms,
    config: &FrameWarpConfig,
) -> Result<FrameWarpOutput, RenderHardwareError> {
    let width = uniforms.width.max(1);
    let height = uniforms.height.max(1);
    let pixel_count = (width as usize) * (height as usize);
    if old_color.len() != pixel_count
        || old_depth.len() != pixel_count
        || hud_mask.len() != pixel_count
    {
        return Err(RenderHardwareError::Execution(format!(
            "late_frame_warp buffer length mismatch: expected {pixel_count} pixels, got color={} depth={} hud={}",
            old_color.len(),
            old_depth.len(),
            hud_mask.len()
        )));
    }

    if !config.enabled {
        return Ok(FrameWarpOutput {
            color: old_color.to_vec(),
            width,
            height,
            warped_pixels: 0,
            inpainted_pixels: 0,
            hud_preserved_pixels: 0,
            bypassed: true,
            gpu_elapsed_ms: 0.0,
        });
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("late_frame_warp_wgsl"),
        source: wgpu::ShaderSource::Wgsl(LATE_FRAME_WARP_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("late_frame_warp_bgl"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            wgpu::BindGroupLayoutEntry {
                binding: 7,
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
        label: Some("late_frame_warp_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let make_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    let pipe_depth = make_pipeline("cs_warp_depth_splat");
    let pipe_scatter = make_pipeline("cs_warp_color_scatter");
    let pipe_resolve = make_pipeline("cs_resolve_inpaint");

    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_uniforms"),
        contents: bytemuck::bytes_of(uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let old_color_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_old_color"),
        contents: bytemuck::cast_slice(old_color),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let old_depth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_old_depth"),
        contents: bytemuck::cast_slice(old_depth),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hud_mask_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_hud_mask"),
        contents: bytemuck::cast_slice(hud_mask),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let init_invalid = vec![WARP_INVALID_U32; pixel_count];
    let warp_depth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_depth_atomic"),
        contents: bytemuck::cast_slice(&init_invalid),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let warp_src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_src_atomic"),
        contents: bytemuck::cast_slice(&init_invalid),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let color_byte_len = pixel_count * std::mem::size_of::<[f32; 4]>();
    let out_color_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("late_frame_warp_out_color"),
        size: color_byte_len as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stats_init = [0u32; 4];
    let stats_byte_len = std::mem::size_of_val(&stats_init);
    let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("late_frame_warp_stats"),
        contents: bytemuck::cast_slice(&stats_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let out_color_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("late_frame_warp_out_color_staging"),
        size: color_byte_len as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("late_frame_warp_stats_staging"),
        size: stats_byte_len as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("late_frame_warp_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: old_color_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: old_depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: hud_mask_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: warp_depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: warp_src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_color_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: stats_buf.as_entire_binding(),
            },
        ],
    });

    let wg_x = width.div_ceil(LATE_FRAME_WARP_WORKGROUP_DIM);
    let wg_y = height.div_ceil(LATE_FRAME_WARP_WORKGROUP_DIM);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("late_frame_warp_encoder"),
    });

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_warp_depth_splat"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe_depth);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_warp_color_scatter"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe_scatter);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_resolve_inpaint"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe_resolve);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    encoder.copy_buffer_to_buffer(
        &out_color_buf,
        0,
        &out_color_staging,
        0,
        color_byte_len as u64,
    );
    encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_staging, 0, stats_byte_len as u64);

    let gpu_start = Instant::now();
    queue.submit(Some(encoder.finish()));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let gpu_elapsed_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

    let color_bytes = readback_gpu_buffer(device, &out_color_staging, color_byte_len)?;
    let stats_bytes = readback_gpu_buffer(device, &stats_staging, stats_byte_len)?;

    let out_color: Vec<[f32; 4]> = bytemuck::cast_slice(&color_bytes).to_vec();
    let stats_out: &[u32] = bytemuck::cast_slice(&stats_bytes);

    Ok(FrameWarpOutput {
        color: out_color,
        width,
        height,
        warped_pixels: stats_out[0],
        inpainted_pixels: stats_out[1],
        hud_preserved_pixels: stats_out[2],
        bypassed: false,
        gpu_elapsed_ms,
    })
}

// ============================================================================
// 5. Unit & Live Metal GPU Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgpu_backend::WgpuRenderDevice;
    use bevy_math::Vec3;

    /// Helper: synthesize a deterministic scene with a sky/wall background (`depth = 0.92`),
    /// a bright foreground pillar (`depth = 0.35`), and an optional top-left HUD badge.
    fn make_synthetic_scene(
        width: u32,
        height: u32,
        with_hud: bool,
    ) -> (Vec<[f32; 4]>, Vec<f32>, Vec<f32>) {
        let count = (width as usize) * (height as usize);
        let mut color = vec![[0.0_f32; 4]; count];
        let mut depth = vec![0.92_f32; count];
        let mut hud = vec![0.0_f32; count];

        for y in 0..height {
            for x in 0..width {
                let idx = (y as usize) * (width as usize) + (x as usize);
                // Smooth teal-blue background gradient so border/disocclusion fills are obvious.
                let u = (x as f32) / (width as f32);
                let v = (y as f32) / (height as f32);
                color[idx] = [0.10 + 0.15 * u, 0.35 + 0.10 * v, 0.70, 1.0];
                depth[idx] = 0.92;

                // Foreground bright-red pillar in the center-left.
                if x >= width / 3 && x < width / 2 && y >= height / 4 && y < (3 * height) / 4 {
                    color[idx] = [0.95, 0.12, 0.08, 1.0];
                    depth[idx] = 0.35;
                }

                // Optional top-left HUD bar (distinct crisp gold).
                if with_hud && x < width / 4 && y < height / 6 {
                    color[idx] = [1.0, 0.85, 0.15, 1.0];
                    hud[idx] = 1.0;
                }
            }
        }
        (color, depth, hud)
    }

    #[test]
    fn uniforms_are_16_byte_aligned_and_disabled_config_bypasses() {
        assert_eq!(std::mem::size_of::<FrameWarpUniforms>(), 160);
        assert_eq!(std::mem::size_of::<FrameWarpUniforms>() % 16, 0);

        let (w, h) = (32, 24);
        let (color, depth, hud) = make_synthetic_scene(w, h, true);
        let old_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.6, 0.0), 60.0, w as f32 / h as f32);
        let mut new_cam = old_cam;
        new_cam.rotation = Quat::from_rotation_y(0.12);

        let disabled = FrameWarpConfig::disabled();
        let uniforms = FrameWarpUniforms::from_cameras(&old_cam, &new_cam, w, h, &disabled);
        let out = eval_late_frame_warp_cpu(&color, &depth, &hud, &uniforms, &disabled);

        assert!(out.bypassed);
        assert_eq!(out.color, color, "disabled warp must return input verbatim");
        assert_eq!(out.warped_pixels, 0);
        assert_eq!(out.inpainted_pixels, 0);
    }

    #[test]
    fn identity_camera_zero_error_passthrough() {
        let (w, h) = (64, 48);
        let (color, depth, hud) = make_synthetic_scene(w, h, true);
        let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 65.0, w as f32 / h as f32);
        let cfg = FrameWarpConfig::default();
        let uniforms = FrameWarpUniforms::from_cameras(&cam, &cam, w, h, &cfg);

        let out = eval_late_frame_warp_cpu(&color, &depth, &hud, &uniforms, &cfg);
        assert!(!out.bypassed);
        assert_eq!(
            out.inpainted_pixels, 0,
            "identity camera should produce zero holes"
        );

        let mut max_err = 0.0_f32;
        for (a, b) in color.iter().zip(out.color.iter()) {
            for ch in 0..4 {
                max_err = max_err.max((a[ch] - b[ch]).abs());
            }
        }
        assert_eq!(
            max_err, 0.0,
            "identity camera reprojection must be exact zero-error passthrough"
        );
    }

    #[test]
    fn hud_masked_pixels_stay_100_percent_unwarped_under_rotation() {
        let (w, h) = (64, 48);
        let (color, depth, hud) = make_synthetic_scene(w, h, true);
        let old_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 0.0), 60.0, w as f32 / h as f32);
        let mut new_cam = old_cam;
        // Yaw + pitch rotation right before present.
        new_cam.rotation = Quat::from_euler(EulerRot::YXZ, 0.14, 0.06, 0.0);

        let cfg = FrameWarpConfig::default();
        let uniforms = FrameWarpUniforms::from_cameras(&old_cam, &new_cam, w, h, &cfg);
        let out = eval_late_frame_warp_cpu(&color, &depth, &hud, &uniforms, &cfg);

        let mut hud_count = 0u32;
        for idx in 0..color.len() {
            if hud[idx] > 0.5 {
                hud_count += 1;
                assert_eq!(
                    out.color[idx], color[idx],
                    "HUD pixel {idx} must remain 100% unwarped under camera rotation"
                );
            }
        }
        assert!(hud_count > 0);
        assert_eq!(out.hud_preserved_pixels, hud_count);
    }

    #[test]
    fn disocclusion_hole_inpainting_fills_exposed_border_with_background_no_nan() {
        let (w, h) = (64, 48);
        let (color, depth, hud) = make_synthetic_scene(w, h, false);
        let old_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 0.0), 60.0, w as f32 / h as f32);
        // Rotate camera to the right AND translate slightly sideways to create both an exposed
        // screen border and a disoccluded strip next to the foreground pillar.
        let mut new_cam = old_cam;
        new_cam.rotation = Quat::from_rotation_y(-0.08);
        new_cam.position.x += 0.35;

        let cfg = FrameWarpConfig {
            inpaint_radius: 6,
            ..FrameWarpConfig::default()
        };
        let uniforms = FrameWarpUniforms::from_cameras(&old_cam, &new_cam, w, h, &cfg);
        let out = eval_late_frame_warp_cpu(&color, &depth, &hud, &uniforms, &cfg);

        assert!(
            out.inpainted_pixels > 0,
            "camera rotation + parallax shift must expose disoccluded hole pixels"
        );

        // Verify zero NaNs / infinities anywhere and exposed rightmost column filled with blue bg.
        for (idx, px) in out.color.iter().enumerate() {
            for ch in 0..4 {
                assert!(
                    px[ch].is_finite(),
                    "pixel {idx} channel {ch} must be finite after inpainting"
                );
            }
        }
        let border_sample = out.color[(h as usize / 2) * (w as usize) + (w as usize - 1)];
        assert!(
            border_sample[2] > 0.55 && border_sample[0] < 0.4,
            "exposed border pixel should inpaint with background blue, got {border_sample:?}"
        );
    }

    #[test]
    fn live_metal_gpu_cpu_parity_and_latency_budget_report() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live late_frame_warp GPU parity test"
            );
            return;
        };

        let (w, h) = (128, 72);
        let (color, depth, hud) = make_synthetic_scene(w, h, true);
        let old_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 0.0), 65.0, w as f32 / h as f32);
        let mut new_cam = old_cam;
        new_cam.rotation = Quat::from_euler(EulerRot::YXZ, -0.07, 0.03, 0.0);
        new_cam.position.x += 0.20;

        let cfg = FrameWarpConfig::default();
        let uniforms = FrameWarpUniforms::from_cameras(&old_cam, &new_cam, w, h, &cfg);

        let cpu = eval_late_frame_warp_cpu(&color, &depth, &hud, &uniforms, &cfg);
        let gpu = eval_late_frame_warp_gpu(device, queue, &color, &depth, &hud, &uniforms, &cfg)
            .expect("live Metal GPU late_frame_warp dispatch must succeed");

        assert_eq!(gpu.width, cpu.width);
        assert_eq!(gpu.height, cpu.height);
        assert_eq!(
            gpu.hud_preserved_pixels, cpu.hud_preserved_pixels,
            "HUD pixel count mismatch between Metal GPU and CPU"
        );

        let mut max_diff = 0.0_f32;
        let mut mismatched_pixels = 0usize;
        for (g, c) in gpu.color.iter().zip(cpu.color.iter()) {
            let mut px_diff = 0.0_f32;
            for ch in 0..4 {
                assert!(g[ch].is_finite(), "GPU output must never contain NaN/Inf");
                px_diff = px_diff.max((g[ch] - c[ch]).abs());
            }
            if px_diff > 1e-3 {
                mismatched_pixels += 1;
            }
            max_diff = max_diff.max(px_diff);
        }

        // Allow rare 1-ULP boundary rounding differences on pixel centers across GPU/CPU FMA,
        // while requiring >99.5% tight parity and exact HUD preservation.
        let match_ratio = 1.0 - (mismatched_pixels as f64) / (color.len() as f64);
        let [budget_30, budget_60] =
            LatencyBudgetComparison::standard_30_60_report(gpu.gpu_elapsed_ms as f32);

        println!(
            "[Metal GPU Late Frame Warp] {}x{} warped={} inpainted={} hud={} elapsed={:.3} ms | parity={:.3}% (max_diff={:.5}) | saved@30fps={:.2} ms ({:.1}%) saved@60fps={:.2} ms ({:.1}%)",
            w,
            h,
            gpu.warped_pixels,
            gpu.inpainted_pixels,
            gpu.hud_preserved_pixels,
            gpu.gpu_elapsed_ms,
            match_ratio * 100.0,
            max_diff,
            budget_30.saved_ms,
            budget_30.reduction_percent,
            budget_60.saved_ms,
            budget_60.reduction_percent,
        );

        assert!(
            match_ratio >= 0.995,
            "Metal GPU / CPU parity ratio {match_ratio:.4} fell below 99.5% (mismatched={mismatched_pixels})"
        );
        if device_wrap.hardware_capabilities().device_type != wgpu::DeviceType::Cpu {
            assert!(budget_30.saved_ms > 20.0, "30 FPS warp should save >20 ms");
            assert!(budget_60.saved_ms > 5.0, "60 FPS warp should save >5 ms");
        }
    }
}
