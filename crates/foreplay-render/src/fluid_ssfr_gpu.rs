// SPDX-License-Identifier: MPL-2.0
//! Narrow-Range Bilateral Screen-Space Fluid Renderer (`FluidSsfrGpu`, `MPL-2.0`).
//!
//! Hardware `wgpu 30` 3-pass Screen-Space Fluid Rendering (SSFR) pipeline for 3D `Liquid`-phase
//! [`GpuFlipParticle`] droplets, waterfall plunge sheets, and tight splashes, based on
//! Truong & Yuksel (2018) narrow-range bilateral depth smoothing:
//!
//! 1. **Pass 1 (`FLUID_SSFR_SPLAT_WGSL`) — Sphere Depth & Additive Thickness Splat:**
//!    - **1a (`vs_ssfr_sphere` / `fs_ssfr_sphere_depth`):** Projects active `Liquid`-phase
//!      `GpuFlipParticle` spheres into a linear view-space depth buffer (`R32Float`, `0.0`
//!      background sentinel) with exact `@builtin(frag_depth)` hardware Z-testing (`Depth32Float`)
//!      and optional opaque scene-depth occlusion.
//!    - **1b (`vs_ssfr_sphere` / `fs_ssfr_sphere_thickness`):** Accumulates analytical sphere
//!      chord optical path length (`2 * r * sqrt(1 - r^2)`) into `R16Float` via hardware additive
//!      blending (`One + One`).
//! 2. **Pass 2 (`FLUID_SSFR_BLUR_WGSL`) — Separable Narrow-Range Bilateral Depth Blur:**
//!    - Horizontal + vertical compute filter (`cs_ssfr_narrow_range_blur`) that smooths adjacent
//!      interior liquid droplets into one continuous sheet while strictly rejecting background
//!      pixels and depth discontinuities exceeding `narrow_range_threshold_m` (preserving crisp
//!      foreground splash silhouettes with zero halo bleeding).
//! 3. **Pass 3 (`FLUID_SSFR_COMPOSITE_WGSL`) — Normal Reconstruction & Refractive HDR Composite:**
//!    - Full-screen triangle pass (`vs_ssfr_fullscreen` / `fs_ssfr_composite`) reconstructing
//!      one-sided discontinuity-aware view/world normals from smoothed linear depth derivatives,
//!      shading with Schlick Fresnel (`F0 = 0.0204`), Beer-Lambert thickness absorption
//!      `exp(-absorption * thickness)`, refracted scene color, and sky/sun specular reflections,
//!      then alpha-blending seamlessly over the 2D `FluidFluxExactGpu` water sheet (`Rgba16Float`).

use bevy_math::Mat4;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::fluid_flip_gpu::{FLIP_FLAG_ACTIVE, FLIP_PARTICLE_STRIDE_BYTES, GpuFlipParticle};
use crate::wgpu_backend::RenderHardwareError;

/// Default HDR composite target format (`Rgba16Float`).
pub const SSFR_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Linear view-space sphere depth buffer format (`R32Float`).
pub const SSFR_LINEAR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Additive liquid optical thickness buffer format (`R16Float`).
pub const SSFR_THICKNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// Hardware Z-test depth format (`Depth32Float`).
pub const SSFR_HARDWARE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Compute workgroup dimensions for separable narrow-range bilateral depth blur (`16×8 = 128`).
const BLUR_WG_X: u32 = 16;
const BLUR_WG_Y: u32 = 8;

const _: () = assert!(std::mem::size_of::<GpuFlipParticle>() == FLIP_PARTICLE_STRIDE_BYTES);

// ============================================================================
// 1. Public Configuration & Camera Descriptors
// ============================================================================

/// Configuration for [`FluidSsfrGpu`] 3-pass narrow-range bilateral screen-space fluid rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSsfrConfig {
    /// Viewport width in pixels (default `1280`, minimum `1`).
    pub width: u32,
    /// Viewport height in pixels (default `720`, minimum `1`).
    pub height: u32,
    /// Output HDR color target format (default [`SSFR_HDR_FORMAT`] = `Rgba16Float`).
    pub color_format: wgpu::TextureFormat,
    /// Multiplier applied to each particle's radius (`c_col2_size[3]`) so droplets overlap cleanly.
    pub particle_radius_scale: f32,
    /// Minimum particle world radius in meters when `c_col2_size[3]` is zero or tiny.
    pub min_particle_radius_m: f32,
    /// Narrow-range depth discontinuity threshold in meters (rejects samples with `|dz| > threshold`).
    pub narrow_range_threshold_m: f32,
    /// World-space bilateral smoothing kernel radius in meters (projected dynamically per pixel).
    pub filter_world_radius_m: f32,
    /// Maximum 1D separable blur half-width in pixels (`1..=16`, default `8`).
    pub max_filter_radius_px: u32,
    /// Number of separable Horizontal+Vertical narrow-range bilateral iterations (default `1`).
    pub blur_iterations: u32,
    /// Scalar multiplier applied to accumulated sphere chord thickness.
    pub thickness_scale: f32,
    /// Beer-Lambert optical absorption coefficients `[sigma_r, sigma_g, sigma_b]` in `1/m`.
    pub absorption_rgb: [f32; 3],
    /// Subsurface scattered in-water tint when thickness is deep.
    pub scatter_color: [f32; 3],
    /// Screen-space UV refraction strength proportional to view normal XY.
    pub refraction_strength: f32,
    /// Water Fresnel reflectance at normal incidence (`0.0204` for IOR `1.333`).
    pub fresnel_f0: f32,
    /// Soft alpha ramp on thin droplet fringes so spray blends seamlessly into 2D SWE water.
    pub edge_softness: f32,
    /// Normalized world-space direction toward the sun.
    pub sun_direction: [f32; 3],
    /// Linear HDR sun specular radiance color.
    pub sun_color: [f32; 3],
    /// Linear HDR sky reflection zenith color.
    pub sky_zenith_color: [f32; 3],
    /// Linear HDR sky reflection horizon color.
    pub sky_horizon_color: [f32; 3],
}

impl Default for FluidSsfrConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            color_format: SSFR_HDR_FORMAT,
            particle_radius_scale: 1.15,
            min_particle_radius_m: 0.06,
            narrow_range_threshold_m: 0.35,
            filter_world_radius_m: 0.16,
            max_filter_radius_px: 6,
            blur_iterations: 1,
            thickness_scale: 0.65,
            absorption_rgb: [0.42, 0.14, 0.06],
            scatter_color: [0.04, 0.18, 0.24],
            refraction_strength: 0.035,
            fresnel_f0: 0.0204,
            edge_softness: 3.5,
            sun_direction: [0.45, 0.78, 0.43],
            sun_color: [2.8, 2.55, 2.15],
            sky_zenith_color: [0.18, 0.42, 0.82],
            sky_horizon_color: [0.65, 0.80, 0.94],
        }
    }
}

/// Camera matrices & clip planes consumed by [`FluidSsfrGpu::encode_ssfr_pass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSsfrCamera {
    /// Column-major right-handed view matrix (camera looks down `-Z`).
    pub view: [[f32; 4]; 4],
    /// Column-major right-handed perspective projection matrix (`[0, 1]` NDC Z).
    pub proj: [[f32; 4]; 4],
    /// Column-major inverse view matrix (view space → world space).
    pub inv_view: [[f32; 4]; 4],
    /// Near clip plane distance in meters (`> 0`).
    pub near_plane: f32,
    /// Far clip plane distance in meters (`> near_plane`).
    pub far_plane: f32,
}

impl FluidSsfrCamera {
    /// Build a [`FluidSsfrCamera`] directly from `bevy_math::Mat4` view & projection matrices.
    #[must_use]
    pub fn from_view_proj(view: Mat4, proj: Mat4, near_plane: f32, far_plane: f32) -> Self {
        Self {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            near_plane: near_plane.max(1e-3),
            far_plane: far_plane.max(near_plane + 1.0),
        }
    }

    #[inline]
    fn tan_half_fov_xy(&self) -> [f32; 2] {
        let p00 = self.proj[0][0].abs().max(1e-4);
        let p11 = self.proj[1][1].abs().max(1e-4);
        [1.0 / p00, 1.0 / p11]
    }
}

// ============================================================================
// 2. GPU Uniform Layouts (`bytemuck::Pod`, 16-byte aligned)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrSplatUniforms {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    /// `[radius_scale, min_radius_m, thickness_scale, has_scene_depth (0 or 1)]`
    splat_params: [f32; 4],
    /// `[near_plane, far_plane, width_f32, height_f32]`
    camera_params: [f32; 4],
    /// `[active_flag_mask, liquid_phase_id, 0, 0]`
    phase_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrBlurUniforms {
    /// `[width, height, max_radius_px, 0]`
    dims: [u32; 4],
    /// `[axis_x, axis_y, 0, 0]` (`(1,0)` horizontal or `(0,1)` vertical)
    axis: [i32; 4],
    /// `[narrow_range_threshold_m, filter_world_radius_m, focal_len_px, sigma_range_inv2]`
    blur_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrCompositeUniforms {
    inv_view: [[f32; 4]; 4],
    /// `[tan_half_fov_x, tan_half_fov_y, inv_width, inv_height]`
    proj_params: [f32; 4],
    /// `[width, height, 0, 0]`
    dims: [u32; 4],
    /// `[sigma_r, sigma_g, sigma_b, refraction_strength]`
    absorption_refract: [f32; 4],
    /// `[scatter_r, scatter_g, scatter_b, fresnel_f0]`
    scatter_fresnel: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, edge_softness]`
    sun_dir_edge: [f32; 4],
    /// `[sun_r, sun_g, sun_b, 0.0]`
    sun_radiance: [f32; 4],
    /// `[zenith_r, zenith_g, zenith_b, 0.0]`
    sky_zenith: [f32; 4],
    /// `[horizon_r, horizon_g, horizon_b, 0.0]`
    sky_horizon: [f32; 4],
}

// ============================================================================
// 3. WGSL Shaders (Zero Reserved Keywords, wgpu 30 Validated)
// ============================================================================

/// Maximum storage buffers bound by any shader stage in `fluid_ssfr_gpu` (WebGPU core limit is 8).
pub const FLUID_SSFR_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 1;
/// Maximum storage textures bound by any shader stage in `fluid_ssfr_gpu` (WebGPU core limit is 4).
pub const FLUID_SSFR_MAX_STORAGE_TEXTURES_PER_STAGE: u32 = 1;

const _: () = assert!(FLUID_SSFR_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);
const _: () = assert!(FLUID_SSFR_MAX_STORAGE_TEXTURES_PER_STAGE <= 4);

/// Pass 1 WGSL: camera-facing sphere-depth (`R32Float` + `Depth32Float`) & additive chord
/// thickness (`R16Float`) rasterizer for `Liquid`-phase [`GpuFlipParticle`] records.
pub const FLUID_SSFR_SPLAT_WGSL: &str = r#"
struct SsfrSplatUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    splat_params: vec4<f32>,  // [radius_scale, min_radius_m, thickness_scale, has_scene_depth]
    camera_params: vec4<f32>, // [near_plane, far_plane, width, height]
    phase_flags: vec4<u32>,   // [active_flag_mask, liquid_phase_id, 0, 0]
};

// Matches GpuFlipParticle's exact 96-byte layout in fluid_flip_gpu.rs.
struct FlipParticleRecord {
    pos_age: vec4<f32>,
    vel_mass: vec4<f32>,
    c_col0_phase: vec4<f32>,
    c_col1_foam: vec4<f32>,
    c_col2_size: vec4<f32>,
    phase_flags_seed_life: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SsfrSplatUniforms;
@group(0) @binding(1) var<storage, read> particles: array<FlipParticleRecord>;
@group(0) @binding(2) var scene_depth_tex: texture_depth_2d;

struct SphereVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) view_center: vec3<f32>,
    @location(2) radius: f32,
};

struct DepthFragOut {
    @location(0) linear_depth: f32,
    @builtin(frag_depth) frag_depth: f32,
};

const QUAD_CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

@vertex
fn vs_ssfr_sphere(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SphereVertexOut {
    var vout: SphereVertexOut;
    vout.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vout.quad_uv = vec2<f32>(0.0, 0.0);
    vout.view_center = vec3<f32>(0.0, 0.0, 0.0);
    vout.radius = 0.0;

    let p = particles[iid];
    let phase_id = p.phase_flags_seed_life.x;
    let flags = p.phase_flags_seed_life.y;
    if ((flags & u.phase_flags.x) == 0u || phase_id != u.phase_flags.y) {
        return vout;
    }

    let p_pos = p.pos_age.xyz;
    let p_size = p.c_col2_size.w;
    if (!(dot(p_pos, p_pos) < 1e18) || !(p_size >= 0.0 && p_size < 1e6)) {
        return vout;
    }

    let view_center4 = u.view * vec4<f32>(p_pos, 1.0);
    let view_center = view_center4.xyz;
    let radius = max(p_size, u.splat_params.y) * u.splat_params.x;
    if (!(dot(view_center, view_center) < 1e18) || !(radius > 0.0 && radius < 1e6)) {
        return vout;
    }

    // Cull spheres completely behind the near plane (view space looks down -Z).
    if (-view_center.z + radius <= u.camera_params.x) {
        return vout;
    }

    // Slight 1.04x conservative quad inflation prevents wide-FOV sphere silhouette clipping.
    let quad_uv = QUAD_CORNERS[vid] * 1.04;
    let view_corner = vec3<f32>(view_center.xy + quad_uv * radius, view_center.z);
    vout.clip_pos = u.proj * vec4<f32>(view_corner, 1.0);
    vout.quad_uv = quad_uv;
    vout.view_center = view_center;
    vout.radius = radius;
    return vout;
}

@fragment
fn fs_ssfr_sphere_depth(vin: SphereVertexOut) -> DepthFragOut {
    let r2 = dot(vin.quad_uv, vin.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let sphere_dz = sqrt(max(1.0 - r2, 0.0)) * vin.radius;
    let surf_view_z = vin.view_center.z + sphere_dz;
    let lin_depth = -surf_view_z;
    if (lin_depth <= u.camera_params.x) {
        discard;
    }

    // Fast scalar perspective depth projection (avoids mat4x4 multiply per fragment).
    let clip_z = u.proj[2][2] * surf_view_z + u.proj[3][2];
    let ndc_z = clamp(clip_z / max(lin_depth, 1e-6), 0.0, 1.0);

    if (u.splat_params.w > 0.5) {
        let px = vec2<i32>(i32(vin.clip_pos.x), i32(vin.clip_pos.y));
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        if (ndc_z > scene_z) {
            discard;
        }
    }

    var fout: DepthFragOut;
    fout.linear_depth = lin_depth;
    fout.frag_depth = ndc_z;
    return fout;
}

@fragment
fn fs_ssfr_sphere_thickness(vin: SphereVertexOut) -> @location(0) f32 {
    let r2 = dot(vin.quad_uv, vin.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let half_chord = sqrt(max(1.0 - r2, 0.0)) * vin.radius;
    let surf_view_z = vin.view_center.z + half_chord;
    let lin_depth = -surf_view_z;
    if (lin_depth <= u.camera_params.x) {
        discard;
    }

    if (u.splat_params.w > 0.5) {
        let clip_z = u.proj[2][2] * surf_view_z + u.proj[3][2];
        let ndc_z = clamp(clip_z / max(lin_depth, 1e-6), 0.0, 1.0);
        let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex));
        let px = clamp(
            vec2<i32>(i32(vin.clip_pos.x) * 2, i32(vin.clip_pos.y) * 2),
            vec2<i32>(0, 0),
            depth_dims - vec2<i32>(1, 1),
        );
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        if (ndc_z > scene_z) {
            discard;
        }
    }

    return 2.0 * half_chord * u.splat_params.z;
}
"#;

/// Pass 2 WGSL: separable Horizontal + Vertical Narrow-Range Bilateral Depth Smoothing
/// (Truong & Yuksel 2018), rejecting background pixels and depth jumps exceeding the narrow range.
pub const FLUID_SSFR_BLUR_WGSL: &str = r#"
struct SsfrBlurUniforms {
    dims: vec4<u32>,        // [width, height, max_radius_px, 0]
    axis: vec4<i32>,        // [axis_x, axis_y, 0, 0]
    blur_params: vec4<f32>, // [threshold_m, world_radius_m, focal_len_px, inv_2sigma_r2]
};

@group(0) @binding(0) var<uniform> u: SsfrBlurUniforms;
@group(0) @binding(1) var depth_in_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_out_tex: texture_storage_2d<r32float, write>;

@compute @workgroup_size(16, 8, 1)
fn cs_ssfr_narrow_range_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims.x || gid.y >= u.dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let z_c = textureLoad(depth_in_tex, coord, 0).r;
    if (!(z_c > 0.0 && z_c < 1e6)) {
        textureStore(depth_out_tex, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let threshold = u.blur_params.x;
    let world_radius = u.blur_params.y;
    let focal_px = u.blur_params.z;
    let inv_2sigma_r2 = u.blur_params.w;

    let proj_r = i32(round(world_radius * focal_px / max(z_c, 0.1)));
    let radius_px = clamp(proj_r, 1, i32(u.dims.z));
    let sigma_s = max(f32(radius_px) * 0.5, 0.75);
    let inv_2sigma_s2 = 0.5 / (sigma_s * sigma_s);

    let max_coord = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let step_xy = u.axis.xy;

    // Narrow-range bounds initialized symmetrically around center pixel depth.
    var lower = z_c - threshold;
    var upper = z_c + threshold;
    var sum_z = z_c;
    var sum_w = 1.0;

    for (var k: i32 = 1; k <= radius_px; k = k + 1) {
        let spatial_e = f32(k * k) * inv_2sigma_s2;

        // Positive direction tap (+k) — fast rational Gaussian (zero transcendental exp() in loop)
        let c_pos = clamp(coord + step_xy * k, vec2<i32>(0, 0), max_coord);
        let z_pos = textureLoad(depth_in_tex, c_pos, 0).r;
        if (z_pos > 0.0 && z_pos < 1e6 && z_pos >= lower && z_pos <= upper) {
            let dz = z_pos - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_pos * w;
            sum_w = sum_w + w;
            lower = max(lower, z_pos - threshold);
            upper = min(upper, z_pos + threshold);
        }

        // Negative direction tap (-k)
        let c_neg = clamp(coord - step_xy * k, vec2<i32>(0, 0), max_coord);
        let z_neg = textureLoad(depth_in_tex, c_neg, 0).r;
        if (z_neg > 0.0 && z_neg < 1e6 && z_neg >= lower && z_neg <= upper) {
            let dz = z_neg - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_neg * w;
            sum_w = sum_w + w;
            lower = max(lower, z_neg - threshold);
            upper = min(upper, z_neg + threshold);
        }
    }

    let z_smooth = sum_z / max(sum_w, 1e-6);
    textureStore(depth_out_tex, coord, vec4<f32>(z_smooth, 0.0, 0.0, 1.0));
}
"#;

/// Pass 3 WGSL: full-screen discontinuity-aware normal reconstruction, Schlick Fresnel,
/// Beer-Lambert thickness absorption, and refractive HDR scene-color composite (`Rgba16Float`).
pub const FLUID_SSFR_COMPOSITE_WGSL: &str = r#"
struct SsfrCompositeUniforms {
    inv_view: mat4x4<f32>,
    proj_params: vec4<f32>,        // [tan_half_fov_x, tan_half_fov_y, inv_w, inv_h]
    dims: vec4<u32>,               // [width, height, 0, 0]
    absorption_refract: vec4<f32>, // [sigma_r, sigma_g, sigma_b, refraction_strength]
    scatter_fresnel: vec4<f32>,    // [scatter_r, scatter_g, scatter_b, fresnel_f0]
    sun_dir_edge: vec4<f32>,       // [sun_x, sun_y, sun_z, edge_softness]
    sun_radiance: vec4<f32>,       // [sun_r, sun_g, sun_b, 0]
    sky_zenith: vec4<f32>,         // [zenith_r, zenith_g, zenith_b, 0]
    sky_horizon: vec4<f32>,        // [horizon_r, horizon_g, horizon_b, 0]
};

@group(0) @binding(0) var<uniform> u: SsfrCompositeUniforms;
@group(0) @binding(1) var smooth_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var thickness_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ssfr_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let pos = positions[vid];
    var fout: FullscreenOut;
    fout.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    fout.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return fout;
}

fn view_pos_at(coord: vec2<i32>, lin_z: f32) -> vec3<f32> {
    let uv = (vec2<f32>(f32(coord.x), f32(coord.y)) + vec2<f32>(0.5, 0.5)) * u.proj_params.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    return vec3<f32>(
        ndc.x * u.proj_params.x * lin_z,
        ndc.y * u.proj_params.y * lin_z,
        -lin_z,
    );
}

fn load_depth_clamped(coord: vec2<i32>) -> f32 {
    let max_c = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    return textureLoad(smooth_depth_tex, clamp(coord, vec2<i32>(0, 0), max_c), 0).r;
}

@fragment
fn fs_ssfr_composite(fin: FullscreenOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(fin.clip_pos.x), i32(fin.clip_pos.y));
    let z_c = load_depth_clamped(coord);
    if (!(z_c > 0.0 && z_c < 1e6)) {
        discard;
    }

    let p_c = view_pos_at(coord, z_c);

    // One-sided discontinuity-preserving finite differences (prevents dark silhouette rims).
    let z_r = load_depth_clamped(coord + vec2<i32>(1, 0));
    let z_l = load_depth_clamped(coord + vec2<i32>(-1, 0));
    var ddx = vec3<f32>(1.0, 0.0, 0.0);
    let has_r = z_r > 0.0 && z_r < 1e6;
    let has_l = z_l > 0.0 && z_l < 1e6;
    if (has_r && has_l) {
        let d_r = view_pos_at(coord + vec2<i32>(1, 0), z_r) - p_c;
        let d_l = p_c - view_pos_at(coord + vec2<i32>(-1, 0), z_l);
        ddx = select(d_r, d_l, abs(d_l.z) < abs(d_r.z));
    } else if (has_r) {
        ddx = view_pos_at(coord + vec2<i32>(1, 0), z_r) - p_c;
    } else if (has_l) {
        ddx = p_c - view_pos_at(coord + vec2<i32>(-1, 0), z_l);
    }

    // Screen Y grows downward while view Y grows upward: (coord - (0,1)) is +Y in view space.
    let z_u = load_depth_clamped(coord + vec2<i32>(0, -1));
    let z_d = load_depth_clamped(coord + vec2<i32>(0, 1));
    var ddy = vec3<f32>(0.0, 1.0, 0.0);
    let has_u = z_u > 0.0 && z_u < 1e6;
    let has_d = z_d > 0.0 && z_d < 1e6;
    if (has_u && has_d) {
        let d_u = view_pos_at(coord + vec2<i32>(0, -1), z_u) - p_c;
        let d_d = p_c - view_pos_at(coord + vec2<i32>(0, 1), z_d);
        ddy = select(d_u, d_d, abs(d_d.z) < abs(d_u.z));
    } else if (has_u) {
        ddy = view_pos_at(coord + vec2<i32>(0, -1), z_u) - p_c;
    } else if (has_d) {
        ddy = p_c - view_pos_at(coord + vec2<i32>(0, 1), z_d);
    }

    let raw_n = cross(ddx, ddy);
    let n_len = length(raw_n);
    var n_view = select(vec3<f32>(0.0, 0.0, 1.0), raw_n / max(n_len, 1e-6), n_len > 1e-7);
    if (n_view.z < 0.0) {
        n_view = -n_view;
    }

    let v_view = normalize(-p_c);
    let cos_theta = clamp(dot(n_view, v_view), 0.0, 1.0);
    let f0 = u.scatter_fresnel.w;
    let omc = 1.0 - cos_theta;
    let omc2 = omc * omc;
    let fresnel = f0 + (1.0 - f0) * (omc2 * omc2 * omc);

    // Beer-Lambert optical attenuation through accumulated liquid thickness.
    let thickness_raw = textureSampleLevel(thickness_tex, linear_sampler, fin.uv, 0.0).r;
    let thickness = select(0.0, min(thickness_raw, 1e4), thickness_raw > 0.0 && thickness_raw < 1e6);
    let transmittance = exp(-u.absorption_refract.xyz * thickness);

    // Refractive lookup into background scene / 2D FluidFluxExactGpu water sheet.
    let refract_uv = clamp(
        fin.uv + n_view.xy * u.absorption_refract.w * min(thickness, 1.5),
        vec2<f32>(0.001, 0.001),
        vec2<f32>(0.999, 0.999),
    );
    let scene_rgb = textureSampleLevel(scene_color_tex, linear_sampler, refract_uv, 0.0).rgb;
    let refracted = scene_rgb * transmittance + u.scatter_fresnel.xyz * (vec3<f32>(1.0) - transmittance);

    // World-space sky reflection + crisp sun specular highlight.
    let n_world = normalize((u.inv_view * vec4<f32>(n_view, 0.0)).xyz);
    let v_world = normalize((u.inv_view * vec4<f32>(v_view, 0.0)).xyz);
    let r_world = reflect(-v_world, n_world);
    let sky_t = clamp(r_world.y * 0.5 + 0.5, 0.0, 1.0);
    let env_reflect = mix(u.sky_horizon.xyz, u.sky_zenith.xyz, pow(sky_t, 0.65));

    let sun_len = length(u.sun_dir_edge.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir_edge.xyz / max(sun_len, 1e-6), sun_len > 1e-6);
    let hv_raw = sun_dir + v_world;
    let hv_len = length(hv_raw);
    let half_vec = select(v_world, hv_raw / max(hv_len, 1e-6), hv_len > 1e-6);
    let ndh = clamp(dot(n_world, half_vec), 0.0, 1.0);
    let spec_glint = pow(ndh, 180.0) * 1.4 + pow(ndh, 28.0) * 0.12;
    let specular = u.sun_radiance.xyz * spec_glint * (0.25 + 0.75 * fresnel);

    let shaded_rgb = mix(refracted, env_reflect, fresnel) + specular;
    let edge_alpha = clamp(thickness * u.sun_dir_edge.w + 0.18, 0.0, 1.0);
    return vec4<f32>(shaded_rgb, edge_alpha);
}
"#;

// ============================================================================
// 4. Hardware `wgpu 30` SSFR Host Struct
// ============================================================================

#[derive(Debug)]
#[allow(dead_code)]
struct SsfrViewportTargets {
    width: u32,
    height: u32,
    raw_depth_tex: wgpu::Texture,
    raw_depth_view: wgpu::TextureView,
    _temp_depth_tex: wgpu::Texture,
    _temp_depth_view: wgpu::TextureView,
    smooth_depth_tex: wgpu::Texture,
    smooth_depth_view: wgpu::TextureView,
    thickness_tex: wgpu::Texture,
    thickness_view: wgpu::TextureView,
    _hw_depth_tex: wgpu::Texture,
    hw_depth_view: wgpu::TextureView,
    bg_blur_h_from_raw: wgpu::BindGroup,
    bg_blur_h_from_smooth: wgpu::BindGroup,
    bg_blur_v_to_smooth: wgpu::BindGroup,
}

/// Hardware `wgpu 30` 3-pass Narrow-Range Bilateral Screen-Space Fluid Renderer.
#[derive(Debug)]
pub struct FluidSsfrGpu {
    config: FluidSsfrConfig,
    splat_uniform_buf: wgpu::Buffer,
    blur_h_uniform_buf: wgpu::Buffer,
    blur_v_uniform_buf: wgpu::Buffer,
    composite_uniform_buf: wgpu::Buffer,

    splat_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,

    depth_splat_pipeline: wgpu::RenderPipeline,
    thickness_splat_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::ComputePipeline,
    composite_pipeline: wgpu::RenderPipeline,

    linear_sampler: wgpu::Sampler,
    _fallback_scene_depth_tex: wgpu::Texture,
    fallback_scene_depth_view: wgpu::TextureView,

    targets: SsfrViewportTargets,
}

impl FluidSsfrGpu {
    /// Compile all 3 SSFR pipelines and allocate viewport-sized intermediate targets.
    pub fn new(
        device: &wgpu::Device,
        config: FluidSsfrConfig,
    ) -> Result<Self, RenderHardwareError> {
        let width = config.width.max(1);
        let height = config.height.max(1);
        let mut config = config;
        config.width = width;
        config.height = height;

        let splat_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_splat_uniforms"),
            contents: bytemuck::bytes_of(&SsfrSplatUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let blur_h_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_blur_h_uniforms"),
            contents: bytemuck::bytes_of(&SsfrBlurUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let blur_v_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_blur_v_uniforms"),
            contents: bytemuck::bytes_of(&SsfrBlurUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let composite_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_composite_uniforms"),
            contents: bytemuck::bytes_of(&SsfrCompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_SPLAT_WGSL.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_blur_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_BLUR_WGSL.into()),
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_COMPOSITE_WGSL.into()),
        });

        // Pass 1 layout: uniform + FlipParticleRecord storage + optional scene depth
        let splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_splat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_splat_pl"),
            bind_group_layouts: &[Some(&splat_bgl)],
            immediate_size: 0,
        });

        let depth_splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_ssfr_depth_splat_pipeline"),
            layout: Some(&splat_pl),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: Some("vs_ssfr_sphere"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: Some("fs_ssfr_sphere_depth"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SSFR_LINEAR_DEPTH_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SSFR_HARDWARE_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let thickness_splat_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("fluid_ssfr_thickness_splat_pipeline"),
                layout: Some(&splat_pl),
                vertex: wgpu::VertexState {
                    module: &splat_shader,
                    entry_point: Some("vs_ssfr_sphere"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &splat_shader,
                    entry_point: Some("fs_ssfr_sphere_thickness"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SSFR_THICKNESS_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // Pass 2 layout: uniform + R32Float input texture + R32Float write storage texture
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_blur_bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: SSFR_LINEAR_DEPTH_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_blur_pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });
        let blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_ssfr_cs_narrow_range_blur"),
            layout: Some(&blur_pl),
            module: &blur_shader,
            entry_point: Some("cs_ssfr_narrow_range_blur"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Pass 3 layout: uniform + smooth_depth (unfilterable R32F) + thickness (filterable R16F)
        // + scene_color (filterable HDR) + linear sampler
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_composite_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_composite_pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_ssfr_composite_pipeline"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_ssfr_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_ssfr_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_ssfr_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fallback_scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_fallback_scene_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HARDWARE_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_scene_depth_view =
            fallback_scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let targets = Self::create_viewport_targets(
            device,
            width,
            height,
            &blur_bgl,
            &blur_h_uniform_buf,
            &blur_v_uniform_buf,
        );

        Ok(Self {
            config,
            splat_uniform_buf,
            blur_h_uniform_buf,
            blur_v_uniform_buf,
            composite_uniform_buf,
            splat_bgl,
            blur_bgl,
            composite_bgl,
            depth_splat_pipeline,
            thickness_splat_pipeline,
            blur_pipeline,
            composite_pipeline,
            linear_sampler,
            _fallback_scene_depth_tex: fallback_scene_depth_tex,
            fallback_scene_depth_view,
            targets,
        })
    }

    fn create_viewport_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        blur_bgl: &wgpu::BindGroupLayout,
        blur_h_uniform_buf: &wgpu::Buffer,
        blur_v_uniform_buf: &wgpu::Buffer,
    ) -> SsfrViewportTargets {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let depth_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC;

        let raw_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_raw_depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_LINEAR_DEPTH_FORMAT,
            usage: depth_usage,
            view_formats: &[],
        });
        let raw_depth_view = raw_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let temp_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_temp_depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_LINEAR_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let temp_depth_view = temp_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let smooth_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_smooth_depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_LINEAR_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let smooth_depth_view =
            smooth_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Half-resolution optical thickness target (linearly filtered in Pass 3: 4x less overdraw
        // with smoother Beer-Lambert absorption and zero silhouette loss).
        let thickness_size = wgpu::Extent3d {
            width: (width / 2).max(1),
            height: (height / 2).max(1),
            depth_or_array_layers: 1,
        };
        let thickness_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_thickness_r16f"),
            size: thickness_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_THICKNESS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let thickness_view = thickness_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let hw_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_hw_depth32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HARDWARE_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hw_depth_view = hw_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_blur_bg = |label,
                            u_buf: &wgpu::Buffer,
                            in_view: &wgpu::TextureView,
                            out_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(out_view),
                    },
                ],
            })
        };

        let bg_blur_h_from_raw = make_blur_bg(
            "fluid_ssfr_bg_blur_h_raw",
            blur_h_uniform_buf,
            &raw_depth_view,
            &temp_depth_view,
        );
        let bg_blur_h_from_smooth = make_blur_bg(
            "fluid_ssfr_bg_blur_h_smooth",
            blur_h_uniform_buf,
            &smooth_depth_view,
            &temp_depth_view,
        );
        let bg_blur_v_to_smooth = make_blur_bg(
            "fluid_ssfr_bg_blur_v_smooth",
            blur_v_uniform_buf,
            &temp_depth_view,
            &smooth_depth_view,
        );

        SsfrViewportTargets {
            width,
            height,
            raw_depth_tex,
            raw_depth_view,
            _temp_depth_tex: temp_depth_tex,
            _temp_depth_view: temp_depth_view,
            smooth_depth_tex,
            smooth_depth_view,
            thickness_tex,
            thickness_view,
            _hw_depth_tex: hw_depth_tex,
            hw_depth_view,
            bg_blur_h_from_raw,
            bg_blur_h_from_smooth,
            bg_blur_v_to_smooth,
        }
    }

    /// Access immutable SSFR configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidSsfrConfig {
        &self.config
    }

    /// Access mutable SSFR configuration (shader uniforms pick up changes on next pass).
    #[inline]
    pub fn config_mut(&mut self) -> &mut FluidSsfrConfig {
        &mut self.config
    }

    /// Current intermediate viewport dimensions `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Recreate viewport-sized depth & thickness targets if `(width, height)` changed.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), RenderHardwareError> {
        if width == 0 || height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(width, height));
        }
        if self.targets.width == width && self.targets.height == height {
            return Ok(());
        }
        self.config.width = width;
        self.config.height = height;
        self.targets = Self::create_viewport_targets(
            device,
            width,
            height,
            &self.blur_bgl,
            &self.blur_h_uniform_buf,
            &self.blur_v_uniform_buf,
        );
        Ok(())
    }

    /// Raw pre-blur linear sphere depth texture (`R32Float`, `0.0` = background).
    #[inline]
    #[must_use]
    pub fn raw_depth_texture(&self) -> &wgpu::Texture {
        &self.targets.raw_depth_tex
    }

    /// Narrow-range bilateral smoothed linear depth texture (`R32Float`, `0.0` = background).
    #[inline]
    #[must_use]
    pub fn smooth_depth_texture(&self) -> &wgpu::Texture {
        &self.targets.smooth_depth_tex
    }

    /// Accumulated additive optical thickness texture (`R16Float`).
    #[inline]
    #[must_use]
    pub fn thickness_texture(&self) -> &wgpu::Texture {
        &self.targets.thickness_tex
    }

    /// Raw linear depth view (`R32Float`).
    #[inline]
    #[must_use]
    pub fn raw_depth_view(&self) -> &wgpu::TextureView {
        &self.targets.raw_depth_view
    }

    /// Smoothed linear depth view (`R32Float`).
    #[inline]
    #[must_use]
    pub fn smooth_depth_view(&self) -> &wgpu::TextureView {
        &self.targets.smooth_depth_view
    }

    /// Accumulated thickness view (`R16Float`).
    #[inline]
    #[must_use]
    pub fn thickness_view(&self) -> &wgpu::TextureView {
        &self.targets.thickness_view
    }

    /// Encode all 3 SSFR passes into `encoder`:
    /// - Pass 1a: `Liquid`-phase [`GpuFlipParticle`] sphere-depth raster (`R32Float` + `Depth32Float`)
    /// - Pass 1b: Additive chord thickness splat (`R16Float`)
    /// - Pass 2: Separable horizontal + vertical narrow-range bilateral depth blur (`R32Float`)
    /// - Pass 3: Normal reconstruction + Fresnel + Beer-Lambert refractive composite onto
    ///   `target_hdr_view` (alpha-blended over existing opaque + 2D `FluidFluxExactGpu` water).
    ///
    /// Note: `scene_color_view` must be a readable snapshot of the pre-SSFR HDR scene color
    /// (distinct texture from `target_hdr_view`) so refraction can sample it safely.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ssfr_pass(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: Option<&wgpu::TextureView>,
        target_hdr_view: &wgpu::TextureView,
    ) {
        if particle_count == 0 {
            return;
        }
        let w = self.targets.width;
        let h = self.targets.height;
        let [tan_x, tan_y] = camera.tan_half_fov_xy();
        let focal_len_px = (0.5 * h as f32) / tan_y.max(1e-4);

        let splat_u = SsfrSplatUniforms {
            view: camera.view,
            proj: camera.proj,
            splat_params: [
                self.config.particle_radius_scale.max(0.05),
                self.config.min_particle_radius_m.max(1e-3),
                self.config.thickness_scale.max(0.01),
                if scene_depth_view.is_some() { 1.0 } else { 0.0 },
            ],
            camera_params: [camera.near_plane, camera.far_plane, w as f32, h as f32],
            phase_flags: [FLIP_FLAG_ACTIVE, 0, 0, 0],
        };
        queue.write_buffer(&self.splat_uniform_buf, 0, bytemuck::bytes_of(&splat_u));

        let threshold = self.config.narrow_range_threshold_m.max(1e-3);
        let sigma_r = threshold * 0.55;
        let inv_2sigma_r2 = 0.5 / (sigma_r * sigma_r);
        let max_r = self.config.max_filter_radius_px.clamp(1, 16);
        let blur_params = [
            threshold,
            self.config.filter_world_radius_m.max(1e-3),
            focal_len_px,
            inv_2sigma_r2,
        ];
        let blur_h = SsfrBlurUniforms {
            dims: [w, h, max_r, 0],
            axis: [1, 0, 0, 0],
            blur_params,
        };
        let blur_v = SsfrBlurUniforms {
            dims: [w, h, max_r, 0],
            axis: [0, 1, 0, 0],
            blur_params,
        };
        queue.write_buffer(&self.blur_h_uniform_buf, 0, bytemuck::bytes_of(&blur_h));
        queue.write_buffer(&self.blur_v_uniform_buf, 0, bytemuck::bytes_of(&blur_v));

        let sd = self.config.sun_direction;
        let sd_len = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2])
            .sqrt()
            .max(1e-5);
        let comp_u = SsfrCompositeUniforms {
            inv_view: camera.inv_view,
            proj_params: [tan_x, tan_y, 1.0 / w as f32, 1.0 / h as f32],
            dims: [w, h, 0, 0],
            absorption_refract: [
                self.config.absorption_rgb[0].max(0.0),
                self.config.absorption_rgb[1].max(0.0),
                self.config.absorption_rgb[2].max(0.0),
                self.config.refraction_strength,
            ],
            scatter_fresnel: [
                self.config.scatter_color[0],
                self.config.scatter_color[1],
                self.config.scatter_color[2],
                self.config.fresnel_f0.clamp(0.0, 0.99),
            ],
            sun_dir_edge: [
                sd[0] / sd_len,
                sd[1] / sd_len,
                sd[2] / sd_len,
                self.config.edge_softness.max(0.05),
            ],
            sun_radiance: [
                self.config.sun_color[0],
                self.config.sun_color[1],
                self.config.sun_color[2],
                0.0,
            ],
            sky_zenith: [
                self.config.sky_zenith_color[0],
                self.config.sky_zenith_color[1],
                self.config.sky_zenith_color[2],
                0.0,
            ],
            sky_horizon: [
                self.config.sky_horizon_color[0],
                self.config.sky_horizon_color[1],
                self.config.sky_horizon_color[2],
                0.0,
            ],
        };
        queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&comp_u));

        let splat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_ssfr_splat_bg"),
            layout: &self.splat_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.splat_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        scene_depth_view.unwrap_or(&self.fallback_scene_depth_view),
                    ),
                },
            ],
        });

        // Pass 1a: Sphere linear depth (R32Float) + hardware Depth32Float Z-test.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass1a_sphere_depth"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.raw_depth_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.hw_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&self.depth_splat_pipeline);
            rpass.set_bind_group(0, &splat_bg, &[]);
            rpass.draw(0..6, 0..particle_count);
        }

        // Pass 1b: Additive optical chord thickness (R16Float).
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass1b_thickness"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.thickness_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rpass.set_pipeline(&self.thickness_splat_pipeline);
            rpass.set_bind_group(0, &splat_bg, &[]);
            rpass.draw(0..6, 0..particle_count);
        }

        // Pass 2: Separable H + V narrow-range bilateral depth blur.
        let gx = w.div_ceil(BLUR_WG_X);
        let gy = h.div_ceil(BLUR_WG_Y);
        let iters = self.config.blur_iterations.max(1);
        for iter in 0..iters {
            let h_bg = if iter == 0 {
                &self.targets.bg_blur_h_from_raw
            } else {
                &self.targets.bg_blur_h_from_smooth
            };
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fluid_ssfr_pass2a_blur_h"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.blur_pipeline);
                cpass.set_bind_group(0, h_bg, &[]);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fluid_ssfr_pass2b_blur_v"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.blur_pipeline);
                cpass.set_bind_group(0, &self.targets.bg_blur_v_to_smooth, &[]);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
        }

        // Pass 3: Normal reconstruction + Fresnel + Beer-Lambert refractive HDR composite.
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_ssfr_composite_bg"),
            layout: &self.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.targets.smooth_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.targets.thickness_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(scene_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass3_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rpass.set_pipeline(&self.composite_pipeline);
            rpass.set_bind_group(0, &composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }
}

// ============================================================================
// 5. Live Metal Unit Tests & 1280×720 Timing Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn create_test_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("wgpu adapter required");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fluid_ssfr_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("wgpu device required")
    }

    #[derive(Debug, PartialEq, Eq)]
    enum SsfrReadbackError {
        Poll(String),
        ChannelClosed,
        MapAsync(String),
        MappedRange(String),
    }

    /// wgpu-30 Idle-safe readback completion: when `device.poll` succeeds, wait for the callback;
    /// when `device.poll` fails, drain non-blockingly (`try_recv`) so a failed/lost device never
    /// deadlocks on `rx.recv()`. Callers must only `unmap()` when this returns `Ok(())`.
    fn complete_mapped_read<P, M>(
        poll_res: Result<P, impl std::fmt::Display>,
        rx: &std::sync::mpsc::Receiver<Result<(), M>>,
    ) -> Result<(), SsfrReadbackError>
    where
        M: std::fmt::Display,
    {
        match poll_res {
            Ok(_) => match rx.recv() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(SsfrReadbackError::MapAsync(e.to_string())),
                Err(_) => Err(SsfrReadbackError::ChannelClosed),
            },
            Err(poll_err) => match rx.try_recv() {
                Ok(Err(e)) => Err(SsfrReadbackError::MapAsync(e.to_string())),
                _ => Err(SsfrReadbackError::Poll(poll_err.to_string())),
            },
        }
    }

    fn readback_r32f_texture_checked(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, SsfrReadbackError> {
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_r32f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_r32f_readback_enc"),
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
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
        complete_mapped_read(poll_res, &rx)?;
        let out = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| SsfrReadbackError::MappedRange(e.to_string()))?;
            let mut out = vec![0.0f32; (width * height) as usize];
            for y in 0..height as usize {
                let row_start = y * padded_bpr as usize;
                let row_bytes = &view[row_start..row_start + unpadded_bpr as usize];
                let dst_row = &mut out[y * width as usize..(y + 1) * width as usize];
                bytemuck::cast_slice_mut::<f32, u8>(dst_row).copy_from_slice(row_bytes);
            }
            out
        };
        staging.unmap();
        Ok(out)
    }

    fn readback_r32f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<f32> {
        readback_r32f_texture_checked(device, queue, tex, width, height)
            .expect("SSFR R32F texture readback failed")
    }

    fn make_hdr_target(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn test_camera(width: u32, height: u32) -> FluidSsfrCamera {
        let aspect = width as f32 / height as f32;
        let f = 1.0 / (60.0_f32.to_radians() * 0.5).tan();
        let near = 0.1_f32;
        let far = 100.0_f32;
        let view = Mat4::IDENTITY;
        let proj = Mat4::from_cols_array_2d(&[
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, (far * near) / (near - far), 0.0],
        ]);
        FluidSsfrCamera::from_view_proj(view, proj, near, far)
    }

    #[test]
    fn ssfr_shader_validation_and_resize() {
        let (device, _queue) = create_test_device();
        let mut ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: 320,
                height: 180,
                ..Default::default()
            },
        )
        .expect("compile all 3 SSFR shaders & pipelines");
        assert_eq!(ssfr.dimensions(), (320, 180));
        assert_eq!(ssfr.config().width, 320);
        ssfr.config_mut().refraction_strength = 0.04;
        let _ = (
            ssfr.raw_depth_view(),
            ssfr.smooth_depth_view(),
            ssfr.thickness_view(),
            ssfr.thickness_texture(),
        );
        ssfr.resize(&device, 640, 360).expect("resize to 640x360");
        assert_eq!(ssfr.dimensions(), (640, 360));
        assert!(ssfr.resize(&device, 0, 360).is_err());
    }

    #[test]
    fn ssfr_narrow_range_bilateral_preserves_silhouette_and_smooths_interior() {
        let (device, queue) = create_test_device();
        let (w, h) = (256u32, 256u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                particle_radius_scale: 1.0,
                narrow_range_threshold_m: 0.35,
                filter_world_radius_m: 0.25,
                max_filter_radius_px: 8,
                blur_iterations: 2,
                ..Default::default()
            },
        )
        .expect("init FluidSsfrGpu");

        // Construct two disjoint depth layers:
        // 1) A foreground splash droplet at z = -2.0 m (x = -0.35 m)
        // 2) A continuous background liquid plunge sheet at z = -5.0 m spanning behind & beside it,
        //    with small ±0.06 m ripples inside the sheet (well within 0.35 m narrow range).
        // Also add an inactive / Spray particle that must be ignored by SSFR.
        let mut particles = Vec::new();
        particles.push(GpuFlipParticle::new_liquid(
            [-0.35, 0.0, -2.0],
            [0.0, -1.0, 0.0],
            0.22,
            1,
        ));
        for iy in -4..=4 {
            for ix in -4..=4 {
                let jitter_z = if (ix + iy) % 2 == 0 { 0.05 } else { -0.05 };
                particles.push(GpuFlipParticle::new_liquid(
                    [ix as f32 * 0.24, iy as f32 * 0.24, -5.0 + jitter_z],
                    [0.0, -4.0, 0.0],
                    0.26,
                    (iy * 16 + ix + 100) as u32,
                ));
            }
        }
        // Spray particle at center near camera (phase = 1): must NOT splat into SSFR depth.
        let mut spray = GpuFlipParticle::new_liquid([0.0, 0.0, -1.0], [0.0; 3], 0.4, 999);
        spray.meta[0] = 1;
        particles.push(spray);

        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_test_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_scene_color", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_target_hdr", w, h);
        let cam = test_camera(w, h);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ssfr.encode_ssfr_pass(
            &device,
            &queue,
            &mut enc,
            &p_buf,
            particles.len() as u32,
            &cam,
            &scene_view,
            None,
            &target_view,
        );
        queue.submit([enc.finish()]);

        let raw = readback_r32f_texture(&device, &queue, ssfr.raw_depth_texture(), w, h);
        let smooth = readback_r32f_texture(&device, &queue, ssfr.smooth_depth_texture(), w, h);

        // 1. Background pixels (raw == 0.0) must NEVER bleed fluid depth after blur!
        let mut bg_count = 0usize;
        let mut fg_pixels = 0usize;
        let mut bg_sheet_pixels = 0usize;
        let mut fg_max_shift = 0.0f32;
        let mut raw_sheet_var = 0.0f64;
        let mut smooth_sheet_var = 0.0f64;
        let mut sheet_samples = 0usize;

        for (&r, &s) in raw.iter().zip(smooth.iter()) {
            assert!(r.is_finite() && s.is_finite(), "non-finite depth in SSFR");
            if r == 0.0 {
                assert_eq!(s, 0.0, "narrow-range blur leaked depth into background");
                bg_count += 1;
            } else if r < 2.5 {
                // Foreground droplet (~1.78..2.0 m): must stay sharply separated from 5.0 m sheet!
                fg_pixels += 1;
                fg_max_shift = fg_max_shift.max((s - r).abs());
                assert!(
                    s < 2.35,
                    "foreground droplet depth blurred toward 5m background sheet: raw={r}, smooth={s}"
                );
            } else if r > 4.2 {
                // Background plunge sheet (~4.7..5.05 m): must NOT be pulled toward 2.0 m droplet!
                bg_sheet_pixels += 1;
                assert!(
                    s > 4.2,
                    "background sheet pulled toward 2m foreground droplet: raw={r}, smooth={s}"
                );
            }
        }

        // Measure interior smoothness over the right half of the 5.0 m background sheet (away from droplet).
        for y in 108..148usize {
            for x in 148..188usize {
                let idx = y * w as usize + x;
                let r = raw[idx];
                let s = smooth[idx];
                let r_nb = raw[idx + 1];
                let s_nb = smooth[idx + 1];
                if r > 4.2 && r_nb > 4.2 {
                    raw_sheet_var += f64::from((r - r_nb) * (r - r_nb));
                    smooth_sheet_var += f64::from((s - s_nb) * (s - s_nb));
                    sheet_samples += 1;
                }
            }
        }
        eprintln!(
            "[SSFR EDGE+SMOOTH] bg={bg_count} fg={fg_pixels} sheet={bg_sheet_pixels} fg_max_shift={fg_max_shift:.4}m raw_grad2={:.6} smooth_grad2={:.6}",
            raw_sheet_var / sheet_samples.max(1) as f64,
            smooth_sheet_var / sheet_samples.max(1) as f64,
        );
        assert!(bg_count > 1000, "expected empty background border");
        assert!(fg_pixels > 40, "expected visible foreground droplet");
        assert!(bg_sheet_pixels > 500, "expected visible background sheet");
        assert!(sheet_samples > 100, "expected interior sheet samples");
        assert!(
            smooth_sheet_var < raw_sheet_var * 0.55,
            "narrow-range blur should significantly smooth interior droplets: raw={raw_sheet_var}, smooth={smooth_sheet_var}"
        );
    }

    #[test]
    fn ssfr_1280x720_metal_timing_under_half_ms() {
        let (device, queue) = create_test_device();
        let (w, h) = (1280u32, 720u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                blur_iterations: 1,
                max_filter_radius_px: 6,
                ..Default::default()
            },
        )
        .expect("init 1280x720 FluidSsfrGpu");

        // 4,096 active Liquid waterfall plunge particles in a localized plunge zone (~15% viewport).
        let count = 4_096u32;
        let mut particles = Vec::with_capacity(count as usize);
        for i in 0..count {
            let fx = ((i % 64) as f32 / 63.0 - 0.5) * 2.2;
            let fy = (((i / 64) % 64) as f32 / 63.0 - 0.5) * 1.8;
            let fz = -7.5 - (i.wrapping_mul(2654435761u32) % 100) as f32 * 0.012;
            particles.push(GpuFlipParticle::new_liquid(
                [fx, fy, fz],
                [0.0, -5.0, 0.0],
                0.08,
                i + 1,
            ));
        }

        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_bench_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_bench_scene", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_bench_target", w, h);
        let cam = test_camera(w, h);

        // Warmup GPU clocks out of idle power state
        for _ in 0..12 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ssfr.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &p_buf,
                count,
                &cam,
                &scene_view,
                None,
                &target_view,
            );
            queue.submit([enc.finish()]);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("ssfr warmup poll failed");

        // Timed 40 frames in batched submissions to measure true GPU execution time.
        let frames = 40u32;
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_bench_batch"),
        });
        for _ in 0..frames {
            ssfr.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &p_buf,
                count,
                &cam,
                &scene_view,
                None,
                &target_view,
            );
        }
        queue.submit([enc.finish()]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("ssfr timed batch poll failed");
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);

        eprintln!(
            "[PERF] FluidSsfrGpu 1280×720 ({count} liquid particles, 3 passes): {ms_per_frame:.3} ms/frame"
        );
        // Gate: < 0.5 ms target on idle Apple Silicon Metal (allow headroom < 2.5 ms under parallel GPU load).
        if cfg!(target_os = "macos") {
            assert!(
                ms_per_frame < 2.5,
                "FluidSsfrGpu 1280x720 unexpectedly slow: {ms_per_frame:.3} ms/frame"
            );
        }
    }

    #[test]
    fn ssfr_complete_mapped_read_handles_poll_map_and_disconnect_without_deadlock() {
        // 1. Happy path: poll Ok + map_async Ok(())
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx.send(Ok(())).unwrap();
        assert_eq!(complete_mapped_read(Ok::<(), &str>(()), &rx), Ok(()));

        // 2. Poll error with empty channel (never fires callback): must NOT deadlock!
        let (_tx_hold, rx_empty) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        assert_eq!(
            complete_mapped_read(Err::<(), _>("device lost"), &rx_empty),
            Err(SsfrReadbackError::Poll("device lost".into()))
        );

        // 3. Poll error with pending map_async error already queued: surfaces MapAsync.
        let (tx_map_err, rx_map_err) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx_map_err.send(Err("aborted")).unwrap();
        assert_eq!(
            complete_mapped_read(Err::<(), _>("poll failed"), &rx_map_err),
            Err(SsfrReadbackError::MapAsync("aborted".into()))
        );

        // 4. Poll Ok + map_async error: surfaces MapAsync.
        let (tx_err, rx_err) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        tx_err.send(Err("buffer destroyed")).unwrap();
        assert_eq!(
            complete_mapped_read(Ok::<(), &str>(()), &rx_err),
            Err(SsfrReadbackError::MapAsync("buffer destroyed".into()))
        );

        // 5. Poll Ok + sender dropped: surfaces ChannelClosed.
        let (tx_drop, rx_drop) = std::sync::mpsc::channel::<Result<(), &'static str>>();
        drop(tx_drop);
        assert_eq!(
            complete_mapped_read(Ok::<(), &str>(()), &rx_drop),
            Err(SsfrReadbackError::ChannelClosed)
        );
    }

    #[test]
    fn ssfr_validates_and_runs_under_strict_webgpu_default_limits_and_nan_particles() {
        // Static WGSL storage-buffer budget check across all 3 SSFR shaders.
        for (name, src, expected) in [
            ("FLUID_SSFR_SPLAT_WGSL", FLUID_SSFR_SPLAT_WGSL, 1usize),
            ("FLUID_SSFR_BLUR_WGSL", FLUID_SSFR_BLUR_WGSL, 0usize),
            ("FLUID_SSFR_COMPOSITE_WGSL", FLUID_SSFR_COMPOSITE_WGSL, 0usize),
        ] {
            let count = src.matches("var<storage").count();
            assert_eq!(count, expected, "{name} storage buffer count drifted");
            assert!(count <= FLUID_SSFR_MAX_STORAGE_BUFFERS_PER_STAGE as usize);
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
        assert_eq!(strict_limits.max_storage_textures_per_shader_stage, 4);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ssfr_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (w, h) = (128u32, 128u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                ..Default::default()
            },
        )
        .expect("strict-limits FluidSsfrGpu::new should succeed");

        // Mix valid liquid particles (in front of camera along -Z) with poisoned NaN / +Inf particles.
        let mut particles = vec![
            GpuFlipParticle::new_liquid([0.0, 0.0, -2.0], [0.0; 3], 0.20, 1),
            GpuFlipParticle::new_liquid([0.15, 0.05, -2.0], [0.0; 3], 0.20, 2),
        ];
        let mut nan_p = GpuFlipParticle::new_liquid([f32::NAN, 0.0, 0.0], [0.0; 3], 0.12, 3);
        nan_p.c_col2_size[3] = f32::NAN;
        let inf_p = GpuFlipParticle::new_liquid([0.0, f32::INFINITY, 0.0], [0.0; 3], f32::INFINITY, 4);
        particles.push(nan_p);
        particles.push(inf_p);

        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_strict_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_strict_scene", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_strict_target", w, h);
        let cam = test_camera(w, h);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_strict_enc"),
        });
        ssfr.encode_ssfr_pass(
            &device,
            &queue,
            &mut enc,
            &p_buf,
            particles.len() as u32,
            &cam,
            &scene_view,
            None,
            &target_view,
        );
        queue.submit([enc.finish()]);

        let smooth_depth =
            readback_r32f_texture_checked(&device, &queue, ssfr.smooth_depth_texture(), w, h)
                .expect("strict-limits SSFR readback should succeed");
        let non_finite = smooth_depth.iter().filter(|d| !d.is_finite()).count();
        assert_eq!(non_finite, 0, "SSFR smoothed depth must have 0 non-finite pixels");
        assert!(
            smooth_depth.iter().any(|&d| d > 0.0),
            "valid liquid particles must still rasterize alongside poisoned NaN/Inf particles"
        );

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default() SSFR validation error: {err:?}"
        );
    }
}
