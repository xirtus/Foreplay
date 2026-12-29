// SPDX-License-Identifier: MPL-2.0
//! Convergence Wave 8 (Lane 8B) — Hybrid Specular Raytracing & Radiance Cascades GI.
//!
//! Single-pass compute pipeline (`@workgroup_size(8, 8, 1)`) uniting:
//! 1. **Radiance Cascades multi-bounce diffuse GI** over a 3D hierarchical probe grid
//!    ([`GpuGiProbe`]) with cascade distance blending and hemisphere fallback.
//! 2. **Analytical/SDF Hybrid Specular Raymarch** against compact 48-byte scene occluders
//!    ([`GpuSdfOccluder`]: spheres and oriented/axis-aligned boxes with albedo, roughness,
//!    and HDR emissive radiance).
//! 3. **Short-range contact-shadow SDF raymarch** eliminating shadow-map bias detachment on
//!    grounded and fine-scale geometry.
//! 4. **Temporal ReSTIR-style exponential reservoir accumulation** ([`TemporalGiReservoir`])
//!    with luminance-clamped firefly rejection.
//!
//! Zero `unsafe` code. Validated live on Apple Silicon Metal via `wgpu 30`.

use std::f32::consts::PI;
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::rays_house::RaysHouseSurface;
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// 1. GPU-Aligned Data Structures (16-Byte Aligned, Zero Unsafe)
// ============================================================================

/// SDF primitive discriminator stored in `GpuSdfOccluder::pos_and_kind[3]`.
pub const SDF_OCCLUDER_SPHERE: f32 = 0.0;
/// Axis-aligned box primitive discriminator stored in `GpuSdfOccluder::pos_and_kind[3]`.
pub const SDF_OCCLUDER_BOX: f32 = 1.0;

/// Compact 48-byte, 16-byte-aligned SDF occluder / emissive reflector for hybrid specular
/// raymarching and short-range contact shadows.
///
/// Layout (48 bytes):
/// - `pos_and_kind`: `xyz` = world-space center, `w` = kind (`0.0` sphere, `1.0` box).
/// - `extent_and_roughness`: sphere radius in `x` (or box half-extents in `xyz`), `w` = roughness `[0.04, 1.0]`.
/// - `color_and_emissive`: `xyz` = linear RGB albedo / emission tint, `w` = emissive intensity (`0.0` non-emissive).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSdfOccluder {
    pub pos_and_kind: [f32; 4],
    pub extent_and_roughness: [f32; 4],
    pub color_and_emissive: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSdfOccluder>() == 48);
const _: () = assert!(std::mem::align_of::<GpuSdfOccluder>() == 4);

impl Default for GpuSdfOccluder {
    fn default() -> Self {
        Self::sphere(Vec3::ZERO, 0.5, Vec3::splat(0.5), 0.5)
    }
}

impl GpuSdfOccluder {
    /// Construct a non-emissive sphere SDF occluder.
    #[must_use]
    pub fn sphere(center: Vec3, radius: f32, albedo: Vec3, roughness: f32) -> Self {
        Self {
            pos_and_kind: [center.x, center.y, center.z, SDF_OCCLUDER_SPHERE],
            extent_and_roughness: [radius.max(0.01), 0.0, 0.0, roughness.clamp(0.04, 1.0)],
            color_and_emissive: [albedo.x, albedo.y, albedo.z, 0.0],
        }
    }

    /// Construct an emissive sphere SDF reflector/emitter.
    #[must_use]
    pub fn emissive_sphere(
        center: Vec3,
        radius: f32,
        color: Vec3,
        emissive_intensity: f32,
        roughness: f32,
    ) -> Self {
        Self {
            pos_and_kind: [center.x, center.y, center.z, SDF_OCCLUDER_SPHERE],
            extent_and_roughness: [radius.max(0.01), 0.0, 0.0, roughness.clamp(0.04, 1.0)],
            color_and_emissive: [color.x, color.y, color.z, emissive_intensity.max(0.0)],
        }
    }

    /// Construct a non-emissive axis-aligned box SDF occluder.
    #[must_use]
    pub fn box_occluder(center: Vec3, half_extents: Vec3, albedo: Vec3, roughness: f32) -> Self {
        Self {
            pos_and_kind: [center.x, center.y, center.z, SDF_OCCLUDER_BOX],
            extent_and_roughness: [
                half_extents.x.max(0.01),
                half_extents.y.max(0.01),
                half_extents.z.max(0.01),
                roughness.clamp(0.04, 1.0),
            ],
            color_and_emissive: [albedo.x, albedo.y, albedo.z, 0.0],
        }
    }

    /// Construct an emissive axis-aligned box SDF reflector/emitter.
    #[must_use]
    pub fn emissive_box(
        center: Vec3,
        half_extents: Vec3,
        color: Vec3,
        emissive_intensity: f32,
        roughness: f32,
    ) -> Self {
        Self {
            pos_and_kind: [center.x, center.y, center.z, SDF_OCCLUDER_BOX],
            extent_and_roughness: [
                half_extents.x.max(0.01),
                half_extents.y.max(0.01),
                half_extents.z.max(0.01),
                roughness.clamp(0.04, 1.0),
            ],
            color_and_emissive: [color.x, color.y, color.z, emissive_intensity.max(0.0)],
        }
    }
}

/// Radiance Cascades GI probe storing directional + multi-bounce irradiance (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGiProbe {
    /// `xyz` = world position, `w` = influence radius in meters.
    pub position_and_radius: [f32; 4],
    /// `xyz` = upper-hemisphere sky radiance RGB, `w` = cascade level (`0.0` near, `1.0` mid, `2.0` far).
    pub sky_radiance_and_cascade: [f32; 4],
    /// `xyz` = multi-bounce diffuse irradiance RGB, `w` = validity weight `[0.0, 1.0]`.
    pub bounce_radiance_and_validity: [f32; 4],
    /// `xyz` = dominant incoming irradiance unit direction, `w` = directional weight `[0.0, 1.0]`.
    pub dominant_dir_and_energy: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGiProbe>() == 64);

impl Default for GpuGiProbe {
    fn default() -> Self {
        Self::new(
            Vec3::new(0.0, 1.5, 0.0),
            8.0,
            0,
            Vec3::new(0.28, 0.36, 0.52),
            Vec3::new(0.22, 0.18, 0.14),
            Vec3::Y,
            0.5,
        )
    }
}

impl GpuGiProbe {
    /// Create a Radiance Cascade GI probe.
    #[must_use]
    pub fn new(
        position: Vec3,
        radius: f32,
        cascade_level: u32,
        sky_radiance: Vec3,
        bounce_radiance: Vec3,
        dominant_dir: Vec3,
        directional_energy: f32,
    ) -> Self {
        let dir = dominant_dir.normalize_or_zero();
        let dir = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::Y
        };
        Self {
            position_and_radius: [position.x, position.y, position.z, radius.max(0.1)],
            sky_radiance_and_cascade: [
                sky_radiance.x.max(0.0),
                sky_radiance.y.max(0.0),
                sky_radiance.z.max(0.0),
                cascade_level as f32,
            ],
            bounce_radiance_and_validity: [
                bounce_radiance.x.max(0.0),
                bounce_radiance.y.max(0.0),
                bounce_radiance.z.max(0.0),
                1.0,
            ],
            dominant_dir_and_energy: [dir.x, dir.y, dir.z, directional_energy.clamp(0.0, 1.0)],
        }
    }
}

/// Per-pixel temporal ReSTIR-style exponential GI + specular reservoir (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TemporalGiReservoir {
    /// `xyz` = accumulated combined indirect radiance (diffuse GI + specular), `w` = effective sample count `M`.
    pub radiance_and_weight: [f32; 4],
    /// `xyz` = accumulated specular reflection RGB, `w` = accumulated contact-shadow visibility `[0.0, 1.0]`.
    pub spec_and_shadow: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TemporalGiReservoir>() == 32);

/// Per-pixel G-buffer surface sample consumed by the hybrid RT/GI compute pass (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSurfacePixel {
    /// `xyz` = world position, `w` = `1.0` for valid geometry, `0.0` for sky.
    pub world_pos_and_valid: [f32; 4],
    /// `xyz` = world unit normal, `w` = perceptual roughness `[0.04, 1.0]`.
    pub normal_and_roughness: [f32; 4],
    /// `xyz` = linear RGB albedo, `w` = metallic `[0.0, 1.0]`.
    pub albedo_and_metallic: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSurfacePixel>() == 48);

impl Default for GpuSurfacePixel {
    fn default() -> Self {
        Self::sky()
    }
}

impl GpuSurfacePixel {
    /// Empty sky pixel (`valid = 0.0`).
    #[must_use]
    pub fn sky() -> Self {
        Self {
            world_pos_and_valid: [0.0, 0.0, 0.0, 0.0],
            normal_and_roughness: [0.0, 1.0, 0.0, 1.0],
            albedo_and_metallic: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Valid shaded surface pixel.
    #[must_use]
    pub fn surface(
        world_pos: Vec3,
        normal: Vec3,
        albedo: Vec3,
        roughness: f32,
        metallic: f32,
    ) -> Self {
        let n = normal.normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            Vec3::Y
        };
        Self {
            world_pos_and_valid: [world_pos.x, world_pos.y, world_pos.z, 1.0],
            normal_and_roughness: [n.x, n.y, n.z, roughness.clamp(0.04, 1.0)],
            albedo_and_metallic: [
                albedo.x.clamp(0.0, 1.0),
                albedo.y.clamp(0.0, 1.0),
                albedo.z.clamp(0.0, 1.0),
                metallic.clamp(0.0, 1.0),
            ],
        }
    }

    /// Convert a canonical 64-byte [`RaysHouseSurface`] into a [`GpuSurfacePixel`].
    #[inline]
    #[must_use]
    pub fn from_rays_house(surf: &RaysHouseSurface) -> Self {
        if surf.pos_depth[3] < 0.0 || !surf.pos_depth[3].is_finite() {
            return Self::sky();
        }
        Self::surface(
            Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]),
            Vec3::new(
                surf.normal_roughness[0],
                surf.normal_roughness[1],
                surf.normal_roughness[2],
            ),
            Vec3::new(
                surf.albedo_metallic[0],
                surf.albedo_metallic[1],
                surf.albedo_metallic[2],
            ),
            surf.normal_roughness[3],
            surf.albedo_metallic[3],
        )
    }

    /// Convert this [`GpuSurfacePixel`] into a canonical 64-byte [`RaysHouseSurface`].
    #[inline]
    #[must_use]
    pub fn to_rays_house(&self, linear_depth_m: f32, instance_id: u32) -> RaysHouseSurface {
        let depth = if self.world_pos_and_valid[3] < 0.5 {
            -1.0
        } else {
            linear_depth_m.max(0.0)
        };
        RaysHouseSurface {
            pos_depth: [
                self.world_pos_and_valid[0],
                self.world_pos_and_valid[1],
                self.world_pos_and_valid[2],
                depth,
            ],
            normal_roughness: self.normal_and_roughness,
            albedo_metallic: self.albedo_and_metallic,
            motion_flags_id: [0.0, 0.0, 0.0, instance_id as f32],
        }
    }
}

/// Uniform parameters for `HYBRID_RT_GI_WGSL` (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuHybridRtGiUniforms {
    /// `xyz` = camera world position, `w` = temporal `blend_alpha` `[0.01, 1.0]`.
    pub camera_pos_and_blend: [f32; 4],
    /// `xyz` = normalized direction toward key light/sun, `w` = contact-shadow max distance (m).
    pub sun_dir_and_shadow_dist: [f32; 4],
    /// `xyz` = key light linear RGB radiance, `w` = firefly luminance clamp.
    pub sun_color_and_firefly_clamp: [f32; 4],
    /// `xyz` = zenith sky RGB, `w` = specular ray max distance (m).
    pub sky_zenith_and_spec_dist: [f32; 4],
    /// `xyz` = horizon sky RGB, `w` = multi-bounce GI gain.
    pub sky_horizon_and_gi_boost: [f32; 4],
    /// `[width, height, probe_count, occluder_count]`.
    pub dims_and_counts: [u32; 4],
    /// `[frame_index, max_march_steps, contact_steps, 0]`.
    pub config_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuHybridRtGiUniforms>() == 112);

/// Scene input for the Hybrid Specular Raytracing & Radiance Cascades GI pass.
#[derive(Clone, Debug)]
pub struct HybridRtGiScene {
    pub width: u32,
    pub height: u32,
    pub camera_pos: Vec3,
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    pub blend_alpha: f32,
    pub firefly_clamp: f32,
    pub contact_shadow_max_dist: f32,
    pub specular_ray_max_dist: f32,
    pub gi_bounce_gain: f32,
    pub frame_index: u32,
    pub max_march_steps: u32,
    pub contact_steps: u32,
    pub surfaces: Vec<GpuSurfacePixel>,
    pub probes: Vec<GpuGiProbe>,
    pub occluders: Vec<GpuSdfOccluder>,
    pub history: Vec<TemporalGiReservoir>,
}

impl HybridRtGiScene {
    /// Construct a new scene with sensible physically-based defaults.
    #[must_use]
    pub fn new(width: u32, height: u32, camera_pos: Vec3) -> Self {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            camera_pos,
            sun_dir: Vec3::new(0.45, 0.82, 0.35).normalize(),
            sun_color: Vec3::new(2.8, 2.55, 2.25),
            sky_zenith: Vec3::new(0.16, 0.30, 0.58),
            sky_horizon: Vec3::new(0.42, 0.50, 0.62),
            blend_alpha: 0.25,
            firefly_clamp: 12.0,
            contact_shadow_max_dist: 2.0,
            specular_ray_max_dist: 24.0,
            gi_bounce_gain: 1.0,
            frame_index: 0,
            max_march_steps: 40,
            contact_steps: 20,
            surfaces: vec![GpuSurfacePixel::sky(); pixel_count],
            probes: Vec::new(),
            occluders: Vec::new(),
            history: vec![TemporalGiReservoir::default(); pixel_count],
        }
    }

    /// Construct a new scene directly from canonical [`RaysHouseSurface`] G-buffer records.
    #[must_use]
    pub fn from_rays_house_surfaces(
        width: u32,
        height: u32,
        camera_pos: Vec3,
        surfaces: &[RaysHouseSurface],
    ) -> Self {
        let mut scene = Self::new(width, height, camera_pos);
        let count = scene.surfaces.len().min(surfaces.len());
        for (dst, src) in scene.surfaces[..count].iter_mut().zip(&surfaces[..count]) {
            *dst = GpuSurfacePixel::from_rays_house(src);
        }
        scene
    }

    /// Pack scene parameters into [`GpuHybridRtGiUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms(&self) -> GpuHybridRtGiUniforms {
        let sun = self.sun_dir.normalize_or_zero();
        let sun = if sun.length_squared() > 1e-6 {
            sun
        } else {
            Vec3::Y
        };
        GpuHybridRtGiUniforms {
            camera_pos_and_blend: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                self.blend_alpha.clamp(0.01, 1.0),
            ],
            sun_dir_and_shadow_dist: [sun.x, sun.y, sun.z, self.contact_shadow_max_dist.max(0.05)],
            sun_color_and_firefly_clamp: [
                self.sun_color.x.max(0.0),
                self.sun_color.y.max(0.0),
                self.sun_color.z.max(0.0),
                self.firefly_clamp.max(0.5),
            ],
            sky_zenith_and_spec_dist: [
                self.sky_zenith.x.max(0.0),
                self.sky_zenith.y.max(0.0),
                self.sky_zenith.z.max(0.0),
                self.specular_ray_max_dist.max(0.5),
            ],
            sky_horizon_and_gi_boost: [
                self.sky_horizon.x.max(0.0),
                self.sky_horizon.y.max(0.0),
                self.sky_horizon.z.max(0.0),
                self.gi_bounce_gain.max(0.0),
            ],
            dims_and_counts: [
                self.width,
                self.height,
                self.probes.len() as u32,
                self.occluders.len() as u32,
            ],
            config_flags: [
                self.frame_index,
                self.max_march_steps.clamp(1, 128),
                self.contact_steps.clamp(1, 64),
                0,
            ],
        }
    }
}

/// Output of the Hybrid Specular Raytracing & Radiance Cascades GI pass.
#[derive(Clone, Debug)]
pub struct HybridRtGiOutput {
    pub width: u32,
    pub height: u32,
    /// Final shaded RGB in `xyz`, contact-shadow visibility `[0.0, 1.0]` in `w`.
    pub resolved_rgba: Vec<[f32; 4]>,
    /// Radiance Cascades multi-bounce diffuse GI in `xyz`, cascade probe coverage in `w`.
    pub diffuse_gi: Vec<[f32; 4]>,
    /// Hybrid SDF specular reflection radiance in `xyz`, SDF hit flag (`1.0` hit / `0.0` sky) in `w`.
    pub specular_rt: Vec<[f32; 4]>,
    /// Updated temporal ReSTIR-style reservoirs for next-frame accumulation.
    pub reservoirs: Vec<TemporalGiReservoir>,
    /// Compute dispatch + readback wall time in milliseconds (or CPU evaluation time).
    pub dispatch_ms: f64,
    /// `true` when executed on a hardware `wgpu::Device` (e.g. Apple Silicon Metal).
    pub used_hardware_gpu: bool,
}

// ============================================================================
// 2. WGSL Compute Shader (`@compute @workgroup_size(8, 8, 1)`)
// ============================================================================

/// Single-pass WGSL compute shader evaluating Radiance Cascades multi-bounce diffuse GI,
/// hybrid SDF specular reflection raymarching, short-range contact shadows, and temporal
/// ReSTIR-style exponential reservoir accumulation with firefly rejection.
pub const HYBRID_RT_GI_WGSL: &str = r#"
struct HybridRtGiUniforms {
    camera_pos_and_blend: vec4<f32>,
    sun_dir_and_shadow_dist: vec4<f32>,
    sun_color_and_firefly_clamp: vec4<f32>,
    sky_zenith_and_spec_dist: vec4<f32>,
    sky_horizon_and_gi_boost: vec4<f32>,
    dims_and_counts: vec4<u32>,
    config_flags: vec4<u32>,
};

struct GpuSurfacePixel {
    world_pos_and_valid: vec4<f32>,
    normal_and_roughness: vec4<f32>,
    albedo_and_metallic: vec4<f32>,
};

struct GpuGiProbe {
    position_and_radius: vec4<f32>,
    sky_radiance_and_cascade: vec4<f32>,
    bounce_radiance_and_validity: vec4<f32>,
    dominant_dir_and_energy: vec4<f32>,
};

struct GpuSdfOccluder {
    pos_and_kind: vec4<f32>,
    extent_and_roughness: vec4<f32>,
    color_and_emissive: vec4<f32>,
};

struct TemporalGiReservoir {
    radiance_and_weight: vec4<f32>,
    spec_and_shadow: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: HybridRtGiUniforms;
@group(0) @binding(1) var<storage, read> surfaces: array<GpuSurfacePixel>;
@group(0) @binding(2) var<storage, read> probes: array<GpuGiProbe>;
@group(0) @binding(3) var<storage, read> occluders: array<GpuSdfOccluder>;
@group(0) @binding(4) var<storage, read_write> reservoirs: array<TemporalGiReservoir>;
@group(0) @binding(5) var<storage, read_write> out_resolved: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_diffuse_gi: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_specular_rt: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

fn eval_sky(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(u.sky_horizon_and_gi_boost.xyz, u.sky_zenith_and_spec_dist.xyz, pow(t, 0.75));
}

fn sdf_single(p: vec3<f32>, occ: GpuSdfOccluder) -> f32 {
    let rel = p - occ.pos_and_kind.xyz;
    if occ.pos_and_kind.w < 0.5 {
        return length(rel) - occ.extent_and_roughness.x;
    }
    let q = abs(rel) - occ.extent_and_roughness.xyz;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

struct SdfQuery {
    dist: f32,
    hit_idx: i32,
};

fn query_scene_sdf(p: vec3<f32>, count: u32) -> SdfQuery {
    var best_d: f32 = 1e6;
    var best_i: i32 = -1;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let d = sdf_single(p, occluders[i]);
        if d < best_d {
            best_d = d;
            best_i = i32(i);
        }
    }
    return SdfQuery(best_d, best_i);
}

fn estimate_occluder_normal(p: vec3<f32>, occ: GpuSdfOccluder) -> vec3<f32> {
    let eps = 0.002;
    let dx = sdf_single(p + vec3<f32>(eps, 0.0, 0.0), occ) - sdf_single(p - vec3<f32>(eps, 0.0, 0.0), occ);
    let dy = sdf_single(p + vec3<f32>(0.0, eps, 0.0), occ) - sdf_single(p - vec3<f32>(0.0, eps, 0.0), occ);
    let dz = sdf_single(p + vec3<f32>(0.0, 0.0, eps), occ) - sdf_single(p - vec3<f32>(0.0, 0.0, eps), occ);
    let g = vec3<f32>(dx, dy, dz);
    let len_sq = dot(g, g);
    if len_sq > 1e-10 {
        return g * inverseSqrt(len_sq);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn eval_radiance_cascades_gi(world_pos: vec3<f32>, normal: vec3<f32>, albedo: vec3<f32>, probe_count: u32) -> vec4<f32> {
    var accum_irradiance = vec3<f32>(0.0);
    var total_weight: f32 = 0.0;

    for (var i: u32 = 0u; i < probe_count; i = i + 1u) {
        let probe = probes[i];
        let radius = max(probe.position_and_radius.w, 0.1);
        let to_probe = probe.position_and_radius.xyz - world_pos;
        let dist = length(to_probe);
        if dist >= radius {
            continue;
        }
        let u_dist = 1.0 - (dist / radius);
        let cascade_lvl = probe.sky_radiance_and_cascade.w;
        // Finer cascades (level 0) dominate locally; coarser cascades fill smoothly at distance.
        let cascade_priority = 1.0 / (1.0 + cascade_lvl * 0.65);
        let w = (u_dist * u_dist) * cascade_priority * probe.bounce_radiance_and_validity.w;

        let dom_dir = probe.dominant_dir_and_energy.xyz;
        let dir_align = clamp(dot(normal, dom_dir) * 0.5 + 0.5, 0.15, 1.0);
        let sky_hemi = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);

        let probe_irrad =
            probe.sky_radiance_and_cascade.xyz * (0.35 + 0.65 * sky_hemi) +
            probe.bounce_radiance_and_validity.xyz * mix(0.6, dir_align, probe.dominant_dir_and_energy.w);

        accum_irradiance = accum_irradiance + probe_irrad * w;
        total_weight = total_weight + w;
    }

    let sky_fallback = eval_sky(normal) * 0.55;
    var irradiance = sky_fallback;
    var coverage: f32 = 0.0;
    if total_weight > 1e-5 {
        let probe_avg = accum_irradiance / total_weight;
        coverage = clamp(total_weight, 0.0, 1.0);
        irradiance = mix(sky_fallback, probe_avg, coverage);
    }

    let gi_rgb = irradiance * albedo * INV_PI * u.sky_horizon_and_gi_boost.w;
    return vec4<f32>(gi_rgb, coverage);
}

fn trace_contact_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>, occluder_count: u32) -> f32 {
    if occluder_count == 0u {
        return 1.0;
    }
    if dot(normal, sun_dir) <= 0.0 {
        return 0.0;
    }
    let max_dist = u.sun_dir_and_shadow_dist.w;
    let steps = u.config_flags.z;
    let origin = world_pos + normal * 0.02;
    var t: f32 = 0.02;
    var visibility: f32 = 1.0;

    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        if t >= max_dist {
            break;
        }
        let p = origin + sun_dir * t;
        let q = query_scene_sdf(p, occluder_count);
        if q.dist < 0.0025 {
            return 0.0;
        }
        // Soft penumbra cone factor
        visibility = min(visibility, clamp(8.0 * q.dist / max(t, 0.02), 0.0, 1.0));
        t = t + max(q.dist, 0.015);
    }
    return visibility;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

fn trace_specular_reflection(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    occluder_count: u32,
) -> vec4<f32> {
    let refl_dir = normalize(reflect(-view_dir, normal));
    let ndotv = clamp(dot(normal, view_dir), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = fresnel_schlick(ndotv, f0);
    let roughness_fade = clamp(1.0 - roughness * 0.65, 0.15, 1.0);

    let max_dist = u.sky_zenith_and_spec_dist.w;
    let max_steps = u.config_flags.y;
    let origin = world_pos + normal * 0.03;

    var t: f32 = 0.02;
    var hit_idx: i32 = -1;
    var hit_pos = origin;

    if occluder_count > 0u {
        for (var s: u32 = 0u; s < max_steps; s = s + 1u) {
            if t >= max_dist {
                break;
            }
            let p = origin + refl_dir * t;
            let q = query_scene_sdf(p, occluder_count);
            if q.dist < 0.004 {
                hit_idx = q.hit_idx;
                hit_pos = p;
                break;
            }
            t = t + max(q.dist, 0.02);
        }
    }

    if hit_idx >= 0 {
        let occ = occluders[u32(hit_idx)];
        let hit_n = estimate_occluder_normal(hit_pos, occ);
        let sun_dir = u.sun_dir_and_shadow_dist.xyz;
        let hit_ndotl = max(dot(hit_n, sun_dir), 0.0);
        let occ_color = occ.color_and_emissive.xyz;
        let occ_emissive = occ.color_and_emissive.w;
        let hit_radiance =
            occ_color * occ_emissive +
            occ_color * u.sun_color_and_firefly_clamp.xyz * hit_ndotl * INV_PI +
            occ_color * u.sky_horizon_and_gi_boost.xyz * 0.15;
        let spec_rgb = hit_radiance * fresnel * roughness_fade;
        return vec4<f32>(spec_rgb, 1.0);
    }

    let sky_spec = eval_sky(refl_dir) * fresnel * roughness_fade;
    return vec4<f32>(sky_spec, 0.0);
}

fn clamp_firefly(rgb: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if lum > max_lum && lum > 1e-6 {
        return rgb * (max_lum / lum);
    }
    return max(rgb, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_hybrid_rt_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_and_counts.x;
    let height = u.dims_and_counts.y;
    if gid.x >= width || gid.y >= height {
        return;
    }

    let idx = gid.y * width + gid.x;
    let surf = surfaces[idx];
    if surf.world_pos_and_valid.w < 0.5 {
        let sky = eval_sky(vec3<f32>(0.0, 0.5, 0.866));
        out_diffuse_gi[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out_specular_rt[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out_resolved[idx] = vec4<f32>(sky, 1.0);
        return;
    }

    let world_pos = surf.world_pos_and_valid.xyz;
    let normal = normalize(surf.normal_and_roughness.xyz);
    let roughness = clamp(surf.normal_and_roughness.w, 0.04, 1.0);
    let albedo = clamp(surf.albedo_and_metallic.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(surf.albedo_and_metallic.w, 0.0, 1.0);

    let probe_count = u.dims_and_counts.z;
    let occluder_count = u.dims_and_counts.w;

    let to_cam = u.camera_pos_and_blend.xyz - world_pos;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(to_cam), dot(to_cam, to_cam) > 1e-8);
    let sun_dir = u.sun_dir_and_shadow_dist.xyz;

    // 1. Radiance Cascades multi-bounce diffuse GI
    let gi_sample = eval_radiance_cascades_gi(world_pos, normal, albedo * (1.0 - metallic), probe_count);

    // 2. Short-range SDF contact shadow
    let contact_shadow = trace_contact_shadow(world_pos, normal, sun_dir, occluder_count);

    // 3. Hybrid SDF specular reflection ray
    let spec_sample = trace_specular_reflection(
        world_pos,
        normal,
        view_dir,
        albedo,
        roughness,
        metallic,
        occluder_count,
    );

    // 4. Firefly-clamped indirect + temporal ReSTIR-style exponential reservoir accumulation
    let firefly_max = u.sun_color_and_firefly_clamp.w;
    let clamped_gi = clamp_firefly(gi_sample.xyz, firefly_max);
    let clamped_spec = clamp_firefly(spec_sample.xyz, firefly_max);
    let current_indirect = clamp_firefly(clamped_gi + clamped_spec, firefly_max);

    let prev = reservoirs[idx];
    let blend_alpha = u.camera_pos_and_blend.w;
    var accum_indirect = current_indirect;
    var accum_spec = clamped_spec;
    var accum_shadow = contact_shadow;
    var new_weight: f32 = 1.0;

    if prev.radiance_and_weight.w > 0.0 && blend_alpha < 0.999 {
        accum_indirect = mix(prev.radiance_and_weight.xyz, current_indirect, blend_alpha);
        accum_spec = mix(prev.spec_and_shadow.xyz, clamped_spec, blend_alpha);
        accum_shadow = mix(prev.spec_and_shadow.w, contact_shadow, blend_alpha);
        new_weight = min(prev.radiance_and_weight.w + 1.0, 32.0);
    }

    reservoirs[idx] = TemporalGiReservoir(
        vec4<f32>(accum_indirect, new_weight),
        vec4<f32>(accum_spec, accum_shadow),
    );

    // Direct key-light diffuse + Blinn-Phong specular highlight modulated by contact shadow
    let ndotl = max(dot(normal, sun_dir), 0.0);
    let half_v = normalize(sun_dir + view_dir);
    let ndoth = max(dot(normal, half_v), 0.0);
    let spec_exp = mix(128.0, 8.0, roughness);
    let direct_spec = pow(ndoth, spec_exp) * ((spec_exp + 2.0) / (8.0 * PI));
    let direct_rgb =
        u.sun_color_and_firefly_clamp.xyz * ndotl *
        (albedo * (1.0 - metallic) * INV_PI + mix(vec3<f32>(0.04), albedo, metallic) * direct_spec);

    let resolved_rgb = direct_rgb * accum_shadow + accum_indirect;

    out_diffuse_gi[idx] = vec4<f32>(clamped_gi, gi_sample.w);
    out_specular_rt[idx] = vec4<f32>(clamped_spec, spec_sample.w);
    out_resolved[idx] = vec4<f32>(resolved_rgb, accum_shadow);
}
"#;

// ============================================================================
// 3. CPU Reference Evaluator (Bit-Aligned With WGSL Math)
// ============================================================================

#[inline]
fn eval_sky_cpu(dir: Vec3, zenith: Vec3, horizon: Vec3) -> Vec3 {
    let t = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
    horizon.lerp(zenith, t.powf(0.75))
}

#[inline]
fn sdf_single_cpu(p: Vec3, occ: &GpuSdfOccluder) -> f32 {
    let center = Vec3::new(
        occ.pos_and_kind[0],
        occ.pos_and_kind[1],
        occ.pos_and_kind[2],
    );
    let rel = p - center;
    if occ.pos_and_kind[3] < 0.5 {
        return rel.length() - occ.extent_and_roughness[0];
    }
    let ext = Vec3::new(
        occ.extent_and_roughness[0],
        occ.extent_and_roughness[1],
        occ.extent_and_roughness[2],
    );
    let q = rel.abs() - ext;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

#[inline]
fn query_scene_sdf_cpu(p: Vec3, occluders: &[GpuSdfOccluder]) -> (f32, Option<usize>) {
    let mut best_d = 1e6_f32;
    let mut best_i = None;
    for (i, occ) in occluders.iter().enumerate() {
        let d = sdf_single_cpu(p, occ);
        if d < best_d {
            best_d = d;
            best_i = Some(i);
        }
    }
    (best_d, best_i)
}

#[inline]
fn estimate_occluder_normal_cpu(p: Vec3, occ: &GpuSdfOccluder) -> Vec3 {
    let eps = 0.002;
    let dx = sdf_single_cpu(p + Vec3::X * eps, occ) - sdf_single_cpu(p - Vec3::X * eps, occ);
    let dy = sdf_single_cpu(p + Vec3::Y * eps, occ) - sdf_single_cpu(p - Vec3::Y * eps, occ);
    let dz = sdf_single_cpu(p + Vec3::Z * eps, occ) - sdf_single_cpu(p - Vec3::Z * eps, occ);
    let g = Vec3::new(dx, dy, dz);
    let len_sq = g.length_squared();
    if len_sq > 1e-10 {
        g / len_sq.sqrt()
    } else {
        Vec3::Y
    }
}

#[inline]
fn fresnel_schlick_cpu(cos_theta: f32, f0: Vec3) -> Vec3 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    let x2 = x * x;
    f0 + (Vec3::ONE - f0) * (x2 * x2 * x)
}

#[inline]
fn clamp_firefly_cpu(rgb: Vec3, max_lum: f32) -> Vec3 {
    let lum = rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    if lum > max_lum && lum > 1e-6 {
        rgb * (max_lum / lum)
    } else {
        rgb.max(Vec3::ZERO)
    }
}

/// Pure-Rust CPU reference evaluator mirroring [`HYBRID_RT_GI_WGSL`] line-for-line.
#[must_use]
pub fn evaluate_hybrid_rt_gi_cpu(scene: &HybridRtGiScene) -> HybridRtGiOutput {
    let t0 = Instant::now();
    let u = scene.to_gpu_uniforms();
    let width = scene.width;
    let height = scene.height;
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let inv_pi = 1.0 / PI;

    let camera_pos = Vec3::new(
        u.camera_pos_and_blend[0],
        u.camera_pos_and_blend[1],
        u.camera_pos_and_blend[2],
    );
    let blend_alpha = u.camera_pos_and_blend[3];
    let sun_dir = Vec3::new(
        u.sun_dir_and_shadow_dist[0],
        u.sun_dir_and_shadow_dist[1],
        u.sun_dir_and_shadow_dist[2],
    );
    let shadow_max_dist = u.sun_dir_and_shadow_dist[3];
    let sun_color = Vec3::new(
        u.sun_color_and_firefly_clamp[0],
        u.sun_color_and_firefly_clamp[1],
        u.sun_color_and_firefly_clamp[2],
    );
    let firefly_max = u.sun_color_and_firefly_clamp[3];
    let sky_zenith = Vec3::new(
        u.sky_zenith_and_spec_dist[0],
        u.sky_zenith_and_spec_dist[1],
        u.sky_zenith_and_spec_dist[2],
    );
    let spec_max_dist = u.sky_zenith_and_spec_dist[3];
    let sky_horizon = Vec3::new(
        u.sky_horizon_and_gi_boost[0],
        u.sky_horizon_and_gi_boost[1],
        u.sky_horizon_and_gi_boost[2],
    );
    let gi_boost = u.sky_horizon_and_gi_boost[3];
    let max_march_steps = u.config_flags[1];
    let contact_steps = u.config_flags[2];

    let mut resolved_rgba = vec![[0.0f32; 4]; pixel_count];
    let mut diffuse_gi = vec![[0.0f32; 4]; pixel_count];
    let mut specular_rt = vec![[0.0f32; 4]; pixel_count];
    let mut reservoirs = vec![TemporalGiReservoir::default(); pixel_count];

    for idx in 0..pixel_count {
        let surf = scene.surfaces.get(idx).copied().unwrap_or_default();
        let prev = scene.history.get(idx).copied().unwrap_or_default();

        if surf.world_pos_and_valid[3] < 0.5 {
            let sky = eval_sky_cpu(Vec3::new(0.0, 0.5, 0.866), sky_zenith, sky_horizon);
            resolved_rgba[idx] = [sky.x, sky.y, sky.z, 1.0];
            reservoirs[idx] = prev;
            continue;
        }

        let world_pos = Vec3::new(
            surf.world_pos_and_valid[0],
            surf.world_pos_and_valid[1],
            surf.world_pos_and_valid[2],
        );
        let normal = Vec3::new(
            surf.normal_and_roughness[0],
            surf.normal_and_roughness[1],
            surf.normal_and_roughness[2],
        )
        .normalize_or_zero();
        let normal = if normal.length_squared() > 1e-6 {
            normal
        } else {
            Vec3::Y
        };
        let roughness = surf.normal_and_roughness[3].clamp(0.04, 1.0);
        let albedo = Vec3::new(
            surf.albedo_and_metallic[0],
            surf.albedo_and_metallic[1],
            surf.albedo_and_metallic[2],
        )
        .clamp(Vec3::ZERO, Vec3::ONE);
        let metallic = surf.albedo_and_metallic[3].clamp(0.0, 1.0);

        let to_cam = camera_pos - world_pos;
        let view_dir = if to_cam.length_squared() > 1e-8 {
            to_cam.normalize()
        } else {
            Vec3::Z
        };

        // 1. Radiance Cascades multi-bounce diffuse GI
        let mut accum_irrad = Vec3::ZERO;
        let mut total_w = 0.0_f32;
        for probe in &scene.probes {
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
            let u_dist = 1.0 - (dist / radius);
            let cascade_lvl = probe.sky_radiance_and_cascade[3];
            let cascade_priority = 1.0 / (1.0 + cascade_lvl * 0.65);
            let w = (u_dist * u_dist) * cascade_priority * probe.bounce_radiance_and_validity[3];

            let dom_dir = Vec3::new(
                probe.dominant_dir_and_energy[0],
                probe.dominant_dir_and_energy[1],
                probe.dominant_dir_and_energy[2],
            );
            let dir_align = (normal.dot(dom_dir) * 0.5 + 0.5).clamp(0.15, 1.0);
            let sky_hemi = (normal.y * 0.5 + 0.5).clamp(0.0, 1.0);

            let sky_rad = Vec3::new(
                probe.sky_radiance_and_cascade[0],
                probe.sky_radiance_and_cascade[1],
                probe.sky_radiance_and_cascade[2],
            );
            let bounce_rad = Vec3::new(
                probe.bounce_radiance_and_validity[0],
                probe.bounce_radiance_and_validity[1],
                probe.bounce_radiance_and_validity[2],
            );
            let dir_mix = 0.6 + (dir_align - 0.6) * probe.dominant_dir_and_energy[3];
            let probe_irrad = sky_rad * (0.35 + 0.65 * sky_hemi) + bounce_rad * dir_mix;

            accum_irrad += probe_irrad * w;
            total_w += w;
        }
        let sky_fallback = eval_sky_cpu(normal, sky_zenith, sky_horizon) * 0.55;
        let (irradiance, coverage) = if total_w > 1e-5 {
            let avg = accum_irrad / total_w;
            let cov = total_w.clamp(0.0, 1.0);
            (sky_fallback.lerp(avg, cov), cov)
        } else {
            (sky_fallback, 0.0)
        };
        let gi_rgb = irradiance * (albedo * (1.0 - metallic)) * inv_pi * gi_boost;

        // 2. Short-range SDF contact shadow
        let contact_shadow = if scene.occluders.is_empty() {
            1.0
        } else if normal.dot(sun_dir) <= 0.0 {
            0.0
        } else {
            let origin = world_pos + normal * 0.02;
            let mut t = 0.02_f32;
            let mut vis = 1.0_f32;
            for _ in 0..contact_steps {
                if t >= shadow_max_dist {
                    break;
                }
                let p = origin + sun_dir * t;
                let (d, _) = query_scene_sdf_cpu(p, &scene.occluders);
                if d < 0.0025 {
                    vis = 0.0;
                    break;
                }
                vis = vis.min((8.0 * d / t.max(0.02)).clamp(0.0, 1.0));
                t += d.max(0.015);
            }
            vis
        };

        // 3. Hybrid SDF specular reflection ray
        let refl_dir = (-view_dir - 2.0 * (-view_dir).dot(normal) * normal).normalize();
        let ndotv = normal.dot(view_dir).clamp(0.0, 1.0);
        let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
        let fresnel = fresnel_schlick_cpu(ndotv, f0);
        let roughness_fade = (1.0 - roughness * 0.65).clamp(0.15, 1.0);

        let origin = world_pos + normal * 0.03;
        let mut t = 0.02_f32;
        let mut hit: Option<(usize, Vec3)> = None;
        if !scene.occluders.is_empty() {
            for _ in 0..max_march_steps {
                if t >= spec_max_dist {
                    break;
                }
                let p = origin + refl_dir * t;
                let (d, idx_opt) = query_scene_sdf_cpu(p, &scene.occluders);
                if d < 0.004 {
                    if let Some(hi) = idx_opt {
                        hit = Some((hi, p));
                    }
                    break;
                }
                t += d.max(0.02);
            }
        }

        let (spec_rgb, spec_hit_flag) = if let Some((hi, hit_pos)) = hit {
            let occ = &scene.occluders[hi];
            let hit_n = estimate_occluder_normal_cpu(hit_pos, occ);
            let hit_ndotl = hit_n.dot(sun_dir).max(0.0);
            let occ_color = Vec3::new(
                occ.color_and_emissive[0],
                occ.color_and_emissive[1],
                occ.color_and_emissive[2],
            );
            let occ_emissive = occ.color_and_emissive[3];
            let hit_rad = occ_color * occ_emissive
                + occ_color * sun_color * hit_ndotl * inv_pi
                + occ_color * sky_horizon * 0.15;
            (hit_rad * fresnel * roughness_fade, 1.0_f32)
        } else {
            (
                eval_sky_cpu(refl_dir, sky_zenith, sky_horizon) * fresnel * roughness_fade,
                0.0_f32,
            )
        };

        // 4. Firefly rejection + temporal ReSTIR-style exponential reservoir accumulation
        let clamped_gi = clamp_firefly_cpu(gi_rgb, firefly_max);
        let clamped_spec = clamp_firefly_cpu(spec_rgb, firefly_max);
        let current_indirect = clamp_firefly_cpu(clamped_gi + clamped_spec, firefly_max);

        let prev_rad = Vec3::new(
            prev.radiance_and_weight[0],
            prev.radiance_and_weight[1],
            prev.radiance_and_weight[2],
        );
        let prev_spec = Vec3::new(
            prev.spec_and_shadow[0],
            prev.spec_and_shadow[1],
            prev.spec_and_shadow[2],
        );
        let prev_w = prev.radiance_and_weight[3];
        let prev_shadow = prev.spec_and_shadow[3];

        let (accum_indirect, accum_spec, accum_shadow, new_weight) =
            if prev_w > 0.0 && blend_alpha < 0.999 {
                (
                    prev_rad.lerp(current_indirect, blend_alpha),
                    prev_spec.lerp(clamped_spec, blend_alpha),
                    prev_shadow + (contact_shadow - prev_shadow) * blend_alpha,
                    (prev_w + 1.0).min(32.0),
                )
            } else {
                (current_indirect, clamped_spec, contact_shadow, 1.0)
            };

        reservoirs[idx] = TemporalGiReservoir {
            radiance_and_weight: [
                accum_indirect.x,
                accum_indirect.y,
                accum_indirect.z,
                new_weight,
            ],
            spec_and_shadow: [accum_spec.x, accum_spec.y, accum_spec.z, accum_shadow],
        };

        let ndotl = normal.dot(sun_dir).max(0.0);
        let half_v = (sun_dir + view_dir).normalize_or_zero();
        let ndoth = normal.dot(half_v).max(0.0);
        let spec_exp = 128.0 + (8.0 - 128.0) * roughness;
        let direct_spec = ndoth.powf(spec_exp) * ((spec_exp + 2.0) / (8.0 * PI));
        let direct_rgb =
            sun_color * ndotl * (albedo * (1.0 - metallic) * inv_pi + f0 * direct_spec);

        let resolved_rgb = direct_rgb * accum_shadow + accum_indirect;

        diffuse_gi[idx] = [clamped_gi.x, clamped_gi.y, clamped_gi.z, coverage];
        specular_rt[idx] = [
            clamped_spec.x,
            clamped_spec.y,
            clamped_spec.z,
            spec_hit_flag,
        ];
        resolved_rgba[idx] = [resolved_rgb.x, resolved_rgb.y, resolved_rgb.z, accum_shadow];
    }

    HybridRtGiOutput {
        width,
        height,
        resolved_rgba,
        diffuse_gi,
        specular_rt,
        reservoirs,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 4. Live Metal / `wgpu 30` Compute Dispatcher
// ============================================================================

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn read_mapped_bytes(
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
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Execute [`HYBRID_RT_GI_WGSL`] (`cs_hybrid_rt_gi`) on a live `wgpu 30` device
/// (Apple Silicon Metal / Vulkan / DX12), measuring GPU dispatch + readback time.
/// Falls back cleanly to [`evaluate_hybrid_rt_gi_cpu`] if no hardware device is supplied.
pub fn evaluate_hybrid_rt_gi_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    scene: &HybridRtGiScene,
) -> Result<HybridRtGiOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(evaluate_hybrid_rt_gi_cpu(scene));
    };

    let width = scene.width.max(1);
    let height = scene.height.max(1);
    let pixel_count = (width as usize).saturating_mul(height as usize);

    let uniforms = scene.to_gpu_uniforms();

    let mut surfaces = vec![GpuSurfacePixel::sky(); pixel_count];
    let copy_surf = pixel_count.min(scene.surfaces.len());
    surfaces[..copy_surf].copy_from_slice(&scene.surfaces[..copy_surf]);

    let probes: Vec<GpuGiProbe> = if scene.probes.is_empty() {
        vec![GpuGiProbe::default()]
    } else {
        scene.probes.clone()
    };

    let occluders: Vec<GpuSdfOccluder> = if scene.occluders.is_empty() {
        vec![GpuSdfOccluder::default()]
    } else {
        scene.occluders.clone()
    };

    let mut init_reservoirs = vec![TemporalGiReservoir::default(); pixel_count];
    let copy_hist = pixel_count.min(scene.history.len());
    init_reservoirs[..copy_hist].copy_from_slice(&scene.history[..copy_hist]);

    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hybrid_rt_gi_wgsl"),
        source: wgpu::ShaderSource::Wgsl(HYBRID_RT_GI_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hybrid_rt_gi_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ],
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("hybrid_rt_gi_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_hybrid_rt_gi"),
        layout: Some(&pipe_layout),
        module: &shader_module,
        entry_point: Some("cs_hybrid_rt_gi"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_rt_gi_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_rt_gi_surfaces"),
        contents: bytemuck::cast_slice(&surfaces),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let probe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_rt_gi_probes"),
        contents: bytemuck::cast_slice(&probes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let occ_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_rt_gi_occluders"),
        contents: bytemuck::cast_slice(&occluders),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let res_bytes = (pixel_count * std::mem::size_of::<TemporalGiReservoir>()) as u64;
    let res_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_rt_gi_reservoirs"),
        contents: bytemuck::cast_slice(&init_reservoirs),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let vec4_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64;
    let out_resolved_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_out_resolved"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_gi_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_out_gi"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_spec_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_out_spec"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hybrid_rt_gi_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: surf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: probe_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: occ_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: res_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_resolved_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_gi_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_spec_buf.as_entire_binding(),
            },
        ],
    });

    let rb_res = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_rb_reservoirs"),
        size: res_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_resolved = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_rb_resolved"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_gi = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_rb_gi"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_spec = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_rt_gi_rb_spec"),
        size: vec4_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let wg_x = width.div_ceil(8);
    let wg_y = height.div_ceil(8);

    let t0 = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hybrid_rt_gi_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_hybrid_rt_gi_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    encoder.copy_buffer_to_buffer(&res_buf, 0, &rb_res, 0, res_bytes);
    encoder.copy_buffer_to_buffer(&out_resolved_buf, 0, &rb_resolved, 0, vec4_bytes);
    encoder.copy_buffer_to_buffer(&out_gi_buf, 0, &rb_gi, 0, vec4_bytes);
    encoder.copy_buffer_to_buffer(&out_spec_buf, 0, &rb_spec, 0, vec4_bytes);
    queue.submit(Some(encoder.finish()));

    let raw_res = read_mapped_bytes(device, &rb_res, res_bytes as usize)?;
    let raw_resolved = read_mapped_bytes(device, &rb_resolved, vec4_bytes as usize)?;
    let raw_gi = read_mapped_bytes(device, &rb_gi, vec4_bytes as usize)?;
    let raw_spec = read_mapped_bytes(device, &rb_spec, vec4_bytes as usize)?;
    let dispatch_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let reservoirs: Vec<TemporalGiReservoir> = bytemuck::cast_slice(&raw_res).to_vec();
    let resolved_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&raw_resolved).to_vec();
    let diffuse_gi: Vec<[f32; 4]> = bytemuck::cast_slice(&raw_gi).to_vec();
    let specular_rt: Vec<[f32; 4]> = bytemuck::cast_slice(&raw_spec).to_vec();

    Ok(HybridRtGiOutput {
        width,
        height,
        resolved_rgba,
        diffuse_gi,
        specular_rt,
        reservoirs,
        dispatch_ms,
        used_hardware_gpu: true,
    })
}

// ============================================================================
// 4B. Composable GPU-Resident `ContactShadowSdfPass` (`RaysHouseSurface` Compatible)
// ============================================================================

/// Uniform block for [`WGSL_CONTACT_SHADOW_SDF_PASS`] (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuContactShadowSdfUniforms {
    /// `xyz` = normalized direction toward key light/sun, `w` = contact-shadow max distance (m).
    pub sun_dir_and_max_dist: [f32; 4],
    /// `[width, height, occluder_count, contact_steps]`.
    pub dims_and_counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuContactShadowSdfUniforms>() == 32);

/// Composable WGSL compute pass evaluating short-range SDF contact shadows directly over
/// shared 64-byte [`RaysHouseSurface`] G-buffer records (`@workgroup_size(8, 8, 1)`).
///
/// Output per pixel (`vec4<f32>`):
/// - `x`: contact shadow visibility `[0.0, 1.0]`
/// - `y`: minimum SDF clearance encountered along ray (m)
/// - `z`: ray march distance reached (m)
/// - `w`: surface validity (`1.0` shaded geometry, `0.0` sky/miss)
pub const WGSL_CONTACT_SHADOW_SDF_PASS: &str = r#"
struct ContactShadowUniforms {
    sun_dir_and_max_dist: vec4<f32>,
    dims_and_counts: vec4<u32>,
};

// Exact 64-byte mirror of foreplay_render::rays_house::RaysHouseSurface
struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct GpuSdfOccluder {
    pos_and_kind: vec4<f32>,
    extent_and_roughness: vec4<f32>,
    color_and_emissive: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ContactShadowUniforms;
@group(0) @binding(1) var<storage, read> surfaces: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> occluders: array<GpuSdfOccluder>;
@group(0) @binding(3) var<storage, read_write> out_contact_shadow: array<vec4<f32>>;

fn sdf_single(p: vec3<f32>, occ: GpuSdfOccluder) -> f32 {
    let rel = p - occ.pos_and_kind.xyz;
    if (occ.pos_and_kind.w < 0.5) {
        return length(rel) - occ.extent_and_roughness.x;
    }
    let q = abs(rel) - occ.extent_and_roughness.xyz;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn query_min_sdf(p: vec3<f32>, count: u32) -> f32 {
    var best_d: f32 = 1e6;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        best_d = min(best_d, sdf_single(p, occluders[i]));
    }
    return best_d;
}

@compute @workgroup_size(8, 8, 1)
fn cs_contact_shadow_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_and_counts.x;
    let height = u.dims_and_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    let surf = surfaces[idx];
    if (surf.pos_depth.w < 0.0) {
        out_contact_shadow[idx] = vec4<f32>(1.0, 1e6, 0.0, 0.0);
        return;
    }

    let world_pos = surf.pos_depth.xyz;
    let raw_n = surf.normal_roughness.xyz;
    let n_len_sq = dot(raw_n, raw_n);
    let normal = select(vec3<f32>(0.0, 1.0, 0.0), raw_n * inverseSqrt(n_len_sq), n_len_sq > 1e-6);

    let sun_dir = u.sun_dir_and_max_dist.xyz;
    let max_dist = max(u.sun_dir_and_max_dist.w, 0.05);
    let occluder_count = u.dims_and_counts.z;
    let steps = u.dims_and_counts.w;

    if (occluder_count == 0u) {
        out_contact_shadow[idx] = vec4<f32>(1.0, max_dist, max_dist, 1.0);
        return;
    }
    if (dot(normal, sun_dir) <= 0.0) {
        out_contact_shadow[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let origin = world_pos + normal * 0.02;
    var t: f32 = 0.02;
    var visibility: f32 = 1.0;
    var min_clearance: f32 = max_dist;

    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        if (t >= max_dist) {
            break;
        }
        let d = query_min_sdf(origin + sun_dir * t, occluder_count);
        min_clearance = min(min_clearance, max(d, 0.0));
        if (d < 0.0025) {
            out_contact_shadow[idx] = vec4<f32>(0.0, 0.0, t, 1.0);
            return;
        }
        visibility = min(visibility, clamp(8.0 * d / max(t, 0.02), 0.0, 1.0));
        t = t + max(d, 0.015);
    }

    out_contact_shadow[idx] = vec4<f32>(visibility, min_clearance, min(t, max_dist), 1.0);
}
"#;

/// Return [`WGSL_CONTACT_SHADOW_SDF_PASS`] reading 32 B/px `PackedRaysHouseSurface`.
#[must_use]
pub fn contact_shadow_sdf_packed_wgsl() -> String {
    const STRUCT_END: &str = "struct RaysHouseSurface {\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n};\n";
    let mut out = WGSL_CONTACT_SHADOW_SDF_PASS.to_string();
    assert!(out.contains(STRUCT_END), "hybrid_rt_gi surface struct changed");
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

/// Composable, zero-alloc GPU-resident `ContactShadowSdfPass` consuming shared
/// [`RaysHouseSurface`] buffers directly for Wave 2's unified `RayPipeline`.
#[derive(Debug)]
pub struct ContactShadowSdfPass {
    pipeline: wgpu::ComputePipeline,
    packed_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    surface_buf: wgpu::Buffer,
    occluder_buf: wgpu::Buffer,
    out_shadow_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    resident_bind_group: wgpu::BindGroup,
    pixel_capacity: usize,
    occluder_capacity: usize,
    pub buffer_allocations_total: u64,
}

impl ContactShadowSdfPass {
    /// Create a persistent GPU-resident `ContactShadowSdfPass` with pre-allocated buffers.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, max_occluders: usize) -> Self {
        let pixel_cap = (width.max(1) as usize * height.max(1) as usize).max(64);
        let occ_cap = max_occluders.max(16);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("contact_shadow_sdf_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_CONTACT_SHADOW_SDF_PASS.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("contact_shadow_sdf_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("contact_shadow_sdf_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_contact_shadow_sdf"),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some("cs_contact_shadow_sdf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let packed_src = contact_shadow_sdf_packed_wgsl();
        let packed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("contact_shadow_sdf_packed_wgsl"),
            source: wgpu::ShaderSource::Wgsl(packed_src.into()),
        });
        let packed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_contact_shadow_sdf_packed"),
            layout: Some(&pipe_layout),
            module: &packed_shader,
            entry_point: Some("cs_contact_shadow_sdf"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("contact_shadow_sdf_uniforms"),
            contents: bytemuck::bytes_of(&GpuContactShadowSdfUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_shadow_sdf_surfaces"),
            size: (pixel_cap * std::mem::size_of::<RaysHouseSurface>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occluder_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_shadow_sdf_occluders"),
            size: (occ_cap * std::mem::size_of::<GpuSdfOccluder>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_shadow_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_shadow_sdf_output"),
            size: (pixel_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_shadow_sdf_readback"),
            size: (pixel_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resident_bind_group = Self::build_bg(
            device,
            &bgl,
            &uniform_buf,
            &surface_buf,
            &occluder_buf,
            &out_shadow_buf,
        );

        Self {
            pipeline,
            packed_pipeline,
            bgl,
            uniform_buf,
            surface_buf,
            occluder_buf,
            out_shadow_buf,
            readback_buf,
            resident_bind_group,
            pixel_capacity: pixel_cap,
            occluder_capacity: occ_cap,
            buffer_allocations_total: 5,
        }
    }

    fn build_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        surface_buf: &wgpu::Buffer,
        occluder_buf: &wgpu::Buffer,
        out_shadow_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("contact_shadow_sdf_bg"),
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
                    resource: occluder_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_shadow_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Output storage buffer containing `array<vec4<f32>>` (`[visibility, clearance, t, valid]`).
    #[inline]
    #[must_use]
    pub const fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_shadow_buf
    }

    /// Create a reusable bind group pointing at an external `RaysHouseSurface` buffer owned by
    /// Wave 2's unified `RayPipeline` (call once at pipeline setup / resize, 0 allocs per frame).
    #[must_use]
    pub fn create_external_surface_bind_group(
        &self,
        device: &wgpu::Device,
        external_surface_buf: &wgpu::Buffer,
        external_occluder_buf: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        let occ_buf = external_occluder_buf.unwrap_or(&self.occluder_buf);
        Self::build_bg(
            device,
            &self.bgl,
            &self.uniform_buf,
            external_surface_buf,
            occ_buf,
            &self.out_shadow_buf,
        )
    }

    /// Encode the contact-shadow SDF pass into `encoder` using a pre-bound external
    /// `RaysHouseSurface` bind group (**0 allocations**, **0 readbacks**).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bound_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        occluder_count: u32,
        steps: u32,
    ) {
        self.encode_bound_with_pipeline(
            queue,
            encoder,
            &self.pipeline,
            bind_group,
            width,
            height,
            sun_dir,
            max_dist,
            occluder_count,
            steps,
        );
    }

    /// Encode the contact-shadow SDF pass against a pre-bound external 32 B/px
    /// `PackedRaysHouseSurface` buffer (**0 allocations**, **0 readbacks**).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bound_packed_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        occluder_count: u32,
        steps: u32,
    ) {
        self.encode_bound_with_pipeline(
            queue,
            encoder,
            &self.packed_pipeline,
            bind_group,
            width,
            height,
            sun_dir,
            max_dist,
            occluder_count,
            steps,
        );
    }

    /// Upload Contact Shadow SDF uniforms before opening a shared compute pass.
    #[allow(clippy::too_many_arguments)]
    pub fn write_bound_uniforms(
        &self,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        occluder_count: u32,
        steps: u32,
    ) {
        let sun = sun_dir.normalize_or_zero();
        let sun = if sun.length_squared() > 1e-6 {
            sun
        } else {
            Vec3::Y
        };
        let uniforms = GpuContactShadowSdfUniforms {
            sun_dir_and_max_dist: [sun.x, sun.y, sun.z, max_dist.max(0.05)],
            dims_and_counts: [
                width.max(1),
                height.max(1),
                occluder_count,
                steps.clamp(1, 64),
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Encode the Contact Shadow SDF dispatch into an already-open `ComputePass` using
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

    /// Encode the packed 32 B/px Contact Shadow SDF dispatch into an already-open `ComputePass`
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
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        occluder_count: u32,
        steps: u32,
    ) {
        self.write_bound_uniforms(queue, width, height, sun_dir, max_dist, occluder_count, steps);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_contact_shadow_sdf_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(width.max(1).div_ceil(8), height.max(1).div_ceil(8), 1);
    }

    /// Ensure resident buffer capacity fits `(surfaces, occluders)` and encode the compute pass.
    pub fn encode_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surfaces: &[RaysHouseSurface],
        occluders: &[GpuSdfOccluder],
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        steps: u32,
    ) {
        let needed_px = (width.max(1) as usize * height.max(1) as usize).max(surfaces.len());
        let mut bg_dirty = false;
        if needed_px > self.pixel_capacity {
            self.pixel_capacity = needed_px.next_power_of_two();
            self.surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact_shadow_sdf_surfaces"),
                size: (self.pixel_capacity * std::mem::size_of::<RaysHouseSurface>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.out_shadow_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact_shadow_sdf_output"),
                size: (self.pixel_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact_shadow_sdf_readback"),
                size: (self.pixel_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffer_allocations_total += 3;
            bg_dirty = true;
        }
        if occluders.len() > self.occluder_capacity {
            self.occluder_capacity = occluders.len().next_power_of_two();
            self.occluder_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact_shadow_sdf_occluders"),
                size: (self.occluder_capacity * std::mem::size_of::<GpuSdfOccluder>()) as u64,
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
                &self.occluder_buf,
                &self.out_shadow_buf,
            );
        }

        if !surfaces.is_empty() {
            queue.write_buffer(&self.surface_buf, 0, bytemuck::cast_slice(surfaces));
        }
        if !occluders.is_empty() {
            queue.write_buffer(&self.occluder_buf, 0, bytemuck::cast_slice(occluders));
        }
        self.encode_bound_pass(
            queue,
            encoder,
            &self.resident_bind_group,
            width,
            height,
            sun_dir,
            max_dist,
            occluders.len() as u32,
            steps,
        );
    }

    /// Execute on `WgpuRenderDevice` and read back `[vis, clearance, t, valid]` for parity tests.
    pub fn evaluate_surfaces_gpu(
        &mut self,
        gpu: &WgpuRenderDevice,
        surfaces: &[RaysHouseSurface],
        occluders: &[GpuSdfOccluder],
        width: u32,
        height: u32,
        sun_dir: Vec3,
        max_dist: f32,
        steps: u32,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let Some((device, queue)) = gpu.device().zip(gpu.queue()) else {
            return Err(RenderHardwareError::Execution(
                "wgpu device/queue unavailable".into(),
            ));
        };
        let count = (width.max(1) as usize * height.max(1) as usize).min(surfaces.len());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("contact_shadow_sdf_encoder"),
        });
        self.encode_resident(
            device,
            queue,
            &mut encoder,
            surfaces,
            occluders,
            width,
            height,
            sun_dir,
            max_dist,
            steps,
        );
        let byte_len = count * std::mem::size_of::<[f32; 4]>();
        if byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                &self.out_shadow_buf,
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
        let raw = read_mapped_bytes(device, &self.readback_buf, byte_len)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }
}

/// CPU parity evaluator matching [`WGSL_CONTACT_SHADOW_SDF_PASS`] bit-for-bit.
#[must_use]
pub fn evaluate_contact_shadow_sdf_cpu(
    surfaces: &[RaysHouseSurface],
    occluders: &[GpuSdfOccluder],
    width: u32,
    height: u32,
    sun_dir: Vec3,
    max_dist: f32,
    steps: u32,
) -> Vec<[f32; 4]> {
    let total = (width.max(1) as usize * height.max(1) as usize).min(surfaces.len());
    let sun = sun_dir.normalize_or_zero();
    let sun = if sun.length_squared() > 1e-6 {
        sun
    } else {
        Vec3::Y
    };
    let max_d = max_dist.max(0.05);
    let step_count = steps.clamp(1, 64);
    let mut out = Vec::with_capacity(total);

    for surf in &surfaces[..total] {
        if surf.pos_depth[3] < 0.0 {
            out.push([1.0, 1e6, 0.0, 0.0]);
            continue;
        }
        let world_pos = Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]);
        let raw_n = Vec3::new(
            surf.normal_roughness[0],
            surf.normal_roughness[1],
            surf.normal_roughness[2],
        );
        let normal = if raw_n.length_squared() > 1e-6 {
            raw_n.normalize()
        } else {
            Vec3::Y
        };

        if occluders.is_empty() {
            out.push([1.0, max_d, max_d, 1.0]);
            continue;
        }
        if normal.dot(sun) <= 0.0 {
            out.push([0.0, 0.0, 0.0, 1.0]);
            continue;
        }

        let origin = world_pos + normal * 0.02;
        let mut t = 0.02_f32;
        let mut vis = 1.0_f32;
        let mut min_clearance = max_d;
        let mut hit_shadow = false;
        for _ in 0..step_count {
            if t >= max_d {
                break;
            }
            let (d, _) = query_scene_sdf_cpu(origin + sun * t, occluders);
            min_clearance = min_clearance.min(d.max(0.0));
            if d < 0.0025 {
                out.push([0.0, 0.0, t, 1.0]);
                hit_shadow = true;
                break;
            }
            vis = vis.min((8.0 * d / t.max(0.02)).clamp(0.0, 1.0));
            t += d.max(0.015);
        }
        if !hit_shadow {
            out.push([vis, min_clearance, t.min(max_d), 1.0]);
        }
    }
    out
}

// ============================================================================
// 5. Unit & Live Apple Silicon Metal Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_benchmark_rt_gi_scene(width: u32, height: u32) -> HybridRtGiScene {
        let mut scene = HybridRtGiScene::new(width, height, Vec3::new(0.0, 2.2, 5.0));
        scene.sun_dir = Vec3::new(0.0, 1.0, 0.0);
        scene.sun_color = Vec3::new(3.0, 2.8, 2.4);
        scene.blend_alpha = 0.35;
        scene.firefly_clamp = 12.0;

        // Floor plane spanning [-4, 4] x [-4, 4] at y = 0.0, with metallic/roughness variation
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / width as f32;
                let v = (y as f32 + 0.5) / height as f32;
                let wx = (u * 2.0 - 1.0) * 4.0;
                let wz = (v * 2.0 - 1.0) * 4.0;
                let idx = (y * width + x) as usize;
                let metallic = if x < width / 2 { 0.85 } else { 0.1 };
                let roughness = if x < width / 2 { 0.12 } else { 0.55 };
                scene.surfaces[idx] = GpuSurfacePixel::surface(
                    Vec3::new(wx, 0.0, wz),
                    Vec3::Y,
                    Vec3::new(0.75, 0.72, 0.68),
                    roughness,
                    metallic,
                );
            }
        }

        // Hierarchical Radiance Cascade probes (Level 0 near, Level 1 mid)
        scene.probes.push(GpuGiProbe::new(
            Vec3::new(-1.5, 1.2, 0.0),
            5.0,
            0,
            Vec3::new(0.25, 0.35, 0.55),
            Vec3::new(0.60, 0.25, 0.15),
            Vec3::new(0.3, 0.9, 0.1),
            0.7,
        ));
        scene.probes.push(GpuGiProbe::new(
            Vec3::new(1.5, 1.8, 0.0),
            9.0,
            1,
            Vec3::new(0.20, 0.32, 0.50),
            Vec3::new(0.18, 0.45, 0.35),
            Vec3::new(-0.2, 0.95, 0.1),
            0.5,
        ));

        // Occluders: overhead sphere casting contact shadow + bright emissive beacon box
        scene.occluders.push(GpuSdfOccluder::sphere(
            Vec3::new(0.0, 0.85, 0.0),
            0.55,
            Vec3::new(0.35, 0.35, 0.38),
            0.4,
        ));
        scene.occluders.push(GpuSdfOccluder::emissive_box(
            Vec3::new(-2.0, 1.2, -2.5),
            Vec3::new(0.8, 0.8, 0.4),
            Vec3::new(1.0, 0.35, 0.1),
            8.0,
            0.2,
        ));

        scene
    }

    #[test]
    fn hybrid_rt_gi_contact_shadows_occlude_light_cleanly() {
        let mut scene = HybridRtGiScene::new(2, 1, Vec3::new(0.0, 2.0, 4.0));
        scene.sun_dir = Vec3::Y;
        scene.blend_alpha = 1.0;

        // Pixel 0: directly beneath sphere occluder -> must be fully shadowed (vis == 0.0)
        scene.surfaces[0] = GpuSurfacePixel::surface(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::splat(0.8),
            0.5,
            0.0,
        );
        // Pixel 1: far away from occluder -> must be cleanly unoccluded (vis == 1.0)
        scene.surfaces[1] = GpuSurfacePixel::surface(
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::splat(0.8),
            0.5,
            0.0,
        );
        scene.occluders.push(GpuSdfOccluder::sphere(
            Vec3::new(0.0, 0.7, 0.0),
            0.45,
            Vec3::splat(0.5),
            0.5,
        ));

        let out = evaluate_hybrid_rt_gi_cpu(&scene);
        let occluded_vis = out.resolved_rgba[0][3];
        let lit_vis = out.resolved_rgba[1][3];

        assert!(
            occluded_vis < 0.01,
            "expected full contact shadow beneath occluder, got vis={occluded_vis}"
        );
        assert!(
            lit_vis > 0.99,
            "expected unoccluded floor pixel to have vis=1.0, got vis={lit_vis}"
        );
        assert!(
            out.resolved_rgba[1][0] > out.resolved_rgba[0][0] * 2.0,
            "lit pixel should be substantially brighter than contact-shadowed pixel"
        );
    }

    #[test]
    fn hybrid_rt_gi_specular_reflection_captures_emissive_occluder() {
        let mut scene = HybridRtGiScene::new(2, 1, Vec3::new(0.0, 2.0, 2.0));
        scene.sun_dir = Vec3::Y;
        scene.blend_alpha = 1.0;

        // Mirror-like floor at origin: view ray from (0,2,2) -> (0,0,0) reflects along (0, +2, -2)
        scene.surfaces[0] =
            GpuSurfacePixel::surface(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec3::ONE, 0.05, 1.0);
        // Offset pixel whose reflection ray misses the emissive sphere
        scene.surfaces[1] =
            GpuSurfacePixel::surface(Vec3::new(6.0, 0.0, 0.0), Vec3::Y, Vec3::ONE, 0.05, 1.0);

        // Place bright cyan emissive sphere directly on the reflection ray at (0, 2.0, -2.0)
        scene.occluders.push(GpuSdfOccluder::emissive_sphere(
            Vec3::new(0.0, 2.0, -2.0),
            0.75,
            Vec3::new(0.1, 0.9, 1.0),
            10.0,
            0.1,
        ));

        let out = evaluate_hybrid_rt_gi_cpu(&scene);
        let hit_spec = out.specular_rt[0];
        let miss_spec = out.specular_rt[1];

        assert!(
            (hit_spec[3] - 1.0).abs() < 1e-4,
            "reflection ray should hit emissive occluder (hit_flag=1.0), got {}",
            hit_spec[3]
        );
        assert!(
            miss_spec[3] < 0.5,
            "offset reflection ray should miss occluder (hit_flag=0.0), got {}",
            miss_spec[3]
        );
        assert!(
            hit_spec[2] > 2.5 && hit_spec[2] > miss_spec[2] * 3.0,
            "captured emissive reflection blue channel ({}) should strongly exceed sky reflection ({})",
            hit_spec[2],
            miss_spec[2]
        );
    }

    #[test]
    fn hybrid_rt_gi_layout_and_temporal_firefly_clamp() {
        assert_eq!(std::mem::size_of::<GpuSdfOccluder>(), 48);
        assert_eq!(std::mem::size_of::<GpuGiProbe>(), 64);
        assert_eq!(std::mem::size_of::<TemporalGiReservoir>(), 32);

        let mut scene = HybridRtGiScene::new(1, 1, Vec3::new(0.0, 2.0, 2.0));
        scene.blend_alpha = 0.25;
        scene.firefly_clamp = 4.0;
        scene.surfaces[0] = GpuSurfacePixel::surface(Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.04, 1.0);
        // Extreme 500x emissive spike on reflection path
        scene.occluders.push(GpuSdfOccluder::emissive_sphere(
            Vec3::new(0.0, 2.0, -2.0),
            0.8,
            Vec3::ONE,
            500.0,
            0.05,
        ));

        let f0 = evaluate_hybrid_rt_gi_cpu(&scene);
        let spec0 = f0.specular_rt[0];
        let lum0 = 0.2126 * spec0[0] + 0.7152 * spec0[1] + 0.0722 * spec0[2];
        assert!(
            lum0 <= scene.firefly_clamp + 1e-3,
            "firefly rejection must clamp luminance <= {}, got {lum0}",
            scene.firefly_clamp
        );

        // Feed reservoir into frame 1 and verify exponential temporal accumulation advances weight
        scene.history = f0.reservoirs;
        scene.frame_index = 1;
        let f1 = evaluate_hybrid_rt_gi_cpu(&scene);
        assert!((f1.reservoirs[0].radiance_and_weight[3] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn hybrid_rt_gi_wgsl_validates_on_wgpu_device() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let device = gpu
            .device()
            .expect("wgpu device handle should exist on Metal");

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_hybrid_rt_gi_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_RT_GI_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("validate_hybrid_rt_gi_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("validate_hybrid_rt_gi_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_hybrid_rt_gi"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_hybrid_rt_gi"),
            compilation_options: Default::default(),
            cache: None,
        });
    }

    #[test]
    fn live_metal_hybrid_rt_gi_gpu_cpu_parity_and_energy_bounds() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let scene = build_benchmark_rt_gi_scene(64, 64);

        let cpu_out = evaluate_hybrid_rt_gi_cpu(&scene);
        let gpu_out = evaluate_hybrid_rt_gi_gpu(Some(&gpu), &scene)
            .expect("live Metal hybrid RT/GI dispatch should succeed");

        assert!(
            gpu_out.used_hardware_gpu,
            "expected live hardware GPU execution on Metal"
        );
        assert_eq!(gpu_out.resolved_rgba.len(), cpu_out.resolved_rgba.len());

        let mut max_resolved_err = 0.0_f32;
        let mut max_gi_err = 0.0_f32;
        let mut max_spec_err = 0.0_f32;
        let mut max_energy = 0.0_f32;
        let mut shadow_pixels = 0usize;
        let mut spec_hit_pixels = 0usize;

        for i in 0..gpu_out.resolved_rgba.len() {
            let g_res = gpu_out.resolved_rgba[i];
            let c_res = cpu_out.resolved_rgba[i];
            let g_gi = gpu_out.diffuse_gi[i];
            let c_gi = cpu_out.diffuse_gi[i];
            let g_sp = gpu_out.specular_rt[i];
            let c_sp = cpu_out.specular_rt[i];

            for ch in 0..4 {
                assert!(
                    g_res[ch].is_finite() && g_gi[ch].is_finite() && g_sp[ch].is_finite(),
                    "non-finite output at pixel {i} channel {ch}"
                );
                assert!(
                    g_res[ch] >= -1e-5 && g_gi[ch] >= -1e-5 && g_sp[ch] >= -1e-5,
                    "negative energy at pixel {i} channel {ch}"
                );
                max_resolved_err = max_resolved_err.max((g_res[ch] - c_res[ch]).abs());
                max_gi_err = max_gi_err.max((g_gi[ch] - c_gi[ch]).abs());
                max_spec_err = max_spec_err.max((g_sp[ch] - c_sp[ch]).abs());
            }
            for ch in 0..3 {
                max_energy = max_energy.max(g_res[ch]);
            }
            if g_res[3] < 0.2 {
                shadow_pixels += 1;
            }
            if g_sp[3] > 0.5 {
                spec_hit_pixels += 1;
            }
        }

        println!(
            "[Wave 8B Hybrid RT/GI Metal] 64x64 dispatch_ms={:.3}ms | cpu_ms={:.3}ms | max_err(resolved={:.6}, gi={:.6}, spec={:.6}) | max_energy={:.3} | shadowed_px={} | spec_hits={}",
            gpu_out.dispatch_ms,
            cpu_out.dispatch_ms,
            max_resolved_err,
            max_gi_err,
            max_spec_err,
            max_energy,
            shadow_pixels,
            spec_hit_pixels
        );

        assert!(
            max_energy > 0.1 && max_energy < 50.0,
            "energy bounds out of expected finite range: max_energy={max_energy}"
        );
        assert!(
            shadow_pixels > 0,
            "expected overhead sphere to cast contact shadows on floor"
        );
        assert!(
            spec_hit_pixels > 0,
            "expected specular reflections to hit scene SDF occluders"
        );
        assert!(
            max_resolved_err < 1e-3,
            "GPU/CPU resolved parity exceeded 1e-3: {max_resolved_err}"
        );
        assert!(
            max_gi_err < 1e-3,
            "GPU/CPU diffuse GI parity exceeded 1e-3: {max_gi_err}"
        );
        assert!(
            max_spec_err < 1e-3,
            "GPU/CPU specular RT parity exceeded 1e-3: {max_spec_err}"
        );
    }

    #[test]
    fn contact_shadow_sdf_pass_rays_house_surface_gpu_cpu_parity_zero_alloc() {
        let width = 16u32;
        let height = 16u32;
        let mut surfaces = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let wx = (x as f32 - 8.0) * 0.4;
                let wz = (y as f32 - 8.0) * 0.4;
                let depth = if y == height - 1 {
                    -1.0
                } else {
                    4.0 + y as f32 * 0.25
                };
                surfaces.push(RaysHouseSurface {
                    pos_depth: [wx, 0.0, wz, depth],
                    normal_roughness: [0.0, 1.0, 0.0, 0.45],
                    albedo_metallic: [0.7, 0.7, 0.7, 0.0],
                    motion_flags_id: [0.0, 0.0, 0.0, 1.0],
                });
            }
        }
        let occluders = vec![GpuSdfOccluder::sphere(
            Vec3::new(0.0, 0.75, 0.0),
            0.55,
            Vec3::splat(0.5),
            0.5,
        )];

        let cpu =
            evaluate_contact_shadow_sdf_cpu(&surfaces, &occluders, width, height, Vec3::Y, 2.5, 24);
        let gpu = WgpuRenderDevice::new_or_fallback();
        let mut pass =
            ContactShadowSdfPass::new(gpu.device().expect("wgpu device"), width, height, 16);
        let allocs_init = pass.buffer_allocations_total;

        let gpu_1 = pass
            .evaluate_surfaces_gpu(&gpu, &surfaces, &occluders, width, height, Vec3::Y, 2.5, 24)
            .expect("ContactShadowSdfPass GPU pass 1 must succeed");
        assert_eq!(pass.buffer_allocations_total, allocs_init);

        let gpu_2 = pass
            .evaluate_surfaces_gpu(&gpu, &surfaces, &occluders, width, height, Vec3::Y, 2.5, 24)
            .expect("ContactShadowSdfPass GPU pass 2 must succeed");
        assert_eq!(pass.buffer_allocations_total, allocs_init);

        assert_eq!(gpu_1.len(), cpu.len());
        assert_eq!(gpu_2.len(), cpu.len());

        let mut shadowed = 0usize;
        let mut lit = 0usize;
        for i in 0..cpu.len() {
            for ch in 0..4 {
                assert!(
                    (gpu_1[i][ch] - cpu[i][ch]).abs() < 1e-4,
                    "pixel {i} ch {ch} mismatch: gpu={} cpu={}",
                    gpu_1[i][ch],
                    cpu[i][ch]
                );
            }
            if cpu[i][3] > 0.5 {
                if cpu[i][0] < 0.05 {
                    shadowed += 1;
                } else if cpu[i][0] > 0.95 {
                    lit += 1;
                }
            }
        }
        assert!(
            shadowed > 0 && lit > 0,
            "expected both shadowed and lit pixels"
        );

        // Also confirm HybridRtGiScene::from_rays_house_surfaces converts cleanly
        let converted = HybridRtGiScene::from_rays_house_surfaces(
            width,
            height,
            Vec3::new(0.0, 2.0, 4.0),
            &surfaces,
        );
        assert!(
            converted.surfaces[(height as usize - 1) * width as usize].world_pos_and_valid[3] < 0.5
        );
        assert!(converted.surfaces[0].world_pos_and_valid[3] > 0.5);
    }

    #[test]
    fn contact_shadow_sdf_packed_wgsl_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let src = contact_shadow_sdf_packed_wgsl();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|err| panic!("Naga parse failed:\n{}", err.emit_to_string(&src)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("contact_shadow_sdf_packed_wgsl must validate in Naga");
    }
}
