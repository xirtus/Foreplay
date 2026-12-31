// SPDX-License-Identifier: MPL-2.0
//! Rays House — Unified Hardware-Resident Ray-Tracing, ReSTIR PT/PG, `Haar-NRC`,
//! `ForeplayDenoiser`, and Pre-Tonemap Reference Path Tracing (`foreplay-render::rays_house`).

pub mod backend;
pub mod causal_matsynth;
pub mod denoiser;
pub mod future_light;
pub mod geometry_fault_loader;
pub mod gpu_marks;
pub mod handle_table;
pub mod haar_nrc;
pub mod light_tree;
pub mod packed_surface;
pub mod pipeline;
pub mod pixsoma_full_c64;
pub mod reference_pt;
pub mod scene_contract;
pub mod soma_hologram_rt;
pub mod soma_jepa_causal;
pub mod sun_nrc;
pub mod sun_time_bake;

use bytemuck::{Pod, Zeroable};

pub use packed_surface::PackedRaysHouseSurface;

/// Instance flags carried in [`RaysHouseInstance::flags`].
/// Wind-swaying plants set `INSTANCE_FLAG_LEANS` so moving-caster shadow invalidation
/// does not wipe temporal history under trees in wind (`rayengine v0.1.7` discipline).
pub const INSTANCE_FLAG_NONE: u32 = 0;
pub const INSTANCE_FLAG_LEANS: u32 = 1 << 0;
pub const INSTANCE_FLAG_MOVING_CASTER: u32 = 1 << 1;
pub const INSTANCE_FLAG_CUTOUT_OMM: u32 = 1 << 2;
pub const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 1 << 3;
/// Not part of the attached static-sun bake (spawned after the bake was attached, or moved
/// since). Such instances never read the bake and still cast sun shadows onto baked receivers.
/// Set by [`pipeline::RayPipeline`]; callers do not need to set it.
pub const INSTANCE_FLAG_SUN_DYNAMIC: u32 = 1 << 4;

/// Surface flag (per pixel, written by the Rays House prep pass, never by callers): the pixel's
/// previous-frame position held another surface, so its temporal history must not be reused.
pub const SURFACE_FLAG_HISTORY_REJECTED: u32 = 1 << 6;
/// Surface flag (per pixel, written by the Rays House prep pass, never by callers): this pixel
/// traces no shadow or bounce rays this frame and keeps its history. See
/// [`future_light::SampleWindow`].
pub const SURFACE_FLAG_SAMPLE_SKIPPED: u32 = 1 << 7;

/// TLAS instance mask bit for instances inside the static-sun bake.
pub const TLAS_MASK_SUN_STATIC: u8 = 1 << 0;
/// TLAS instance mask bit for sun-dynamic instances (moving casters and
/// [`INSTANCE_FLAG_SUN_DYNAMIC`]). Rays that only need casters missing from the bake trace
/// with this mask; every other ray uses `0xFF`.
pub const TLAS_MASK_SUN_DYNAMIC: u8 = 1 << 1;

/// Ray-tracing execution backend selector.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum RayBackendKind {
    /// Portable `wgpu` compute `Cwbvh8` + `TlasBlasCache` + `SoftwareOmm64` (runs everywhere).
    #[default]
    ComputeCwbvh8,
    /// Native `wgpu::Features::EXPERIMENTAL_RAY_QUERY` (Metal RT / DX12 / Vulkan `VK_KHR_ray_query`).
    WgpuRayQuery,
    /// SexOS zero-syscall `SatinFrameBatch` + `Bobbin` `sm_86` SASS + T1 Tensor Core path.
    SexOsSatin,
}

/// Canonical 64-byte GPU-aligned surface record shared across VisBuffer/Raster G-buffer,
/// Wavefront ReSTIR, `ForeplayDenoiser`, and `Haar-NRC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RaysHouseSurface {
    /// `xyz` = world position, `w` = linear view depth (`< 0.0` on sky/miss).
    pub pos_depth: [f32; 4],
    /// `xyz` = shading normal, `w` = perceptual roughness `[0.02, 1.0]`.
    pub normal_roughness: [f32; 4],
    /// `rgb` = linear albedo, `a` = metallic `[0.0, 1.0]`.
    pub albedo_metallic: [f32; 4],
    /// `xy` = screen-space motion vector (pixels to previous frame), `z` = surface flags, `w` = instance_id as f32.
    pub motion_flags_id: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RaysHouseSurface>() == 64);

/// Canonical 48-byte light descriptor shared across `LightTree`, `WavefrontRestir`, and `ReferencePt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RaysHouseLight {
    /// `xyz` = world position (or direction for directional), `w` = radius / solid angle scale.
    pub pos_radius: [f32; 4],
    /// `rgb` = linear HDR radiance, `a` = scalar power weight (luminance * area).
    pub color_power: [f32; 4],
    /// `xyz` = normalized direction/emission normal, `w` = kind (`0=point, 1=dir, 2=spot, 3=area_tri`).
    pub dir_kind: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RaysHouseLight>() == 48);

/// Compact 32-byte per-pixel denoiser auxiliary guide record (`ForeplayDenoiser`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DenoiserGuideAux {
    /// `rgb` = diffuse demodulated factor, `a` = fog transmittance.
    pub diffuse_factor_fog: [f32; 4],
    /// `rgb` = specular demodulated factor, `a` = glass/water reflectance (`GlassInFactor`).
    pub specular_factor_glass: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DenoiserGuideAux>() == 32);
