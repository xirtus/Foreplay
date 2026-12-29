// SPDX-License-Identifier: MPL-2.0

//! GPU Follow-the-Leader XPBD Strand Simulation, Energy-Conserving Marschner
//! Dual-Scattering (`R + TT + TRT`), `vkhr` Quantized Voxel Volume LOD Raymarch,
//! and `CWBVH8` Cylindrical Curve Ray-Intersection for `foreplay-persona`.
//!
//! Integrates:
//! - [`PERSONA_HAIR_FTL_XPBD_WGSL`]: `@compute @workgroup_size(64)` Follow-the-Leader
//!   XPBD strand solver honoring `any-hair` ABI 101 (`tie_group`, `tail_u`,
//!   `structure_id`, `surface_hold`) and `com.unity.demoteam.hair` voxel
//!   pressure-gradient volume preservation.
//! - [`PERSONA_HAIR_MARSCHNER_WGSL`]: Energy-conserving Marschner `R + TT + TRT`
//!   dual-scattering shader (`MarschnerHairParams`), `vkhr` 32-bit voxel volume
//!   raymarch LOD fallback, and 80-byte `CWBVH8` cylindrical hair-curve ray
//!   intersection (`cs_persona_hair_marschner_trace` + `vs_persona_hair_strand` /
//!   `fs_persona_hair_marschner`).
//! - [`PERSONA_HAIR_STRAND_3D_WGSL`]: True `HeroLod0` 3D Catmull-Rom subdivided
//!   cylindrical micro-ribbon strand shader (`vs_persona_hair_strand_3d` /
//!   `fs_persona_hair_strand_3d` / `fs_persona_hair_strand_3d_depth`) featuring
//!   analytical cylindrical normals, `HairVolumeVoxelGrid` 3D density texture
//!   self-shadow raymarching, energy-conserving Marschner `R + TT + TRT`
//!   dual-scattering, and screen-space / alpha-to-coverage sub-pixel thinning.
//! - [`PersonaHairGpuPipeline`] and [`PersonaHeroStrandPass`]: `wgpu` 30 compute
//!   and render pipeline wrappers with explicit bind-group layouts, CPU-to-GPU
//!   upload helpers, and Metal/Naga validation tests.

#![forbid(unsafe_code)]

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_persona::{
    ANY_HAIR_ABI_VERSION, HairCurveXpbdAttrs, HairOpticsSheen, HairStrand, HairVolumeVoxelGrid,
};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::gpu_pathtracer::GpuPathTriangle;
use crate::lumen_vsm_hair_volumes::{
    MarschnerBsdfSample, MarschnerHairParams, evaluate_marschner_hair_bsdf,
};
use crate::sexos_gpu::{Cwbvh8, Cwbvh8Node};

/// Uniform block for [`PERSONA_HAIR_FTL_XPBD_WGSL`] (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct HairXpbdSimUniformsGpu {
    /// `[dt_seconds, substeps_f32, gravity_y, velocity_damping]`.
    pub dt_substep_gravity_damping: [f32; 4],
    /// `[wind_x, wind_y, wind_z, bend_stiffness]`.
    pub wind_and_stiffness: [f32; 4],
    /// `[voxel_bounds_min_x, voxel_bounds_min_y, voxel_bounds_min_z, pressure_strength]`.
    pub voxel_bounds_min_pressure: [f32; 4],
    /// `[voxel_bounds_max_x, voxel_bounds_max_y, voxel_bounds_max_z, surface_hold_stiffness]`.
    pub voxel_bounds_max_hold: [f32; 4],
    /// `[nx, ny, nz, strand_count]`.
    pub voxel_dims_and_counts: [u32; 4],
    /// `[head_center_x, head_center_y, head_center_z, head_radius]`.
    pub collider_sphere: [f32; 4],
    /// `[tie_anchor_x, tie_anchor_y, tie_anchor_z, tie_stiffness]`.
    pub tie_anchor_pos_stiffness: [f32; 4],
}

impl Default for HairXpbdSimUniformsGpu {
    fn default() -> Self {
        Self {
            dt_substep_gravity_damping: [1.0 / 60.0, 4.0, -9.81, 0.96],
            wind_and_stiffness: [0.0, 0.0, 0.0, 0.35],
            voxel_bounds_min_pressure: [-0.35, 1.2, -0.35, 0.8],
            voxel_bounds_max_hold: [0.35, 2.0, 0.35, 0.85],
            voxel_dims_and_counts: [8, 8, 8, 0],
            collider_sphere: [0.0, 1.62, 0.0, 0.095],
            tie_anchor_pos_stiffness: [0.0, 1.64, -0.11, 0.92],
        }
    }
}

/// Per-particle state for FTL-XPBD hair simulation (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HairParticleGpu {
    /// `[pos_x, pos_y, pos_z, inv_mass]` (`inv_mass == 0.0` for pinned scalp roots).
    pub pos_inv_mass: [f32; 4],
    /// `[prev_pos_x, prev_pos_y, prev_pos_z, segment_rest_length]`.
    pub prev_pos_rest_len: [f32; 4],
    /// `[rest_dir_x, rest_dir_y, rest_dir_z, normalized_strand_u]`.
    pub rest_dir_u: [f32; 4],
}

/// Per-strand `any-hair` ABI 101 metadata for GPU FTL-XPBD (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HairStrandMetaGpu {
    /// First particle index into `b_particles`.
    pub first_particle: u32,
    /// Number of particles in this strand (`>= 2`).
    pub point_count: u32,
    /// Packed `tie_group | (structure_id << 16)`.
    pub packed_ids: u32,
    /// Must equal [`ANY_HAIR_ABI_VERSION`] (`101`).
    pub abi_version: u32,
    /// Normalized tie gather position along strand in `[0.0, 1.0]`.
    pub tail_u: f32,
    /// Scalp/tie surface-hold stiffness in `[0.0, 1.0]`.
    pub surface_hold: f32,
    /// Reserved ABI padding.
    pub _pad0: u32,
    /// Reserved ABI padding.
    pub _pad1: u32,
}

impl Default for HairStrandMetaGpu {
    fn default() -> Self {
        Self {
            first_particle: 0,
            point_count: 0,
            packed_ids: 0,
            abi_version: ANY_HAIR_ABI_VERSION,
            tail_u: 0.0,
            surface_hold: 0.0,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

impl HairStrandMetaGpu {
    /// Packs [`HairCurveXpbdAttrs`] (ABI 101) and particle range into GPU metadata.
    #[must_use]
    pub fn from_abi_attrs(
        first_particle: u32,
        point_count: u32,
        attrs: &HairCurveXpbdAttrs,
    ) -> Self {
        let words = attrs.pack_abi_words();
        Self {
            first_particle,
            point_count,
            packed_ids: words[0],
            abi_version: words[3],
            tail_u: attrs.tail_u.clamp(0.0, 1.0),
            surface_hold: attrs.surface_hold.clamp(0.0, 1.0),
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// GPU voxel pressure cell mirroring [`HairVolumeVoxelGrid`] gradients (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HairVoxelPressureGpu {
    /// `[grad_p_x, grad_p_y, grad_p_z, pressure_scalar]`.
    pub grad_and_pressure: [f32; 4],
}

/// Staged CPU upload packet for FTL-XPBD compute simulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HairXpbdGpuUpload {
    pub particles: Vec<HairParticleGpu>,
    pub strand_meta: Vec<HairStrandMetaGpu>,
    pub voxel_pressure: Vec<HairVoxelPressureGpu>,
    pub scalp_rest_positions: Vec<[f32; 4]>,
    pub strand_count: u32,
}

/// Uniform block for [`PERSONA_HAIR_MARSCHNER_WGSL`] (256 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct MarschnerHairUniformsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `[cam_pos_x, cam_pos_y, cam_pos_z, lod_switch_distance]`.
    pub camera_pos_lod_dist: [f32; 4],
    /// `[light_dir_x, light_dir_y, light_dir_z, light_intensity]`.
    pub light_dir_intensity: [f32; 4],
    /// `[light_r, light_g, light_b, dual_scatter_boost]`.
    pub light_color_dual_scatter: [f32; 4],
    /// `[melanin, pheomelanin_redness, longitudinal_roughness, azimuthal_roughness]`.
    pub marschner_a: [f32; 4],
    /// `[cuticle_tilt_rad, ior, backlit, specular_scale]`.
    pub marschner_b: [f32; 4],
    /// `[voxel_bounds_min_x, voxel_bounds_min_y, voxel_bounds_min_z, extinction_scale]`.
    pub voxel_bounds_min_ext: [f32; 4],
    /// `[voxel_bounds_max_x, voxel_bounds_max_y, voxel_bounds_max_z, max_density]`.
    pub voxel_bounds_max_maxd: [f32; 4],
    /// `[nx, ny, nz, segment_count]`.
    pub voxel_dims_and_rt: [u32; 4],
    /// `[screen_width, screen_height, cwbvh_node_count, strand_density_lod_bias]`.
    pub screen_dims_node_count: [u32; 4],
}

impl MarschnerHairUniformsGpu {
    /// Constructs GPU Marschner uniforms from [`MarschnerHairParams`], camera matrices,
    /// and a [`HairVolumeVoxelGrid`].
    #[must_use]
    pub fn from_params(
        params: &MarschnerHairParams,
        view_proj: Mat4,
        camera_pos: Vec3,
        light_dir: Vec3,
        voxel_grid: &HairVolumeVoxelGrid,
        screen_width: u32,
        screen_height: u32,
        segment_count: u32,
        cwbvh_node_count: u32,
    ) -> Self {
        let l = light_dir.normalize_or(Vec3::Y);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos_lod_dist: [camera_pos.x, camera_pos.y, camera_pos.z, 3.5],
            light_dir_intensity: [l.x, l.y, l.z, 2.8],
            light_color_dual_scatter: [1.0, 0.98, 0.95, 0.35],
            marschner_a: [
                params.melanin,
                params.pheomelanin_redness,
                params.longitudinal_roughness,
                params.azimuthal_roughness,
            ],
            marschner_b: [
                params.cuticle_tilt_rad,
                params.ior,
                params.backlit,
                params.specular_scale,
            ],
            voxel_bounds_min_ext: [
                voxel_grid.bounds_min.x,
                voxel_grid.bounds_min.y,
                voxel_grid.bounds_min.z,
                14.0,
            ],
            voxel_bounds_max_maxd: [
                voxel_grid.bounds_max.x,
                voxel_grid.bounds_max.y,
                voxel_grid.bounds_max.z,
                voxel_grid.max_density.max(1.0),
            ],
            voxel_dims_and_rt: [
                voxel_grid.dims[0],
                voxel_grid.dims[1],
                voxel_grid.dims[2],
                segment_count,
            ],
            screen_dims_node_count: [
                screen_width.max(1),
                screen_height.max(1),
                cwbvh_node_count,
                0,
            ],
        }
    }

    /// Maps legacy [`HairOpticsSheen`] into [`MarschnerHairParams`] for unified shading.
    #[must_use]
    pub fn marschner_from_sheen(sheen: &HairOpticsSheen) -> MarschnerHairParams {
        let redness = ((sheen.base_color.x - sheen.base_color.z) * 1.4).clamp(0.05, 0.95);
        MarschnerHairParams {
            melanin: sheen.melanin.clamp(0.0, 1.0),
            pheomelanin_redness: redness,
            longitudinal_roughness: sheen.roughness_longitudinal.clamp(0.02, 1.0),
            azimuthal_roughness: sheen.roughness_azimuthal.clamp(0.02, 1.0),
            cuticle_tilt_rad: sheen.shift_angle_rad.clamp(-0.35, 0.35),
            ior: 1.55,
            backlit: 1.05,
            specular_scale: sheen.dual_lobe_gain.max(0.0),
        }
    }
}

impl Default for MarschnerHairUniformsGpu {
    fn default() -> Self {
        let params = MarschnerHairParams::default();
        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.3), Vec3::splat(0.3), [4, 4, 4], 0.25, 8.0);
        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 1.65, 0.8), 60.0, 1.0);
        cam.near = 0.05;
        cam.far = 50.0;
        cam.look_at(Vec3::new(0.0, 1.62, 0.0), Vec3::Y);
        let vp = cam.view_projection_matrix();
        Self::from_params(
            &params,
            vp,
            Vec3::new(0.0, 1.65, 0.8),
            Vec3::new(0.3, 0.8, 0.5),
            &grid,
            64,
            64,
            0,
            0,
        )
    }
}

/// GPU cylindrical hair segment payload for `CWBVH8` curve intersection & rasterization (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HairCurveSegGpu {
    /// `[p0_x, p0_y, p0_z, radius_0]`.
    pub p0_r0: [f32; 4],
    /// `[p1_x, p1_y, p1_z, radius_1]`.
    pub p1_r1: [f32; 4],
    /// `[tangent_x, tangent_y, tangent_z, normalized_strand_u]`.
    pub tangent_u: [f32; 4],
    /// `[tint_r, tint_g, tint_b, melanin_override]` (`< 0.0` uses uniform `melanin`).
    pub tint_melanin: [f32; 4],
}

/// Leaf-ordered `CWBVH8` curve hierarchy ready for GPU upload.
#[derive(Clone, Debug, Default)]
pub struct HairCurveCwbvh8Upload {
    pub segments: Vec<HairCurveSegGpu>,
    pub nodes: Vec<Cwbvh8Node>,
}

/// Uniform block for [`PERSONA_HAIR_STRAND_3D_WGSL`] (224 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct HeroStrandUniformsGpu {
    /// Camera view-projection matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `[cam_pos_x, cam_pos_y, cam_pos_z, shadow_sigma]`.
    pub camera_pos_shadow_sigma: [f32; 4],
    /// `[light_dir_x, light_dir_y, light_dir_z, light_intensity]`.
    pub light_dir_intensity: [f32; 4],
    /// `[light_r, light_g, light_b, dual_scatter_boost]`.
    pub light_color_dual_scatter: [f32; 4],
    /// `[ambient_r, ambient_g, ambient_b, root_ao_strength]`.
    pub ambient_color_root_ao: [f32; 4],
    /// `[melanin, pheomelanin_redness, longitudinal_roughness, azimuthal_roughness]`.
    pub marschner_a: [f32; 4],
    /// `[cuticle_tilt_rad, ior, backlit, specular_scale]`.
    pub marschner_b: [f32; 4],
    /// `[voxel_bounds_min_x, voxel_bounds_min_y, voxel_bounds_min_z, shadow_bias_m]`.
    pub voxel_bounds_min_bias: [f32; 4],
    /// `[voxel_bounds_max_x, voxel_bounds_max_y, voxel_bounds_max_z, shadow_steps_f32]`.
    pub voxel_bounds_max_steps: [f32; 4],
    /// `[viewport_width_px, viewport_height_px, proj_y_scale, min_pixel_width]`.
    pub viewport_and_aa: [f32; 4],
    /// `[min_radius_m, max_radius_m, depth_alpha_cutoff, shadow_mode]`
    /// (`shadow_mode`: `0.0` = live 3D density raymarch, `1.0` = baked `G` optical depth, `2.0` = blend).
    pub strand_radius_and_flags: [f32; 4],
    /// Round-17 H06 compensation: `[self_shadow_strength, energy_fill, 0, 0]`.
    /// `strength` lerps transmittance toward 1; `fill` returns the blocked
    /// direct energy as diffuse multiple scattering (energy-conserving).
    pub shadow_energy: [f32; 4],
}

impl HeroStrandUniformsGpu {
    /// Default physical hero strand micro-ribbon minimum radius (`0.2 mm`).
    pub const DEFAULT_MIN_RADIUS_M: f32 = 0.0002;
    /// Default physical hero strand micro-ribbon maximum radius (`0.4 mm`).
    pub const DEFAULT_MAX_RADIUS_M: f32 = 0.0004;

    /// Builds uniforms from [`MarschnerHairParams`], camera matrices, light direction,
    /// [`HairVolumeVoxelGrid`] bounds, and target viewport resolution.
    #[must_use]
    pub fn from_params(
        params: &MarschnerHairParams,
        view_proj: Mat4,
        camera_pos: Vec3,
        light_dir: Vec3,
        voxel_grid: &HairVolumeVoxelGrid,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Self {
        let l = light_dir.normalize_or(Vec3::new(0.35, 0.78, 0.52));
        // For orthonormal view matrices, row 1 norm of `proj * view` equals |proj[1][1]|.
        let proj_y_scale = Vec3::new(view_proj.x_axis.y, view_proj.y_axis.y, view_proj.z_axis.y)
            .length()
            .max(0.1);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_shadow_sigma: [camera_pos.x, camera_pos.y, camera_pos.z, 40.0],
            light_dir_intensity: [l.x, l.y, l.z, 3.0],
            light_color_dual_scatter: [1.0, 0.98, 0.95, 0.55],
            ambient_color_root_ao: [0.055, 0.060, 0.075, 0.65],
            marschner_a: [
                params.melanin,
                params.pheomelanin_redness,
                params.longitudinal_roughness,
                params.azimuthal_roughness,
            ],
            marschner_b: [
                params.cuticle_tilt_rad,
                params.ior,
                params.backlit,
                params.specular_scale,
            ],
            voxel_bounds_min_bias: [
                voxel_grid.bounds_min.x,
                voxel_grid.bounds_min.y,
                voxel_grid.bounds_min.z,
                0.004,
            ],
            voxel_bounds_max_steps: [
                voxel_grid.bounds_max.x,
                voxel_grid.bounds_max.y,
                voxel_grid.bounds_max.z,
                14.0,
            ],
            viewport_and_aa: [
                viewport_width.max(1) as f32,
                viewport_height.max(1) as f32,
                proj_y_scale,
                1.25,
            ],
            strand_radius_and_flags: [
                Self::DEFAULT_MIN_RADIUS_M,
                Self::DEFAULT_MAX_RADIUS_M,
                0.55,
                0.0,
            ],
            shadow_energy: [1.0, 0.0, 1.0, 0.0],
        }
    }
}

impl Default for HeroStrandUniformsGpu {
    fn default() -> Self {
        let params = MarschnerHairParams::blonde_hipster_preset();
        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.3), Vec3::splat(0.3), [4, 4, 4], 0.25, 8.0);
        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 1.65, 0.45), 45.0, 1.0);
        cam.near = 0.05;
        cam.far = 20.0;
        cam.look_at(Vec3::new(0.0, 1.60, 0.0), Vec3::Y);
        Self::from_params(
            &params,
            cam.view_projection_matrix(),
            Vec3::new(0.0, 1.65, 0.45),
            Vec3::new(0.35, 0.78, 0.52),
            &grid,
            256,
            256,
        )
    }
}

/// GPU Catmull-Rom subdivided `HeroLod0` cylindrical hair strand segment (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HeroStrandSegmentGpu {
    /// `[p0_x, p0_y, p0_z, w0_radius_m]`.
    pub p0_w0: [f32; 4],
    /// `[p1_x, p1_y, p1_z, w1_radius_m]`.
    pub p1_w1: [f32; 4],
    /// Smooth curve-continuous tangent at `p0` and normalized root-to-tip parameter `[t0.xyz, u0]`.
    pub t0_u0: [f32; 4],
    /// Smooth curve-continuous tangent at `p1` and normalized root-to-tip parameter `[t1.xyz, u1]`.
    pub t1_u1: [f32; 4],
    /// `[tint_r, tint_g, tint_b, strand_id]` at `p0` (root-side endpoint).
    pub tint_strand_id: [f32; 4],
    /// `[tint_r, tint_g, tint_b, 0]` at `p1` (tip-side endpoint). When a groom
    /// supplies per-point source colour the shader interpolates this root→tip
    /// gradient instead of using `tint_strand_id.xyz` at both ends.
    pub tint_end: [f32; 4],
}

/// Posed section of a groom guide. Coverage is sampled from the source groom.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GroomGuideRowGpu {
    pub center_coverage: [f32; 4],
    /// Width vector and radius scale for feathering the start of overlapping locks.
    pub across: [f32; 4],
    /// Posed frame normal and rest-space pigment gain interpolated along the guide.
    pub normal: [f32; 4],
}

/// One seeded child curve, expanded into render segments on the GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GroomFollowerGpu {
    /// First guide row, row count, first output segment, and flyaway flag.
    pub span: [u32; 4],
    /// Cross-section coordinates, phase, and normalized end along the guide.
    pub shape: [f32; 4],
    /// RGB and representative fiber radius in meters.
    pub tint_radius: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GroomColliderGpu {
    pub start_radius: [f32; 4],
    pub end: [f32; 4],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PersonaGroomGpu {
    pub rows: Vec<GroomGuideRowGpu>,
    pub followers: Vec<GroomFollowerGpu>,
    pub colliders: Vec<GroomColliderGpu>,
}

impl PersonaGroomGpu {
    pub fn segment_count(&self) -> usize {
        self.followers
            .iter()
            .map(|f| f.span[1].saturating_sub(1) as usize)
            .sum()
    }
}

const GROOM_FOLLOWERS_WGSL: &str = include_str!("persona_groom_followers.wgsl");

const _: () = assert!(std::mem::size_of::<HairXpbdSimUniformsGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HairParticleGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HairStrandMetaGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HairVoxelPressureGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<MarschnerHairUniformsGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HairCurveSegGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HeroStrandUniformsGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<HeroStrandSegmentGpu>() % 16 == 0);
const _: () = assert!(std::mem::size_of::<Cwbvh8Node>() == 80);

/// `@compute @workgroup_size(64)` Follow-the-Leader XPBD shader respecting `any-hair`
/// ABI 101 (`tie_group`, `tail_u`, `structure_id`, `surface_hold`) and
/// `com.unity.demoteam.hair` voxel pressure-gradient volume preservation.
pub const PERSONA_HAIR_FTL_XPBD_WGSL: &str = r#"
struct HairXpbdSimUniforms {
    dt_substep_gravity_damping: vec4<f32>,
    wind_and_stiffness: vec4<f32>,
    voxel_bounds_min_pressure: vec4<f32>,
    voxel_bounds_max_hold: vec4<f32>,
    voxel_dims_and_counts: vec4<u32>,
    collider_sphere: vec4<f32>,
    tie_anchor_pos_stiffness: vec4<f32>,
};

struct HairParticleGpu {
    pos_inv_mass: vec4<f32>,
    prev_pos_rest_len: vec4<f32>,
    rest_dir_u: vec4<f32>,
};

struct HairStrandMetaGpu {
    first_particle: u32,
    point_count: u32,
    packed_ids: u32,
    abi_version: u32,
    tail_u: f32,
    surface_hold: f32,
    _pad0: u32,
    _pad1: u32,
};

struct HairVoxelPressureGpu {
    grad_and_pressure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_sim: HairXpbdSimUniforms;
@group(0) @binding(1) var<storage, read_write> b_particles: array<HairParticleGpu>;
@group(0) @binding(2) var<storage, read> b_strand_meta: array<HairStrandMetaGpu>;
@group(0) @binding(3) var<storage, read> b_voxel_pressure: array<HairVoxelPressureGpu>;
@group(0) @binding(4) var<storage, read> b_scalp_rest: array<vec4<f32>>;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 > 1e-10) {
        return v * inverseSqrt(len2);
    }
    return fallback;
}

fn voxel_flat_idx(ix: u32, iy: u32, iz: u32, dims: vec3<u32>) -> u32 {
    return ix + iy * dims.x + iz * dims.x * dims.y;
}

fn sample_voxel_pressure_grad(pos: vec3<f32>) -> vec4<f32> {
    let bmin = u_sim.voxel_bounds_min_pressure.xyz;
    let bmax = u_sim.voxel_bounds_max_hold.xyz;
    if (any(pos < bmin) || any(pos > bmax)) {
        return vec4<f32>(0.0);
    }
    let dims = max(u_sim.voxel_dims_and_counts.xyz, vec3<u32>(1u));
    let span = max(bmax - bmin, vec3<f32>(1e-4));
    let rel = ((pos - bmin) / span) * vec3<f32>(dims) - vec3<f32>(0.5);
    let max_coord = vec3<f32>(dims - vec3<u32>(1u));
    let g = clamp(rel, vec3<f32>(0.0), max_coord);

    let i0 = vec3<u32>(floor(g));
    let i1 = min(i0 + vec3<u32>(1u), dims - vec3<u32>(1u));
    let f = g - vec3<f32>(i0);

    var acc = vec4<f32>(0.0);
    for (var dz: u32 = 0u; dz <= 1u; dz = dz + 1u) {
        let cz = select(i0.z, i1.z, dz == 1u);
        let wz = select(1.0 - f.z, f.z, dz == 1u);
        for (var dy: u32 = 0u; dy <= 1u; dy = dy + 1u) {
            let cy = select(i0.y, i1.y, dy == 1u);
            let wy = select(1.0 - f.y, f.y, dy == 1u);
            for (var dx: u32 = 0u; dx <= 1u; dx = dx + 1u) {
                let cx = select(i0.x, i1.x, dx == 1u);
                let wx = select(1.0 - f.x, f.x, dx == 1u);
                let w = wx * wy * wz;
                let idx = voxel_flat_idx(cx, cy, cz, dims);
                acc = acc + b_voxel_pressure[idx].grad_and_pressure * w;
            }
        }
    }
    return acc;
}

fn project_head_collider(pos: vec3<f32>) -> vec3<f32> {
    let center = u_sim.collider_sphere.xyz;
    let radius = max(u_sim.collider_sphere.w, 0.001);
    let delta = pos - center;
    let dist2 = dot(delta, delta);
    if (dist2 < radius * radius) {
        let n = safe_normalize(delta, vec3<f32>(0.0, 1.0, 0.0));
        return center + n * radius;
    }
    return pos;
}

@compute @workgroup_size(64)
fn cs_persona_hair_ftl_xpbd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let strand_idx = gid.x;
    if (strand_idx >= u_sim.voxel_dims_and_counts.w) {
        return;
    }

    let strand_meta = b_strand_meta[strand_idx];
    let base = strand_meta.first_particle;
    let count = strand_meta.point_count;
    if (count < 2u) {
        return;
    }

    // Decode any-hair ABI 101 attributes.
    let tie_group = strand_meta.packed_ids & 0xFFFFu;
    let structure_id = (strand_meta.packed_ids >> 16u) & 0xFFFFu;
    let tail_u = clamp(strand_meta.tail_u, 0.0, 1.0);
    let surface_hold = clamp(strand_meta.surface_hold, 0.0, 1.0);

    let substeps = max(u32(round(u_sim.dt_substep_gravity_damping.y)), 1u);
    let sub_dt = u_sim.dt_substep_gravity_damping.x / f32(substeps);
    let damping = clamp(u_sim.dt_substep_gravity_damping.w, 0.5, 0.999);
    let gravity = vec3<f32>(0.0, u_sim.dt_substep_gravity_damping.z, 0.0);
    let wind = u_sim.wind_and_stiffness.xyz;
    let bend_stiff = clamp(u_sim.wind_and_stiffness.w, 0.0, 0.95);
    let pressure_gain = max(u_sim.voxel_bounds_min_pressure.w, 0.0);
    let hold_stiff = clamp(u_sim.voxel_bounds_max_hold.w, 0.0, 1.0);
    let tie_stiff = clamp(u_sim.tie_anchor_pos_stiffness.w, 0.0, 0.98);

    for (var step: u32 = 0u; step < substeps; step = step + 1u) {
        // 1. Predict particle positions + voxel pressure volume preservation + ABI 101 holds.
        for (var i: u32 = 1u; i < count; i = i + 1u) {
            let p_idx = base + i;
            var part = b_particles[p_idx];
            if (part.pos_inv_mass.w <= 0.0) {
                continue;
            }

            let cur_pos = part.pos_inv_mass.xyz;
            let prev_pos = part.prev_pos_rest_len.xyz;
            let strand_u = clamp(part.rest_dir_u.w, 0.0, 1.0);

            var vel = (cur_pos - prev_pos) * damping;
            let vp = sample_voxel_pressure_grad(cur_pos);

            // Effective ABI 101 scalp surface-hold weight along strand_u.
            var hold_w = surface_hold * (1.0 - strand_u);
            if (tie_group > 0u) {
                if (strand_u <= tail_u) {
                    hold_w = surface_hold;
                } else {
                    let release = 1.0 - clamp((strand_u - tail_u) / 0.08, 0.0, 1.0);
                    hold_w = surface_hold * release;
                }
            }

            // Voxel pressure gradient pushes dense strands outward to preserve hair volume.
            let pressure_accel = -vp.xyz * pressure_gain * (1.0 - hold_w * 0.85);
            var next_pos = cur_pos + vel + (gravity + wind + pressure_accel) * (sub_dt * sub_dt);

            // Scalp surface hold pulls pre-tie strands cleanly along the skull manifold.
            let scalp_target = b_scalp_rest[p_idx].xyz;
            next_pos = mix(next_pos, scalp_target, clamp(hold_w * hold_stiff, 0.0, 0.96));

            // Hair-tie ring constraint gathering strands in tie_group around tail_u.
            if (tie_group > 0u) {
                let band_d = (strand_u - tail_u) / 0.08;
                let band_w = exp(-(band_d * band_d));
                let struct_angle = f32(structure_id) * 2.0943951;
                let struct_offset = vec3<f32>(cos(struct_angle), 0.0, sin(struct_angle))
                    * select(0.0, 0.004, structure_id > 0u);
                let tie_target = u_sim.tie_anchor_pos_stiffness.xyz + struct_offset;
                next_pos = mix(next_pos, tie_target, clamp(band_w * tie_stiff, 0.0, 0.95));
            }

            next_pos = project_head_collider(next_pos);
            part.prev_pos_rest_len = vec4<f32>(cur_pos, part.prev_pos_rest_len.w);
            part.pos_inv_mass = vec4<f32>(next_pos, part.pos_inv_mass.w);
            b_particles[p_idx] = part;
        }

        // 2. Follow-the-Leader (FTL) root-to-tip inextensible distance + bending projection.
        for (var i: u32 = 1u; i < count; i = i + 1u) {
            let prev_part = b_particles[base + i - 1u];
            var curr_part = b_particles[base + i];
            if (curr_part.pos_inv_mass.w <= 0.0) {
                continue;
            }

            let parent_pos = prev_part.pos_inv_mass.xyz;
            let curr_pos = curr_part.pos_inv_mass.xyz;
            let rest_len = max(curr_part.prev_pos_rest_len.w, 1e-4);
            let rest_dir = safe_normalize(curr_part.rest_dir_u.xyz, vec3<f32>(0.0, -1.0, 0.0));
            let strand_u = clamp(curr_part.rest_dir_u.w, 0.0, 1.0);

            let seg_dir = safe_normalize(curr_pos - parent_pos, rest_dir);
            var projected = parent_pos + seg_dir * rest_len;

            // Softer bending in the swinging ponytail past tail_u.
            let local_bend = bend_stiff * select(1.0, 0.3, tie_group > 0u && strand_u > tail_u);
            let bend_target = parent_pos + rest_dir * rest_len;
            projected = parent_pos + safe_normalize(mix(projected, bend_target, local_bend) - parent_pos, seg_dir) * rest_len;
            projected = project_head_collider(projected);

            // FTL correction term added gently to prev_pos to prevent artificial damping drag.
            let ftl_corr = projected - curr_pos;
            let updated_prev = curr_part.prev_pos_rest_len.xyz + ftl_corr * 0.35;

            curr_part.pos_inv_mass = vec4<f32>(projected, curr_part.pos_inv_mass.w);
            curr_part.prev_pos_rest_len = vec4<f32>(updated_prev, rest_len);
            b_particles[base + i] = curr_part;
        }
    }
}
"#;

/// Energy-conserving Marschner `R + TT + TRT` dual-scattering shader with `vkhr`
/// quantized tangent/density voxel volume raymarch LOD fallback and 80-byte `CWBVH8`
/// cylindrical curve ray-intersection (`cs_persona_hair_marschner_trace` +
/// `vs_persona_hair_strand` / `fs_persona_hair_marschner`).
pub const PERSONA_HAIR_MARSCHNER_WGSL: &str = r#"
struct MarschnerHairUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_lod_dist: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_dual_scatter: vec4<f32>,
    marschner_a: vec4<f32>,
    marschner_b: vec4<f32>,
    voxel_bounds_min_ext: vec4<f32>,
    voxel_bounds_max_maxd: vec4<f32>,
    voxel_dims_and_rt: vec4<u32>,
    screen_dims_node_count: vec4<u32>,
};

struct HairCurveSegGpu {
    p0_r0: vec4<f32>,
    p1_r1: vec4<f32>,
    tangent_u: vec4<f32>,
    tint_melanin: vec4<f32>,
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

struct HairCurveRayHit {
    hit: u32,
    t: f32,
    u: f32,
    seg_idx: u32,
    pos: vec3<f32>,
    tangent: vec3<f32>,
    tint: vec3<f32>,
    melanin_override: f32,
};

struct VkhrVoxelSample {
    tangent: vec3<f32>,
    density: f32,
    coherence: f32,
};

@group(0) @binding(0) var<uniform> u_hair: MarschnerHairUniforms;
@group(0) @binding(1) var<storage, read> b_segments: array<HairCurveSegGpu>;
@group(0) @binding(2) var<storage, read> b_cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(3) var<storage, read> b_vkhr_voxels: array<u32>;
@group(1) @binding(0) var<storage, read_write> b_trace_output: array<vec4<f32>>;

fn safe_norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn hair_gaussian(variance_b: f32, x: f32) -> f32 {
    let b = max(variance_b, 0.01);
    return exp(-0.5 * (x * x) / (b * b)) / (2.50662827 * b);
}

fn schlick_fresnel(cos_x: f32, eta: f32) -> f32 {
    let f0_root = (1.0 - eta) / (1.0 + eta);
    let f0 = f0_root * f0_root;
    let c = pow(1.0 - clamp(cos_x, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * c;
}

fn melanin_absorption_sigma(melanin: f32, redness: f32) -> vec3<f32> {
    let m = clamp(melanin, 0.0, 0.9999);
    let r = clamp(redness, 0.0, 1.0);
    let density = -log(1.0 - m);
    let eumelanin = density * (1.0 - r);
    let pheomelanin = density * r;
    return vec3<f32>(
        eumelanin * 0.506 + pheomelanin * 0.343,
        eumelanin * 0.841 + pheomelanin * 0.733,
        eumelanin * 1.653 + pheomelanin * 1.924,
    );
}

// Energy-conserving Marschner R + TT + TRT dual-scattering BSDF evaluation.
fn eval_marschner_r_tt_trt(
    tangent: vec3<f32>,
    light_dir: vec3<f32>,
    view_dir: vec3<f32>,
    melanin_override: f32,
    tint: vec3<f32>,
    dual_scatter_weight: f32,
) -> vec3<f32> {
    let t = safe_norm3(tangent, vec3<f32>(0.0, 1.0, 0.0));
    let l = safe_norm3(light_dir, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_norm3(view_dir, vec3<f32>(0.0, 0.0, 1.0));

    let melanin = select(melanin_override, u_hair.marschner_a.x, melanin_override < 0.0);
    let redness = u_hair.marschner_a.y;
    let beta_l = clamp(u_hair.marschner_a.z, 0.02, 1.0);
    let beta_n = clamp(u_hair.marschner_a.w, 0.02, 1.0);
    let alpha = clamp(u_hair.marschner_b.x, -0.35, 0.35);
    let eta = clamp(u_hair.marschner_b.y, 1.05, 2.5);
    let backlit = max(u_hair.marschner_b.z, 0.0);
    let spec_scale = max(u_hair.marschner_b.w, 0.0);

    let v_dot_l = clamp(dot(v, l), -1.0, 1.0);
    let sin_theta_l = clamp(dot(l, t), -1.0, 1.0);
    let sin_theta_v = clamp(dot(v, t), -1.0, 1.0);
    let theta_l = asin(sin_theta_l);
    let theta_v = asin(sin_theta_v);
    let theta_h = 0.5 * (theta_l + theta_v);
    let theta_d = 0.5 * abs(theta_v - theta_l);
    let cos_theta_d = max(cos(theta_d), 0.05);

    let lp = l - t * sin_theta_l;
    let vp = v - t * sin_theta_v;
    let norm_prod = sqrt(max(dot(lp, lp) * dot(vp, vp), 0.0));
    var cos_phi = 1.0;
    if (norm_prod > 1e-6) {
        cos_phi = clamp(dot(lp, vp) / norm_prod, -1.0, 1.0);
    }
    let cos_half_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
    let n_prime = sqrt(max(eta * eta - 1.0 + cos_theta_d * cos_theta_d, 0.01)) / cos_theta_d;
    let sigma_a = melanin_absorption_sigma(melanin, redness);

    // 1. Primary cuticle reflection R (-2 * alpha).
    let b_r = max(beta_l * beta_l, 1e-4);
    let mp_r = hair_gaussian(b_r, sin(theta_h + 2.0 * alpha));
    let np_r = 0.25 * cos_half_phi;
    let f_r = schlick_fresnel(sqrt(max(0.5 + 0.5 * v_dot_l, 0.0)), eta);
    let r_lobe = vec3<f32>(mp_r * np_r * f_r * spec_scale);

    // 2. Transmitted TT backlight halo (+alpha) with Fresnel energy complement (1 - F)^2.
    let b_tt = max(beta_l * beta_l * 0.5, 1e-4);
    let mp_tt = hair_gaussian(b_tt, sin(theta_h - alpha));
    let a_inv = 1.0 / max(n_prime, 1.0);
    let h_tt = clamp(cos_half_phi * (1.0 + a_inv * (0.6 - 0.8 * cos_phi)), -0.99, 0.99);
    let f_tt_i = schlick_fresnel(cos_theta_d * sqrt(max(1.0 - h_tt * h_tt, 0.0)), eta);
    let f_tt = (1.0 - f_tt_i) * (1.0 - f_tt_i);
    let path_tt = sqrt(max(1.0 - (h_tt * a_inv) * (h_tt * a_inv), 0.01)) / cos_theta_d;
    let t_tt = exp(-2.0 * sigma_a * path_tt);
    let phi_tt_sharp = clamp(3.65 / (beta_n * 3.3), 1.2, 6.0);
    let np_tt = exp(-phi_tt_sharp * cos_phi - (phi_tt_sharp + 0.33));
    let tt_lobe = t_tt * (mp_tt * np_tt * f_tt * backlit);

    // 3. Internal reflection TRT (+3 * alpha) with Fresnel energy split (1 - F)^2 * F.
    let b_trt = max(beta_l * beta_l * 2.0, 1e-4);
    let mp_trt = hair_gaussian(b_trt, sin(theta_h - 3.0 * alpha));
    let f_trt_i = schlick_fresnel(cos_theta_d * 0.5, eta);
    let f_trt = (1.0 - f_trt_i) * (1.0 - f_trt_i) * f_trt_i;
    let path_trt = 2.0 / cos_theta_d;
    let t_trt = exp(-2.0 * sigma_a * path_trt);
    let trt_sharp = clamp(4.0 / beta_n, 4.0, 20.0);
    let np_trt = exp(trt_sharp * cos_phi - trt_sharp + 0.22);
    let trt_lobe = t_trt * (mp_trt * np_trt * f_trt);

    // 4. Dual-scattering multiple-scattering wrap bounded by fiber single-scattering albedo.
    let base_albedo = exp(-sqrt(sigma_a) * 2.4);
    let sin_tl = sqrt(max(1.0 - sin_theta_l * sin_theta_l, 0.0));
    let dual_scatter = base_albedo * (0.25 + 0.75 * sin_tl)
        * max(u_hair.light_color_dual_scatter.w, 0.0)
        * clamp(dual_scatter_weight, 0.0, 1.0)
        * 0.31830989;

    let direct_bsdf = (r_lobe + (tt_lobe + trt_lobe) * clamp(tint, vec3<f32>(0.0), vec3<f32>(1.0)));
    // Energy-conservation upper bound cap across all forward/backward lobes.
    return min(direct_bsdf + dual_scatter * clamp(tint, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(4.0));
}

fn octahedral_decode_wgsl(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        let ox = n.x;
        let oy = n.y;
        n.x = (1.0 - abs(oy)) * sx;
        n.y = (1.0 - abs(ox)) * sy;
    }
    return safe_norm3(n, vec3<f32>(0.0, 1.0, 0.0));
}

fn unpack_vkhr_voxel(packed: u32) -> VkhrVoxelSample {
    let ox = (f32(packed & 0xFFu) / 255.0) * 2.0 - 1.0;
    let oy = (f32((packed >> 8u) & 0xFFu) / 255.0) * 2.0 - 1.0;
    let density = f32((packed >> 16u) & 0xFFu) / 255.0;
    let coherence = f32((packed >> 24u) & 0xFFu) / 255.0;
    return VkhrVoxelSample(octahedral_decode_wgsl(vec2<f32>(ox, oy)), density, coherence);
}

fn intersect_aabb_ray(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, t_max));
    return vec2<f32>(t_enter, t_exit);
}

// vkhr voxel volume raymarch LOD fallback (coarse quantized tangent/density volume).
fn raymarch_vkhr_hair_volume(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32) -> vec4<f32> {
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let bmin = u_hair.voxel_bounds_min_ext.xyz;
    let bmax = u_hair.voxel_bounds_max_maxd.xyz;
    let span_t = intersect_aabb_ray(ro, inv_rd, bmin, bmax, t_limit);
    if (span_t.y <= span_t.x) {
        return vec4<f32>(0.0);
    }

    let dims = max(u_hair.voxel_dims_and_rt.xyz, vec3<u32>(1u));
    let steps: u32 = 16u;
    let march_len = span_t.y - span_t.x;
    let dt = march_len / f32(steps);
    let ext_scale = max(u_hair.voxel_bounds_min_ext.w, 0.1);
    let light_dir = safe_norm3(u_hair.light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let light_rad = u_hair.light_color_dual_scatter.xyz * u_hair.light_dir_intensity.w;
    let box_span = max(bmax - bmin, vec3<f32>(1e-4));

    var transmittance = 1.0;
    var accum_rgb = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        let t = span_t.x + (f32(s) + 0.5) * dt;
        let pos = ro + rd * t;
        let uvw = clamp((pos - bmin) / box_span, vec3<f32>(0.0), vec3<f32>(0.9999));
        let idx3 = vec3<u32>(uvw * vec3<f32>(dims));
        let flat = idx3.x + idx3.y * dims.x + idx3.z * dims.x * dims.y;
        let vox_sample = unpack_vkhr_voxel(b_vkhr_voxels[flat]);
        if (vox_sample.density > 1e-3) {
            let scatter = eval_marschner_r_tt_trt(
                vox_sample.tangent,
                light_dir,
                -rd,
                -1.0,
                vec3<f32>(1.0),
                vox_sample.coherence,
            );
            let step_alpha = 1.0 - exp(-vox_sample.density * ext_scale * dt);
            accum_rgb = accum_rgb + transmittance * step_alpha * scatter * light_rad;
            transmittance = transmittance * (1.0 - step_alpha);
            if (transmittance < 0.02) {
                break;
            }
        }
    }
    return vec4<f32>(accum_rgb, 1.0 - transmittance);
}

// Tapered cylindrical curve ray intersection helper: returns (t_hit, u, hit_flag, 0.0).
fn intersect_cylindrical_hair_segment(
    ro: vec3<f32>,
    rd: vec3<f32>,
    p0: vec3<f32>,
    r0: f32,
    p1: vec3<f32>,
    r1: f32,
    t_max: f32,
) -> vec4<f32> {
    let axis = p1 - p0;
    let seg_len = length(axis);
    if (seg_len < 1e-6) {
        return vec4<f32>(0.0);
    }
    let t_dir = axis / seg_len;
    let oc = ro - p0;
    let rd_dot_t = dot(rd, t_dir);
    let oc_dot_t = dot(oc, t_dir);
    let rd_perp = rd - t_dir * rd_dot_t;
    let oc_perp = oc - t_dir * oc_dot_t;

    let a = dot(rd_perp, rd_perp);
    let b = dot(oc_perp, rd_perp);
    let t_closest = -b / max(a, 1e-6);
    let u_approx = clamp((oc_dot_t + t_closest * rd_dot_t) / seg_len, 0.0, 1.0);
    let r = max(mix(r0, r1, u_approx), 1e-4);

    if (a > 1e-8) {
        let c = dot(oc_perp, oc_perp) - r * r;
        let disc = b * b - a * c;
        if (disc >= 0.0) {
            let t_hit = (-b - sqrt(disc)) / a;
            let u_hit = (oc_dot_t + t_hit * rd_dot_t) / seg_len;
            if (t_hit > 1e-4 && t_hit < t_max && u_hit >= -0.05 && u_hit <= 1.05) {
                return vec4<f32>(t_hit, clamp(u_hit, 0.0, 1.0), 1.0, 0.0);
            }
        }
    }
    return vec4<f32>(0.0);
}

fn extract_byte8(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    let shift = (slot & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

// CWBVH8 cylindrical curve traversal helper.
fn trace_hair_cwbvh8_curves(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32) -> HairCurveRayHit {
    var best = HairCurveRayHit(
        0u,
        t_limit,
        0.0,
        0u,
        vec3<f32>(0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0),
        -1.0,
    );
    let node_count = u_hair.screen_dims_node_count.z;
    let seg_count = u_hair.voxel_dims_and_rt.w;
    if (node_count == 0u || seg_count == 0u) {
        return best;
    }

    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_count) {
            continue;
        }
        let node = b_cwbvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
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
            let cmin = p + qlo * step;
            let cmax = p + qhi * step;
            let hit_box = intersect_aabb_ray(ro, inv_rd, cmin, cmax, best.t);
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
                let prim_count = (meta_b >> 5u) & 0x07u;
                let prim_offset = meta_b & 0x1Fu;
                let base_prim = node.tri_base_idx + prim_offset;
                for (var k: u32 = 0u; k < prim_count; k = k + 1u) {
                    let seg_i = base_prim + k;
                    if (seg_i >= seg_count) {
                        continue;
                    }
                    let seg = b_segments[seg_i];
                    let res = intersect_cylindrical_hair_segment(
                        ro,
                        rd,
                        seg.p0_r0.xyz,
                        seg.p0_r0.w,
                        seg.p1_r1.xyz,
                        seg.p1_r1.w,
                        best.t,
                    );
                    if (res.z > 0.5 && res.x < best.t) {
                        best.hit = 1u;
                        best.t = res.x;
                        best.u = res.y;
                        best.seg_idx = seg_i;
                        best.pos = ro + rd * res.x;
                        best.tangent = seg.tangent_u.xyz;
                        best.tint = seg.tint_melanin.xyz;
                        best.melanin_override = seg.tint_melanin.w;
                    }
                }
            }
        }
    }
    return best;
}

@compute @workgroup_size(8, 8, 1)
fn cs_persona_hair_marschner_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = max(u_hair.screen_dims_node_count.x, 1u);
    let h = max(u_hair.screen_dims_node_count.y, 1u);
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let ndc_x = ((f32(gid.x) + 0.5) / f32(w)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + 0.5) / f32(h)) * 2.0;
    let p_near4 = u_hair.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let p_far4 = u_hair.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let ro = p_near4.xyz / max(abs(p_near4.w), 1e-6) * sign(p_near4.w);
    let p_far = p_far4.xyz / max(abs(p_far4.w), 1e-6) * sign(p_far4.w);
    let rd = safe_norm3(p_far - ro, vec3<f32>(0.0, 0.0, -1.0));

    let cam_dist = length(0.5 * (u_hair.voxel_bounds_min_ext.xyz + u_hair.voxel_bounds_max_maxd.xyz) - u_hair.camera_pos_lod_dist.xyz);
    let use_vkhr_lod = cam_dist > max(u_hair.camera_pos_lod_dist.w, 0.1);

    var out_rgba = vec4<f32>(0.0);
    if (!use_vkhr_lod) {
        let hit = trace_hair_cwbvh8_curves(ro, rd, 50.0);
        if (hit.hit > 0u) {
            let light_dir = safe_norm3(u_hair.light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let light_rad = u_hair.light_color_dual_scatter.xyz * u_hair.light_dir_intensity.w;
            let bsdf = eval_marschner_r_tt_trt(
                hit.tangent,
                light_dir,
                -rd,
                hit.melanin_override,
                hit.tint,
                0.75,
            );
            out_rgba = vec4<f32>(bsdf * light_rad, 1.0);
        } else {
            out_rgba = raymarch_vkhr_hair_volume(ro, rd, 50.0);
        }
    } else {
        out_rgba = raymarch_vkhr_hair_volume(ro, rd, 50.0);
    }

    let pixel_idx = gid.y * w + gid.x;
    b_trace_output[pixel_idx] = out_rgba;
}

struct HairStrandVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_tangent: vec3<f32>,
    @location(2) tint: vec3<f32>,
    @location(3) melanin_override: f32,
};

@vertex
fn vs_persona_hair_strand(@builtin(vertex_index) vid: u32) -> HairStrandVsOut {
    let seg_idx = vid / 6u;
    let tri_corner = vid % 6u;
    var corner_lut = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = corner_lut[tri_corner];

    let seg = b_segments[seg_idx];
    let p0 = seg.p0_r0.xyz;
    let p1 = seg.p1_r1.xyz;
    let r0 = max(seg.p0_r0.w, 1e-4);
    let r1 = max(seg.p1_r1.w, 1e-4);
    let t = safe_norm3(seg.tangent_u.xyz, safe_norm3(p1 - p0, vec3<f32>(0.0, -1.0, 0.0)));
    let view_vec = safe_norm3(u_hair.camera_pos_lod_dist.xyz - 0.5 * (p0 + p1), vec3<f32>(0.0, 0.0, 1.0));
    let side = safe_norm3(cross(t, view_vec), vec3<f32>(1.0, 0.0, 0.0));

    var pos_arr = array<vec3<f32>, 4>(
        p0 - side * r0,
        p0 + side * r0,
        p1 + side * r1,
        p1 - side * r1,
    );
    let world_pos = pos_arr[corner];

    var out: HairStrandVsOut;
    out.clip_pos = u_hair.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_tangent = t;
    out.tint = seg.tint_melanin.xyz;
    out.melanin_override = seg.tint_melanin.w;
    return out;
}

@fragment
fn fs_persona_hair_marschner(in: HairStrandVsOut) -> @location(0) vec4<f32> {
    let view_dir = safe_norm3(u_hair.camera_pos_lod_dist.xyz - in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let light_dir = safe_norm3(u_hair.light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let light_rad = u_hair.light_color_dual_scatter.xyz * u_hair.light_dir_intensity.w;
    let dist = length(u_hair.camera_pos_lod_dist.xyz - in.world_pos);
    let lod_threshold = max(u_hair.camera_pos_lod_dist.w, 0.1);

    if (dist > lod_threshold * 1.35) {
        let vol = raymarch_vkhr_hair_volume(u_hair.camera_pos_lod_dist.xyz, -view_dir, dist + 0.5);
        return vec4<f32>(vol.rgb, max(vol.a, 0.15));
    }

    let bsdf = eval_marschner_r_tt_trt(
        in.world_tangent,
        light_dir,
        view_dir,
        in.melanin_override,
        in.tint,
        0.65,
    );
    return vec4<f32>(bsdf * light_rad, 1.0);
}
"#;

/// Evaluates energy-conserving Marschner `R + TT + TRT` dual-scattering BSDF on CPU
/// mirroring [`PERSONA_HAIR_MARSCHNER_WGSL`], ensuring bounded reflectance and
/// dual-scattering bounce proportional to fiber transmission albedo.
#[must_use]
pub fn evaluate_energy_conserving_marschner_dual_scatter(
    params: &MarschnerHairParams,
    tangent: Vec3,
    light_dir: Vec3,
    view_dir: Vec3,
    dual_scatter_weight: f32,
) -> MarschnerBsdfSample {
    let base = evaluate_marschner_hair_bsdf(params, tangent, light_dir, view_dir);
    let sigma = params.melanin_absorption();
    let t = tangent.normalize_or(Vec3::Y);
    let l = light_dir.normalize_or(Vec3::Y);
    let sin_tl = (1.0 - t.dot(l).clamp(-1.0, 1.0).powi(2)).max(0.0).sqrt();
    let w = dual_scatter_weight.clamp(0.0, 1.0);

    let mut total = [0.0_f32; 3];
    for c in 0..3 {
        let fiber_albedo = (-sigma[c].sqrt() * 2.4).exp();
        let scatter_bounce =
            fiber_albedo * (0.25 + 0.75 * sin_tl) * w * 0.35 * std::f32::consts::FRAC_1_PI;
        total[c] = (base.total[c] + scatter_bounce).clamp(0.0, 4.0);
    }

    MarschnerBsdfSample {
        r_lobe: base.r_lobe,
        tt_lobe: base.tt_lobe,
        trt_lobe: base.trt_lobe,
        total,
    }
}

/// Hardware `wgpu` pipeline bundle executing Foreplay's AAA Hair System:
/// 1. `PERSONA_HAIR_FTL_XPBD_WGSL` (`cs_persona_hair_ftl_xpbd`)
/// 2. `PERSONA_HAIR_MARSCHNER_WGSL` (`cs_persona_hair_marschner_trace`,
///    `vs_persona_hair_strand`, `fs_persona_hair_marschner`)
#[derive(Debug)]
pub struct PersonaHairGpuPipeline {
    pub xpbd_module: wgpu::ShaderModule,
    pub marschner_module: wgpu::ShaderModule,
    pub xpbd_bind_group_layout: wgpu::BindGroupLayout,
    pub marschner_scene_bind_group_layout: wgpu::BindGroupLayout,
    pub marschner_output_bind_group_layout: wgpu::BindGroupLayout,
    pub xpbd_pipeline: wgpu::ComputePipeline,
    pub marschner_trace_pipeline: wgpu::ComputePipeline,
    pub marschner_raster_pipeline: wgpu::RenderPipeline,
}

impl PersonaHairGpuPipeline {
    /// Compiles WGSL modules and builds validated `wgpu` compute and render pipelines.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let xpbd_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_hair_ftl_xpbd_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_FTL_XPBD_WGSL.into()),
        });
        let marschner_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_hair_marschner_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_MARSCHNER_WGSL.into()),
        });

        let xpbd_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("persona_hair_xpbd_bgl"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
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
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let xpbd_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_hair_xpbd_layout"),
            bind_group_layouts: &[Some(&xpbd_bind_group_layout)],
            immediate_size: 0,
        });

        let xpbd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persona_hair_ftl_xpbd_pipeline"),
            layout: Some(&xpbd_layout),
            module: &xpbd_module,
            entry_point: Some("cs_persona_hair_ftl_xpbd"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let marschner_scene_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("persona_hair_marschner_scene_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE
                            | wgpu::ShaderStages::VERTEX
                            | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX,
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
                        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let marschner_output_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("persona_hair_marschner_output_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_hair_marschner_trace_layout"),
            bind_group_layouts: &[
                Some(&marschner_scene_bind_group_layout),
                Some(&marschner_output_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let marschner_trace_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("persona_hair_marschner_trace_pipeline"),
                layout: Some(&trace_layout),
                module: &marschner_module,
                entry_point: Some("cs_persona_hair_marschner_trace"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_hair_marschner_raster_layout"),
            bind_group_layouts: &[Some(&marschner_scene_bind_group_layout)],
            immediate_size: 0,
        });

        let marschner_raster_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("persona_hair_marschner_raster_pipeline"),
                layout: Some(&raster_layout),
                vertex: wgpu::VertexState {
                    module: &marschner_module,
                    entry_point: Some("vs_persona_hair_strand"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &marschner_module,
                    entry_point: Some("fs_persona_hair_marschner"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(target_format.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("persona_hair_gpu wgpu validation error: {err}"));
        }

        Ok(Self {
            xpbd_module,
            marschner_module,
            xpbd_bind_group_layout,
            marschner_scene_bind_group_layout,
            marschner_output_bind_group_layout,
            xpbd_pipeline,
            marschner_trace_pipeline,
            marschner_raster_pipeline,
        })
    }

    /// Packs CPU [`HairStrand`] curves, [`HairCurveXpbdAttrs`] ABI 101 metadata,
    /// and [`HairVolumeVoxelGrid`] pressure gradients into GPU upload buffers.
    #[must_use]
    pub fn pack_xpbd_upload(
        strands: &[HairStrand],
        attrs: &[HairCurveXpbdAttrs],
        voxel_grid: &HairVolumeVoxelGrid,
    ) -> HairXpbdGpuUpload {
        let mut particles = Vec::new();
        let mut strand_meta = Vec::with_capacity(strands.len());
        let mut scalp_rest_positions = Vec::new();

        for (s_idx, strand) in strands.iter().enumerate() {
            let mut pts = Vec::with_capacity(strand.control_points.len() + 1);
            pts.push(strand.root_pos);
            pts.extend_from_slice(&strand.control_points);
            if pts.len() < 2 {
                pts.push(strand.root_pos + strand.root_normal.normalize_or(Vec3::Y) * 0.05);
            }

            let first = particles.len() as u32;
            let count = pts.len() as u32;
            let attr = attrs.get(s_idx).copied().unwrap_or_default();
            strand_meta.push(HairStrandMetaGpu::from_abi_attrs(first, count, &attr));

            for (p_i, &p) in pts.iter().enumerate() {
                let inv_mass = if p_i == 0 { 0.0 } else { 1.0 };
                let (rest_len, rest_dir) = if p_i == 0 {
                    (0.0, strand.root_normal.normalize_or(Vec3::Y))
                } else {
                    let delta = p - pts[p_i - 1];
                    let len = delta.length().max(1e-4);
                    (len, delta / len)
                };
                let u = p_i as f32 / (pts.len() - 1) as f32;
                particles.push(HairParticleGpu {
                    pos_inv_mass: [p.x, p.y, p.z, inv_mass],
                    prev_pos_rest_len: [p.x, p.y, p.z, rest_len],
                    rest_dir_u: [rest_dir.x, rest_dir.y, rest_dir.z, u],
                });
                scalp_rest_positions.push([p.x, p.y, p.z, 1.0]);
            }
        }

        let mut voxel_pressure: Vec<HairVoxelPressureGpu> = voxel_grid
            .pressure_gradient
            .iter()
            .zip(voxel_grid.pressure.iter())
            .map(|(&g, &p)| HairVoxelPressureGpu {
                grad_and_pressure: [g.x, g.y, g.z, p],
            })
            .collect();
        if voxel_pressure.is_empty() {
            voxel_pressure.push(HairVoxelPressureGpu::default());
        }
        if particles.is_empty() {
            particles.push(HairParticleGpu::default());
            scalp_rest_positions.push([0.0; 4]);
        }
        if strand_meta.is_empty() {
            strand_meta.push(HairStrandMetaGpu::default());
        }

        HairXpbdGpuUpload {
            particles,
            strand_meta,
            voxel_pressure,
            scalp_rest_positions,
            strand_count: strands.len() as u32,
        }
    }

    /// Builds a leaf-ordered `CWBVH8` acceleration structure over cylindrical hair segments.
    #[must_use]
    pub fn build_cwbvh8_curve_buffer(strands: &[HairStrand]) -> HairCurveCwbvh8Upload {
        let mut raw_segments = Vec::new();
        let mut proxy_tris = Vec::new();

        for strand in strands {
            let mut pts = Vec::with_capacity(strand.control_points.len() + 1);
            pts.push(strand.root_pos);
            pts.extend_from_slice(&strand.control_points);
            if pts.len() < 2 {
                continue;
            }
            let seg_count = pts.len() - 1;
            for s in 0..seg_count {
                let p0 = pts[s];
                let p1 = pts[s + 1];
                let r0 = strand.widths.get(s).copied().unwrap_or(0.002).max(5e-4);
                let r1 = strand.widths.get(s + 1).copied().unwrap_or(r0).max(5e-4);
                let tangent = (p1 - p0).normalize_or(strand.root_normal.normalize_or(Vec3::Y));
                let u = (s as f32 + 0.5) / seg_count as f32;
                let seg_idx = raw_segments.len();

                raw_segments.push(HairCurveSegGpu {
                    p0_r0: [p0.x, p0.y, p0.z, r0],
                    p1_r1: [p1.x, p1.y, p1.z, r1],
                    tangent_u: [tangent.x, tangent.y, tangent.z, u],
                    tint_melanin: [strand.tint.x, strand.tint.y, strand.tint.z, -1.0],
                });

                let pad = r0.max(r1).max(1e-3);
                let bmin = p0.min(p1) - Vec3::splat(pad);
                let bmax = p0.max(p1) + Vec3::splat(pad);
                let bmid = (bmin + bmax) * 0.5;
                proxy_tris.push(GpuPathTriangle {
                    p0: [bmin.x, bmin.y, bmin.z, 1.0],
                    p1: [bmax.x, bmax.y, bmax.z, 1.0],
                    p2: [bmid.x, bmax.y, bmin.z, 1.0],
                    material_params: [seg_idx as f32, 0.0, 1.55, 0.0],
                    ..GpuPathTriangle::default()
                });
            }
        }

        if raw_segments.is_empty() {
            return HairCurveCwbvh8Upload::default();
        }

        let cwbvh = Cwbvh8::build(&proxy_tris);
        let reordered_segments: Vec<HairCurveSegGpu> = cwbvh
            .tris
            .iter()
            .filter_map(|t| {
                let idx = t.material_params[0].round().max(0.0) as usize;
                raw_segments.get(idx).copied()
            })
            .collect();

        HairCurveCwbvh8Upload {
            segments: reordered_segments,
            nodes: cwbvh.nodes,
        }
    }

    /// Executes one GPU Follow-the-Leader XPBD compute pass and reads back updated particles.
    pub fn dispatch_ftl_xpbd_step(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &HairXpbdSimUniformsGpu,
        upload: &mut HairXpbdGpuUpload,
    ) -> Result<(), String> {
        let mut sim_uniforms = *uniforms;
        sim_uniforms.voxel_dims_and_counts[3] = upload.strand_count;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_xpbd_uniforms"),
            contents: bytemuck::bytes_of(&sim_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let particle_bytes = bytemuck::cast_slice(&upload.particles);
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_xpbd_particles"),
            contents: particle_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_xpbd_meta"),
            contents: bytemuck::cast_slice(&upload.strand_meta),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vox_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_xpbd_voxels"),
            contents: bytemuck::cast_slice(&upload.voxel_pressure),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scalp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_xpbd_scalp_rest"),
            contents: bytemuck::cast_slice(&upload.scalp_rest_positions),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_hair_xpbd_readback"),
            size: particle_bytes.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_hair_xpbd_bg"),
            layout: &self.xpbd_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: vox_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scalp_buf.as_entire_binding(),
                },
            ],
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_hair_xpbd_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("persona_hair_xpbd_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.xpbd_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let groups = upload.strand_count.max(1).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&p_buf, 0, &readback_buf, 0, particle_bytes.len() as u64);
        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!(
                "persona_hair_xpbd dispatch validation error: {err}"
            ));
        }

        let raw_bytes = readback_mapped_buffer(device, &readback_buf, "persona_hair_xpbd")?;
        let particles_out: &[HairParticleGpu] = bytemuck::cast_slice(&raw_bytes);
        upload.particles.copy_from_slice(particles_out);
        Ok(())
    }

    /// Dispatches the `CWBVH8` + `vkhr` LOD + Marschner `R + TT + TRT` compute raytrace pass.
    pub fn dispatch_marschner_trace(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &MarschnerHairUniformsGpu,
        curves: &HairCurveCwbvh8Upload,
        voxel_grid: &HairVolumeVoxelGrid,
        width: u32,
        height: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let w = width.max(1);
        let h = height.max(1);
        let mut trace_uniforms = *uniforms;
        trace_uniforms.voxel_dims_and_rt = [
            voxel_grid.dims[0],
            voxel_grid.dims[1],
            voxel_grid.dims[2],
            curves.segments.len() as u32,
        ];
        trace_uniforms.screen_dims_node_count = [w, h, curves.nodes.len() as u32, 0];

        let fallback_seg = [HairCurveSegGpu::default()];
        let seg_slice: &[HairCurveSegGpu] = if curves.segments.is_empty() {
            &fallback_seg
        } else {
            &curves.segments
        };
        let fallback_node = [Cwbvh8Node::default()];
        let node_slice: &[Cwbvh8Node] = if curves.nodes.is_empty() {
            &fallback_node
        } else {
            &curves.nodes
        };
        let fallback_vkhr = [0u32];
        let vkhr_slice: &[u32] = if voxel_grid.vkhr_quantized.is_empty() {
            &fallback_vkhr
        } else {
            &voxel_grid.vkhr_quantized
        };

        let pixel_count = (w as usize) * (h as usize);
        let output_byte_len = (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_marschner_uniforms"),
            contents: bytemuck::bytes_of(&trace_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let seg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_marschner_segments"),
            contents: bytemuck::cast_slice(seg_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bvh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_marschner_cwbvh8"),
            contents: bytemuck::cast_slice(node_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vkhr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_marschner_vkhr"),
            contents: bytemuck::cast_slice(vkhr_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_hair_marschner_output"),
            size: output_byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_hair_marschner_readback"),
            size: output_byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_hair_marschner_scene_bg"),
            layout: &self.marschner_scene_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: seg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: vkhr_buf.as_entire_binding(),
                },
            ],
        });
        let output_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_hair_marschner_output_bg"),
            layout: &self.marschner_output_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out_buf.as_entire_binding(),
            }],
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_hair_marschner_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("persona_hair_marschner_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.marschner_trace_pipeline);
            pass.set_bind_group(0, &scene_bg, &[]);
            pass.set_bind_group(1, &output_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, output_byte_len);
        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("persona_hair_marschner dispatch error: {err}"));
        }

        let raw_bytes = readback_mapped_buffer(device, &readback_buf, "persona_hair_marschner")?;
        Ok(bytemuck::cast_slice(&raw_bytes).to_vec())
    }
}

/// True `HeroLod0` 3D Catmull-Rom cylindrical hair-strand shader with:
/// - Billboarded view-aligned micro-ribbon expansion (`0.2–0.4 mm` physical radius)
/// - Analytical cylindrical cross-section normal (`n_cyl = normalize(normal_to_cam * sqrt(1 - u^2) + side * u)`)
/// - `HairVolumeVoxelGrid` 3D density texture raymarch + baked self-shadow optical depth
/// - Energy-conserving Marschner `R + TT + TRT` dual-scattering with per-`strand_id` variation
/// - Screen-space derivative (`fwidth`) & sub-pixel `pixel_width_coverage` anti-aliased thinning
pub const PERSONA_HAIR_STRAND_3D_WGSL: &str = r#"
struct HeroStrandUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_shadow_sigma: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_dual_scatter: vec4<f32>,
    ambient_color_root_ao: vec4<f32>,
    marschner_a: vec4<f32>,
    marschner_b: vec4<f32>,
    voxel_bounds_min_bias: vec4<f32>,
    voxel_bounds_max_steps: vec4<f32>,
    viewport_and_aa: vec4<f32>,
    strand_radius_and_flags: vec4<f32>,
    shadow_energy: vec4<f32>,
};

struct HeroStrandSegment {
    p0_w0: vec4<f32>,
    p1_w1: vec4<f32>,
    t0_u0: vec4<f32>,
    t1_u1: vec4<f32>,
    tint_strand_id: vec4<f32>,
    tint_end: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_hero: HeroStrandUniforms;
@group(0) @binding(1) var<storage, read> b_hero_segments: array<HeroStrandSegment>;
@group(0) @binding(2) var t_hair_density_3d: texture_3d<f32>;
@group(0) @binding(3) var s_hair_density_3d: sampler;

struct HeroStrandVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_tangent: vec3<f32>,
    @location(2) ribbon_side: vec3<f32>,
    @location(3) tint: vec3<f32>,
    @location(4) cross_u: f32,
    @location(5) root_tip_u: f32,
    @location(6) pixel_width_coverage: f32,
    @location(7) @interpolate(flat) strand_id: f32,
};

fn safe_norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn hash_u32_unit(id_in: u32, salt: u32) -> f32 {
    var x = id_in ^ salt;
    x = (x ^ (x >> 16u)) * 0x7FEB352Du;
    x = (x ^ (x >> 15u)) * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return f32(x & 0x00FFFFFFu) / 16777216.0;
}

fn hair_gaussian(variance_b: f32, x: f32) -> f32 {
    let b = max(variance_b, 0.01);
    return exp(-0.5 * (x * x) / (b * b)) / (2.50662827 * b);
}

fn schlick_fresnel(cos_x: f32, eta: f32) -> f32 {
    let f0_root = (1.0 - eta) / (1.0 + eta);
    let f0 = f0_root * f0_root;
    let c = pow(1.0 - clamp(cos_x, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * c;
}

fn melanin_absorption_sigma(melanin: f32, redness: f32) -> vec3<f32> {
    let m = clamp(melanin, 0.0, 0.9999);
    let r = clamp(redness, 0.0, 1.0);
    let density = -log(1.0 - m);
    let eumelanin = density * (1.0 - r);
    let pheomelanin = density * r;
    return vec3<f32>(
        eumelanin * 0.506 + pheomelanin * 0.343,
        eumelanin * 0.841 + pheomelanin * 0.733,
        eumelanin * 1.653 + pheomelanin * 1.924,
    );
}

fn intersect_voxel_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let safe_rd = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let inv_rd = 1.0 / safe_rd;
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let t_exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(t_enter, t_exit);
}

// Raymarches the uploaded HairVolumeVoxelGrid 3D density texture toward the key light
// for deep inner-scalp and under-layer Beer-Lambert self-shadowing.
fn sample_hair_self_shadow(world_pos: vec3<f32>, light_dir: vec3<f32>) -> vec2<f32> {
    let bmin = u_hero.voxel_bounds_min_bias.xyz;
    let bmax = u_hero.voxel_bounds_max_steps.xyz;
    let span = max(bmax - bmin, vec3<f32>(1e-4));
    let sigma = max(u_hero.camera_pos_shadow_sigma.w, 0.0);
    let bias = max(u_hero.voxel_bounds_min_bias.w, 0.0);
    let shadow_mode = u_hero.strand_radius_and_flags.w;

    let local_uvw = clamp((world_pos - bmin) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let local_tex = textureSampleLevel(t_hair_density_3d, s_hair_density_3d, local_uvw, 0.0);
    let baked_depth = max(local_tex.g, 0.0);
    let local_occ = clamp(local_tex.b, 0.0, 1.0);

    if (shadow_mode > 0.5 && shadow_mode < 1.5) {
        return vec2<f32>(exp(-sigma * baked_depth), local_occ);
    }

    let ro = world_pos + light_dir * bias;
    let hit = intersect_voxel_aabb(ro, light_dir, bmin, bmax);
    var ray_depth = 0.0;
    if (hit.y > hit.x) {
        let steps = clamp(u32(round(u_hero.voxel_bounds_max_steps.w)), 4u, 32u);
        let dt = (hit.y - hit.x) / f32(steps);
        for (var s: u32 = 0u; s < steps; s = s + 1u) {
            let t = hit.x + (f32(s) + 0.5) * dt;
            let p = ro + light_dir * t;
            let uvw = clamp((p - bmin) / span, vec3<f32>(0.0), vec3<f32>(1.0));
            let rho = max(textureSampleLevel(t_hair_density_3d, s_hair_density_3d, uvw, 0.0).r, 0.0);
            ray_depth = ray_depth + rho * dt;
        }
    }

    let t_ray = exp(-sigma * ray_depth);
    let t_baked = exp(-sigma * baked_depth);
    let transmittance = select(t_ray, 0.5 * (t_ray + t_baked), shadow_mode >= 1.5);
    return vec2<f32>(transmittance, local_occ);
}

@vertex
fn vs_persona_hair_strand_3d(@builtin(vertex_index) vid: u32) -> HeroStrandVsOut {
    let seg_idx = vid / 6u;
    var corner_lut = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = corner_lut[vid % 6u];
    let is_end = (corner == 2u || corner == 3u);
    let side_sign = select(-1.0, 1.0, corner == 1u || corner == 2u);

    let seg = b_hero_segments[seg_idx];
    let p0 = seg.p0_w0.xyz;
    let p1 = seg.p1_w1.xyz;
    let seg_dir = safe_norm3(p1 - p0, vec3<f32>(0.0, -1.0, 0.0));

    let p = select(p0, p1, is_end);
    let t = safe_norm3(select(seg.t0_u0.xyz, seg.t1_u1.xyz, is_end), seg_dir);
    let root_tip_u = clamp(select(seg.t0_u0.w, seg.t1_u1.w, is_end), 0.0, 1.0);

    // Physical hero cylindrical hair radius (default 0.2 - 0.4 mm).
    let r_min = max(u_hero.strand_radius_and_flags.x, 1e-5);
    let r_max = max(u_hero.strand_radius_and_flags.y, r_min);
    let phys_radius = clamp(select(seg.p0_w0.w, seg.p1_w1.w, is_end), r_min, r_max);

    let to_cam = safe_norm3(u_hero.camera_pos_shadow_sigma.xyz - p, vec3<f32>(0.0, 0.0, 1.0));
    let side = safe_norm3(cross(t, to_cam), vec3<f32>(1.0, 0.0, 0.0));

    // Sub-pixel anti-aliased micro-ribbon expansion preserving energy via pixel_width_coverage.
    let center_clip = u_hero.view_proj * vec4<f32>(p, 1.0);
    let w_pos = max(center_clip.w, 1e-4);
    let viewport_h = max(u_hero.viewport_and_aa.y, 1.0);
    let proj_y_scale = max(u_hero.viewport_and_aa.z, 0.1);
    let world_px_size = (2.0 * w_pos) / (proj_y_scale * viewport_h);
    let min_px_width = max(u_hero.viewport_and_aa.w, 1.0);
    let min_aa_radius = 0.5 * world_px_size * min_px_width;

    // Gentle tip taper prevents blunt cylindrical ends at macro close-up distance.
    let tip_taper = 1.0 - 0.35 * smoothstep(0.75, 1.0, root_tip_u);
    let tapered_phys_radius = phys_radius * tip_taper;
    let render_radius = max(tapered_phys_radius, min_aa_radius);
    let pixel_width_coverage = clamp(tapered_phys_radius / max(render_radius, 1e-6), 0.06, 1.0);

    let world_pos = p + side * (side_sign * render_radius);

    var out: HeroStrandVsOut;
    out.clip_pos = u_hero.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_tangent = t;
    out.ribbon_side = side;
    out.tint = select(seg.tint_strand_id.xyz, seg.tint_end.xyz, is_end);
    out.cross_u = side_sign;
    out.root_tip_u = root_tip_u;
    out.pixel_width_coverage = pixel_width_coverage;
    out.strand_id = seg.tint_strand_id.w;
    return out;
}

@fragment
fn fs_persona_hair_strand_3d_depth(in: HeroStrandVsOut) {
    let du_px = max(fwidth(in.cross_u), 1e-4);
    let edge_aa = 1.0 - smoothstep(1.0 - du_px, 1.0, abs(in.cross_u));
    let coverage = in.pixel_width_coverage * edge_aa;
    let alpha_cutoff = clamp(u_hero.strand_radius_and_flags.z, 0.05, 0.99);
    if (coverage < alpha_cutoff) {
        discard;
    }
}

@fragment
fn fs_persona_hair_strand_3d(in: HeroStrandVsOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivative in uniform control flow before any branching.
    let du_px = max(fwidth(in.cross_u), 1e-4);

    let t = safe_norm3(in.world_tangent, vec3<f32>(0.0, -1.0, 0.0));
    let view_dir = safe_norm3(u_hero.camera_pos_shadow_sigma.xyz - in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let side = safe_norm3(in.ribbon_side - t * dot(in.ribbon_side, t), vec3<f32>(1.0, 0.0, 0.0));
    let normal_to_cam = safe_norm3(cross(side, t), view_dir);

    // Analytical cylindrical normal across the micro-ribbon width with smoothstep shaping.
    let u_raw = clamp(in.cross_u, -1.0, 1.0);
    let u_smooth = sign(u_raw) * smoothstep(0.0, 1.0, abs(u_raw));
    let u_cyl = clamp(mix(u_raw, u_smooth, 0.25), -0.995, 0.995);
    let z_cyl = sqrt(max(1.0 - u_cyl * u_cyl, 0.0));
    let n_cyl = safe_norm3(normal_to_cam * z_cyl + side * u_cyl, normal_to_cam);

    // Anti-aliased sub-pixel thinning coverage (smooth edges, zero dashed aliasing).
    let edge_aa = 1.0 - smoothstep(max(0.72, 1.0 - du_px), 1.0, abs(u_raw));
    let tip_soft = 1.0 - 0.35 * smoothstep(0.88, 1.0, in.root_tip_u);
    let final_alpha = clamp(in.pixel_width_coverage * edge_aa * tip_soft, 0.0, 1.0);

    // Deterministic per-strand optical jitter breaks up uniform synthetic highlights.
    let sid_u = u32(max(in.strand_id, 0.0));
    let j_mel = (hash_u32_unit(sid_u, 0x1357u) - 0.5) * 0.10;
    let j_tilt = (hash_u32_unit(sid_u, 0x2468u) - 0.5) * 0.014;
    let j_rough = (hash_u32_unit(sid_u, 0x9ABCu) - 0.5) * 0.03;

    let melanin = clamp(u_hero.marschner_a.x + j_mel, 0.01, 0.99);
    let redness = clamp(u_hero.marschner_a.y, 0.0, 1.0);
    let beta_l = clamp(u_hero.marschner_a.z + j_rough, 0.03, 1.0);
    let beta_n = clamp(u_hero.marschner_a.w, 0.03, 1.0);
    let alpha = clamp(u_hero.marschner_b.x + j_tilt, -0.35, 0.35);
    let eta = clamp(u_hero.marschner_b.y, 1.05, 2.5);
    let backlit = max(u_hero.marschner_b.z, 0.0);
    let spec_scale = max(u_hero.marschner_b.w, 0.0);

    let light_dir = safe_norm3(u_hero.light_dir_intensity.xyz, vec3<f32>(0.35, 0.78, 0.52));
    let light_rad = max(u_hero.light_color_dual_scatter.xyz, vec3<f32>(0.0))
        * max(u_hero.light_dir_intensity.w, 0.0);
    let tint = clamp(in.tint, vec3<f32>(0.02), vec3<f32>(1.0));

    // HairVolumeVoxelGrid deep self-shadowing (live 3D density raymarch + occupancy cavity).
    let shadow_sample = sample_hair_self_shadow(in.world_pos, light_dir);
    let shadow_strength = clamp(u_hero.shadow_energy.x, 0.0, 1.0);
    let transmittance = clamp(mix(1.0, shadow_sample.x, shadow_strength), 0.0, 1.0);
    let local_occ = shadow_sample.y;

    // Cylindrical illumination modulation from analytical cross-section normal `n_cyl`.
    let n_dot_l = max(dot(n_cyl, light_dir), 0.0);
    let cyl_wrap = clamp(dot(n_cyl, light_dir) * 0.65 + 0.35, 0.05, 1.0);

    let v_dot_l = clamp(dot(view_dir, light_dir), -1.0, 1.0);
    let sin_theta_l = clamp(dot(light_dir, t), -1.0, 1.0);
    let sin_theta_v = clamp(dot(view_dir, t), -1.0, 1.0);
    let theta_l = asin(sin_theta_l);
    let theta_v = asin(sin_theta_v);
    let theta_h = 0.5 * (theta_l + theta_v);
    let theta_d = 0.5 * abs(theta_v - theta_l);
    let cos_theta_d = max(cos(theta_d), 0.05);

    let lp = light_dir - t * sin_theta_l;
    let vp = view_dir - t * sin_theta_v;
    let hp = safe_norm3(lp + vp, normal_to_cam);
    let norm_prod = sqrt(max(dot(lp, lp) * dot(vp, vp), 0.0));
    var cos_phi = 1.0;
    if (norm_prod > 1e-6) {
        cos_phi = clamp(dot(lp, vp) / norm_prod, -1.0, 1.0);
    }
    let cos_half_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
    let n_prime = sqrt(max(eta * eta - 1.0 + cos_theta_d * cos_theta_d, 0.01)) / cos_theta_d;
    let sigma_a = melanin_absorption_sigma(melanin, redness);

    // 1. Primary cuticle reflection R (-2 * alpha), modulated by analytical cylindrical normal.
    let b_r = max(beta_l * beta_l, 1e-4);
    let mp_r = hair_gaussian(b_r, sin(theta_h + 2.0 * alpha));
    let np_r = 0.25 * cos_half_phi * (0.35 + 0.65 * max(dot(n_cyl, hp), 0.0));
    let f_r = schlick_fresnel(sqrt(max(0.5 + 0.5 * v_dot_l, 0.0)), eta);
    let r_lobe = vec3<f32>(mp_r * np_r * f_r * spec_scale * (0.25 + 0.75 * cyl_wrap));

    // 2. Forward transmission TT (+alpha) with Fresnel energy complement (1 - F)^2.
    let b_tt = max(beta_l * beta_l * 0.5, 1e-4);
    let mp_tt = hair_gaussian(b_tt, sin(theta_h - alpha));
    let a_inv = 1.0 / max(n_prime, 1.0);
    let h_tt = clamp(cos_half_phi * (1.0 + a_inv * (0.6 - 0.8 * cos_phi)), -0.99, 0.99);
    let f_tt_i = schlick_fresnel(cos_theta_d * sqrt(max(1.0 - h_tt * h_tt, 0.0)), eta);
    let f_tt = (1.0 - f_tt_i) * (1.0 - f_tt_i);
    let path_tt = sqrt(max(1.0 - (h_tt * a_inv) * (h_tt * a_inv), 0.01)) / cos_theta_d;
    let t_tt = exp(-2.0 * sigma_a * path_tt);
    let phi_tt_sharp = clamp(3.65 / (beta_n * 3.3), 1.2, 6.0);
    let np_tt = exp(-phi_tt_sharp * cos_phi - (phi_tt_sharp + 0.33));
    let tt_lobe = t_tt * (mp_tt * np_tt * f_tt * backlit);

    // 3. Secondary colored reflection TRT (+3 * alpha) with Fresnel split (1 - F)^2 * F.
    let b_trt = max(beta_l * beta_l * 2.0, 1e-4);
    let mp_trt = hair_gaussian(b_trt, sin(theta_h - 3.0 * alpha));
    let f_trt_i = schlick_fresnel(cos_theta_d * 0.5, eta);
    let f_trt = (1.0 - f_trt_i) * (1.0 - f_trt_i) * f_trt_i;
    let path_trt = 2.0 / cos_theta_d;
    let t_trt = exp(-2.0 * sigma_a * path_trt);
    let trt_sharp = clamp(4.0 / beta_n, 4.0, 20.0);
    let np_trt = exp(trt_sharp * cos_phi - trt_sharp + 0.22);
    let trt_lobe = t_trt * (mp_trt * np_trt * f_trt * cyl_wrap);

    // 4. Energy-conserving dual-scattering multiple-scattering wrap (saturated deep bounce).
    let base_albedo = exp(-sqrt(sigma_a) * 2.4) * tint;
    let multi_bounce_tint = mix(base_albedo * base_albedo, base_albedo, transmittance);
    let sin_tl = sqrt(max(1.0 - sin_theta_l * sin_theta_l, 0.0));
    let dual_scatter_w = max(u_hero.light_color_dual_scatter.w, 0.0);
    let direct_diffuse = base_albedo * (0.15 * n_dot_l + 0.35 * sin_tl * cyl_wrap) * 0.31830989;
    let dual_scatter = multi_bounce_tint
        * (0.20 + 0.80 * sin_tl)
        * dual_scatter_w
        * mix(0.22, 1.0, transmittance)
        * 0.31830989;

    // Inner-scalp root occlusion and voxel cavity ambient darkening.
    let root_ao_strength = clamp(u_hero.ambient_color_root_ao.w, 0.0, 1.0);
    let root_ao = mix(1.0 - root_ao_strength * 0.58, 1.0, smoothstep(0.0, 0.32, in.root_tip_u));
    let cavity_ao = mix(1.0, 1.0 - 0.55 * local_occ, root_ao_strength * (1.0 - 0.5 * in.root_tip_u));
    let ao = clamp(root_ao * cavity_ao, 0.15, 1.0);

    let single_scatter = min(r_lobe + (tt_lobe + trt_lobe) * tint + direct_diffuse, vec3<f32>(4.0));
    let direct_lit = single_scatter * light_rad * transmittance;
    let ms_lit = dual_scatter * light_rad;
    // Round-17 H06: blocked direct light is re-emitted as diffuse multiple
    // scattering instead of being lost (energy-conserving self-shadow).
    // Round-19: `shadow_energy.z` is the chroma-retention of the fill albedo
    // (1 = full base_albedo, 0 = achromatic luminance). This is the
    // source-tint-aware normalisation knob for style-general H06.
    let fill_luma = dot(base_albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let fill_albedo = mix(vec3<f32>(fill_luma), base_albedo,
        clamp(u_hero.shadow_energy.z, 0.0, 1.0));
    let shadow_fill = fill_albedo * (0.20 + 0.80 * sin_tl)
        * (1.0 - transmittance) * max(u_hero.shadow_energy.y, 0.0) * light_rad * 0.31830989;
    let ambient = base_albedo * max(u_hero.ambient_color_root_ao.xyz, vec3<f32>(0.0)) * ao;

    let final_rgb = min((direct_lit + ms_lit + shadow_fill) * mix(0.65, 1.0, ao) + ambient, vec3<f32>(8.0));
    return vec4<f32>(final_rgb, final_alpha);
}
"#;

/// Dedicated `HeroLod0` 3D hair-strand render pass uploading Catmull-Rom subdivided
/// [`HairStrand`] micro-ribbon segments and a [`HairVolumeVoxelGrid`] `Rgba16Float` 3D
/// density/self-shadow texture into any `Rgba16Float` + `Depth32Float` render target.
#[derive(Debug)]
pub struct PersonaHeroStrandPass {
    pub module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub depth_pipeline: wgpu::RenderPipeline,
    pub shade_pipeline: wgpu::RenderPipeline,
    pub density_sampler: wgpu::Sampler,
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub sample_count: u32,
    uniform_buffer: wgpu::Buffer,
    segment_buffer: wgpu::Buffer,
    segment_capacity: usize,
    segment_count: u32,
    density_texture: wgpu::Texture,
    density_view: wgpu::TextureView,
    density_dims: [u32; 3],
    bind_group: wgpu::BindGroup,
    /// Segments past the first storage binding: devices cap one storage
    /// binding (128 MiB on many drivers), and a 68k-strand hero groom is
    /// ~585 MB, so the rest goes in extra buffers drawn after the first.
    overflow_chunks: Vec<HeroStrandSegmentChunk>,
    cached_uniforms: HeroStrandUniformsGpu,
}

#[derive(Debug)]
struct HeroStrandSegmentChunk {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    segment_count: u32,
}

/// Most hero segments one storage binding / buffer may hold on `device`.
fn max_segments_per_binding(device: &wgpu::Device) -> usize {
    let limits = device.limits();
    let bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
    (bytes as usize / std::mem::size_of::<HeroStrandSegmentGpu>()).max(1)
}

impl PersonaHeroStrandPass {
    /// Creates a single-sample `PersonaHeroStrandPass` targeting `color_format` + `depth_format`
    /// (typically `wgpu::TextureFormat::Rgba16Float` and `wgpu::TextureFormat::Depth32Float`).
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        Self::new_with_sample_count(device, color_format, depth_format, 1)
    }

    /// Creates a `PersonaHeroStrandPass` supporting MSAA hardware `alpha_to_coverage_enabled`
    /// when `sample_count > 1` (e.g. `4`).
    pub fn new_with_sample_count(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Result<Self, String> {
        let samples = sample_count.max(1);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_hair_strand_3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_STRAND_3D_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_hero_strand_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_hero_strand_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let multisample = wgpu::MultisampleState {
            count: samples,
            mask: !0,
            alpha_to_coverage_enabled: samples > 1,
        };

        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_hero_strand_depth_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_persona_hair_strand_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_persona_hair_strand_3d_depth"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let shade_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_hero_strand_shade_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_persona_hair_strand_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_persona_hair_strand_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: if samples > 1 {
                        None
                    } else {
                        Some(wgpu::BlendState::ALPHA_BLENDING)
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let density_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_hero_strand_density_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let cached_uniforms = HeroStrandUniformsGpu::default();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hero_strand_uniforms"),
            contents: bytemuck::bytes_of(&cached_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let init_seg = [HeroStrandSegmentGpu::default()];
        let segment_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hero_strand_segments"),
            contents: bytemuck::cast_slice(&init_seg),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let (density_texture, density_view) = create_density_texture_3d(device, [1, 1, 1]);
        let bind_group = create_hero_strand_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &segment_buffer,
            &density_view,
            &density_sampler,
        );

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("PersonaHeroStrandPass validation error: {err}"));
        }

        Ok(Self {
            module,
            bind_group_layout,
            depth_pipeline,
            shade_pipeline,
            density_sampler,
            color_format,
            depth_format,
            sample_count: samples,
            uniform_buffer,
            segment_buffer,
            segment_capacity: 1,
            segment_count: 0,
            density_texture,
            density_view,
            density_dims: [1, 1, 1],
            bind_group,
            overflow_chunks: Vec::new(),
            cached_uniforms,
        })
    }

    /// Subdivides `strands` using centripetal Catmull-Rom interpolation and packs
    /// smooth vertex-tangent cylindrical micro-ribbon segments ready for GPU upload.
    #[must_use]
    pub fn pack_strand_segments(
        strands: &[HairStrand],
        subdivisions_per_segment: usize,
        min_radius_m: f32,
        max_radius_m: f32,
    ) -> Vec<HeroStrandSegmentGpu> {
        Self::pack_strand_segments_with_vertex_tints(
            strands,
            None,
            subdivisions_per_segment,
            min_radius_m,
            max_radius_m,
        )
    }

    /// As [`Self::pack_strand_segments`], optionally carrying per-point linear RGB
    /// tints (root first, then `control_points`). `vertex_tints[i].len()` must be
    /// `1 + strands[i].control_points.len()`; missing or mismatched entries fall
    /// back to the strand-wide `tint`. Tints are linearly resampled over the
    /// Catmull-Rom subdivision, so `p0`/`p1` get the interpolated source colour.
    #[must_use]
    pub fn pack_strand_segments_with_vertex_tints(
        strands: &[HairStrand],
        vertex_tints: Option<&[Vec<Vec3>]>,
        subdivisions_per_segment: usize,
        min_radius_m: f32,
        max_radius_m: f32,
    ) -> Vec<HeroStrandSegmentGpu> {
        let r_min = min_radius_m.max(1e-5);
        let r_max = max_radius_m.max(r_min);
        let mut segments = Vec::new();

        for (strand_idx, raw_strand) in strands.iter().enumerate() {
            let strand = raw_strand.subdivide_catmull_rom(subdivisions_per_segment);
            let mut pts = Vec::with_capacity(strand.control_points.len() + 1);
            pts.push(strand.root_pos);
            pts.extend_from_slice(&strand.control_points);
            if pts.len() < 2 {
                continue;
            }

            let n = pts.len();
            let seg_count = n - 1;
            let fallback_t = (-strand.root_normal).normalize_or(Vec3::NEG_Y);

            // Central-difference tangents keep specular Marschner bands seamless across segments.
            let mut tangents = Vec::with_capacity(n);
            for i in 0..n {
                let raw_t = if i == 0 {
                    pts[1] - pts[0]
                } else if i + 1 == n {
                    pts[n - 1] - pts[n - 2]
                } else {
                    pts[i + 1] - pts[i - 1]
                };
                tangents.push(raw_t.normalize_or(fallback_t));
            }

            let strand_id = strand_idx as f32;
            let strand_tint = strand.tint;
            let source_tints = vertex_tints
                .and_then(|all| all.get(strand_idx))
                .filter(|tints| tints.len() == raw_strand.control_points.len() + 1);
            // Output point j corresponds to source parameter j / subdivisions over
            // the un-subdivided polyline: linear interpolation between source points.
            let tint_at = |point: usize| -> Vec3 {
                let Some(source) = source_tints else {
                    return strand_tint;
                };
                let step = subdivisions_per_segment.max(1) as f32;
                let t = point as f32 / step;
                let i0 = (t.floor() as usize).min(source.len() - 1);
                let frac = (t - i0 as f32).clamp(0.0, 1.0);
                let i1 = (i0 + 1).min(source.len() - 1);
                source[i0].lerp(source[i1], frac)
            };

            for s in 0..seg_count {
                let p0 = pts[s];
                let p1 = pts[s + 1];
                if (p1 - p0).length_squared() <= 1e-12 {
                    continue;
                }
                let default_r = 0.5 * (r_min + r_max);
                let w0 = strand
                    .widths
                    .get(s)
                    .copied()
                    .unwrap_or(default_r)
                    .clamp(r_min, r_max);
                let w1 = strand
                    .widths
                    .get(s + 1)
                    .copied()
                    .unwrap_or(w0)
                    .clamp(r_min, r_max);
                let u0 = s as f32 / seg_count as f32;
                let u1 = (s + 1) as f32 / seg_count as f32;
                let t0 = tangents[s];
                let t1 = tangents[s + 1];
                let tint0 = tint_at(s);
                let tint1 = tint_at(s + 1);

                segments.push(HeroStrandSegmentGpu {
                    p0_w0: [p0.x, p0.y, p0.z, w0],
                    p1_w1: [p1.x, p1.y, p1.z, w1],
                    t0_u0: [t0.x, t0.y, t0.z, u0],
                    t1_u1: [t1.x, t1.y, t1.z, u1],
                    tint_strand_id: [tint0.x, tint0.y, tint0.z, strand_id],
                    tint_end: [tint1.x, tint1.y, tint1.z, 0.0],
                });
            }
        }

        segments
    }

    /// Uploads Catmull-Rom subdivided `strands` clamped to physical hero radii (`0.2–0.4 mm`).
    pub fn upload_strands(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        strands: &[HairStrand],
        subdivisions_per_segment: usize,
    ) {
        self.upload_strands_with_radii(
            device,
            queue,
            strands,
            subdivisions_per_segment,
            HeroStrandUniformsGpu::DEFAULT_MIN_RADIUS_M,
            HeroStrandUniformsGpu::DEFAULT_MAX_RADIUS_M,
        );
    }

    /// Uploads Catmull-Rom subdivided `strands` clamped to custom `[min_radius_m, max_radius_m]`.
    pub fn upload_strands_with_radii(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        strands: &[HairStrand],
        subdivisions_per_segment: usize,
        min_radius_m: f32,
        max_radius_m: f32,
    ) {
        self.upload_strands_with_radii_and_tints(
            device,
            queue,
            strands,
            None,
            subdivisions_per_segment,
            min_radius_m,
            max_radius_m,
        );
    }

    /// As [`Self::upload_strands_with_radii`], carrying optional per-point tints
    /// (see [`Self::pack_strand_segments_with_vertex_tints`]).
    pub fn upload_strands_with_radii_and_tints(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        strands: &[HairStrand],
        vertex_tints: Option<&[Vec<Vec3>]>,
        subdivisions_per_segment: usize,
        min_radius_m: f32,
        max_radius_m: f32,
    ) {
        let segments = Self::pack_strand_segments_with_vertex_tints(
            strands,
            vertex_tints,
            subdivisions_per_segment,
            min_radius_m,
            max_radius_m,
        );
        self.upload_segments(device, queue, &segments);
    }

    /// Uploads pre-packed [`HeroStrandSegmentGpu`] segments, growing GPU storage when needed.
    pub fn upload_segments(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        segments: &[HeroStrandSegmentGpu],
    ) {
        self.overflow_chunks.clear();
        if segments.is_empty() {
            self.segment_count = 0;
            return;
        }
        let per_binding = max_segments_per_binding(device);
        let (first, rest) = segments.split_at(segments.len().min(per_binding));
        self.reserve_segments(device, first.len());
        queue.write_buffer(&self.segment_buffer, 0, bytemuck::cast_slice(first));
        for chunk in rest.chunks(per_binding) {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("persona_hero_strand_segments_overflow"),
                contents: bytemuck::cast_slice(chunk),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let bind_group = create_hero_strand_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &buffer,
                &self.density_view,
                &self.density_sampler,
            );
            self.overflow_chunks.push(HeroStrandSegmentChunk {
                buffer,
                bind_group,
                segment_count: chunk.len() as u32,
            });
        }
    }

    fn reserve_segments(&mut self, device: &wgpu::Device, segment_count: usize) {
        self.segment_count = segment_count as u32;
        if segment_count > self.segment_capacity {
            let new_cap = segment_count
                .next_power_of_two()
                .max(16)
                .min(max_segments_per_binding(device).max(segment_count));
            let byte_size = (new_cap * std::mem::size_of::<HeroStrandSegmentGpu>()) as u64;
            self.segment_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("persona_hero_strand_segments"),
                size: byte_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.segment_capacity = new_cap;
            self.bind_group = create_hero_strand_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.segment_buffer,
                &self.density_view,
                &self.density_sampler,
            );
        }
    }

    /// Expand followers from posed rows directly into the render storage.
    pub fn stage_groom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        groom: &PersonaGroomGpu,
    ) -> Result<(), String> {
        let mut segments = 0usize;
        for f in &groom.followers {
            let [head, count, output, _] = f.span.map(|v| v as usize);
            if !(2..=33).contains(&count) || head + count > groom.rows.len() || output != segments {
                return Err("Invalid groom guide or output segment span".into());
            }
            segments += count - 1;
        }
        let limits = device.limits();
        if segments == 0
            || groom.followers.len() > limits.max_compute_workgroups_per_dimension as usize
            || segments * std::mem::size_of::<HeroStrandSegmentGpu>()
                > limits.max_storage_buffer_binding_size as usize
        {
            return Err("Groom exceeds the GPU follower budget".into());
        }
        self.reserve_segments(device, segments);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Persona follower expansion"),
            source: wgpu::ShaderSource::Wgsl(GROOM_FOLLOWERS_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Persona groom followers"),
            layout: None,
            module: &shader,
            entry_point: Some("expand"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU follower pipeline: {error}"));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let storage = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let rows = storage("Persona guide rows", bytemuck::cast_slice(&groom.rows));
        let followers = storage(
            "Persona groom recipes",
            bytemuck::cast_slice(&groom.followers),
        );
        let unused = [GroomColliderGpu::default()];
        let colliders = if groom.colliders.is_empty() {
            &unused[..]
        } else {
            &groom.colliders
        };
        let colliders = storage("Persona groom collisions", bytemuck::cast_slice(colliders));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Persona groom buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rows.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: followers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.segment_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: colliders.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Persona groom encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groom.followers.len() as u32, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU follower dispatch: {error}"));
        }
        Ok(())
    }

    /// Uploads [`HairVolumeVoxelGrid`] density (`R`), baked light-space optical depth (`G`),
    /// normalized occupancy (`B`), and `vkhr` coherence (`A`) into an `Rgba16Float` 3D texture.
    pub fn upload_voxel_grid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        voxel_grid: &HairVolumeVoxelGrid,
        light_dir: Vec3,
    ) {
        let nx = voxel_grid.dims[0].max(1);
        let ny = voxel_grid.dims[1].max(1);
        let nz = voxel_grid.dims[2].max(1);
        let new_dims = [nx, ny, nz];

        if new_dims != self.density_dims {
            let (tex, view) = create_density_texture_3d(device, new_dims);
            self.density_texture = tex;
            self.density_view = view;
            self.density_dims = new_dims;
            self.bind_group = create_hero_strand_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.segment_buffer,
                &self.density_view,
                &self.density_sampler,
            );
            for chunk in &mut self.overflow_chunks {
                chunk.bind_group = create_hero_strand_bind_group(
                    device,
                    &self.bind_group_layout,
                    &self.uniform_buffer,
                    &chunk.buffer,
                    &self.density_view,
                    &self.density_sampler,
                );
            }
        }

        let norm_density = voxel_grid
            .max_density
            .max(voxel_grid.target_density)
            .max(1e-5);
        let texel_count = (nx as usize) * (ny as usize) * (nz as usize);
        let mut half_data = Vec::with_capacity(texel_count * 4);
        let l_dir = light_dir.normalize_or(Vec3::new(0.35, 0.78, 0.52));

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = ix as usize
                        + (iy as usize) * (nx as usize)
                        + (iz as usize) * (nx as usize) * (ny as usize);
                    let raw_d = voxel_grid.density.get(idx).copied().unwrap_or(0.0).max(0.0);
                    let center = voxel_grid.bounds_min
                        + voxel_grid.voxel_size
                            * Vec3::new(ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5);
                    let baked_depth = voxel_grid.sample_optical_depth(center, l_dir, 12);
                    let norm_occ = (raw_d / norm_density).clamp(0.0, 1.0);
                    let coherence = voxel_grid
                        .vkhr_quantized
                        .get(idx)
                        .map(|&w| ((w >> 24) & 0xFF) as f32 / 255.0)
                        .unwrap_or(0.0);

                    half_data.push(f32_to_f16_bits(raw_d));
                    half_data.push(f32_to_f16_bits(baked_depth));
                    half_data.push(f32_to_f16_bits(norm_occ));
                    half_data.push(f32_to_f16_bits(coherence));
                }
            }
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.density_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&half_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(nx * 8),
                rows_per_image: Some(ny),
            },
            wgpu::Extent3d {
                width: nx,
                height: ny,
                depth_or_array_layers: nz,
            },
        );

        // Keep cached voxel bounds synchronized for callers updating only light/camera.
        self.cached_uniforms.voxel_bounds_min_bias[0] = voxel_grid.bounds_min.x;
        self.cached_uniforms.voxel_bounds_min_bias[1] = voxel_grid.bounds_min.y;
        self.cached_uniforms.voxel_bounds_min_bias[2] = voxel_grid.bounds_min.z;
        self.cached_uniforms.voxel_bounds_max_steps[0] = voxel_grid.bounds_max.x;
        self.cached_uniforms.voxel_bounds_max_steps[1] = voxel_grid.bounds_max.y;
        self.cached_uniforms.voxel_bounds_max_steps[2] = voxel_grid.bounds_max.z;
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&self.cached_uniforms),
        );
    }

    /// Updates [`HeroStrandUniformsGpu`] on the GPU.
    pub fn set_uniforms(&mut self, queue: &wgpu::Queue, uniforms: &HeroStrandUniformsGpu) {
        self.cached_uniforms = *uniforms;
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&self.cached_uniforms),
        );
    }

    /// Number of uploaded 3D strand segments currently staged for drawing.
    #[must_use]
    pub const fn segment_count(&self) -> u32 {
        self.segment_count
    }

    /// Dimensions `[nx, ny, nz]` of the uploaded `Rgba16Float` 3D density texture.
    #[must_use]
    pub const fn density_dims(&self) -> [u32; 3] {
        self.density_dims
    }

    /// Draws the opaque strand core depth prepass followed by shaded cylindrical Marschner strands
    /// into an already-open [`wgpu::RenderPass`].
    pub fn draw_into_pass<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.segment_count == 0 {
            return;
        }
        let chunks = std::iter::once((&self.bind_group, self.segment_count)).chain(
            self.overflow_chunks
                .iter()
                .map(|chunk| (&chunk.bind_group, chunk.segment_count)),
        );
        // Depth prepass over every chunk first, then shading, as one draw did.
        pass.set_pipeline(&self.depth_pipeline);
        for (bind_group, count) in chunks.clone() {
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..count.saturating_mul(6), 0..1);
        }
        pass.set_pipeline(&self.shade_pipeline);
        for (bind_group, count) in chunks {
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..count.saturating_mul(6), 0..1);
        }
    }

    /// Opens a render pass targeting `(color_view, depth_view)` and renders all uploaded 3D strands.
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        load_color: wgpu::LoadOp<wgpu::Color>,
        load_depth: wgpu::LoadOp<f32>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("persona_hero_strand_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_color,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: load_depth,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.draw_into_pass(&mut pass);
    }

    /// Renders uploaded `HeroLod0` 3D strands into a standalone `Rgba16Float` + `Depth32Float`
    /// offscreen target and reads back linear HDR `[r, g, b, a]` pixels.
    pub fn render_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let (rgba, _depth) =
            self.render_offscreen_with_depth(device, queue, width, height, false)?;
        Ok(rgba)
    }

    fn render_offscreen_with_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        readback_depth: bool,
    ) -> Result<(Vec<[f32; 4]>, Vec<f32>), String> {
        if self.color_format != wgpu::TextureFormat::Rgba16Float
            || self.depth_format != wgpu::TextureFormat::Depth32Float
        {
            return Err(format!(
                "render_offscreen requires Rgba16Float + Depth32Float (got {:?} + {:?})",
                self.color_format, self.depth_format
            ));
        }
        if self.sample_count != 1 {
            return Err(format!(
                "render_offscreen requires sample_count == 1 (got {})",
                self.sample_count
            ));
        }

        let w = width.max(1);
        let h = height.max(1);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("persona_hero_strand_offscreen_color"),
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
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("persona_hero_strand_offscreen_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let color_row_bytes = w * 8;
        let color_padded_row = color_row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let color_buf_size = u64::from(color_padded_row) * u64::from(h);
        let color_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_hero_strand_color_readback"),
            size: color_buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let depth_row_bytes = w * 4;
        let depth_padded_row = depth_row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let depth_buf_size = u64::from(depth_padded_row) * u64::from(h);
        let depth_readback = if readback_depth {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("persona_hero_strand_depth_readback"),
                size: depth_buf_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }))
        } else {
            None
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_hero_strand_offscreen_encoder"),
        });
        self.draw(
            &mut encoder,
            &color_view,
            &depth_view,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            wgpu::LoadOp::Clear(1.0),
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &color_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(color_padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        if let Some(ref d_buf) = depth_readback {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: d_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(depth_padded_row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("PersonaHeroStrandPass offscreen error: {err}"));
        }

        let raw_color =
            readback_mapped_buffer(device, &color_readback, "persona_hero_strand_color")?;
        let mut pixels = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..(h as usize) {
            let row_start = y * (color_padded_row as usize);
            let row_end = row_start + (color_row_bytes as usize);
            let row_u16: &[u16] = bytemuck::cast_slice(&raw_color[row_start..row_end]);
            for chunk in row_u16.chunks_exact(4) {
                pixels.push([
                    f16_bits_to_f32(chunk[0]),
                    f16_bits_to_f32(chunk[1]),
                    f16_bits_to_f32(chunk[2]),
                    f16_bits_to_f32(chunk[3]),
                ]);
            }
        }

        let mut depth_vals = Vec::new();
        if let Some(ref d_buf) = depth_readback {
            let raw_depth = readback_mapped_buffer(device, d_buf, "persona_hero_strand_depth")?;
            depth_vals.reserve((w as usize) * (h as usize));
            for y in 0..(h as usize) {
                let row_start = y * (depth_padded_row as usize);
                let row_end = row_start + (depth_row_bytes as usize);
                let row_f32: &[f32] = bytemuck::cast_slice(&raw_depth[row_start..row_end]);
                depth_vals.extend_from_slice(row_f32);
            }
        }

        Ok((pixels, depth_vals))
    }
}

fn create_density_texture_3d(
    device: &wgpu::Device,
    dims: [u32; 3],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("persona_hero_strand_density_3d"),
        size: wgpu::Extent3d {
            width: dims[0].max(1),
            height: dims[1].max(1),
            depth_or_array_layers: dims[2].max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_hero_strand_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    segment_buffer: &wgpu::Buffer,
    density_view: &wgpu::TextureView,
    density_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("persona_hero_strand_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: segment_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(density_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(density_sampler),
            },
        ],
    })
}

/// Safe IEEE-754 binary32 -> binary16 bit conversion (clamps overflow to `±65504.0`, NaN to `0`).
#[inline]
fn f32_to_f16_bits(value: f32) -> u16 {
    if !value.is_finite() {
        return if value.is_nan() {
            0
        } else if value.is_sign_positive() {
            0x7BFF
        } else {
            0xFBFF
        };
    }
    let clamped = value.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp <= 0 {
        // Subnormal half-float.
        if half_exp < -10 {
            return sign;
        }
        let shift = (1 - half_exp) as u32;
        let full_mant = mant | 0x0080_0000;
        let half_mant = (full_mant + (1_u32 << (shift + 12))) >> (shift + 13);
        sign | (half_mant as u16)
    } else if half_exp >= 31 {
        sign | 0x7BFF
    } else {
        let rounded_mant = mant + 0x0000_1000;
        if (rounded_mant & 0x0080_0000) != 0 {
            let next_exp = half_exp + 1;
            if next_exp >= 31 {
                sign | 0x7BFF
            } else {
                sign | ((next_exp as u16) << 10)
            }
        } else {
            sign | ((half_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
        }
    }
}

/// Safe IEEE-754 binary16 -> binary32 conversion.
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14_i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn readback_mapped_buffer(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    label: &str,
) -> Result<Vec<u8>, String> {
    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("{label} poll failed: {e}"))?;
    rx.recv()
        .map_err(|_| format!("{label} readback channel closed"))?
        .map_err(|e| format!("{label} map failed: {e}"))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("{label} mapped range failed: {e}"))?;
    let bytes = mapped.to_vec();
    drop(mapped);
    readback_buf.unmap();
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round17_shadow_energy_default_is_full_strength_no_fill() {
        let uniforms = HeroStrandUniformsGpu::default();
        assert_eq!(uniforms.shadow_energy, [1.0, 0.0, 1.0, 0.0]);
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("u_hero.shadow_energy.x"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("u_hero.shadow_energy.y"));
    }

    #[test]
    fn gpu_groom_followers_preserve_the_root_and_clear_the_collider() {
        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            assert!(!cfg!(target_os = "macos"), "Metal groom device missing");
            return;
        };
        let mut pass = PersonaHeroStrandPass::new(
            device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        )
        .unwrap();
        let row = |y, emergence, pigment| GroomGuideRowGpu {
            center_coverage: [0.012, y, 0.0, 1.0],
            across: [0.009, 0.0, 0.0, emergence],
            normal: [0.0, 0.0, 1.0, pigment],
        };
        let groom = PersonaGroomGpu {
            rows: vec![
                row(0.3, 0.20, 0.30),
                row(0.1, 0.75, 0.60),
                row(0.0, 1.0, 1.0),
            ],
            followers: vec![GroomFollowerGpu {
                span: [0, 3, 0, 0],
                shape: [0.0, 0.0, 0.0, 1.0],
                tint_radius: [0.7, 0.7, 0.7, 0.00045],
            }],
            colliders: vec![GroomColliderGpu {
                start_radius: [0.0, 0.0, 0.0, 0.09],
                end: [0.0, 0.0, 0.0, 0.0],
            }],
        };
        pass.stage_groom(device, queue, &groom).unwrap();
        assert_eq!(pass.segment_count(), 2);
        let size = (2 * std::mem::size_of::<HeroStrandSegmentGpu>()) as u64;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Test follower readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&pass.segment_buffer, 0, &readback, 0, size);
        queue.submit(Some(encoder.finish()));
        let data = readback_mapped_buffer(device, &readback, "Groom").unwrap();
        let segments: &[HeroStrandSegmentGpu] = bytemuck::cast_slice(&data);
        let point = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
        assert!(point(segments[0].p0_w0).distance(Vec3::new(0.012, 0.3, 0.0)) < 1e-6);
        assert_eq!(segments[0].p1_w1, segments[1].p0_w0);
        assert!(point(segments[1].p1_w1).length() > 0.091);
        assert!(segments[0].p0_w0[3] < segments[0].p1_w1[3]);
        assert!((segments[0].tint_strand_id[0] - 0.333).abs() < 1e-5);
        assert!((0.560..0.592).contains(&segments[1].tint_strand_id[0]));
    }
    #[test]
    fn pack_strand_segments_interpolates_per_vertex_tints() {
        let strand = HairStrand {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: vec![Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.0, 0.10, 0.0)],
            widths: vec![0.00005, 0.00005, 0.00005],
            tint: Vec3::splat(0.5),
        };
        let source = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.25, 0.5, 0.75),
            Vec3::new(1.0, 1.0, 1.0),
        ];
        let tints = [source.clone()];
        let segments = PersonaHeroStrandPass::pack_strand_segments_with_vertex_tints(
            &[strand.clone()],
            Some(&tints),
            2,
            0.00001,
            0.00025,
        );
        // 2 control edges x 2 subdivisions = 4 segments.
        assert_eq!(segments.len(), 4);
        assert!((segments[0].tint_strand_id[0] - 0.0).abs() < 1e-6);
        assert!((segments[0].tint_end[0] - 0.125).abs() < 1e-6);
        assert!((segments[2].tint_strand_id[0] - 0.25).abs() < 1e-6);
        let last = segments.last().unwrap();
        assert!((last.tint_end[0] - 1.0).abs() < 1e-6);
        // No per-point source: both endpoints keep the strand-wide tint.
        let plain = PersonaHeroStrandPass::pack_strand_segments(&[strand], 2, 0.00001, 0.00025);
        assert!((plain[0].tint_strand_id[0] - 0.5).abs() < 1e-6);
        assert!((plain[0].tint_end[0] - 0.5).abs() < 1e-6);
    }

    use bevy_math::Vec3;

    fn sample_ponytail_strands() -> (Vec<HairStrand>, Vec<HairCurveXpbdAttrs>) {
        let mut strands = Vec::new();
        let mut attrs = Vec::new();
        for i in 0..8 {
            let x = (i as f32 - 3.5) * 0.015;
            strands.push(HairStrand {
                root_pos: Vec3::new(x, 1.72, 0.0),
                root_normal: Vec3::Y,
                control_points: vec![
                    Vec3::new(x * 0.6, 1.70, -0.04),
                    Vec3::new(x * 0.3, 1.66, -0.08),
                    Vec3::new(x * 0.2, 1.60, -0.11),
                    Vec3::new(x * 0.5, 1.50, -0.12),
                    Vec3::new(x * 0.8, 1.38, -0.13),
                ],
                widths: vec![0.004; 6],
                tint: Vec3::new(0.82, 0.64, 0.32),
            });
            attrs.push(HairCurveXpbdAttrs::ponytail(1, 0.55, 0.90));
        }
        (strands, attrs)
    }

    #[test]
    fn gpu_struct_alignments_and_marschner_dual_scatter_energy_conservation() {
        assert_eq!(std::mem::size_of::<HairXpbdSimUniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<HairParticleGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<HairStrandMetaGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<HairVoxelPressureGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<MarschnerHairUniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<HairCurveSegGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<Cwbvh8Node>(), 80);

        let blonde = MarschnerHairParams::blonde_hipster_preset();
        let dark = MarschnerHairParams::dark_raven_preset();
        let sample_blonde = evaluate_energy_conserving_marschner_dual_scatter(
            &blonde,
            Vec3::Y,
            Vec3::new(0.2, 0.3, 0.9),
            Vec3::new(0.0, 0.1, -1.0),
            0.8,
        );
        let sample_dark = evaluate_energy_conserving_marschner_dual_scatter(
            &dark,
            Vec3::Y,
            Vec3::new(0.2, 0.3, 0.9),
            Vec3::new(0.0, 0.1, -1.0),
            0.8,
        );
        for c in 0..3 {
            assert!(
                sample_blonde.total[c].is_finite() && (0.0..=4.0).contains(&sample_blonde.total[c])
            );
            assert!(
                sample_dark.total[c].is_finite() && (0.0..=4.0).contains(&sample_dark.total[c])
            );
            assert!(sample_blonde.total[c] > sample_dark.total[c]);
        }

        // Verify ABI 101 GPU packing.
        let meta =
            HairStrandMetaGpu::from_abi_attrs(12, 6, &HairCurveXpbdAttrs::braid(4, 2, 0.7, 0.8));
        assert_eq!(meta.abi_version, ANY_HAIR_ABI_VERSION);
        assert_eq!(meta.packed_ids & 0xFFFF, 4);
        assert_eq!((meta.packed_ids >> 16) & 0xFFFF, 2);
    }

    #[test]
    fn wgsl_validation_and_wgpu_metal_hair_simulation_and_trace() {
        assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("@compute @workgroup_size(64)"));
        assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("fn cs_persona_hair_ftl_xpbd"));
        assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("tie_group"));
        assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("tail_u"));
        assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("surface_hold"));

        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn eval_marschner_r_tt_trt"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn raymarch_vkhr_hair_volume"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn intersect_cylindrical_hair_segment"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn trace_hair_cwbvh8_curves"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn cs_persona_hair_marschner_trace"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn vs_persona_hair_strand"));
        assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn fs_persona_hair_marschner"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for persona_hair_gpu validation"
            );
        }

        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return;
        };

        let pipeline = PersonaHairGpuPipeline::new(device, wgpu::TextureFormat::Rgba16Float)
            .expect("PersonaHairGpuPipeline Naga/Metal validation must succeed");

        // 1. Run real GPU FTL-XPBD compute step with ABI 101 ponytail + voxel pressure grid.
        let (strands, attrs) = sample_ponytail_strands();
        let grid = HairVolumeVoxelGrid::from_strands(&strands, [8, 8, 8], 0.08, 0.02, 8.0);
        let mut upload = PersonaHairGpuPipeline::pack_xpbd_upload(&strands, &attrs, &grid);
        let sim_uniforms = HairXpbdSimUniformsGpu {
            voxel_bounds_min_pressure: [
                grid.bounds_min.x,
                grid.bounds_min.y,
                grid.bounds_min.z,
                1.0,
            ],
            voxel_bounds_max_hold: [
                grid.bounds_max.x,
                grid.bounds_max.y,
                grid.bounds_max.z,
                0.85,
            ],
            voxel_dims_and_counts: [
                grid.dims[0],
                grid.dims[1],
                grid.dims[2],
                strands.len() as u32,
            ],
            tie_anchor_pos_stiffness: [0.0, 1.60, -0.11, 0.95],
            ..Default::default()
        };

        pipeline
            .dispatch_ftl_xpbd_step(device, queue, &sim_uniforms, &mut upload)
            .expect("GPU FTL-XPBD dispatch must succeed");

        for p in &upload.particles {
            assert!(
                p.pos_inv_mass.iter().all(|v| v.is_finite()),
                "FTL-XPBD output must remain finite"
            );
        }
        // Root remains pinned to original root_pos.
        assert!((upload.particles[0].pos_inv_mass[1] - 1.72).abs() < 1e-5);

        // 2. Build CWBVH8 over hair curves and dispatch Marschner + vkhr LOD raytrace pass.
        let cwbvh_upload = PersonaHairGpuPipeline::build_cwbvh8_curve_buffer(&strands);
        assert!(!cwbvh_upload.segments.is_empty());
        assert!(!cwbvh_upload.nodes.is_empty());

        let cam_pos = Vec3::new(0.0, 1.62, 0.35);
        let target = Vec3::new(0.0, 1.60, -0.08);
        let mut cam = crate::PerspectiveCamera3D::new(cam_pos, 45.0, 1.0);
        cam.near = 0.05;
        cam.far = 20.0;
        cam.look_at(target, Vec3::Y);
        let vp = cam.view_projection_matrix();
        let uniforms = MarschnerHairUniformsGpu::from_params(
            &MarschnerHairParams::blonde_hipster_preset(),
            vp,
            cam_pos,
            Vec3::new(0.3, 0.8, 0.5),
            &grid,
            16,
            16,
            cwbvh_upload.segments.len() as u32,
            cwbvh_upload.nodes.len() as u32,
        );

        let pixels = pipeline
            .dispatch_marschner_trace(device, queue, &uniforms, &cwbvh_upload, &grid, 16, 16)
            .expect("GPU Marschner CWBVH8 + vkhr trace must succeed");
        assert_eq!(pixels.len(), 256);
        assert!(
            pixels
                .iter()
                .all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)),
            "traced pixels must be finite and non-negative"
        );
        assert!(
            pixels
                .iter()
                .any(|px| px[3] > 0.0 && (px[0] + px[1] + px[2]) > 0.0),
            "at least one pixel must hit CWBVH8 curve or vkhr volume and shade via Marschner"
        );

        // 3. Verify far-distance vkhr voxel volume LOD fallback produces valid radiance.
        let mut far_uniforms = uniforms;
        far_uniforms.camera_pos_lod_dist[3] = 0.01;
        let lod_pixels = pipeline
            .dispatch_marschner_trace(device, queue, &far_uniforms, &cwbvh_upload, &grid, 16, 16)
            .expect("GPU vkhr LOD fallback trace must succeed");
        assert!(
            lod_pixels
                .iter()
                .any(|px| px[3] > 0.0 && (px[0] + px[1] + px[2]) > 0.0),
            "vkhr voxel volume raymarch LOD fallback must shade hair volume at far LOD"
        );
    }

    #[test]
    fn f16_conversion_roundtrips_cleanly() {
        let samples = [
            0.0_f32, -0.0, 1e-5, 0.0003, 0.025, 0.5, 1.0, 3.75, 42.25, 512.0, 65000.0,
        ];
        for v in samples {
            let round = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!(round.is_finite(), "round-trip not finite for {v}: {round}");
            let tol = (v.abs() * 0.002).max(1e-6);
            assert!(
                (round - v).abs() <= tol,
                "f16 mismatch for {v}: got {round} (tol={tol})"
            );
        }
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)), 0.0);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e9)), 65504.0);
    }

    #[test]
    fn hero_strand_3d_pass_renders_500_subdivided_strands_with_marschner_and_self_shadowing() {
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("fn vs_persona_hair_strand_3d"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("fn fs_persona_hair_strand_3d"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("fn fs_persona_hair_strand_3d_depth"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("n_cyl"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("pixel_width_coverage"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("texture_3d<f32>"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for PersonaHeroStrandPass validation"
            );
        }
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return;
        };

        // Validate both single-sample Rgba16Float+Depth32Float and MSAA 4x alpha-to-coverage pipelines.
        let mut hero_pass = PersonaHeroStrandPass::new(
            device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        )
        .expect("PersonaHeroStrandPass single-sample Naga/Metal validation must succeed");
        let _msaa_pass = PersonaHeroStrandPass::new_with_sample_count(
            device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
            4,
        )
        .expect("PersonaHeroStrandPass MSAA 4x alpha-to-coverage validation must succeed");

        // Build 560 curved hero strands arranged in layered front-to-back hair locks.
        let mut strands = Vec::with_capacity(560);
        for row in 0..14usize {
            let z = 0.08 - (row as f32 / 13.0) * 0.16;
            for col in 0..40usize {
                let x = -0.095 + (col as f32 / 39.0) * 0.19;
                let wave = ((row * 7 + col * 3) as f32 * 0.37).sin() * 0.008;
                let lift = (1.0 - (x / 0.11).powi(2)).max(0.0) * 0.025;
                strands.push(HairStrand {
                    root_pos: Vec3::new(x, 1.72 + lift, z),
                    root_normal: Vec3::new(x * 2.0, 1.0, z * 2.0).normalize(),
                    control_points: vec![
                        Vec3::new(x + wave, 1.66 + lift * 0.5, z + 0.015),
                        Vec3::new(x - wave * 0.7, 1.58, z + 0.022),
                        Vec3::new(x + wave * 0.5, 1.49, z + 0.012),
                        Vec3::new(x - wave * 0.3, 1.41, z),
                    ],
                    widths: vec![0.00038, 0.00034, 0.00030, 0.00026, 0.00021],
                    tint: Vec3::new(0.92, 0.76, 0.48),
                });
            }
        }
        assert!(strands.len() >= 500);

        // Subdivide 3x per segment -> 560 * 12 = 6,720 smooth cylindrical micro-ribbon segments!
        let packed = PersonaHeroStrandPass::pack_strand_segments(
            &strands,
            3,
            HeroStrandUniformsGpu::DEFAULT_MIN_RADIUS_M,
            HeroStrandUniformsGpu::DEFAULT_MAX_RADIUS_M,
        );
        assert_eq!(packed.len(), strands.len() * 12);
        hero_pass.upload_segments(device, queue, &packed);
        assert_eq!(hero_pass.segment_count(), packed.len() as u32);

        let full_grid = HairVolumeVoxelGrid::from_strands(&strands, [12, 12, 12], 0.06, 0.02, 8.0);
        let light_dir = Vec3::new(0.35, 0.72, 0.60).normalize();
        hero_pass.upload_voxel_grid(device, queue, &full_grid, light_dir);
        assert_eq!(hero_pass.density_dims(), [12, 12, 12]);

        let cam_pos = Vec3::new(0.0, 1.61, 0.42);
        let mut cam = crate::PerspectiveCamera3D::new(cam_pos, 42.0, 1.0);
        cam.near = 0.05;
        cam.far = 20.0;
        cam.look_at(Vec3::new(0.0, 1.57, 0.0), Vec3::Y);
        let vp = cam.view_projection_matrix();

        let (w, h) = (128u32, 128u32);
        let uniforms = HeroStrandUniformsGpu::from_params(
            &MarschnerHairParams::blonde_hipster_preset(),
            vp,
            cam_pos,
            light_dir,
            &full_grid,
            w,
            h,
        );
        hero_pass.set_uniforms(queue, &uniforms);

        let (pixels, depths) = hero_pass
            .render_offscreen_with_depth(device, queue, w, h, true)
            .expect("offscreen 560-strand hero hair render must succeed");
        assert_eq!(pixels.len(), (w * h) as usize);
        assert!(
            pixels
                .iter()
                .all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)),
            "all hero strand HDR pixels must be finite and non-negative"
        );

        let mut covered = 0usize;
        let mut fractional_aa = 0usize;
        let mut max_luma = 0.0_f32;
        let mut lit_sum = 0.0_f32;
        for px in &pixels {
            let luma = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            if px[3] > 0.01 {
                covered += 1;
                max_luma = max_luma.max(luma);
                lit_sum += luma;
            }
            if px[3] > 0.02 && px[3] < 0.95 {
                fractional_aa += 1;
            }
        }
        assert!(
            covered > 1200,
            "expected substantial hair coverage from 560 strands, got {covered}"
        );
        assert!(
            fractional_aa > 200,
            "expected smooth sub-pixel anti-aliased alpha coverage fringes, got {fractional_aa}"
        );
        assert!(
            max_luma > 0.15,
            "expected bright non-zero Marschner R+TT+TRT specular highlight, got max_luma={max_luma:.4}"
        );
        let _avg_luma = lit_sum / covered as f32;
        assert!(
            depths
                .iter()
                .all(|&d| d.is_finite() && (0.0..=1.0).contains(&d)),
            "Depth32Float buffer must remain finite and normalized in [0, 1]"
        );

        // Verify baked optical depth mode (shadow_mode = 1.0) also shades cleanly.
        let mut baked_uniforms = uniforms;
        baked_uniforms.strand_radius_and_flags[3] = 1.0;
        hero_pass.set_uniforms(queue, &baked_uniforms);
        let baked_pixels = hero_pass
            .render_offscreen(device, queue, w, h)
            .expect("baked self-shadow mode render must succeed");
        assert!(
            baked_pixels
                .iter()
                .all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0))
                && baked_pixels.iter().any(|px| px[0] + px[1] + px[2] > 0.05)
        );

        // Deep self-shadowing comparison: render deep back-layer strands behind the thick
        // outer hair volume WITH full HairVolumeVoxelGrid density vs WITH an empty grid.
        let deep_strands: Vec<HairStrand> = strands
            .iter()
            .filter(|s| s.root_pos.z < -0.02)
            .cloned()
            .collect();
        assert!(!deep_strands.is_empty());
        hero_pass.upload_strands(device, queue, &deep_strands, 3);
        let mut shadow_uniforms = uniforms;
        shadow_uniforms.camera_pos_shadow_sigma[3] = 45.0;
        shadow_uniforms.strand_radius_and_flags[3] = 0.0;
        hero_pass.set_uniforms(queue, &shadow_uniforms);
        hero_pass.upload_voxel_grid(device, queue, &full_grid, light_dir);
        let shadowed_px = hero_pass
            .render_offscreen(device, queue, w, h)
            .expect("shadowed inner-layer render must succeed");

        let empty_grid = HairVolumeVoxelGrid::new(
            full_grid.bounds_min,
            full_grid.bounds_max,
            full_grid.dims,
            0.02,
            8.0,
        );
        hero_pass.upload_voxel_grid(device, queue, &empty_grid, light_dir);
        hero_pass.set_uniforms(queue, &shadow_uniforms);
        let unshadowed_px = hero_pass
            .render_offscreen(device, queue, w, h)
            .expect("unshadowed inner-layer render must succeed");

        let mean_luma = |buf: &[[f32; 4]]| -> f32 {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for px in buf {
                if px[3] > 0.01 {
                    sum += f64::from(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]);
                    count += 1;
                }
            }
            if count > 0 {
                (sum / count as f64) as f32
            } else {
                0.0
            }
        };
        let luma_shadowed = mean_luma(&shadowed_px);
        let luma_unshadowed = mean_luma(&unshadowed_px);
        assert!(
            luma_unshadowed > 0.05 && luma_shadowed < luma_unshadowed * 0.72,
            "HairVolumeVoxelGrid deep self-shadowing must significantly attenuate inner layers: shadowed={luma_shadowed:.4}, unshadowed={luma_unshadowed:.4}"
        );

        // Analytical cylindrical normal test: macro single vertical strand lit purely from +X.
        // The right (+X) half of the cylinder faces the light and must be brighter than the left (-X) half.
        let macro_strand = HairStrand {
            root_pos: Vec3::new(0.0, 1.65, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![Vec3::new(0.0, 1.49, 0.0)],
            widths: vec![0.008, 0.008],
            tint: Vec3::new(0.9, 0.78, 0.56),
        };
        hero_pass.upload_strands_with_radii(device, queue, &[macro_strand], 1, 0.008, 0.008);
        hero_pass.upload_voxel_grid(device, queue, &empty_grid, Vec3::X);
        let mut cyl_cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 1.57, 0.06), 45.0, 1.0);
        cyl_cam.near = 0.01;
        cyl_cam.far = 5.0;
        cyl_cam.look_at(Vec3::new(0.0, 1.57, 0.0), Vec3::Y);
        let mut cyl_u = HeroStrandUniformsGpu::from_params(
            &MarschnerHairParams::blonde_hipster_preset(),
            cyl_cam.view_projection_matrix(),
            Vec3::new(0.0, 1.57, 0.06),
            Vec3::new(0.98, 0.10, 0.15).normalize(),
            &empty_grid,
            64,
            64,
        );
        cyl_u.strand_radius_and_flags = [0.008, 0.008, 0.55, 0.0];
        hero_pass.set_uniforms(queue, &cyl_u);
        let (cyl_px, cyl_depths) = hero_pass
            .render_offscreen_with_depth(device, queue, 64, 64, true)
            .expect("macro cylindrical strand render must succeed");
        assert!(
            cyl_depths.iter().filter(|&&d| d < 1.0 && d > 0.0).count() > 40,
            "expected Depth32Float buffer to be populated by macro cylindrical strand core pass"
        );
        let mut left_sum = 0.0_f64;
        let mut left_n = 0usize;
        let mut right_sum = 0.0_f64;
        let mut right_n = 0usize;
        for y in 20..44usize {
            for x in 0..64usize {
                let px = cyl_px[y * 64 + x];
                if px[3] > 0.5 {
                    let luma = f64::from(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]);
                    if x < 32 {
                        left_sum += luma;
                        left_n += 1;
                    } else {
                        right_sum += luma;
                        right_n += 1;
                    }
                }
            }
        }
        assert!(
            left_n > 20 && right_n > 20,
            "macro cylinder must cover both left and right halves: L={left_n}, R={right_n}"
        );
        let left_avg = left_sum / left_n as f64;
        let right_avg = right_sum / right_n as f64;
        assert!(
            right_avg > left_avg * 1.15,
            "analytical cylindrical normal must shade +X lit side brighter than -X shadow side: left={left_avg:.4}, right={right_avg:.4}"
        );
    }
}
