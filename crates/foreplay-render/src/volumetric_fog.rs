// SPDX-License-Identifier: MPL-2.0
//! Froxel Volumetric Fog, SDF `FogVolume` Injection & Henyey-Greenstein Scattering (`MPL-2.0`).
//!
//! `Mirrors FogVolume / FogMaterial / RendererRD::Fog`
//! (`servers/rendering/renderer_rd/environment/fog.cpp`, `volumetric_fog.glsl`, `fog_volume.glsl`),
//! upgrading Godot's volumetric fog with a 3-stage GPU-first compute architecture:
//! 1. **3D Frustum Froxel Injection (`cs_fog_inject`):**
//!    Injects additive and subtractive [`FogVolumeDesc`] primitives (`Box`, `Ellipsoid`,
//!    `Cone`, `World` with height falloff + 3D procedural density noise), evaluates
//!    directional/point/spot lights with the normalized anisotropic Henyey-Greenstein phase
//!    function, and applies spatio-temporal jitter.
//! 2. **Trilinear Temporal Reprojection (`cs_fog_temporal_reproject`):**
//!    Reprojects froxel centers via `prev_view_proj` / `prev_view` to filter aliasing and
//!    stabilize volumetric shafts across camera motion.
//! 3. **Exact Analytical Front-to-Back Integration (`cs_fog_raymarch_integrate`):**
//!    Integrates Beer-Lambert extinction and in-scattered radiance per depth slice using exact
//!    exponential slab integration (Taylor-safe as `sigma_t -> 0`) and off-axis ray
//!    secant path-length correction (`ds / -ray_dir_view.z`).

use std::f32::consts::PI;
use std::time::Instant;

use crate::PerspectiveCamera3D;
use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuAllocMetrics, GpuBufferPool, copy_mapped_pod_into,
    create_compute_bgl, create_compute_pipelines, map_and_wait_read_buffers,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

/// Shape primitive for a volumetric [`FogVolumeDesc`].
///
/// `Mirrors FogVolume::FogVolumeShape (scene/3d/fog_volume.h)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FogVolumeShape {
    /// Oriented bounding box (`[-half_extents, +half_extents]`) with Chebyshev edge fade.
    #[default]
    Box = 0,
    /// Ellipsoid inscribed inside `half_extents` with radial SDF edge fade.
    Ellipsoid = 1,
    /// Elliptical cone with base at `-Y` and apex at `+Y` inside `half_extents`.
    Cone = 2,
    /// Unbounded global atmosphere/ground fog with exponential height falloff.
    World = 3,
}

/// High-level descriptor for a local or global `FogVolume` actor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogVolumeDesc {
    pub shape: FogVolumeShape,
    /// World transform (translation + rotation; scale is carried separately via `half_extents`
    /// or folded into `world_to_local` when non-unit).
    pub transform: Mat4,
    /// Half-extents along local X, Y, Z in meters (`size * 0.5`).
    pub half_extents: Vec3,
    /// Extinction/density coefficient (`sigma_t` in `m^-1`; negative values carve clearings).
    pub density: f32,
    /// Single-scattering albedo RGB in `[0.0, 1.0]`.
    pub albedo: [f32; 3],
    /// Self-emissive volumetric radiance RGB (`m^-1` * HDR intensity).
    pub emission: [f32; 3],
    /// Normalized boundary softness in `[0.0, 1.0]` (`0.0` = hard edge, `0.25` = smooth fade).
    pub edge_fade: f32,
    /// Exponential vertical falloff rate (`m^-1`) used by [`FogVolumeShape::World`].
    pub height_falloff: f32,
    /// Reference ground elevation (meters) for [`FogVolumeShape::World`] height falloff.
    pub base_height: f32,
    /// Anisotropic Henyey-Greenstein phase parameter `g` in `(-0.98, 0.98)`.
    pub anisotropy_g: f32,
    /// Optional 3D procedural density modulation amplitude (`[0.0, 1.0]`).
    pub noise_amplitude: f32,
    /// Spatial frequency (`cycles/m`) of optional 3D procedural fog noise.
    pub noise_frequency: f32,
}

impl Default for FogVolumeDesc {
    fn default() -> Self {
        Self {
            shape: FogVolumeShape::Box,
            transform: Mat4::IDENTITY,
            half_extents: Vec3::ONE,
            density: 0.05,
            albedo: [0.85, 0.90, 0.95],
            emission: [0.0, 0.0, 0.0],
            edge_fade: 0.15,
            height_falloff: 0.1,
            base_height: 0.0,
            anisotropy_g: 0.6,
            noise_amplitude: 0.0,
            noise_frequency: 0.25,
        }
    }
}

impl FogVolumeDesc {
    /// Construct a box fog volume centered at `center` with `half_extents`.
    #[must_use]
    pub fn box_volume(center: Vec3, half_extents: Vec3, density: f32, albedo: [f32; 3]) -> Self {
        Self {
            shape: FogVolumeShape::Box,
            transform: Mat4::from_translation(center),
            half_extents: half_extents.max(Vec3::splat(1e-3)),
            density,
            albedo,
            ..Default::default()
        }
    }

    /// Construct an ellipsoid fog volume centered at `center` with `radii`.
    #[must_use]
    pub fn ellipsoid(center: Vec3, radii: Vec3, density: f32, albedo: [f32; 3]) -> Self {
        Self {
            shape: FogVolumeShape::Ellipsoid,
            transform: Mat4::from_translation(center),
            half_extents: radii.max(Vec3::splat(1e-3)),
            density,
            albedo,
            ..Default::default()
        }
    }

    /// Construct a cone fog volume centered at `center` with base radii `(half_extents.x, half_extents.z)` and half-height `half_extents.y`.
    #[must_use]
    pub fn cone(center: Vec3, half_extents: Vec3, density: f32, albedo: [f32; 3]) -> Self {
        Self {
            shape: FogVolumeShape::Cone,
            transform: Mat4::from_translation(center),
            half_extents: half_extents.max(Vec3::splat(1e-3)),
            density,
            albedo,
            ..Default::default()
        }
    }

    /// Construct an unbounded world height-fog volume.
    #[must_use]
    pub fn world(
        density: f32,
        albedo: [f32; 3],
        base_height: f32,
        height_falloff: f32,
        anisotropy_g: f32,
    ) -> Self {
        Self {
            shape: FogVolumeShape::World,
            density,
            albedo,
            base_height,
            height_falloff: height_falloff.max(0.0),
            anisotropy_g: anisotropy_g.clamp(-0.98, 0.98),
            edge_fade: 0.0,
            ..Default::default()
        }
    }

    fn to_gpu(self) -> GpuFogVolume {
        GpuFogVolume {
            world_to_local: self.transform.inverse().to_cols_array_2d(),
            half_extents_and_shape: [
                self.half_extents.x.max(1e-3),
                self.half_extents.y.max(1e-3),
                self.half_extents.z.max(1e-3),
                (self.shape as u32) as f32,
            ],
            albedo_and_density: [self.albedo[0], self.albedo[1], self.albedo[2], self.density],
            emission_and_edge_fade: [
                self.emission[0],
                self.emission[1],
                self.emission[2],
                self.edge_fade.clamp(0.0, 1.0),
            ],
            falloff_height_g_noise: [
                self.height_falloff.max(0.0),
                self.base_height,
                self.anisotropy_g.clamp(-0.98, 0.98),
                self.noise_amplitude.clamp(0.0, 1.0),
            ],
            noise_freq_and_pad: [self.noise_frequency.max(0.01), 0.0, 0.0, 0.0],
        }
    }
}

/// GPU-packed light descriptor for volumetric froxel single-scattering.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FogLightDesc {
    /// `xyz` = world position, `w` = type (`0.0` = directional, `1.0` = point, `2.0` = spot).
    pub position_and_type: [f32; 4],
    /// `xyz` = normalized travel direction (away from light), `w` = range in meters.
    pub direction_and_range: [f32; 4],
    /// `rgb` = linear color, `w` = radiant energy multiplier.
    pub color_and_energy: [f32; 4],
    /// `x` = `cos(inner_half_angle)`, `y` = `cos(outer_half_angle)`, `z` = attenuation power, `w` = pad.
    pub spot_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FogLightDesc>() == 64);

impl Default for FogLightDesc {
    fn default() -> Self {
        Self::directional(Vec3::new(-0.4, -0.85, -0.35), [1.0, 0.96, 0.90], 2.5)
    }
}

impl FogLightDesc {
    /// Directional light traveling along `direction`.
    #[must_use]
    pub fn directional(direction: Vec3, color: [f32; 3], energy: f32) -> Self {
        let d = direction.normalize_or_zero();
        let d = if d.length_squared() > 1e-6 {
            d
        } else {
            Vec3::NEG_Y
        };
        Self {
            position_and_type: [0.0, 0.0, 0.0, 0.0],
            direction_and_range: [d.x, d.y, d.z, 1000.0],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [1.0, -1.0, 1.0, 0.0],
        }
    }

    /// Omnidirectional point light at `position`.
    #[must_use]
    pub fn point(position: Vec3, range: f32, color: [f32; 3], energy: f32) -> Self {
        Self {
            position_and_type: [position.x, position.y, position.z, 1.0],
            direction_and_range: [0.0, -1.0, 0.0, range.max(0.1)],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [1.0, -1.0, 1.0, 0.0],
        }
    }

    /// Spotlight at `position` shining along `direction`.
    #[must_use]
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        range: f32,
        inner_angle_rad: f32,
        outer_angle_rad: f32,
        color: [f32; 3],
        energy: f32,
    ) -> Self {
        let d = direction.normalize_or_zero();
        let d = if d.length_squared() > 1e-6 {
            d
        } else {
            Vec3::NEG_Y
        };
        let cos_in = inner_angle_rad.clamp(0.0, PI).cos();
        let cos_out = outer_angle_rad.clamp(inner_angle_rad, PI).cos();
        Self {
            position_and_type: [position.x, position.y, position.z, 2.0],
            direction_and_range: [d.x, d.y, d.z, range.max(0.1)],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [cos_in, cos_out, 1.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuFogVolume {
    world_to_local: [[f32; 4]; 4],
    half_extents_and_shape: [f32; 4],
    albedo_and_density: [f32; 4],
    emission_and_edge_fade: [f32; 4],
    falloff_height_g_noise: [f32; 4],
    noise_freq_and_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFogVolume>() == 144);

/// 3D frustum froxel grid configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FroxelGridConfig {
    /// `[nx, ny, nz]` froxel cell counts.
    pub grid_dims: [u32; 3],
    /// Near fog frustum plane in meters (`> 0.0`).
    pub near: f32,
    /// Far fog frustum range in meters (`> near`).
    pub far: f32,
    /// Exponential depth slicing power (`1.0` = linear, `2.2` = concentrated near camera).
    pub depth_power: f32,
    /// Ambient sky/indirect fill irradiance injected into scattering media.
    pub ambient_light: [f32; 3],
    /// Temporal reprojection blend factor in `[0.0, 0.96]`.
    pub temporal_blend: f32,
    /// Frame index for spatio-temporal froxel jitter (`0` disables temporal jitter when `jitter_strength == 0.0`).
    pub frame_index: u32,
    /// Jitter amplitude in `[0.0, 1.0]` within a froxel cell.
    pub jitter_strength: f32,
}

impl Default for FroxelGridConfig {
    fn default() -> Self {
        Self {
            grid_dims: [32, 18, 32],
            near: 0.25,
            far: 120.0,
            depth_power: 2.0,
            ambient_light: [0.08, 0.11, 0.16],
            temporal_blend: 0.85,
            frame_index: 0,
            jitter_strength: 0.5,
        }
    }
}

impl FroxelGridConfig {
    /// Total number of froxel cells `nx * ny * nz`.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        (self.grid_dims[0].max(1) as usize)
            .saturating_mul(self.grid_dims[1].max(1) as usize)
            .saturating_mul(self.grid_dims[2].max(1) as usize)
    }

    /// View-space `-z` depth (meters) at normalized slice fraction `u in [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn depth_at_slice_u(&self, u: f32) -> f32 {
        let near = self.near.max(1e-3);
        let far = self.far.max(near + 0.1);
        let p = self.depth_power.clamp(0.5, 4.0);
        near + (far - near) * u.clamp(0.0, 1.0).powf(p)
    }

    /// Inverse of [`Self::depth_at_slice_u`]: normalized slice fraction `u in [0.0, 1.0]` for linear depth `z_m`.
    #[inline]
    #[must_use]
    pub fn slice_u_at_depth(&self, z_m: f32) -> f32 {
        let near = self.near.max(1e-3);
        let far = self.far.max(near + 0.1);
        let p = self.depth_power.clamp(0.5, 4.0);
        let t = ((z_m - near) / (far - near)).clamp(0.0, 1.0);
        t.powf(1.0 / p)
    }
}

/// Complete scene input for froxel volumetric fog evaluation.
#[derive(Clone, Debug)]
pub struct VolumetricFogInput {
    pub config: FroxelGridConfig,
    pub view_mat: Mat4,
    pub inv_view_mat: Mat4,
    pub inv_proj_mat: Mat4,
    pub prev_view_mat: Mat4,
    pub prev_view_proj_mat: Mat4,
    pub camera_pos: Vec3,
    pub volumes: Vec<FogVolumeDesc>,
    pub lights: Vec<FogLightDesc>,
    /// Optional previous-frame reprojected raw scatter/extinction froxel buffer (`[r, g, b, sigma_t]`).
    pub prev_scatter_froxels: Vec<[f32; 4]>,
}

impl VolumetricFogInput {
    /// Construct volumetric fog input aligned to a [`PerspectiveCamera3D`].
    #[must_use]
    pub fn from_camera(camera: &PerspectiveCamera3D, config: FroxelGridConfig) -> Self {
        let view_mat = camera.view_matrix();
        let proj_mat = camera.projection_matrix();
        Self {
            config,
            view_mat,
            inv_view_mat: view_mat.inverse(),
            inv_proj_mat: proj_mat.inverse(),
            prev_view_mat: view_mat,
            prev_view_proj_mat: proj_mat * view_mat,
            camera_pos: camera.position,
            volumes: Vec::new(),
            lights: Vec::new(),
            prev_scatter_froxels: Vec::new(),
        }
    }

    fn to_uniforms(&self) -> FogUniforms {
        let nx = self.config.grid_dims[0].max(1);
        let ny = self.config.grid_dims[1].max(1);
        let nz = self.config.grid_dims[2].max(1);
        let expected = (nx as usize) * (ny as usize) * (nz as usize);
        let has_prev = u32::from(
            self.prev_scatter_froxels.len() >= expected && self.config.temporal_blend > 0.0,
        );
        FogUniforms {
            inv_view_mat: self.inv_view_mat.to_cols_array_2d(),
            inv_proj_mat: self.inv_proj_mat.to_cols_array_2d(),
            prev_view_mat: self.prev_view_mat.to_cols_array_2d(),
            prev_view_proj_mat: self.prev_view_proj_mat.to_cols_array_2d(),
            grid_dims_and_frame: [nx, ny, nz, self.config.frame_index],
            counts_and_flags: [
                self.volumes.len() as u32,
                self.lights.len() as u32,
                has_prev,
                0,
            ],
            camera_pos_and_near: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                self.config.near.max(1e-3),
            ],
            depth_and_temporal: [
                self.config.far.max(self.config.near + 0.1),
                self.config.depth_power.clamp(0.5, 4.0),
                self.config.temporal_blend.clamp(0.0, 0.96),
                self.config.jitter_strength.clamp(0.0, 1.0),
            ],
            ambient_and_pad: [
                self.config.ambient_light[0].max(0.0),
                self.config.ambient_light[1].max(0.0),
                self.config.ambient_light[2].max(0.0),
                0.0,
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct FogUniforms {
    inv_view_mat: [[f32; 4]; 4],
    inv_proj_mat: [[f32; 4]; 4],
    prev_view_mat: [[f32; 4]; 4],
    prev_view_proj_mat: [[f32; 4]; 4],
    grid_dims_and_frame: [u32; 4],
    counts_and_flags: [u32; 4],
    camera_pos_and_near: [f32; 4],
    depth_and_temporal: [f32; 4],
    ambient_and_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FogUniforms>() == 336);

/// Froxel volume outputs containing both reprojected scatter/extinction and integrated in-scatter/transmittance.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumetricFogOutput {
    pub grid_dims: [u32; 3],
    pub near: f32,
    pub far: f32,
    pub depth_power: f32,
    /// Per-froxel `[inscatter_r, inscatter_g, inscatter_b, extinction_sigma_t]`.
    pub scatter_froxels: Vec<[f32; 4]>,
    /// Front-to-back integrated `[accum_radiance_r, accum_radiance_g, accum_radiance_b, transmittance]`.
    pub integrated_froxels: Vec<[f32; 4]>,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

impl VolumetricFogOutput {
    /// Trilinearly sample integrated `(inscatter_rgb, transmittance)` at screen `uv` and linear view depth `depth_m`.
    #[must_use]
    pub fn sample_integrated(&self, uv: Vec2, linear_depth_m: f32) -> ([f32; 3], f32) {
        let nx = self.grid_dims[0].max(1);
        let ny = self.grid_dims[1].max(1);
        let nz = self.grid_dims[2].max(1);

        let near = self.near.max(1e-3);
        let far = self.far.max(near + 0.1);
        let t = ((linear_depth_m - near) / (far - near)).clamp(0.0, 1.0);
        let slice_u = t.powf(1.0 / self.depth_power.clamp(0.5, 4.0));

        let fx = (uv.x.clamp(0.0, 1.0) * nx as f32 - 0.5).clamp(0.0, (nx - 1) as f32);
        let fy = (uv.y.clamp(0.0, 1.0) * ny as f32 - 0.5).clamp(0.0, (ny - 1) as f32);
        let fz = (slice_u * nz as f32 - 0.5).clamp(0.0, (nz - 1) as f32);

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);

        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let idx = |x: u32, y: u32, z: u32| -> usize {
            ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize)
        };

        let mut acc = [0.0_f32; 4];
        let corners = [
            (x0, y0, z0, (1.0 - tx) * (1.0 - ty) * (1.0 - tz)),
            (x1, y0, z0, tx * (1.0 - ty) * (1.0 - tz)),
            (x0, y1, z0, (1.0 - tx) * ty * (1.0 - tz)),
            (x1, y1, z0, tx * ty * (1.0 - tz)),
            (x0, y0, z1, (1.0 - tx) * (1.0 - ty) * tz),
            (x1, y0, z1, tx * (1.0 - ty) * tz),
            (x0, y1, z1, (1.0 - tx) * ty * tz),
            (x1, y1, z1, tx * ty * tz),
        ];
        for (cx, cy, cz, w) in corners {
            let v = self.integrated_froxels[idx(cx, cy, cz)];
            for c in 0..4 {
                acc[c] += v[c] * w;
            }
        }
        (
            [acc[0].max(0.0), acc[1].max(0.0), acc[2].max(0.0)],
            acc[3].clamp(0.0, 1.0),
        )
    }

    /// Composite volumetric fog onto an HDR scene pixel color (`scene * T + inscatter`).
    #[must_use]
    pub fn composite_pixel(&self, uv: Vec2, linear_depth_m: f32, scene_rgb: [f32; 3]) -> [f32; 3] {
        let (inscatter, transmittance) = self.sample_integrated(uv, linear_depth_m);
        [
            scene_rgb[0] * transmittance + inscatter[0],
            scene_rgb[1] * transmittance + inscatter[1],
            scene_rgb[2] * transmittance + inscatter[2],
        ]
    }
}

/// Normalized anisotropic Henyey-Greenstein phase function `P_HG(cos_theta, g)`.
///
/// Integral over the unit sphere `S^2` equals `1.0` for all `g in (-1, 1)`.
/// Here `cos_theta = dot(view_dir, to_light)`.
#[inline]
#[must_use]
pub fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
    let gc = g.clamp(-0.98, 0.98);
    let g2 = gc * gc;
    let denom = (1.0 + g2 - 2.0 * gc * cos_theta.clamp(-1.0, 1.0)).max(1e-4);
    (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
}

#[inline]
fn hash_3d_01(p: Vec3) -> f32 {
    let h = p.dot(Vec3::new(127.1, 311.7, 74.7));
    let s = h.sin() * 43_758.547;
    s - s.floor()
}

#[inline]
fn value_noise_3d(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - f * 2.0);
    let n000 = hash_3d_01(i + Vec3::new(0.0, 0.0, 0.0));
    let n100 = hash_3d_01(i + Vec3::new(1.0, 0.0, 0.0));
    let n010 = hash_3d_01(i + Vec3::new(0.0, 1.0, 0.0));
    let n110 = hash_3d_01(i + Vec3::new(1.0, 1.0, 0.0));
    let n001 = hash_3d_01(i + Vec3::new(0.0, 0.0, 1.0));
    let n101 = hash_3d_01(i + Vec3::new(1.0, 0.0, 1.0));
    let n011 = hash_3d_01(i + Vec3::new(0.0, 1.0, 1.0));
    let n111 = hash_3d_01(i + Vec3::new(1.0, 1.0, 1.0));

    let nx00 = n000 + (n100 - n000) * u.x;
    let nx10 = n010 + (n110 - n010) * u.x;
    let nx01 = n001 + (n101 - n001) * u.x;
    let nx11 = n011 + (n111 - n011) * u.x;
    let nxy0 = nx00 + (nx10 - nx00) * u.y;
    let nxy1 = nx01 + (nx11 - nx01) * u.y;
    nxy0 + (nxy1 - nxy0) * u.z
}

#[inline]
fn froxel_jitter_u32(ix: u32, iy: u32, iz: u32, frame: u32) -> Vec3 {
    let seed = ix
        .wrapping_mul(1_973)
        .wrapping_add(iy.wrapping_mul(9_277))
        .wrapping_add(iz.wrapping_mul(26_699))
        .wrapping_add(frame.wrapping_mul(104_729));
    let mut h1 = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    h1 = ((h1 >> ((h1 >> 28).wrapping_add(4))) ^ h1).wrapping_mul(277_803_737);
    let mut h2 = seed
        .wrapping_add(0x9E37_79B9)
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    h2 = ((h2 >> ((h2 >> 28).wrapping_add(4))) ^ h2).wrapping_mul(277_803_737);
    let mut h3 = seed
        .wrapping_add(0x517C_C1B7)
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    h3 = ((h3 >> ((h3 >> 28).wrapping_add(4))) ^ h3).wrapping_mul(277_803_737);
    const INV24: f32 = 1.0 / 16_777_216.0;
    Vec3::new(
        ((h1 >> 8) as f32) * INV24 - 0.5,
        ((h2 >> 8) as f32) * INV24 - 0.5,
        ((h3 >> 8) as f32) * INV24 - 0.5,
    )
}

#[inline]
fn ray_dir_view_at_uv(uv: Vec2, inv_proj: &Mat4) -> Vec3 {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let p_h = *inv_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let p = if p_h.w.abs() > 1e-7 {
        p_h.truncate() / p_h.w
    } else {
        Vec3::NEG_Z
    };
    p.normalize_or_zero()
}

#[inline]
fn froxel_world_pos(
    uv: Vec2,
    linear_depth_m: f32,
    inv_proj: &Mat4,
    inv_view: &Mat4,
) -> (Vec3, Vec3) {
    let dir_v = ray_dir_view_at_uv(uv, inv_proj);
    let z_scale = linear_depth_m / (-dir_v.z).max(1e-4);
    let view_pos = dir_v * z_scale;
    let world_pos = (*inv_view * Vec4::new(view_pos.x, view_pos.y, view_pos.z, 1.0)).truncate();
    let dir_w = (*inv_view * Vec4::new(dir_v.x, dir_v.y, dir_v.z, 0.0))
        .truncate()
        .normalize_or_zero();
    (world_pos, dir_w)
}

#[inline]
fn smooth_edge_fade(norm_dist: f32, edge_fade: f32) -> f32 {
    if norm_dist > 1.0 {
        return 0.0;
    }
    if edge_fade <= 1e-4 {
        return 1.0;
    }
    let start = (1.0 - edge_fade).max(0.0);
    if norm_dist <= start {
        return 1.0;
    }
    let t = ((1.0 - norm_dist) / (1.0 - start).max(1e-4)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn eval_fog_volume_factor(vol: &GpuFogVolume, world_pos: Vec3) -> f32 {
    let inv_m = Mat4::from_cols_array_2d(&vol.world_to_local);
    let p = (inv_m * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0)).truncate();
    let he = Vec3::new(
        vol.half_extents_and_shape[0],
        vol.half_extents_and_shape[1],
        vol.half_extents_and_shape[2],
    );
    let shape = vol.half_extents_and_shape[3] as u32;
    let edge_fade = vol.emission_and_edge_fade[3];

    let mut factor = match shape {
        0 => {
            // Box
            let q = p.abs() / he;
            let d = q.x.max(q.y).max(q.z);
            smooth_edge_fade(d, edge_fade)
        }
        1 => {
            // Ellipsoid
            let q = p / he;
            smooth_edge_fade(q.length(), edge_fade)
        }
        2 => {
            // Cone: base at y = -he.y, apex at y = +he.y
            let h = (he.y - p.y) / (2.0 * he.y);
            if !(0.0..=1.0).contains(&h) {
                0.0
            } else if h < 1e-4 {
                if (p.x / he.x).hypot(p.z / he.z) < 1e-4 {
                    1.0
                } else {
                    0.0
                }
            } else {
                let r_norm = (p.x / he.x).hypot(p.z / he.z) / h;
                let boundary = r_norm.max(if h > 1.0 - edge_fade {
                    1.0 - (1.0 - h) / edge_fade.max(1e-4)
                } else {
                    0.0
                });
                smooth_edge_fade(boundary, edge_fade)
            }
        }
        _ => {
            // World unbounded height fog
            let height_above = (world_pos.y - vol.falloff_height_g_noise[1]).max(0.0);
            (-height_above * vol.falloff_height_g_noise[0]).exp()
        }
    };

    if factor > 0.0 && vol.falloff_height_g_noise[3] > 1e-4 {
        let n = value_noise_3d(world_pos * vol.noise_freq_and_pad[0]);
        let amp = vol.falloff_height_g_noise[3];
        factor *= (1.0 - amp) + amp * (n * 1.4);
    }

    factor.max(0.0)
}

/// Evaluate 3D Froxel Volumetric Fog (Injection -> Temporal Reprojection -> Analytical Integration) on CPU.
#[must_use]
pub fn evaluate_volumetric_fog_cpu(input: &VolumetricFogInput) -> VolumetricFogOutput {
    let t0 = Instant::now();
    let nx = input.config.grid_dims[0].max(1);
    let ny = input.config.grid_dims[1].max(1);
    let nz = input.config.grid_dims[2].max(1);
    let cell_count = (nx as usize) * (ny as usize) * (nz as usize);

    let gpu_vols: Vec<GpuFogVolume> = input
        .volumes
        .iter()
        .copied()
        .map(FogVolumeDesc::to_gpu)
        .collect();
    let u = input.to_uniforms();

    // Pass 1: Inject FogVolumes + Light Scattering (Henyey-Greenstein)
    let mut raw_scatter = vec![[0.0_f32; 4]; cell_count];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let jitter = if input.config.jitter_strength > 0.0 {
                    froxel_jitter_u32(ix, iy, iz, input.config.frame_index)
                        * input.config.jitter_strength
                } else {
                    Vec3::ZERO
                };
                let uv = Vec2::new(
                    (ix as f32 + 0.5 + jitter.x) / nx as f32,
                    (iy as f32 + 0.5 + jitter.y) / ny as f32,
                );
                let slice_u = ((iz as f32 + 0.5 + jitter.z) / nz as f32).clamp(0.0, 1.0);
                let linear_depth_m = input.config.depth_at_slice_u(slice_u);
                let (world_pos, view_dir) =
                    froxel_world_pos(uv, linear_depth_m, &input.inv_proj_mat, &input.inv_view_mat);

                let mut net_density = 0.0_f32;
                let mut weighted_albedo = Vec3::ZERO;
                let mut pos_weight = 0.0_f32;
                let mut emission = Vec3::ZERO;
                let mut weighted_g = 0.0_f32;

                for vol in &gpu_vols {
                    let f = eval_fog_volume_factor(vol, world_pos);
                    if f <= 0.0 {
                        continue;
                    }
                    let d = vol.albedo_and_density[3] * f;
                    net_density += d;
                    if d > 0.0 {
                        let alb = Vec3::new(
                            vol.albedo_and_density[0],
                            vol.albedo_and_density[1],
                            vol.albedo_and_density[2],
                        );
                        weighted_albedo += alb * d;
                        weighted_g += vol.falloff_height_g_noise[2] * d;
                        pos_weight += d;
                    }
                    emission += Vec3::new(
                        vol.emission_and_edge_fade[0],
                        vol.emission_and_edge_fade[1],
                        vol.emission_and_edge_fade[2],
                    ) * f;
                }

                let sigma_t = net_density.max(0.0);
                let mut inscatter = emission;
                if sigma_t > 1e-6 && pos_weight > 1e-6 {
                    let albedo = weighted_albedo / pos_weight;
                    let g = weighted_g / pos_weight;
                    let sigma_s = albedo * sigma_t;
                    let mut light_accum = Vec3::new(
                        input.config.ambient_light[0].max(0.0),
                        input.config.ambient_light[1].max(0.0),
                        input.config.ambient_light[2].max(0.0),
                    );

                    for l in &input.lights {
                        let ltype = l.position_and_type[3] as u32;
                        let lcol = Vec3::new(
                            l.color_and_energy[0],
                            l.color_and_energy[1],
                            l.color_and_energy[2],
                        ) * l.color_and_energy[3];
                        let (to_light, atten) = if ltype == 0 {
                            let ldir = Vec3::new(
                                l.direction_and_range[0],
                                l.direction_and_range[1],
                                l.direction_and_range[2],
                            )
                            .normalize_or_zero();
                            (-ldir, 1.0_f32)
                        } else {
                            let lpos = Vec3::new(
                                l.position_and_type[0],
                                l.position_and_type[1],
                                l.position_and_type[2],
                            );
                            let delta = lpos - world_pos;
                            let dist = delta.length();
                            let range = l.direction_and_range[3].max(0.1);
                            if dist >= range {
                                (Vec3::Y, 0.0_f32)
                            } else {
                                let ratio = (dist / range).clamp(0.0, 1.0);
                                let win = (1.0 - ratio * ratio).max(0.0);
                                let mut a = (win * win) / (1.0 + dist * dist * 0.25);
                                let to_l = delta / dist.max(1e-5);
                                if ltype == 2 {
                                    let spot_dir = Vec3::new(
                                        l.direction_and_range[0],
                                        l.direction_and_range[1],
                                        l.direction_and_range[2],
                                    )
                                    .normalize_or_zero();
                                    let cos_ang = (-to_l).dot(spot_dir);
                                    let cos_in = l.spot_params[0];
                                    let cos_out = l.spot_params[1];
                                    let cone = ((cos_ang - cos_out) / (cos_in - cos_out).max(1e-4))
                                        .clamp(0.0, 1.0);
                                    a *= cone * cone;
                                }
                                (to_l, a)
                            }
                        };

                        if atten > 0.0 {
                            let cos_theta = view_dir.dot(to_light);
                            let phase = henyey_greenstein_phase(cos_theta, g);
                            light_accum += lcol * (atten * phase);
                        }
                    }

                    inscatter += sigma_s * light_accum;
                }

                let idx =
                    ((iz as usize) * (ny as usize) + (iy as usize)) * (nx as usize) + (ix as usize);
                raw_scatter[idx] = [
                    inscatter.x.max(0.0),
                    inscatter.y.max(0.0),
                    inscatter.z.max(0.0),
                    sigma_t,
                ];
            }
        }
    }

    // Pass 2: Temporal Reprojection
    let mut scatter_froxels = raw_scatter.clone();
    if u.counts_and_flags[2] == 1 {
        let alpha = input.config.temporal_blend.clamp(0.0, 0.96);
        for iz in 0..nz {
            let slice_u = (iz as f32 + 0.5) / nz as f32;
            let linear_depth_m = input.config.depth_at_slice_u(slice_u);
            for iy in 0..ny {
                for ix in 0..nx {
                    let uv =
                        Vec2::new((ix as f32 + 0.5) / nx as f32, (iy as f32 + 0.5) / ny as f32);
                    let (world_pos, _) = froxel_world_pos(
                        uv,
                        linear_depth_m,
                        &input.inv_proj_mat,
                        &input.inv_view_mat,
                    );
                    let prev_clip = input.prev_view_proj_mat
                        * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
                    let idx = ((iz as usize) * (ny as usize) + (iy as usize)) * (nx as usize)
                        + (ix as usize);
                    if prev_clip.w <= 1e-6 {
                        continue;
                    }
                    let prev_ndc = prev_clip.truncate() / prev_clip.w;
                    let prev_uv = Vec2::new(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                    let prev_vpos =
                        input.prev_view_mat * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
                    let prev_z = -prev_vpos.z;
                    if prev_uv.x < 0.0
                        || prev_uv.x >= 1.0
                        || prev_uv.y < 0.0
                        || prev_uv.y >= 1.0
                        || prev_z < input.config.near
                        || prev_z > input.config.far
                    {
                        continue;
                    }

                    let prev_su = input.config.slice_u_at_depth(prev_z);
                    let fx = (prev_uv.x * nx as f32 - 0.5).clamp(0.0, (nx - 1) as f32);
                    let fy = (prev_uv.y * ny as f32 - 0.5).clamp(0.0, (ny - 1) as f32);
                    let fz = (prev_su * nz as f32 - 0.5).clamp(0.0, (nz - 1) as f32);
                    let x0 = fx.floor() as u32;
                    let y0 = fy.floor() as u32;
                    let z0 = fz.floor() as u32;
                    let x1 = (x0 + 1).min(nx - 1);
                    let y1 = (y0 + 1).min(ny - 1);
                    let z1 = (z0 + 1).min(nz - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let tz = fz - z0 as f32;

                    let f_idx = |x: u32, y: u32, z: u32| -> usize {
                        ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize)
                    };
                    let mut hist = [0.0_f32; 4];
                    let corners = [
                        (x0, y0, z0, (1.0 - tx) * (1.0 - ty) * (1.0 - tz)),
                        (x1, y0, z0, tx * (1.0 - ty) * (1.0 - tz)),
                        (x0, y1, z0, (1.0 - tx) * ty * (1.0 - tz)),
                        (x1, y1, z0, tx * ty * (1.0 - tz)),
                        (x0, y0, z1, (1.0 - tx) * (1.0 - ty) * tz),
                        (x1, y0, z1, tx * (1.0 - ty) * tz),
                        (x0, y1, z1, (1.0 - tx) * ty * tz),
                        (x1, y1, z1, tx * ty * tz),
                    ];
                    for (cx, cy, cz, w) in corners {
                        let s = input.prev_scatter_froxels[f_idx(cx, cy, cz)];
                        for c in 0..4 {
                            hist[c] += s[c] * w;
                        }
                    }

                    let cur = raw_scatter[idx];
                    for c in 0..4 {
                        scatter_froxels[idx][c] =
                            (cur[c] * (1.0 - alpha) + hist[c] * alpha).max(0.0);
                    }
                }
            }
        }
    }

    // Pass 3: Analytical Front-to-Back Beer-Lambert Transmittance Raymarch
    let mut integrated_froxels = vec![[0.0_f32, 0.0, 0.0, 1.0]; cell_count];
    for iy in 0..ny {
        for ix in 0..nx {
            let uv = Vec2::new((ix as f32 + 0.5) / nx as f32, (iy as f32 + 0.5) / ny as f32);
            let ray_dir_v = ray_dir_view_at_uv(uv, &input.inv_proj_mat);
            let sec_theta = 1.0 / (-ray_dir_v.z).max(1e-4);

            let mut accum_rad = Vec3::ZERO;
            let mut accum_trans = 1.0_f32;
            let mut prev_z = input.config.depth_at_slice_u(0.0);

            for iz in 0..nz {
                let next_z = input.config.depth_at_slice_u((iz as f32 + 1.0) / nz as f32);
                let ds = (next_z - prev_z).max(0.0) * sec_theta;
                prev_z = next_z;

                let idx =
                    ((iz as usize) * (ny as usize) + (iy as usize)) * (nx as usize) + (ix as usize);
                let frox = scatter_froxels[idx];
                let s = Vec3::new(frox[0], frox[1], frox[2]);
                let sigma_t = frox[3].max(0.0);
                let tau = sigma_t * ds;
                let slice_trans = (-tau).exp();
                let s_int = if tau > 1e-4 {
                    s * ((1.0 - slice_trans) / sigma_t)
                } else {
                    s * (ds * (1.0 - 0.5 * tau))
                };

                accum_rad += s_int * accum_trans;
                accum_trans *= slice_trans;
                integrated_froxels[idx] = [
                    accum_rad.x.max(0.0),
                    accum_rad.y.max(0.0),
                    accum_rad.z.max(0.0),
                    accum_trans.clamp(0.0, 1.0),
                ];
            }
        }
    }

    VolumetricFogOutput {
        grid_dims: [nx, ny, nz],
        near: input.config.near.max(1e-3),
        far: input.config.far.max(input.config.near + 0.1),
        depth_power: input.config.depth_power.clamp(0.5, 4.0),
        scatter_froxels,
        integrated_froxels,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

/// Reusable cached GPU runner for 3-pass Froxel Volumetric Fog (0 GPU allocs in steady state).
#[derive(Debug)]
pub(crate) struct VolumetricFogGpuRunner {
    bgl: wgpu::BindGroupLayout,
    inject_pipe: wgpu::ComputePipeline,
    reproject_pipe: wgpu::ComputePipeline,
    integrate_pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    volumes_scratch: Vec<GpuFogVolume>,
    prev_scratch: Vec<[f32; 4]>,
}

impl VolumetricFogGpuRunner {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "volumetric_fog_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let mut pipes = create_compute_pipelines(
            device,
            "volumetric_fog_wgsl",
            VOLUMETRIC_FOG_WGSL,
            &bgl,
            &[
                "cs_fog_inject",
                "cs_fog_temporal_reproject",
                "cs_fog_raymarch_integrate",
            ],
            cache,
        );
        let integrate_pipe = pipes.pop().expect("integrate");
        let reproject_pipe = pipes.pop().expect("reproject");
        let inject_pipe = pipes.pop().expect("inject");
        Self {
            bgl,
            inject_pipe,
            reproject_pipe,
            integrate_pipe,
            pool: GpuBufferPool::new(),
            volumes_scratch: Vec::new(),
            prev_scratch: Vec::new(),
        }
    }

    pub(crate) fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    pub(crate) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &VolumetricFogInput,
    ) -> Result<VolumetricFogOutput, RenderHardwareError> {
        let t0 = Instant::now();
        let [nx, ny, nz] = [
            input.config.grid_dims[0].max(1),
            input.config.grid_dims[1].max(1),
            input.config.grid_dims[2].max(1),
        ];
        let cell_count = (nx as usize) * (ny as usize) * (nz as usize);
        let uniforms = input.to_uniforms();

        self.volumes_scratch.clear();
        if input.volumes.is_empty() {
            self.volumes_scratch.push(
                FogVolumeDesc {
                    density: 0.0,
                    ..Default::default()
                }
                .to_gpu(),
            );
        } else {
            self.volumes_scratch
                .extend(input.volumes.iter().copied().map(FogVolumeDesc::to_gpu));
        }

        let dummy_light = [FogLightDesc::directional(Vec3::NEG_Y, [0.0; 3], 0.0)];
        let lights_slice: &[FogLightDesc] = if input.lights.is_empty() {
            &dummy_light
        } else {
            &input.lights
        };

        self.prev_scratch.clear();
        self.prev_scratch.resize(cell_count, [0.0_f32; 4]);
        let copy_prev = cell_count.min(input.prev_scatter_froxels.len());
        self.prev_scratch[..copy_prev].copy_from_slice(&input.prev_scatter_froxels[..copy_prev]);

        let froxel_bytes = (cell_count * std::mem::size_of::<[f32; 4]>()).max(16) as u64;
        self.pool.write_pod(
            device,
            queue,
            "fog_u",
            &uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "fog_vol",
            &self.volumes_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "fog_light",
            lights_slice,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "fog_prev",
            &self.prev_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool
            .ensure_storage(device, "fog_raw", froxel_bytes, wgpu::BufferUsages::empty());
        self.pool.ensure_storage(
            device,
            "fog_scatter",
            froxel_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "fog_int",
            froxel_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool
            .ensure_readback(device, "fog_rb_scatter", froxel_bytes);
        self.pool
            .ensure_readback(device, "fog_rb_int", froxel_bytes);

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "fog_bg",
            &self.bgl,
            &[
                "fog_u",
                "fog_vol",
                "fog_light",
                "fog_prev",
                "fog_raw",
                "fog_scatter",
                "fog_int",
            ],
        );
        let bg = self.pool.bind_group("fog_bg");

        let copy_bytes = (cell_count * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut enc = ComputeEncoderHelper::new(device, "volumetric_fog_enc");
        enc.dispatch(
            "cs_fog_inject_pass",
            &self.inject_pipe,
            bg,
            [nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4)],
        );
        enc.dispatch(
            "cs_fog_temporal_reproject_pass",
            &self.reproject_pipe,
            bg,
            [nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4)],
        );
        enc.dispatch(
            "cs_fog_raymarch_integrate_pass",
            &self.integrate_pipe,
            bg,
            [nx.div_ceil(8), ny.div_ceil(8), 1],
        );
        enc.copy_buf(
            self.pool.buffer("fog_scatter"),
            self.pool.buffer("fog_rb_scatter"),
            copy_bytes,
        );
        enc.copy_buf(
            self.pool.buffer("fog_int"),
            self.pool.buffer("fog_rb_int"),
            copy_bytes,
        );
        enc.submit(queue);

        let rb_sc = self.pool.buffer("fog_rb_scatter");
        let rb_in = self.pool.buffer("fog_rb_int");
        map_and_wait_read_buffers(device, &[rb_sc, rb_in])?;
        let mut scatter_froxels = Vec::with_capacity(cell_count);
        let mut integrated_froxels = Vec::with_capacity(cell_count);
        copy_mapped_pod_into(rb_sc, cell_count, &mut scatter_froxels)?;
        copy_mapped_pod_into(rb_in, cell_count, &mut integrated_froxels)?;

        Ok(VolumetricFogOutput {
            grid_dims: [nx, ny, nz],
            near: input.config.near.max(1e-3),
            far: input.config.far.max(input.config.near + 0.1),
            depth_power: input.config.depth_power.clamp(0.5, 4.0),
            scatter_froxels,
            integrated_froxels,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

/// Execute the 3-pass Froxel Volumetric Fog compute pipeline (`VOLUMETRIC_FOG_WGSL`) on a live `wgpu::Device`.
///
/// Falls back cleanly to [`evaluate_volumetric_fog_cpu`] if no hardware device is available.
pub fn evaluate_volumetric_fog_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    input: &VolumetricFogInput,
) -> Result<VolumetricFogOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(evaluate_volumetric_fog_cpu(input));
    };
    VolumetricFogGpuRunner::new(device, None).run(device, queue, input)
}

/// Unified 3-pass WGSL compute shader for Froxel Volumetric Fog (`cs_fog_inject`,
/// `cs_fog_temporal_reproject`, and `cs_fog_raymarch_integrate`).
pub const VOLUMETRIC_FOG_WGSL: &str = r#"
struct FogUniforms {
    inv_view_mat: mat4x4<f32>,
    inv_proj_mat: mat4x4<f32>,
    prev_view_mat: mat4x4<f32>,
    prev_view_proj_mat: mat4x4<f32>,
    grid_dims_and_frame: vec4<u32>,
    counts_and_flags: vec4<u32>,
    camera_pos_and_near: vec4<f32>,
    depth_and_temporal: vec4<f32>,
    ambient_and_pad: vec4<f32>,
};

struct GpuFogVolume {
    world_to_local: mat4x4<f32>,
    half_extents_and_shape: vec4<f32>,
    albedo_and_density: vec4<f32>,
    emission_and_edge_fade: vec4<f32>,
    falloff_height_g_noise: vec4<f32>,
    noise_freq_and_pad: vec4<f32>,
};

struct FogLightDesc {
    position_and_type: vec4<f32>,
    direction_and_range: vec4<f32>,
    color_and_energy: vec4<f32>,
    spot_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FogUniforms;
@group(0) @binding(1) var<storage, read> volumes: array<GpuFogVolume>;
@group(0) @binding(2) var<storage, read> lights: array<FogLightDesc>;
@group(0) @binding(3) var<storage, read> prev_froxels: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> raw_froxels: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> scatter_froxels: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> integrated_froxels: array<vec4<f32>>;

const PI_F: f32 = 3.14159265359;

fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
    let gc = clamp(g, -0.98, 0.98);
    let g2 = gc * gc;
    let denom = max(1.0 + g2 - 2.0 * gc * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (4.0 * PI_F * denom * sqrt(denom));
}

fn depth_at_slice_u(su: f32) -> f32 {
    let near = u.camera_pos_and_near.w;
    let far = u.depth_and_temporal.x;
    let p = u.depth_and_temporal.y;
    return near + (far - near) * pow(clamp(su, 0.0, 1.0), p);
}

fn slice_u_at_depth(z_m: f32) -> f32 {
    let near = u.camera_pos_and_near.w;
    let far = u.depth_and_temporal.x;
    let p = u.depth_and_temporal.y;
    let t = clamp((z_m - near) / (far - near), 0.0, 1.0);
    return pow(t, 1.0 / p);
}

fn hash_3d_01(p: vec3<f32>) -> f32 {
    let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
    return fract(sin(h) * 43758.547);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (vec3<f32>(3.0) - f * 2.0);
    let n000 = hash_3d_01(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash_3d_01(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash_3d_01(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash_3d_01(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash_3d_01(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash_3d_01(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash_3d_01(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash_3d_01(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, w.x);
    let nx10 = mix(n010, n110, w.x);
    let nx01 = mix(n001, n101, w.x);
    let nx11 = mix(n011, n111, w.x);
    return mix(mix(nx00, nx10, w.y), mix(nx01, nx11, w.y), w.z);
}

fn froxel_jitter(ix: u32, iy: u32, iz: u32, frame: u32) -> vec3<f32> {
    let seed = ix * 1973u + iy * 9277u + iz * 26699u + frame * 104729u;
    var h1 = seed * 747796405u + 2891336453u;
    h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
    var h2 = (seed + 0x9E3779B9u) * 747796405u + 2891336453u;
    h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
    var h3 = (seed + 0x517CC1B7u) * 747796405u + 2891336453u;
    h3 = ((h3 >> ((h3 >> 28u) + 4u)) ^ h3) * 277803737u;
    let inv24 = 1.0 / 16777216.0;
    return vec3<f32>(
        f32(h1 >> 8u) * inv24 - 0.5,
        f32(h2 >> 8u) * inv24 - 0.5,
        f32(h3 >> 8u) * inv24 - 0.5
    );
}

fn ray_dir_view_at_uv(uv: vec2<f32>) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let p_h = u.inv_proj_mat * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    var p = vec3<f32>(0.0, 0.0, -1.0);
    if abs(p_h.w) > 1e-7 {
        p = p_h.xyz / p_h.w;
    }
    return normalize(p);
}

fn smooth_edge_fade(norm_dist: f32, edge_fade: f32) -> f32 {
    if norm_dist > 1.0 {
        return 0.0;
    }
    if edge_fade <= 1e-4 {
        return 1.0;
    }
    let start = max(1.0 - edge_fade, 0.0);
    if norm_dist <= start {
        return 1.0;
    }
    let t = clamp((1.0 - norm_dist) / max(1.0 - start, 1e-4), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn eval_volume_factor(vol: GpuFogVolume, world_pos: vec3<f32>) -> f32 {
    let p = (vol.world_to_local * vec4<f32>(world_pos, 1.0)).xyz;
    let he = vol.half_extents_and_shape.xyz;
    let shape = u32(vol.half_extents_and_shape.w);
    let edge_fade = vol.emission_and_edge_fade.w;

    var factor = 0.0;
    if shape == 0u {
        let q = abs(p) / he;
        factor = smooth_edge_fade(max(q.x, max(q.y, q.z)), edge_fade);
    } else if shape == 1u {
        factor = smooth_edge_fade(length(p / he), edge_fade);
    } else if shape == 2u {
        let h = (he.y - p.y) / (2.0 * he.y);
        if h >= 0.0 && h <= 1.0 {
            if h < 1e-4 {
                if length(vec2<f32>(p.x / he.x, p.z / he.z)) < 1e-4 {
                    factor = 1.0;
                }
            } else {
                let r_norm = length(vec2<f32>(p.x / he.x, p.z / he.z)) / h;
                var cap = 0.0;
                if h > 1.0 - edge_fade {
                    cap = 1.0 - (1.0 - h) / max(edge_fade, 1e-4);
                }
                factor = smooth_edge_fade(max(r_norm, cap), edge_fade);
            }
        }
    } else {
        let height_above = max(world_pos.y - vol.falloff_height_g_noise.y, 0.0);
        factor = exp(-height_above * vol.falloff_height_g_noise.x);
    }

    let noise_amp = vol.falloff_height_g_noise.w;
    if factor > 0.0 && noise_amp > 1e-4 {
        let n = value_noise_3d(world_pos * vol.noise_freq_and_pad.x);
        factor *= (1.0 - noise_amp) + noise_amp * (n * 1.4);
    }
    return max(factor, 0.0);
}

fn froxel_index(ix: u32, iy: u32, iz: u32) -> u32 {
    let nx = u.grid_dims_and_frame.x;
    let ny = u.grid_dims_and_frame.y;
    return (iz * ny + iy) * nx + ix;
}

@compute @workgroup_size(4, 4, 4)
fn cs_fog_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u.grid_dims_and_frame.x;
    let ny = u.grid_dims_and_frame.y;
    let nz = u.grid_dims_and_frame.z;
    if gid.x >= nx || gid.y >= ny || gid.z >= nz {
        return;
    }

    let jitter_amp = u.depth_and_temporal.w;
    var jitter = vec3<f32>(0.0);
    if jitter_amp > 0.0 {
        jitter = froxel_jitter(gid.x, gid.y, gid.z, u.grid_dims_and_frame.w) * jitter_amp;
    }
    let uv = vec2<f32>((f32(gid.x) + 0.5 + jitter.x) / f32(nx), (f32(gid.y) + 0.5 + jitter.y) / f32(ny));
    let su = clamp((f32(gid.z) + 0.5 + jitter.z) / f32(nz), 0.0, 1.0);
    let linear_depth = depth_at_slice_u(su);

    let dir_v = ray_dir_view_at_uv(uv);
    let view_pos = dir_v * (linear_depth / max(-dir_v.z, 1e-4));
    let world_pos = (u.inv_view_mat * vec4<f32>(view_pos, 1.0)).xyz;
    let view_dir = normalize((u.inv_view_mat * vec4<f32>(dir_v, 0.0)).xyz);

    var net_density = 0.0;
    var weighted_albedo = vec3<f32>(0.0);
    var pos_weight = 0.0;
    var emission = vec3<f32>(0.0);
    var weighted_g = 0.0;

    let vol_count = u.counts_and_flags.x;
    for (var vi = 0u; vi < vol_count; vi = vi + 1u) {
        let vol = volumes[vi];
        let f = eval_volume_factor(vol, world_pos);
        if f <= 0.0 {
            continue;
        }
        let d = vol.albedo_and_density.w * f;
        net_density += d;
        if d > 0.0 {
            weighted_albedo += vol.albedo_and_density.xyz * d;
            weighted_g += vol.falloff_height_g_noise.z * d;
            pos_weight += d;
        }
        emission += vol.emission_and_edge_fade.xyz * f;
    }

    let sigma_t = max(net_density, 0.0);
    var inscatter = emission;
    if sigma_t > 1e-6 && pos_weight > 1e-6 {
        let albedo = weighted_albedo / pos_weight;
        let g = weighted_g / pos_weight;
        let sigma_s = albedo * sigma_t;
        var light_accum = u.ambient_and_pad.xyz;

        let light_count = u.counts_and_flags.y;
        for (var li = 0u; li < light_count; li = li + 1u) {
            let l = lights[li];
            let ltype = u32(l.position_and_type.w);
            let lcol = l.color_and_energy.xyz * l.color_and_energy.w;
            var to_light = vec3<f32>(0.0, 1.0, 0.0);
            var atten = 0.0;
            if ltype == 0u {
                to_light = -normalize(l.direction_and_range.xyz);
                atten = 1.0;
            } else {
                let delta = l.position_and_type.xyz - world_pos;
                let dist = length(delta);
                let rng = max(l.direction_and_range.w, 0.1);
                if dist < rng {
                    let ratio = clamp(dist / rng, 0.0, 1.0);
                    let win = max(1.0 - ratio * ratio, 0.0);
                    atten = (win * win) / (1.0 + dist * dist * 0.25);
                    to_light = delta / max(dist, 1e-5);
                    if ltype == 2u {
                        let sdir = normalize(l.direction_and_range.xyz);
                        let cos_ang = dot(-to_light, sdir);
                        let cone = clamp((cos_ang - l.spot_params.y) / max(l.spot_params.x - l.spot_params.y, 1e-4), 0.0, 1.0);
                        atten *= cone * cone;
                    }
                }
            }
            if atten > 0.0 {
                let phase = henyey_greenstein_phase(dot(view_dir, to_light), g);
                light_accum += lcol * (atten * phase);
            }
        }
        inscatter += sigma_s * light_accum;
    }

    raw_froxels[froxel_index(gid.x, gid.y, gid.z)] = vec4<f32>(max(inscatter, vec3<f32>(0.0)), sigma_t);
}

@compute @workgroup_size(4, 4, 4)
fn cs_fog_temporal_reproject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u.grid_dims_and_frame.x;
    let ny = u.grid_dims_and_frame.y;
    let nz = u.grid_dims_and_frame.z;
    if gid.x >= nx || gid.y >= ny || gid.z >= nz {
        return;
    }
    let idx = froxel_index(gid.x, gid.y, gid.z);
    let cur = raw_froxels[idx];
    if u.counts_and_flags.z == 0u {
        scatter_froxels[idx] = cur;
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(nx), (f32(gid.y) + 0.5) / f32(ny));
    let su = (f32(gid.z) + 0.5) / f32(nz);
    let linear_depth = depth_at_slice_u(su);
    let dir_v = ray_dir_view_at_uv(uv);
    let view_pos = dir_v * (linear_depth / max(-dir_v.z, 1e-4));
    let world_pos = (u.inv_view_mat * vec4<f32>(view_pos, 1.0)).xyz;

    let prev_clip = u.prev_view_proj_mat * vec4<f32>(world_pos, 1.0);
    if prev_clip.w <= 1e-6 {
        scatter_froxels[idx] = cur;
        return;
    }
    let prev_ndc = prev_clip.xyz / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let prev_z = -(u.prev_view_mat * vec4<f32>(world_pos, 1.0)).z;
    let near = u.camera_pos_and_near.w;
    let far = u.depth_and_temporal.x;
    if prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0 || prev_z < near || prev_z > far {
        scatter_froxels[idx] = cur;
        return;
    }

    let prev_su = slice_u_at_depth(prev_z);
    let fx = clamp(prev_uv.x * f32(nx) - 0.5, 0.0, f32(nx - 1u));
    let fy = clamp(prev_uv.y * f32(ny) - 0.5, 0.0, f32(ny - 1u));
    let fz = clamp(prev_su * f32(nz) - 0.5, 0.0, f32(nz - 1u));

    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let z0 = u32(floor(fz));
    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let c000 = prev_froxels[froxel_index(x0, y0, z0)];
    let c100 = prev_froxels[froxel_index(x1, y0, z0)];
    let c010 = prev_froxels[froxel_index(x0, y1, z0)];
    let c110 = prev_froxels[froxel_index(x1, y1, z0)];
    let c001 = prev_froxels[froxel_index(x0, y0, z1)];
    let c101 = prev_froxels[froxel_index(x1, y0, z1)];
    let c011 = prev_froxels[froxel_index(x0, y1, z1)];
    let c111 = prev_froxels[froxel_index(x1, y1, z1)];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    let hist = mix(c0, c1, tz);

    let alpha = u.depth_and_temporal.z;
    scatter_froxels[idx] = max(mix(cur, hist, alpha), vec4<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_fog_raymarch_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u.grid_dims_and_frame.x;
    let ny = u.grid_dims_and_frame.y;
    let nz = u.grid_dims_and_frame.z;
    if gid.x >= nx || gid.y >= ny {
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(nx), (f32(gid.y) + 0.5) / f32(ny));
    let dir_v = ray_dir_view_at_uv(uv);
    let sec_theta = 1.0 / max(-dir_v.z, 1e-4);

    var accum_rad = vec3<f32>(0.0);
    var accum_trans = 1.0;
    var prev_z = depth_at_slice_u(0.0);

    for (var iz = 0u; iz < nz; iz = iz + 1u) {
        let next_z = depth_at_slice_u(f32(iz + 1u) / f32(nz));
        let ds = max(next_z - prev_z, 0.0) * sec_theta;
        prev_z = next_z;

        let idx = froxel_index(gid.x, gid.y, iz);
        let frox = scatter_froxels[idx];
        let s = frox.xyz;
        let sigma_t = max(frox.w, 0.0);
        let tau = sigma_t * ds;
        let slice_trans = exp(-tau);
        var s_int = vec3<f32>(0.0);
        if tau > 1e-4 {
            s_int = s * ((1.0 - slice_trans) / sigma_t);
        } else {
            s_int = s * (ds * (1.0 - 0.5 * tau));
        }

        accum_rad += s_int * accum_trans;
        accum_trans *= slice_trans;
        integrated_froxels[idx] = vec4<f32>(max(accum_rad, vec3<f32>(0.0)), clamp(accum_trans, 0.0, 1.0));
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn henyey_greenstein_phase_is_normalized_over_sphere() {
        // Numerical Gauss-Legendre / uniform Riemann check over cos_theta in [-1, 1]
        // Integral of P_HG(cos_theta, g) * 2*PI d(cos_theta) == 1.0
        let steps = 4096;
        let d_mu = 2.0 / steps as f32;
        for g in [-0.75_f32, 0.0, 0.65, 0.9] {
            let mut integral = 0.0_f32;
            for i in 0..steps {
                let mu = -1.0 + (i as f32 + 0.5) * d_mu;
                integral += 2.0 * PI * henyey_greenstein_phase(mu, g) * d_mu;
            }
            assert!(
                (integral - 1.0).abs() < 1e-3,
                "HG phase integral over S^2 must equal 1.0 for g={g}, got {integral}"
            );
        }
        // Forward peak > backward scatter for g > 0
        assert!(henyey_greenstein_phase(1.0, 0.7) > henyey_greenstein_phase(-1.0, 0.7) * 20.0);
    }

    #[test]
    fn beer_lambert_uniform_fog_analytical_transmittance_and_shapes() {
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.25;
        cam.far = 100.0;
        cam.look_at(Vec3::new(0.0, 0.0, -10.0), Vec3::Y);

        let cfg = FroxelGridConfig {
            grid_dims: [12, 8, 24],
            near: 0.25,
            far: 40.25,
            depth_power: 1.0,
            ambient_light: [0.2, 0.2, 0.2],
            temporal_blend: 0.0,
            frame_index: 0,
            jitter_strength: 0.0,
        };
        let mut input = VolumetricFogInput::from_camera(&cam, cfg);
        let sigma_t = 0.08_f32;
        input.volumes.push(FogVolumeDesc::world(
            sigma_t,
            [0.8, 0.85, 0.9],
            0.0,
            0.0, // uniform height
            0.5,
        ));
        input.lights.push(FogLightDesc::directional(
            Vec3::new(0.0, -0.3, -0.95),
            [1.0, 0.95, 0.8],
            2.0,
        ));

        let out = evaluate_volumetric_fog_cpu(&input);
        let (_, trans_center) = out.sample_integrated(Vec2::new(0.5, 0.5), 40.25);
        let expected_trans = (-sigma_t * 40.0).exp();
        assert!(
            (trans_center - expected_trans).abs() < 0.02,
            "uniform fog transmittance must follow Beer-Lambert exp(-sigma_t*d): got {trans_center}, expected {expected_trans}"
        );

        // Box + Ellipsoid + Cone + subtractive carving volume
        let mut shaped = VolumetricFogInput::from_camera(
            &cam,
            FroxelGridConfig {
                grid_dims: [16, 12, 16],
                near: 0.5,
                far: 30.0,
                jitter_strength: 0.0,
                temporal_blend: 0.0,
                ..Default::default()
            },
        );
        shaped.volumes.push(FogVolumeDesc::box_volume(
            Vec3::new(-4.0, 0.0, -10.0),
            Vec3::splat(2.0),
            0.25,
            [0.8, 0.8, 0.9],
        ));
        shaped.volumes.push(FogVolumeDesc::ellipsoid(
            Vec3::new(0.0, 0.0, -10.0),
            Vec3::splat(2.0),
            0.25,
            [0.9, 0.6, 0.4],
        ));
        shaped.volumes.push(FogVolumeDesc::cone(
            Vec3::new(4.0, 0.0, -10.0),
            Vec3::new(2.0, 2.0, 2.0),
            0.25,
            [0.5, 0.9, 0.8],
        ));
        // Negative density clearing inside ellipsoid -> clamped >= 0
        shaped.volumes.push(FogVolumeDesc::ellipsoid(
            Vec3::new(0.0, 0.0, -10.0),
            Vec3::splat(0.75),
            -1.0,
            [1.0, 1.0, 1.0],
        ));
        let shaped_out = evaluate_volumetric_fog_cpu(&shaped);
        for v in &shaped_out.scatter_froxels {
            assert!(
                v[3] >= 0.0,
                "net extinction must stay non-negative after subtractive volume"
            );
        }
        let (_, t_mid) = shaped_out.sample_integrated(Vec2::new(0.5, 0.5), 25.0);
        assert!(
            t_mid < 0.99,
            "center ellipsoid must attenuate transmittance: got {t_mid}"
        );
    }

    #[test]
    fn wgsl_volumetric_fog_validates_and_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 6.0), 60.0, 16.0 / 9.0);
        cam.near = 0.25;
        cam.far = 60.0;
        cam.look_at(Vec3::new(0.0, 1.0, -5.0), Vec3::Y);

        let cfg = FroxelGridConfig {
            grid_dims: [16, 12, 16],
            near: 0.25,
            far: 50.0,
            depth_power: 2.0,
            ambient_light: [0.1, 0.12, 0.15],
            temporal_blend: 0.75,
            frame_index: 1,
            jitter_strength: 0.5,
        };
        let mut input = VolumetricFogInput::from_camera(&cam, cfg);
        input.volumes.push(FogVolumeDesc::world(
            0.03,
            [0.75, 0.85, 0.95],
            0.0,
            0.15,
            0.65,
        ));
        input.volumes.push(FogVolumeDesc::cone(
            Vec3::new(0.0, 1.0, -4.0),
            Vec3::new(2.5, 3.0, 2.5),
            0.18,
            [1.0, 0.85, 0.6],
        ));
        let mut box_vol = FogVolumeDesc::box_volume(
            Vec3::new(1.5, 1.0, -3.5),
            Vec3::new(1.2, 1.0, 1.2),
            0.12,
            [0.9, 0.9, 0.9],
        );
        box_vol.transform = Mat4::from_rotation_translation(
            bevy_math::Quat::from_rotation_y(0.45),
            Vec3::new(1.5, 1.0, -3.5),
        );
        input.volumes.push(box_vol);
        input.lights.push(FogLightDesc::spot(
            Vec3::new(0.0, 4.5, -4.0),
            Vec3::NEG_Y,
            18.0,
            0.25,
            0.65,
            [1.0, 0.85, 0.55],
            8.0,
        ));
        input.prev_scatter_froxels = vec![[0.02, 0.02, 0.03, 0.05]; cfg.cell_count()];

        let cpu_out = evaluate_volumetric_fog_cpu(&input);
        let gpu_out =
            evaluate_volumetric_fog_gpu(Some(&gpu), &input).expect("GPU volumetric fog dispatch");
        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        let mut max_scat_err = 0.0_f32;
        let mut max_int_err = 0.0_f32;
        for i in 0..cpu_out.scatter_froxels.len() {
            for ch in 0..4 {
                assert!(gpu_out.integrated_froxels[i][ch].is_finite());
                max_scat_err = max_scat_err
                    .max((cpu_out.scatter_froxels[i][ch] - gpu_out.scatter_froxels[i][ch]).abs());
                max_int_err = max_int_err.max(
                    (cpu_out.integrated_froxels[i][ch] - gpu_out.integrated_froxels[i][ch]).abs(),
                );
            }
            let t = gpu_out.integrated_froxels[i][3];
            assert!((0.0..=1.0).contains(&t), "transmittance out of [0,1]: {t}");
        }
        assert!(max_scat_err < 1e-3, "scatter parity err={max_scat_err}");
        assert!(max_int_err < 1e-3, "integrated parity err={max_int_err}");

        let composited = gpu_out.composite_pixel(Vec2::new(0.5, 0.5), 20.0, [1.0, 1.0, 1.0]);
        assert!(composited.iter().all(|c| c.is_finite() && *c >= 0.0));
    }
}
