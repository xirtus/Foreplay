// SPDX-License-Identifier: MPL-2.0
//! Clustered PBR Decals (OBB Projection, 15-Axis SAT Cluster Binning & WGSL Evaluator) (`MPL-2.0`).
//!
//! `Mirrors Decal / RendererRD::ClusteredDecals`
//! (`scene/3d/decal.cpp`, `servers/rendering/renderer_rd/cluster_builder_rd.cpp`,
//! `servers/rendering/renderer_rd/shaders/forward_clustered/scene_shader_forward_clustered.glsl`).
//!
//! Implements a two-stage GPU-first clustered decal pipeline:
//! 1. **3D Frustum Cluster Binning (`cs_bin_decals_clusters`):**
//!    Partitions the view frustum into `[cx, cy, cz]` exponential-depth clusters and bins
//!    decal Oriented Bounding Boxes (OBBs) via **exact 15-axis Separating Axis Theorem (SAT)**
//!    in view space—eliminating false cluster fills on rotated or thin decals.
//! 2. **Clustered PBR Decal Evaluation (`cs_evaluate_clustered_decals`):**
//!    Shades each surface pixel strictly over decals assigned to its cluster, applying
//!    Godot-compatible `-Y` OBB projection, `upper_fade` / `lower_fade`, cosine `angle_fade`,
//!    `distance_fade`, layer `cull_mask`, `modulate`, Reoriented Normal Mapping (`RNM`) blend,
//!    ORM (`ao`, `roughness`, `metallic`) blend, and HDR `emission`.

use std::time::Instant;

use crate::PerspectiveCamera3D;
use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuAllocMetrics, GpuBufferPool, copy_mapped_pod_into,
    create_compute_bgl, create_compute_pipelines, map_and_wait_read_buffers,
    smoothstep as smoothstep_f32,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

const SKY_DEPTH_THRESHOLD: f32 = 0.99999;

/// PBR decal volume projecting along local `-Y` onto intersecting geometry.
///
/// `Mirrors Decal (scene/3d/decal.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrDecalDesc {
    /// World-space center position.
    pub position: Vec3,
    /// World-space orientation (projection axis is local `-Y`, surface normal alignment is `+Y`).
    pub rotation: Quat,
    /// Full box extents `[width, height, depth]` in meters (half-extents = `size * 0.5`).
    pub size: Vec3,
    /// Base albedo RGBA (`alpha` scales decal opacity).
    pub albedo: [f32; 4],
    /// Blend weight `[0.0, 1.0]` for albedo replacement.
    pub albedo_mix: f32,
    /// Tangent/decal-space perturbation normal (`[0.0, 0.0, 1.0]` = unperturbed).
    pub normal_tangent: [f32; 3],
    /// Blend weight `[0.0, 1.0]` for normal perturbation.
    pub normal_mix: f32,
    /// `[ambient_occlusion, roughness, metallic]` override channels in `[0.0, 1.0]`.
    pub orm: [f32; 3],
    /// Blend weight `[0.0, 1.0]` for ORM (`ao`, `roughness`, `metallic`).
    pub orm_mix: f32,
    /// Linear HDR emission RGB.
    pub emission: [f32; 3],
    /// Multiplicative HDR emission energy scale.
    pub emission_energy: f32,
    /// Overall color and alpha tint multiplier.
    pub modulate: [f32; 4],
    /// Soft fade along upper `+Y` half of the decal box (`>= 0.0`).
    pub upper_fade: f32,
    /// Soft fade along lower `-Y` half of the decal box (`>= 0.0`).
    pub lower_fade: f32,
    /// Cosine threshold `[0.0, 0.99]` fading decals on surfaces angled away from `+Y`.
    pub angle_fade: f32,
    /// Camera distance where distance fade begins (meters, `<= 0.0` disables).
    pub distance_fade_begin: f32,
    /// Distance fade transition length in meters.
    pub distance_fade_length: f32,
    /// Visibility layer mask matched against surface `layer_mask`.
    pub cull_mask: u32,
    /// Optional UV sub-rect `[u0, v0, u1, v1]` in [`DecalTextureAtlas`].
    pub uv_rect: [f32; 4],
    /// Index of atlas texture layer (`-1` uses solid constant PBR fields directly).
    pub atlas_layer: i32,
}

impl Default for PbrDecalDesc {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            size: Vec3::splat(2.0),
            albedo: [1.0, 1.0, 1.0, 1.0],
            albedo_mix: 1.0,
            normal_tangent: [0.0, 0.0, 1.0],
            normal_mix: 0.0,
            orm: [1.0, 0.5, 0.0],
            orm_mix: 0.0,
            emission: [0.0, 0.0, 0.0],
            emission_energy: 0.0,
            modulate: [1.0, 1.0, 1.0, 1.0],
            upper_fade: 0.3,
            lower_fade: 0.3,
            angle_fade: 0.0,
            distance_fade_begin: 0.0,
            distance_fade_length: 10.0,
            cull_mask: 0xFFFF_FFFF,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            atlas_layer: -1,
        }
    }
}

impl PbrDecalDesc {
    /// Construct a decal centered at `position` with `size` and albedo color.
    #[must_use]
    pub fn new(position: Vec3, size: Vec3, albedo: [f32; 4]) -> Self {
        Self {
            position,
            size: size.max(Vec3::splat(1e-3)),
            albedo,
            ..Default::default()
        }
    }

    /// World-to-local matrix mapping world positions into the normalized `[-1, 1]^3` OBB cube.
    #[must_use]
    pub fn world_to_local(&self) -> Mat4 {
        self.local_to_world().inverse()
    }

    /// Local-to-world matrix mapping normalized `[-1, 1]^3` OBB cube to world space.
    #[must_use]
    pub fn local_to_world(&self) -> Mat4 {
        let half = (self.size * 0.5).max(Vec3::splat(1e-3));
        Mat4::from_scale_rotation_translation(half, self.rotation.normalize(), self.position)
    }

    fn to_gpu(self) -> GpuPbrDecal {
        let l2w = self.local_to_world();
        let w2l = l2w.inverse();
        let decal_up = (self.rotation.normalize() * Vec3::Y).normalize_or_zero();
        let tangent_x = (self.rotation.normalize() * Vec3::X).normalize_or_zero();
        let bitangent_z = (self.rotation.normalize() * Vec3::Z).normalize_or_zero();
        GpuPbrDecal {
            world_to_local: w2l.to_cols_array_2d(),
            local_to_world: l2w.to_cols_array_2d(),
            albedo: self.albedo,
            modulate: self.modulate,
            normal_and_mix: [
                self.normal_tangent[0],
                self.normal_tangent[1],
                self.normal_tangent[2],
                self.normal_mix.clamp(0.0, 1.0),
            ],
            orm_and_mix: [
                self.orm[0].clamp(0.0, 1.0),
                self.orm[1].clamp(0.04, 1.0),
                self.orm[2].clamp(0.0, 1.0),
                self.orm_mix.clamp(0.0, 1.0),
            ],
            emission_and_energy: [
                self.emission[0].max(0.0),
                self.emission[1].max(0.0),
                self.emission[2].max(0.0),
                self.emission_energy.max(0.0),
            ],
            fades: [
                self.albedo_mix.clamp(0.0, 1.0),
                self.upper_fade.max(0.0),
                self.lower_fade.max(0.0),
                self.angle_fade.clamp(0.0, 0.99),
            ],
            dist_and_mask: [
                self.distance_fade_begin.max(0.0),
                self.distance_fade_length.max(0.01),
                f32::from_bits(self.cull_mask),
                self.atlas_layer as f32,
            ],
            uv_rect: self.uv_rect,
            decal_up: [decal_up.x, decal_up.y, decal_up.z, 0.0],
            decal_tangent: [tangent_x.x, tangent_x.y, tangent_x.z, 0.0],
            decal_bitangent: [bitangent_z.x, bitangent_z.y, bitangent_z.z, 0.0],
        }
    }
}

/// Optional RGBA texture atlas sampled by decals when `atlas_layer >= 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecalTextureAtlas {
    pub width: u32,
    pub height: u32,
    pub layer_count: u32,
    /// Linear RGBA texels (`width * height * layer_count`).
    pub albedo_texels: Vec<[f32; 4]>,
}

impl Default for DecalTextureAtlas {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            layer_count: 1,
            albedo_texels: vec![[1.0, 1.0, 1.0, 1.0]],
        }
    }
}

/// Surface G-buffer pixel input for clustered decal evaluation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ClusteredDecalSurface {
    /// World-space surface unit normal (`xyz`) and validity (`w > 0.5`).
    pub normal_and_valid: [f32; 4],
    /// Base linear albedo RGB (`xyz`) and alpha (`w`).
    pub albedo: [f32; 4],
    /// `[ao, roughness, metallic, as_f32_layer_mask]`.
    pub orm_and_mask: [f32; 4],
    /// Base linear HDR emission RGB (`xyz`) and pad (`w`).
    pub emission: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ClusteredDecalSurface>() == 64);

impl Default for ClusteredDecalSurface {
    fn default() -> Self {
        Self::sky()
    }
}

impl ClusteredDecalSurface {
    /// Sky pixel (excluded from decal projection).
    #[must_use]
    pub const fn sky() -> Self {
        Self {
            normal_and_valid: [0.0, 1.0, 0.0, 0.0],
            albedo: [0.0; 4],
            orm_and_mask: [1.0, 1.0, 0.0, 0.0],
            emission: [0.0; 4],
        }
    }

    /// Valid opaque surface pixel.
    #[must_use]
    pub fn opaque(
        normal_world: Vec3,
        albedo: [f32; 4],
        ao: f32,
        roughness: f32,
        metallic: f32,
        emission: [f32; 3],
        layer_mask: u32,
    ) -> Self {
        let n = normal_world.normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            Vec3::Y
        };
        Self {
            normal_and_valid: [n.x, n.y, n.z, 1.0],
            albedo,
            orm_and_mask: [
                ao.clamp(0.0, 1.0),
                roughness.clamp(0.04, 1.0),
                metallic.clamp(0.0, 1.0),
                f32::from_bits(layer_mask),
            ],
            emission: [emission[0], emission[1], emission[2], 0.0],
        }
    }

    /// Extract the 32-bit visibility layer mask stored in `orm_and_mask[3]`.
    #[must_use]
    pub fn layer_mask(&self) -> u32 {
        self.orm_and_mask[3].to_bits()
    }
}

/// 3D frustum cluster grid configuration for decal binning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecalClusterConfig {
    pub width: u32,
    pub height: u32,
    /// `[cx, cy, cz]` frustum cluster dimensions.
    pub cluster_dims: [u32; 3],
    pub near: f32,
    pub far: f32,
    /// Depth slicing exponent (`1.0` = linear, `2.0` = exponential near camera).
    pub depth_power: f32,
    /// Maximum decal indices stored per cluster (`1..=128`).
    pub max_decals_per_cluster: u32,
}

impl Default for DecalClusterConfig {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            cluster_dims: [8, 8, 12],
            near: 0.1,
            far: 200.0,
            depth_power: 2.0,
            max_decals_per_cluster: 32,
        }
    }
}

impl DecalClusterConfig {
    /// Total number of clusters `cx * cy * cz`.
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        (self.cluster_dims[0].max(1) as usize)
            .saturating_mul(self.cluster_dims[1].max(1) as usize)
            .saturating_mul(self.cluster_dims[2].max(1) as usize)
    }

    #[inline]
    fn depth_at_slice_u(&self, u: f32) -> f32 {
        let near = self.near.max(1e-3);
        let far = self.far.max(near + 0.1);
        let p = self.depth_power.clamp(0.5, 4.0);
        near + (far - near) * u.clamp(0.0, 1.0).powf(p)
    }

    #[inline]
    fn slice_z_for_depth(&self, linear_depth_m: f32) -> u32 {
        let near = self.near.max(1e-3);
        let far = self.far.max(near + 0.1);
        let p = self.depth_power.clamp(0.5, 4.0);
        let nz = self.cluster_dims[2].max(1);
        let t = ((linear_depth_m - near) / (far - near)).clamp(0.0, 1.0);
        let u = t.powf(1.0 / p);
        ((u * nz as f32).floor() as u32).min(nz - 1)
    }
}

/// Complete scene input for clustered decal binning and evaluation.
#[derive(Clone, Debug)]
pub struct ClusteredDecalsInput {
    pub config: DecalClusterConfig,
    pub view_mat: Mat4,
    pub inv_view_mat: Mat4,
    pub inv_proj_mat: Mat4,
    pub camera_pos: Vec3,
    /// `[0.0, 1.0]` NDC depth buffer (`width * height`).
    pub depth_ndc: Vec<f32>,
    /// Surface buffer (`width * height`).
    pub surfaces: Vec<ClusteredDecalSurface>,
    /// Active PBR decals in the scene.
    pub decals: Vec<PbrDecalDesc>,
    /// Optional RGBA decal texture atlas.
    pub atlas: DecalTextureAtlas,
}

impl ClusteredDecalsInput {
    /// Construct input aligned to a [`PerspectiveCamera3D`].
    #[must_use]
    pub fn from_camera(camera: &PerspectiveCamera3D, config: DecalClusterConfig) -> Self {
        let w = config.width.max(1);
        let h = config.height.max(1);
        let px = (w as usize).saturating_mul(h as usize);
        let view_mat = camera.view_matrix();
        let proj_mat = camera.projection_matrix();
        Self {
            config: DecalClusterConfig {
                width: w,
                height: h,
                near: camera.near,
                far: camera.far,
                ..config
            },
            view_mat,
            inv_view_mat: view_mat.inverse(),
            inv_proj_mat: proj_mat.inverse(),
            camera_pos: camera.position,
            depth_ndc: vec![1.0; px],
            surfaces: vec![ClusteredDecalSurface::sky(); px],
            decals: Vec::new(),
            atlas: DecalTextureAtlas::default(),
        }
    }

    fn to_uniforms(&self) -> DecalUniforms {
        let cfg = &self.config;
        let cx = cfg.cluster_dims[0].max(1);
        let cy = cfg.cluster_dims[1].max(1);
        let cz = cfg.cluster_dims[2].max(1);
        DecalUniforms {
            view_mat: self.view_mat.to_cols_array_2d(),
            inv_view_mat: self.inv_view_mat.to_cols_array_2d(),
            inv_proj_mat: self.inv_proj_mat.to_cols_array_2d(),
            screen_and_counts: [
                cfg.width.max(1),
                cfg.height.max(1),
                self.decals.len() as u32,
                cfg.max_decals_per_cluster.clamp(1, 128),
            ],
            cluster_dims: [cx, cy, cz, self.atlas.layer_count.max(1)],
            atlas_dims: [self.atlas.width.max(1), self.atlas.height.max(1), 0, 0],
            camera_and_depth: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                cfg.near.max(1e-3),
            ],
            depth_params: [
                cfg.far.max(cfg.near + 0.1),
                cfg.depth_power.clamp(0.5, 4.0),
                0.0,
                0.0,
            ],
        }
    }
}

/// Output of clustered PBR decal binning + pixel shading.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusteredDecalsOutput {
    pub width: u32,
    pub height: u32,
    pub cluster_dims: [u32; 3],
    pub max_decals_per_cluster: u32,
    /// Per-cluster `[start_index, count]` into [`Self::cluster_decal_indices`].
    pub cluster_headers: Vec<[u32; 2]>,
    /// Flat per-cluster decal index lists.
    pub cluster_decal_indices: Vec<u32>,
    /// Shaded surface buffer after clustered decal blending.
    pub shaded_surfaces: Vec<ClusteredDecalSurface>,
    pub populated_clusters: usize,
    pub total_cluster_refs: usize,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuPbrDecal {
    world_to_local: [[f32; 4]; 4],
    local_to_world: [[f32; 4]; 4],
    albedo: [f32; 4],
    modulate: [f32; 4],
    normal_and_mix: [f32; 4],
    orm_and_mix: [f32; 4],
    emission_and_energy: [f32; 4],
    fades: [f32; 4],
    dist_and_mask: [f32; 4],
    uv_rect: [f32; 4],
    decal_up: [f32; 4],
    decal_tangent: [f32; 4],
    decal_bitangent: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuPbrDecal>() == 304);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct DecalUniforms {
    view_mat: [[f32; 4]; 4],
    inv_view_mat: [[f32; 4]; 4],
    inv_proj_mat: [[f32; 4]; 4],
    screen_and_counts: [u32; 4],
    cluster_dims: [u32; 4],
    atlas_dims: [u32; 4],
    camera_and_depth: [f32; 4],
    depth_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DecalUniforms>() == 272);

// ============================================================================
// Exact 15-Axis OBB vs View-Space AABB Intersection + CPU Evaluator
// ============================================================================

#[inline]
fn view_point_at_uv_depth(uv: Vec2, linear_depth: f32, inv_proj: &Mat4) -> Vec3 {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let p_h = *inv_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let dir = if p_h.w.abs() > 1e-7 {
        (p_h.truncate() / p_h.w).normalize_or_zero()
    } else {
        Vec3::NEG_Z
    };
    dir * (linear_depth / (-dir.z).max(1e-4))
}

fn cluster_view_aabb(
    cx: u32,
    cy: u32,
    cz: u32,
    cfg: &DecalClusterConfig,
    inv_proj: &Mat4,
) -> (Vec3, Vec3) {
    let nx = cfg.cluster_dims[0].max(1) as f32;
    let ny = cfg.cluster_dims[1].max(1) as f32;
    let nz = cfg.cluster_dims[2].max(1) as f32;

    let u0 = cx as f32 / nx;
    let u1 = (cx + 1) as f32 / nx;
    let v0 = cy as f32 / ny;
    let v1 = (cy + 1) as f32 / ny;
    let z0 = cfg.depth_at_slice_u(cz as f32 / nz);
    let z1 = cfg.depth_at_slice_u((cz + 1) as f32 / nz);

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for z in [z0, z1] {
        for v in [v0, v1] {
            for u in [u0, u1] {
                let p = view_point_at_uv_depth(Vec2::new(u, v), z, inv_proj);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
    }
    (bmin, bmax)
}

/// Exact 15-axis Separating Axis Theorem (SAT) overlap test between a transformed OBB and an AABB.
#[must_use]
pub fn obb_intersects_aabb(
    obb_center: Vec3,
    obb_axes: [Vec3; 3],
    obb_half: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> bool {
    let aabb_center = (aabb_min + aabb_max) * 0.5;
    let aabb_half = (aabb_max - aabb_min) * 0.5;
    let t = obb_center - aabb_center;

    let r = [
        [obb_axes[0].x, obb_axes[1].x, obb_axes[2].x],
        [obb_axes[0].y, obb_axes[1].y, obb_axes[2].y],
        [obb_axes[0].z, obb_axes[1].z, obb_axes[2].z],
    ];
    let abs_r = [
        [
            r[0][0].abs() + 1e-6,
            r[0][1].abs() + 1e-6,
            r[0][2].abs() + 1e-6,
        ],
        [
            r[1][0].abs() + 1e-6,
            r[1][1].abs() + 1e-6,
            r[1][2].abs() + 1e-6,
        ],
        [
            r[2][0].abs() + 1e-6,
            r[2][1].abs() + 1e-6,
            r[2][2].abs() + 1e-6,
        ],
    ];

    let a_e = [aabb_half.x, aabb_half.y, aabb_half.z];
    let b_e = [obb_half.x, obb_half.y, obb_half.z];
    let tv = [t.x, t.y, t.z];

    // 1. Test AABB face normals (X, Y, Z)
    for i in 0..3 {
        let ra = a_e[i];
        let rb = b_e[0] * abs_r[i][0] + b_e[1] * abs_r[i][1] + b_e[2] * abs_r[i][2];
        if tv[i].abs() > ra + rb {
            return false;
        }
    }

    // 2. Test OBB local axes
    for j in 0..3 {
        let ra = a_e[0] * abs_r[0][j] + a_e[1] * abs_r[1][j] + a_e[2] * abs_r[2][j];
        let rb = b_e[j];
        let proj = (tv[0] * r[0][j] + tv[1] * r[1][j] + tv[2] * r[2][j]).abs();
        if proj > ra + rb {
            return false;
        }
    }

    // 3. Test 9 cross-product edge axes L = A_i x B_j
    // i = 0
    for j in 0..3 {
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;
        let ra = a_e[1] * abs_r[2][j] + a_e[2] * abs_r[1][j];
        let rb = b_e[j1] * abs_r[0][j2] + b_e[j2] * abs_r[0][j1];
        let proj = (tv[2] * r[1][j] - tv[1] * r[2][j]).abs();
        if proj > ra + rb {
            return false;
        }
    }
    // i = 1
    for j in 0..3 {
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;
        let ra = a_e[0] * abs_r[2][j] + a_e[2] * abs_r[0][j];
        let rb = b_e[j1] * abs_r[1][j2] + b_e[j2] * abs_r[1][j1];
        let proj = (tv[0] * r[2][j] - tv[2] * r[0][j]).abs();
        if proj > ra + rb {
            return false;
        }
    }
    // i = 2
    for j in 0..3 {
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;
        let ra = a_e[0] * abs_r[1][j] + a_e[1] * abs_r[0][j];
        let rb = b_e[j1] * abs_r[2][j2] + b_e[j2] * abs_r[2][j1];
        let proj = (tv[1] * r[0][j] - tv[0] * r[1][j]).abs();
        if proj > ra + rb {
            return false;
        }
    }

    true
}

fn gpu_decal_view_obb(decal: &GpuPbrDecal, view_mat: &Mat4) -> (Vec3, [Vec3; 3], Vec3) {
    let l2w = Mat4::from_cols_array_2d(&decal.local_to_world);
    let mv = *view_mat * l2w;
    let c = mv.col(3).truncate();
    let u0 = mv.col(0).truncate();
    let u1 = mv.col(1).truncate();
    let u2 = mv.col(2).truncate();
    let e0 = u0.length().max(1e-5);
    let e1 = u1.length().max(1e-5);
    let e2 = u2.length().max(1e-5);
    (c, [u0 / e0, u1 / e1, u2 / e2], Vec3::new(e0, e1, e2))
}

#[inline]
fn sample_atlas_bilinear(atlas: &DecalTextureAtlas, layer: i32, uv: Vec2) -> [f32; 4] {
    if layer < 0 || (layer as u32) >= atlas.layer_count {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let w = atlas.width.max(1);
    let h = atlas.height.max(1);
    let layer_off = (layer as usize) * (w as usize) * (h as usize);
    if layer_off + (w as usize) * (h as usize) > atlas.albedo_texels.len() {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let fx = uv.x.clamp(0.0, 1.0) * (w - 1) as f32;
    let fy = uv.y.clamp(0.0, 1.0) * (h - 1) as f32;
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let read = |x: u32, y: u32| -> [f32; 4] {
        atlas.albedo_texels[layer_off + (y as usize) * (w as usize) + (x as usize)]
    };
    let c00 = read(x0, y0);
    let c10 = read(x1, y0);
    let c01 = read(x0, y1);
    let c11 = read(x1, y1);
    let mut out = [0.0_f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

/// Bin PBR decal OBBs into 3D frustum clusters and evaluate clustered decal blending on CPU.
#[must_use]
pub fn evaluate_clustered_decals_cpu(input: &ClusteredDecalsInput) -> ClusteredDecalsOutput {
    let t0 = Instant::now();
    let cfg = &input.config;
    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let cx_dim = cfg.cluster_dims[0].max(1);
    let cy_dim = cfg.cluster_dims[1].max(1);
    let cz_dim = cfg.cluster_dims[2].max(1);
    let max_per = cfg.max_decals_per_cluster.clamp(1, 128);
    let cluster_count = (cx_dim as usize) * (cy_dim as usize) * (cz_dim as usize);

    let gpu_decals: Vec<GpuPbrDecal> = input
        .decals
        .iter()
        .copied()
        .map(PbrDecalDesc::to_gpu)
        .collect();
    let obbs: Vec<(Vec3, [Vec3; 3], Vec3)> = gpu_decals
        .iter()
        .map(|d| gpu_decal_view_obb(d, &input.view_mat))
        .collect();

    // Pass 1: Frustum cluster binning using 15-axis SAT
    let mut cluster_headers = vec![[0_u32; 2]; cluster_count];
    let mut cluster_decal_indices = vec![0_u32; cluster_count * (max_per as usize)];
    let mut populated_clusters = 0usize;
    let mut total_cluster_refs = 0usize;

    for cz in 0..cz_dim {
        for cy in 0..cy_dim {
            for cx in 0..cx_dim {
                let c_idx = ((cz as usize) * (cy_dim as usize) + (cy as usize)) * (cx_dim as usize)
                    + (cx as usize);
                let start = c_idx * (max_per as usize);
                let (bmin, bmax) = cluster_view_aabb(cx, cy, cz, cfg, &input.inv_proj_mat);
                let mut count = 0_u32;
                for (di, (oc, oaxes, ohalf)) in obbs.iter().enumerate() {
                    if count >= max_per {
                        break;
                    }
                    if obb_intersects_aabb(*oc, *oaxes, *ohalf, bmin, bmax) {
                        cluster_decal_indices[start + count as usize] = di as u32;
                        count += 1;
                    }
                }
                cluster_headers[c_idx] = [start as u32, count];
                if count > 0 {
                    populated_clusters += 1;
                    total_cluster_refs += count as usize;
                }
            }
        }
    }

    // Pass 2: Evaluate per-pixel decals strictly from assigned cluster
    let pixel_count = (w as usize).saturating_mul(h as usize);
    let mut shaded_surfaces = vec![ClusteredDecalSurface::sky(); pixel_count];
    let copy_len = pixel_count.min(input.surfaces.len());
    shaded_surfaces[..copy_len].copy_from_slice(&input.surfaces[..copy_len]);

    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let mut surf = shaded_surfaces[idx];
            let depth_ndc = input.depth_ndc.get(idx).copied().unwrap_or(1.0);
            if surf.normal_and_valid[3] <= 0.5 || depth_ndc >= SKY_DEPTH_THRESHOLD {
                continue;
            }

            let uv = Vec2::new((px as f32 + 0.5) / w as f32, (py as f32 + 0.5) / h as f32);
            let ndc_x = uv.x * 2.0 - 1.0;
            let ndc_y = 1.0 - uv.y * 2.0;
            let view_h = input.inv_proj_mat * Vec4::new(ndc_x, ndc_y, depth_ndc, 1.0);
            let view_pos = if view_h.w.abs() > 1e-7 {
                view_h.truncate() / view_h.w
            } else {
                continue;
            };
            let world_pos = (input.inv_view_mat
                * Vec4::new(view_pos.x, view_pos.y, view_pos.z, 1.0))
            .truncate();
            let linear_depth = (-view_pos.z).max(cfg.near);

            let cx = ((uv.x * cx_dim as f32).floor() as u32).min(cx_dim - 1);
            let cy = ((uv.y * cy_dim as f32).floor() as u32).min(cy_dim - 1);
            let cz = cfg.slice_z_for_depth(linear_depth);
            let c_idx = ((cz as usize) * (cy_dim as usize) + (cy as usize)) * (cx_dim as usize)
                + (cx as usize);
            let [start, count] = cluster_headers[c_idx];

            let surf_mask = surf.layer_mask();
            let mut s_norm = Vec3::new(
                surf.normal_and_valid[0],
                surf.normal_and_valid[1],
                surf.normal_and_valid[2],
            )
            .normalize_or_zero();
            let mut s_alb = Vec3::new(surf.albedo[0], surf.albedo[1], surf.albedo[2]);
            let mut s_ao = surf.orm_and_mask[0];
            let mut s_rough = surf.orm_and_mask[1];
            let mut s_met = surf.orm_and_mask[2];
            let mut s_emit = Vec3::new(surf.emission[0], surf.emission[1], surf.emission[2]);

            let cam_dist = world_pos.distance(input.camera_pos);

            for k in 0..count {
                let d_id = cluster_decal_indices[start as usize + k as usize] as usize;
                let d = &gpu_decals[d_id];
                let cull_mask = d.dist_and_mask[2].to_bits();
                if (cull_mask & surf_mask) == 0 {
                    continue;
                }

                let w2l = Mat4::from_cols_array_2d(&d.world_to_local);
                let p_loc =
                    (w2l * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0)).truncate();
                if p_loc.x.abs() > 1.0 || p_loc.y.abs() > 1.0 || p_loc.z.abs() > 1.0 {
                    continue;
                }

                // Vertical Y fade along projection axis
                let mut fade = 1.0_f32;
                if p_loc.y > 0.0 && d.fades[1] > 1e-4 {
                    fade *= 1.0
                        - ((p_loc.y - (1.0 - d.fades[1]).max(0.0)) / d.fades[1]).clamp(0.0, 1.0);
                } else if p_loc.y < 0.0 && d.fades[2] > 1e-4 {
                    fade *= 1.0
                        - ((-p_loc.y - (1.0 - d.fades[2]).max(0.0)) / d.fades[2]).clamp(0.0, 1.0);
                }

                // Angle fade against decal +Y up vector
                let decal_up = Vec3::new(d.decal_up[0], d.decal_up[1], d.decal_up[2]);
                let dot_n = s_norm.dot(decal_up);
                if dot_n <= 0.0 {
                    continue;
                }
                if d.fades[3] > 1e-4 {
                    fade *= smoothstep_f32(d.fades[3], 1.0, dot_n);
                }

                // Distance fade
                if d.dist_and_mask[0] > 0.0 {
                    let df = 1.0
                        - ((cam_dist - d.dist_and_mask[0]) / d.dist_and_mask[1]).clamp(0.0, 1.0);
                    fade *= df;
                }

                if fade <= 1e-4 {
                    continue;
                }

                let duv_local = Vec2::new(p_loc.x * 0.5 + 0.5, p_loc.z * 0.5 + 0.5);
                let atlas_uv = Vec2::new(
                    d.uv_rect[0] + (d.uv_rect[2] - d.uv_rect[0]) * duv_local.x,
                    d.uv_rect[1] + (d.uv_rect[3] - d.uv_rect[1]) * duv_local.y,
                );
                let tex = sample_atlas_bilinear(&input.atlas, d.dist_and_mask[3] as i32, atlas_uv);

                let base_alb = Vec3::new(d.albedo[0], d.albedo[1], d.albedo[2])
                    * Vec3::new(tex[0], tex[1], tex[2])
                    * Vec3::new(d.modulate[0], d.modulate[1], d.modulate[2]);
                let alpha = (d.albedo[3] * tex[3] * d.modulate[3] * fade).clamp(0.0, 1.0);
                if alpha <= 1e-4 {
                    continue;
                }

                // Albedo blend
                let alb_w = alpha * d.fades[0];
                s_alb = s_alb.lerp(base_alb, alb_w);

                // Reoriented Normal Mapping (RNM) blend in decal tangent frame
                let norm_w = alpha * d.normal_and_mix[3];
                if norm_w > 1e-4 {
                    let tx = Vec3::new(d.decal_tangent[0], d.decal_tangent[1], d.decal_tangent[2]);
                    let tz = Vec3::new(
                        d.decal_bitangent[0],
                        d.decal_bitangent[1],
                        d.decal_bitangent[2],
                    );
                    let base_local =
                        Vec3::new(s_norm.dot(tx), s_norm.dot(tz), s_norm.dot(decal_up))
                            .normalize_or_zero();
                    let nt = Vec3::new(
                        d.normal_and_mix[0],
                        d.normal_and_mix[1],
                        d.normal_and_mix[2],
                    )
                    .normalize_or_zero();
                    let detail_w = Vec3::Z.lerp(nt, norm_w).normalize_or_zero();
                    let t_vec = base_local + Vec3::Z;
                    let u_vec = detail_w * Vec3::new(-1.0, -1.0, 1.0);
                    let r_local = (t_vec * (t_vec.dot(u_vec) / t_vec.z.max(1e-4)) - u_vec)
                        .normalize_or_zero();
                    s_norm = (tx * r_local.x + tz * r_local.y + decal_up * r_local.z)
                        .normalize_or_zero();
                }

                // ORM blend
                let orm_w = alpha * d.orm_and_mix[3];
                if orm_w > 1e-4 {
                    s_ao = s_ao + (d.orm_and_mix[0] - s_ao) * orm_w;
                    s_rough = s_rough + (d.orm_and_mix[1] - s_rough) * orm_w;
                    s_met = s_met + (d.orm_and_mix[2] - s_met) * orm_w;
                }

                // Emission blend (additive HDR modulated by alpha and modulate color)
                let emit = Vec3::new(
                    d.emission_and_energy[0],
                    d.emission_and_energy[1],
                    d.emission_and_energy[2],
                ) * Vec3::new(d.modulate[0], d.modulate[1], d.modulate[2])
                    * (d.emission_and_energy[3] * alpha);
                s_emit += emit;
            }

            surf.normal_and_valid = [s_norm.x, s_norm.y, s_norm.z, 1.0];
            surf.albedo = [s_alb.x, s_alb.y, s_alb.z, surf.albedo[3]];
            surf.orm_and_mask[0] = s_ao.clamp(0.0, 1.0);
            surf.orm_and_mask[1] = s_rough.clamp(0.04, 1.0);
            surf.orm_and_mask[2] = s_met.clamp(0.0, 1.0);
            surf.emission = [s_emit.x, s_emit.y, s_emit.z, 0.0];
            shaded_surfaces[idx] = surf;
        }
    }

    ClusteredDecalsOutput {
        width: w,
        height: h,
        cluster_dims: [cx_dim, cy_dim, cz_dim],
        max_decals_per_cluster: max_per,
        cluster_headers,
        cluster_decal_indices,
        shaded_surfaces,
        populated_clusters,
        total_cluster_refs,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

/// Reusable cached GPU runner for 2-pass Clustered PBR Decals (0 GPU allocs in steady state).
#[derive(Debug)]
pub(crate) struct ClusteredDecalsGpuRunner {
    bgl: wgpu::BindGroupLayout,
    bin_pipe: wgpu::ComputePipeline,
    eval_pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    decals_scratch: Vec<GpuPbrDecal>,
    depth_scratch: Vec<f32>,
    surfaces_scratch: Vec<ClusteredDecalSurface>,
}

impl ClusteredDecalsGpuRunner {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "clustered_decals_bgl",
            &[
                B::Uniform,
                B::StorageRo,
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
            "clustered_decals_wgsl",
            CLUSTERED_DECALS_WGSL,
            &bgl,
            &["cs_bin_decals_clusters", "cs_evaluate_clustered_decals"],
            cache,
        );
        let eval_pipe = pipes.pop().expect("eval");
        let bin_pipe = pipes.pop().expect("bin");
        Self {
            bgl,
            bin_pipe,
            eval_pipe,
            pool: GpuBufferPool::new(),
            decals_scratch: Vec::new(),
            depth_scratch: Vec::new(),
            surfaces_scratch: Vec::new(),
        }
    }

    pub(crate) fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    pub(crate) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ClusteredDecalsInput,
    ) -> Result<ClusteredDecalsOutput, RenderHardwareError> {
        let t0 = Instant::now();
        let cfg = &input.config;
        let (w, h) = (cfg.width.max(1), cfg.height.max(1));
        let [cx_dim, cy_dim, cz_dim] = [
            cfg.cluster_dims[0].max(1),
            cfg.cluster_dims[1].max(1),
            cfg.cluster_dims[2].max(1),
        ];
        let max_per = cfg.max_decals_per_cluster.clamp(1, 128);
        let cluster_count = (cx_dim as usize) * (cy_dim as usize) * (cz_dim as usize);
        let pixel_count = (w as usize).saturating_mul(h as usize);
        let uniforms = input.to_uniforms();

        self.decals_scratch.clear();
        if input.decals.is_empty() {
            self.decals_scratch.push(
                PbrDecalDesc {
                    cull_mask: 0,
                    ..Default::default()
                }
                .to_gpu(),
            );
        } else {
            self.decals_scratch
                .extend(input.decals.iter().copied().map(PbrDecalDesc::to_gpu));
        }

        self.depth_scratch.clear();
        self.depth_scratch.resize(pixel_count, 1.0_f32);
        for (dst, &src) in self.depth_scratch.iter_mut().zip(input.depth_ndc.iter()) {
            *dst = if src.is_finite() {
                src.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }

        self.surfaces_scratch.clear();
        self.surfaces_scratch
            .resize(pixel_count, ClusteredDecalSurface::sky());
        let copy_s = pixel_count.min(input.surfaces.len());
        self.surfaces_scratch[..copy_s].copy_from_slice(&input.surfaces[..copy_s]);

        let dummy_atlas = [[1.0_f32, 1.0, 1.0, 1.0]];
        let atlas_slice: &[[f32; 4]] = if input.atlas.albedo_texels.is_empty() {
            &dummy_atlas
        } else {
            &input.atlas.albedo_texels
        };

        let hdr_len = cluster_count * std::mem::size_of::<[u32; 2]>();
        let idx_len = cluster_count * (max_per as usize) * std::mem::size_of::<u32>();
        let surf_len = pixel_count * std::mem::size_of::<ClusteredDecalSurface>();

        self.pool.write_pod(
            device,
            queue,
            "dec_u",
            &uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "dec_list",
            &self.decals_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "dec_depth",
            &self.depth_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "dec_in",
            &self.surfaces_scratch,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "dec_atlas",
            atlas_slice,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "dec_hdr",
            hdr_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "dec_idx",
            idx_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "dec_out",
            surf_len as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool
            .ensure_readback(device, "dec_rb_hdr", hdr_len as u64);
        self.pool
            .ensure_readback(device, "dec_rb_idx", idx_len as u64);
        self.pool
            .ensure_readback(device, "dec_rb_surf", surf_len as u64);

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "dec_bg",
            &self.bgl,
            &[
                "dec_u",
                "dec_list",
                "dec_depth",
                "dec_in",
                "dec_atlas",
                "dec_hdr",
                "dec_idx",
                "dec_out",
            ],
        );
        let bg = self.pool.bind_group("dec_bg");

        let mut enc = ComputeEncoderHelper::new(device, "clustered_decals_enc");
        enc.dispatch(
            "cs_bin_decals_clusters_pass",
            &self.bin_pipe,
            bg,
            [cx_dim.div_ceil(4), cy_dim.div_ceil(4), cz_dim.div_ceil(4)],
        );
        enc.dispatch(
            "cs_evaluate_clustered_decals_pass",
            &self.eval_pipe,
            bg,
            [w.div_ceil(8), h.div_ceil(8), 1],
        );
        enc.copy_buf(
            self.pool.buffer("dec_hdr"),
            self.pool.buffer("dec_rb_hdr"),
            hdr_len as u64,
        );
        enc.copy_buf(
            self.pool.buffer("dec_idx"),
            self.pool.buffer("dec_rb_idx"),
            idx_len as u64,
        );
        enc.copy_buf(
            self.pool.buffer("dec_out"),
            self.pool.buffer("dec_rb_surf"),
            surf_len as u64,
        );
        enc.submit(queue);

        let (rb_hdr, rb_idx, rb_surf) = (
            self.pool.buffer("dec_rb_hdr"),
            self.pool.buffer("dec_rb_idx"),
            self.pool.buffer("dec_rb_surf"),
        );
        map_and_wait_read_buffers(device, &[rb_hdr, rb_idx, rb_surf])?;
        let mut cluster_headers: Vec<[u32; 2]> = Vec::with_capacity(cluster_count);
        let mut cluster_decal_indices: Vec<u32> =
            Vec::with_capacity(cluster_count * max_per as usize);
        let mut shaded_surfaces: Vec<ClusteredDecalSurface> = Vec::with_capacity(pixel_count);
        copy_mapped_pod_into(rb_hdr, cluster_count, &mut cluster_headers)?;
        copy_mapped_pod_into(
            rb_idx,
            cluster_count * max_per as usize,
            &mut cluster_decal_indices,
        )?;
        copy_mapped_pod_into(rb_surf, pixel_count, &mut shaded_surfaces)?;

        let populated_clusters = cluster_headers.iter().filter(|h| h[1] > 0).count();
        let total_cluster_refs = cluster_headers.iter().map(|h| h[1] as usize).sum();

        Ok(ClusteredDecalsOutput {
            width: w,
            height: h,
            cluster_dims: [cx_dim, cy_dim, cz_dim],
            max_decals_per_cluster: max_per,
            cluster_headers,
            cluster_decal_indices,
            shaded_surfaces,
            populated_clusters,
            total_cluster_refs,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

/// Execute the 2-pass Clustered PBR Decals pipeline (`CLUSTERED_DECALS_WGSL`) on a live `wgpu::Device`.
///
/// Falls back cleanly to [`evaluate_clustered_decals_cpu`] when no hardware device is available.
pub fn evaluate_clustered_decals_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    input: &ClusteredDecalsInput,
) -> Result<ClusteredDecalsOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(evaluate_clustered_decals_cpu(input));
    };
    ClusteredDecalsGpuRunner::new(device, None).run(device, queue, input)
}

/// Unified 2-pass WGSL compute shader for Clustered PBR Decals (`cs_bin_decals_clusters`
/// and `cs_evaluate_clustered_decals`).
pub const CLUSTERED_DECALS_WGSL: &str = r#"
struct DecalUniforms {
    view_mat: mat4x4<f32>,
    inv_view_mat: mat4x4<f32>,
    inv_proj_mat: mat4x4<f32>,
    screen_and_counts: vec4<u32>,
    cluster_dims: vec4<u32>,
    atlas_dims: vec4<u32>,
    camera_and_depth: vec4<f32>,
    depth_params: vec4<f32>,
};

struct GpuPbrDecal {
    world_to_local: mat4x4<f32>,
    local_to_world: mat4x4<f32>,
    albedo: vec4<f32>,
    modulate: vec4<f32>,
    normal_and_mix: vec4<f32>,
    orm_and_mix: vec4<f32>,
    emission_and_energy: vec4<f32>,
    fades: vec4<f32>,
    dist_and_mask: vec4<f32>,
    uv_rect: vec4<f32>,
    decal_up: vec4<f32>,
    decal_tangent: vec4<f32>,
    decal_bitangent: vec4<f32>,
};

struct SurfacePixel {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DecalUniforms;
@group(0) @binding(1) var<storage, read> decals: array<GpuPbrDecal>;
@group(0) @binding(2) var<storage, read> depth_ndc: array<f32>;
@group(0) @binding(3) var<storage, read> in_surfaces: array<SurfacePixel>;
@group(0) @binding(4) var<storage, read> atlas_texels: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cluster_headers: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> cluster_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_surfaces: array<SurfacePixel>;

const SKY_Z: f32 = 0.99999;

fn depth_at_slice_u(su: f32) -> f32 {
    let near = u.camera_and_depth.w;
    let far = u.depth_params.x;
    let p = u.depth_params.y;
    return near + (far - near) * pow(clamp(su, 0.0, 1.0), p);
}

fn slice_z_for_depth(linear_depth_m: f32) -> u32 {
    let near = u.camera_and_depth.w;
    let far = u.depth_params.x;
    let p = u.depth_params.y;
    let nz = u.cluster_dims.z;
    let t = clamp((linear_depth_m - near) / (far - near), 0.0, 1.0);
    let su = pow(t, 1.0 / p);
    return min(u32(floor(su * f32(nz))), nz - 1u);
}

fn view_point_at_uv_depth(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let p_h = u.inv_proj_mat * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    var dir = vec3<f32>(0.0, 0.0, -1.0);
    if abs(p_h.w) > 1e-7 {
        dir = normalize(p_h.xyz / p_h.w);
    }
    return dir * (linear_depth / max(-dir.z, 1e-4));
}

fn obb_intersects_aabb(
    obb_center: vec3<f32>,
    ax0: vec3<f32>,
    ax1: vec3<f32>,
    ax2: vec3<f32>,
    obb_half: vec3<f32>,
    aabb_min: vec3<f32>,
    aabb_max: vec3<f32>,
) -> bool {
    let aabb_center = (aabb_min + aabb_max) * 0.5;
    let aabb_half = (aabb_max - aabb_min) * 0.5;
    let t = obb_center - aabb_center;

    let r0 = vec3<f32>(ax0.x, ax1.x, ax2.x);
    let r1 = vec3<f32>(ax0.y, ax1.y, ax2.y);
    let r2 = vec3<f32>(ax0.z, ax1.z, ax2.z);

    let ar0 = abs(r0) + vec3<f32>(1e-6);
    let ar1 = abs(r1) + vec3<f32>(1e-6);
    let ar2 = abs(r2) + vec3<f32>(1e-6);

    if abs(t.x) > aabb_half.x + dot(obb_half, ar0) { return false; }
    if abs(t.y) > aabb_half.y + dot(obb_half, ar1) { return false; }
    if abs(t.z) > aabb_half.z + dot(obb_half, ar2) { return false; }

    let r_mat = array<vec3<f32>, 3>(r0, r1, r2);
    let ar_mat = array<vec3<f32>, 3>(ar0, ar1, ar2);
    let ae = array<f32, 3>(aabb_half.x, aabb_half.y, aabb_half.z);
    let be = array<f32, 3>(obb_half.x, obb_half.y, obb_half.z);
    let tv = array<f32, 3>(t.x, t.y, t.z);

    let cols = array<vec3<f32>, 3>(ax0, ax1, ax2);
    let acols = array<vec3<f32>, 3>(
        vec3<f32>(ar0.x, ar1.x, ar2.x),
        vec3<f32>(ar0.y, ar1.y, ar2.y),
        vec3<f32>(ar0.z, ar1.z, ar2.z)
    );
    for (var j = 0u; j < 3u; j = j + 1u) {
        let ra = dot(aabb_half, acols[j]);
        if abs(dot(t, cols[j])) > ra + be[j] { return false; }
    }

    // 9 cross-product edge axes
    for (var j = 0u; j < 3u; j = j + 1u) {
        let j1 = (j + 1u) % 3u;
        let j2 = (j + 2u) % 3u;

        // i = 0
        let ra0 = ae[1] * ar_mat[2][j] + ae[2] * ar_mat[1][j];
        let rb0 = be[j1] * ar_mat[0][j2] + be[j2] * ar_mat[0][j1];
        if abs(tv[2] * r_mat[1][j] - tv[1] * r_mat[2][j]) > ra0 + rb0 { return false; }

        // i = 1
        let ra1 = ae[0] * ar_mat[2][j] + ae[2] * ar_mat[0][j];
        let rb1 = be[j1] * ar_mat[1][j2] + be[j2] * ar_mat[1][j1];
        if abs(tv[0] * r_mat[2][j] - tv[2] * r_mat[0][j]) > ra1 + rb1 { return false; }

        // i = 2
        let ra2 = ae[0] * ar_mat[1][j] + ae[1] * ar_mat[0][j];
        let rb2 = be[j1] * ar_mat[2][j2] + be[j2] * ar_mat[2][j1];
        if abs(tv[1] * r_mat[0][j] - tv[0] * r_mat[1][j]) > ra2 + rb2 { return false; }
    }
    return true;
}

@compute @workgroup_size(4, 4, 4)
fn cs_bin_decals_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cx_dim = u.cluster_dims.x;
    let cy_dim = u.cluster_dims.y;
    let cz_dim = u.cluster_dims.z;
    if gid.x >= cx_dim || gid.y >= cy_dim || gid.z >= cz_dim {
        return;
    }

    let u0 = f32(gid.x) / f32(cx_dim);
    let u1 = f32(gid.x + 1u) / f32(cx_dim);
    let v0 = f32(gid.y) / f32(cy_dim);
    let v1 = f32(gid.y + 1u) / f32(cy_dim);
    let z0 = depth_at_slice_u(f32(gid.z) / f32(cz_dim));
    let z1 = depth_at_slice_u(f32(gid.z + 1u) / f32(cz_dim));

    var bmin = vec3<f32>(1e30);
    var bmax = vec3<f32>(-1e30);
    let zs = array<f32, 2>(z0, z1);
    let vs = array<f32, 2>(v0, v1);
    let us = array<f32, 2>(u0, u1);
    for (var iz = 0u; iz < 2u; iz = iz + 1u) {
        for (var iy = 0u; iy < 2u; iy = iy + 1u) {
            for (var ix = 0u; ix < 2u; ix = ix + 1u) {
                let p = view_point_at_uv_depth(vec2<f32>(us[ix], vs[iy]), zs[iz]);
                bmin = min(bmin, p);
                bmax = max(bmax, p);
            }
        }
    }

    let c_idx = (gid.z * cy_dim + gid.y) * cx_dim + gid.x;
    let max_per = u.screen_and_counts.w;
    let start = c_idx * max_per;
    let decal_count = u.screen_and_counts.z;
    var count = 0u;

    for (var di = 0u; di < decal_count; di = di + 1u) {
        if count >= max_per {
            break;
        }
        let mv = u.view_mat * decals[di].local_to_world;
        let oc = mv[3].xyz;
        let u0v = mv[0].xyz;
        let u1v = mv[1].xyz;
        let u2v = mv[2].xyz;
        let e0 = max(length(u0v), 1e-5);
        let e1 = max(length(u1v), 1e-5);
        let e2 = max(length(u2v), 1e-5);
        if obb_intersects_aabb(oc, u0v / e0, u1v / e1, u2v / e2, vec3<f32>(e0, e1, e2), bmin, bmax) {
            cluster_indices[start + count] = di;
            count = count + 1u;
        }
    }

    cluster_headers[c_idx] = vec2<u32>(start, count);
}

fn sample_atlas_bilinear(layer: i32, uv: vec2<f32>) -> vec4<f32> {
    let layers = i32(u.cluster_dims.w);
    if layer < 0 || layer >= layers {
        return vec4<f32>(1.0);
    }
    let w = u.atlas_dims.x;
    let h = u.atlas_dims.y;
    let off = u32(layer) * w * h;
    let fx = clamp(uv.x, 0.0, 1.0) * f32(w - 1u);
    let fy = clamp(uv.y, 0.0, 1.0) * f32(h - 1u);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = atlas_texels[off + y0 * w + x0];
    let c10 = atlas_texels[off + y0 * w + x1];
    let c01 = atlas_texels[off + y1 * w + x0];
    let c11 = atlas_texels[off + y1 * w + x1];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn cs_evaluate_clustered_decals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.screen_and_counts.x;
    let h = u.screen_and_counts.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    var surf = in_surfaces[idx];
    let d_ndc = depth_ndc[idx];
    if surf.normal_and_valid.w <= 0.5 || d_ndc >= SKY_Z {
        out_surfaces[idx] = surf;
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let view_h = u.inv_proj_mat * vec4<f32>(ndc_x, ndc_y, d_ndc, 1.0);
    if abs(view_h.w) <= 1e-7 {
        out_surfaces[idx] = surf;
        return;
    }
    let view_pos = view_h.xyz / view_h.w;
    let world_pos = (u.inv_view_mat * vec4<f32>(view_pos, 1.0)).xyz;
    let linear_depth = max(-view_pos.z, u.camera_and_depth.w);

    let cx_dim = u.cluster_dims.x;
    let cy_dim = u.cluster_dims.y;
    let cx = min(u32(floor(uv.x * f32(cx_dim))), cx_dim - 1u);
    let cy = min(u32(floor(uv.y * f32(cy_dim))), cy_dim - 1u);
    let cz = slice_z_for_depth(linear_depth);
    let c_idx = (cz * cy_dim + cy) * cx_dim + cx;
    let hdr = cluster_headers[c_idx];

    let surf_mask = bitcast<u32>(surf.orm_and_mask.w);
    var s_norm = normalize(surf.normal_and_valid.xyz);
    var s_alb = surf.albedo.xyz;
    var s_ao = surf.orm_and_mask.x;
    var s_rough = surf.orm_and_mask.y;
    var s_met = surf.orm_and_mask.z;
    var s_emit = surf.emission.xyz;
    let cam_dist = distance(world_pos, u.camera_and_depth.xyz);

    for (var k = 0u; k < hdr.y; k = k + 1u) {
        let d_id = cluster_indices[hdr.x + k];
        let d = decals[d_id];
        let cull_mask = bitcast<u32>(d.dist_and_mask.z);
        if (cull_mask & surf_mask) == 0u {
            continue;
        }

        let p_loc = (d.world_to_local * vec4<f32>(world_pos, 1.0)).xyz;
        if abs(p_loc.x) > 1.0 || abs(p_loc.y) > 1.0 || abs(p_loc.z) > 1.0 {
            continue;
        }

        var fade = 1.0;
        if p_loc.y > 0.0 && d.fades.y > 1e-4 {
            fade *= 1.0 - clamp((p_loc.y - max(1.0 - d.fades.y, 0.0)) / d.fades.y, 0.0, 1.0);
        } else if p_loc.y < 0.0 && d.fades.z > 1e-4 {
            fade *= 1.0 - clamp((-p_loc.y - max(1.0 - d.fades.z, 0.0)) / d.fades.z, 0.0, 1.0);
        }

        let dot_n = dot(s_norm, d.decal_up.xyz);
        if dot_n <= 0.0 {
            continue;
        }
        if d.fades.w > 1e-4 {
            fade *= smoothstep(d.fades.w, 1.0, dot_n);
        }

        if d.dist_and_mask.x > 0.0 {
            fade *= 1.0 - clamp((cam_dist - d.dist_and_mask.x) / d.dist_and_mask.y, 0.0, 1.0);
        }
        if fade <= 1e-4 {
            continue;
        }

        let duv = vec2<f32>(p_loc.x * 0.5 + 0.5, p_loc.z * 0.5 + 0.5);
        let auv = vec2<f32>(
            d.uv_rect.x + (d.uv_rect.z - d.uv_rect.x) * duv.x,
            d.uv_rect.y + (d.uv_rect.w - d.uv_rect.y) * duv.y
        );
        let tex = sample_atlas_bilinear(i32(d.dist_and_mask.w), auv);

        let base_alb = d.albedo.xyz * tex.xyz * d.modulate.xyz;
        let alpha = clamp(d.albedo.w * tex.w * d.modulate.w * fade, 0.0, 1.0);
        if alpha <= 1e-4 {
            continue;
        }

        s_alb = mix(s_alb, base_alb, alpha * d.fades.x);

        let norm_w = alpha * d.normal_and_mix.w;
        if norm_w > 1e-4 {
            let base_local = normalize(vec3<f32>(
                dot(s_norm, d.decal_tangent.xyz),
                dot(s_norm, d.decal_bitangent.xyz),
                dot(s_norm, d.decal_up.xyz)
            ));
            let nt = normalize(d.normal_and_mix.xyz);
            let detail_w = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), nt, norm_w));
            let t_vec = base_local + vec3<f32>(0.0, 0.0, 1.0);
            let u_vec = detail_w * vec3<f32>(-1.0, -1.0, 1.0);
            let r_local = normalize(t_vec * (dot(t_vec, u_vec) / max(t_vec.z, 1e-4)) - u_vec);
            s_norm = normalize(
                d.decal_tangent.xyz * r_local.x +
                d.decal_bitangent.xyz * r_local.y +
                d.decal_up.xyz * r_local.z
            );
        }

        let orm_w = alpha * d.orm_and_mix.w;
        if orm_w > 1e-4 {
            s_ao = mix(s_ao, d.orm_and_mix.x, orm_w);
            s_rough = mix(s_rough, d.orm_and_mix.y, orm_w);
            s_met = mix(s_met, d.orm_and_mix.z, orm_w);
        }

        s_emit += d.emission_and_energy.xyz * d.modulate.xyz * (d.emission_and_energy.w * alpha);
    }

    surf.normal_and_valid = vec4<f32>(s_norm, 1.0);
    surf.albedo = vec4<f32>(s_alb, surf.albedo.w);
    surf.orm_and_mask.x = clamp(s_ao, 0.0, 1.0);
    surf.orm_and_mask.y = clamp(s_rough, 0.04, 1.0);
    surf.orm_and_mask.z = clamp(s_met, 0.0, 1.0);
    surf.emission = vec4<f32>(s_emit, 0.0);
    out_surfaces[idx] = surf;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn build_decal_test_scene(w: u32, h: u32) -> ClusteredDecalsInput {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 8.0), 60.0, w as f32 / h as f32);
        cam.near = 0.1;
        cam.far = 80.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cfg = DecalClusterConfig {
            width: w,
            height: h,
            cluster_dims: [8, 8, 12],
            near: cam.near,
            far: cam.far,
            depth_power: 2.0,
            max_decals_per_cluster: 32,
        };
        let mut input = ClusteredDecalsInput::from_camera(&cam, cfg);
        let vp = cam.view_projection_matrix();

        for py in 0..h {
            for px in 0..w {
                let ray = cam.viewport_to_ray(
                    Vec2::new(px as f32 + 0.5, py as f32 + 0.5),
                    w as f32,
                    h as f32,
                );
                if ray.direction.y < -1e-4 {
                    let t = -ray.origin.y / ray.direction.y;
                    let hp = ray.origin + ray.direction * t;
                    if t > 0.0 && hp.x.abs() < 6.0 && hp.z.abs() < 6.0 {
                        let clip = vp * Vec4::new(hp.x, hp.y, hp.z, 1.0);
                        let idx = (py as usize) * (w as usize) + (px as usize);
                        input.depth_ndc[idx] = (clip.z / clip.w).clamp(0.0, 1.0);
                        input.surfaces[idx] = ClusteredDecalSurface::opaque(
                            Vec3::Y,
                            [0.4, 0.4, 0.4, 1.0],
                            1.0,
                            0.8,
                            0.0,
                            [0.0; 3],
                            1,
                        );
                    }
                }
            }
        }

        // Decal 0: red glowing puddle patch at origin modifying albedo, normal, ORM, emission
        let mut d0 = PbrDecalDesc::new(Vec3::ZERO, Vec3::new(2.5, 2.0, 2.5), [0.9, 0.1, 0.1, 1.0]);
        d0.albedo_mix = 1.0;
        d0.normal_tangent = [0.2, 0.0, 0.98];
        d0.normal_mix = 0.7;
        d0.orm = [0.6, 0.1, 0.9];
        d0.orm_mix = 1.0;
        d0.emission = [1.0, 0.2, 0.05];
        d0.emission_energy = 2.0;
        d0.angle_fade = 0.5;
        d0.modulate = [1.0, 1.0, 1.0, 0.9];
        input.decals.push(d0);

        // Decal 1: rotated cyan atlas-textured decal off to the side
        let mut d1 = PbrDecalDesc::new(
            Vec3::new(3.2, 0.0, -1.5),
            Vec3::new(1.5, 1.5, 1.5),
            [1.0, 1.0, 1.0, 1.0],
        );
        d1.rotation = Quat::from_rotation_y(0.6);
        d1.cull_mask = 1;
        d1.atlas_layer = 0;
        input.atlas = DecalTextureAtlas {
            width: 2,
            height: 2,
            layer_count: 1,
            albedo_texels: vec![
                [0.1, 0.9, 1.0, 1.0],
                [0.2, 0.8, 0.9, 1.0],
                [0.0, 0.7, 1.0, 1.0],
                [0.3, 1.0, 0.9, 1.0],
            ],
        };
        input.decals.push(d1);

        input
    }

    #[test]
    fn obb_aabb_sat_and_angle_layer_mask_filtering() {
        // Rotated OBB clearly outside AABB
        let rot = Quat::from_rotation_y(0.7);
        let axes = [rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z];
        assert!(!obb_intersects_aabb(
            Vec3::new(5.0, 0.0, 0.0),
            axes,
            Vec3::ONE,
            Vec3::splat(-1.0),
            Vec3::splat(1.0)
        ));
        assert!(obb_intersects_aabb(
            Vec3::new(1.5, 0.0, 0.0),
            axes,
            Vec3::ONE,
            Vec3::splat(-1.0),
            Vec3::splat(1.0)
        ));

        let mut scene = build_decal_test_scene(32, 32);
        let out = evaluate_clustered_decals_cpu(&scene);
        assert!(out.populated_clusters > 0 && out.populated_clusters < out.cluster_headers.len());

        let center_surf = out.shaded_surfaces[16 * 32 + 16];
        assert!(
            center_surf.albedo[0] > 0.7 && center_surf.orm_and_mask[2] > 0.5,
            "center decal must tint albedo red and raise metallic, got {center_surf:?}"
        );
        assert!(
            center_surf.emission[0] > 0.5,
            "center decal must add emission"
        );

        // Layer mask mismatch skips decal completely
        scene.decals[0].cull_mask = 2;
        scene.decals[1].cull_mask = 2;
        let masked_out = evaluate_clustered_decals_cpu(&scene);
        let center_masked = masked_out.shaded_surfaces[16 * 32 + 16];
        assert!((center_masked.albedo[0] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn wgsl_clustered_decals_validates_and_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let scene = build_decal_test_scene(32, 32);

        let cpu_out = evaluate_clustered_decals_cpu(&scene);
        let gpu_out = evaluate_clustered_decals_gpu(Some(&gpu), &scene)
            .expect("GPU clustered decals dispatch");
        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        assert_eq!(cpu_out.cluster_headers, gpu_out.cluster_headers);
        assert_eq!(cpu_out.cluster_decal_indices, gpu_out.cluster_decal_indices);

        let mut max_err = 0.0_f32;
        for (a, b) in cpu_out
            .shaded_surfaces
            .iter()
            .zip(gpu_out.shaded_surfaces.iter())
        {
            for ch in 0..4 {
                max_err = max_err.max((a.albedo[ch] - b.albedo[ch]).abs());
                max_err = max_err.max((a.normal_and_valid[ch] - b.normal_and_valid[ch]).abs());
                max_err = max_err.max((a.emission[ch] - b.emission[ch]).abs());
            }
            for ch in 0..3 {
                max_err = max_err.max((a.orm_and_mask[ch] - b.orm_and_mask[ch]).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "clustered decals GPU/CPU parity err={max_err}"
        );
    }
}
