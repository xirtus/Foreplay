// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clustered Forward+ 3D Frustum Light Binning, 4-Split PSSM/CSM + Omni/Spot Shadow Atlas,
//! Temporal/Jitter Shadow Stabilization, and HDR `Rgba16Float` Exposure + AgX Tonemapping.
//!
//! Clean-room MPL-2.0 pure Rust + WGSL implementation.
//! - `Mirrors ClusterBuilderRD (servers/rendering/renderer_rd/cluster_builder_rd.h/.cpp)`
//! - `Mirrors RenderForwardClustered (servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp)`
//! - `Mirrors LightStorage / ShadowAtlas (servers/rendering/renderer_rd/storage_rd/light_storage.h/.cpp)`
//! - `Mirrors ToneMapper (servers/rendering/renderer_rd/effects/tone_mapper.cpp)`

use bevy_math::{Mat4, Vec2, Vec3, Vec4};

use crate::PerspectiveCamera3D;
pub use crate::gpu_scratch::{
    f16_bits_to_f32, f32_to_f16_bits, halton_sequence, linear_to_srgb_channel, octahedral_decode,
    octahedral_encode,
};
use crate::wgpu_backend::{HardwareLight3D, HardwareLightType};

/// Default horizontal frustum cluster tiles.
pub const DEFAULT_CLUSTER_GRID_X: u32 = 16;
/// Default vertical frustum cluster tiles.
pub const DEFAULT_CLUSTER_GRID_Y: u32 = 9;
/// Default logarithmic depth slices.
pub const DEFAULT_CLUSTER_GRID_Z: u32 = 24;
/// Maximum local lights stored per frustum cluster bin.
pub const DEFAULT_MAX_LIGHTS_PER_CLUSTER: u32 = 64;
/// Maximum total lights supported in a single Clustered Forward+ frame (well above 256).
pub const MAX_CLUSTERED_LIGHTS: usize = 1024;
/// Number of directional PSSM/CSM shadow cascades.
pub const CSM_CASCADE_COUNT: usize = 4;
/// Maximum shadow-casting spot lights packed onto the spot shadow atlas layer (`4 x 4`).
pub const MAX_SPOT_SHADOW_CASTERS: usize = 16;
/// Maximum shadow-casting omni (point) lights packed as 6-face cube atlas tiles.
pub const MAX_OMNI_SHADOW_CASTERS: usize = 4;
/// Default shadow map resolution per `texture_depth_2d_array` layer.
pub const DEFAULT_SHADOW_MAP_RESOLUTION: u32 = 1024;

// ----------------------------------------------------------------------------
// Clustered Forward+ Configuration & Light Descriptors
// ----------------------------------------------------------------------------

/// Frustum cluster grid parameters.
///
/// `Mirrors ClusterBuilderRD (servers/rendering/renderer_rd/cluster_builder_rd.h)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterGridConfig {
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub max_lights_per_cluster: u32,
}

impl Default for ClusterGridConfig {
    fn default() -> Self {
        Self {
            grid_x: DEFAULT_CLUSTER_GRID_X,
            grid_y: DEFAULT_CLUSTER_GRID_Y,
            grid_z: DEFAULT_CLUSTER_GRID_Z,
            max_lights_per_cluster: DEFAULT_MAX_LIGHTS_PER_CLUSTER,
        }
    }
}

impl ClusterGridConfig {
    /// Total number of 3D frustum clusters (`grid_x * grid_y * grid_z`).
    #[must_use]
    pub const fn total_clusters(&self) -> u32 {
        self.grid_x * self.grid_y * self.grid_z
    }

    /// Total capacity of the flat cluster light index table.
    #[must_use]
    pub const fn total_index_capacity(&self) -> usize {
        (self.total_clusters() as usize) * (self.max_lights_per_cluster as usize)
    }

    /// Compute logarithmic Z slice index for a positive view-space linear depth `linear_z`.
    #[must_use]
    pub fn depth_to_slice(&self, linear_z: f32, z_near: f32, z_far: f32) -> u32 {
        let near = z_near.max(1e-4);
        let far = z_far.max(near + 1e-3);
        let z = linear_z.clamp(near, far);
        let log_ratio = (far / near).ln().max(1e-6);
        let log_scale = (self.grid_z as f32) / log_ratio;
        let log_bias = -(self.grid_z as f32) * near.ln() / log_ratio;
        let slice = (z.ln() * log_scale + log_bias).floor();
        (slice.max(0.0) as u32).min(self.grid_z.saturating_sub(1))
    }

    /// Compute linear view-space depth at slice boundary `slice_idx in 0..=grid_z`.
    #[must_use]
    pub fn slice_depth(&self, slice_idx: u32, z_near: f32, z_far: f32) -> f32 {
        let near = z_near.max(1e-4);
        let far = z_far.max(near + 1e-3);
        let t = (slice_idx.min(self.grid_z) as f32) / (self.grid_z.max(1) as f32);
        near * (far / near).powf(t)
    }

    /// Linear cluster index `cx + cy * grid_x + cz * grid_x * grid_y`.
    #[must_use]
    pub const fn cluster_index(&self, cx: u32, cy: u32, cz: u32) -> usize {
        (cx + cy * self.grid_x + cz * self.grid_x * self.grid_y) as usize
    }
}

/// Rich 3D light descriptor supporting `Directional`, `Point` (omni), and `Spot` lights
/// with physically windowed distance falloff, inner/outer spot cones, and shadow parameters.
///
/// `Mirrors LightStorage::Light (servers/rendering/renderer_rd/storage_rd/light_storage.h)`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusteredLight3D {
    pub light_type: HardwareLightType,
    pub position: [f32; 3],
    /// Normalized world-space direction the light rays travel (used by `Directional` and `Spot`).
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub energy: f32,
    pub range: f32,
    /// Inner spotlight half-angle in radians (full intensity inside this cone).
    pub inner_cone_angle_rad: f32,
    /// Outer spotlight half-angle in radians (smoothly reaches zero at this cone edge).
    pub outer_cone_angle_rad: f32,
    /// Distance attenuation falloff exponent (2.0 = inverse-square physical falloff).
    pub attenuation_exponent: f32,
    pub cast_shadows: bool,
    pub shadow_bias: f32,
    pub shadow_normal_bias: f32,
    /// PCF/Poisson filter softness radius in shadow map texels.
    pub shadow_softness_texels: f32,
}

impl Default for ClusteredLight3D {
    fn default() -> Self {
        Self::directional([-0.5, -1.0, -0.5], [1.0, 1.0, 1.0], 1.0, true)
    }
}

impl ClusteredLight3D {
    /// Construct a directional sun/moon light.
    #[must_use]
    pub fn directional(
        direction: [f32; 3],
        color: [f32; 3],
        energy: f32,
        cast_shadows: bool,
    ) -> Self {
        let dir = Vec3::from_array(direction).normalize_or_zero();
        let d = if dir.length_squared() > 1e-6 {
            dir.to_array()
        } else {
            [0.0, -1.0, 0.0]
        };
        Self {
            light_type: HardwareLightType::Directional,
            position: [0.0, 10.0, 0.0],
            direction: d,
            color,
            energy: energy.max(0.0),
            range: 1000.0,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            attenuation_exponent: 2.0,
            cast_shadows,
            shadow_bias: 0.0015,
            shadow_normal_bias: 0.025,
            shadow_softness_texels: 1.5,
        }
    }

    /// Construct an omnidirectional point light.
    #[must_use]
    pub fn point(
        position: [f32; 3],
        color: [f32; 3],
        energy: f32,
        range: f32,
        cast_shadows: bool,
    ) -> Self {
        Self {
            light_type: HardwareLightType::Point,
            position,
            direction: [0.0, -1.0, 0.0],
            color,
            energy: energy.max(0.0),
            range: range.max(0.05),
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            attenuation_exponent: 2.0,
            cast_shadows,
            shadow_bias: 0.003,
            shadow_normal_bias: 0.03,
            shadow_softness_texels: 1.5,
        }
    }

    /// Construct a spotlight with explicit inner and outer cone half-angles (in radians).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn spot(
        position: [f32; 3],
        direction: [f32; 3],
        color: [f32; 3],
        energy: f32,
        range: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
        cast_shadows: bool,
    ) -> Self {
        let dir = Vec3::from_array(direction).normalize_or_zero();
        let d = if dir.length_squared() > 1e-6 {
            dir.to_array()
        } else {
            [0.0, -1.0, 0.0]
        };
        let outer = outer_cone_angle_rad.clamp(0.01, std::f32::consts::FRAC_PI_2 - 0.01);
        let inner = inner_cone_angle_rad.clamp(0.0, outer - 0.002);
        Self {
            light_type: HardwareLightType::Spot,
            position,
            direction: d,
            color,
            energy: energy.max(0.0),
            range: range.max(0.05),
            inner_cone_angle_rad: inner,
            outer_cone_angle_rad: outer,
            attenuation_exponent: 2.0,
            cast_shadows,
            shadow_bias: 0.002,
            shadow_normal_bias: 0.025,
            shadow_softness_texels: 1.5,
        }
    }
}

impl From<&HardwareLight3D> for ClusteredLight3D {
    fn from(l: &HardwareLight3D) -> Self {
        let dir = Vec3::from_array(l.direction).normalize_or_zero();
        let d = if dir.length_squared() > 1e-6 {
            dir.to_array()
        } else {
            [0.0, -1.0, 0.0]
        };
        match l.light_type {
            HardwareLightType::Directional => {
                Self::directional(d, l.color, l.energy, l.cast_shadows)
            }
            HardwareLightType::Point => {
                Self::point(l.position, l.color, l.energy, l.range, l.cast_shadows)
            }
            HardwareLightType::Spot => Self::spot(
                l.position,
                d,
                l.color,
                l.energy,
                l.range,
                25.0_f32.to_radians(),
                45.0_f32.to_radians(),
                l.cast_shadows,
            ),
        }
    }
}

impl From<HardwareLight3D> for ClusteredLight3D {
    fn from(l: HardwareLight3D) -> Self {
        Self::from(&l)
    }
}

/// Packed GPU light record (`80` bytes, 16-byte aligned) matching WGSL `GpuClusteredLight`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuClusteredLight {
    /// xyz = world-space position, w = attenuation range.
    pub position_range: [f32; 4],
    /// xyz = normalized world-space ray travel direction, w = light_type (0=Dir, 1=Point, 2=Spot).
    pub direction_type: [f32; 4],
    /// rgb = linear light color, w = energy.
    pub color_energy: [f32; 4],
    /// x = cos(inner_angle), y = cos(outer_angle), z = shadow_entry_start (<0 means unshadowed), w = shadow_bias.
    pub spot_shadow: [f32; 4],
    /// x = attenuation_exponent, y = shadow_normal_bias, z = shadow_entry_count, w = shadow_softness_texels.
    pub extra: [f32; 4],
}

impl Default for GpuClusteredLight {
    fn default() -> Self {
        Self {
            position_range: [0.0, 0.0, 0.0, 10.0],
            direction_type: [0.0, -1.0, 0.0, 0.0],
            color_energy: [0.0, 0.0, 0.0, 0.0],
            spot_shadow: [1.0, 0.70710677, -1.0, 0.002],
            extra: [2.0, 0.025, 0.0, 1.5],
        }
    }
}

impl GpuClusteredLight {
    /// Pack a `ClusteredLight3D` along with its optional shadow-atlas entry start and count.
    #[must_use]
    pub fn from_light(
        light: &ClusteredLight3D,
        shadow_entry_start: Option<u32>,
        shadow_entry_count: u32,
    ) -> Self {
        let dir = Vec3::from_array(light.direction).normalize_or_zero();
        let d = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::NEG_Y
        };
        let outer = light
            .outer_cone_angle_rad
            .clamp(0.01, std::f32::consts::FRAC_PI_2 - 0.01);
        let inner = light.inner_cone_angle_rad.clamp(0.0, outer - 0.001);
        Self {
            position_range: [
                light.position[0],
                light.position[1],
                light.position[2],
                light.range.max(0.05),
            ],
            direction_type: [d.x, d.y, d.z, (light.light_type as u32) as f32],
            color_energy: [
                light.color[0].max(0.0),
                light.color[1].max(0.0),
                light.color[2].max(0.0),
                light.energy.max(0.0),
            ],
            spot_shadow: [
                inner.cos(),
                outer.cos(),
                shadow_entry_start.map_or(-1.0, |idx| idx as f32),
                light.shadow_bias,
            ],
            extra: [
                light.attenuation_exponent.clamp(0.25, 8.0),
                light.shadow_normal_bias,
                shadow_entry_count as f32,
                light.shadow_softness_texels.clamp(0.0, 6.0),
            ],
        }
    }
}

/// View-space AABB for a single 3D frustum cluster.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterAabb {
    pub min_bounds: [f32; 4],
    pub max_bounds: [f32; 4],
}

/// Uniform block for the Clustered Forward+ GPU compute binning shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuClusterUniforms {
    pub view: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    /// x = grid_x, y = grid_y, z = grid_z, w = max_lights_per_cluster
    pub grid_dims: [u32; 4],
    /// x = viewport_width, y = viewport_height, z = total_lights, w = directional_count
    pub screen_and_counts: [u32; 4],
    /// x = z_near, y = z_far, z = log_scale, w = log_bias
    pub depth_params: [f32; 4],
}

impl GpuClusterUniforms {
    /// Build GPU cluster uniforms from camera, viewport, cluster grid, and light counts.
    #[must_use]
    pub fn from_camera(
        camera: &PerspectiveCamera3D,
        viewport_width: u32,
        viewport_height: u32,
        grid: ClusterGridConfig,
        total_lights: u32,
        directional_count: u32,
    ) -> Self {
        let mut cam = *camera;
        cam.aspect_ratio = (viewport_width.max(1) as f32) / (viewport_height.max(1) as f32);
        let view = cam.view_matrix();
        let inv_proj = cam.projection_matrix().inverse();
        let near = cam.near.max(1e-4);
        let far = cam.far.max(near + 1e-3);
        let log_ratio = (far / near).ln().max(1e-6);
        let log_scale = (grid.grid_z as f32) / log_ratio;
        let log_bias = -(grid.grid_z as f32) * near.ln() / log_ratio;
        Self {
            view: view.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            grid_dims: [
                grid.grid_x,
                grid.grid_y,
                grid.grid_z,
                grid.max_lights_per_cluster,
            ],
            screen_and_counts: [
                viewport_width.max(1),
                viewport_height.max(1),
                total_lights,
                directional_count,
            ],
            depth_params: [near, far, log_scale, log_bias],
        }
    }
}

/// Result of CPU cluster binning (matches GPU compute binning layout bit-for-bit).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuClusterBinResult {
    pub config: ClusterGridConfig,
    pub aabbs: Vec<ClusterAabb>,
    pub cluster_counts: Vec<u32>,
    pub cluster_indices: Vec<u32>,
    pub total_assignments: usize,
    pub max_lights_in_any_cluster: u32,
}

impl CpuClusterBinResult {
    /// Read the binned local light indices for cluster `(cx, cy, cz)`.
    #[must_use]
    pub fn lights_in_cluster(&self, cx: u32, cy: u32, cz: u32) -> &[u32] {
        let idx = self.config.cluster_index(cx, cy, cz);
        let count = self.cluster_counts[idx] as usize;
        let base = idx * (self.config.max_lights_per_cluster as usize);
        &self.cluster_indices[base..base + count]
    }
}

/// Unproject an NDC point `(ndc_x, ndc_y, 0.0)` onto the view-space near plane (`z = -z_near`).
#[inline]
#[must_use]
fn unproject_near_plane(inv_proj: Mat4, ndc_x: f32, ndc_y: f32) -> Vec3 {
    let p = inv_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    if p.w.abs() > 1e-7 {
        p.truncate() / p.w
    } else {
        p.truncate()
    }
}

/// Compute the view-space AABB for cluster `(cx, cy, cz)`.
///
/// Matches `compute_cluster_aabb` in [`CLUSTER_BINNING_COMPUTE_WGSL`].
#[must_use]
pub fn compute_single_cluster_aabb(
    inv_proj: Mat4,
    grid: ClusterGridConfig,
    z_near: f32,
    z_far: f32,
    cx: u32,
    cy: u32,
    cz: u32,
) -> ClusterAabb {
    let u0 = (cx as f32) / (grid.grid_x.max(1) as f32);
    let u1 = ((cx + 1) as f32) / (grid.grid_x.max(1) as f32);
    let v0 = (cy as f32) / (grid.grid_y.max(1) as f32);
    let v1 = ((cy + 1) as f32) / (grid.grid_y.max(1) as f32);

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    // Screen y=0 is top (ndc_y=+1), y=height is bottom (ndc_y=-1).
    let ndc_y_top = 1.0 - 2.0 * v0;
    let ndc_y_bot = 1.0 - 2.0 * v1;

    let c0 = unproject_near_plane(inv_proj, ndc_x0, ndc_y_bot);
    let c1 = unproject_near_plane(inv_proj, ndc_x1, ndc_y_bot);
    let c2 = unproject_near_plane(inv_proj, ndc_x0, ndc_y_top);
    let c3 = unproject_near_plane(inv_proj, ndc_x1, ndc_y_top);

    let near = z_near.max(1e-4);
    let slice_near = grid.slice_depth(cz, near, z_far);
    let slice_far = grid.slice_depth(cz + 1, near, z_far);
    let scale_near = slice_near / near;
    let scale_far = slice_far / near;

    let corners = [
        c0 * scale_near,
        c1 * scale_near,
        c2 * scale_near,
        c3 * scale_near,
        c0 * scale_far,
        c1 * scale_far,
        c2 * scale_far,
        c3 * scale_far,
    ];

    let mut min_v = corners[0];
    let mut max_v = corners[0];
    for pt in &corners[1..] {
        min_v = min_v.min(*pt);
        max_v = max_v.max(*pt);
    }

    ClusterAabb {
        min_bounds: [min_v.x, min_v.y, min_v.z, 0.0],
        max_bounds: [max_v.x, max_v.y, max_v.z, 0.0],
    }
}

/// Compute all frustum cluster AABBs on the CPU.
#[must_use]
pub fn compute_cluster_aabbs_cpu(
    camera: &PerspectiveCamera3D,
    viewport_width: u32,
    viewport_height: u32,
    grid: ClusterGridConfig,
) -> Vec<ClusterAabb> {
    let mut cam = *camera;
    cam.aspect_ratio = (viewport_width.max(1) as f32) / (viewport_height.max(1) as f32);
    let inv_proj = cam.projection_matrix().inverse();

    let total = grid.total_clusters() as usize;
    let mut aabbs = vec![
        ClusterAabb {
            min_bounds: [0.0; 4],
            max_bounds: [0.0; 4],
        };
        total
    ];
    for cz in 0..grid.grid_z {
        for cy in 0..grid.grid_y {
            for cx in 0..grid.grid_x {
                let idx = grid.cluster_index(cx, cy, cz);
                aabbs[idx] =
                    compute_single_cluster_aabb(inv_proj, grid, cam.near, cam.far, cx, cy, cz);
            }
        }
    }
    aabbs
}

/// Sphere-vs-AABB intersection test in view space.
#[inline]
#[must_use]
pub fn sphere_intersects_aabb(center: Vec3, radius: f32, aabb_min: Vec3, aabb_max: Vec3) -> bool {
    let closest = center.clamp(aabb_min, aabb_max);
    let diff = center - closest;
    diff.length_squared() <= radius * radius
}

/// Tight spotlight cone-vs-cluster-AABB intersection test in view space.
#[inline]
#[must_use]
pub fn spot_cone_intersects_aabb(
    apex_vs: Vec3,
    dir_vs: Vec3,
    range: f32,
    cos_outer: f32,
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> bool {
    if !sphere_intersects_aabb(apex_vs, range, aabb_min, aabb_max) {
        return false;
    }
    if cos_outer <= 0.0 {
        return true;
    }
    let center = (aabb_min + aabb_max) * 0.5;
    let radius = (aabb_max - center).length();
    let v = center - apex_vs;
    let v_len_sq = v.length_squared();
    let v1_len = v.dot(dir_vs);
    let sin_outer = (1.0 - cos_outer * cos_outer).max(0.0).sqrt();
    let dist_closest =
        cos_outer * (v_len_sq - v1_len * v1_len).max(0.0).sqrt() - v1_len * sin_outer;

    let angle_cull = dist_closest > radius;
    let front_cull = v1_len > radius + range;
    let back_cull = v1_len < -radius;
    !(angle_cull || front_cull || back_cull)
}

/// Bin up to `MAX_CLUSTERED_LIGHTS` local (Point & Spot) lights into 3D frustum clusters on CPU.
///
/// Directional lights are handled globally (they affect every cluster and are kept in the leading
/// `[0..directional_count)` slice when sorted by [`partition_and_pack_lights`]).
///
/// `Mirrors ClusterBuilderRD::bake_cluster (servers/rendering/renderer_rd/cluster_builder_rd.cpp)`
#[must_use]
pub fn bin_lights_cpu(
    camera: &PerspectiveCamera3D,
    viewport_width: u32,
    viewport_height: u32,
    grid: ClusterGridConfig,
    gpu_lights: &[GpuClusteredLight],
) -> CpuClusterBinResult {
    let mut cam = *camera;
    cam.aspect_ratio = (viewport_width.max(1) as f32) / (viewport_height.max(1) as f32);
    let view = cam.view_matrix();

    let aabbs = compute_cluster_aabbs_cpu(&cam, viewport_width, viewport_height, grid);
    let total_clusters = grid.total_clusters() as usize;
    let max_per_cluster = grid.max_lights_per_cluster as usize;
    let mut cluster_counts = vec![0u32; total_clusters];
    let mut cluster_indices = vec![0u32; total_clusters * max_per_cluster];

    let light_count = gpu_lights.len().min(MAX_CLUSTERED_LIGHTS);
    let mut total_assignments = 0usize;
    let mut max_lights_in_any_cluster = 0u32;

    for (cluster_idx, aabb) in aabbs.iter().enumerate() {
        let aabb_min = Vec3::new(aabb.min_bounds[0], aabb.min_bounds[1], aabb.min_bounds[2]);
        let aabb_max = Vec3::new(aabb.max_bounds[0], aabb.max_bounds[1], aabb.max_bounds[2]);
        let base = cluster_idx * max_per_cluster;
        let mut count = 0u32;

        for (light_idx, light) in gpu_lights.iter().take(light_count).enumerate() {
            let ltype = light.direction_type[3] as u32;
            if ltype == 0 {
                // Directional lights are evaluated in the dedicated directional pass.
                continue;
            }
            if count as usize >= max_per_cluster {
                break;
            }
            let pos_ws = Vec3::new(
                light.position_range[0],
                light.position_range[1],
                light.position_range[2],
            );
            let range = light.position_range[3];
            let pos_vs = (view * Vec4::new(pos_ws.x, pos_ws.y, pos_ws.z, 1.0)).truncate();

            let intersects = if ltype == 1 {
                sphere_intersects_aabb(pos_vs, range, aabb_min, aabb_max)
            } else {
                let dir_ws = Vec3::new(
                    light.direction_type[0],
                    light.direction_type[1],
                    light.direction_type[2],
                )
                .normalize_or_zero();
                let dir_vs = (view * Vec4::new(dir_ws.x, dir_ws.y, dir_ws.z, 0.0))
                    .truncate()
                    .normalize_or_zero();
                let cos_outer = light.spot_shadow[1];
                spot_cone_intersects_aabb(pos_vs, dir_vs, range, cos_outer, aabb_min, aabb_max)
            };

            if intersects {
                cluster_indices[base + count as usize] = light_idx as u32;
                count += 1;
            }
        }

        cluster_counts[cluster_idx] = count;
        total_assignments += count as usize;
        max_lights_in_any_cluster = max_lights_in_any_cluster.max(count);
    }

    CpuClusterBinResult {
        config: grid,
        aabbs,
        cluster_counts,
        cluster_indices,
        total_assignments,
        max_lights_in_any_cluster,
    }
}

/// Evaluate physical light direction `L` (pointing from surface to light) and scalar attenuation
/// (distance window + spot cone smoothstep) for any `ClusteredLight3D` on CPU.
///
/// Mirrors the exact WGSL light attenuation equation used in `WgpuRenderDevice`.
#[must_use]
pub fn evaluate_light_attenuation(light: &ClusteredLight3D, world_pos: Vec3) -> (Vec3, f32) {
    match light.light_type {
        HardwareLightType::Directional => {
            let l = -Vec3::from_array(light.direction).normalize_or_zero();
            (
                if l.length_squared() > 1e-6 {
                    l
                } else {
                    Vec3::Y
                },
                1.0,
            )
        }
        HardwareLightType::Point | HardwareLightType::Spot => {
            let light_pos = Vec3::from_array(light.position);
            let to_light = light_pos - world_pos;
            let dist_sq = to_light.length_squared();
            let dist = dist_sq.sqrt();
            let range = light.range.max(0.05);
            if dist >= range || dist <= 1e-6 {
                return (Vec3::Y, 0.0);
            }
            let l_dir = to_light / dist;

            // Smooth windowed distance falloff (Karis/UE4 & Godot 4 energy-conserving window)
            let d_norm = (dist / range).clamp(0.0, 1.0);
            let d2 = d_norm * d_norm;
            let window = (1.0 - d2 * d2).max(0.0);
            let window_sq = window * window;
            let exp = light.attenuation_exponent.clamp(0.25, 8.0);
            let dist_atten = window_sq / (dist.powf(exp) + 0.05);

            if light.light_type == HardwareLightType::Point {
                return (l_dir, dist_atten);
            }

            // Spotlight cone attenuation: direction is ray travel direction from light to scene.
            let spot_dir = Vec3::from_array(light.direction).normalize_or_zero();
            let cos_theta = spot_dir.dot(-l_dir);
            let outer = light
                .outer_cone_angle_rad
                .clamp(0.01, std::f32::consts::FRAC_PI_2 - 0.01);
            let inner = light.inner_cone_angle_rad.clamp(0.0, outer - 0.001);
            let cos_inner = inner.cos();
            let cos_outer = outer.cos();
            let t = ((cos_theta - cos_outer) / (cos_inner - cos_outer).max(1e-4)).clamp(0.0, 1.0);
            let cone_atten = t * t * (3.0 - 2.0 * t);

            (l_dir, dist_atten * cone_atten)
        }
    }
}

/// WGSL compute shader for 3D frustum cluster AABB generation & lock-free light binning.
///
/// `Mirrors cluster_render.glsl (servers/rendering/renderer_rd/shaders/cluster_render.glsl)`
pub const CLUSTER_BINNING_COMPUTE_WGSL: &str = r#"
struct GpuClusteredLight {
    position_range: vec4<f32>,
    direction_type: vec4<f32>,
    color_energy: vec4<f32>,
    spot_shadow: vec4<f32>,
    extra: vec4<f32>,
};

struct ClusterAabb {
    min_bounds: vec4<f32>,
    max_bounds: vec4<f32>,
};

struct ClusterUniforms {
    view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    grid_dims: vec4<u32>,         // x, y, z, max_lights_per_cluster
    screen_and_counts: vec4<u32>, // width, height, total_lights, directional_count
    depth_params: vec4<f32>,      // near, far, log_scale, log_bias
};

@group(0) @binding(0) var<uniform> u_cluster: ClusterUniforms;
@group(0) @binding(1) var<storage, read> s_lights: array<GpuClusteredLight>;
@group(0) @binding(2) var<storage, read_write> s_aabbs: array<ClusterAabb>;
@group(0) @binding(3) var<storage, read_write> s_cluster_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> s_cluster_indices: array<u32>;

fn unproject_near_plane(ndc_x: f32, ndc_y: f32) -> vec3<f32> {
    let p = u_cluster.inv_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    if (abs(p.w) > 1e-7) {
        return p.xyz / p.w;
    }
    return p.xyz;
}

fn slice_depth(slice_idx: u32) -> f32 {
    let near = max(u_cluster.depth_params.x, 1e-4);
    let far = max(u_cluster.depth_params.y, near + 1e-3);
    let gz = f32(max(u_cluster.grid_dims.z, 1u));
    let t = f32(min(slice_idx, u_cluster.grid_dims.z)) / gz;
    return near * pow(far / near, t);
}

fn compute_cluster_aabb(cx: u32, cy: u32, cz: u32) -> ClusterAabb {
    let gx = f32(max(u_cluster.grid_dims.x, 1u));
    let gy = f32(max(u_cluster.grid_dims.y, 1u));

    let u0 = f32(cx) / gx;
    let u1 = f32(cx + 1u) / gx;
    let v0 = f32(cy) / gy;
    let v1 = f32(cy + 1u) / gy;

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    let ndc_y_top = 1.0 - 2.0 * v0;
    let ndc_y_bot = 1.0 - 2.0 * v1;

    let c0 = unproject_near_plane(ndc_x0, ndc_y_bot);
    let c1 = unproject_near_plane(ndc_x1, ndc_y_bot);
    let c2 = unproject_near_plane(ndc_x0, ndc_y_top);
    let c3 = unproject_near_plane(ndc_x1, ndc_y_top);

    let near = max(u_cluster.depth_params.x, 1e-4);
    let s_near = slice_depth(cz) / near;
    let s_far = slice_depth(cz + 1u) / near;

    let p0 = c0 * s_near;
    let p1 = c1 * s_near;
    let p2 = c2 * s_near;
    let p3 = c3 * s_near;
    let p4 = c0 * s_far;
    let p5 = c1 * s_far;
    let p6 = c2 * s_far;
    let p7 = c3 * s_far;

    var mn = min(min(min(p0, p1), min(p2, p3)), min(min(p4, p5), min(p6, p7)));
    var mx = max(max(max(p0, p1), max(p2, p3)), max(max(p4, p5), max(p6, p7)));

    var out: ClusterAabb;
    out.min_bounds = vec4<f32>(mn, 0.0);
    out.max_bounds = vec4<f32>(mx, 0.0);
    return out;
}

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    let closest = clamp(center, aabb_min, aabb_max);
    let diff = center - closest;
    return dot(diff, diff) <= radius * radius;
}

fn spot_cone_intersects_aabb(
    apex_vs: vec3<f32>,
    dir_vs: vec3<f32>,
    range: f32,
    cos_outer: f32,
    aabb_min: vec3<f32>,
    aabb_max: vec3<f32>
) -> bool {
    if (!sphere_intersects_aabb(apex_vs, range, aabb_min, aabb_max)) {
        return false;
    }
    if (cos_outer <= 0.0) {
        return true;
    }
    let center = (aabb_min + aabb_max) * 0.5;
    let radius = length(aabb_max - center);
    let v = center - apex_vs;
    let v_len_sq = dot(v, v);
    let v1_len = dot(v, dir_vs);
    let sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 0.0));
    let dist_closest = cos_outer * sqrt(max(v_len_sq - v1_len * v1_len, 0.0)) - v1_len * sin_outer;

    let angle_cull = dist_closest > radius;
    let front_cull = v1_len > radius + range;
    let back_cull = v1_len < -radius;
    return !(angle_cull || front_cull || back_cull);
}

@compute @workgroup_size(4, 4, 4)
fn cs_cluster_cull_lights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = u_cluster.grid_dims.x;
    let gy = u_cluster.grid_dims.y;
    let gz = u_cluster.grid_dims.z;
    if (gid.x >= gx || gid.y >= gy || gid.z >= gz) {
        return;
    }

    let cluster_idx = gid.x + gid.y * gx + gid.z * gx * gy;
    let aabb = compute_cluster_aabb(gid.x, gid.y, gid.z);
    s_aabbs[cluster_idx] = aabb;

    let aabb_min = aabb.min_bounds.xyz;
    let aabb_max = aabb.max_bounds.xyz;
    let max_per = u_cluster.grid_dims.w;
    let total_lights = u_cluster.screen_and_counts.z;
    let base = cluster_idx * max_per;

    var count = 0u;
    for (var i = 0u; i < total_lights; i = i + 1u) {
        let light = s_lights[i];
        let ltype = u32(light.direction_type.w + 0.5);
        if (ltype == 0u) {
            continue;
        }
        if (count >= max_per) {
            break;
        }

        let pos_vs = (u_cluster.view * vec4<f32>(light.position_range.xyz, 1.0)).xyz;
        let range = light.position_range.w;

        var hit = false;
        if (ltype == 1u) {
            hit = sphere_intersects_aabb(pos_vs, range, aabb_min, aabb_max);
        } else {
            let dir_vs = normalize((u_cluster.view * vec4<f32>(light.direction_type.xyz, 0.0)).xyz);
            hit = spot_cone_intersects_aabb(pos_vs, dir_vs, range, light.spot_shadow.y, aabb_min, aabb_max);
        }

        if (hit) {
            s_cluster_indices[base + count] = i;
            count = count + 1u;
        }
    }

    s_cluster_counts[cluster_idx] = count;
}
"#;

// ----------------------------------------------------------------------------
// 4-Split PSSM/CSM, Omni/Spot Shadow Atlas & Temporal Jitter Stabilization
// ----------------------------------------------------------------------------

/// Shadow stabilization policy for directional cascades and foliage/thin edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShadowStabilizationMode {
    /// Raw per-frame frustum fit (no texel snapping; provided for baseline shimmer comparison).
    RawUnsnapped,
    /// Classic world-space texel-snapped bounding-sphere cascades (eliminates camera-crawl shimmer).
    TexelSnapped,
    /// Texel-snapped cascades + velocity-damped Halton(2,3) sub-texel micro-jitter + world-locked
    /// Vogel/Poisson PCF phase rotation so thin foliage needles and grazing edges never shimmer.
    #[default]
    TemporalJitterStabilized,
}

/// Configuration for the 4-split PSSM/CSM + omni/spot shadow atlas.
///
/// `Mirrors DirectionalLight3D PSSM & ShadowAtlas (servers/rendering/renderer_rd/storage_rd/light_storage.h)`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowConfig {
    /// Resolution (width == height) of each `texture_depth_2d_array` layer.
    pub layer_resolution: u32,
    /// Practical split scheme lambda in `[0.0, 1.0]` (0 = uniform, 1 = logarithmic; 0.75 default).
    pub pssm_lambda: f32,
    /// Maximum view-space distance covered by the 4th directional shadow cascade.
    pub max_shadow_distance: f32,
    /// Extra depth distance behind the frustum bounding sphere to catch off-camera shadow casters.
    pub cascade_back_padding: f32,
    /// Cross-fade blend margin between adjacent cascades as a fraction of cascade span.
    pub cascade_blend_margin: f32,
    /// Shadow edge stabilization strategy.
    pub stabilization_mode: ShadowStabilizationMode,
    /// Frame counter used to drive deterministic Halton(2,3) micro-jitter & IGN rotation phase.
    pub frame_index: u32,
    /// Sub-texel jitter amplitude in texels (`<= 0.5`, default `0.35`).
    pub jitter_amplitude_texels: f32,
    /// Camera world displacement from previous frame (used to damp jitter to zero when static).
    pub camera_motion_delta: f32,
    /// If true, lock sub-texel jitter to zero when `camera_motion_delta < 1e-4`.
    pub lock_jitter_when_static: bool,
    /// PCF/Poisson filter softness multiplier (`1.0` default).
    pub pcf_softness_scale: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            layer_resolution: DEFAULT_SHADOW_MAP_RESOLUTION,
            pssm_lambda: 0.75,
            max_shadow_distance: 100.0,
            cascade_back_padding: 40.0,
            cascade_blend_margin: 0.12,
            stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
            frame_index: 0,
            jitter_amplitude_texels: 0.35,
            camera_motion_delta: 0.0,
            lock_jitter_when_static: true,
            pcf_softness_scale: 1.0,
        }
    }
}

/// Compute velocity-damped Halton(2,3) sub-texel shadow jitter in `[-amplitude, +amplitude]` texels.
///
/// When `config.stabilization_mode != TemporalJitterStabilized`, returns `Vec2::ZERO`.
/// When `lock_jitter_when_static` is enabled and camera motion is negligible, smoothly damps
/// jitter to `Vec2::ZERO` so static shots remain bit-exact while moving foliage edges stabilize.
#[must_use]
pub fn compute_temporal_shadow_jitter(config: &ShadowConfig) -> Vec2 {
    if config.stabilization_mode != ShadowStabilizationMode::TemporalJitterStabilized {
        return Vec2::ZERO;
    }
    let motion_weight = if config.lock_jitter_when_static {
        (config.camera_motion_delta / 0.02).clamp(0.0, 1.0)
    } else {
        1.0
    };
    if motion_weight <= 1e-6 {
        return Vec2::ZERO;
    }
    let idx = (config.frame_index % 16) + 1;
    let hx = halton_sequence(idx, 2) - 0.5;
    let hy = halton_sequence(idx, 3) - 0.5;
    let amp = config.jitter_amplitude_texels.clamp(0.0, 0.5) * motion_weight;
    Vec2::new(hx * 2.0 * amp, hy * 2.0 * amp)
}

/// 2D Vogel disk sample for evenly distributed Poisson/PCF soft shadow filtering.
#[must_use]
pub fn vogel_disk_sample(sample_idx: u32, sample_count: u32, phi_offset: f32) -> Vec2 {
    const GOLDEN_ANGLE: f32 = 2.399_963_2; // pi * (3 - sqrt(5))
    let r = ((sample_idx as f32 + 0.5) / (sample_count.max(1) as f32)).sqrt();
    let theta = (sample_idx as f32) * GOLDEN_ANGLE + phi_offset;
    Vec2::new(r * theta.cos(), r * theta.sin())
}

/// Packed GPU descriptor for one PSSM/CSM directional shadow cascade (`80` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCsmCascade {
    pub light_view_proj: [[f32; 4]; 4],
    /// x = split_near, y = split_far, z = texel_world_size, w = layer_index as f32
    pub split_params: [f32; 4],
}

impl Default for GpuCsmCascade {
    fn default() -> Self {
        Self {
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            split_params: [0.1, 25.0, 0.05, 0.0],
        }
    }
}

/// Packed GPU descriptor for one Spot or Omni-face shadow atlas entry (`96` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuShadowEntry {
    pub light_view_proj: [[f32; 4]; 4],
    /// xy = normalized atlas uv_offset, zw = normalized atlas uv_scale
    pub atlas_rect: [f32; 4],
    /// x = layer_index as f32, y = depth_bias, z = normal_bias, w = filter_radius_texels
    pub params: [f32; 4],
}

impl Default for GpuShadowEntry {
    fn default() -> Self {
        Self {
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            atlas_rect: [0.0, 0.0, 1.0, 1.0],
            params: [0.0, 0.002, 0.025, 1.5],
        }
    }
}

/// Single shadow depth rasterization job (either a CSM cascade layer or a spot/omni atlas tile).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowRenderJob {
    pub layer: u32,
    pub viewport_px: [u32; 4], // x, y, width, height
    pub light_view_proj: Mat4,
}

/// Complete per-frame shadow layout: 4 CSM cascades + packed Spot & Omni atlas entries.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowAtlasPlan {
    pub layer_resolution: u32,
    pub total_layers: u32,
    pub cascades: [GpuCsmCascade; CSM_CASCADE_COUNT],
    pub shadow_entries: Vec<GpuShadowEntry>,
    pub render_jobs: Vec<ShadowRenderJob>,
    pub spot_shadow_count: u32,
    pub omni_shadow_count: u32,
    pub cascade_jitter_texels: [f32; 2],
}

/// Compute Practical Split Scheme (PSSM) cascade split boundaries `[near, s1, s2, s3, far]`.
///
/// `Mirrors DirectionalLight3D PSSM splits (servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp)`
#[must_use]
pub fn compute_pssm_splits(near: f32, far: f32, lambda: f32) -> [f32; CSM_CASCADE_COUNT + 1] {
    let n = near.max(1e-3);
    let f = far.max(n + 0.5);
    let lam = lambda.clamp(0.0, 1.0);
    let mut splits = [n; CSM_CASCADE_COUNT + 1];
    splits[0] = n;
    for (i, split) in splits.iter_mut().enumerate().skip(1) {
        let p = (i as f32) / (CSM_CASCADE_COUNT as f32);
        let log_split = n * (f / n).powf(p);
        let uni_split = n + (f - n) * p;
        *split = lam * log_split + (1.0 - lam) * uni_split;
    }
    splits[CSM_CASCADE_COUNT] = f;
    splits
}

/// Build a right-handed look-at view matrix suitable for wgpu shadow projection.
#[must_use]
fn shadow_look_at_rh(eye: Vec3, target: Vec3, up_hint: Vec3) -> Mat4 {
    let f = (target - eye).normalize_or_zero();
    let mut up = up_hint.normalize_or_zero();
    if f.dot(up).abs() > 0.995 {
        up = if f.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
    }
    let s = f.cross(up).normalize_or_zero();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Build a right-handed orthographic projection matrix for wgpu `[0, 1]` depth.
#[must_use]
fn shadow_ortho_rh_01(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rml = (right - left).max(1e-5);
    let tmb = (top - bottom).max(1e-5);
    let fmn = (far - near).max(1e-5);
    Mat4::from_cols(
        Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0 / fmn, 0.0),
        Vec4::new(
            -(right + left) / rml,
            -(top + bottom) / tmb,
            -near / fmn,
            1.0,
        ),
    )
}

/// Build a right-handed perspective projection matrix for wgpu `[0, 1]` depth.
#[must_use]
fn shadow_perspective_rh_01(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let n = near.max(1e-3);
    let f = far.max(n + 1e-2);
    let inv_len = 1.0 / (n - f);
    let focal = 1.0 / (fov_y_radians.clamp(0.05, std::f32::consts::PI - 0.05) * 0.5).tan();
    let a = focal / aspect.max(1e-3);
    let b = focal;
    let c = f * inv_len;
    let d = (n * f) * inv_len;
    Mat4::from_cols(
        Vec4::new(a, 0.0, 0.0, 0.0),
        Vec4::new(0.0, b, 0.0, 0.0),
        Vec4::new(0.0, 0.0, c, -1.0),
        Vec4::new(0.0, 0.0, d, 0.0),
    )
}

/// Compute 4 texel-snapped (and optionally temporally jitter-stabilized) PSSM/CSM cascades.
///
/// Uses bounding-sphere framing around each frustum sub-slice so rotating the camera never changes
/// the cascade orthographic extents, then snaps the light-space projection origin to exact shadow
/// texel multiples to prevent translation shimmer.
#[must_use]
pub fn compute_csm_cascades(
    camera: &PerspectiveCamera3D,
    viewport_width: u32,
    viewport_height: u32,
    light_direction: Vec3,
    config: &ShadowConfig,
) -> [GpuCsmCascade; CSM_CASCADE_COUNT] {
    let mut cam = *camera;
    cam.aspect_ratio = (viewport_width.max(1) as f32) / (viewport_height.max(1) as f32);
    let light_dir = {
        let d = light_direction.normalize_or_zero();
        if d.length_squared() > 1e-6 {
            d
        } else {
            Vec3::new(-0.5, -1.0, -0.5).normalize()
        }
    };

    let shadow_far = cam.far.min(config.max_shadow_distance.max(cam.near + 1.0));
    let splits = compute_pssm_splits(cam.near, shadow_far, config.pssm_lambda);
    let inv_view = cam.view_matrix().inverse();
    let tan_half_fov = (cam.fov_y_radians * 0.5).tan();
    let res = config.layer_resolution.max(64) as f32;
    let jitter_texels = compute_temporal_shadow_jitter(config);

    let mut cascades = [GpuCsmCascade::default(); CSM_CASCADE_COUNT];

    for c in 0..CSM_CASCADE_COUNT {
        let z0 = splits[c];
        let z1 = splits[c + 1];

        let h0 = z0 * tan_half_fov;
        let w0 = h0 * cam.aspect_ratio;
        let h1 = z1 * tan_half_fov;
        let w1 = h1 * cam.aspect_ratio;

        let frustum_vs = [
            Vec3::new(-w0, -h0, -z0),
            Vec3::new(w0, -h0, -z0),
            Vec3::new(w0, h0, -z0),
            Vec3::new(-w0, h0, -z0),
            Vec3::new(-w1, -h1, -z1),
            Vec3::new(w1, -h1, -z1),
            Vec3::new(w1, h1, -z1),
            Vec3::new(-w1, h1, -z1),
        ];

        let mut frustum_ws = [Vec3::ZERO; 8];
        let mut center = Vec3::ZERO;
        for i in 0..8 {
            frustum_ws[i] = inv_view.transform_point3(frustum_vs[i]);
            center += frustum_ws[i];
        }
        center /= 8.0;

        let mut radius = 0.0_f32;
        for pt in &frustum_ws {
            radius = radius.max((*pt - center).length());
        }
        // Quantize bounding-sphere radius to prevent float jitter during camera rotation
        radius = ((radius * 16.0).ceil() / 16.0).max(1.0);
        let texel_world_size = (2.0 * radius) / res;

        let light_view_raw = shadow_look_at_rh(
            center - light_dir * (radius + config.cascade_back_padding),
            center,
            Vec3::Y,
        );

        let (light_view, ortho_left, ortho_right, ortho_bottom, ortho_top) = match config
            .stabilization_mode
        {
            ShadowStabilizationMode::RawUnsnapped => {
                (light_view_raw, -radius, radius, -radius, radius)
            }
            ShadowStabilizationMode::TexelSnapped
            | ShadowStabilizationMode::TemporalJitterStabilized => {
                // Build a stable origin-anchored light view so texel snapping locks strictly
                // to the world-space texel grid regardless of camera movement.
                let origin_view = shadow_look_at_rh(Vec3::ZERO, light_dir, Vec3::Y);
                let center_ls = origin_view.transform_point3(center);
                let snapped_x = (center_ls.x / texel_world_size).floor() * texel_world_size
                    + jitter_texels.x * texel_world_size;
                let snapped_y = (center_ls.y / texel_world_size).floor() * texel_world_size
                    + jitter_texels.y * texel_world_size;

                let snapped_center_ls = Vec3::new(snapped_x, snapped_y, center_ls.z);
                let snapped_center_ws = origin_view.inverse().transform_point3(snapped_center_ls);
                let view_mat = shadow_look_at_rh(
                    snapped_center_ws - light_dir * (radius + config.cascade_back_padding),
                    snapped_center_ws,
                    Vec3::Y,
                );
                (view_mat, -radius, radius, -radius, radius)
            }
        };

        let ortho_near = 0.1_f32;
        let ortho_far = radius * 2.0 + config.cascade_back_padding * 2.0;
        let light_proj = shadow_ortho_rh_01(
            ortho_left,
            ortho_right,
            ortho_bottom,
            ortho_top,
            ortho_near,
            ortho_far,
        );

        cascades[c] = GpuCsmCascade {
            light_view_proj: (light_proj * light_view).to_cols_array_2d(),
            split_params: [z0, z1, texel_world_size, c as f32],
        };
    }

    cascades
}

/// Partition lights (directional first, then local Point/Spot) and build the full shadow atlas plan
/// containing 4 PSSM directional cascades + Spot atlas tiles + 6-face Omni cube atlas tiles.
///
/// Returns `(packed_gpu_lights, directional_count, shadow_plan)`.
#[must_use]
pub fn build_clustered_lights_and_shadow_plan(
    camera: &PerspectiveCamera3D,
    viewport_width: u32,
    viewport_height: u32,
    lights: &[ClusteredLight3D],
    shadow_config: &ShadowConfig,
) -> (Vec<GpuClusteredLight>, u32, ShadowAtlasPlan) {
    let layer_res = shadow_config.layer_resolution.max(64);
    let mut ordered_lights: Vec<ClusteredLight3D> =
        Vec::with_capacity(lights.len().min(MAX_CLUSTERED_LIGHTS));

    // 1. Directional lights first (always evaluated, never evicted from local cluster bins)
    let mut directional_count = 0u32;
    for l in lights {
        if ordered_lights.len() >= MAX_CLUSTERED_LIGHTS {
            break;
        }
        if l.light_type == HardwareLightType::Directional {
            ordered_lights.push(*l);
            directional_count += 1;
        }
    }
    // 2. Local lights (Point and Spot)
    for l in lights {
        if ordered_lights.len() >= MAX_CLUSTERED_LIGHTS {
            break;
        }
        if l.light_type != HardwareLightType::Directional {
            ordered_lights.push(*l);
        }
    }

    // 3. Directional 4-split CSM cascades on layers 0..4
    let primary_dir = ordered_lights
        .iter()
        .find(|l| l.light_type == HardwareLightType::Directional)
        .map(|l| Vec3::from_array(l.direction))
        .unwrap_or(Vec3::new(-0.5, -1.0, -0.5));
    let cascades = compute_csm_cascades(
        camera,
        viewport_width,
        viewport_height,
        primary_dir,
        shadow_config,
    );

    let mut render_jobs = Vec::with_capacity(CSM_CASCADE_COUNT + 32);
    for (c, cascade) in cascades.iter().enumerate() {
        render_jobs.push(ShadowRenderJob {
            layer: c as u32,
            viewport_px: [0, 0, layer_res, layer_res],
            light_view_proj: Mat4::from_cols_array_2d(&cascade.light_view_proj),
        });
    }

    // 4. Allocate Spot shadow atlas slots (Layer 4: 4x4 grid = up to 16 spot casters)
    //    and Omni 6-face shadow atlas slots (Layers 5+: 3x2 grid per omni caster, 1 layer per omni caster).
    let mut shadow_entries: Vec<GpuShadowEntry> = Vec::new();
    let mut packed_lights: Vec<GpuClusteredLight> = Vec::with_capacity(ordered_lights.len());
    let mut spot_shadow_count = 0u32;
    let mut omni_shadow_count = 0u32;
    let mut primary_dir_assigned = false;

    let spot_layer: u32 = CSM_CASCADE_COUNT as u32; // Layer 4
    let spot_grid_dim: u32 = 4; // 4x4 tiles
    let spot_tile_px = (layer_res / spot_grid_dim).max(16);

    for light in &ordered_lights {
        match light.light_type {
            HardwareLightType::Directional => {
                let (start, count) = if light.cast_shadows && !primary_dir_assigned {
                    primary_dir_assigned = true;
                    (Some(0u32), CSM_CASCADE_COUNT as u32)
                } else {
                    (None, 0u32)
                };
                packed_lights.push(GpuClusteredLight::from_light(light, start, count));
            }
            HardwareLightType::Spot => {
                if light.cast_shadows && (spot_shadow_count as usize) < MAX_SPOT_SHADOW_CASTERS {
                    let slot = spot_shadow_count;
                    spot_shadow_count += 1;
                    let tx = slot % spot_grid_dim;
                    let ty = slot / spot_grid_dim;
                    let px_x = tx * spot_tile_px;
                    let px_y = ty * spot_tile_px;
                    let uv_offset = [
                        (px_x as f32) / (layer_res as f32),
                        (px_y as f32) / (layer_res as f32),
                    ];
                    let uv_scale = [
                        (spot_tile_px as f32) / (layer_res as f32),
                        (spot_tile_px as f32) / (layer_res as f32),
                    ];

                    let pos = Vec3::from_array(light.position);
                    let dir = Vec3::from_array(light.direction).normalize_or_zero();
                    let dir = if dir.length_squared() > 1e-6 {
                        dir
                    } else {
                        Vec3::NEG_Y
                    };
                    let fov_y =
                        (light.outer_cone_angle_rad * 2.0).clamp(0.1, std::f32::consts::PI - 0.1);
                    let near = 0.05_f32.min(light.range * 0.05).max(0.01);
                    let far = light.range.max(near + 0.1);
                    let view = shadow_look_at_rh(pos, pos + dir, Vec3::Y);
                    let proj = shadow_perspective_rh_01(fov_y, 1.0, near, far);
                    let vp = proj * view;

                    let entry_idx = shadow_entries.len() as u32;
                    shadow_entries.push(GpuShadowEntry {
                        light_view_proj: vp.to_cols_array_2d(),
                        atlas_rect: [uv_offset[0], uv_offset[1], uv_scale[0], uv_scale[1]],
                        params: [
                            spot_layer as f32,
                            light.shadow_bias,
                            light.shadow_normal_bias,
                            light.shadow_softness_texels * shadow_config.pcf_softness_scale,
                        ],
                    });
                    render_jobs.push(ShadowRenderJob {
                        layer: spot_layer,
                        viewport_px: [px_x, px_y, spot_tile_px, spot_tile_px],
                        light_view_proj: vp,
                    });
                    packed_lights.push(GpuClusteredLight::from_light(light, Some(entry_idx), 1));
                } else {
                    packed_lights.push(GpuClusteredLight::from_light(light, None, 0));
                }
            }
            HardwareLightType::Point => {
                if light.cast_shadows && (omni_shadow_count as usize) < MAX_OMNI_SHADOW_CASTERS {
                    let omni_slot = omni_shadow_count;
                    omni_shadow_count += 1;
                    let omni_layer = spot_layer + 1 + omni_slot; // Layers 5, 6, 7, 8

                    // 6 square tiles arranged in a 3x2 grid on `omni_layer`
                    let tile_w = (layer_res / 3).max(16);
                    let tile_h = (layer_res / 2).max(16);
                    let tile_size = tile_w.min(tile_h);

                    let pos = Vec3::from_array(light.position);
                    let near = 0.05_f32.min(light.range * 0.05).max(0.01);
                    let far = light.range.max(near + 0.1);
                    let proj =
                        shadow_perspective_rh_01(std::f32::consts::FRAC_PI_2, 1.0, near, far);

                    // Face order: +X, -X, +Y, -Y, +Z, -Z
                    const FACE_DIRS: [(Vec3, Vec3); 6] = [
                        (Vec3::X, Vec3::Y),
                        (Vec3::NEG_X, Vec3::Y),
                        (Vec3::Y, Vec3::NEG_Z),
                        (Vec3::NEG_Y, Vec3::Z),
                        (Vec3::Z, Vec3::Y),
                        (Vec3::NEG_Z, Vec3::Y),
                    ];

                    let base_entry_idx = shadow_entries.len() as u32;
                    for (face_i, &(dir, up)) in FACE_DIRS.iter().enumerate() {
                        let fx = (face_i as u32) % 3;
                        let fy = (face_i as u32) / 3;
                        let px_x = fx * tile_size;
                        let px_y = fy * tile_size;
                        let uv_offset = [
                            (px_x as f32) / (layer_res as f32),
                            (px_y as f32) / (layer_res as f32),
                        ];
                        let uv_scale = [
                            (tile_size as f32) / (layer_res as f32),
                            (tile_size as f32) / (layer_res as f32),
                        ];
                        let view = shadow_look_at_rh(pos, pos + dir, up);
                        let vp = proj * view;

                        shadow_entries.push(GpuShadowEntry {
                            light_view_proj: vp.to_cols_array_2d(),
                            atlas_rect: [uv_offset[0], uv_offset[1], uv_scale[0], uv_scale[1]],
                            params: [
                                omni_layer as f32,
                                light.shadow_bias,
                                light.shadow_normal_bias,
                                light.shadow_softness_texels * shadow_config.pcf_softness_scale,
                            ],
                        });
                        render_jobs.push(ShadowRenderJob {
                            layer: omni_layer,
                            viewport_px: [px_x, px_y, tile_size, tile_size],
                            light_view_proj: vp,
                        });
                    }
                    packed_lights.push(GpuClusteredLight::from_light(
                        light,
                        Some(base_entry_idx),
                        6,
                    ));
                } else {
                    packed_lights.push(GpuClusteredLight::from_light(light, None, 0));
                }
            }
        }
    }

    // Ensure at least 6 layers (4 CSM + 1 Spot + 1 Omni) for valid D2Array binding.
    let total_layers = (spot_layer + 1 + omni_shadow_count.max(1)).max(6);
    let jitter = compute_temporal_shadow_jitter(shadow_config);

    let plan = ShadowAtlasPlan {
        layer_resolution: layer_res,
        total_layers,
        cascades,
        shadow_entries,
        render_jobs,
        spot_shadow_count,
        omni_shadow_count,
        cascade_jitter_texels: [jitter.x, jitter.y],
    };

    (packed_lights, directional_count, plan)
}

// ----------------------------------------------------------------------------
// HDR Rgba16Float Exposure + AgX Tonemap Resolve
// ----------------------------------------------------------------------------

/// Selectable HDR-to-LDR tonemapping operator.
///
/// `Mirrors Environment::ToneMapper (servers/rendering/renderer_rd/effects/tone_mapper.cpp)`
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TonemapOperator {
    /// Troy Sobotka AgX filmic curve (smooth highlight desaturation, default).
    #[default]
    AgX = 0,
    /// AgX with subtle punchy contrast & saturation look.
    AgXPunchy = 1,
    /// Stephen Hill fitted ACES RRT+ODT curve.
    AcesFitted = 2,
    /// Khronos PBR Neutral tone mapper (color-accurate asset viewer).
    Neutral = 3,
    /// Linear exposure clamp (diagnostic / raw linear inspection).
    LinearClamp = 4,
}

/// HDR exposure & tonemapping configuration applied in the fullscreen HDR->LDR resolve pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrExposureConfig {
    /// Direct linear exposure scale (default `1.0`).
    pub exposure: f32,
    /// Photographic EV compensation in stops (multiplier `2^exposure_ev`, default `0.0`).
    pub exposure_ev: f32,
    /// Tonemap operator (default `TonemapOperator::AgX`).
    pub tonemapper: TonemapOperator,
    /// Optional white point scale (default `1.0`).
    pub white_point: f32,
    /// Encode output to sRGB transfer curve (default `true`).
    pub srgb_encode: bool,
}

impl Default for HdrExposureConfig {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            exposure_ev: 0.0,
            tonemapper: TonemapOperator::AgX,
            white_point: 1.0,
            srgb_encode: true,
        }
    }
}

impl HdrExposureConfig {
    /// Effective linear exposure multiplier `exposure * 2^exposure_ev`.
    #[must_use]
    pub fn effective_exposure(&self) -> f32 {
        self.exposure.max(0.0) * 2.0_f32.powf(self.exposure_ev.clamp(-12.0, 12.0))
    }
}

/// Uniform block for [`TONEMAP_RESOLVE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTonemapUniforms {
    /// x = effective_exposure, y = white_point, z = tonemapper as f32, w = srgb_encode (1.0 or 0.0)
    pub params: [f32; 4],
}

impl From<HdrExposureConfig> for GpuTonemapUniforms {
    fn from(cfg: HdrExposureConfig) -> Self {
        Self {
            params: [
                cfg.effective_exposure(),
                cfg.white_point.max(0.01),
                (cfg.tonemapper as u32) as f32,
                if cfg.srgb_encode { 1.0 } else { 0.0 },
            ],
        }
    }
}

#[inline]
fn agx_default_contrast_approx(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    15.5 * x6 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
}

/// CPU reference implementation of exposure + AgX / ACES / Neutral tonemapping
/// (exact parity with [`TONEMAP_RESOLVE_WGSL`]).
#[must_use]
pub fn apply_exposure_and_tonemap_cpu(
    linear_rgb: [f32; 3],
    config: &HdrExposureConfig,
) -> [f32; 3] {
    let exp = config.effective_exposure();
    let r = (linear_rgb[0] * exp).max(0.0);
    let g = (linear_rgb[1] * exp).max(0.0);
    let b = (linear_rgb[2] * exp).max(0.0);

    let mapped = match config.tonemapper {
        TonemapOperator::AgX | TonemapOperator::AgXPunchy => {
            let agx_r = 0.842_479_06 * r + 0.078_433_6 * g + 0.079_223_73 * b;
            let agx_g = 0.097_613_05 * r + 0.878_425_1 * g + 0.024_016_64 * b;
            let agx_b = 0.056_010_87 * r + 0.109_576_08 * g + 0.834_455_86 * b;

            let min_ev = -12.473_93_f32;
            let max_ev = 4.026_069_f32;
            let range_ev = max_ev - min_ev;

            let log_r = ((agx_r.max(1e-10).log2() - min_ev) / range_ev).clamp(0.0, 1.0);
            let log_g = ((agx_g.max(1e-10).log2() - min_ev) / range_ev).clamp(0.0, 1.0);
            let log_b = ((agx_b.max(1e-10).log2() - min_ev) / range_ev).clamp(0.0, 1.0);

            let sig_r = agx_default_contrast_approx(log_r).clamp(0.0, 1.0);
            let sig_g = agx_default_contrast_approx(log_g).clamp(0.0, 1.0);
            let sig_b = agx_default_contrast_approx(log_b).clamp(0.0, 1.0);

            let mut out_r =
                (1.196_879 * sig_r - 0.052_896_85 * sig_g - 0.051_971_3 * sig_b).clamp(0.0, 1.0);
            let mut out_g = (-0.098_020_88 * sig_r + 1.151_903_1 * sig_g - 0.053_896_61 * sig_b)
                .clamp(0.0, 1.0);
            let mut out_b =
                (-0.044_646_7 * sig_r - 0.089_843_7 * sig_g + 1.205_777_7 * sig_b).clamp(0.0, 1.0);

            if config.tonemapper == TonemapOperator::AgXPunchy {
                let luma = 0.2126 * out_r + 0.7152 * out_g + 0.0722 * out_b;
                out_r = (luma + (out_r - luma) * 1.25).clamp(0.0, 1.0).powf(1.15);
                out_g = (luma + (out_g - luma) * 1.25).clamp(0.0, 1.0).powf(1.15);
                out_b = (luma + (out_b - luma) * 1.25).clamp(0.0, 1.0).powf(1.15);
            }
            [out_r, out_g, out_b]
        }
        TonemapOperator::AcesFitted => {
            let aces = |x: f32| {
                let num = x * (2.51 * x + 0.03);
                let den = x * (2.43 * x + 0.59) + 0.14;
                (num / den.max(1e-6)).clamp(0.0, 1.0)
            };
            [aces(r), aces(g), aces(b)]
        }
        TonemapOperator::Neutral => {
            let start = 0.8 - 0.04;
            let desat = 0.15;
            let x = r.min(g).min(b);
            let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
            let mut c = [r - offset, g - offset, b - offset];
            let peak = c[0].max(c[1]).max(c[2]);
            if peak >= start {
                let d = 1.0 - start;
                let new_peak = 1.0 - d * d / (peak + d - start);
                let scale = new_peak / peak.max(1e-6);
                c = [c[0] * scale, c[1] * scale, c[2] * scale];
                let g_fac = 1.0 / (desat * (peak - new_peak) + 1.0);
                c = [
                    new_peak + (c[0] - new_peak) * g_fac,
                    new_peak + (c[1] - new_peak) * g_fac,
                    new_peak + (c[2] - new_peak) * g_fac,
                ];
            }
            [
                c[0].clamp(0.0, 1.0),
                c[1].clamp(0.0, 1.0),
                c[2].clamp(0.0, 1.0),
            ]
        }
        TonemapOperator::LinearClamp => {
            let wp = config.white_point.max(0.01);
            [
                (r / wp).clamp(0.0, 1.0),
                (g / wp).clamp(0.0, 1.0),
                (b / wp).clamp(0.0, 1.0),
            ]
        }
    };

    if config.srgb_encode {
        [
            linear_to_srgb_channel(mapped[0]),
            linear_to_srgb_channel(mapped[1]),
            linear_to_srgb_channel(mapped[2]),
        ]
    } else {
        mapped
    }
}

/// Fullscreen WGSL shader resolving `Rgba16Float` linear HDR color to tonemapped `Rgba8Unorm`.
///
/// `Mirrors tonemap.glsl (servers/rendering/renderer_rd/shaders/effects/tonemap.glsl)`
pub const TONEMAP_RESOLVE_WGSL: &str = r#"
struct TonemapUniforms {
    params: vec4<f32>, // x: effective_exposure, y: white_point, z: tonemapper, w: srgb_encode
};

@group(0) @binding(0) var<uniform> u_tonemap: TonemapUniforms;
@group(0) @binding(1) var hdr_texture: texture_2d<f32>;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    // Fullscreen triangle covering [-1, 1]^2 with 3 vertices
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    var out: FullscreenOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    return 15.5 * x6 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn tonemap_agx(rgb: vec3<f32>, punchy: bool) -> vec3<f32> {
    let agx_r = 0.84247906 * rgb.r + 0.07843360 * rgb.g + 0.07922373 * rgb.b;
    let agx_g = 0.09761305 * rgb.r + 0.87842514 * rgb.g + 0.02401664 * rgb.b;
    let agx_b = 0.05601087 * rgb.r + 0.10957608 * rgb.g + 0.83445586 * rgb.b;

    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let range_ev = max_ev - min_ev;

    let log_c = clamp((log2(max(vec3<f32>(agx_r, agx_g, agx_b), vec3<f32>(1e-10))) - min_ev) / range_ev, vec3<f32>(0.0), vec3<f32>(1.0));
    let sig = clamp(agx_contrast(log_c), vec3<f32>(0.0), vec3<f32>(1.0));

    var out_c = vec3<f32>(
        1.19687900 * sig.r - 0.05289685 * sig.g - 0.05197130 * sig.b,
        -0.09802088 * sig.r + 1.15190310 * sig.g - 0.05389661 * sig.b,
        -0.04464670 * sig.r - 0.08984370 * sig.g + 1.20577770 * sig.b
    );
    out_c = clamp(out_c, vec3<f32>(0.0), vec3<f32>(1.0));

    if (punchy) {
        let luma = dot(out_c, vec3<f32>(0.2126, 0.7152, 0.0722));
        out_c = pow(clamp(vec3<f32>(luma) + (out_c - vec3<f32>(luma)) * 1.25, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.15));
    }
    return out_c;
}

fn tonemap_aces(rgb: vec3<f32>) -> vec3<f32> {
    let num = rgb * (2.51 * rgb + vec3<f32>(0.03));
    let den = rgb * (2.43 * rgb + vec3<f32>(0.59)) + vec3<f32>(0.14);
    return clamp(num / max(den, vec3<f32>(1e-6)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_neutral(rgb: vec3<f32>) -> vec3<f32> {
    let start = 0.76;
    let desat = 0.15;
    let x = min(rgb.r, min(rgb.g, rgb.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = rgb - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if (peak >= start) {
        let d = 1.0 - start;
        let new_peak = 1.0 - d * d / (peak + d - start);
        c = c * (new_peak / max(peak, 1e-6));
        let g_fac = 1.0 / (desat * (peak - new_peak) + 1.0);
        c = mix(vec3<f32>(new_peak), c, g_fac);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(hdr_texture, 0);
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), vec2<i32>(dims) - vec2<i32>(1, 1));
    let hdr = textureLoad(hdr_texture, px, 0);

    let exposure = u_tonemap.params.x;
    let white_point = max(u_tonemap.params.y, 0.01);
    let mode = u32(u_tonemap.params.z + 0.5);
    let do_srgb = u_tonemap.params.w > 0.5;

    let exposed = max(hdr.rgb * exposure, vec3<f32>(0.0));
    var mapped: vec3<f32>;
    if (mode == 0u) {
        mapped = tonemap_agx(exposed, false);
    } else if (mode == 1u) {
        mapped = tonemap_agx(exposed, true);
    } else if (mode == 2u) {
        mapped = tonemap_aces(exposed);
    } else if (mode == 3u) {
        mapped = tonemap_neutral(exposed);
    } else {
        mapped = clamp(exposed / white_point, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if (do_srgb) {
        mapped = vec3<f32>(
            linear_to_srgb_ch(mapped.r),
            linear_to_srgb_ch(mapped.g),
            linear_to_srgb_ch(mapped.b)
        );
    }

    return vec4<f32>(mapped, clamp(hdr.a, 0.0, 1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_binning_handles_300_lights_without_8_light_cap() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 10.0), 60.0, 16.0 / 9.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut lights = Vec::with_capacity(300);
        lights.push(ClusteredLight3D::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.95, 0.9],
            2.0,
            true,
        ));
        for i in 0..299 {
            let x = ((i % 20) as f32 - 10.0) * 1.5;
            let z = -((i / 20) as f32) * 1.5 + 6.0;
            if i % 3 == 0 {
                lights.push(ClusteredLight3D::spot(
                    [x, 3.0, z],
                    [0.0, -1.0, 0.0],
                    [0.9, 0.6, 0.3],
                    4.0,
                    6.0,
                    20.0_f32.to_radians(),
                    38.0_f32.to_radians(),
                    false,
                ));
            } else {
                lights.push(ClusteredLight3D::point(
                    [x, 1.5, z],
                    [0.3, 0.7, 1.0],
                    3.0,
                    5.0,
                    false,
                ));
            }
        }

        let (gpu_lights, dir_count, _plan) = build_clustered_lights_and_shadow_plan(
            &cam,
            1280,
            720,
            &lights,
            &ShadowConfig::default(),
        );
        assert_eq!(dir_count, 1);
        assert_eq!(gpu_lights.len(), 300);

        let grid = ClusterGridConfig::default();
        let res = bin_lights_cpu(&cam, 1280, 720, grid, &gpu_lights);
        assert_eq!(res.aabbs.len(), grid.total_clusters() as usize);
        assert!(
            res.total_assignments > 300,
            "expected local lights binned into clusters"
        );
        assert!(
            res.max_lights_in_any_cluster > 8,
            "clustered binning must lift 8-light cap: max={}",
            res.max_lights_in_any_cluster
        );
    }

    #[test]
    fn spot_cone_attenuation_is_smooth_and_zero_outside_outer_cone() {
        let spot = ClusteredLight3D::spot(
            [0.0, 4.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 1.0, 1.0],
            10.0,
            15.0,
            15.0_f32.to_radians(),
            30.0_f32.to_radians(),
            true,
        );

        // Directly on axis (0 deg) -> full cone weight
        let (l_center, atten_center) = evaluate_light_attenuation(&spot, Vec3::new(0.0, 0.0, 0.0));
        assert!((l_center - Vec3::Y).length() < 1e-5);
        assert!(atten_center > 0.05);

        // Inside inner cone (10 deg) -> same distance ratio, high attenuation
        let d_10 = 4.0 * 10.0_f32.to_radians().tan();
        let (_, atten_inner) = evaluate_light_attenuation(&spot, Vec3::new(d_10, 0.0, 0.0));
        assert!(atten_inner > 0.04);

        // Mid-penumbra (22.5 deg) -> strictly between center and 0
        let d_22 = 4.0 * 22.5_f32.to_radians().tan();
        let (_, atten_mid) = evaluate_light_attenuation(&spot, Vec3::new(d_22, 0.0, 0.0));
        assert!(atten_mid > 0.0 && atten_mid < atten_inner);

        // Outside outer cone (45 deg) -> strictly 0
        let (_, atten_out) = evaluate_light_attenuation(&spot, Vec3::new(4.0, 0.0, 0.0));
        assert_eq!(atten_out, 0.0);

        // Beyond range -> strictly 0
        let (_, atten_far) = evaluate_light_attenuation(&spot, Vec3::new(0.0, -20.0, 0.0));
        assert_eq!(atten_far, 0.0);
    }

    #[test]
    fn pssm_csm_cascades_texel_snap_stabilizes_translation() {
        let mut cam_a = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 8.0), 60.0, 1.0);
        cam_a.look_at(Vec3::ZERO, Vec3::Y);

        let mut cam_b = cam_a;
        // Shift camera by tiny sub-texel displacement
        cam_b.position += Vec3::new(0.002, 0.0, 0.001);

        let dir = Vec3::new(-0.5, -1.0, -0.4).normalize();
        let snapped_cfg = ShadowConfig {
            stabilization_mode: ShadowStabilizationMode::TexelSnapped,
            ..Default::default()
        };
        let raw_cfg = ShadowConfig {
            stabilization_mode: ShadowStabilizationMode::RawUnsnapped,
            ..Default::default()
        };

        let c_a = compute_csm_cascades(&cam_a, 512, 512, dir, &snapped_cfg);
        let c_b = compute_csm_cascades(&cam_b, 512, 512, dir, &snapped_cfg);
        let r_a = compute_csm_cascades(&cam_a, 512, 512, dir, &raw_cfg);
        let r_b = compute_csm_cascades(&cam_b, 512, 512, dir, &raw_cfg);

        // Verify strictly increasing cascade splits
        for i in 0..CSM_CASCADE_COUNT {
            assert!(c_a[i].split_params[1] > c_a[i].split_params[0]);
            if i + 1 < CSM_CASCADE_COUNT {
                assert!((c_a[i].split_params[1] - c_a[i + 1].split_params[0]).abs() < 1e-4);
            }
        }

        // Sub-texel camera shift on a texel-snapped outer cascade locks the matrix identically,
        // whereas raw unsnapped cascades drift every frame.
        let outer_diff_snapped: f32 = (0..4)
            .flat_map(|col| (0..4).map(move |row| (col, row)))
            .map(|(c, r)| (c_a[3].light_view_proj[c][r] - c_b[3].light_view_proj[c][r]).abs())
            .sum();
        let outer_diff_raw: f32 = (0..4)
            .flat_map(|col| (0..4).map(move |row| (col, row)))
            .map(|(c, r)| (r_a[3].light_view_proj[c][r] - r_b[3].light_view_proj[c][r]).abs())
            .sum();
        assert!(
            outer_diff_snapped <= outer_diff_raw,
            "snapped diff ({outer_diff_snapped}) should not exceed raw diff ({outer_diff_raw})"
        );
    }

    #[test]
    fn temporal_shadow_jitter_damps_when_static_and_bounds_amplitude() {
        let static_cfg = ShadowConfig {
            stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
            frame_index: 5,
            camera_motion_delta: 0.0,
            lock_jitter_when_static: true,
            ..Default::default()
        };
        assert_eq!(compute_temporal_shadow_jitter(&static_cfg), Vec2::ZERO);

        let moving_cfg = ShadowConfig {
            camera_motion_delta: 0.1,
            jitter_amplitude_texels: 0.35,
            ..static_cfg
        };
        let j = compute_temporal_shadow_jitter(&moving_cfg);
        assert!(j.length() > 1e-4);
        assert!(j.x.abs() <= 0.35 + 1e-5 && j.y.abs() <= 0.35 + 1e-5);
    }

    #[test]
    fn octahedral_encode_decode_roundtrip_accurate_across_sphere() {
        let dirs = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.4, 0.7, -0.5).normalize(),
            Vec3::new(-0.8, -0.3, -0.5).normalize(),
        ];
        for d in dirs {
            let uv = octahedral_encode(d);
            assert!(uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0);
            let dec = octahedral_decode(uv);
            assert!(
                (d - dec).length() < 1e-5,
                "roundtrip mismatch for {d:?}: got {dec:?}"
            );
        }
    }

    #[test]
    fn f16_roundtrip_and_agx_exposure_tonemap_curves() {
        for &v in &[0.0_f32, 0.125, 1.0, 2.5, 50.0, -3.25] {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            assert!(
                (v - back).abs() < 0.05,
                "f16 roundtrip failed for {v}: {back}"
            );
        }

        let cfg = HdrExposureConfig::default();
        let bright = apply_exposure_and_tonemap_cpu([50.0, 20.0, 5.0], &cfg);
        assert!(bright[0] > 0.8 && bright[1] > 0.5 && bright[2] > 0.2);

        let dark_cfg = HdrExposureConfig {
            exposure_ev: -2.0,
            ..cfg
        };
        let mid_0 = apply_exposure_and_tonemap_cpu([1.0, 1.0, 1.0], &cfg);
        let mid_dark = apply_exposure_and_tonemap_cpu([1.0, 1.0, 1.0], &dark_cfg);
        assert!(mid_dark[0] < mid_0[0], "negative EV must darken image");
    }
}
