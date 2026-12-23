// SPDX-License-Identifier: MPL-2.0
//! GPU Compute Foliage Frustum/Distance/LOD Culling (`multi_draw_indirect`) & Wind Displacement (`MPL-2.0`).
//!
//! Convergence Phase 5 GPU Instancing (`PLAN.md` §13):
//! - **Zero-CPU Per-Frame Loop:** All foliage instances reside in a GPU storage buffer
//!   (`GpuFoliageInstance`, 48 B). Each frame, a single compute pass (`cs_cull_foliage_lods`,
//!   `@workgroup_size(64, 1, 1)`) tests every instance bounding sphere against the 6 camera
//!   frustum planes and camera distance, assigns one of 3 LOD tiers:
//!   - `LOD0` (Hero mesh): `< 45 m`
//!   - `LOD1` (Mid mesh): `45 m .. 140 m`
//!   - `LOD2` (Octahedral impostor): `140 m .. 500 m`
//!   - Culled: `> 500 m` or outside any frustum plane
//! - **Atomic Stream Compaction:** Surviving instances atomically increment
//!   `indirect_draws[lod].instance_count` (`GpuDrawIndexedIndirect`, 20 B) and write their
//!   instance index into LOD-partitioned ranges of `visible_indices`, ready for
//!   `multi_draw_indexed_indirect`.
//! - **Wind Vertex Displacement (`eval_foliage_wind_offset`):** Deterministic primary trunk
//!   bend + secondary branch flutter + travelling gust wave, pinned to zero at `height_factor == 0`.

use std::time::Instant;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::pcg_botanical_tree::TreeWindVertexAttrib;
use wgpu::util::DeviceExt;

use crate::arbor_nanite_gpu::{
    CanopyGaussianSplat48, FAR_CANOPY_TRANSITION_END_M, FAR_CANOPY_TRANSITION_START_M,
    LightFieldKanTableGpu, blue_noise_lod_transition, intersect_canopy_gaussian_splat,
};
use crate::console_magic::OctahedralImpostorAtlas;
use crate::pipeline::Frustum;
use crate::wgpu_backend::RenderHardwareError;

/// Number of foliage LOD tiers (`LOD0` Hero, `LOD1` Mid, `LOD2` Octahedral Impostor).
pub const FOLIAGE_LOD_COUNT: usize = 3;

/// Default Hero (`LOD0`) maximum distance in meters.
pub const DEFAULT_LOD0_MAX_DISTANCE_M: f32 = 45.0;

/// Default Mid (`LOD1`) maximum distance in meters.
pub const DEFAULT_LOD1_MAX_DISTANCE_M: f32 = 140.0;

/// Default Octahedral Impostor (`LOD2`) maximum distance in meters (beyond this, culled).
pub const DEFAULT_LOD2_MAX_DISTANCE_M: f32 = 500.0;

/// Compute shader workgroup size (`64` threads per workgroup).
pub const FOLIAGE_CULL_WORKGROUP_SIZE: u32 = 64;

/// Maximum wind speed magnitude clamped inside [`eval_foliage_wind_offset`] to guarantee
/// bounded displacement even under extreme storm inputs.
pub const MAX_FOLIAGE_WIND_SPEED: f32 = 40.0;

// ============================================================================
// 1. GPU-Shared ABI Structs (48 B / 20 B / 160 B)
// ============================================================================

/// LOD2 far-field representation mode encoded in `GpuFoliageInstance::species_flags[2] & 0x3`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FoliageLod2Mode {
    /// Unified Y-up 3-sample barycentric octahedral impostor atlas (`console_magic` / `qem_impostor_baker`).
    #[default]
    OctahedralYUp3Sample = 0,
    /// Moonshot #2: `LightFieldKan2KiB` Chebyshev-KAN distant tree evaluator (`2 KiB`/species).
    LightFieldKan2KiB = 1,
    /// Anisotropic 3D Gaussian/L1-SH Canopy Splat inside CWBVH8 (`140–200 m` blue-noise blend).
    CanopyGaussianSplat48 = 2,
}

impl FoliageLod2Mode {
    #[inline]
    #[must_use]
    pub const fn from_flags(flags: u32) -> Self {
        match flags & 0x3 {
            1 => Self::LightFieldKan2KiB,
            2 => Self::CanopyGaussianSplat48,
            _ => Self::OctahedralYUp3Sample,
        }
    }
}

/// Output of evaluating a `LOD2` foliage representation (Y-up 3-sample octahedral, KAN, or 3DGS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageLod2Eval {
    pub mode: FoliageLod2Mode,
    pub octahedral_cells: [[u8; 2]; 3],
    pub octahedral_weights: [f32; 3],
    pub rgba: [f32; 4],
    pub use_stochastic_splat: bool,
}

/// Per-instance foliage transform, bounding sphere, wind parameters, and species metadata (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuFoliageInstance {
    /// `xyz` = world-space root position (meters), `w` = uniform scale.
    pub pos_scale: [f32; 4],
    /// `x` = world-space bounding sphere radius (meters), `y` = yaw angle (radians),
    /// `z` = wind flexibility/stiffness scale (`1.0` default), `w` = per-instance wind phase.
    pub bounds_wind: [f32; 4],
    /// `x` = species ID, `y` = material/palette ID, `z` = flags, `w` = deterministic seed.
    pub species_flags: [u32; 4],
}

impl GpuFoliageInstance {
    /// Construct a foliage instance at `position` with uniform `scale` and `bounding_radius`.
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        scale: f32,
        bounding_radius: f32,
        yaw_radians: f32,
        species_id: u32,
    ) -> Self {
        Self {
            pos_scale: [position[0], position[1], position[2], scale],
            bounds_wind: [bounding_radius, yaw_radians, 1.0, 0.0],
            species_flags: [species_id, 0, 0, 0],
        }
    }

    /// World-space root position.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> Vec3 {
        Vec3::new(self.pos_scale[0], self.pos_scale[1], self.pos_scale[2])
    }

    /// Conservative non-negative bounding sphere radius in meters.
    #[inline]
    #[must_use]
    pub fn bounding_radius(&self) -> f32 {
        self.bounds_wind[0].max(0.0)
    }

    /// Configured `LOD2` far-field representation mode (`species_flags[2] & 0x3`).
    #[inline]
    #[must_use]
    pub const fn lod2_mode(&self) -> FoliageLod2Mode {
        FoliageLod2Mode::from_flags(self.species_flags[2])
    }

    /// Override `LOD2` far-field representation mode.
    #[inline]
    #[must_use]
    pub const fn with_lod2_mode(mut self, mode: FoliageLod2Mode) -> Self {
        self.species_flags[2] = (self.species_flags[2] & !0x3) | (mode as u32);
        self
    }
}

/// Hardware `wgpu` `DrawIndexedIndirectArgs` layout (20 bytes).
///
/// Matches WebGPU / Metal `MTLDrawIndexedPrimitivesIndirectArguments` and WGSL
/// `struct GpuDrawIndexedIndirect` (where `instance_count` is `atomic<u32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuDrawIndexedIndirect {
    /// Number of indices to draw for this LOD mesh.
    pub index_count: u32,
    /// Number of surviving instances (atomically incremented on GPU).
    pub instance_count: u32,
    /// First index in the shared index buffer.
    pub first_index: u32,
    /// Base vertex offset added to each index.
    pub base_vertex: i32,
    /// Base instance offset into the LOD-partitioned `visible_indices` buffer.
    pub first_instance: u32,
}

impl GpuDrawIndexedIndirect {
    /// Create a zeroed-instance indirect draw template for a LOD tier.
    #[must_use]
    pub const fn template(
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Self {
        Self {
            index_count,
            instance_count: 0,
            first_index,
            base_vertex,
            first_instance,
        }
    }
}

/// Frustum, distance LOD thresholds, wind, and buffer-partition uniforms for foliage culling (160 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCullUniforms {
    /// Six normalized frustum planes `[nx, ny, nz, d]` (`dot(n, p) + d >= -radius` is visible).
    pub frustum_planes: [[f32; 4]; 6],
    /// `xyz` = camera world position, `w` = maximum cull distance (default `500.0` m).
    pub camera_pos_max_dist: [f32; 4],
    /// `[lod0_max_m, lod1_max_m, lod2_max_m, pad]` (defaults: `[45.0, 140.0, 500.0, 0.0]`).
    pub lod_distances: [f32; 4],
    /// `[wind_x, wind_y, wind_z, time_sec]`.
    pub wind_params: [f32; 4],
    /// `[instance_count, lod_stride, flags, pad]`.
    /// Each LOD `k` writes visible indices into `[k * lod_stride .. (k + 1) * lod_stride)`.
    pub counts: [u32; 4],
}

impl GpuCullUniforms {
    /// Build cull uniforms from a [`Frustum`], camera position, instance count, and default LOD tiers.
    #[must_use]
    pub fn from_frustum(
        frustum: &Frustum,
        camera_pos: Vec3,
        instance_count: u32,
        wind_vec: Vec3,
        time_sec: f32,
    ) -> Self {
        let mut planes = [[0.0_f32; 4]; 6];
        for (dst, plane) in planes.iter_mut().zip(frustum.planes.iter()) {
            *dst = [
                plane.normal.x,
                plane.normal.y,
                plane.normal.z,
                plane.distance,
            ];
        }

        Self {
            frustum_planes: planes,
            camera_pos_max_dist: [
                camera_pos.x,
                camera_pos.y,
                camera_pos.z,
                DEFAULT_LOD2_MAX_DISTANCE_M,
            ],
            lod_distances: [
                DEFAULT_LOD0_MAX_DISTANCE_M,
                DEFAULT_LOD1_MAX_DISTANCE_M,
                DEFAULT_LOD2_MAX_DISTANCE_M,
                0.0,
            ],
            wind_params: [wind_vec.x, wind_vec.y, wind_vec.z, time_sec],
            counts: [instance_count, instance_count.max(1), 0, 0],
        }
    }

    /// Build default 3-tier indirect draw templates partitioned by `lod_stride = counts[1]`.
    #[must_use]
    pub const fn default_indirect_templates(
        &self,
        index_counts: [u32; 3],
    ) -> [GpuDrawIndexedIndirect; 3] {
        let stride = self.counts[1];
        [
            GpuDrawIndexedIndirect::template(index_counts[0], 0, 0, 0),
            GpuDrawIndexedIndirect::template(index_counts[1], 0, 0, stride),
            GpuDrawIndexedIndirect::template(index_counts[2], 0, 0, stride.saturating_mul(2)),
        ]
    }
}

/// Output of a CPU or GPU foliage culling pass.
#[derive(Clone, Debug, PartialEq)]
pub struct FoliageCullResult {
    /// Final indirect draw arguments for `[LOD0, LOD1, LOD2]`.
    pub indirect_draws: [GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
    /// Surviving instance indices assigned to `LOD0` (Hero, `< 45 m`).
    pub lod0_indices: Vec<u32>,
    /// Surviving instance indices assigned to `LOD1` (Mid, `45..140 m`).
    pub lod1_indices: Vec<u32>,
    /// Surviving instance indices assigned to `LOD2` (Octahedral Impostor, `140..500 m`).
    pub lod2_indices: Vec<u32>,
    /// Measured GPU compute dispatch & synchronization time in milliseconds (`0.0` for CPU reference).
    pub gpu_elapsed_ms: f64,
}

impl FoliageCullResult {
    /// Per-LOD surviving instance counts `[lod0, lod1, lod2]`.
    #[inline]
    #[must_use]
    pub const fn lod_counts(&self) -> [u32; FOLIAGE_LOD_COUNT] {
        [
            self.indirect_draws[0].instance_count,
            self.indirect_draws[1].instance_count,
            self.indirect_draws[2].instance_count,
        ]
    }

    /// Total surviving instances across all 3 LOD tiers.
    #[inline]
    #[must_use]
    pub const fn total_visible(&self) -> u32 {
        self.indirect_draws[0]
            .instance_count
            .saturating_add(self.indirect_draws[1].instance_count)
            .saturating_add(self.indirect_draws[2].instance_count)
    }
}

// ============================================================================
// 2. Wind Vertex Displacement (CPU Reference, Mirrors WGSL Exactly)
// ============================================================================

/// Evaluate procedural foliage wind vertex displacement in world space.
///
/// Combines:
/// 1. **Primary trunk bend:** low-frequency sway along `wind_vec`, scaled quadratically by
///    `h = clamp(height_factor, 0.0, 1.0)` so roots (`height_factor <= 0.0`) remain strictly pinned.
/// 2. **Secondary branch flutter:** higher-frequency cross-wind oscillation scaled by `h`.
/// 3. **Travelling gust wave:** spatial wave propagating along the wind direction across `world_pos.xz`.
/// 4. **Arc-length vertical drop:** subtle `-Y` droop proportional to horizontal bend squared.
///
/// Wind speed is smoothly clamped to [`MAX_FOLIAGE_WIND_SPEED`] so displacement is always finite
/// and strictly bounded.
#[must_use]
pub fn eval_foliage_wind_offset(
    world_pos: Vec3,
    height_factor: f32,
    wind_vec: Vec3,
    time: f32,
) -> Vec3 {
    let h = height_factor.clamp(0.0, 1.0);
    if h <= 0.0 {
        return Vec3::ZERO;
    }

    let wind_horiz = Vec3::new(wind_vec.x, 0.0, wind_vec.z);
    let raw_speed = wind_horiz.length();
    if raw_speed <= 1e-6 {
        return Vec3::ZERO;
    }

    let wind_speed = raw_speed.min(MAX_FOLIAGE_WIND_SPEED);
    let wind_dir = wind_horiz / raw_speed;
    let wind_perp = Vec3::new(-wind_dir.z, 0.0, wind_dir.x);

    // Normalize strength into [0, 1] with smooth saturation for storm gusts.
    let strength = (wind_speed / 12.0).min(2.5);
    let h2 = h * h;

    // Spatial phase & travelling gust wave.
    let spatial_proj = world_pos.x * wind_dir.x + world_pos.z * wind_dir.z;
    let instance_phase = world_pos.x * 0.37 + world_pos.z * 0.53;
    let gust_wave = 0.5 + 0.5 * (spatial_proj * 0.08 - time * 1.4).sin();

    // 1. Primary trunk bend (steady lean + low-frequency sway + gust surge).
    let trunk_osc = (time * 1.15 + instance_phase).sin();
    let trunk_amp = (0.18 + 0.14 * trunk_osc + 0.22 * gust_wave) * strength * h2;

    // 2. Secondary branch flutter (higher frequency, orthogonal + inline).
    let flutter_phase = time * 4.7 + instance_phase * 2.3 + world_pos.y * 1.1;
    let flutter_inline = flutter_phase.sin() * 0.045 * strength * h;
    let flutter_cross = (flutter_phase * 1.31 + 1.2).cos() * 0.055 * strength * h;

    let horiz = wind_dir * (trunk_amp + flutter_inline) + wind_perp * flutter_cross;

    // 3. Subtle vertical arc drop as trunk bends, keeping displacement bounded.
    let horiz_len_sq = horiz.x * horiz.x + horiz.z * horiz.z;
    let vertical_droop = -0.15 * horiz_len_sq.min(2.0) * h;

    Vec3::new(horiz.x, vertical_droop, horiz.z)
}

/// Unified foliage wind evaluator combining instance-level [`eval_foliage_wind_offset`] with
/// per-vertex hierarchical [`TreeWindVertexAttrib`] pivot/order/stiffness/flutter ABI.
#[must_use]
pub fn eval_foliage_wind_unified(
    local_pos: Vec3,
    world_origin: Vec3,
    height_factor: f32,
    wind_vec: Vec3,
    time_sec: f32,
    tree_attrib: Option<&TreeWindVertexAttrib>,
) -> Vec3 {
    let base_sway = eval_foliage_wind_offset(world_origin, height_factor, wind_vec, time_sec);
    let Some(attrib) = tree_attrib else {
        return base_sway;
    };
    let amp = Vec3::new(wind_vec.x, 0.0, wind_vec.z)
        .length()
        .min(MAX_FOLIAGE_WIND_SPEED)
        * 0.035;
    let hier = attrib.evaluate_wind_offset(local_pos, wind_vec, amp, time_sec, 1.15);
    base_sway * 0.5 + hier
}

/// Evaluate `LOD2` foliage representation (Y-up 3-sample octahedral, `LightFieldKan2KiB`, or
/// `CanopyGaussianSplat48` with `140–200 m` blue-noise stochastic transition).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_lod2_foliage_cpu(
    inst: &GpuFoliageInstance,
    pixel_xy: [u32; 2],
    camera_pos: Vec3,
    light_dir: Vec3,
    local_uv: Vec2,
    atlas: &OctahedralImpostorAtlas,
    kan_table: &LightFieldKanTableGpu,
    splat: Option<&CanopyGaussianSplat48>,
) -> FoliageLod2Eval {
    let inst_pos = inst.position();
    let delta = inst_pos - camera_pos;
    let dist_m = delta.length();
    let view_dir = (-delta).normalize_or_zero();
    let (octahedral_cells, octahedral_weights) = atlas.sample_triplanar_barycentric(view_dir);
    let use_stochastic_splat = blue_noise_lod_transition(
        pixel_xy[0],
        pixel_xy[1],
        dist_m,
        FAR_CANOPY_TRANSITION_START_M,
        FAR_CANOPY_TRANSITION_END_M,
    );

    let mode = inst.lod2_mode();
    let rgba = match mode {
        FoliageLod2Mode::OctahedralYUp3Sample => [
            octahedral_weights[0],
            octahedral_weights[1],
            octahedral_weights[2],
            1.0,
        ],
        FoliageLod2Mode::LightFieldKan2KiB => kan_table.evaluate_cpu(view_dir, light_dir, local_uv),
        FoliageLod2Mode::CanopyGaussianSplat48 => {
            if let Some(s) = splat {
                let ray_dir = (s.center() - camera_pos).normalize_or_zero();
                if let Some((_t, alpha)) = intersect_canopy_gaussian_splat(camera_pos, ray_dir, s) {
                    let sh = s.eval_sh_l1(ray_dir);
                    [sh.x, sh.y, sh.z, alpha]
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                }
            } else {
                kan_table.evaluate_cpu(view_dir, light_dir, local_uv)
            }
        }
    };

    FoliageLod2Eval {
        mode,
        octahedral_cells,
        octahedral_weights,
        rgba,
        use_stochastic_splat,
    }
}

// ============================================================================
// 3. CPU Reference Culler (Exact Parity Target for GPU Compute Shader)
// ============================================================================

/// Classify a single foliage instance into `Some(0 | 1 | 2)` or `None` if culled.
#[inline]
#[must_use]
pub fn classify_foliage_instance_cpu(
    inst: &GpuFoliageInstance,
    uniforms: &GpuCullUniforms,
) -> Option<usize> {
    let pos = inst.position();
    let radius = inst.bounding_radius();

    // 1. Distance check against camera position (squared distance avoids sqrt variance).
    let cam = Vec3::new(
        uniforms.camera_pos_max_dist[0],
        uniforms.camera_pos_max_dist[1],
        uniforms.camera_pos_max_dist[2],
    );
    let max_dist = uniforms.camera_pos_max_dist[3].min(uniforms.lod_distances[2]);
    let delta = pos - cam;
    let dist_sq = delta.length_squared();
    if dist_sq > max_dist * max_dist {
        return None;
    }

    // 2. Conservative bounding-sphere test against all 6 frustum planes (0 false-negatives).
    for plane in &uniforms.frustum_planes {
        let signed_dist = plane[0] * pos.x + plane[1] * pos.y + plane[2] * pos.z + plane[3];
        if signed_dist < -radius {
            return None;
        }
    }

    // 3. LOD tier selection: LOD0 < 45m, LOD1 45..140m, LOD2 140..500m.
    let lod0_max = uniforms.lod_distances[0];
    let lod1_max = uniforms.lod_distances[1];
    if dist_sq < lod0_max * lod0_max {
        Some(0)
    } else if dist_sq < lod1_max * lod1_max {
        Some(1)
    } else {
        Some(2)
    }
}

/// CPU reference implementation of foliage frustum, distance, and 3-tier LOD culling.
#[must_use]
pub fn cull_foliage_cpu(
    instances: &[GpuFoliageInstance],
    uniforms: &GpuCullUniforms,
    lod_templates: &[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
) -> FoliageCullResult {
    let count = (uniforms.counts[0] as usize).min(instances.len());
    let stride = uniforms.counts[1] as usize;

    let mut indirect_draws = *lod_templates;
    for draw in &mut indirect_draws {
        draw.instance_count = 0;
    }

    let mut lod0_indices = Vec::new();
    let mut lod1_indices = Vec::new();
    let mut lod2_indices = Vec::new();

    for (idx, inst) in instances.iter().take(count).enumerate() {
        let Some(lod) = classify_foliage_instance_cpu(inst, uniforms) else {
            continue;
        };
        let slot = indirect_draws[lod].instance_count as usize;
        indirect_draws[lod].instance_count = indirect_draws[lod].instance_count.saturating_add(1);
        if slot < stride {
            let inst_idx = idx as u32;
            match lod {
                0 => lod0_indices.push(inst_idx),
                1 => lod1_indices.push(inst_idx),
                _ => lod2_indices.push(inst_idx),
            }
        }
    }

    FoliageCullResult {
        indirect_draws,
        lod0_indices,
        lod1_indices,
        lod2_indices,
        gpu_elapsed_ms: 0.0,
    }
}

// ============================================================================
// 4. WGSL Compute & Wind Displacement Shader (`GPU_FOLIAGE_CULL_WGSL`)
// ============================================================================

/// WGSL compute culling & foliage wind vertex displacement shader.
///
/// Entry points:
/// - `cs_cull_foliage_lods` (`@workgroup_size(64, 1, 1)`): Frustum + distance + 3-tier LOD
///   culling with atomic stream compaction into `indirect_draws` and LOD-partitioned
///   `visible_indices`.
/// - `eval_foliage_wind_offset(world_pos, height_factor, wind_vec, time)`: Reusable wind
///   vertex displacement helper (primary trunk bend + secondary branch flutter + gust wave).
pub const GPU_FOLIAGE_CULL_WGSL: &str = r#"
struct GpuFoliageInstance {
    pos_scale: vec4<f32>,
    bounds_wind: vec4<f32>,
    species_flags: vec4<u32>,
};

struct GpuDrawIndexedIndirect {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_max_dist: vec4<f32>,
    lod_distances: vec4<f32>,
    wind_params: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_cull: GpuCullUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuFoliageInstance>;
@group(0) @binding(2) var<storage, read_write> indirect_draws: array<GpuDrawIndexedIndirect>;
@group(0) @binding(3) var<storage, read_write> visible_indices: array<u32>;

const MAX_FOLIAGE_WIND_SPEED: f32 = 40.0;

// Procedural wind vertex displacement:
// - Primary trunk bend (quadratic in height_factor, pinned to zero at root)
// - Secondary branch flutter (higher-frequency inline + cross-wind oscillation)
// - Travelling spatial gust wave
// - Arc-length vertical droop
fn eval_foliage_wind_offset(
    world_pos: vec3<f32>,
    height_factor: f32,
    wind_vec: vec3<f32>,
    time: f32,
) -> vec3<f32> {
    let h = clamp(height_factor, 0.0, 1.0);
    if (h <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let wind_horiz = vec3<f32>(wind_vec.x, 0.0, wind_vec.z);
    let raw_speed = length(wind_horiz);
    if (raw_speed <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let wind_speed = min(raw_speed, MAX_FOLIAGE_WIND_SPEED);
    let wind_dir = wind_horiz / raw_speed;
    let wind_perp = vec3<f32>(-wind_dir.z, 0.0, wind_dir.x);

    let strength = min(wind_speed / 12.0, 2.5);
    let h2 = h * h;

    let spatial_proj = world_pos.x * wind_dir.x + world_pos.z * wind_dir.z;
    let instance_phase = world_pos.x * 0.37 + world_pos.z * 0.53;
    let gust_wave = 0.5 + 0.5 * sin(spatial_proj * 0.08 - time * 1.4);

    let trunk_osc = sin(time * 1.15 + instance_phase);
    let trunk_amp = (0.18 + 0.14 * trunk_osc + 0.22 * gust_wave) * strength * h2;

    let flutter_phase = time * 4.7 + instance_phase * 2.3 + world_pos.y * 1.1;
    let flutter_inline = sin(flutter_phase) * 0.045 * strength * h;
    let flutter_cross = cos(flutter_phase * 1.31 + 1.2) * 0.055 * strength * h;

    let horiz = wind_dir * (trunk_amp + flutter_inline) + wind_perp * flutter_cross;
    let horiz_len_sq = horiz.x * horiz.x + horiz.z * horiz.z;
    let vertical_droop = -0.15 * min(horiz_len_sq, 2.0) * h;

    return vec3<f32>(horiz.x, vertical_droop, horiz.z);
}

// Unified Y-up octahedral UV encoding (matching console_magic & qem_impostor_baker).
fn encode_octahedral_uv_y_up(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-8);
    var ox = d.x / l1;
    var oz = d.z / l1;
    if (d.y < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sz = select(-1.0, 1.0, oz >= 0.0);
        let fx = (1.0 - abs(oz)) * sx;
        let fz = (1.0 - abs(ox)) * sz;
        ox = fx;
        oz = fz;
    }
    return clamp(vec2<f32>(ox, oz) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

// 3-sample barycentric octahedral triangle weights summing to 1.0.
fn sample_octahedral_3sample_weights(dir: vec3<f32>, grid_dim: u32) -> vec3<f32> {
    let uv = encode_octahedral_uv_y_up(dir);
    let max_f = f32(max(grid_dim, 2u) - 1u);
    let gx = uv.x * max_f;
    let gy = uv.y * max_f;
    let fx = clamp(gx - floor(gx), 0.0, 1.0);
    let fy = clamp(gy - floor(gy), 0.0, 1.0);
    if (fx + fy <= 1.0) {
        return vec3<f32>(max(1.0 - fx - fy, 0.0), fx, fy);
    }
    return vec3<f32>(max(fx + fy - 1.0, 0.0), max(1.0 - fy, 0.0), max(1.0 - fx, 0.0));
}

// Blue-noise stochastic transition band (140..200 m) for far-canopy 3DGS / LightFieldKan2KiB.
fn blue_noise_lod2_transition(px_seed: u32, dist_m: f32, start_m: f32, end_m: f32) -> bool {
    let t = clamp((dist_m - start_m) / max(end_m - start_m, 1e-3), 0.0, 1.0);
    let r2 = fract(f32(px_seed & 0xFFFFu) * 0.7548777 + f32((px_seed >> 16u) & 0xFFFFu) * 0.5698403);
    return t > r2;
}

// Unified hierarchical TreeWindVertexAttrib + instance wind offset.
fn eval_foliage_wind_unified_wgsl(
    local_pos: vec3<f32>,
    world_origin: vec3<f32>,
    pivot: vec3<f32>,
    stiffness: f32,
    phase_offset: f32,
    leaf_flutter: f32,
    height_factor: f32,
    wind_vec: vec3<f32>,
    time_sec: f32,
) -> vec3<f32> {
    let base_sway = eval_foliage_wind_offset(world_origin, height_factor, wind_vec, time_sec);
    let speed = min(length(vec2<f32>(wind_vec.x, wind_vec.z)), MAX_FOLIAGE_WIND_SPEED);
    if (speed <= 1e-6) {
        return base_sway;
    }
    let dir = normalize(vec3<f32>(wind_vec.x, 0.0, wind_vec.z));
    let amp = speed * 0.035;
    let lever = length(local_pos - pivot);
    let flexibility = clamp(1.0 - stiffness, 0.0, 1.0);
    let primary = dir * (amp * flexibility * (0.25 + 0.18 * lever) * sin(time_sec * 1.15 + phase_offset));
    let side = normalize(cross(dir, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let flutter = (side * 0.7 + vec3<f32>(0.0, 0.3, 0.0))
        * (amp * 0.22 * leaf_flutter * sin(time_sec * 1.15 * 4.3 + phase_offset * 2.7));
    return base_sway * 0.5 + primary + flutter;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_foliage_lods(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let instance_count = u_cull.counts.x;
    if (idx >= instance_count) {
        return;
    }

    let inst = instances[idx];
    let pos = inst.pos_scale.xyz;
    let radius = max(inst.bounds_wind.x, 0.0);

    // 1. Distance cull against maximum LOD2 distance
    let cam = u_cull.camera_pos_max_dist.xyz;
    let max_dist = min(u_cull.camera_pos_max_dist.w, u_cull.lod_distances.z);
    let delta = pos - cam;
    let dist_sq = dot(delta, delta);
    if (dist_sq > max_dist * max_dist) {
        return;
    }

    // 2. Conservative 6-plane frustum bounding-sphere test
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        let plane = u_cull.frustum_planes[p];
        let signed_dist = dot(plane.xyz, pos) + plane.w;
        if (signed_dist < -radius) {
            return;
        }
    }

    // 3. Select LOD tier: LOD0 (<45m), LOD1 (45..140m), LOD2 (140..500m)
    let lod0_max = u_cull.lod_distances.x;
    let lod1_max = u_cull.lod_distances.y;
    var lod: u32 = 2u;
    if (dist_sq < lod0_max * lod0_max) {
        lod = 0u;
    } else if (dist_sq < lod1_max * lod1_max) {
        lod = 1u;
    }

    // 4. Atomically increment indirect draw count and compact into LOD-partitioned visible buffer
    let slot = atomicAdd(&indirect_draws[lod].instance_count, 1u);
    let lod_stride = u_cull.counts.y;
    if (slot < lod_stride) {
        visible_indices[lod * lod_stride + slot] = idx;
    }
}
"#;

// ============================================================================
// 5. Hardware wgpu 30 Compute Culling Pipeline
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
    rx.recv().map_err(|_| {
        RenderHardwareError::Execution("GPU foliage readback channel closed".into())
    })??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU foliage map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Reusable hardware `wgpu 30` GPU compute foliage culler.
///
/// Keeps the foliage instance buffer resident in VRAM so per-frame culling requires only
/// updating `GpuCullUniforms` (160 B) + resetting the 3 `GpuDrawIndexedIndirect` structs (60 B)
/// and dispatching `ceil(instance_count / 64)` workgroups.
#[derive(Debug)]
pub struct GpuFoliageCuller {
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    visible_indices_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_capacity: u32,
    lod_stride: u32,
}

impl GpuFoliageCuller {
    /// Allocate GPU buffers and compile the `cs_cull_foliage_lods` compute pipeline for `instances`.
    pub fn new(
        device: &wgpu::Device,
        instances: &[GpuFoliageInstance],
        initial_uniforms: &GpuCullUniforms,
        lod_templates: &[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
    ) -> Result<Self, RenderHardwareError> {
        let instance_capacity = (instances.len() as u32).max(1);
        let lod_stride = initial_uniforms.counts[1].max(instance_capacity);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_foliage_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_FOLIAGE_CULL_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_foliage_cull_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_foliage_cull_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_foliage_lods"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull_foliage_lods"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_foliage_cull_uniforms"),
            contents: bytemuck::bytes_of(initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_instance = [GpuFoliageInstance::zeroed()];
        let instance_slice = if instances.is_empty() {
            &dummy_instance[..]
        } else {
            instances
        };
        let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_foliage_instances"),
            contents: bytemuck::cast_slice(instance_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_foliage_indirect_draws"),
            contents: bytemuck::cast_slice(lod_templates),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let visible_bytes = (lod_stride as u64)
            .saturating_mul(FOLIAGE_LOD_COUNT as u64)
            .saturating_mul(std::mem::size_of::<u32>() as u64)
            .max(12);
        let visible_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_foliage_visible_indices"),
            size: visible_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_foliage_cull_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visible_indices_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            pipeline,
            uniform_buffer,
            instance_buffer,
            indirect_buffer,
            visible_indices_buffer,
            bind_group,
            instance_capacity,
            lod_stride,
        })
    }

    /// Indirect draw buffer (`3 × 20 B = 60 B`) ready for `multi_draw_indexed_indirect`.
    #[inline]
    #[must_use]
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// LOD-partitioned visible instance index buffer (`3 × lod_stride × 4 B`).
    #[inline]
    #[must_use]
    pub fn visible_indices_buffer(&self) -> &wgpu::Buffer {
        &self.visible_indices_buffer
    }

    /// Resident foliage instance storage buffer.
    #[inline]
    #[must_use]
    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instance_buffer
    }

    /// Maximum number of resident instances (the buffer size given at creation).
    #[inline]
    #[must_use]
    pub const fn instance_capacity(&self) -> u32 {
        self.instance_capacity
    }

    /// Overwrite the resident instances from the start of the buffer (streamed,
    /// camera-local sets). Writes at most [`Self::instance_capacity`] instances
    /// and returns how many were written; pass that count as `counts[0]` of the
    /// next [`Self::encode_cull_pass`].
    pub fn write_instances(&self, queue: &wgpu::Queue, instances: &[GpuFoliageInstance]) -> u32 {
        let n = instances.len().min(self.instance_capacity as usize);
        if n > 0 {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances[..n]));
        }
        n as u32
    }

    /// Update uniforms and reset indirect draw counts, then encode `cs_cull_foliage_lods`.
    pub fn encode_cull_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &GpuCullUniforms,
        lod_templates: &[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
    ) {
        let mut reset_draws = *lod_templates;
        for draw in &mut reset_draws {
            draw.instance_count = 0;
        }
        let mut clamped_uniforms = *uniforms;
        clamped_uniforms.counts[0] = uniforms.counts[0].min(self.instance_capacity);
        clamped_uniforms.counts[1] = self.lod_stride;

        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&clamped_uniforms),
        );
        queue.write_buffer(&self.indirect_buffer, 0, bytemuck::cast_slice(&reset_draws));

        let instance_count = clamped_uniforms.counts[0];
        if instance_count == 0 {
            return;
        }

        let workgroups = instance_count.div_ceil(FOLIAGE_CULL_WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_foliage_cull_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Dispatch culling on GPU, wait for completion, and read back indirect draws + compacted indices.
    pub fn dispatch_and_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuCullUniforms,
        lod_templates: &[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
    ) -> Result<FoliageCullResult, RenderHardwareError> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_foliage_cull_encoder"),
        });
        self.encode_cull_pass(queue, &mut encoder, uniforms, lod_templates);

        let gpu_start = Instant::now();
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let gpu_elapsed_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        // Read back the 3 indirect draw structs (60 bytes) and compacted visible indices.
        let indirect_byte_len = std::mem::size_of::<[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT]>();
        let indirect_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_foliage_indirect_staging"),
            size: indirect_byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let visible_byte_len = self.visible_indices_buffer.size() as usize;
        let visible_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_foliage_visible_staging"),
            size: visible_byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_foliage_readback_copy"),
        });
        copy_enc.copy_buffer_to_buffer(
            &self.indirect_buffer,
            0,
            &indirect_staging,
            0,
            indirect_byte_len as u64,
        );
        copy_enc.copy_buffer_to_buffer(
            &self.visible_indices_buffer,
            0,
            &visible_staging,
            0,
            visible_byte_len as u64,
        );
        queue.submit(Some(copy_enc.finish()));

        let indirect_raw = read_mapped_bytes(device, &indirect_staging, indirect_byte_len)?;
        let indirect_slice: &[GpuDrawIndexedIndirect] = bytemuck::cast_slice(&indirect_raw);
        let indirect_draws = [indirect_slice[0], indirect_slice[1], indirect_slice[2]];

        let visible_raw = read_mapped_bytes(device, &visible_staging, visible_byte_len)?;
        let visible_all: &[u32] = bytemuck::cast_slice(&visible_raw);

        let stride = self.lod_stride as usize;
        let c0 = (indirect_draws[0].instance_count as usize).min(stride);
        let c1 = (indirect_draws[1].instance_count as usize).min(stride);
        let c2 = (indirect_draws[2].instance_count as usize).min(stride);

        let lod0_indices = visible_all[0..c0].to_vec();
        let lod1_indices = visible_all[stride..stride + c1].to_vec();
        let lod2_indices = visible_all[2 * stride..2 * stride + c2].to_vec();

        Ok(FoliageCullResult {
            indirect_draws,
            lod0_indices,
            lod1_indices,
            lod2_indices,
            gpu_elapsed_ms,
        })
    }
}

/// Convenience entry point: upload `instances`, run `cs_cull_foliage_lods` on live hardware GPU,
/// and return compacted per-LOD indices, indirect draw args, and measured GPU cull time in `ms`.
pub fn cull_foliage_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    instances: &[GpuFoliageInstance],
    uniforms: &GpuCullUniforms,
    lod_templates: &[GpuDrawIndexedIndirect; FOLIAGE_LOD_COUNT],
) -> Result<FoliageCullResult, RenderHardwareError> {
    let culler = GpuFoliageCuller::new(device, instances, uniforms, lod_templates)?;
    culler.dispatch_and_readback(device, queue, uniforms, lod_templates)
}

// ============================================================================
// 6. Unit & Live Apple Silicon Metal wgpu 30 Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::*;
    use crate::{PerspectiveCamera3D, WgpuRenderDevice};

    fn make_deterministic_foliage_field(count: usize) -> Vec<GpuFoliageInstance> {
        let mut instances = Vec::with_capacity(count);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            // SplitMix64 deterministic PRNG
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let bits = (z ^ (z >> 31)) >> 40;
            (bits as f32) / ((1u32 << 24) as f32)
        };

        for i in 0..count {
            // Distribute across 360 degrees and radial distance 5m..640m so all 3 LODs and
            // distance/frustum culls are heavily exercised.
            let angle = next_f32() * std::f32::consts::TAU;
            let u = next_f32();
            // Mix near, mid, far, and beyond-500m rings for rich tier coverage.
            let radial = 5.0 + (u * u) * 635.0;
            let x = angle.cos() * radial;
            let z = angle.sin() * radial;
            let y = (next_f32() - 0.5) * 14.0;
            let scale = 0.7 + next_f32() * 1.1;
            let radius = 1.2 + next_f32() * 3.0;
            let yaw = next_f32() * std::f32::consts::TAU;
            let mut inst = GpuFoliageInstance::new([x, y, z], scale, radius, yaw, (i % 8) as u32);
            inst.bounds_wind[3] = next_f32() * std::f32::consts::TAU;
            inst.species_flags[3] = i as u32;
            instances.push(inst);
        }
        instances
    }

    #[test]
    fn gpu_foliage_struct_abi_alignment() {
        assert_eq!(size_of::<GpuFoliageInstance>(), 48);
        assert_eq!(align_of::<GpuFoliageInstance>(), 4);
        assert_eq!(size_of::<GpuDrawIndexedIndirect>(), 20);
        assert_eq!(align_of::<GpuDrawIndexedIndirect>(), 4);
        assert_eq!(size_of::<GpuCullUniforms>(), 160);
        assert_eq!(align_of::<GpuCullUniforms>(), 4);

        let inst = GpuFoliageInstance::new([1.0, 2.0, 3.0], 1.5, 2.25, 0.75, 4);
        let bytes = bytemuck::bytes_of(&inst);
        assert_eq!(bytes.len(), 48);
        let roundtrip: &GpuFoliageInstance = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, inst);

        let draw = GpuDrawIndexedIndirect::template(1200, 0, 0, 16384);
        assert_eq!(bytemuck::bytes_of(&draw).len(), 20);
    }

    #[test]
    fn foliage_wind_displacement_bounded_and_root_pinned() {
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(42.5, 1.2, -19.8),
            Vec3::new(-310.0, 8.0, 220.0),
        ];
        let winds = [
            Vec3::new(6.0, 0.0, 2.0),
            Vec3::new(-18.0, 0.0, 14.0),
            Vec3::new(250.0, 0.0, -180.0), // Extreme hurricane clamp test
        ];

        for pos in positions {
            for wind in winds {
                for &t in &[0.0_f32, 1.37, 19.5, 123.4] {
                    // Height 0 (and negative) MUST be strictly pinned to zero.
                    assert_eq!(eval_foliage_wind_offset(pos, 0.0, wind, t), Vec3::ZERO);
                    assert_eq!(eval_foliage_wind_offset(pos, -0.25, wind, t), Vec3::ZERO);

                    let mid = eval_foliage_wind_offset(pos, 0.5, wind, t);
                    let tip = eval_foliage_wind_offset(pos, 1.0, wind, t);

                    assert!(mid.is_finite(), "mid wind offset must be finite");
                    assert!(tip.is_finite(), "tip wind offset must be finite");
                    // Strictly bounded even under 250 m/s hurricane wind input.
                    assert!(
                        tip.length() < 3.0,
                        "wind displacement exceeded safety bound: {tip:?}"
                    );
                    assert!(
                        tip.length() > 0.01,
                        "crown should visibly sway under non-zero wind: {tip:?}"
                    );
                    assert!(
                        tip.y <= 0.0,
                        "trunk arc droop must not stretch upward: {tip:?}"
                    );
                }
            }
        }

        // Calm wind produces zero displacement everywhere.
        assert_eq!(
            eval_foliage_wind_offset(Vec3::new(10.0, 3.0, -5.0), 1.0, Vec3::ZERO, 5.0),
            Vec3::ZERO
        );
    }

    #[test]
    fn foliage_lod_tiers_and_zero_frustum_false_negatives() {
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 1000.0;
        cam.look_at(Vec3::new(0.0, 0.0, -100.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let instances = vec![
            // 0: LOD0 Hero (20m ahead)
            GpuFoliageInstance::new([0.0, 0.0, -20.0], 1.0, 2.0, 0.0, 0),
            // 1: LOD1 Mid (90m ahead)
            GpuFoliageInstance::new([5.0, 0.0, -90.0], 1.0, 2.5, 0.0, 1),
            // 2: LOD2 Octahedral Impostor (320m ahead)
            GpuFoliageInstance::new([-15.0, 0.0, -320.0], 1.0, 3.0, 0.0, 2),
            // 3: Culled by distance (520m ahead > 500m)
            GpuFoliageInstance::new([0.0, 0.0, -520.0], 1.0, 3.0, 0.0, 3),
            // 4: Culled behind camera (+25m along +Z)
            GpuFoliageInstance::new([0.0, 0.0, 25.0], 1.0, 2.0, 0.0, 4),
            // 5: Edge-of-frustum bounding sphere test: center slightly outside right plane at z=-30,
            //    but radius=4.0 intersects frustum -> MUST NOT be false-negative culled!
            GpuFoliageInstance::new([33.0, 0.0, -30.0], 1.0, 4.0, 0.0, 5),
        ];

        let uniforms = GpuCullUniforms::from_frustum(
            &frustum,
            cam.position,
            instances.len() as u32,
            Vec3::new(4.0, 0.0, 1.0),
            0.0,
        );
        let templates = uniforms.default_indirect_templates([2400, 600, 12]);
        let res = cull_foliage_cpu(&instances, &uniforms, &templates);

        assert_eq!(res.lod_counts(), [2, 1, 1]);
        assert_eq!(res.lod0_indices, vec![0, 5]);
        assert_eq!(res.lod1_indices, vec![1]);
        assert_eq!(res.lod2_indices, vec![2]);
    }

    #[test]
    fn gpu_foliage_cull_wgsl_validates_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available for GPU foliage WGSL validation"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_gpu_foliage_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_FOLIAGE_CULL_WGSL.into()),
        });
        let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_foliage_lods"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_cull_foliage_lods"),
            compilation_options: Default::default(),
            cache: None,
        });

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "GPU_FOLIAGE_CULL_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_16384_foliage_cull_matches_cpu_exact_lod_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute 16,384-instance foliage culling test"
            );
            return;
        };

        const INSTANCE_COUNT: usize = 16_384;
        let instances = make_deterministic_foliage_field(INSTANCE_COUNT);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 6.0, 0.0), 65.0, 16.0 / 9.0);
        cam.near = 0.25;
        cam.far = 1000.0;
        cam.look_at(Vec3::new(0.0, 4.0, -100.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let uniforms = GpuCullUniforms::from_frustum(
            &frustum,
            cam.position,
            INSTANCE_COUNT as u32,
            Vec3::new(5.5, 0.0, -2.0),
            3.25,
        );
        let templates = uniforms.default_indirect_templates([3600, 840, 12]);

        let cpu = cull_foliage_cpu(&instances, &uniforms, &templates);
        let gpu = cull_foliage_gpu(device, queue, &instances, &uniforms, &templates)
            .expect("live Metal GPU foliage cull must succeed");

        let [g0, g1, g2] = gpu.lod_counts();
        let [c0, c1, c2] = cpu.lod_counts();
        println!(
            "[Metal GPU Foliage Cull] 16,384 instances -> LOD0={g0}, LOD1={g1}, LOD2={g2}, total={}/{} culled={} in {:.3} ms",
            gpu.total_visible(),
            INSTANCE_COUNT,
            INSTANCE_COUNT as u32 - gpu.total_visible(),
            gpu.gpu_elapsed_ms
        );

        assert!(gpu.total_visible() <= INSTANCE_COUNT as u32);
        assert!(
            g0 > 0 && g1 > 0 && g2 > 0,
            "all 3 LOD tiers must be populated"
        );
        assert_eq!(
            [g0, g1, g2],
            [c0, c1, c2],
            "GPU and CPU per-LOD instance counts must match exactly"
        );

        // Indirect draw metadata preserved verbatim (only instance_count mutated by GPU).
        for lod in 0..FOLIAGE_LOD_COUNT {
            assert_eq!(
                gpu.indirect_draws[lod].index_count,
                templates[lod].index_count
            );
            assert_eq!(
                gpu.indirect_draws[lod].first_index,
                templates[lod].first_index
            );
            assert_eq!(
                gpu.indirect_draws[lod].base_vertex,
                templates[lod].base_vertex
            );
            assert_eq!(
                gpu.indirect_draws[lod].first_instance,
                templates[lod].first_instance
            );
        }

        // Verify exact visible index set parity per LOD (0 frustum false-negatives / false-positives).
        let mut gpu_l0 = gpu.lod0_indices.clone();
        let mut gpu_l1 = gpu.lod1_indices.clone();
        let mut gpu_l2 = gpu.lod2_indices.clone();
        gpu_l0.sort_unstable();
        gpu_l1.sort_unstable();
        gpu_l2.sort_unstable();

        assert_eq!(gpu_l0, cpu.lod0_indices, "LOD0 visible index set mismatch");
        assert_eq!(gpu_l1, cpu.lod1_indices, "LOD1 visible index set mismatch");
        assert_eq!(gpu_l2, cpu.lod2_indices, "LOD2 visible index set mismatch");
    }

    #[test]
    fn lod2_modes_yup_3sample_kan_splat_and_unified_wind_abi() {
        let atlas = OctahedralImpostorAtlas::new(8, 10_000);
        let kan = LightFieldKanTableGpu::foliage_preset([0.16, 0.44, 0.12], 0.9);
        let splat = CanopyGaussianSplat48::new(
            Vec3::new(0.0, 4.0, -170.0),
            bevy_math::Quat::IDENTITY,
            Vec3::new(4.0, 3.0, 4.0),
            0.85,
            [[0.2, 0.5, 0.15], [0.0; 3], [0.05, 0.1, 0.02], [0.0; 3]],
        );

        let inst_oct = GpuFoliageInstance::new([0.0, 0.0, -170.0], 1.0, 4.0, 0.0, 0)
            .with_lod2_mode(FoliageLod2Mode::OctahedralYUp3Sample);
        let inst_kan = inst_oct.with_lod2_mode(FoliageLod2Mode::LightFieldKan2KiB);
        let inst_splat = inst_oct.with_lod2_mode(FoliageLod2Mode::CanopyGaussianSplat48);

        let cam = Vec3::ZERO;
        let eval_oct = evaluate_lod2_foliage_cpu(
            &inst_oct,
            [12, 19],
            cam,
            Vec3::Y,
            Vec2::splat(0.5),
            &atlas,
            &kan,
            Some(&splat),
        );
        assert_eq!(eval_oct.mode, FoliageLod2Mode::OctahedralYUp3Sample);
        assert!((eval_oct.octahedral_weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let eval_kan = evaluate_lod2_foliage_cpu(
            &inst_kan,
            [12, 19],
            cam,
            Vec3::Y,
            Vec2::splat(0.5),
            &atlas,
            &kan,
            Some(&splat),
        );
        assert!(eval_kan.rgba[1] > eval_kan.rgba[0] && eval_kan.rgba[3] > 0.8);

        let eval_splat = evaluate_lod2_foliage_cpu(
            &inst_splat,
            [12, 19],
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::Y,
            Vec2::splat(0.5),
            &atlas,
            &kan,
            Some(&splat),
        );
        assert!(eval_splat.rgba[3] > 0.5);

        let attrib = TreeWindVertexAttrib {
            branch_pivot_pos: [0.0, 1.0, 0.0],
            hierarchy_order: 3,
            stiffness: 0.25,
            phase_offset: 0.6,
            leaf_flutter: 0.9,
        };
        let wind_off = eval_foliage_wind_unified(
            Vec3::new(0.5, 4.0, 0.2),
            Vec3::new(10.0, 0.0, -10.0),
            0.8,
            Vec3::new(6.0, 0.0, 2.0),
            1.7,
            Some(&attrib),
        );
        assert!(wind_off.is_finite() && wind_off.length() > 0.01);
    }
}
