// SPDX-License-Identifier: MPL-2.0
//! Zero-Storage GPU Compute Grass (`MPL-2.0`).
//!
//! Clean-room, zero-VRAM-blade-mesh compute grass system combining ideas from
//! Jahrmann & Wimmer (2017) *Responsive Real-Time Grass Rendering* and `GEMI/bevy-grass`:
//!
//! - **Zero Blade Meshes in VRAM:** `cs_grass_generate_and_cull` (`@workgroup_size(8, 8, 1)`)
//!   generates, frustum/distance/orientation-culls, wind-simulates, tramples, and atomically
//!   compacts procedural 3-control-point quadratic Bézier grass blades (plus clover &
//!   wildflower ground-cover variants) directly into an indirect draw buffer
//!   (`GpuGrassIndirectArgs`).
//! - **512-Interactor Trample (`cs_grass_trample` & inline trample):** Supports up to
//!   [`MAX_GRASS_INTERACTORS`] (`512`) dynamic characters, vehicles, and explosions
//!   (`GpuGrassInteractor`, 32 B) with radial push-down and directional bend recovery.
//! - **Exact Per-Blade Motion Vectors (`prev_p2` vs `p2`):** Evaluates wind & trample at
//!   both `t` and `t - dt` so `ForeplaySR` TAAU (`gpu_visbuf_3dgs_sr.rs`) never ghosts.
//! - **Rounded Blade Normals, Backlit Translucency & Horizon Blending:** `cs_grass_shade_preview`
//!   evaluates the quadratic Bézier tangent + rounded cross-section normal, clump/dry-tip
//!   color variation, backlit subsurface scattering, and smooth distance-based horizon
//!   albedo blending into the terrain past `150–200 m`.

use std::collections::HashMap;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::pipeline::Frustum;
use crate::wgpu_backend::RenderHardwareError;

/// Maximum number of dynamic interactors (characters, vehicles, explosions) per dispatch.
pub const MAX_GRASS_INTERACTORS: usize = 512;

/// Workgroup X/Y dimension for `cs_grass_generate_and_cull` (`@workgroup_size(8, 8, 1)`).
pub const GRASS_GENERATE_WORKGROUP_DIM: u32 = 8;

/// Workgroup size for `cs_grass_trample` and `cs_grass_shade_preview` (`@workgroup_size(64, 1, 1)`).
pub const GRASS_LINEAR_WORKGROUP_SIZE: u32 = 64;

/// Default vertex count per procedural quadratic Bézier blade (7 quads = 15 strip vertices).
pub const DEFAULT_GRASS_VERTEX_COUNT: u32 = 15;

/// Flag: enable 6-plane camera frustum culling.
pub const GRASS_FLAG_FRUSTUM_CULL: u32 = 1 << 0;
/// Flag: enable grazing-angle / orientation thinning cull.
pub const GRASS_FLAG_ORIENTATION_CULL: u32 = 1 << 1;
/// Flag: enable 512-interactor trample bend inside `cs_grass_generate_and_cull`.
pub const GRASS_FLAG_ENABLE_TRAMPLE: u32 = 1 << 2;
/// Flag: enable wind curl/gust simulation.
pub const GRASS_FLAG_ENABLE_WIND: u32 = 1 << 3;

/// Ground-cover species variant encoded into `prev_p2_color_kind.w`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrassKind {
    /// Standard tapered quadratic Bézier grass blade.
    Blade = 0,
    /// Low broad-leaf clover patch.
    Clover = 1,
    /// Tall flowering wildflower stem.
    Wildflower = 2,
}

impl GrassKind {
    /// Decode a 2-bit species tag from packed metadata.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 0x3 {
            1 => Self::Clover,
            2 => Self::Wildflower,
            _ => Self::Blade,
        }
    }
}

// ============================================================================
// 1. GPU-Shared ABI Structs (32 B / 64 B / 208 B / 16 B / 16 B / 48 B)
// ============================================================================

/// Dynamic trample interactor (character, vehicle, explosion) in world space (32 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGrassInteractor {
    /// `xyz` = world-space center (meters), `w` = influence radius (meters).
    pub pos_radius: [f32; 4],
    /// `xyz` = world-space velocity (m/s), `w` = trample strength (`0.0..=2.0`).
    pub vel_strength: [f32; 4],
}

impl GpuGrassInteractor {
    /// Construct a trample interactor.
    #[must_use]
    pub const fn new(position: [f32; 3], radius: f32, velocity: [f32; 3], strength: f32) -> Self {
        Self {
            pos_radius: [position[0], position[1], position[2], radius],
            vel_strength: [velocity[0], velocity[1], velocity[2], strength],
        }
    }
}

/// Emitted procedural quadratic Bézier grass blade instance (64 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGrassInstance {
    /// `xyz` = base control point `p0` (world meters), `w` = blade height (meters).
    pub p0_base_height: [f32; 4],
    /// `xyz` = mid control point `p1` (world meters), `w` = blade width (meters).
    pub p1_mid_width: [f32; 4],
    /// `xyz` = tip control point `p2` at current time `t` (world meters),
    /// `w` = trample bend factor `[0.0, 1.0]`.
    pub p2_tip_bend: [f32; 4],
    /// `xyz` = tip control point `prev_p2` at `t - dt` (for `ForeplaySR` TAAU motion vectors),
    /// `w` = `f32::from_bits(packed_meta)` encoding kind, clump, dry-tip, and seed.
    pub prev_p2_color_kind: [f32; 4],
}

impl GpuGrassInstance {
    /// Unpack `(kind, clump_norm, dry_tip_norm, seed_norm)` from `prev_p2_color_kind[3]`.
    #[must_use]
    pub fn unpack_meta(&self) -> (GrassKind, f32, f32, f32) {
        let bits = self.prev_p2_color_kind[3].to_bits();
        let kind = GrassKind::from_bits(bits & 0x3);
        let clump = ((bits >> 2) & 0xFF) as f32 / 255.0;
        let dry_tip = ((bits >> 10) & 0xFF) as f32 / 255.0;
        let seed = ((bits >> 18) & 0x3FFF) as f32 / 16383.0;
        (kind, clump, dry_tip, seed)
    }

    /// World-space tip motion vector `curr_p2 - prev_p2` for TAAU.
    #[must_use]
    pub fn tip_motion_vector(&self) -> Vec3 {
        Vec3::new(
            self.p2_tip_bend[0] - self.prev_p2_color_kind[0],
            self.p2_tip_bend[1] - self.prev_p2_color_kind[1],
            self.p2_tip_bend[2] - self.prev_p2_color_kind[2],
        )
    }
}

/// Terrain height + splat + roadside sampling configuration (`32 B`, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGrassTerrainConfig {
    /// `xy` = world-space min XZ origin (meters), `zw` = world-space XZ span (meters).
    pub origin_size_xz: [f32; 4],
    /// `x` = grid width (`>= 2`), `y` = grid height (`>= 2`), `z` = mode flags, `w` = roadbed cull threshold (`zone_blend`).
    pub dims_flags: [u32; 4],
}

/// CPU/GPU-uploadable `TerrainHeightSplat` (`[height_m, grass_weight, moisture, rock_weight]`)
/// + `RoadsideField` (`[signed_dist, cut_fill_delta, moisture, zone_blend]`) buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuGrassTerrainField {
    pub config: GpuGrassTerrainConfig,
    pub height_splat: Vec<[f32; 4]>,
    pub roadside: Vec<[f32; 4]>,
}

impl GpuGrassTerrainField {
    /// Construct from explicit `TerrainHeightSplat` and `RoadsideField` grids.
    #[must_use]
    pub fn new(
        origin_xz: [f32; 2],
        size_xz: [f32; 2],
        width: u32,
        height: u32,
        height_splat: Vec<[f32; 4]>,
        roadside: Vec<[f32; 4]>,
    ) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let len = (w as usize) * (h as usize);
        let mut hs = height_splat;
        hs.resize(len, [0.0, 1.0, 0.5, 0.0]);
        let mut rs = roadside;
        rs.resize(len, [100.0, 0.0, 0.5, 1.0]);
        Self {
            config: GpuGrassTerrainConfig {
                origin_size_xz: [
                    origin_xz[0],
                    origin_xz[1],
                    size_xz[0].max(1.0),
                    size_xz[1].max(1.0),
                ],
                dims_flags: [w, h, 1, 0],
            },
            height_splat: hs,
            roadside: rs,
        }
    }

    /// Default `64×64` fallback `TerrainHeightSplat` + wilderness `RoadsideField` for standalone tests.
    #[must_use]
    pub fn default_fallback() -> Self {
        let w = 64u32;
        let h = 64u32;
        let origin_xz = [-256.0_f32, -256.0_f32];
        let size_xz = [512.0_f32, 512.0_f32];
        let mut height_splat = Vec::with_capacity((w * h) as usize);
        let mut roadside = Vec::with_capacity((w * h) as usize);
        for gz in 0..h {
            let wz = origin_xz[1] + (gz as f32 / (h - 1) as f32) * size_xz[1];
            for gx in 0..w {
                let wx = origin_xz[0] + (gx as f32 / (w - 1) as f32) * size_xz[0];
                let h_val = (wx * 0.08).sin() * (wz * 0.07).cos() + 0.35 * ((wx + wz) * 0.17).sin();
                height_splat.push([h_val, 1.0, 0.55, 0.0]);
                roadside.push([100.0, 0.0, 0.5, 1.0]);
            }
        }
        Self::new(origin_xz, size_xz, w, h, height_splat, roadside)
    }
}

/// Uniform parameters for GPU compute grass generation, culling, wind, and shading (208 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGrassUniforms {
    /// `xyz` = camera world position, `w` = max grass draw radius (meters).
    pub camera_pos_radius: [f32; 4],
    /// Six normalized frustum planes (`normal.xyz`, `distance`).
    pub frustum_planes: [[f32; 4]; 6],
    /// `x` = time `t` (s), `y` = delta time `dt` (s), `zw` = normalized wind XZ direction.
    pub wind_time_gust_dir: [f32; 4],
    /// `x` = wind speed, `y` = gust strength, `z` = gust frequency, `w` = curl turbulence scale.
    pub wind_params: [f32; 4],
    /// `xyz` = terrain horizon albedo RGB, `w` = horizon blend start distance (e.g. `150.0` m).
    pub horizon_color_blend_dist: [f32; 4],
    /// `x` = horizon blend end distance (e.g. `200.0` m), `yzw` = normalized sun direction.
    pub horizon_end_sun_dir: [f32; 4],
    /// `xy` = snapped grid origin XZ, `z` = cell size (m), `w` = terrain heightfield amplitude (m).
    pub grid_origin_cell_size: [f32; 4],
    /// `x` = grid dimension (cells per axis), `y` = interactor count (`<= 512`),
    /// `z` = max output blades capacity, `w` = bitflags (`GRASS_FLAG_*`).
    pub counts_flags: [u32; 4],
}

impl GpuGrassUniforms {
    /// Build uniforms from a camera [`Frustum`] and world-snapped grid parameters.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_frustum(
        frustum: &Frustum,
        camera_pos: Vec3,
        max_radius: f32,
        cell_size: f32,
        grid_dim: u32,
        max_out_blades: u32,
        interactor_count: u32,
        wind_time: f32,
        dt: f32,
        wind_dir: Vec2,
    ) -> Self {
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }
        let dir = wind_dir.normalize_or(Vec2::X);
        let safe_cell = cell_size.max(0.05);
        let half_span = 0.5 * (grid_dim as f32) * safe_cell;
        let origin_x = ((camera_pos.x - half_span) / safe_cell).floor() * safe_cell;
        let origin_z = ((camera_pos.z - half_span) / safe_cell).floor() * safe_cell;
        let sun = Vec3::new(0.45, 0.78, 0.43).normalize();

        Self {
            camera_pos_radius: [camera_pos.x, camera_pos.y, camera_pos.z, max_radius],
            frustum_planes: planes,
            wind_time_gust_dir: [wind_time, dt, dir.x, dir.y],
            wind_params: [1.35, 0.85, 1.4, 0.35],
            horizon_color_blend_dist: [0.22, 0.28, 0.14, 150.0],
            horizon_end_sun_dir: [200.0, sun.x, sun.y, sun.z],
            grid_origin_cell_size: [origin_x, origin_z, safe_cell, 0.6],
            counts_flags: [
                grid_dim,
                interactor_count.min(MAX_GRASS_INTERACTORS as u32),
                max_out_blades,
                GRASS_FLAG_FRUSTUM_CULL
                    | GRASS_FLAG_ORIENTATION_CULL
                    | GRASS_FLAG_ENABLE_TRAMPLE
                    | GRASS_FLAG_ENABLE_WIND,
            ],
        }
    }
}

/// Hardware `wgpu::DrawIndirectArgs` layout for procedural grass rendering (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuGrassIndirectArgs {
    /// Vertices per blade (e.g. `15`).
    pub vertex_count: u32,
    /// Atomically incremented surviving blade count.
    pub instance_count: u32,
    /// First vertex index (`0`).
    pub first_vertex: u32,
    /// First instance index (`0`).
    pub first_instance: u32,
}

impl Default for GpuGrassIndirectArgs {
    fn default() -> Self {
        Self {
            vertex_count: DEFAULT_GRASS_VERTEX_COUNT,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        }
    }
}

/// Diagnostic counters written atomically by the GPU grass compute passes (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuGrassStats {
    /// Total 2D grid cells evaluated.
    pub cells_tested: u32,
    /// Cells rejected by slope, distance, frustum, or orientation culling.
    pub culled_frustum_dist: u32,
    /// Surviving blades bent by at least one dynamic interactor.
    pub trampled_blades: u32,
    /// Total blades compacted into `out_blades`.
    pub blades_emitted: u32,
}

/// Shaded quadratic Bézier preview sample emitted by `cs_grass_shade_preview` (48 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGrassPreviewVertex {
    /// `xyz` = evaluated world position on Bézier curve, `w` = curve parameter `t`.
    pub pos_u: [f32; 4],
    /// `xyz` = rounded cross-section normal, `w` = backlit subsurface translucency factor.
    pub normal_translucency: [f32; 4],
    /// `rgb` = horizon-blended shaded albedo, `w` = tip motion-vector magnitude (`m`).
    pub albedo_motion: [f32; 4],
}

// ============================================================================
// 2. WGSL Compute Shaders
// ============================================================================

/// WGSL compute shader source for zero-storage procedural grass generation, culling,
/// 512-interactor trample, exact motion vectors, and quadratic Bézier shading preview.
pub const GPU_GRASS_COMPUTE_WGSL: &str = r#"
struct GpuGrassInteractor {
    pos_radius: vec4<f32>,
    vel_strength: vec4<f32>,
};

struct GpuGrassInstance {
    p0_base_height: vec4<f32>,
    p1_mid_width: vec4<f32>,
    p2_tip_bend: vec4<f32>,
    prev_p2_color_kind: vec4<f32>,
};

struct GpuGrassUniforms {
    camera_pos_radius: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    wind_time_gust_dir: vec4<f32>,
    wind_params: vec4<f32>,
    horizon_color_blend_dist: vec4<f32>,
    horizon_end_sun_dir: vec4<f32>,
    grid_origin_cell_size: vec4<f32>,
    counts_flags: vec4<u32>,
};

struct GpuGrassIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct GpuGrassStats {
    cells_tested: atomic<u32>,
    culled_frustum_dist: atomic<u32>,
    trampled_blades: atomic<u32>,
    blades_emitted: atomic<u32>,
};

struct GpuGrassPreviewVertex {
    pos_u: vec4<f32>,
    normal_translucency: vec4<f32>,
    albedo_motion: vec4<f32>,
};

struct GpuGrassTerrainConfig {
    origin_size_xz: vec4<f32>,
    dims_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_grass: GpuGrassUniforms;
@group(0) @binding(1) var<storage, read> interactors: array<GpuGrassInteractor>;
@group(0) @binding(2) var<storage, read_write> out_blades: array<GpuGrassInstance>;
@group(0) @binding(3) var<storage, read_write> indirect: GpuGrassIndirectArgs;
@group(0) @binding(4) var<storage, read_write> stats: GpuGrassStats;
@group(0) @binding(5) var<storage, read_write> out_preview: array<GpuGrassPreviewVertex>;
@group(0) @binding(6) var<storage, read> terrain_height_splat: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> roadside_field: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> u_terrain: GpuGrassTerrainConfig;

const MAX_INTERACTORS: u32 = 512u;
const FLAG_FRUSTUM_CULL: u32 = 1u;
const FLAG_ORIENTATION_CULL: u32 = 2u;
const FLAG_ENABLE_TRAMPLE: u32 = 4u;
const FLAG_ENABLE_WIND: u32 = 8u;

fn hash_u32(v: u32) -> u32 {
    var x = v;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn hash_2d(ix: i32, iz: i32, salt: u32) -> f32 {
    let ux = bitcast<u32>(ix);
    let uz = bitcast<u32>(iz);
    let h = hash_u32(ux * 374761393u + uz * 668265263u + salt * 1442695041u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn sample_terrain_grid_bilinear(wx: f32, wz: f32, is_roadside: bool) -> vec4<f32> {
    let w = max(u_terrain.dims_flags.x, 2u);
    let h = max(u_terrain.dims_flags.y, 2u);
    let u = clamp((wx - u_terrain.origin_size_xz.x) / max(u_terrain.origin_size_xz.z, 1e-3), 0.0, 1.0);
    let v = clamp((wz - u_terrain.origin_size_xz.y) / max(u_terrain.origin_size_xz.w, 1e-3), 0.0, 1.0);
    let gx = u * f32(w - 1u);
    let gz = v * f32(h - 1u);
    let x0 = min(u32(floor(gx)), w - 1u);
    let z0 = min(u32(floor(gz)), h - 1u);
    let x1 = min(x0 + 1u, w - 1u);
    let z1 = min(z0 + 1u, h - 1u);
    let tx = gx - f32(x0);
    let tz = gz - f32(z0);

    let i00 = z0 * w + x0;
    let i10 = z0 * w + x1;
    let i01 = z1 * w + x0;
    let i11 = z1 * w + x1;
    if (is_roadside) {
        let c00 = roadside_field[i00];
        let c10 = roadside_field[i10];
        let c01 = roadside_field[i01];
        let c11 = roadside_field[i11];
        return mix(mix(c00, c10, tx), mix(c01, c11, tx), tz);
    }
    let c00 = terrain_height_splat[i00];
    let c10 = terrain_height_splat[i10];
    let c01 = terrain_height_splat[i01];
    let c11 = terrain_height_splat[i11];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), tz);
}

fn terrain_height(wx: f32, wz: f32, amp: f32) -> f32 {
    return sample_terrain_grid_bilinear(wx, wz, false).x * amp;
}

fn terrain_normal(wx: f32, wz: f32, amp: f32) -> vec3<f32> {
    let eps = 0.25;
    let hx0 = terrain_height(wx - eps, wz, amp);
    let hx1 = terrain_height(wx + eps, wz, amp);
    let hz0 = terrain_height(wx, wz - eps, amp);
    let hz1 = terrain_height(wx, wz + eps, amp);
    return normalize(vec3<f32>(hx0 - hx1, 2.0 * eps, hz0 - hz1));
}

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = u_grass.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

fn eval_wind_offset(
    wx: f32,
    wz: f32,
    t: f32,
    wind_dir: vec2<f32>,
    params: vec4<f32>,
    phase: f32,
    height: f32,
) -> vec3<f32> {
    let speed = params.x;
    let gust_strength = params.y;
    let gust_freq = params.z;
    let curl_scale = params.w;

    let proj = wx * wind_dir.x + wz * wind_dir.y;
    let gust_wave = sin(proj * 0.22 - t * speed * gust_freq + phase * 1.7);
    let flutter = sin(t * (2.6 + speed * 0.8) + wx * 0.71 + wz * 0.63 + phase * 6.2831853);
    let cross_dir = vec2<f32>(-wind_dir.y, wind_dir.x);
    let sway = (0.35 + 0.65 * (0.5 + 0.5 * gust_wave)) * gust_strength + 0.16 * flutter;
    let curl = sin(proj * 0.15 + t * 1.3 + phase * 3.14159) * curl_scale;

    let horiz = (wind_dir * sway + cross_dir * curl) * height;
    let droop = -0.18 * dot(horiz, horiz) / max(height, 0.1);
    return vec3<f32>(horiz.x, droop, horiz.y);
}

fn eval_trample(
    base_pos: vec3<f32>,
    interactor_count: u32,
    vel_scale: f32,
) -> vec4<f32> {
    var total_push = vec2<f32>(0.0, 0.0);
    var max_bend = 0.0;
    let count = min(interactor_count, MAX_INTERACTORS);
    for (var i = 0u; i < count; i = i + 1u) {
        let item = interactors[i];
        let radius = max(item.pos_radius.w, 0.001);
        let delta = base_pos - item.pos_radius.xyz;
        let dist_sq = dot(delta, delta);
        if (dist_sq < radius * radius) {
            let dist = sqrt(dist_sq);
            let falloff = 1.0 - (dist / radius);
            let strength = clamp(item.vel_strength.w, 0.0, 2.0);
            let bend = clamp(falloff * falloff * strength, 0.0, 1.0);
            var dir2 = delta.xz + item.vel_strength.xz * vel_scale;
            let len2 = length(dir2);
            if (len2 > 1e-4) {
                dir2 = dir2 / len2;
            } else {
                dir2 = vec2<f32>(1.0, 0.0);
            }
            total_push = total_push + dir2 * bend;
            max_bend = max(max_bend, bend);
        }
    }
    return vec4<f32>(total_push.x, total_push.y, max_bend, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_grass_generate_and_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let grid_dim = u_grass.counts_flags.x;
    if (gid.x >= grid_dim || gid.y >= grid_dim) {
        return;
    }

    atomicAdd(&stats.cells_tested, 1u);

    let cell_size = max(u_grass.grid_origin_cell_size.z, 0.05);
    let origin_x = u_grass.grid_origin_cell_size.x;
    let origin_z = u_grass.grid_origin_cell_size.y;
    let terrain_amp = u_grass.grid_origin_cell_size.w;

    let cell_ix = i32(round(origin_x / cell_size)) + i32(gid.x);
    let cell_iz = i32(round(origin_z / cell_size)) + i32(gid.y);

    let jx = hash_2d(cell_ix, cell_iz, 1u);
    let jz = hash_2d(cell_ix, cell_iz, 2u);
    let h_size = hash_2d(cell_ix, cell_iz, 3u);
    let h_yaw = hash_2d(cell_ix, cell_iz, 4u);
    let h_kind = hash_2d(cell_ix, cell_iz, 5u);
    let h_dry = hash_2d(cell_ix, cell_iz, 6u);

    let wx = (f32(cell_ix) + jx) * cell_size;
    let wz = (f32(cell_iz) + jz) * cell_size;
    let splat = sample_terrain_grid_bilinear(wx, wz, false);
    let roadside = sample_terrain_grid_bilinear(wx, wz, true);
    if ((roadside.x < 0.0 && roadside.w < 0.25) || splat.y < 0.05) {
        atomicAdd(&stats.culled_frustum_dist, 1u);
        return;
    }
    let wy = splat.x * terrain_amp;
    let p0 = vec3<f32>(wx, wy, wz);

    let t_norm = terrain_normal(wx, wz, terrain_amp);
    if (t_norm.y < 0.45) {
        atomicAdd(&stats.culled_frustum_dist, 1u);
        return;
    }

    let cam_pos = u_grass.camera_pos_radius.xyz;
    let max_radius = u_grass.camera_pos_radius.w;
    let to_cam = cam_pos - p0;
    let dist_sq = dot(to_cam, to_cam);
    if (dist_sq > max_radius * max_radius) {
        atomicAdd(&stats.culled_frustum_dist, 1u);
        return;
    }

    var kind_u = 0u;
    var height = 0.65 + 0.55 * h_size;
    var width = 0.045 + 0.025 * h_size;
    if (h_kind > 0.90) {
        kind_u = 2u;
        height = 0.80 + 0.45 * h_size;
        width = 0.055;
    } else if (h_kind > 0.76) {
        kind_u = 1u;
        height = 0.30 + 0.22 * h_size;
        width = 0.080;
    }

    let flags = u_grass.counts_flags.w;
    let cull_center = p0 + vec3<f32>(0.0, height * 0.5, 0.0);
    if ((flags & FLAG_FRUSTUM_CULL) != 0u) {
        if (!sphere_in_frustum(cull_center, height * 0.75 + 0.25)) {
            atomicAdd(&stats.culled_frustum_dist, 1u);
            return;
        }
    }

    let yaw = h_yaw * 6.2831853;
    let facing = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    if ((flags & FLAG_ORIENTATION_CULL) != 0u && dist_sq > 25.0) {
        let view_dir = normalize(to_cam);
        if (abs(dot(facing, view_dir)) < 0.06 && h_dry > 0.65) {
            atomicAdd(&stats.culled_frustum_dist, 1u);
            return;
        }
    }

    let lean_dir = vec3<f32>(-sin(yaw), 0.0, cos(yaw));
    let natural_lean = (0.14 + 0.16 * h_size) * height;
    let base_p1 = p0 + vec3<f32>(0.0, height * 0.55, 0.0) + lean_dir * (natural_lean * 0.35);
    let base_p2 = p0 + vec3<f32>(0.0, height, 0.0) + lean_dir * natural_lean;

    var wind_curr = vec3<f32>(0.0, 0.0, 0.0);
    var wind_prev = vec3<f32>(0.0, 0.0, 0.0);
    if ((flags & FLAG_ENABLE_WIND) != 0u) {
        let t_now = u_grass.wind_time_gust_dir.x;
        let dt = max(u_grass.wind_time_gust_dir.y, 0.0);
        let wind_dir = u_grass.wind_time_gust_dir.zw;
        wind_curr = eval_wind_offset(wx, wz, t_now, wind_dir, u_grass.wind_params, h_yaw, height);
        wind_prev = eval_wind_offset(wx, wz, t_now - dt, wind_dir, u_grass.wind_params, h_yaw, height);
    }

    var trample_bend = 0.0;
    var trample_offset = vec3<f32>(0.0, 0.0, 0.0);
    if ((flags & FLAG_ENABLE_TRAMPLE) != 0u && u_grass.counts_flags.y > 0u) {
        let tr = eval_trample(p0, u_grass.counts_flags.y, 0.12);
        trample_bend = tr.z;
        if (trample_bend > 0.01) {
            trample_offset = vec3<f32>(
                tr.x * height * 0.72,
                -trample_bend * height * 0.78,
                tr.y * height * 0.72,
            );
            atomicAdd(&stats.trampled_blades, 1u);
        }
    }

    let p1 = base_p1 + wind_curr * 0.45 + trample_offset * 0.42;
    let p2 = base_p2 + wind_curr + trample_offset;
    let prev_p2 = base_p2 + wind_prev + trample_offset;

    let clump_u = u32(clamp(hash_2d(cell_ix / 4, cell_iz / 4, 7u), 0.0, 1.0) * 255.0);
    let dry_u = u32(clamp(h_dry, 0.0, 1.0) * 255.0);
    let seed_u = u32(clamp(h_size, 0.0, 1.0) * 16383.0);
    let packed_meta = (kind_u & 0x3u)
        | ((clump_u & 0xFFu) << 2u)
        | ((dry_u & 0xFFu) << 10u)
        | ((seed_u & 0x3FFFu) << 18u);

    let slot = atomicAdd(&indirect.instance_count, 1u);
    atomicAdd(&stats.blades_emitted, 1u);
    if (slot < u_grass.counts_flags.z) {
        out_blades[slot] = GpuGrassInstance(
            vec4<f32>(p0, height),
            vec4<f32>(p1, width),
            vec4<f32>(p2, trample_bend),
            vec4<f32>(prev_p2, bitcast<f32>(packed_meta)),
        );
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_grass_trample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = min(atomicLoad(&indirect.instance_count), u_grass.counts_flags.z);
    if (idx >= total || u_grass.counts_flags.y == 0u) {
        return;
    }

    var blade = out_blades[idx];
    let p0 = blade.p0_base_height.xyz;
    let height = blade.p0_base_height.w;
    let tr = eval_trample(p0, u_grass.counts_flags.y, 0.12);
    let bend = tr.z;
    if (bend > 0.01) {
        let offset = vec3<f32>(
            tr.x * height * 0.72,
            -bend * height * 0.78,
            tr.y * height * 0.72,
        );
        blade.p1_mid_width = vec4<f32>(blade.p1_mid_width.xyz + offset * 0.42, blade.p1_mid_width.w);
        blade.p2_tip_bend = vec4<f32>(blade.p2_tip_bend.xyz + offset, max(blade.p2_tip_bend.w, bend));
        blade.prev_p2_color_kind = vec4<f32>(
            blade.prev_p2_color_kind.xyz + offset,
            blade.prev_p2_color_kind.w,
        );
        out_blades[idx] = blade;
        atomicAdd(&stats.trampled_blades, 1u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_grass_shade_preview(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = min(atomicLoad(&indirect.instance_count), u_grass.counts_flags.z);
    if (idx >= total) {
        return;
    }

    let blade = out_blades[idx];
    let p0 = blade.p0_base_height.xyz;
    let p1 = blade.p1_mid_width.xyz;
    let p2 = blade.p2_tip_bend.xyz;
    let trample_bend = blade.p2_tip_bend.w;
    let prev_p2 = blade.prev_p2_color_kind.xyz;
    let packed = bitcast<u32>(blade.prev_p2_color_kind.w);

    let kind = packed & 0x3u;
    let clump = f32((packed >> 2u) & 0xFFu) / 255.0;
    let dry_tip = f32((packed >> 10u) & 0xFFu) / 255.0;

    // Evaluate quadratic Bezier at t = 0.75 (upper-mid blade sample)
    let t = 0.75;
    let omt = 1.0 - t;
    let pos = (omt * omt) * p0 + (2.0 * omt * t) * p1 + (t * t) * p2;
    let tangent = normalize(2.0 * omt * (p1 - p0) + 2.0 * t * (p2 - p1) + vec3<f32>(0.0, 1e-4, 0.0));

    let cam_pos = u_grass.camera_pos_radius.xyz;
    let view_dir = normalize(cam_pos - pos);
    let side = normalize(cross(tangent, view_dir) + vec3<f32>(1e-4, 0.0, 0.0));
    let face_norm = normalize(cross(side, tangent));
    // Rounded cross-section normal tilts slightly across the blade edge
    let rounded_normal = normalize(mix(face_norm, side, 0.25));

    var base_col = vec3<f32>(0.14, 0.34, 0.08);
    var tip_col = vec3<f32>(0.30, 0.56, 0.14);
    if (kind == 1u) {
        base_col = vec3<f32>(0.11, 0.30, 0.10);
        tip_col = vec3<f32>(0.22, 0.48, 0.18);
    } else if (kind == 2u) {
        base_col = vec3<f32>(0.16, 0.34, 0.10);
        tip_col = vec3<f32>(0.78, 0.66, 0.24);
    }

    let dry_col = vec3<f32>(0.54, 0.48, 0.22);
    let clump_tint = 0.85 + 0.30 * clump;
    var albedo = mix(base_col, tip_col, t) * clump_tint;
    albedo = mix(albedo, dry_col, dry_tip * t * 0.55);

    let sun_dir = normalize(u_grass.horizon_end_sun_dir.yzw);
    let ndl = max(dot(rounded_normal, sun_dir), 0.15);
    let backlit = pow(clamp(dot(view_dir, -sun_dir), 0.0, 1.0), 3.0) * (1.0 - trample_bend * 0.5) * t;
    let lit_albedo = albedo * (0.45 + 0.55 * ndl) + vec3<f32>(0.25, 0.38, 0.10) * backlit;

    let dist = length(cam_pos - p0);
    let blend_start = u_grass.horizon_color_blend_dist.w;
    let blend_end = max(u_grass.horizon_end_sun_dir.x, blend_start + 1.0);
    let h_factor = smoothstep(blend_start, blend_end, dist);
    let final_albedo = mix(lit_albedo, u_grass.horizon_color_blend_dist.xyz, h_factor);

    let motion_mag = length(p2 - prev_p2);

    out_preview[idx] = GpuGrassPreviewVertex(
        vec4<f32>(pos, t),
        vec4<f32>(rounded_normal, backlit),
        vec4<f32>(final_albedo, motion_mag),
    );
}
"#;

// ============================================================================
// 3. Deterministic CPU Reference
// ============================================================================

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash_2d(ix: i32, iz: i32, salt: u32) -> f32 {
    let ux = ix as u32;
    let uz = iz as u32;
    let h = hash_u32(
        ux.wrapping_mul(374_761_393)
            .wrapping_add(uz.wrapping_mul(668_265_263))
            .wrapping_add(salt.wrapping_mul(1_442_695_041)),
    );
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn sample_terrain_grid_bilinear_cpu(
    field: &GpuGrassTerrainField,
    wx: f32,
    wz: f32,
    is_roadside: bool,
) -> [f32; 4] {
    let w = field.config.dims_flags[0].max(2);
    let h = field.config.dims_flags[1].max(2);
    let u = ((wx - field.config.origin_size_xz[0]) / field.config.origin_size_xz[2].max(1e-3))
        .clamp(0.0, 1.0);
    let v = ((wz - field.config.origin_size_xz[1]) / field.config.origin_size_xz[3].max(1e-3))
        .clamp(0.0, 1.0);
    let gx = u * (w - 1) as f32;
    let gz = v * (h - 1) as f32;
    let x0 = (gx.floor() as u32).min(w - 1);
    let z0 = (gz.floor() as u32).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = gx - x0 as f32;
    let tz = gz - z0 as f32;

    let grid = if is_roadside {
        &field.roadside
    } else {
        &field.height_splat
    };
    let c00 = grid[(z0 * w + x0) as usize];
    let c10 = grid[(z0 * w + x1) as usize];
    let c01 = grid[(z1 * w + x0) as usize];
    let c11 = grid[(z1 * w + x1) as usize];
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let a = c00[i] + (c10[i] - c00[i]) * tx;
        let b = c01[i] + (c11[i] - c01[i]) * tx;
        out[i] = a + (b - a) * tz;
    }
    out
}

fn terrain_height(field: &GpuGrassTerrainField, wx: f32, wz: f32, amp: f32) -> f32 {
    sample_terrain_grid_bilinear_cpu(field, wx, wz, false)[0] * amp
}

fn terrain_normal(field: &GpuGrassTerrainField, wx: f32, wz: f32, amp: f32) -> Vec3 {
    let eps = 0.25;
    let hx0 = terrain_height(field, wx - eps, wz, amp);
    let hx1 = terrain_height(field, wx + eps, wz, amp);
    let hz0 = terrain_height(field, wx, wz - eps, amp);
    let hz1 = terrain_height(field, wx, wz + eps, amp);
    Vec3::new(hx0 - hx1, 2.0 * eps, hz0 - hz1).normalize()
}

fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
    for p in planes {
        let n = Vec3::new(p[0], p[1], p[2]);
        if n.dot(center) + p[3] < -radius {
            return false;
        }
    }
    true
}

fn eval_wind_offset_cpu(
    wx: f32,
    wz: f32,
    t: f32,
    wind_dir: Vec2,
    params: [f32; 4],
    phase: f32,
    height: f32,
) -> Vec3 {
    let speed = params[0];
    let gust_strength = params[1];
    let gust_freq = params[2];
    let curl_scale = params[3];

    let proj = wx * wind_dir.x + wz * wind_dir.y;
    let gust_wave = (proj * 0.22 - t * speed * gust_freq + phase * 1.7).sin();
    let flutter =
        (t * (2.6 + speed * 0.8) + wx * 0.71 + wz * 0.63 + phase * std::f32::consts::TAU).sin();
    let cross_dir = Vec2::new(-wind_dir.y, wind_dir.x);
    let sway = (0.35 + 0.65 * (0.5 + 0.5 * gust_wave)) * gust_strength + 0.16 * flutter;
    let curl = (proj * 0.15 + t * 1.3 + phase * std::f32::consts::PI).sin() * curl_scale;

    let horiz = (wind_dir * sway + cross_dir * curl) * height;
    let droop = -0.18 * horiz.length_squared() / height.max(0.1);
    Vec3::new(horiz.x, droop, horiz.y)
}

fn eval_trample_cpu(
    base_pos: Vec3,
    interactors: &[GpuGrassInteractor],
    vel_scale: f32,
) -> (Vec2, f32) {
    let mut total_push = Vec2::ZERO;
    let mut max_bend = 0.0_f32;
    for item in interactors.iter().take(MAX_GRASS_INTERACTORS) {
        let radius = item.pos_radius[3].max(0.001);
        let center = Vec3::new(item.pos_radius[0], item.pos_radius[1], item.pos_radius[2]);
        let delta = base_pos - center;
        let dist_sq = delta.length_squared();
        if dist_sq < radius * radius {
            let dist = dist_sq.sqrt();
            let falloff = 1.0 - (dist / radius);
            let strength = item.vel_strength[3].clamp(0.0, 2.0);
            let bend = (falloff * falloff * strength).clamp(0.0, 1.0);
            let raw_dir = Vec2::new(
                delta.x + item.vel_strength[0] * vel_scale,
                delta.z + item.vel_strength[2] * vel_scale,
            );
            let dir2 = raw_dir.normalize_or(Vec2::X);
            total_push += dir2 * bend;
            max_bend = max_bend.max(bend);
        }
    }
    (total_push, max_bend)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Result of [`generate_and_cull_grass_cpu`].
#[derive(Clone, Debug)]
pub struct GrassCpuResult {
    /// Emitted procedural blades.
    pub blades: Vec<GpuGrassInstance>,
    /// Indirect draw arguments matching GPU output.
    pub indirect: GpuGrassIndirectArgs,
    /// Diagnostic counters matching GPU output.
    pub stats: GpuGrassStats,
}

/// Deterministic CPU reference mirroring `cs_grass_generate_and_cull` with default fallback terrain.
#[must_use]
pub fn generate_and_cull_grass_cpu(
    uniforms: &GpuGrassUniforms,
    interactors: &[GpuGrassInteractor],
) -> GrassCpuResult {
    let fallback = GpuGrassTerrainField::default_fallback();
    generate_and_cull_grass_with_terrain_cpu(uniforms, interactors, &fallback)
}

/// Deterministic CPU reference mirroring `cs_grass_generate_and_cull` using explicit `TerrainHeightSplat`
/// and `RoadsideField` sampling.
#[must_use]
pub fn generate_and_cull_grass_with_terrain_cpu(
    uniforms: &GpuGrassUniforms,
    interactors: &[GpuGrassInteractor],
    terrain: &GpuGrassTerrainField,
) -> GrassCpuResult {
    let grid_dim = uniforms.counts_flags[0];
    let interactor_count = (uniforms.counts_flags[1] as usize)
        .min(interactors.len())
        .min(MAX_GRASS_INTERACTORS);
    let active_interactors = &interactors[..interactor_count];
    let max_out_blades = uniforms.counts_flags[2] as usize;
    let flags = uniforms.counts_flags[3];

    let cell_size = uniforms.grid_origin_cell_size[2].max(0.05);
    let origin_x = uniforms.grid_origin_cell_size[0];
    let origin_z = uniforms.grid_origin_cell_size[1];
    let terrain_amp = uniforms.grid_origin_cell_size[3];

    let cam_pos = Vec3::new(
        uniforms.camera_pos_radius[0],
        uniforms.camera_pos_radius[1],
        uniforms.camera_pos_radius[2],
    );
    let max_radius = uniforms.camera_pos_radius[3];

    let mut blades = Vec::new();
    let mut stats = GpuGrassStats::default();

    let base_ix = (origin_x / cell_size).round() as i32;
    let base_iz = (origin_z / cell_size).round() as i32;

    for gz in 0..grid_dim {
        for gx in 0..grid_dim {
            stats.cells_tested += 1;
            let cell_ix = base_ix + gx as i32;
            let cell_iz = base_iz + gz as i32;

            let jx = hash_2d(cell_ix, cell_iz, 1);
            let jz = hash_2d(cell_ix, cell_iz, 2);
            let h_size = hash_2d(cell_ix, cell_iz, 3);
            let h_yaw = hash_2d(cell_ix, cell_iz, 4);
            let h_kind = hash_2d(cell_ix, cell_iz, 5);
            let h_dry = hash_2d(cell_ix, cell_iz, 6);

            let wx = (cell_ix as f32 + jx) * cell_size;
            let wz = (cell_iz as f32 + jz) * cell_size;
            let splat = sample_terrain_grid_bilinear_cpu(terrain, wx, wz, false);
            let roadside = sample_terrain_grid_bilinear_cpu(terrain, wx, wz, true);
            if (roadside[0] < 0.0 && roadside[3] < 0.25) || splat[1] < 0.05 {
                stats.culled_frustum_dist += 1;
                continue;
            }
            let wy = splat[0] * terrain_amp;
            let p0 = Vec3::new(wx, wy, wz);

            let t_norm = terrain_normal(terrain, wx, wz, terrain_amp);
            if t_norm.y < 0.45 {
                stats.culled_frustum_dist += 1;
                continue;
            }

            let to_cam = cam_pos - p0;
            let dist_sq = to_cam.length_squared();
            if dist_sq > max_radius * max_radius {
                stats.culled_frustum_dist += 1;
                continue;
            }

            let mut kind_u = 0_u32;
            let mut height = 0.65 + 0.55 * h_size;
            let mut width = 0.045 + 0.025 * h_size;
            if h_kind > 0.90 {
                kind_u = 2;
                height = 0.80 + 0.45 * h_size;
                width = 0.055;
            } else if h_kind > 0.76 {
                kind_u = 1;
                height = 0.30 + 0.22 * h_size;
                width = 0.080;
            }

            let cull_center = p0 + Vec3::new(0.0, height * 0.5, 0.0);
            if (flags & GRASS_FLAG_FRUSTUM_CULL) != 0
                && !sphere_in_frustum(&uniforms.frustum_planes, cull_center, height * 0.75 + 0.25)
            {
                stats.culled_frustum_dist += 1;
                continue;
            }

            let yaw = h_yaw * std::f32::consts::TAU;
            let facing = Vec3::new(yaw.cos(), 0.0, yaw.sin());
            if (flags & GRASS_FLAG_ORIENTATION_CULL) != 0 && dist_sq > 25.0 {
                let view_dir = to_cam.normalize();
                if facing.dot(view_dir).abs() < 0.06 && h_dry > 0.65 {
                    stats.culled_frustum_dist += 1;
                    continue;
                }
            }

            let lean_dir = Vec3::new(-yaw.sin(), 0.0, yaw.cos());
            let natural_lean = (0.14 + 0.16 * h_size) * height;
            let base_p1 =
                p0 + Vec3::new(0.0, height * 0.55, 0.0) + lean_dir * (natural_lean * 0.35);
            let base_p2 = p0 + Vec3::new(0.0, height, 0.0) + lean_dir * natural_lean;

            let (wind_curr, wind_prev) = if (flags & GRASS_FLAG_ENABLE_WIND) != 0 {
                let t_now = uniforms.wind_time_gust_dir[0];
                let dt = uniforms.wind_time_gust_dir[1].max(0.0);
                let wind_dir = Vec2::new(
                    uniforms.wind_time_gust_dir[2],
                    uniforms.wind_time_gust_dir[3],
                );
                (
                    eval_wind_offset_cpu(
                        wx,
                        wz,
                        t_now,
                        wind_dir,
                        uniforms.wind_params,
                        h_yaw,
                        height,
                    ),
                    eval_wind_offset_cpu(
                        wx,
                        wz,
                        t_now - dt,
                        wind_dir,
                        uniforms.wind_params,
                        h_yaw,
                        height,
                    ),
                )
            } else {
                (Vec3::ZERO, Vec3::ZERO)
            };

            let mut trample_bend = 0.0_f32;
            let mut trample_offset = Vec3::ZERO;
            if (flags & GRASS_FLAG_ENABLE_TRAMPLE) != 0 && !active_interactors.is_empty() {
                let (push, bend) = eval_trample_cpu(p0, active_interactors, 0.12);
                trample_bend = bend;
                if trample_bend > 0.01 {
                    trample_offset = Vec3::new(
                        push.x * height * 0.72,
                        -trample_bend * height * 0.78,
                        push.y * height * 0.72,
                    );
                    stats.trampled_blades += 1;
                }
            }

            let p1 = base_p1 + wind_curr * 0.45 + trample_offset * 0.42;
            let p2 = base_p2 + wind_curr + trample_offset;
            let prev_p2 = base_p2 + wind_prev + trample_offset;

            let clump_u = (hash_2d(cell_ix / 4, cell_iz / 4, 7).clamp(0.0, 1.0) * 255.0) as u32;
            let dry_u = (h_dry.clamp(0.0, 1.0) * 255.0) as u32;
            let seed_u = (h_size.clamp(0.0, 1.0) * 16_383.0) as u32;
            let packed_meta = (kind_u & 0x3)
                | ((clump_u & 0xFF) << 2)
                | ((dry_u & 0xFF) << 10)
                | ((seed_u & 0x3FFF) << 18);

            stats.blades_emitted += 1;
            if blades.len() < max_out_blades {
                blades.push(GpuGrassInstance {
                    p0_base_height: [p0.x, p0.y, p0.z, height],
                    p1_mid_width: [p1.x, p1.y, p1.z, width],
                    p2_tip_bend: [p2.x, p2.y, p2.z, trample_bend],
                    prev_p2_color_kind: [
                        prev_p2.x,
                        prev_p2.y,
                        prev_p2.z,
                        f32::from_bits(packed_meta),
                    ],
                });
            }
        }
    }

    let indirect = GpuGrassIndirectArgs {
        vertex_count: DEFAULT_GRASS_VERTEX_COUNT,
        instance_count: stats.blades_emitted,
        first_vertex: 0,
        first_instance: 0,
    };

    GrassCpuResult {
        blades,
        indirect,
        stats,
    }
}

/// Deterministic CPU reference mirroring `cs_grass_shade_preview`.
#[must_use]
pub fn shade_grass_preview_cpu(
    uniforms: &GpuGrassUniforms,
    blades: &[GpuGrassInstance],
) -> Vec<GpuGrassPreviewVertex> {
    let cam_pos = Vec3::new(
        uniforms.camera_pos_radius[0],
        uniforms.camera_pos_radius[1],
        uniforms.camera_pos_radius[2],
    );
    let sun_dir = Vec3::new(
        uniforms.horizon_end_sun_dir[1],
        uniforms.horizon_end_sun_dir[2],
        uniforms.horizon_end_sun_dir[3],
    )
    .normalize();
    let horizon_col = Vec3::new(
        uniforms.horizon_color_blend_dist[0],
        uniforms.horizon_color_blend_dist[1],
        uniforms.horizon_color_blend_dist[2],
    );
    let blend_start = uniforms.horizon_color_blend_dist[3];
    let blend_end = uniforms.horizon_end_sun_dir[0].max(blend_start + 1.0);

    blades
        .iter()
        .map(|blade| {
            let p0 = Vec3::new(
                blade.p0_base_height[0],
                blade.p0_base_height[1],
                blade.p0_base_height[2],
            );
            let p1 = Vec3::new(
                blade.p1_mid_width[0],
                blade.p1_mid_width[1],
                blade.p1_mid_width[2],
            );
            let p2 = Vec3::new(
                blade.p2_tip_bend[0],
                blade.p2_tip_bend[1],
                blade.p2_tip_bend[2],
            );
            let trample_bend = blade.p2_tip_bend[3];
            let prev_p2 = Vec3::new(
                blade.prev_p2_color_kind[0],
                blade.prev_p2_color_kind[1],
                blade.prev_p2_color_kind[2],
            );
            let (kind, clump, dry_tip, _) = blade.unpack_meta();

            let t = 0.75_f32;
            let omt = 1.0 - t;
            let pos = (omt * omt) * p0 + (2.0 * omt * t) * p1 + (t * t) * p2;
            let tangent = (2.0 * omt * (p1 - p0) + 2.0 * t * (p2 - p1) + Vec3::new(0.0, 1e-4, 0.0))
                .normalize();
            let view_dir = (cam_pos - pos).normalize();
            let side = (tangent.cross(view_dir) + Vec3::new(1e-4, 0.0, 0.0)).normalize();
            let face_norm = side.cross(tangent).normalize();
            let rounded_normal = face_norm.lerp(side, 0.25).normalize();

            let (base_col, tip_col) = match kind {
                GrassKind::Blade => (Vec3::new(0.14, 0.34, 0.08), Vec3::new(0.30, 0.56, 0.14)),
                GrassKind::Clover => (Vec3::new(0.11, 0.30, 0.10), Vec3::new(0.22, 0.48, 0.18)),
                GrassKind::Wildflower => (Vec3::new(0.16, 0.34, 0.10), Vec3::new(0.78, 0.66, 0.24)),
            };
            let dry_col = Vec3::new(0.54, 0.48, 0.22);
            let clump_tint = 0.85 + 0.30 * clump;
            let mut albedo = base_col.lerp(tip_col, t) * clump_tint;
            albedo = albedo.lerp(dry_col, dry_tip * t * 0.55);

            let ndl = rounded_normal.dot(sun_dir).max(0.15);
            let backlit =
                view_dir.dot(-sun_dir).clamp(0.0, 1.0).powi(3) * (1.0 - trample_bend * 0.5) * t;
            let lit_albedo = albedo * (0.45 + 0.55 * ndl) + Vec3::new(0.25, 0.38, 0.10) * backlit;

            let dist = (cam_pos - p0).length();
            let h_factor = smoothstep(blend_start, blend_end, dist);
            let final_albedo = lit_albedo.lerp(horizon_col, h_factor);
            let motion_mag = (p2 - prev_p2).length();

            GpuGrassPreviewVertex {
                pos_u: [pos.x, pos.y, pos.z, t],
                normal_translucency: [
                    rounded_normal.x,
                    rounded_normal.y,
                    rounded_normal.z,
                    backlit,
                ],
                albedo_motion: [final_albedo.x, final_albedo.y, final_albedo.z, motion_mag],
            }
        })
        .collect()
}

// ============================================================================
// 4. Hardware `wgpu 30` Compute Grass Runner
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
        RenderHardwareError::Execution("GPU grass readback channel closed".into())
    })??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU grass map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// GPU readback snapshot returned by [`HardwareGpuGrassSystem::dispatch_and_readback`].
#[derive(Clone, Debug)]
pub struct GrassGpuReadback {
    /// Emitted procedural blades from `out_blades`.
    pub blades: Vec<GpuGrassInstance>,
    /// Indirect draw arguments (`vertex_count`, `instance_count`, ...).
    pub indirect: GpuGrassIndirectArgs,
    /// Diagnostic counters (`cells_tested`, `culled_frustum_dist`, `trampled_blades`, `blades_emitted`).
    pub stats: GpuGrassStats,
    /// Shaded Bézier preview vertices (populated when `run_shade_preview == true`).
    pub preview: Vec<GpuGrassPreviewVertex>,
}

/// Reusable hardware `wgpu 30` zero-storage compute grass system.
#[derive(Debug)]
pub struct HardwareGpuGrassSystem {
    generate_pipeline: wgpu::ComputePipeline,
    trample_pipeline: wgpu::ComputePipeline,
    shade_preview_pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    interactor_buffer: wgpu::Buffer,
    out_blades_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    stats_buffer: wgpu::Buffer,
    preview_buffer: wgpu::Buffer,
    terrain_splat_buffer: wgpu::Buffer,
    roadside_buffer: wgpu::Buffer,
    terrain_uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    max_blades: u32,
}

impl HardwareGpuGrassSystem {
    /// Compile all 3 grass compute pipelines and allocate GPU buffers up to `max_blades`.
    pub fn new(device: &wgpu::Device, max_blades: u32) -> Result<Self, RenderHardwareError> {
        let fallback = GpuGrassTerrainField::default_fallback();
        Self::new_with_terrain(device, max_blades, &fallback)
    }

    /// Compile all 3 grass compute pipelines with an explicit `TerrainHeightSplat` + `RoadsideField`.
    pub fn new_with_terrain(
        device: &wgpu::Device,
        max_blades: u32,
        terrain: &GpuGrassTerrainField,
    ) -> Result<Self, RenderHardwareError> {
        let max_blades = max_blades.max(1);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_grass_compute_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_GRASS_COMPUTE_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_grass_compute_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, true),
                bgl_storage(7, true),
                bgl_uniform(8),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_grass_compute_layout"),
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

        let generate_pipeline = make_pipeline("cs_grass_generate_and_cull");
        let trample_pipeline = make_pipeline("cs_grass_trample");
        let shade_preview_pipeline = make_pipeline("cs_grass_shade_preview");

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_grass_uniforms"),
            size: std::mem::size_of::<GpuGrassUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let interactor_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_grass_interactors"),
            size: (MAX_GRASS_INTERACTORS * std::mem::size_of::<GpuGrassInteractor>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let out_blades_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_grass_out_blades"),
            size: (max_blades as usize * std::mem::size_of::<GpuGrassInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_grass_indirect"),
            contents: bytemuck::bytes_of(&GpuGrassIndirectArgs::default()),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let stats_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_grass_stats"),
            contents: bytemuck::bytes_of(&GpuGrassStats::default()),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let preview_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_grass_preview"),
            size: (max_blades as usize * std::mem::size_of::<GpuGrassPreviewVertex>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let terrain_splat_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_grass_terrain_height_splat"),
            contents: bytemuck::cast_slice(&terrain.height_splat),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let roadside_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_grass_roadside_field"),
            contents: bytemuck::cast_slice(&terrain.roadside),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let terrain_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_grass_terrain_config"),
            contents: bytemuck::bytes_of(&terrain.config),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_grass_compute_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: interactor_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_blades_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: stats_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: preview_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: terrain_splat_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: roadside_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: terrain_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            generate_pipeline,
            trample_pipeline,
            shade_preview_pipeline,
            uniform_buffer,
            interactor_buffer,
            out_blades_buffer,
            indirect_buffer,
            stats_buffer,
            preview_buffer,
            terrain_splat_buffer,
            roadside_buffer,
            terrain_uniform_buffer,
            bind_group,
            max_blades,
        })
    }

    /// Reference to the indirect draw buffer for `render_pass.draw_indirect`.
    #[must_use]
    pub const fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// Reference to the compacted blade instance storage buffer.
    #[must_use]
    pub const fn out_blades_buffer(&self) -> &wgpu::Buffer {
        &self.out_blades_buffer
    }

    /// Reference to the sampled `TerrainHeightSplat` storage buffer.
    #[must_use]
    pub const fn terrain_splat_buffer(&self) -> &wgpu::Buffer {
        &self.terrain_splat_buffer
    }

    /// Reference to the sampled `RoadsideField` storage buffer.
    #[must_use]
    pub const fn roadside_buffer(&self) -> &wgpu::Buffer {
        &self.roadside_buffer
    }

    /// Reference to the terrain sampling configuration uniform buffer.
    #[must_use]
    pub const fn terrain_uniform_buffer(&self) -> &wgpu::Buffer {
        &self.terrain_uniform_buffer
    }

    /// Upload uniforms/interactors, dispatch `cs_grass_generate_and_cull` (plus optional
    /// standalone `cs_grass_trample` and `cs_grass_shade_preview`), and read back results.
    pub fn dispatch_and_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuGrassUniforms,
        interactors: &[GpuGrassInteractor],
        run_standalone_trample: bool,
        run_shade_preview: bool,
    ) -> Result<GrassGpuReadback, RenderHardwareError> {
        let mut effective_uniforms = *uniforms;
        effective_uniforms.counts_flags[2] =
            effective_uniforms.counts_flags[2].min(self.max_blades);
        effective_uniforms.counts_flags[1] = (interactors.len().min(MAX_GRASS_INTERACTORS)) as u32;

        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&effective_uniforms),
        );
        if !interactors.is_empty() {
            let count = interactors.len().min(MAX_GRASS_INTERACTORS);
            queue.write_buffer(
                &self.interactor_buffer,
                0,
                bytemuck::cast_slice(&interactors[..count]),
            );
        }
        queue.write_buffer(
            &self.indirect_buffer,
            0,
            bytemuck::bytes_of(&GpuGrassIndirectArgs::default()),
        );
        queue.write_buffer(
            &self.stats_buffer,
            0,
            bytemuck::bytes_of(&GpuGrassStats::default()),
        );

        let grid_dim = effective_uniforms.counts_flags[0];
        let wg_xy = grid_dim.div_ceil(GRASS_GENERATE_WORKGROUP_DIM).max(1);
        let linear_wg = self.max_blades.div_ceil(GRASS_LINEAR_WORKGROUP_SIZE).max(1);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_grass_compute_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_grass_generate_and_cull_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.generate_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg_xy, wg_xy, 1);

            if run_standalone_trample {
                pass.set_pipeline(&self.trample_pipeline);
                pass.dispatch_workgroups(linear_wg, 1, 1);
            }

            if run_shade_preview {
                pass.set_pipeline(&self.shade_preview_pipeline);
                pass.dispatch_workgroups(linear_wg, 1, 1);
            }
        }

        let indirect_size = std::mem::size_of::<GpuGrassIndirectArgs>() as u64;
        let stats_size = std::mem::size_of::<GpuGrassStats>() as u64;
        let blades_bytes =
            (self.max_blades as usize * std::mem::size_of::<GpuGrassInstance>()) as u64;
        let preview_bytes =
            (self.max_blades as usize * std::mem::size_of::<GpuGrassPreviewVertex>()) as u64;

        let make_staging = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let indirect_staging = make_staging("gpu_grass_indirect_staging", indirect_size);
        let stats_staging = make_staging("gpu_grass_stats_staging", stats_size);
        let blades_staging = make_staging("gpu_grass_blades_staging", blades_bytes);
        let preview_staging = make_staging("gpu_grass_preview_staging", preview_bytes);

        encoder.copy_buffer_to_buffer(
            &self.indirect_buffer,
            0,
            &indirect_staging,
            0,
            indirect_size,
        );
        encoder.copy_buffer_to_buffer(&self.stats_buffer, 0, &stats_staging, 0, stats_size);
        encoder.copy_buffer_to_buffer(&self.out_blades_buffer, 0, &blades_staging, 0, blades_bytes);
        if run_shade_preview {
            encoder.copy_buffer_to_buffer(
                &self.preview_buffer,
                0,
                &preview_staging,
                0,
                preview_bytes,
            );
        }

        queue.submit(std::iter::once(encoder.finish()));

        let indirect_raw = read_mapped_bytes(device, &indirect_staging, indirect_size as usize)?;
        let indirect: GpuGrassIndirectArgs = *bytemuck::from_bytes(&indirect_raw);

        let stats_raw = read_mapped_bytes(device, &stats_staging, stats_size as usize)?;
        let stats: GpuGrassStats = *bytemuck::from_bytes(&stats_raw);

        let emitted = (indirect.instance_count.min(self.max_blades)) as usize;
        let blades_read_len = emitted * std::mem::size_of::<GpuGrassInstance>();
        let blades_raw = read_mapped_bytes(device, &blades_staging, blades_read_len)?;
        let blades: Vec<GpuGrassInstance> = if blades_read_len == 0 {
            Vec::new()
        } else {
            bytemuck::cast_slice(&blades_raw).to_vec()
        };

        let preview = if run_shade_preview && emitted > 0 {
            let prev_len = emitted * std::mem::size_of::<GpuGrassPreviewVertex>();
            let prev_raw = read_mapped_bytes(device, &preview_staging, prev_len)?;
            bytemuck::cast_slice(&prev_raw).to_vec()
        } else {
            Vec::new()
        };

        Ok(GrassGpuReadback {
            blades,
            indirect,
            stats,
            preview,
        })
    }
}

/// Key a blade by quantized `(p0.x, p0.z)` for order-independent atomic compaction comparison.
#[must_use]
pub fn quantize_blade_key(blade: &GpuGrassInstance) -> (i64, i64) {
    (
        (blade.p0_base_height[0] * 1000.0).round() as i64,
        (blade.p0_base_height[2] * 1000.0).round() as i64,
    )
}

/// Index blades by quantized `(p0.x, p0.z)` for deterministic CPU vs GPU verification.
#[must_use]
pub fn index_blades_by_base(blades: &[GpuGrassInstance]) -> HashMap<(i64, i64), GpuGrassInstance> {
    blades.iter().map(|b| (quantize_blade_key(b), *b)).collect()
}

// ============================================================================
// 5. Unit & Live Metal Hardware Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;
    use crate::wgpu_backend::WgpuRenderDevice;

    #[test]
    fn gpu_grass_abi_struct_sizes_match_wgsl() {
        assert_eq!(std::mem::size_of::<GpuGrassInteractor>(), 32);
        assert_eq!(std::mem::size_of::<GpuGrassInstance>(), 64);
        assert_eq!(std::mem::size_of::<GpuGrassUniforms>(), 208);
        assert_eq!(std::mem::size_of::<GpuGrassIndirectArgs>(), 16);
        assert_eq!(std::mem::size_of::<GpuGrassStats>(), 16);
        assert_eq!(std::mem::size_of::<GpuGrassPreviewVertex>(), 48);
    }

    #[test]
    fn gpu_grass_compute_wgsl_validates_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available for GPU grass WGSL validation"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _sys = HardwareGpuGrassSystem::new(device, 4096)
            .expect("HardwareGpuGrassSystem should compile all 3 pipelines");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "GPU_GRASS_COMPUTE_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_grass_generate_and_cull_matches_cpu_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute GPU grass generate/cull parity test"
            );
            return;
        };

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 0.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 350.0;
        cam.look_at(Vec3::new(0.0, 0.0, -40.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let grid_dim = 64_u32;
        let max_blades = grid_dim * grid_dim;
        let uniforms = GpuGrassUniforms::from_frustum(
            &frustum,
            cam.position,
            90.0,
            1.25,
            grid_dim,
            max_blades,
            0,
            1.25,
            1.0 / 60.0,
            Vec2::new(0.8, 0.6),
        );

        let cpu = generate_and_cull_grass_cpu(&uniforms, &[]);
        assert!(cpu.stats.blades_emitted > 0);
        assert!(cpu.stats.culled_frustum_dist > 0);

        let sys = HardwareGpuGrassSystem::new(device, max_blades).expect("init grass system");
        let gpu = sys
            .dispatch_and_readback(device, queue, &uniforms, &[], false, false)
            .expect("dispatch grass compute");

        assert_eq!(gpu.stats.cells_tested, cpu.stats.cells_tested);
        assert_eq!(gpu.stats.culled_frustum_dist, cpu.stats.culled_frustum_dist);
        assert_eq!(gpu.stats.blades_emitted, cpu.stats.blades_emitted);
        assert_eq!(gpu.indirect.instance_count, cpu.indirect.instance_count);
        assert_eq!(gpu.blades.len(), cpu.blades.len());

        let gpu_map = index_blades_by_base(&gpu.blades);
        for cpu_blade in &cpu.blades {
            let key = quantize_blade_key(cpu_blade);
            let gpu_blade = gpu_map
                .get(&key)
                .unwrap_or_else(|| panic!("missing GPU blade at key {key:?}"));
            for i in 0..3 {
                assert!((gpu_blade.p0_base_height[i] - cpu_blade.p0_base_height[i]).abs() < 1e-3);
                assert!((gpu_blade.p2_tip_bend[i] - cpu_blade.p2_tip_bend[i]).abs() < 1e-3);
                assert!(
                    (gpu_blade.prev_p2_color_kind[i] - cpu_blade.prev_p2_color_kind[i]).abs()
                        < 1e-3
                );
            }
            assert_eq!(
                gpu_blade.prev_p2_color_kind[3].to_bits(),
                cpu_blade.prev_p2_color_kind[3].to_bits()
            );
        }
    }

    #[test]
    fn live_metal_512_interactor_trample_matches_cpu() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute 512-interactor trample test"
            );
            return;
        };

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 6.0, 12.0), 70.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 300.0;
        cam.look_at(Vec3::new(0.0, 0.0, -25.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        // Populate all 512 interactor slots: slot 0 is a strong trample zone at (0, 0, -5),
        // while slots 1..512 sit far away so distant blades in the same frustum remain upright.
        let mut interactors = Vec::with_capacity(MAX_GRASS_INTERACTORS);
        interactors.push(GpuGrassInteractor::new(
            [0.0, 0.0, -5.0],
            6.0,
            [2.0, 0.0, -4.0],
            1.5,
        ));
        for i in 1..MAX_GRASS_INTERACTORS {
            let angle = (i as f32) * 0.13;
            interactors.push(GpuGrassInteractor::new(
                [500.0 + angle.cos() * 20.0, 0.0, 500.0 + angle.sin() * 20.0],
                2.0,
                [0.5, 0.0, 0.5],
                1.0,
            ));
        }
        assert_eq!(interactors.len(), MAX_GRASS_INTERACTORS);

        let grid_dim = 48_u32;
        let max_blades = grid_dim * grid_dim;
        let mut uniforms = GpuGrassUniforms::from_frustum(
            &frustum,
            cam.position,
            60.0,
            1.0,
            grid_dim,
            max_blades,
            MAX_GRASS_INTERACTORS as u32,
            0.5,
            1.0 / 60.0,
            Vec2::X,
        );
        // Disable wind so trample vertical reduction is isolated cleanly.
        uniforms.counts_flags[3] = GRASS_FLAG_FRUSTUM_CULL | GRASS_FLAG_ENABLE_TRAMPLE;

        let cpu = generate_and_cull_grass_cpu(&uniforms, &interactors);
        assert!(cpu.stats.trampled_blades > 0);

        let sys = HardwareGpuGrassSystem::new(device, max_blades).expect("init grass system");
        let gpu = sys
            .dispatch_and_readback(device, queue, &uniforms, &interactors, false, false)
            .expect("dispatch trample");

        assert_eq!(gpu.stats.trampled_blades, cpu.stats.trampled_blades);
        assert_eq!(gpu.blades.len(), cpu.blades.len());

        let mut near_trampled = 0_u32;
        let mut far_upright = 0_u32;
        for b in &gpu.blades {
            let dx = b.p0_base_height[0];
            let dz = b.p0_base_height[2] + 5.0;
            let dist_to_interactor = (dx * dx + dz * dz).sqrt();
            if dist_to_interactor < 3.0 {
                assert!(
                    b.p2_tip_bend[3] > 0.25,
                    "near blade should have trample_bend > 0.25"
                );
                assert!(
                    b.p2_tip_bend[1] < b.p0_base_height[1] + b.p0_base_height[3] * 0.85,
                    "trampled blade tip Y must be pushed down"
                );
                near_trampled += 1;
            } else if dist_to_interactor > 10.0 {
                assert_eq!(
                    b.p2_tip_bend[3], 0.0,
                    "distant blade must remain untrampled"
                );
                far_upright += 1;
            }
        }
        assert!(near_trampled > 0 && far_upright > 0);
    }

    #[test]
    fn live_metal_motion_vectors_and_horizon_blend() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute motion vector and horizon blend test"
            );
            return;
        };

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 5.0, 120.0), 75.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 0.0, -120.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let grid_dim = 64_u32;
        let max_blades = grid_dim * grid_dim;
        let mut uniforms = GpuGrassUniforms::from_frustum(
            &frustum,
            cam.position,
            240.0,
            8.0,
            grid_dim,
            max_blades,
            0,
            2.5,
            1.0 / 60.0,
            Vec2::new(1.0, 0.35),
        );
        uniforms.counts_flags[3] = GRASS_FLAG_FRUSTUM_CULL | GRASS_FLAG_ENABLE_WIND;

        let cpu = generate_and_cull_grass_cpu(&uniforms, &[]);
        let cpu_preview = shade_grass_preview_cpu(&uniforms, &cpu.blades);

        let sys = HardwareGpuGrassSystem::new(device, max_blades).expect("init grass system");
        let gpu = sys
            .dispatch_and_readback(device, queue, &uniforms, &[], false, true)
            .expect("dispatch wind + shade preview");

        assert_eq!(gpu.preview.len(), cpu_preview.len());
        assert!(!gpu.preview.is_empty());

        let mut nonzero_motion = 0_u32;
        let mut near_count = 0_u32;
        let mut far_horizon_count = 0_u32;
        let horizon_rgb = Vec3::new(
            uniforms.horizon_color_blend_dist[0],
            uniforms.horizon_color_blend_dist[1],
            uniforms.horizon_color_blend_dist[2],
        );

        for (blade, pv) in gpu.blades.iter().zip(gpu.preview.iter()) {
            let mv = blade.tip_motion_vector();
            if mv.length() > 1e-4 {
                nonzero_motion += 1;
            }
            assert!((pv.albedo_motion[3] - mv.length()).abs() < 1e-3);

            let dist = (cam.position
                - Vec3::new(
                    blade.p0_base_height[0],
                    blade.p0_base_height[1],
                    blade.p0_base_height[2],
                ))
            .length();
            let albedo = Vec3::new(
                pv.albedo_motion[0],
                pv.albedo_motion[1],
                pv.albedo_motion[2],
            );
            if dist < 140.0 {
                near_count += 1;
                assert!(
                    (albedo - horizon_rgb).length() > 0.01,
                    "near blades should retain lit grass coloration"
                );
            } else if dist >= 200.0 {
                far_horizon_count += 1;
                assert!(
                    (albedo - horizon_rgb).length() < 1e-3,
                    "blades past 200m must smoothly blend to terrain horizon albedo"
                );
            }
        }

        assert!(
            nonzero_motion > 0,
            "wind-animated blades must emit non-zero motion vectors"
        );
        assert!(near_count > 0 && far_horizon_count > 0);
    }

    #[test]
    fn live_metal_sampled_terrain_height_splat_and_roadside_field_culls_road() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let w = 32u32;
        let h = 32u32;
        let mut hs = Vec::with_capacity((w * h) as usize);
        let mut rs = Vec::with_capacity((w * h) as usize);
        for gz in 0..h {
            for gx in 0..w {
                let wx = -32.0 + (gx as f32 / (w - 1) as f32) * 64.0;
                let wz = -32.0 + (gz as f32 / (h - 1) as f32) * 64.0;
                // Sloped plateau at +2.5m
                hs.push([2.5 + 0.01 * wz, 1.0, 0.7, 0.0]);
                // Road corridor along x in [-4, 4]: signed_dist < 0, zone_blend = 0.0
                if wx.abs() < 4.0 {
                    rs.push([-1.5, 0.0, 0.1, 0.0]);
                } else {
                    rs.push([12.0, 0.0, 0.7, 1.0]);
                }
            }
        }
        let field = GpuGrassTerrainField::new([-32.0, -32.0], [64.0, 64.0], w, h, hs, rs);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 6.0, 14.0), 70.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 200.0;
        cam.look_at(Vec3::new(0.0, 2.0, -10.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let grid_dim = 32u32;
        let max_blades = grid_dim * grid_dim;
        let mut uniforms = GpuGrassUniforms::from_frustum(
            &frustum,
            cam.position,
            50.0,
            1.0,
            grid_dim,
            max_blades,
            0,
            0.0,
            1.0 / 60.0,
            Vec2::X,
        );
        uniforms.grid_origin_cell_size[3] = 1.0;

        let cpu = generate_and_cull_grass_with_terrain_cpu(&uniforms, &[], &field);
        let sys = HardwareGpuGrassSystem::new_with_terrain(device, max_blades, &field)
            .expect("init grass with custom terrain");
        let gpu = sys
            .dispatch_and_readback(device, queue, &uniforms, &[], false, false)
            .expect("dispatch grass with custom terrain");

        assert_eq!(gpu.stats.blades_emitted, cpu.stats.blades_emitted);
        assert!(gpu.stats.blades_emitted > 0);
        // Verify all emitted blades sit near terrain height ~2.5m and NONE lie inside the road corridor |x| < 3.0
        for b in &gpu.blades {
            assert!(
                (b.p0_base_height[1] - 2.5).abs() < 0.5,
                "blade height {} should match sampled TerrainHeightSplat ~2.5",
                b.p0_base_height[1]
            );
            assert!(
                b.p0_base_height[0].abs() >= 3.0,
                "road corridor blade at x={} should have been culled by RoadsideField",
                b.p0_base_height[0]
            );
        }
    }
}
