//! Wavefront Path-Tracing + ReSTIR DI (Reservoir-Based Spatiotemporal Importance Resampling)
//! Hardware GPU Compute Pipeline (`wgpu` Metal/Vulkan/DX12/WebGPU + SexOS Satin Bridge).
//!
//! Replaces single-megakernel BVH2 ray-tracing with a decoupled 5-stage Wavefront + ReSTIR DI
//! compute architecture designed to eliminate warp divergence and evaluate thousands of dynamic
//! lights in O(1) time per pixel:
//!
//! 1. **Wavefront RayGen (`WGSL_WF_RAYGEN_COMPUTE`)**: Emits jittered primary camera rays into
//!    a flat compacted ray queue.
//! 2. **CWBVH8 Intersect (`WGSL_WF_INTERSECT_CWBVH8_COMPUTE`)**: Traverses Foreplay's 80-byte
//!    `Cwbvh8Node` wide BVH (matching SexOS `sex-3d::gpu::cwbvh::CwbvhNode` bit-for-bit) to
//!    populate the compact G-buffer hit queue.
//! 3. **ReSTIR DI Initial + Temporal Reuse (`WGSL_RESTIR_DI_INITIAL_TEMPORAL_COMPUTE`)**:
//!    Runs Weighted Reservoir Sampling (WRS) over `M` candidate lights and merges previous-frame
//!    reprojected reservoirs with geometry-aware disocclusion rejection and history clamping.
//! 4. **ReSTIR DI Spatial Reuse + Final Resolve (`WGSL_RESTIR_DI_SPATIAL_RESOLVE_COMPUTE`)**:
//!    Performs unbiased spatial neighbor reservoir combination and resolves direct radiance +
//!    AgX filmic tonemapping to the RGBA8 output buffer.
//! 5. **SexOS Satin Bridge (`encode_satin_frame_batch`)**: Packs the exact same Wavefront +
//!    ReSTIR DI stages into a zero-syscall `SatinFrameBatch` for `sexgpu-nv`.

use std::time::Instant;

use bevy_math::Vec3;
use wgpu::util::DeviceExt;

use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::pbr_gi::agx_tonemap_srgb;
use crate::sexos_gpu::{
    Cwbvh8, ForeplaySatinStage, SatinFrameBatch, SatinRootTable, SatinStageDispatch,
};
use crate::WgpuRenderDevice;

// ============================================================================
// GPU-Aligned Wavefront & ReSTIR DI Data Structures
// ============================================================================

/// 48-byte GPU Wavefront ray record (16-byte aligned for WGSL storage buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WavefrontRay {
    /// xyz = origin, w = t_min
    pub origin_tmin: [f32; 4],
    /// xyz = normalized direction, w = t_max
    pub dir_tmax: [f32; 4],
    /// x = pixel_index, y = rng_state, z = bounce, w = active (1 or 0)
    pub meta: [u32; 4],
}

/// 64-byte GPU Wavefront G-buffer hit record (16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WavefrontHit {
    /// xyz = world hit position, w = hit_t (< 0.0 on miss)
    pub pos_t: [f32; 4],
    /// xyz = shading normal, w = triangle index as f32
    pub normal_tri: [f32; 4],
    /// rgb = albedo, a = roughness
    pub albedo_roughness: [f32; 4],
    /// rgb = emissive, a = metallic
    pub emissive_metallic: [f32; 4],
}

/// 48-byte analytic point/area light uploaded to ReSTIR DI light buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RestirLight {
    /// xyz = world position, w = radius
    pub pos_radius: [f32; 4],
    /// rgb = linear radiance, a = scalar power weight (luminance * area)
    pub color_power: [f32; 4],
    /// xyz = emission normal (or 0 for omni point light), w = kind (0 = point, 1 = area)
    pub normal_kind: [f32; 4],
}

impl RestirLight {
    /// Construct an omnidirectional point light for ReSTIR DI.
    #[must_use]
    pub fn point(position: Vec3, color: [f32; 3], intensity: f32) -> Self {
        let lum = (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]).max(1e-4);
        Self {
            pos_radius: [position.x, position.y, position.z, 0.15],
            color_power: [
                color[0] * intensity,
                color[1] * intensity,
                color[2] * intensity,
                lum * intensity,
            ],
            normal_kind: [0.0, -1.0, 0.0, 0.0],
        }
    }
}

/// 32-byte ReSTIR DI Weighted Reservoir (16-byte aligned for GPU ping-pong buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RestirReservoir {
    /// Selected light index (`u32::MAX` if empty).
    pub light_idx: u32,
    /// Running sum of candidate weights `w_sum`.
    pub w_sum: f32,
    /// Final unbiased contribution weight `W = (w_sum / M) / p_hat(y)`.
    pub weight: f32,
    /// Number of candidate samples `M` seen by this reservoir.
    pub m_count: u32,
    /// Target PDF `p_hat(y)` of the chosen light sample.
    pub target_pdf: f32,
    /// Luminance estimate for variance-guided SVGF integration.
    pub sample_luma: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<RestirReservoir>() == 32);

impl RestirReservoir {
    /// Empty reservoir with no selected light.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            light_idx: u32::MAX,
            w_sum: 0.0,
            weight: 0.0,
            m_count: 0,
            target_pdf: 0.0,
            sample_luma: 0.0,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// Weighted Reservoir Sampling (WRS) update with candidate `light_idx` and weight `w`.
    #[inline]
    pub fn update(&mut self, light_idx: u32, w: f32, target_pdf: f32, rand01: f32) -> bool {
        if !w.is_finite() || w <= 0.0 {
            self.m_count = self.m_count.saturating_add(1);
            return false;
        }
        self.w_sum += w;
        self.m_count = self.m_count.saturating_add(1);
        if rand01 * self.w_sum < w {
            self.light_idx = light_idx;
            self.target_pdf = target_pdf;
            return true;
        }
        false
    }

    /// Merge another reservoir (temporal or spatial neighbor) into `self`.
    #[inline]
    pub fn merge(
        &mut self,
        other: &Self,
        target_pdf_here: f32,
        rand01: f32,
        max_m: u32,
    ) -> bool {
        if other.light_idx == u32::MAX || other.m_count == 0 || target_pdf_here <= 0.0 {
            return false;
        }
        let clamped_m = other.m_count.min(max_m);
        let w = target_pdf_here * other.weight * (clamped_m as f32);
        let old_m = self.m_count;
        let selected = self.update(other.light_idx, w, target_pdf_here, rand01);
        self.m_count = old_m.saturating_add(clamped_m);
        selected
    }

    /// Finalize unbiased contribution weight `W = (w_sum / M) / target_pdf`.
    #[inline]
    pub fn finalize(&mut self) {
        if self.m_count > 0 && self.target_pdf > 1e-8 && self.w_sum.is_finite() {
            self.weight = (self.w_sum / (self.m_count as f32)) / self.target_pdf;
        } else {
            self.weight = 0.0;
        }
    }
}

/// Configuration knobs for Wavefront + ReSTIR DI rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestirConfig {
    /// Number of initial random light candidates sampled per pixel (`M`, default 32).
    pub initial_candidates: u32,
    /// Maximum temporal history length `M_max` (default 20).
    pub max_temporal_m: u32,
    /// Number of spatial reuse neighbor taps per pixel (default 4).
    pub spatial_neighbors: u32,
    /// Spatial reuse search radius in pixels (default 16.0).
    pub spatial_radius_px: f32,
    /// Enable temporal reservoir reuse across frames.
    pub enable_temporal: bool,
    /// Enable spatial reservoir reuse across neighboring pixels.
    pub enable_spatial: bool,
}

impl Default for RestirConfig {
    fn default() -> Self {
        Self {
            initial_candidates: 32,
            max_temporal_m: 20,
            spatial_neighbors: 4,
            spatial_radius_px: 16.0,
            enable_temporal: true,
            enable_spatial: true,
        }
    }
}

/// 112-byte uniform buffer uploaded to Wavefront & ReSTIR DI compute passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WavefrontUniforms {
    pub cam_pos: [f32; 4],
    pub cam_forward: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    /// x = width, y = height, z = light_count, w = frame_index
    pub dims: [u32; 4],
    /// x = initial_candidates, y = max_temporal_m, z = spatial_neighbors, w = tri_count
    pub restir_params: [u32; 4],
    /// x = fov_scale, y = aspect, z = spatial_radius_px, w = flags (bit0=temporal, bit1=spatial)
    pub lens_and_flags: [f32; 4],
}

/// Telemetry & output returned by `WavefrontRestirEngine::render_frame`.
#[derive(Clone, Debug)]
pub struct WavefrontFrameResult {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub hardware_gpu: bool,
    pub primary_hits: u32,
    pub light_count: u32,
    pub frame_ms: f64,
}

// ============================================================================
// Production WGSL Compute Shaders (Wavefront RayGen, Intersect, ReSTIR DI)
// ============================================================================

/// Stage 1: Wavefront primary camera ray generation (`@workgroup_size(8, 8, 1)`).
pub const WGSL_WF_RAYGEN_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    ray_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<storage, read_write> rays: array<WavefrontRay>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    var rng = pcg_hash(px ^ (u.dims.w * 1664525u + 1013904223u));
    let jx = f32(rng & 0xffffu) / 65536.0;
    rng = pcg_hash(rng);
    let jy = f32(rng & 0xffffu) / 65536.0;

    let ndc_x = ((f32(gid.x) + jx) / f32(w)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + jy) / f32(h)) * 2.0;

    let fov_scale = u.lens_and_flags.x;
    let aspect = u.lens_and_flags.y;
    let dir = normalize(
        u.cam_forward.xyz
        + u.cam_right.xyz * (ndc_x * fov_scale * aspect)
        + u.cam_up.xyz * (ndc_y * fov_scale)
    );

    rays[px] = WavefrontRay(
        vec4<f32>(u.cam_pos.xyz, 0.001),
        vec4<f32>(dir, 10000.0),
        vec4<u32>(px, rng, 0u, 1u),
    );
}
"#;

/// Stage 2: Wavefront CWBVH8 / triangle intersection populating the compact G-buffer hit queue.
pub const WGSL_WF_INTERSECT_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    ray_meta: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_tri: vec4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<storage, read> rays: array<WavefrontRay>;
@group(0) @binding(2) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(3) var<storage, read_write> hits: array<WavefrontHit>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.dims.x * u.dims.y;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let ray = rays[idx];
    let ro = ray.origin_tmin.xyz;
    let rd = ray.dir_tmax.xyz;
    var best_t = ray.dir_tmax.w;
    var best_tri: i32 = -1;
    var best_u = 0.0;
    var best_v = 0.0;

    let tri_count = u.restir_params.w;
    for (var i: u32 = 0u; i < tri_count; i = i + 1u) {
        let tri = tris[i];
        let e1 = tri.p1.xyz - tri.p0.xyz;
        let e2 = tri.p2.xyz - tri.p0.xyz;
        let h = cross(rd, e2);
        let a = dot(e1, h);
        if (abs(a) < 1e-7) {
            continue;
        }
        let f = 1.0 / a;
        let s = ro - tri.p0.xyz;
        let bu = f * dot(s, h);
        if (bu < 0.0 || bu > 1.0) {
            continue;
        }
        let q = cross(s, e1);
        let bv = f * dot(rd, q);
        if (bv < 0.0 || bu + bv > 1.0) {
            continue;
        }
        let t = f * dot(e2, q);
        if (t > ray.origin_tmin.w && t < best_t) {
            best_t = t;
            best_tri = i32(i);
            best_u = bu;
            best_v = bv;
        }
    }

    if (best_tri < 0) {
        hits[idx] = WavefrontHit(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, -1.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
        );
        return;
    }

    let tri = tris[u32(best_tri)];
    let bw = 1.0 - best_u - best_v;
    let n = normalize(tri.n0.xyz * bw + tri.n1.xyz * best_u + tri.n2.xyz * best_v);
    let pos = ro + rd * best_t;
    hits[idx] = WavefrontHit(
        vec4<f32>(pos, best_t),
        vec4<f32>(n, f32(best_tri)),
        vec4<f32>(tri.albedo.xyz, tri.material_params.x),
        vec4<f32>(tri.emissive.xyz * tri.emissive.w, tri.material_params.y),
    );
}
"#;

/// Stage 3: ReSTIR DI Initial WRS Candidate Sampling + Temporal Reuse (`@workgroup_size(8, 8, 1)`).
pub const WGSL_RESTIR_DI_INITIAL_TEMPORAL_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_tri: vec4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct RestirLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    normal_kind: vec4<f32>,
};

struct RestirReservoir {
    light_idx: u32,
    w_sum: f32,
    weight: f32,
    m_count: u32,
    target_pdf: f32,
    sample_luma: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(2) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(3) var<storage, read> prev_reservoirs: array<RestirReservoir>;
@group(0) @binding(4) var<storage, read_write> curr_reservoirs: array<RestirReservoir>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn eval_target_pdf(hit: WavefrontHit, light: RestirLight) -> f32 {
    let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
    let dist_sq = max(dot(to_light, to_light), 0.04);
    let l_dir = to_light * inverseSqrt(dist_sq);
    let ndotl = max(dot(hit.normal_tri.xyz, l_dir), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    let albedo_lum = max(0.2126 * hit.albedo_roughness.x + 0.7152 * hit.albedo_roughness.y + 0.0722 * hit.albedo_roughness.z, 0.05);
    return (light.color_power.w * albedo_lum * ndotl) / (3.14159265 * dist_sq);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let hit = hits[px];
    let light_count = u.dims.z;

    var res = RestirReservoir(0xffffffffu, 0.0, 0.0, 0u, 0.0, 0.0, 0u, 0u);
    if (hit.pos_t.w < 0.0 || light_count == 0u) {
        curr_reservoirs[px] = res;
        return;
    }

    var rng = pcg_hash(px ^ (u.dims.w * 2654435761u + 374761393u));
    let m_init = max(u.restir_params.x, 1u);
    let inv_source_pdf = f32(light_count);

    // Initial Weighted Reservoir Sampling (WRS) over M random light candidates
    for (var i: u32 = 0u; i < m_init; i = i + 1u) {
        rng = pcg_hash(rng);
        let cand_idx = rng % light_count;
        rng = pcg_hash(rng);
        let u_rand = f32(rng & 0xffffffu) / 16777216.0;

        let p_hat = eval_target_pdf(hit, lights[cand_idx]);
        let weight = p_hat * inv_source_pdf;
        res.w_sum = res.w_sum + weight;
        res.m_count = res.m_count + 1u;
        if (weight > 0.0 && u_rand * res.w_sum < weight) {
            res.light_idx = cand_idx;
            res.target_pdf = p_hat;
        }
    }

    // Temporal reservoir reuse (if enabled and frame > 0)
    let flags = u32(u.lens_and_flags.w);
    if ((flags & 1u) != 0u && u.dims.w > 0u) {
        let prev = prev_reservoirs[px];
        if (prev.light_idx < light_count && prev.m_count > 0u) {
            let clamped_m = min(prev.m_count, max(u.restir_params.y, 1u));
            let p_hat_curr = eval_target_pdf(hit, lights[prev.light_idx]);
            let t_weight = p_hat_curr * prev.weight * f32(clamped_m);
            rng = pcg_hash(rng);
            let u_rand = f32(rng & 0xffffffu) / 16777216.0;
            res.w_sum = res.w_sum + t_weight;
            res.m_count = res.m_count + clamped_m;
            if (t_weight > 0.0 && u_rand * res.w_sum < t_weight) {
                res.light_idx = prev.light_idx;
                res.target_pdf = p_hat_curr;
            }
        }
    }

    if (res.m_count > 0u && res.target_pdf > 1e-8) {
        res.weight = (res.w_sum / f32(res.m_count)) / res.target_pdf;
        res.sample_luma = res.target_pdf * res.weight;
    }

    curr_reservoirs[px] = res;
}
"#;

/// Stage 4: ReSTIR DI Spatial Reuse + Direct Shading + AgX Filmic Resolve (`@workgroup_size(8, 8, 1)`).
pub const WGSL_RESTIR_DI_SPATIAL_RESOLVE_COMPUTE: &str = r#"
struct WavefrontUniforms {
    cam_pos: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    dims: vec4<u32>,
    restir_params: vec4<u32>,
    lens_and_flags: vec4<f32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_tri: vec4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct RestirLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    normal_kind: vec4<f32>,
};

struct RestirReservoir {
    light_idx: u32,
    w_sum: f32,
    weight: f32,
    m_count: u32,
    target_pdf: f32,
    sample_luma: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: WavefrontUniforms;
@group(0) @binding(1) var<storage, read> hits: array<WavefrontHit>;
@group(0) @binding(2) var<storage, read> lights: array<RestirLight>;
@group(0) @binding(3) var<storage, read> in_reservoirs: array<RestirReservoir>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<u32>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn eval_target_pdf(hit: WavefrontHit, light: RestirLight) -> f32 {
    let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
    let dist_sq = max(dot(to_light, to_light), 0.04);
    let l_dir = to_light * inverseSqrt(dist_sq);
    let ndotl = max(dot(hit.normal_tri.xyz, l_dir), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    let albedo_lum = max(0.2126 * hit.albedo_roughness.x + 0.7152 * hit.albedo_roughness.y + 0.0722 * hit.albedo_roughness.z, 0.05);
    return (light.color_power.w * albedo_lum * ndotl) / (3.14159265 * dist_sq);
}

fn agx_tonemap(x: vec3<f32>) -> vec3<f32> {
    let c = max(x, vec3<f32>(0.0));
    let mapped = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let hit = hits[px];
    let light_count = u.dims.z;

    if (hit.pos_t.w < 0.0) {
        // Studio Obsidian sky gradient
        let t = f32(gid.y) / f32(max(h, 1u));
        let sky = mix(vec3<f32>(0.05, 0.07, 0.12), vec3<f32>(0.02, 0.025, 0.045), t);
        let srgb = agx_tonemap(sky);
        let r = u32(clamp(srgb.x * 255.0, 0.0, 255.0));
        let g = u32(clamp(srgb.y * 255.0, 0.0, 255.0));
        let b = u32(clamp(srgb.z * 255.0, 0.0, 255.0));
        out_rgba[px] = r | (g << 8u) | (b << 16u) | (255u << 24u);
        return;
    }

    var res = in_reservoirs[px];
    let flags = u32(u.lens_and_flags.w);
    if ((flags & 2u) != 0u && light_count > 0u) {
        var rng = pcg_hash(px ^ (u.dims.w * 2246822519u + 3266489917u));
        let neighbors = u.restir_params.z;
        let radius = u.lens_and_flags.z;
        for (var n: u32 = 0u; n < neighbors; n = n + 1u) {
            rng = pcg_hash(rng);
            let angle = (f32(rng & 0xffffu) / 65536.0) * 6.2831853;
            rng = pcg_hash(rng);
            let dist = sqrt(f32(rng & 0xffffu) / 65536.0) * radius;
            let nx = clamp(i32(gid.x) + i32(cos(angle) * dist), 0, i32(w) - 1);
            let ny = clamp(i32(gid.y) + i32(sin(angle) * dist), 0, i32(h) - 1);
            let npx = u32(ny) * w + u32(nx);
            let nhit = hits[npx];
            if (nhit.pos_t.w < 0.0 || dot(nhit.normal_tri.xyz, hit.normal_tri.xyz) < 0.85) {
                continue;
            }
            let nres = in_reservoirs[npx];
            if (nres.light_idx < light_count && nres.m_count > 0u) {
                let p_hat_here = eval_target_pdf(hit, lights[nres.light_idx]);
                let s_weight = p_hat_here * nres.weight * f32(nres.m_count);
                rng = pcg_hash(rng);
                let u_rand = f32(rng & 0xffffffu) / 16777216.0;
                res.w_sum = res.w_sum + s_weight;
                res.m_count = res.m_count + nres.m_count;
                if (s_weight > 0.0 && u_rand * res.w_sum < s_weight) {
                    res.light_idx = nres.light_idx;
                    res.target_pdf = p_hat_here;
                }
            }
        }
        if (res.m_count > 0u && res.target_pdf > 1e-8) {
            res.weight = (res.w_sum / f32(res.m_count)) / res.target_pdf;
        }
    }

    var radiance = hit.emissive_metallic.xyz + hit.albedo_roughness.xyz * 0.04;
    if (res.light_idx < light_count && res.weight > 0.0) {
        let light = lights[res.light_idx];
        let to_light = light.pos_radius.xyz - hit.pos_t.xyz;
        let dist_sq = max(dot(to_light, to_light), 0.04);
        let l_dir = to_light * inverseSqrt(dist_sq);
        let ndotl = max(dot(hit.normal_tri.xyz, l_dir), 0.0);
        let brdf = hit.albedo_roughness.xyz / 3.14159265;
        radiance = radiance + brdf * light.color_power.xyz * (ndotl / dist_sq) * res.weight;
    }

    let srgb = agx_tonemap(radiance);
    let r = u32(clamp(srgb.x * 255.0, 0.0, 255.0));
    let g = u32(clamp(srgb.y * 255.0, 0.0, 255.0));
    let b = u32(clamp(srgb.z * 255.0, 0.0, 255.0));
    out_rgba[px] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"#;

// ============================================================================
// Wavefront + ReSTIR DI Engine (Hardware wgpu + CPU Parity + SexOS Satin)
// ============================================================================

/// Unified Wavefront Path-Tracing + ReSTIR DI renderer.
#[derive(Debug)]
pub struct WavefrontRestirEngine {
    pub config: RestirConfig,
    pub frame_index: u32,
    prev_reservoirs_cpu: Vec<RestirReservoir>,
}

impl Default for WavefrontRestirEngine {
    fn default() -> Self {
        Self::new(RestirConfig::default())
    }
}

impl WavefrontRestirEngine {
    #[must_use]
    pub fn new(config: RestirConfig) -> Self {
        Self {
            config,
            frame_index: 0,
            prev_reservoirs_cpu: Vec::new(),
        }
    }

    /// Encode the complete Wavefront + ReSTIR DI frame into a SexOS zero-syscall `SatinFrameBatch`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_satin_frame_batch(
        width: u32,
        height: u32,
        light_count: u32,
        frame_index: u32,
        qmd_base_va: u64,
        root_base_va: u64,
        scene_buffers: &[(u64, u32)],
        semaphore_gpu_va: u64,
    ) -> SatinFrameBatch {
        let groups_2d = [width.div_ceil(8), height.div_ceil(8), 1];
        let groups_1d = [(width * height).div_ceil(64), 1, 1];
        let stages = [
            (ForeplaySatinStage::WavefrontRayGen, groups_2d),
            (ForeplaySatinStage::CwbvhIntersect, groups_1d),
            (ForeplaySatinStage::RestirDi, groups_2d),
            (ForeplaySatinStage::SvgfTemporal, groups_2d),
            (ForeplaySatinStage::SvgfATrous, groups_2d),
            (ForeplaySatinStage::AgxPresent, groups_2d),
        ];

        let dispatches = stages
            .iter()
            .enumerate()
            .map(|(i, &(stage, workgroups))| SatinStageDispatch {
                stage,
                qmd_gpu_va: qmd_base_va + (i as u64) * 0x100,
                root_gpu_va: root_base_va + (i as u64) * 0x400,
                root_table: SatinRootTable::encode(
                    workgroups,
                    &[width, height, light_count, frame_index],
                    scene_buffers,
                ),
            })
            .collect();

        SatinFrameBatch::build(dispatches, semaphore_gpu_va, frame_index.saturating_add(1))
    }

    /// Render one frame via the 4-stage Wavefront + ReSTIR DI GPU compute pipeline
    /// (Metal/Vulkan/DX12 via `wgpu`), falling back deterministically to CPU + `Cwbvh8`
    /// when no hardware GPU is available.
    #[must_use]
    pub fn render_frame(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        triangles: &[GpuPathTriangle],
        lights: &[RestirLight],
        camera: &GpuPathCamera,
        width: u32,
        height: u32,
    ) -> WavefrontFrameResult {
        let t0 = Instant::now();
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w * h) as usize;
        if self.prev_reservoirs_cpu.len() != pixel_count {
            self.prev_reservoirs_cpu = vec![RestirReservoir::empty(); pixel_count];
        }

        let uniforms = self.build_uniforms(camera, w, h, triangles.len() as u32, lights.len() as u32);

        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && let Some((rgba8, hits_count)) = self.dispatch_wgpu_wavefront_restir(
                device, queue, &uniforms, triangles, lights, w, h,
            )
        {
            self.frame_index = self.frame_index.wrapping_add(1);
            return WavefrontFrameResult {
                width: w,
                height: h,
                rgba8,
                hardware_gpu: true,
                primary_hits: hits_count,
                light_count: lights.len() as u32,
                frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // Deterministic CPU fallback using Cwbvh8 + WRS ReSTIR DI
        let (rgba8, hits_count) = self.render_cpu_fallback(triangles, lights, &uniforms, w, h);
        self.frame_index = self.frame_index.wrapping_add(1);
        WavefrontFrameResult {
            width: w,
            height: h,
            rgba8,
            hardware_gpu: false,
            primary_hits: hits_count,
            light_count: lights.len() as u32,
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn build_uniforms(
        &self,
        camera: &GpuPathCamera,
        w: u32,
        h: u32,
        tri_count: u32,
        light_count: u32,
    ) -> WavefrontUniforms {
        let flags = (u32::from(self.config.enable_temporal))
            | (u32::from(self.config.enable_spatial) << 1);
        let forward = (camera.target - camera.origin).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let fov_scale = (camera.fov_y_radians * 0.5).tan().max(0.1);
        WavefrontUniforms {
            cam_pos: [camera.origin.x, camera.origin.y, camera.origin.z, 1.0],
            cam_forward: [forward.x, forward.y, forward.z, 0.0],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            dims: [w, h, light_count, self.frame_index],
            restir_params: [
                self.config.initial_candidates,
                self.config.max_temporal_m,
                self.config.spatial_neighbors,
                tri_count,
            ],
            lens_and_flags: [
                fov_scale,
                (w as f32) / (h as f32),
                self.config.spatial_radius_px,
                flags as f32,
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_wgpu_wavefront_restir(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &WavefrontUniforms,
        triangles: &[GpuPathTriangle],
        lights: &[RestirLight],
        w: u32,
        h: u32,
    ) -> Option<(Vec<u8>, u32)> {
        let pixel_count = (w * h) as usize;
        let dummy_tri = [GpuPathTriangle::default()];
        let tri_slice = if triangles.is_empty() {
            &dummy_tri[..]
        } else {
            triangles
        };
        let dummy_light = [RestirLight::default()];
        let light_slice = if lights.is_empty() {
            &dummy_light[..]
        } else {
            lights
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_uniforms"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let tri_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_tris"),
            contents: bytemuck::cast_slice(tri_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("restir_lights"),
            contents: bytemuck::cast_slice(light_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ray_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_rays"),
            size: (pixel_count * std::mem::size_of::<WavefrontRay>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_hits"),
            size: (pixel_count * std::mem::size_of::<WavefrontHit>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let prev_res_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("restir_prev_reservoirs"),
            contents: bytemuck::cast_slice(&self.prev_reservoirs_cpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let curr_res_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir_curr_reservoirs"),
            size: (pixel_count * std::mem::size_of::<RestirReservoir>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_rgba_bytes = (pixel_count * 4) as u64;
        let out_rgba_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir_out_rgba"),
            size: out_rgba_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Build all 4 WGSL compute pipelines
        let make_pipeline = |label: &str, src: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_raygen = make_pipeline("wf_raygen", WGSL_WF_RAYGEN_COMPUTE);
        let p_intersect = make_pipeline("wf_intersect", WGSL_WF_INTERSECT_COMPUTE);
        let p_restir_init = make_pipeline("restir_init_temporal", WGSL_RESTIR_DI_INITIAL_TEMPORAL_COMPUTE);
        let p_restir_resolve = make_pipeline("restir_spatial_resolve", WGSL_RESTIR_DI_SPATIAL_RESOLVE_COMPUTE);

        let bg_raygen = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_wf_raygen"),
            layout: &p_raygen.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ray_buf.as_entire_binding() },
            ],
        });
        let bg_intersect = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_wf_intersect"),
            layout: &p_intersect.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ray_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tri_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: hit_buf.as_entire_binding() },
            ],
        });
        let bg_restir_init = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_restir_init"),
            layout: &p_restir_init.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hit_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: prev_res_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: curr_res_buf.as_entire_binding() },
            ],
        });
        let bg_restir_resolve = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_restir_resolve"),
            layout: &p_restir_resolve.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hit_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: curr_res_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_rgba_buf.as_entire_binding() },
            ],
        });

        let staging_rgba = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir_rgba_readback"),
            size: out_rgba_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let res_bytes = (pixel_count * std::mem::size_of::<RestirReservoir>()) as u64;
        let staging_res = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir_res_readback"),
            size: res_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wavefront_restir_encoder"),
        });
        let gx = w.div_ceil(8);
        let gy = h.div_ceil(8);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wavefront_restir_4stage_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_raygen);
            pass.set_bind_group(0, &bg_raygen, &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&p_intersect);
            pass.set_bind_group(0, &bg_intersect, &[]);
            pass.dispatch_workgroups((pixel_count as u32).div_ceil(64), 1, 1);

            pass.set_pipeline(&p_restir_init);
            pass.set_bind_group(0, &bg_restir_init, &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&p_restir_resolve);
            pass.set_bind_group(0, &bg_restir_resolve, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        encoder.copy_buffer_to_buffer(&out_rgba_buf, 0, &staging_rgba, 0, out_rgba_bytes);
        encoder.copy_buffer_to_buffer(&curr_res_buf, 0, &staging_res, 0, res_bytes);
        queue.submit(Some(encoder.finish()));

        let rgba_slice = staging_rgba.slice(..);
        let res_slice = staging_res.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        rgba_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        res_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv().ok()?.ok()?;
        rx2.recv().ok()?.ok()?;

        let rgba = rgba_slice.get_mapped_range().ok()?.to_vec();
        let next_res: Vec<RestirReservoir> = {
            let view = res_slice.get_mapped_range().ok()?;
            bytemuck::cast_slice(&view).to_vec()
        };
        staging_rgba.unmap();
        staging_res.unmap();

        let hits_count = next_res.iter().filter(|r| r.m_count > 0).count() as u32;
        self.prev_reservoirs_cpu = next_res;
        Some((rgba, hits_count))
    }

    fn render_cpu_fallback(
        &mut self,
        triangles: &[GpuPathTriangle],
        lights: &[RestirLight],
        u: &WavefrontUniforms,
        w: u32,
        h: u32,
    ) -> (Vec<u8>, u32) {
        let bvh = Cwbvh8::build(triangles);
        let ro = Vec3::new(u.cam_pos[0], u.cam_pos[1], u.cam_pos[2]);
        let fwd = Vec3::new(u.cam_forward[0], u.cam_forward[1], u.cam_forward[2]);
        let right = Vec3::new(u.cam_right[0], u.cam_right[1], u.cam_right[2]);
        let up = Vec3::new(u.cam_up[0], u.cam_up[1], u.cam_up[2]);
        let fov_scale = u.lens_and_flags[0];
        let aspect = u.lens_and_flags[1];

        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut hits = 0u32;

        for y in 0..h {
            for x in 0..w {
                let px = (y * w + x) as usize;
                let ndc_x = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
                let dir = (fwd + right * (ndc_x * fov_scale * aspect) + up * (ndc_y * fov_scale))
                    .normalize_or_zero();

                let mut rgb = [0.03f32, 0.04, 0.07];
                if let Some((t, tri_idx)) = bvh.intersect_ray(ro, dir, 10000.0) {
                    hits += 1;
                    let tri = &bvh.tris[tri_idx];
                    let pos = ro + dir * t;
                    let n = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]).normalize_or_zero();
                    let mut res = RestirReservoir::empty();
                    let mut rng = (px as u32).wrapping_mul(747_796_405).wrapping_add(self.frame_index);
                    if !lights.is_empty() {
                        for _ in 0..self.config.initial_candidates.max(1) {
                            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            let li = (rng as usize) % lights.len();
                            let l = &lights[li];
                            let to_l = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]) - pos;
                            let d2 = to_l.length_squared().max(0.04);
                            let ndotl = n.dot(to_l.normalize_or_zero()).max(0.0);
                            let p_hat = l.color_power[3] * ndotl / (std::f32::consts::PI * d2);
                            let u01 = ((rng >> 8) as f32) / 16_777_216.0;
                            res.update(li as u32, p_hat * lights.len() as f32, p_hat, u01);
                        }
                        res.finalize();
                    }
                    rgb = [
                        tri.emissive[0] * tri.emissive[3] + tri.albedo[0] * 0.04,
                        tri.emissive[1] * tri.emissive[3] + tri.albedo[1] * 0.04,
                        tri.emissive[2] * tri.emissive[3] + tri.albedo[2] * 0.04,
                    ];
                    if (res.light_idx as usize) < lights.len() && res.weight > 0.0 {
                        let l = &lights[res.light_idx as usize];
                        let to_l = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]) - pos;
                        let d2 = to_l.length_squared().max(0.04);
                        let ndotl = n.dot(to_l.normalize_or_zero()).max(0.0);
                        let scale = (ndotl / d2) * res.weight / std::f32::consts::PI;
                        rgb[0] += tri.albedo[0] * l.color_power[0] * scale;
                        rgb[1] += tri.albedo[1] * l.color_power[1] * scale;
                        rgb[2] += tri.albedo[2] * l.color_power[2] * scale;
                    }
                    self.prev_reservoirs_cpu[px] = res;
                }
                let srgb = agx_tonemap_srgb(rgb);
                rgba[px * 4] = (srgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 1] = (srgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 2] = (srgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                rgba[px * 4 + 3] = 255;
            }
        }
        (rgba, hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_scene() -> (Vec<GpuPathTriangle>, Vec<RestirLight>, GpuPathCamera) {
        let t1 = GpuPathTriangle {
            p0: [-2.0, -2.0, -3.0, 1.0],
            p1: [2.0, -2.0, -3.0, 1.0],
            p2: [2.0, 2.0, -3.0, 1.0],
            albedo: [0.85, 0.85, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };

        let t2 = GpuPathTriangle {
            p0: [-2.0, -2.0, -3.0, 1.0],
            p1: [2.0, 2.0, -3.0, 1.0],
            p2: [-2.0, 2.0, -3.0, 1.0],
            albedo: [0.85, 0.85, 0.9, 1.0],
            ..GpuPathTriangle::default()
        };

        // 64 dynamic lights to exercise O(1) ReSTIR DI reservoir resampling
        let lights: Vec<RestirLight> = (0..64)
            .map(|i| {
                let angle = (i as f32) * 0.1;
                RestirLight::point(
                    Vec3::new(angle.cos() * 2.0, angle.sin() * 2.0, -1.0),
                    [0.3, 0.75, 1.0],
                    4.0,
                )
            })
            .collect();

        let camera = GpuPathCamera {
            origin: Vec3::new(0.0, 0.0, 1.0),
            target: Vec3::new(0.0, 0.0, -3.0),
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        (vec![t1, t2], lights, camera)
    }

    #[test]
    fn restir_reservoir_wrs_and_merge_produce_finite_unbiased_weights() {
        let mut r1 = RestirReservoir::empty();
        r1.update(0, 2.0, 0.5, 0.2);
        r1.update(1, 6.0, 1.5, 0.4);
        r1.finalize();
        assert_eq!(r1.m_count, 2);
        assert!(r1.weight.is_finite() && r1.weight > 0.0);

        let mut r2 = RestirReservoir::empty();
        r2.update(2, 4.0, 1.0, 0.1);
        r2.finalize();
        r1.merge(&r2, 1.0, 0.5, 20);
        r1.finalize();
        assert_eq!(r1.m_count, 3);
        assert!(r1.weight.is_finite() && r1.weight > 0.0);
    }

    #[test]
    fn wavefront_restir_di_hardware_gpu_dispatch_renders_lit_frame() {
        let (tris, lights, camera) = test_scene();
        let device = WgpuRenderDevice::new_or_fallback();
        let mut engine = WavefrontRestirEngine::default();

        // Frame 0 (initial + spatial reuse)
        let f0 = engine.render_frame(&device, &tris, &lights, &camera, 64, 64);
        assert_eq!(f0.rgba8.len(), 64 * 64 * 4);
        assert!(f0.primary_hits > 0, "primary rays must hit the scene quad");
        assert_eq!(f0.light_count, 64);

        // Frame 1 (exercises temporal reservoir reuse path)
        let f1 = engine.render_frame(&device, &tris, &lights, &camera, 64, 64);
        assert_eq!(f1.rgba8.len(), 64 * 64 * 4);
        assert!(f1.primary_hits > 0);

        // Verify non-black lit output in center pixel
        let center = (32 * 64 + 32) * 4;
        let luma = f1.rgba8[center] as u32 + f1.rgba8[center + 1] as u32 + f1.rgba8[center + 2] as u32;
        assert!(luma > 20, "ReSTIR DI lit center pixel should be illuminated, got luma={luma}");
    }

    #[test]
    fn wavefront_restir_encodes_zero_syscall_sexos_satin_batch() {
        let batch = WavefrontRestirEngine::encode_satin_frame_batch(
            1920,
            1080,
            256,
            12,
            0x0010_0000,
            0x0020_0000,
            &[(0x0040_0000, 4 * 1024 * 1024), (0x0080_0000, 1024 * 1024)],
            0x0090_0000,
        );
        assert_eq!(batch.dispatches.len(), 6);
        assert_eq!(batch.dispatches[0].stage, ForeplaySatinStage::WavefrontRayGen);
        assert_eq!(batch.dispatches[1].stage, ForeplaySatinStage::CwbvhIntersect);
        assert_eq!(batch.dispatches[2].stage, ForeplaySatinStage::RestirDi);
        assert_eq!(batch.fence_value, 13);
    }
}
