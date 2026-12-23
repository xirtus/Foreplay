// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hardware `wgpu` 30 GPU 2D Canvas Renderer (`MPL-2.0`, zero `unsafe`).
//!
//! `Mirrors RendererCanvasRenderRD (servers/rendering/renderer_rd/renderer_canvas_render_rd.cpp)`
//! with:
//! - **WGSL Jump-Flooding Algorithm (JFA) 2D SDF Generation:**
//!   1. `cs_jfa_seed` marks `LightOccluder2D` polygon boundaries with exact sub-pixel closest points
//!      and tracks closed polygon interiors via per-polygon ray-crossing parity.
//!   2. `ceil(log2(max(W, H))) + 1` ping-pong `cs_jfa_step` passes (JFA+1) propagate exact nearest
//!      occluder seeds across the entire 2D canvas in `O(log N)` parallel GPU dispatches.
//!   3. `cs_jfa_finalize` materializes the signed distance field (`f32` in canvas units).
//! - **Normal-Mapped `PointLight2D` & `DirectionalLight2D` + SDF Sphere-Traced Soft Shadows:**
//!   Evaluates tangent-space normal maps (`t_normal`) with light elevation (`height`) and
//!   sphere-traced penumbra occlusion against the JFA SDF buffer.
//! - **`CanvasGroup` Offscreen Composite Pass:**
//!   Renders each [`CanvasGroup2D`] into an isolated offscreen color + normal target so overlapping
//!   children blend cleanly inside the group and composite onto the parent canvas once with
//!   `group.modulate` and [`CanvasGroupBlendMode`] (preventing double-blended child overlaps).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};

use crate::canvas2d::{
    CanvasBatch2D, CanvasItemBatcher2D, CanvasVertex2D, DirectionalLight2D, OccluderCullMode,
    PointLight2D, Rect2D, SdfLightField2D,
};
use crate::gpu_scratch::{
    ComputeBinding, GpuAllocMetrics, GpuBufferPool, bgl_buffer, bgl_sampler, bgl_texture,
    bgl_uniform_dynamic, copy_mapped_bytes_into, copy_mapped_pod_into, create_compute_bgl,
    create_compute_pipelines, create_texture_2d, encode_compute_pass, fnv1a_bytes,
    map_and_wait_read_buffers, write_texture_2d,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuFrameTelemetry, WgpuRenderDevice};

// ============================================================================
// 1. Public 2D GPU Types & Configuration
// ============================================================================

/// Blend mode used when compositing a [`CanvasGroup2D`] offscreen target onto the parent canvas.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CanvasGroupBlendMode {
    #[default]
    Mix,
    Add,
    Multiply,
    PremulAlpha,
}

impl CanvasGroupBlendMode {
    #[must_use]
    pub const fn to_wgpu_blend(self) -> wgpu::BlendState {
        match self {
            Self::Mix => wgpu::BlendState::ALPHA_BLENDING,
            Self::Add => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
            Self::Multiply => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::Zero,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            Self::PremulAlpha => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        }
    }
}

/// Optional RGBA8 albedo + tangent-space normal map bound to a 2D `texture_id`.
#[derive(Clone, Debug, PartialEq)]
pub struct Canvas2DSurfaceTexture {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed `RGBA8` albedo pixels (`width * height * 4`). Empty falls back to solid white.
    pub albedo_rgba8: Vec<u8>,
    /// Tightly-packed `RGBA8` tangent-space normal map (`[128, 128, 255, 255]` = flat `+Z`).
    /// Empty falls back to flat `+Z` normal.
    pub normal_rgba8: Vec<u8>,
}

impl Canvas2DSurfaceTexture {
    /// Create a uniform solid-color albedo texture with a uniform tangent-space normal vector.
    #[must_use]
    pub fn uniform_with_normal(albedo_rgba8: [u8; 4], normal_xyz: [f32; 3]) -> Self {
        let len = (normal_xyz[0] * normal_xyz[0]
            + normal_xyz[1] * normal_xyz[1]
            + normal_xyz[2] * normal_xyz[2])
            .sqrt()
            .max(1e-6);
        let nx = ((normal_xyz[0] / len) * 0.5 + 0.5).clamp(0.0, 1.0);
        let ny = ((normal_xyz[1] / len) * 0.5 + 0.5).clamp(0.0, 1.0);
        let nz = ((normal_xyz[2] / len) * 0.5 + 0.5).clamp(0.0, 1.0);
        Self {
            width: 1,
            height: 1,
            albedo_rgba8: albedo_rgba8.to_vec(),
            normal_rgba8: vec![
                (nx * 255.0).round() as u8,
                (ny * 255.0).round() as u8,
                (nz * 255.0).round() as u8,
                255,
            ],
        }
    }

    /// Create a procedural domed/beveled normal map for validating normal-mapped 2D shading.
    #[must_use]
    pub fn beveled_quad_normal(width: u32, height: u32, albedo_rgba8: [u8; 4]) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let mut albedo = Vec::with_capacity((w * h * 4) as usize);
        let mut normal = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let fy = ((y as f32 + 0.5) / h as f32) * 2.0 - 1.0;
            for x in 0..w {
                let fx = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                albedo.extend_from_slice(&albedo_rgba8);
                let nx = fx * 0.75;
                let ny = fy * 0.75;
                let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                normal.push(((nx * 0.5 + 0.5) * 255.0).round() as u8);
                normal.push(((ny * 0.5 + 0.5) * 255.0).round() as u8);
                normal.push(((nz * 0.5 + 0.5) * 255.0).round() as u8);
                normal.push(255);
            }
        }
        Self {
            width: w,
            height: h,
            albedo_rgba8: albedo,
            normal_rgba8: normal,
        }
    }
}

/// Godot-parity `CanvasGroup`: renders its child items into an isolated offscreen buffer
/// and composites the flattened result once onto the parent canvas with `modulate`.
#[derive(Clone, Debug)]
pub struct CanvasGroup2D {
    pub id: u64,
    pub z_index: i32,
    pub modulate: [f32; 4],
    pub blend_mode: CanvasGroupBlendMode,
    pub batcher: CanvasItemBatcher2D,
}

impl Default for CanvasGroup2D {
    fn default() -> Self {
        Self {
            id: 0,
            z_index: 0,
            modulate: [1.0, 1.0, 1.0, 1.0],
            blend_mode: CanvasGroupBlendMode::Mix,
            batcher: CanvasItemBatcher2D::new(),
        }
    }
}

/// Configuration for [`Canvas2DGpuRenderer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canvas2DGpuConfig {
    /// Background clear color `[r, g, b, a]` in `[0.0, 1.0]`.
    pub clear_color: [f32; 4],
    /// Default elevation height (in canvas pixels) for `PointLight2D` normal-mapped lighting.
    pub point_light_height: f32,
    /// Default elevation Z component for `DirectionalLight2D` normal-mapped lighting.
    pub directional_light_height: f32,
    /// Normal-map blending strength (`0.0` = flat un-normal-mapped 2D, `1.0` = full normal map).
    pub normal_strength: f32,
    /// Specular highlight intensity for normal-mapped 2D lights.
    pub specular_strength: f32,
    /// Maximum sphere-tracing steps per light ray through the JFA SDF.
    pub max_shadow_steps: u32,
    /// Whether to read back the JFA signed distance buffer in [`Canvas2DGpuOutput`].
    pub readback_sdf: bool,
}

impl Default for Canvas2DGpuConfig {
    fn default() -> Self {
        Self {
            clear_color: [0.05, 0.06, 0.08, 1.0],
            point_light_height: 32.0,
            directional_light_height: 0.65,
            normal_strength: 1.0,
            specular_strength: 0.15,
            max_shadow_steps: 64,
            readback_sdf: false,
        }
    }
}

/// Complete scene submission for [`Canvas2DGpuRenderer::render`].
#[derive(Clone, Debug)]
pub struct Canvas2DGpuInput<'a> {
    pub width: u32,
    pub height: u32,
    pub canvas_bounds: Rect2D,
    pub batcher: &'a CanvasItemBatcher2D,
    pub groups: &'a [CanvasGroup2D],
    pub lightfield: Option<&'a SdfLightField2D>,
    /// Optional per-`texture_id` RGBA8 albedo + tangent-space normal maps.
    pub textures: &'a BTreeMap<u64, Canvas2DSurfaceTexture>,
    /// Optional per-`PointLight2D` height overrides (parallel to `lightfield.point_lights`).
    pub point_light_heights: &'a [f32],
    pub config: Canvas2DGpuConfig,
}

impl<'a> Canvas2DGpuInput<'a> {
    /// Construct a standard 2D GPU render input covering `[0..width, 0..height]`.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        batcher: &'a CanvasItemBatcher2D,
        lightfield: Option<&'a SdfLightField2D>,
        textures: &'a BTreeMap<u64, Canvas2DSurfaceTexture>,
    ) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            canvas_bounds: Rect2D::new(0.0, 0.0, width.max(1) as f32, height.max(1) as f32),
            batcher,
            groups: &[],
            lightfield,
            textures,
            point_light_heights: &[],
            config: Canvas2DGpuConfig::default(),
        }
    }
}

/// Output frame and telemetry produced by [`Canvas2DGpuRenderer::render`].
#[derive(Clone, Debug, PartialEq)]
pub struct Canvas2DGpuOutput {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed `RGBA8` final lit & composited 2D canvas framebuffer.
    pub rgba8: Vec<u8>,
    /// Optional JFA signed distance buffer (`width * height`, canvas units) when `readback_sdf` is set.
    pub sdf_distances: Vec<f32>,
    /// Number of Jump-Flooding passes executed (`0` when no occluders/lights are present).
    pub jfa_passes: u32,
    /// Number of `CanvasGroup2D` offscreen targets rendered & composited.
    pub canvas_groups_composited: u32,
    pub occluder_segments: u32,
    pub telemetry: WgpuFrameTelemetry,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

// ============================================================================
// 2. Internal GPU Uniform & Storage Layouts (16-Byte Aligned for WGSL)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCanvasDrawUniforms {
    /// `[bounds_min_x, bounds_min_y, bounds_width, bounds_height]`
    bounds: [f32; 4],
    /// `[modulate_r, modulate_g, modulate_b, modulate_a]`
    modulate: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuGroupCompositeUniforms {
    modulate: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuOccluderSegment {
    /// `[ax, ay, bx, by]`
    ab: [f32; 4],
    /// `[poly_idx, closed (0/1), cull_mode (0=Disabled,1=CW,2=CCW), 0]`
    meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuJfaUniforms {
    /// `[width, height, segment_count, jump_step]`
    dims_step: [u32; 4],
    /// `[bounds_min_x, bounds_min_y, bounds_size_x, bounds_size_y]`
    bounds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuPointLight2D {
    /// `[pos_x, pos_y, radius, height]`
    pos_radius_height: [f32; 4],
    /// `[r, g, b, energy]`
    color_energy: [f32; 4],
    /// `[shadow_enabled (0/1), shadow_smoothness, 0, 0]`
    shadow_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuDirectionalLight2D {
    /// `[dir_x, dir_y, height, shadow_enabled (0/1)]`
    dir_height_shadow: [f32; 4],
    /// `[r, g, b, energy]`
    color_energy: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCanvasLightUniforms {
    /// `[width, height, point_light_count, dir_light_count]`
    counts: [u32; 4],
    /// `[has_lightfield (0/1), max_shadow_steps, has_occluders (0/1), 0]`
    flags: [u32; 4],
    /// `[bounds_min_x, bounds_min_y, bounds_size_x, bounds_size_y]`
    bounds: [f32; 4],
    /// `[ambient_r, ambient_g, ambient_b, ambient_energy]`
    ambient: [f32; 4],
    /// `[normal_strength, specular_strength, 0, 0]`
    shading: [f32; 4],
}

// ============================================================================
// 3. WGSL Shaders (Canvas Geometry MRT, CanvasGroup Composite, JFA SDF, Lighting)
// ============================================================================

/// 2D CanvasItem MRT shader writing albedo (`@location(0)`) and tangent-space normal (`@location(1)`).
pub const CANVAS2D_GEOMETRY_WGSL: &str = r#"
struct CanvasDrawUniforms {
    bounds: vec4<f32>,
    modulate: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_draw: CanvasDrawUniforms;
@group(0) @binding(1) var t_albedo: texture_2d<f32>;
@group(0) @binding(2) var t_normal: texture_2d<f32>;
@group(0) @binding(3) var s_linear: sampler;

struct VertexIn {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct FragmentOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@vertex
fn vs_canvas2d(in: VertexIn) -> VertexOut {
    let size = max(u_draw.bounds.zw, vec2<f32>(1e-4));
    let rel = (in.position - u_draw.bounds.xy) / size;
    let ndc_x = rel.x * 2.0 - 1.0;
    let ndc_y = 1.0 - rel.y * 2.0;

    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color * u_draw.modulate;
    return out;
}

@fragment
fn fs_canvas2d(in: VertexOut) -> FragmentOut {
    let tex_alb = textureSample(t_albedo, s_linear, in.uv);
    let tex_nrm = textureSample(t_normal, s_linear, in.uv);
    let col = tex_alb * in.color;
    var out: FragmentOut;
    out.albedo = col;
    out.normal = vec4<f32>(tex_nrm.rgb, col.a);
    return out;
}
"#;

/// Fullscreen `CanvasGroup` offscreen composite pass applying group modulation once.
pub const CANVAS2D_GROUP_COMPOSITE_WGSL: &str = r#"
struct GroupCompositeUniforms {
    modulate: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_group: GroupCompositeUniforms;
@group(0) @binding(1) var t_group_albedo: texture_2d<f32>;
@group(0) @binding(2) var t_group_normal: texture_2d<f32>;
@group(0) @binding(3) var s_linear: sampler;

struct FsIn {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@vertex
fn vs_group_composite(@builtin(vertex_index) vid: u32) -> FsIn {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: FsIn;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

@fragment
fn fs_group_composite(in: FsIn) -> FsOut {
    let g_alb = textureSample(t_group_albedo, s_linear, in.uv);
    let g_nrm = textureSample(t_group_normal, s_linear, in.uv);
    // Recover straight RGB from alpha-blended offscreen group buffer so semi-transparent
    // children are not double-multiplied by alpha during single-pass group compositing.
    let straight_rgb = select(vec3<f32>(0.0), g_alb.rgb / max(g_alb.a, 1e-4), g_alb.a > 1e-4);
    let straight_nrm = select(vec3<f32>(0.5, 0.5, 1.0), g_nrm.rgb / max(g_nrm.a, 1e-4), g_nrm.a > 1e-4);
    let eff_alpha = clamp(g_alb.a * u_group.modulate.a, 0.0, 1.0);
    var out: FsOut;
    out.albedo = vec4<f32>(straight_rgb * u_group.modulate.rgb, eff_alpha);
    out.normal = vec4<f32>(straight_nrm, eff_alpha);
    return out;
}
"#;

/// WGSL Jump-Flooding Algorithm (JFA) 2D SDF pipeline:
/// `cs_jfa_seed` -> `log2(N)+1` ping-pong `cs_jfa_step` -> `cs_jfa_finalize`.
pub const CANVAS2D_JFA_SDF_WGSL: &str = r#"
struct OccluderSegment {
    ab: vec4<f32>,
    seg_flags: vec4<u32>, // x: poly_idx, y: closed, z: cull_mode, w: pad
};

struct JfaUniforms {
    dims_step: vec4<u32>, // x: w, y: h, z: segment_count, w: jump_step
    bounds: vec4<f32>,    // xy: min, zw: size
};

@group(0) @binding(0) var<uniform> u_jfa: JfaUniforms;
@group(0) @binding(1) var<storage, read> s_segments: array<OccluderSegment>;
@group(0) @binding(2) var<storage, read> s_seed_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> s_seed_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> s_sdf_out: array<f32>;

fn pixel_world_pos(px: u32, py: u32) -> vec2<f32> {
    let w = f32(max(u_jfa.dims_step.x, 1u));
    let h = f32(max(u_jfa.dims_step.y, 1u));
    let uv = vec2<f32>((f32(px) + 0.5) / w, (f32(py) + 0.5) / h);
    return u_jfa.bounds.xy + uv * u_jfa.bounds.zw;
}

fn closest_point_on_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let ab = b - a;
    let len2 = dot(ab, ab);
    if (len2 <= 1e-8) {
        return a;
    }
    let t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    return a + ab * t;
}

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_jfa.dims_step.x;
    let h = u_jfa.dims_step.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let p = pixel_world_pos(gid.x, gid.y);
    let px_step = max(
        u_jfa.bounds.z / f32(max(w, 1u)),
        u_jfa.bounds.w / f32(max(h, 1u)),
    );
    let seed_band = px_step * 0.9;

    let seg_count = u_jfa.dims_step.z;
    var min_d2 = 1e20;
    var best_pt = vec2<f32>(-1e6, -1e6);
    var inside_mask = 0u;

    for (var i = 0u; i < seg_count; i = i + 1u) {
        let seg = s_segments[i];
        let a = seg.ab.xy;
        let b = seg.ab.zw;
        let cp = closest_point_on_segment(p, a, b);
        let diff = p - cp;
        let d2 = dot(diff, diff);
        if (d2 < min_d2) {
            min_d2 = d2;
            best_pt = cp;
        }
        // Horizontal ray-crossing parity for closed occluder polygons
        if (seg.seg_flags.y != 0u) {
            let cond = (a.y > p.y) != (b.y > p.y);
            if (cond) {
                let x_hit = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
                if (p.x < x_hit) {
                    let bit = 1u << (seg.seg_flags.x & 31u);
                    inside_mask = inside_mask ^ bit;
                }
            }
        }
    }

    let is_inside = inside_mask != 0u;
    let is_boundary = min_d2 <= (seed_band * seed_band);
    if (is_boundary) {
        s_seed_out[idx] = vec4<f32>(best_pt.x, best_pt.y, 1.0, select(0.0, 1.0, is_inside));
    } else if (is_inside) {
        // Interior pixels carry inside=1.0; boundary seeds will propagate exact distance inward too
        s_seed_out[idx] = vec4<f32>(best_pt.x, best_pt.y, 0.0, 1.0);
    } else {
        s_seed_out[idx] = vec4<f32>(-1e6, -1e6, 0.0, 0.0);
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_jfa.dims_step.x;
    let h = u_jfa.dims_step.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let p = pixel_world_pos(gid.x, gid.y);
    let step = i32(max(u_jfa.dims_step.w, 1u));

    let cur = s_seed_in[idx];
    var best_seed = cur.xy;
    var best_valid = cur.z;
    let inside_flag = cur.w;
    var best_d2 = select(1e20, dot(p - cur.xy, p - cur.xy), cur.z > 0.5);

    let iw = i32(w);
    let ih = i32(h);
    let cx = i32(gid.x);
    let cy = i32(gid.y);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy * step;
        if (ny < 0 || ny >= ih) {
            continue;
        }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nx = cx + dx * step;
            if (nx < 0 || nx >= iw) {
                continue;
            }
            let n_idx = u32(ny) * w + u32(nx);
            let cand = s_seed_in[n_idx];
            if (cand.z > 0.5) {
                let diff = p - cand.xy;
                let d2 = dot(diff, diff);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_seed = cand.xy;
                    best_valid = 1.0;
                }
            }
        }
    }

    s_seed_out[idx] = vec4<f32>(best_seed.x, best_seed.y, best_valid, inside_flag);
}

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_jfa.dims_step.x;
    let h = u_jfa.dims_step.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let p = pixel_world_pos(gid.x, gid.y);
    let cur = s_seed_in[idx];
    if (cur.z < 0.5) {
        s_sdf_out[idx] = 1e4;
        return;
    }
    let dist = length(p - cur.xy);
    if (cur.w > 0.5) {
        s_sdf_out[idx] = -max(dist, 0.25);
    } else {
        s_sdf_out[idx] = dist;
    }
}
"#;

/// WGSL 2D Normal-Mapped Lighting + JFA SDF Sphere-Traced Soft Shadow Resolve Compute Shader.
pub const CANVAS2D_LIGHT_RESOLVE_WGSL: &str = r#"
struct GpuPointLight2D {
    pos_radius_height: vec4<f32>,
    color_energy: vec4<f32>,
    shadow_params: vec4<f32>, // x: shadow_enabled, y: shadow_smoothness
};

struct GpuDirectionalLight2D {
    dir_height_shadow: vec4<f32>, // xy: dir, z: height, w: shadow_enabled
    color_energy: vec4<f32>,
};

struct CanvasLightUniforms {
    counts: vec4<u32>,  // x: w, y: h, z: point_lights, w: dir_lights
    flags: vec4<u32>,   // x: has_lightfield, y: max_shadow_steps, z: has_occluders, w: pad
    bounds: vec4<f32>,  // xy: min, zw: size
    ambient: vec4<f32>, // xyz: ambient_color, w: ambient_energy
    shading: vec4<f32>, // x: normal_strength, y: specular_strength
};

@group(0) @binding(0) var<uniform> u_light: CanvasLightUniforms;
@group(0) @binding(1) var t_albedo: texture_2d<f32>;
@group(0) @binding(2) var t_normal: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> s_sdf: array<f32>;
@group(0) @binding(4) var<storage, read> s_point_lights: array<GpuPointLight2D>;
@group(0) @binding(5) var<storage, read> s_dir_lights: array<GpuDirectionalLight2D>;
@group(0) @binding(6) var<storage, read_write> s_out_rgba8: array<u32>;

fn sample_sdf_bilinear(world_p: vec2<f32>) -> f32 {
    let w = u_light.counts.x;
    let h = u_light.counts.y;
    let size = max(u_light.bounds.zw, vec2<f32>(1e-4));
    let uv = (world_p - u_light.bounds.xy) / size;
    let fx = clamp(uv.x * f32(w) - 0.5, 0.0, f32(w - 1u));
    let fy = clamp(uv.y * f32(h) - 0.5, 0.0, f32(h - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let d00 = s_sdf[y0 * w + x0];
    let d10 = s_sdf[y0 * w + x1];
    let d01 = s_sdf[y1 * w + x0];
    let d11 = s_sdf[y1 * w + x1];
    return mix(mix(d00, d10, tx), mix(d01, d11, tx), ty);
}

fn trace_sdf_shadow(origin: vec2<f32>, ray_dir: vec2<f32>, max_dist: f32, smoothness: f32) -> f32 {
    if (u_light.flags.z == 0u || max_dist <= 1e-3) {
        return 1.0;
    }
    let start_d = sample_sdf_bilinear(origin);
    if (start_d < -0.5) {
        return 0.0;
    }

    let steps = max(u_light.flags.y, 16u);
    let px_step = max(
        u_light.bounds.z / f32(max(u_light.counts.x, 1u)),
        u_light.bounds.w / f32(max(u_light.counts.y, 1u)),
    );
    let k = 10.0 / max(smoothness, 0.05);
    var t = max(px_step * 1.25, 0.5);
    var res = 1.0;

    for (var i = 0u; i < steps; i = i + 1u) {
        if (t >= max_dist - px_step * 0.5) {
            break;
        }
        let sample_p = origin + ray_dir * t;
        let d = sample_sdf_bilinear(sample_p);
        if (d <= 0.15 * px_step) {
            return 0.0;
        }
        res = min(res, clamp(k * d / max(t, 1.0), 0.0, 1.0));
        t = t + clamp(d, px_step * 0.6, max_dist);
    }
    return clamp(res, 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_canvas2d_light_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_light.counts.x;
    let h = u_light.counts.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let alb = textureLoad(t_albedo, vec2<i32>(i32(gid.x), i32(gid.y)), 0);

    if (u_light.flags.x == 0u) {
        s_out_rgba8[idx] = pack4x8unorm(clamp(alb, vec4<f32>(0.0), vec4<f32>(1.0)));
        return;
    }

    let nrm_tex = textureLoad(t_normal, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let n_decoded = nrm_tex.rgb * 2.0 - vec3<f32>(1.0);
    let n_len = length(n_decoded);
    let n_unit = select(vec3<f32>(0.0, 0.0, 1.0), n_decoded / max(n_len, 1e-5), n_len > 1e-4);
    let N = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), n_unit, clamp(u_light.shading.x, 0.0, 1.0)));
    let V = vec3<f32>(0.0, 0.0, 1.0);

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let world_p = u_light.bounds.xy + uv * u_light.bounds.zw;

    var diffuse_accum = u_light.ambient.rgb * u_light.ambient.w;
    var spec_accum = vec3<f32>(0.0);

    // 1. PointLight2D (normal-mapped + JFA SDF soft shadows)
    let pl_count = u_light.counts.z;
    for (var i = 0u; i < pl_count; i = i + 1u) {
        let pl = s_point_lights[i];
        let to_light_2d = pl.pos_radius_height.xy - world_p;
        let dist = length(to_light_2d);
        let radius = max(pl.pos_radius_height.z, 1e-3);
        if (dist >= radius) {
            continue;
        }
        let f_atten = 1.0 - dist / radius;
        let atten = f_atten * f_atten * pl.color_energy.w;

        let light_h = max(pl.pos_radius_height.w, 1.0);
        let L = normalize(vec3<f32>(to_light_2d.x, to_light_2d.y, light_h));
        let ndl = max(dot(N, L), 0.0);
        if (ndl <= 1e-5) {
            continue;
        }

        var shadow = 1.0;
        if (pl.shadow_params.x > 0.5 && dist > 1e-3) {
            let ray_dir = to_light_2d / dist;
            shadow = trace_sdf_shadow(world_p, ray_dir, dist, pl.shadow_params.y);
        }

        diffuse_accum = diffuse_accum + pl.color_energy.rgb * atten * ndl * shadow;
        if (u_light.shading.y > 1e-4) {
            let H = normalize(L + V);
            let spec = pow(max(dot(N, H), 0.0), 24.0) * u_light.shading.y;
            spec_accum = spec_accum + pl.color_energy.rgb * atten * spec * shadow;
        }
    }

    // 2. DirectionalLight2D (normal-mapped + JFA SDF shadows)
    let dl_count = u_light.counts.w;
    let max_ray_dist = length(u_light.bounds.zw);
    for (var i = 0u; i < dl_count; i = i + 1u) {
        let dl = s_dir_lights[i];
        let dir2 = dl.dir_height_shadow.xy;
        let dir2_len = length(dir2);
        let ray_to_light = select(vec2<f32>(0.0, -1.0), -dir2 / max(dir2_len, 1e-5), dir2_len > 1e-5);
        let L = normalize(vec3<f32>(ray_to_light.x, ray_to_light.y, max(dl.dir_height_shadow.z, 0.05)));
        let ndl = max(dot(N, L), 0.0);
        if (ndl <= 1e-5) {
            continue;
        }

        var shadow = 1.0;
        if (dl.dir_height_shadow.w > 0.5) {
            shadow = trace_sdf_shadow(world_p, ray_to_light, max_ray_dist, 0.6);
        }
        diffuse_accum = diffuse_accum + dl.color_energy.rgb * dl.color_energy.w * ndl * shadow;
        if (u_light.shading.y > 1e-4) {
            let H = normalize(L + V);
            let spec = pow(max(dot(N, H), 0.0), 24.0) * u_light.shading.y;
            spec_accum = spec_accum + dl.color_energy.rgb * dl.color_energy.w * spec * shadow;
        }
    }

    let lit_rgb = alb.rgb * diffuse_accum + spec_accum * alb.a;
    let final_col = vec4<f32>(clamp(lit_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alb.a, 0.0, 1.0));
    s_out_rgba8[idx] = pack4x8unorm(final_col);
}
"#;

// ============================================================================
// 4. Canvas2DGpuRenderer Hardware & Fallback Implementation
// ============================================================================

#[derive(Debug)]
struct Canvas2DGpuPipelines {
    draw_bgl: wgpu::BindGroupLayout,
    draw_pipeline: wgpu::RenderPipeline,
    group_bgl: wgpu::BindGroupLayout,
    group_pipelines: [wgpu::RenderPipeline; 4],
    jfa_bgl: wgpu::BindGroupLayout,
    jfa_seed_pipeline: wgpu::ComputePipeline,
    jfa_step_pipeline: wgpu::ComputePipeline,
    jfa_finalize_pipeline: wgpu::ComputePipeline,
    light_bgl: wgpu::BindGroupLayout,
    light_resolve_pipeline: wgpu::ComputePipeline,
    linear_sampler: wgpu::Sampler,
    _default_white_tex: wgpu::Texture,
    _default_flat_normal_tex: wgpu::Texture,
    default_alb_view: wgpu::TextureView,
    default_nrm_view: wgpu::TextureView,
}

#[derive(Debug)]
struct CachedUserTex2D {
    alb_tex: wgpu::Texture,
    alb_view: wgpu::TextureView,
    alb_dims: (u32, u32),
    alb_hash: u64,
    nrm_tex: wgpu::Texture,
    nrm_view: wgpu::TextureView,
    nrm_dims: (u32, u32),
    nrm_hash: u64,
    draw_bg: Option<(wgpu::BindGroup, u64)>,
}

#[derive(Debug, Default)]
struct Canvas2DGpuCache {
    pool: GpuBufferPool,
    user_textures: BTreeMap<u64, CachedUserTex2D>,
    extra_metrics: GpuAllocMetrics,
    packed_verts: Vec<CanvasVertex2D>,
    packed_indices: Vec<u32>,
    group_u_bytes: Vec<u8>,
    jfa_u_bytes: Vec<u8>,
    jump_steps: Vec<u32>,
    segments: Vec<GpuOccluderSegment>,
    gpu_pl: Vec<GpuPointLight2D>,
    gpu_dl: Vec<GpuDirectionalLight2D>,
}

/// Hardware `wgpu 30` 2D Canvas Renderer mirroring Godot 4's `RendererCanvasRenderRD`.
///
/// Compiles and caches all 2D MRT geometry, `CanvasGroup` composite, Jump-Flooding SDF,
/// and normal-mapped 2D lighting pipelines plus resize-on-demand render targets, buffers,
/// and bind groups so steady-state frames perform **0 GPU texture/buffer/bind-group allocations**.
#[derive(Debug)]
pub struct Canvas2DGpuRenderer {
    pipelines: Option<Canvas2DGpuPipelines>,
    cache: Mutex<Canvas2DGpuCache>,
}

impl Canvas2DGpuRenderer {
    /// Initialize GPU 2D pipelines on `render_device` (using optional native `PipelineCache`).
    pub fn new(
        render_device: Option<&WgpuRenderDevice>,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, RenderHardwareError> {
        let Some((device, queue)) = render_device.and_then(|d| d.device().zip(d.queue())) else {
            return Ok(Self {
                pipelines: None,
                cache: Mutex::new(Canvas2DGpuCache::default()),
            });
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let frag = wgpu::ShaderStages::FRAGMENT;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let cs = wgpu::ShaderStages::COMPUTE;
        let tex_f = |b, vis, filt| {
            bgl_texture(
                b,
                vis,
                wgpu::TextureSampleType::Float { filterable: filt },
                wgpu::TextureViewDimension::D2,
            )
        };
        let samp_f = |b, vis| bgl_sampler(b, vis, wgpu::SamplerBindingType::Filtering);
        let u_ro = wgpu::BufferBindingType::Uniform;
        let s_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let s_rw = wgpu::BufferBindingType::Storage { read_only: false };

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canvas2d_draw_bgl"),
            entries: &[
                bgl_buffer(0, vf, u_ro),
                tex_f(1, frag, true),
                tex_f(2, frag, true),
                samp_f(3, frag),
            ],
        });
        let draw_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("canvas2d_geometry_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CANVAS2D_GEOMETRY_WGSL.into()),
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("canvas2d_draw_pl"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let v_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 2,
            },
        ];
        let alpha_target = |blend| {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let draw_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("canvas2d_mrt_pipeline"),
            layout: Some(&draw_pl),
            vertex: wgpu::VertexState {
                module: &draw_sm,
                entry_point: Some("vs_canvas2d"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<CanvasVertex2D>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &v_attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &draw_sm,
                entry_point: Some("fs_canvas2d"),
                compilation_options: Default::default(),
                targets: &[
                    alpha_target(wgpu::BlendState::ALPHA_BLENDING),
                    alpha_target(wgpu::BlendState::ALPHA_BLENDING),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache,
        });

        let group_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canvas2d_group_bgl"),
            entries: &[
                bgl_uniform_dynamic(
                    0,
                    frag,
                    std::mem::size_of::<GpuGroupCompositeUniforms>() as u64,
                ),
                tex_f(1, frag, true),
                tex_f(2, frag, true),
                samp_f(3, frag),
            ],
        });
        let group_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("canvas2d_group_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CANVAS2D_GROUP_COMPOSITE_WGSL.into()),
        });
        let group_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("canvas2d_group_pl"),
            bind_group_layouts: &[Some(&group_bgl)],
            immediate_size: 0,
        });
        let group_modes = [
            ("canvas2d_group_mix", CanvasGroupBlendMode::Mix),
            ("canvas2d_group_add", CanvasGroupBlendMode::Add),
            ("canvas2d_group_mul", CanvasGroupBlendMode::Multiply),
            ("canvas2d_group_premul", CanvasGroupBlendMode::PremulAlpha),
        ];
        let group_pipelines = group_modes.map(|(label, mode)| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&group_pl),
                vertex: wgpu::VertexState {
                    module: &group_sm,
                    entry_point: Some("vs_group_composite"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &group_sm,
                    entry_point: Some("fs_group_composite"),
                    compilation_options: Default::default(),
                    targets: &[
                        alpha_target(mode.to_wgpu_blend()),
                        alpha_target(wgpu::BlendState::ALPHA_BLENDING),
                    ],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: pipeline_cache,
            })
        });

        use ComputeBinding as CB;
        let jfa_bgl = create_compute_bgl(
            device,
            "canvas2d_jfa_bgl",
            &[
                CB::UniformDynamic(std::mem::size_of::<GpuJfaUniforms>() as u64),
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let mut jfa_pipes = create_compute_pipelines(
            device,
            "canvas2d_jfa_sdf_wgsl",
            CANVAS2D_JFA_SDF_WGSL,
            &jfa_bgl,
            &["cs_jfa_seed", "cs_jfa_step", "cs_jfa_finalize"],
            pipeline_cache,
        );
        let jfa_finalize_pipeline = jfa_pipes.pop().expect("jfa_fin");
        let jfa_step_pipeline = jfa_pipes.pop().expect("jfa_step");
        let jfa_seed_pipeline = jfa_pipes.pop().expect("jfa_seed");

        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canvas2d_light_bgl"),
            entries: &[
                bgl_buffer(0, cs, u_ro),
                tex_f(1, cs, false),
                tex_f(2, cs, false),
                bgl_buffer(3, cs, s_ro),
                bgl_buffer(4, cs, s_ro),
                bgl_buffer(5, cs, s_ro),
                bgl_buffer(6, cs, s_rw),
            ],
        });
        let light_resolve_pipeline = create_compute_pipelines(
            device,
            "canvas2d_light_resolve_wgsl",
            CANVAS2D_LIGHT_RESOLVE_WGSL,
            &light_bgl,
            &["cs_canvas2d_light_resolve"],
            pipeline_cache,
        )
        .pop()
        .expect("light_resolve");

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(RenderHardwareError::ShaderCompilation(format!(
                "Canvas2DGpuRenderer pipeline compilation failed: {err}"
            )));
        }

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("canvas2d_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let default_white_tex = upload_rgba8_texture(
            device,
            queue,
            "canvas2d_white_1x1",
            1,
            1,
            &[255, 255, 255, 255],
        );
        let default_flat_normal_tex = upload_rgba8_texture(
            device,
            queue,
            "canvas2d_flat_normal_1x1",
            1,
            1,
            &[128, 128, 255, 255],
        );
        let default_alb_view = default_white_tex.create_view(&Default::default());
        let default_nrm_view = default_flat_normal_tex.create_view(&Default::default());

        Ok(Self {
            pipelines: Some(Canvas2DGpuPipelines {
                draw_bgl,
                draw_pipeline,
                group_bgl,
                group_pipelines,
                jfa_bgl,
                jfa_seed_pipeline,
                jfa_step_pipeline,
                jfa_finalize_pipeline,
                light_bgl,
                light_resolve_pipeline,
                linear_sampler,
                _default_white_tex: default_white_tex,
                _default_flat_normal_tex: default_flat_normal_tex,
                default_alb_view,
                default_nrm_view,
            }),
            cache: Mutex::new(Canvas2DGpuCache::default()),
        })
    }

    /// Whether hardware GPU acceleration is active for 2D rendering.
    #[must_use]
    pub fn is_hardware_accelerated(&self) -> bool {
        self.pipelines.is_some()
    }

    /// Cumulative GPU texture/buffer/bind-group allocation & reuse metrics for steady-state verification.
    #[must_use]
    pub fn gpu_alloc_metrics(&self) -> GpuAllocMetrics {
        self.cache
            .lock()
            .map(|c| c.pool.metrics().add(c.extra_metrics))
            .unwrap_or_default()
    }

    /// Render the complete 2D scene: MRT CanvasItem batches + `CanvasGroup` offscreen composites
    /// + WGSL Jump-Flooding 2D SDF + Normal-Mapped `PointLight2D`/`DirectionalLight2D` shadows.
    pub fn render(
        &self,
        render_device: Option<&WgpuRenderDevice>,
        input: &Canvas2DGpuInput<'_>,
    ) -> Result<Canvas2DGpuOutput, RenderHardwareError> {
        let t0 = Instant::now();
        let w = input.width.max(1);
        let h = input.height.max(1);

        let (Some(pipes), Some((device, queue))) = (
            self.pipelines.as_ref(),
            render_device.and_then(|d| d.device().zip(d.queue())),
        ) else {
            return Ok(render_canvas2d_cpu_fallback(input, t0));
        };

        let mut cache_guard = self
            .cache
            .lock()
            .map_err(|_| RenderHardwareError::Execution("Canvas2DGpuCache lock poisoned".into()))?;
        let cache = &mut *cache_guard;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let main_batches = input.batcher.build_batches();

        // 1. Ensure draw uniforms & default draw bind group (cached by buffer generation)
        let bounds_arr = [
            input.canvas_bounds.min.x,
            input.canvas_bounds.min.y,
            input.canvas_bounds.width().max(1e-4),
            input.canvas_bounds.height().max(1e-4),
        ];
        let draw_u = GpuCanvasDrawUniforms {
            bounds: bounds_arr,
            modulate: [1.0, 1.0, 1.0, 1.0],
        };
        cache.pool.write_pod(
            device,
            queue,
            "c2d_draw_u",
            &draw_u,
            wgpu::BufferUsages::UNIFORM,
        );
        let draw_u_gen = cache.pool.generation_hash(&["c2d_draw_u"], &[], &[]);
        let _ = cache
            .pool
            .ensure_bind_group_with("c2d_default_draw_bg", draw_u_gen, |v| {
                make_draw_bg(
                    device,
                    &pipes.draw_bgl,
                    v.buf("c2d_draw_u"),
                    &pipes.default_alb_view,
                    &pipes.default_nrm_view,
                    &pipes.linear_sampler,
                )
            });

        // 2. Sync user textures in-place (0 allocations when dimensions match, 0 uploads when content matches)
        for (&tex_id, tex_data) in input.textures {
            let (tw, th) = (tex_data.width.max(1), tex_data.height.max(1));
            let expected = (tw as usize) * (th as usize) * 4;
            let (alb_dims, alb_bytes): ((u32, u32), &[u8]) =
                if tex_data.albedo_rgba8.len() >= expected {
                    ((tw, th), &tex_data.albedo_rgba8[..expected])
                } else {
                    ((1, 1), &[255, 255, 255, 255])
                };
            let (nrm_dims, nrm_bytes): ((u32, u32), &[u8]) =
                if tex_data.normal_rgba8.len() >= expected {
                    ((tw, th), &tex_data.normal_rgba8[..expected])
                } else {
                    ((1, 1), &[128, 128, 255, 255])
                };
            let alb_hash = fnv1a_bytes(alb_bytes);
            let nrm_hash = fnv1a_bytes(nrm_bytes);

            let extra = &mut cache.extra_metrics;
            let entry = cache.user_textures.entry(tex_id).or_insert_with(|| {
                let alb_tex = upload_rgba8_texture(
                    device,
                    queue,
                    "canvas2d_user_albedo",
                    alb_dims.0,
                    alb_dims.1,
                    alb_bytes,
                );
                let nrm_tex = upload_rgba8_texture(
                    device,
                    queue,
                    "canvas2d_user_normal",
                    nrm_dims.0,
                    nrm_dims.1,
                    nrm_bytes,
                );
                let alb_view = alb_tex.create_view(&Default::default());
                let nrm_view = nrm_tex.create_view(&Default::default());
                extra.textures_created += 2;
                CachedUserTex2D {
                    alb_tex,
                    alb_view,
                    alb_dims,
                    alb_hash,
                    nrm_tex,
                    nrm_view,
                    nrm_dims,
                    nrm_hash,
                    draw_bg: None,
                }
            });
            let mut tex_rebuilt = false;
            if entry.alb_dims != alb_dims {
                entry.alb_tex = upload_rgba8_texture(
                    device,
                    queue,
                    "canvas2d_user_albedo",
                    alb_dims.0,
                    alb_dims.1,
                    alb_bytes,
                );
                entry.alb_view = entry.alb_tex.create_view(&Default::default());
                entry.alb_dims = alb_dims;
                entry.alb_hash = alb_hash;
                extra.textures_created += 1;
                tex_rebuilt = true;
            } else if entry.alb_hash != alb_hash {
                write_texture_2d(
                    queue,
                    &entry.alb_tex,
                    0,
                    0,
                    alb_dims.0,
                    alb_dims.1,
                    alb_dims.0 * 4,
                    alb_bytes,
                );
                entry.alb_hash = alb_hash;
                extra.texture_reuses += 1;
            } else {
                extra.texture_reuses += 1;
            }
            if entry.nrm_dims != nrm_dims {
                entry.nrm_tex = upload_rgba8_texture(
                    device,
                    queue,
                    "canvas2d_user_normal",
                    nrm_dims.0,
                    nrm_dims.1,
                    nrm_bytes,
                );
                entry.nrm_view = entry.nrm_tex.create_view(&Default::default());
                entry.nrm_dims = nrm_dims;
                entry.nrm_hash = nrm_hash;
                extra.textures_created += 1;
                tex_rebuilt = true;
            } else if entry.nrm_hash != nrm_hash {
                write_texture_2d(
                    queue,
                    &entry.nrm_tex,
                    0,
                    0,
                    nrm_dims.0,
                    nrm_dims.1,
                    nrm_dims.0 * 4,
                    nrm_bytes,
                );
                entry.nrm_hash = nrm_hash;
                extra.texture_reuses += 1;
            } else {
                extra.texture_reuses += 1;
            }
            let bg_valid = !tex_rebuilt
                && entry
                    .draw_bg
                    .as_ref()
                    .is_some_and(|(_, g)| *g == draw_u_gen);
            if bg_valid {
                extra.bind_group_reuses += 1;
            } else {
                let bg = make_draw_bg(
                    device,
                    &pipes.draw_bgl,
                    cache.pool.buffer("c2d_draw_u"),
                    &entry.alb_view,
                    &entry.nrm_view,
                    &pipes.linear_sampler,
                );
                entry.draw_bg = Some((bg, draw_u_gen));
                extra.bind_groups_created += 1;
            }
        }

        // 3. Resize-on-demand main & group offscreen MRT targets
        let rt_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        cache.pool.ensure_texture_2d(
            device,
            "c2d_main_albedo",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            rt_usage,
        );
        cache.pool.ensure_texture_2d(
            device,
            "c2d_main_normal",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            rt_usage,
        );

        // 4. Z-sort draw events and pack ALL batch geometry + CanvasGroup uniforms into single grow-only buffers
        struct BatchSlice {
            v_start: u64,
            v_end: u64,
            i_start: u64,
            i_end: u64,
            index_count: u32,
            texture_id: Option<u64>,
        }
        enum PlannedEvent {
            Batch(BatchSlice),
            Group {
                slices: Vec<BatchSlice>,
                dyn_offset: u32,
                blend_mode: CanvasGroupBlendMode,
            },
        }

        enum RawEv<'a> {
            Batch(&'a CanvasBatch2D),
            Group(&'a CanvasGroup2D),
        }
        let mut raw_events: Vec<(i32, u8, RawEv<'_>)> =
            Vec::with_capacity(main_batches.len() + input.groups.len());
        for b in &main_batches {
            raw_events.push((b.z_index, 0, RawEv::Batch(b)));
        }
        for g in input.groups {
            raw_events.push((g.z_index, 1, RawEv::Group(g)));
        }
        raw_events.sort_by_key(|(z, ord, _)| (*z, *ord));

        let ubo_align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let v_stride = std::mem::size_of::<CanvasVertex2D>() as u64;
        let i_stride = std::mem::size_of::<u32>() as u64;
        cache.packed_verts.clear();
        cache.packed_indices.clear();
        cache.group_u_bytes.clear();

        let mut planned: Vec<PlannedEvent> = Vec::with_capacity(raw_events.len());
        let mut has_groups = false;
        let mut group_slot = 0usize;

        let push_batch = |batch: &CanvasBatch2D,
                          verts: &mut Vec<CanvasVertex2D>,
                          idxs: &mut Vec<u32>|
         -> Option<BatchSlice> {
            if batch.vertices.is_empty() || batch.indices.is_empty() {
                return None;
            }
            let v_start = (verts.len() as u64) * v_stride;
            verts.extend_from_slice(&batch.vertices);
            let v_end = (verts.len() as u64) * v_stride;
            let i_start = (idxs.len() as u64) * i_stride;
            idxs.extend_from_slice(&batch.indices);
            let i_end = (idxs.len() as u64) * i_stride;
            Some(BatchSlice {
                v_start,
                v_end,
                i_start,
                i_end,
                index_count: batch.indices.len() as u32,
                texture_id: batch.texture_id,
            })
        };

        for (_, _, ev) in raw_events {
            match ev {
                RawEv::Batch(b) => {
                    if let Some(s) =
                        push_batch(b, &mut cache.packed_verts, &mut cache.packed_indices)
                    {
                        planned.push(PlannedEvent::Batch(s));
                    }
                }
                RawEv::Group(g) => {
                    let g_batches = g.batcher.build_batches();
                    let slices: Vec<BatchSlice> = g_batches
                        .iter()
                        .filter_map(|b| {
                            push_batch(b, &mut cache.packed_verts, &mut cache.packed_indices)
                        })
                        .collect();
                    if slices.is_empty() {
                        continue;
                    }
                    has_groups = true;
                    let off = group_slot * ubo_align;
                    cache.group_u_bytes.resize(off + ubo_align, 0);
                    let comp_u = GpuGroupCompositeUniforms {
                        modulate: g.modulate,
                    };
                    let raw = bytemuck::bytes_of(&comp_u);
                    cache.group_u_bytes[off..off + raw.len()].copy_from_slice(raw);
                    group_slot += 1;
                    planned.push(PlannedEvent::Group {
                        slices,
                        dyn_offset: off as u32,
                        blend_mode: g.blend_mode,
                    });
                }
            }
        }

        if !cache.packed_verts.is_empty() {
            let verts = &cache.packed_verts;
            cache
                .pool
                .write_slice(device, queue, "c2d_vb", verts, wgpu::BufferUsages::VERTEX);
            let idxs = &cache.packed_indices;
            cache
                .pool
                .write_slice(device, queue, "c2d_ib", idxs, wgpu::BufferUsages::INDEX);
        }
        if has_groups {
            cache.pool.ensure_texture_2d(
                device,
                "c2d_grp_albedo",
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm,
                rt_usage,
            );
            cache.pool.ensure_texture_2d(
                device,
                "c2d_grp_normal",
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm,
                rt_usage,
            );
            let g_bytes = &cache.group_u_bytes;
            cache.pool.write_bytes(
                device,
                queue,
                "c2d_group_u",
                g_bytes,
                wgpu::BufferUsages::UNIFORM,
            );
            let g_gen = cache.pool.generation_hash(
                &["c2d_group_u"],
                &["c2d_grp_albedo", "c2d_grp_normal"],
                &[],
            );
            let _ = cache
                .pool
                .ensure_bind_group_with("c2d_group_comp_bg", g_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("canvas2d_group_comp_bg"),
                        layout: &pipes.group_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: v.buf("c2d_group_u"),
                                    offset: 0,
                                    size: wgpu::BufferSize::new(std::mem::size_of::<
                                        GpuGroupCompositeUniforms,
                                    >(
                                    )
                                        as u64),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    v.tex_view("c2d_grp_albedo"),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    v.tex_view("c2d_grp_normal"),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(&pipes.linear_sampler),
                            },
                        ],
                    })
                });
        }

        // 5. Prepare JFA SDF + 2D Light Resolve pooled buffers & cached bind groups
        pack_occluder_segments_into(input.lightfield, &mut cache.segments);
        let seg_count = cache.segments.len() as u32;
        let pixel_count = (w as usize) * (h as usize);
        let sdf_bytes = (pixel_count * std::mem::size_of::<f32>()).max(16) as u64;
        let seed_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()).max(16) as u64;

        let dummy_seg = [GpuOccluderSegment::default()];
        let seg_slice = if cache.segments.is_empty() {
            &dummy_seg[..]
        } else {
            &cache.segments
        };
        cache.pool.write_slice(
            device,
            queue,
            "c2d_jfa_seg",
            seg_slice,
            wgpu::BufferUsages::STORAGE,
        );
        cache.pool.ensure_storage(
            device,
            "c2d_jfa_seed_a",
            seed_bytes,
            wgpu::BufferUsages::empty(),
        );
        cache.pool.ensure_storage(
            device,
            "c2d_jfa_seed_b",
            seed_bytes,
            wgpu::BufferUsages::empty(),
        );
        cache.pool.ensure_storage(
            device,
            "c2d_jfa_sdf",
            sdf_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let run_jfa = seg_count > 0 || input.config.readback_sdf;
        let mut jfa_passes = 0u32;
        if run_jfa {
            cache.jump_steps.clear();
            let mut step = w.max(h).max(2).next_power_of_two() / 2;
            while step >= 1 {
                cache.jump_steps.push(step);
                step /= 2;
            }
            cache.jump_steps.push(1); // JFA+1 refinement

            // Slot 0 = seed/finalize (jump=0), slots 1..=steps = jump steps
            let total_slots = 1 + cache.jump_steps.len();
            cache.jfa_u_bytes.clear();
            cache.jfa_u_bytes.resize(total_slots * ubo_align, 0);
            let jfa_sz = std::mem::size_of::<GpuJfaUniforms>();
            let seed_u = GpuJfaUniforms {
                dims_step: [w, h, seg_count, 0],
                bounds: bounds_arr,
            };
            cache.jfa_u_bytes[..jfa_sz].copy_from_slice(bytemuck::bytes_of(&seed_u));
            for (idx, &jump) in cache.jump_steps.iter().enumerate() {
                let u = GpuJfaUniforms {
                    dims_step: [w, h, seg_count, jump],
                    bounds: bounds_arr,
                };
                let off = (idx + 1) * ubo_align;
                cache.jfa_u_bytes[off..off + jfa_sz].copy_from_slice(bytemuck::bytes_of(&u));
            }
            let jfa_bytes = &cache.jfa_u_bytes;
            cache.pool.write_bytes(
                device,
                queue,
                "c2d_jfa_u",
                jfa_bytes,
                wgpu::BufferUsages::UNIFORM,
            );

            let jfa_gen = cache.pool.generation_hash(
                &[
                    "c2d_jfa_u",
                    "c2d_jfa_seg",
                    "c2d_jfa_seed_a",
                    "c2d_jfa_seed_b",
                    "c2d_jfa_sdf",
                ],
                &[],
                &[],
            );
            let make_jfa_bg =
                |v: &crate::gpu_scratch::GpuPoolViews<'_>, in_k: &str, out_k: &str, lbl: &str| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(lbl),
                        layout: &pipes.jfa_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: v.buf("c2d_jfa_u"),
                                    offset: 0,
                                    size: wgpu::BufferSize::new(jfa_sz as u64),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: v.buf("c2d_jfa_seg").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: v.buf(in_k).as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: v.buf(out_k).as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: v.buf("c2d_jfa_sdf").as_entire_binding(),
                            },
                        ],
                    })
                };
            let _ = cache
                .pool
                .ensure_bind_group_with("c2d_jfa_bg_b2a", jfa_gen, |v| {
                    make_jfa_bg(v, "c2d_jfa_seed_b", "c2d_jfa_seed_a", "canvas2d_jfa_bg_b2a")
                });
            let _ = cache
                .pool
                .ensure_bind_group_with("c2d_jfa_bg_a2b", jfa_gen, |v| {
                    make_jfa_bg(v, "c2d_jfa_seed_a", "c2d_jfa_seed_b", "canvas2d_jfa_bg_a2b")
                });
        }

        let ambient = pack_lights_2d_into(
            input.lightfield,
            input.point_light_heights,
            input.config.point_light_height,
            input.config.directional_light_height,
            &mut cache.gpu_pl,
            &mut cache.gpu_dl,
        );
        let dummy_pl = [GpuPointLight2D::default()];
        let dummy_dl = [GpuDirectionalLight2D::default()];
        let pl_slice = if cache.gpu_pl.is_empty() {
            &dummy_pl[..]
        } else {
            &cache.gpu_pl
        };
        let dl_slice = if cache.gpu_dl.is_empty() {
            &dummy_dl[..]
        } else {
            &cache.gpu_dl
        };
        let light_u = GpuCanvasLightUniforms {
            counts: [w, h, cache.gpu_pl.len() as u32, cache.gpu_dl.len() as u32],
            flags: [
                u32::from(input.lightfield.is_some()),
                input.config.max_shadow_steps.clamp(16, 128),
                u32::from(seg_count > 0),
                0,
            ],
            bounds: bounds_arr,
            ambient,
            shading: [
                input.config.normal_strength.clamp(0.0, 1.0),
                input.config.specular_strength.max(0.0),
                0.0,
                0.0,
            ],
        };
        let out_bytes = (pixel_count * 4).max(16) as u64;
        cache.pool.write_slice(
            device,
            queue,
            "c2d_pl",
            pl_slice,
            wgpu::BufferUsages::STORAGE,
        );
        cache.pool.write_slice(
            device,
            queue,
            "c2d_dl",
            dl_slice,
            wgpu::BufferUsages::STORAGE,
        );
        cache.pool.write_pod(
            device,
            queue,
            "c2d_light_u",
            &light_u,
            wgpu::BufferUsages::UNIFORM,
        );
        cache
            .pool
            .ensure_storage(device, "c2d_out", out_bytes, wgpu::BufferUsages::COPY_SRC);
        cache
            .pool
            .ensure_readback(device, "c2d_out_staging", out_bytes);
        if input.config.readback_sdf {
            cache
                .pool
                .ensure_readback(device, "c2d_sdf_staging", sdf_bytes);
        }

        let light_gen = cache.pool.generation_hash(
            &["c2d_light_u", "c2d_jfa_sdf", "c2d_pl", "c2d_dl", "c2d_out"],
            &["c2d_main_albedo", "c2d_main_normal"],
            &[],
        );
        let _ = cache
            .pool
            .ensure_bind_group_with("c2d_light_bg", light_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("canvas2d_light_bg"),
                    layout: &pipes.light_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("c2d_light_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                v.tex_view("c2d_main_albedo"),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                v.tex_view("c2d_main_normal"),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("c2d_jfa_sdf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("c2d_pl").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("c2d_dl").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("c2d_out").as_entire_binding(),
                        },
                    ],
                })
            });

        // 6. Encode single command buffer for MRT batches, CanvasGroups, JFA SDF, Light Resolve, and staging copies
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("canvas2d_gpu_encoder"),
        });
        let main_alb_view = &cache.pool.texture("c2d_main_albedo").view;
        let main_nrm_view = &cache.pool.texture("c2d_main_normal").view;
        let clear_col = wgpu::Color {
            r: f64::from(input.config.clear_color[0]),
            g: f64::from(input.config.clear_color[1]),
            b: f64::from(input.config.clear_color[2]),
            a: f64::from(input.config.clear_color[3]),
        };
        let flat_nrm = wgpu::Color {
            r: 0.5,
            g: 0.5,
            b: 1.0,
            a: 1.0,
        };

        let mut draw_calls = 0u32;
        let mut triangles = 0u32;
        let mut groups_composited = 0u32;

        // Always clear main MRT first (and batch any leading main batches into the clear pass!)
        let default_draw_bg = cache.pool.bind_group("c2d_default_draw_bg");
        let draw_bg_for = |tex_id: Option<u64>| -> &wgpu::BindGroup {
            tex_id
                .and_then(|id| cache.user_textures.get(&id))
                .and_then(|t| t.draw_bg.as_ref().map(|(bg, _)| bg))
                .unwrap_or(default_draw_bg)
        };

        let mut ev_idx = 0usize;
        {
            let mut rpass = begin_canvas2d_mrt_pass(
                &mut encoder,
                "canvas2d_main_clear_pass",
                main_alb_view,
                main_nrm_view,
                wgpu::LoadOp::Clear(clear_col),
                wgpu::LoadOp::Clear(flat_nrm),
            );
            if !cache.packed_verts.is_empty() {
                let (vb, ib) = (cache.pool.buffer("c2d_vb"), cache.pool.buffer("c2d_ib"));
                rpass.set_pipeline(&pipes.draw_pipeline);
                while let Some(PlannedEvent::Batch(s)) = planned.get(ev_idx) {
                    rpass.set_bind_group(0, draw_bg_for(s.texture_id), &[]);
                    rpass.set_vertex_buffer(0, vb.slice(s.v_start..s.v_end));
                    rpass.set_index_buffer(ib.slice(s.i_start..s.i_end), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..s.index_count, 0, 0..1);
                    draw_calls += 1;
                    triangles += s.index_count / 3;
                    ev_idx += 1;
                }
            }
        }

        while ev_idx < planned.len() {
            match &planned[ev_idx] {
                PlannedEvent::Batch(_) => {
                    let (vb, ib) = (cache.pool.buffer("c2d_vb"), cache.pool.buffer("c2d_ib"));
                    let mut rpass = begin_canvas2d_mrt_pass(
                        &mut encoder,
                        "canvas2d_main_batch_pass",
                        main_alb_view,
                        main_nrm_view,
                        wgpu::LoadOp::Load,
                        wgpu::LoadOp::Load,
                    );
                    rpass.set_pipeline(&pipes.draw_pipeline);
                    while let Some(PlannedEvent::Batch(s)) = planned.get(ev_idx) {
                        rpass.set_bind_group(0, draw_bg_for(s.texture_id), &[]);
                        rpass.set_vertex_buffer(0, vb.slice(s.v_start..s.v_end));
                        rpass.set_index_buffer(
                            ib.slice(s.i_start..s.i_end),
                            wgpu::IndexFormat::Uint32,
                        );
                        rpass.draw_indexed(0..s.index_count, 0, 0..1);
                        draw_calls += 1;
                        triangles += s.index_count / 3;
                        ev_idx += 1;
                    }
                }
                PlannedEvent::Group {
                    slices,
                    dyn_offset,
                    blend_mode,
                } => {
                    let (vb, ib) = (cache.pool.buffer("c2d_vb"), cache.pool.buffer("c2d_ib"));
                    let grp_alb_view = &cache.pool.texture("c2d_grp_albedo").view;
                    let grp_nrm_view = &cache.pool.texture("c2d_grp_normal").view;
                    {
                        let mut gpass = begin_canvas2d_mrt_pass(
                            &mut encoder,
                            "canvas2d_group_offscreen_pass",
                            grp_alb_view,
                            grp_nrm_view,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.5,
                                g: 0.5,
                                b: 1.0,
                                a: 0.0,
                            }),
                        );
                        gpass.set_pipeline(&pipes.draw_pipeline);
                        for s in slices {
                            gpass.set_bind_group(0, draw_bg_for(s.texture_id), &[]);
                            gpass.set_vertex_buffer(0, vb.slice(s.v_start..s.v_end));
                            gpass.set_index_buffer(
                                ib.slice(s.i_start..s.i_end),
                                wgpu::IndexFormat::Uint32,
                            );
                            gpass.draw_indexed(0..s.index_count, 0, 0..1);
                            draw_calls += 1;
                            triangles += s.index_count / 3;
                        }
                    }
                    let pipe_idx = match blend_mode {
                        CanvasGroupBlendMode::Mix => 0,
                        CanvasGroupBlendMode::Add => 1,
                        CanvasGroupBlendMode::Multiply => 2,
                        CanvasGroupBlendMode::PremulAlpha => 3,
                    };
                    {
                        let mut cpass = begin_canvas2d_mrt_pass(
                            &mut encoder,
                            "canvas2d_group_composite_pass",
                            main_alb_view,
                            main_nrm_view,
                            wgpu::LoadOp::Load,
                            wgpu::LoadOp::Load,
                        );
                        cpass.set_pipeline(&pipes.group_pipelines[pipe_idx]);
                        cpass.set_bind_group(
                            0,
                            cache.pool.bind_group("c2d_group_comp_bg"),
                            &[*dyn_offset],
                        );
                        cpass.draw(0..3, 0..1);
                        draw_calls += 1;
                        groups_composited += 1;
                    }
                    ev_idx += 1;
                }
            }
        }

        let (wg_x, wg_y) = (w.div_ceil(8), h.div_ceil(8));
        if run_jfa {
            let bg_b2a = cache.pool.bind_group("c2d_jfa_bg_b2a");
            let bg_a2b = cache.pool.bind_group("c2d_jfa_bg_a2b");
            let dispatch_jfa = |enc: &mut wgpu::CommandEncoder,
                                lbl: &str,
                                pipe: &wgpu::ComputePipeline,
                                bg: &wgpu::BindGroup,
                                off: u32| {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(lbl),
                    timestamp_writes: None,
                });
                cp.set_pipeline(pipe);
                cp.set_bind_group(0, bg, &[off]);
                cp.dispatch_workgroups(wg_x, wg_y, 1);
            };
            dispatch_jfa(
                &mut encoder,
                "canvas2d_jfa_seed_pass",
                &pipes.jfa_seed_pipeline,
                bg_b2a,
                0,
            );
            let mut read_a = true;
            for step_idx in 0..cache.jump_steps.len() {
                let bg = if read_a { bg_a2b } else { bg_b2a };
                dispatch_jfa(
                    &mut encoder,
                    "canvas2d_jfa_step_pass",
                    &pipes.jfa_step_pipeline,
                    bg,
                    ((step_idx + 1) * ubo_align) as u32,
                );
                read_a = !read_a;
                jfa_passes += 1;
            }
            let fin_bg = if read_a { bg_a2b } else { bg_b2a };
            dispatch_jfa(
                &mut encoder,
                "canvas2d_jfa_finalize_pass",
                &pipes.jfa_finalize_pipeline,
                fin_bg,
                0,
            );
        }

        encode_compute_pass(
            &mut encoder,
            "canvas2d_light_resolve_pass",
            &pipes.light_resolve_pipeline,
            &[cache.pool.bind_group("c2d_light_bg")],
            [wg_x, wg_y, 1],
        );

        encoder.copy_buffer_to_buffer(
            cache.pool.buffer("c2d_out"),
            0,
            cache.pool.buffer("c2d_out_staging"),
            0,
            out_bytes,
        );
        if input.config.readback_sdf {
            encoder.copy_buffer_to_buffer(
                cache.pool.buffer("c2d_jfa_sdf"),
                0,
                cache.pool.buffer("c2d_sdf_staging"),
                0,
                sdf_bytes,
            );
        }
        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(RenderHardwareError::Execution(format!(
                "Canvas2DGpuRenderer validation error: {err}"
            )));
        }

        let out_st = cache.pool.buffer("c2d_out_staging");
        let mut rgba8 = Vec::with_capacity(pixel_count * 4);
        let mut sdf_distances = Vec::new();
        if input.config.readback_sdf {
            let sdf_st = cache.pool.buffer("c2d_sdf_staging");
            map_and_wait_read_buffers(device, &[out_st, sdf_st])?;
            copy_mapped_bytes_into(out_st, pixel_count * 4, &mut rgba8)?;
            copy_mapped_pod_into(sdf_st, pixel_count, &mut sdf_distances)?;
        } else {
            map_and_wait_read_buffers(device, &[out_st])?;
            copy_mapped_bytes_into(out_st, pixel_count * 4, &mut rgba8)?;
        }

        let adapter_name = render_device
            .map(WgpuRenderDevice::adapter_summary)
            .unwrap_or_else(|| "Hardware2D".into());

        Ok(Canvas2DGpuOutput {
            width: w,
            height: h,
            rgba8,
            sdf_distances,
            jfa_passes,
            canvas_groups_composited: groups_composited,
            occluder_segments: seg_count,
            telemetry: WgpuFrameTelemetry {
                adapter_name,
                backend: "Hardware2D-JFA".into(),
                draw_calls,
                triangles,
                shadow_casters: input.lightfield.map_or(0, |lf| lf.occluders.len() as u32),
                skin_palettes: 0,
            },
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

// ============================================================================
// 5. Helpers & Deterministic CPU Fallback
// ============================================================================

fn make_draw_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    draw_u_buf: &wgpu::Buffer,
    alb_view: &wgpu::TextureView,
    nrm_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("canvas2d_draw_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: draw_u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(alb_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(nrm_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn begin_canvas2d_mrt_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
    alb_view: &'a wgpu::TextureView,
    nrm_view: &'a wgpu::TextureView,
    alb_load: wgpu::LoadOp<wgpu::Color>,
    nrm_load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: alb_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: alb_load,
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: nrm_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: nrm_load,
                    store: wgpu::StoreOp::Store,
                },
            }),
        ],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn upload_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    w: u32,
    h: u32,
    rgba8: &[u8],
) -> wgpu::Texture {
    let tex = create_texture_2d(
        device,
        label,
        w,
        h,
        1,
        1,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    write_texture_2d(queue, &tex, 0, 0, w, h, w * 4, rgba8);
    tex
}

fn pack_occluder_segments_into(
    lightfield: Option<&SdfLightField2D>,
    out: &mut Vec<GpuOccluderSegment>,
) {
    out.clear();
    let Some(lf) = lightfield else {
        return;
    };
    for (poly_idx, occ) in lf.occluders.iter().enumerate() {
        let pts = &occ.polygon;
        let n = pts.len();
        if n < 2 {
            continue;
        }
        let count = if occ.closed { n } else { n - 1 };
        let cull = match occ.cull_mode {
            OccluderCullMode::Disabled => 0u32,
            OccluderCullMode::Clockwise => 1u32,
            OccluderCullMode::CounterClockwise => 2u32,
        };
        for i in 0..count {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            out.push(GpuOccluderSegment {
                ab: [a.x, a.y, b.x, b.y],
                meta: [poly_idx as u32, u32::from(occ.closed), cull, 0],
            });
        }
    }
}

fn pack_occluder_segments(lightfield: Option<&SdfLightField2D>) -> Vec<GpuOccluderSegment> {
    let mut out = Vec::new();
    pack_occluder_segments_into(lightfield, &mut out);
    out
}

fn pack_lights_2d_into(
    lightfield: Option<&SdfLightField2D>,
    point_light_heights: &[f32],
    default_point_height: f32,
    default_dir_height: f32,
    out_pl: &mut Vec<GpuPointLight2D>,
    out_dl: &mut Vec<GpuDirectionalLight2D>,
) -> [f32; 4] {
    out_pl.clear();
    out_dl.clear();
    let Some(lf) = lightfield else {
        return [1.0, 1.0, 1.0, 1.0];
    };
    out_pl.extend(
        lf.point_lights
            .iter()
            .enumerate()
            .map(|(i, p): (usize, &PointLight2D)| {
                let h = point_light_heights
                    .get(i)
                    .copied()
                    .unwrap_or(default_point_height);
                GpuPointLight2D {
                    pos_radius_height: [p.position.x, p.position.y, p.radius, h],
                    color_energy: [p.color[0], p.color[1], p.color[2], p.energy],
                    shadow_params: [
                        u32::from(p.shadow_enabled) as f32,
                        p.shadow_smoothness,
                        0.0,
                        0.0,
                    ],
                }
            }),
    );
    out_dl.extend(lf.dir_lights.iter().map(|d: &DirectionalLight2D| {
        let dir = d.direction.normalize_or_zero();
        GpuDirectionalLight2D {
            dir_height_shadow: [
                dir.x,
                dir.y,
                default_dir_height,
                u32::from(d.shadow_enabled) as f32,
            ],
            color_energy: [d.color[0], d.color[1], d.color[2], d.energy],
        }
    }));
    [
        lf.ambient_color[0],
        lf.ambient_color[1],
        lf.ambient_color[2],
        lf.ambient_energy,
    ]
}

fn render_canvas2d_cpu_fallback(input: &Canvas2DGpuInput<'_>, t0: Instant) -> Canvas2DGpuOutput {
    let w = input.width.max(1);
    let h = input.height.max(1);
    let batches = input.batcher.build_batches();
    let rgba8 = if let Some(lf) = input.lightfield {
        lf.render_lightmap_cpu(w, h, input.canvas_bounds)
    } else {
        let px = [
            (input.config.clear_color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (input.config.clear_color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (input.config.clear_color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (input.config.clear_color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ];
        let mut fb = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            fb.extend_from_slice(&px);
        }
        fb
    };
    let segs = pack_occluder_segments(input.lightfield).len() as u32;
    let sdf_distances = if input.config.readback_sdf {
        compute_exact_sdf_cpu(w, h, input.canvas_bounds, input.lightfield)
    } else {
        Vec::new()
    };

    Canvas2DGpuOutput {
        width: w,
        height: h,
        rgba8,
        sdf_distances,
        jfa_passes: 0,
        canvas_groups_composited: input.groups.len() as u32,
        occluder_segments: segs,
        telemetry: WgpuFrameTelemetry {
            adapter_name: "Software2D Fallback".into(),
            backend: "Software2D".into(),
            draw_calls: batches.len() as u32,
            triangles: batches.iter().map(|b| (b.indices.len() / 3) as u32).sum(),
            shadow_casters: input.lightfield.map_or(0, |lf| lf.occluders.len() as u32),
            skin_palettes: 0,
        },
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

/// CPU exact Euclidean SDF over `LightOccluder2D` polygons for verifying GPU JFA accuracy.
#[must_use]
pub fn compute_exact_sdf_cpu(
    width: u32,
    height: u32,
    bounds: Rect2D,
    lightfield: Option<&SdfLightField2D>,
) -> Vec<f32> {
    let w = width.max(1);
    let h = height.max(1);
    let segs = pack_occluder_segments(lightfield);
    if segs.is_empty() {
        return vec![1e4_f32; (w as usize) * (h as usize)];
    }
    let mut out = vec![0.0_f32; (w as usize) * (h as usize)];
    let size = bounds.size();
    for y in 0..h {
        let fy = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let fx = (x as f32 + 0.5) / w as f32;
            let p = bounds.min + Vec2::new(fx * size.x, fy * size.y);
            let mut min_d2 = f32::MAX;
            let mut inside_mask = 0u32;
            for seg in &segs {
                let a = Vec2::new(seg.ab[0], seg.ab[1]);
                let b = Vec2::new(seg.ab[2], seg.ab[3]);
                let ab = b - a;
                let l2 = ab.length_squared();
                let cp = if l2 > 1e-8 {
                    a + ab * ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
                } else {
                    a
                };
                min_d2 = min_d2.min((p - cp).length_squared());
                if seg.meta[1] != 0 && ((a.y > p.y) != (b.y > p.y)) {
                    let x_hit = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
                    if p.x < x_hit {
                        inside_mask ^= 1u32 << (seg.meta[0] & 31);
                    }
                }
            }
            let d = min_d2.sqrt();
            out[(y * w + x) as usize] = if inside_mask != 0 { -d.max(0.25) } else { d };
        }
    }
    out
}

// ============================================================================
// 6. Live Hardware Apple Silicon Metal wgpu 2D Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas2d::{CanvasItem, LightOccluder2D};

    #[test]
    fn gpu_2d_jfa_sdf_matches_exact_cpu_and_casts_point_and_directional_shadows() {
        let device = WgpuRenderDevice::new_or_fallback();
        let renderer = Canvas2DGpuRenderer::new(Some(&device), None)
            .expect("Canvas2DGpuRenderer initializes cleanly");

        let w = 128u32;
        let h = 128u32;
        let mut batcher = CanvasItemBatcher2D::new();
        // Fullscreen white canvas floor so lighting & shadows are directly visible
        batcher.add_item(CanvasItem::new_sprite(
            1,
            0,
            Vec2::ZERO,
            Rect2D::new(0.0, 0.0, w as f32, h as f32),
            0,
            [1.0, 1.0, 1.0, 1.0],
        ));

        // Central occluder pillar at [56..72, 48..80]
        let mut lf = SdfLightField2D::new();
        lf.ambient_color = [0.02, 0.02, 0.02];
        lf.ambient_energy = 1.0;
        lf.add_point_light(PointLight2D {
            position: Vec2::new(24.0, 64.0),
            color: [1.0, 0.9, 0.7],
            energy: 2.2,
            radius: 140.0,
            shadow_enabled: true,
            shadow_smoothness: 0.4,
        });
        lf.add_occluder(LightOccluder2D::new_rect(
            Vec2::new(56.0, 48.0),
            Vec2::new(72.0, 80.0),
        ));

        let textures = BTreeMap::new();
        let mut input = Canvas2DGpuInput::new(w, h, &batcher, Some(&lf), &textures);
        input.config.readback_sdf = true;
        input.config.normal_strength = 0.0; // flat 2D for pure shadow occlusion contrast

        let out = renderer
            .render(Some(&device), &input)
            .expect("GPU 2D JFA point shadow render succeeds");

        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert_eq!(out.rgba8.len(), (w * h * 4) as usize);
        assert_eq!(out.sdf_distances.len(), (w * h) as usize);
        assert_eq!(out.occluder_segments, 4);

        if device.is_hardware_accelerated() {
            assert!(out.used_hardware_gpu);
            assert!(
                out.jfa_passes >= 7,
                "128x128 JFA+1 must run >= 7 passes, got {}",
                out.jfa_passes
            );

            // Verify JFA GPU SDF matches exact CPU Euclidean SDF closely across exterior points
            let cpu_sdf = compute_exact_sdf_cpu(w, h, input.canvas_bounds, Some(&lf));
            let mut max_err = 0.0_f32;
            let mut mean_err = 0.0_f32;
            let mut exterior_n = 0usize;
            for (g, c) in out.sdf_distances.iter().zip(cpu_sdf.iter()) {
                if *c > 2.0 {
                    let e = (g - c).abs();
                    max_err = max_err.max(e);
                    mean_err += e;
                    exterior_n += 1;
                }
            }
            mean_err /= exterior_n.max(1) as f32;
            assert!(
                mean_err < 1.25 && max_err < 3.5,
                "GPU JFA SDF must closely match exact Euclidean SDF: mean_err={mean_err:.3}, max_err={max_err:.3}"
            );

            // Lit pixel in front of occluder (x=40, y=64) vs shadowed pixel directly behind occluder (x=96, y=64)
            let lit_px = out.rgba8[(64 * w as usize + 40) * 4];
            let shd_px = out.rgba8[(64 * w as usize + 96) * 4];
            assert!(
                u16::from(lit_px) > 120 && u16::from(shd_px) < 25,
                "PointLight2D JFA shadow must illuminate front ({lit_px}) and shadow behind occluder ({shd_px})"
            );

            // Also verify DirectionalLight2D JFA shadow occlusion (shining from left -> right: dir=(+1, 0))
            let mut lf_dir = SdfLightField2D::new();
            lf_dir.ambient_color = [0.02, 0.02, 0.02];
            lf_dir.ambient_energy = 1.0;
            lf_dir.add_directional_light(DirectionalLight2D {
                direction: Vec2::new(1.0, 0.0),
                color: [0.9, 0.95, 1.0],
                energy: 1.4,
                shadow_enabled: true,
            });
            lf_dir.add_occluder(LightOccluder2D::new_rect(
                Vec2::new(56.0, 48.0),
                Vec2::new(72.0, 80.0),
            ));
            let mut dir_in = Canvas2DGpuInput::new(w, h, &batcher, Some(&lf_dir), &textures);
            dir_in.config.normal_strength = 0.0;
            let dir_out = renderer
                .render(Some(&device), &dir_in)
                .expect("GPU 2D JFA directional shadow render succeeds");
            let dir_lit = dir_out.rgba8[(64 * w as usize + 30) * 4];
            let dir_shd = dir_out.rgba8[(64 * w as usize + 100) * 4];
            assert!(
                u16::from(dir_lit) > 120 && u16::from(dir_shd) < 25,
                "DirectionalLight2D JFA shadow must illuminate upwind ({dir_lit}) and shadow downwind ({dir_shd})"
            );
        }
    }

    #[test]
    fn gpu_2d_normal_mapped_point_and_directional_lights_respond_to_surface_orientation() {
        let device = WgpuRenderDevice::new_or_fallback();
        let renderer =
            Canvas2DGpuRenderer::new(Some(&device), None).expect("Canvas2DGpuRenderer initializes");

        let w = 128u32;
        let h = 64u32;
        let mut textures = BTreeMap::new();
        // Texture 1: tangent normal tilted strongly toward +X (facing right)
        textures.insert(
            1,
            Canvas2DSurfaceTexture::uniform_with_normal([255, 255, 255, 255], [0.92, 0.0, 0.39]),
        );
        // Texture 2: tangent normal tilted strongly toward -X (facing left)
        textures.insert(
            2,
            Canvas2DSurfaceTexture::uniform_with_normal([255, 255, 255, 255], [-0.92, 0.0, 0.39]),
        );

        let mut batcher = CanvasItemBatcher2D::new();
        batcher.add_item(CanvasItem::new_sprite(
            1,
            0,
            Vec2::new(16.0, 12.0),
            Rect2D::new(0.0, 0.0, 40.0, 40.0),
            1,
            [1.0, 1.0, 1.0, 1.0],
        ));
        batcher.add_item(CanvasItem::new_sprite(
            2,
            0,
            Vec2::new(72.0, 12.0),
            Rect2D::new(0.0, 0.0, 40.0, 40.0),
            2,
            [1.0, 1.0, 1.0, 1.0],
        ));

        // PointLight2D placed centered between both sprites at (64, 32) with low elevation height=8
        // Sprite 1 (left, x=36) has light to its +X -> matches its +X normal -> BRIGHT!
        // Wait: Sprite 2 (right, x=92) has light to its -X -> matches its -X normal -> BRIGHT!
        // Now put a DirectionalLight2D shining from right to left (dir=(-1, 0), so L=(+1, 0, h)):
        // Sprite 1 (+X normal) faces L -> BRIGHT; Sprite 2 (-X normal) faces away -> DARK!
        let mut lf = SdfLightField2D::new();
        lf.ambient_color = [0.0, 0.0, 0.0];
        lf.ambient_energy = 0.0;
        lf.add_directional_light(DirectionalLight2D {
            direction: Vec2::new(-1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            energy: 1.2,
            shadow_enabled: false,
        });

        let mut input = Canvas2DGpuInput::new(w, h, &batcher, Some(&lf), &textures);
        input.config.directional_light_height = 0.25;
        input.config.normal_strength = 1.0;

        let out = renderer
            .render(Some(&device), &input)
            .expect("normal-mapped directional 2D render");

        if device.is_hardware_accelerated() {
            let right_facing_px = out.rgba8[(32 * w as usize + 36) * 4];
            let left_facing_px = out.rgba8[(32 * w as usize + 92) * 4];
            assert!(
                u16::from(right_facing_px) > u16::from(left_facing_px) + 120,
                "Normal-mapped DirectionalLight2D must strongly brighten +X sprite ({right_facing_px}) vs -X sprite ({left_facing_px})"
            );

            // Also verify PointLight2D on the far right (x=120, y=32): +X sprite catches light, -X sprite is grazing/dark
            let mut lf_pt = SdfLightField2D::new();
            lf_pt.ambient_color = [0.0, 0.0, 0.0];
            lf_pt.ambient_energy = 0.0;
            lf_pt.add_point_light(PointLight2D {
                position: Vec2::new(124.0, 32.0),
                color: [1.0, 0.85, 0.6],
                energy: 2.5,
                radius: 200.0,
                shadow_enabled: false,
                shadow_smoothness: 0.5,
            });
            let mut pt_in = Canvas2DGpuInput::new(w, h, &batcher, Some(&lf_pt), &textures);
            pt_in.config.point_light_height = 10.0;
            pt_in.config.normal_strength = 1.0;
            let pt_out = renderer
                .render(Some(&device), &pt_in)
                .expect("normal-mapped point 2D render");

            let pt_right_facing = pt_out.rgba8[(32 * w as usize + 36) * 4];
            let pt_left_facing = pt_out.rgba8[(32 * w as usize + 92) * 4];
            assert!(
                u16::from(pt_right_facing) > u16::from(pt_left_facing) + 60,
                "Normal-mapped PointLight2D at right must brighten +X sprite ({pt_right_facing}) over closer -X backfacing sprite ({pt_left_facing})"
            );
        }
    }

    #[test]
    fn gpu_2d_canvas_group_offscreen_composite_eliminates_child_overlap_double_blending() {
        let device = WgpuRenderDevice::new_or_fallback();
        let renderer =
            Canvas2DGpuRenderer::new(Some(&device), None).expect("Canvas2DGpuRenderer initializes");

        let w = 128u32;
        let h = 64u32;
        let textures = BTreeMap::new();
        let empty_main = CanvasItemBatcher2D::new();

        // Two overlapping opaque red rectangles inside a CanvasGroup with 50% group alpha:
        // Rect A: x in [10..70], Rect B: x in [40..100] -> overlap in [40..70].
        // Because CanvasGroup flattens children into an offscreen buffer first and composites ONCE
        // at alpha=0.5, the overlap (x=55) MUST match the non-overlapping child region (x=25)!
        let mut group_batcher = CanvasItemBatcher2D::new();
        group_batcher.add_item(CanvasItem::new_sprite(
            1,
            0,
            Vec2::new(10.0, 12.0),
            Rect2D::new(0.0, 0.0, 60.0, 40.0),
            0,
            [1.0, 0.0, 0.0, 1.0],
        ));
        group_batcher.add_item(CanvasItem::new_sprite(
            2,
            1,
            Vec2::new(40.0, 12.0),
            Rect2D::new(0.0, 0.0, 60.0, 40.0),
            0,
            [1.0, 0.0, 0.0, 1.0],
        ));
        let group = CanvasGroup2D {
            id: 42,
            z_index: 1,
            modulate: [1.0, 1.0, 1.0, 0.5],
            blend_mode: CanvasGroupBlendMode::Mix,
            batcher: group_batcher,
        };

        let mut grp_in = Canvas2DGpuInput::new(w, h, &empty_main, None, &textures);
        grp_in.groups = std::slice::from_ref(&group);
        grp_in.config.clear_color = [0.0, 0.0, 1.0, 1.0];

        let grp_out = renderer
            .render(Some(&device), &grp_in)
            .expect("CanvasGroup offscreen render succeeds");
        assert_eq!(grp_out.canvas_groups_composited, 1);

        // Compare against drawing the same two overlapping sprites directly at alpha=0.5 (no group)
        let mut direct_batcher = CanvasItemBatcher2D::new();
        direct_batcher.add_item(CanvasItem::new_sprite(
            1,
            0,
            Vec2::new(10.0, 12.0),
            Rect2D::new(0.0, 0.0, 60.0, 40.0),
            0,
            [1.0, 0.0, 0.0, 0.5],
        ));
        direct_batcher.add_item(CanvasItem::new_sprite(
            2,
            1,
            Vec2::new(40.0, 12.0),
            Rect2D::new(0.0, 0.0, 60.0, 40.0),
            0,
            [1.0, 0.0, 0.0, 0.5],
        ));
        let mut dir_in = Canvas2DGpuInput::new(w, h, &direct_batcher, None, &textures);
        dir_in.config.clear_color = [0.0, 0.0, 1.0, 1.0];
        let dir_out = renderer
            .render(Some(&device), &dir_in)
            .expect("Direct 2D render succeeds");

        if device.is_hardware_accelerated() {
            let single_idx = (32 * w as usize + 25) * 4;
            let overlap_idx = (32 * w as usize + 55) * 4;

            let grp_single_r = grp_out.rgba8[single_idx];
            let grp_overlap_r = grp_out.rgba8[overlap_idx];
            let dir_single_r = dir_out.rgba8[single_idx];
            let dir_overlap_r = dir_out.rgba8[overlap_idx];

            // CanvasGroup: single and overlap regions have identical ~128 red (zero double-blending!)
            assert!(
                grp_single_r.abs_diff(grp_overlap_r) <= 2 && grp_overlap_r.abs_diff(128) <= 4,
                "CanvasGroup must composite once without double-blending: single={grp_single_r}, overlap={grp_overlap_r}"
            );
            // Direct: overlap double-blends to ~191 red (> single ~128)
            assert!(
                u16::from(dir_overlap_r) > u16::from(dir_single_r) + 45,
                "Direct non-group overlap should double-blend: single={dir_single_r}, overlap={dir_overlap_r}"
            );
        }
    }

    #[test]
    fn canvas2d_steady_state_multiframe_zero_gpu_allocations_and_parity() {
        let device = WgpuRenderDevice::new_or_fallback();
        let renderer =
            Canvas2DGpuRenderer::new(Some(&device), None).expect("Canvas2DGpuRenderer initializes");

        let (w, h) = (128u32, 64u32);
        let mut textures = BTreeMap::new();
        textures.insert(
            7u64,
            Canvas2DSurfaceTexture {
                width: 4,
                height: 4,
                albedo_rgba8: [230u8, 210, 190, 255].repeat(16),
                normal_rgba8: [190u8, 128, 220, 255].repeat(16),
            },
        );

        let mut main_batcher = CanvasItemBatcher2D::new();
        main_batcher.add_item(CanvasItem::new_sprite(
            1,
            0,
            Vec2::ZERO,
            Rect2D::new(0.0, 0.0, w as f32, h as f32),
            7,
            [1.0, 1.0, 1.0, 1.0],
        ));

        let mut grp_batcher = CanvasItemBatcher2D::new();
        grp_batcher.add_item(CanvasItem::new_sprite(
            2,
            0,
            Vec2::new(14.0, 14.0),
            Rect2D::new(0.0, 0.0, 28.0, 36.0),
            0,
            [0.9, 0.3, 0.2, 1.0],
        ));
        let group = CanvasGroup2D {
            id: 99,
            z_index: 1,
            modulate: [1.0, 1.0, 1.0, 0.65],
            blend_mode: CanvasGroupBlendMode::Mix,
            batcher: grp_batcher,
        };

        let mut lf = SdfLightField2D::new();
        lf.ambient_color = [0.05, 0.06, 0.08];
        lf.ambient_energy = 1.0;
        lf.add_point_light(PointLight2D {
            position: Vec2::new(22.0, 32.0),
            color: [1.0, 0.9, 0.7],
            energy: 2.0,
            radius: 110.0,
            shadow_enabled: true,
            shadow_smoothness: 0.4,
        });
        lf.add_directional_light(DirectionalLight2D {
            direction: Vec2::new(-1.0, -0.25),
            color: [0.4, 0.6, 1.0],
            energy: 0.5,
            shadow_enabled: true,
        });
        lf.add_occluder(LightOccluder2D::new_rect(
            Vec2::new(56.0, 18.0),
            Vec2::new(68.0, 46.0),
        ));

        let mut input = Canvas2DGpuInput::new(w, h, &main_batcher, Some(&lf), &textures);
        input.groups = std::slice::from_ref(&group);

        let frame1 = renderer
            .render(Some(&device), &input)
            .expect("canvas2d frame 1");
        let after_f1 = renderer.gpu_alloc_metrics();

        if device.is_hardware_accelerated() {
            assert!(frame1.used_hardware_gpu);
            assert!(
                after_f1.textures_created > 0
                    && after_f1.buffers_created > 0
                    && after_f1.bind_groups_created > 0,
                "Warmup frame 1 should create cached Canvas2D GPU resources: {after_f1:?}"
            );
        }

        let mut prev = after_f1;
        for frame_idx in 2..=4u32 {
            let out = renderer
                .render(Some(&device), &input)
                .expect("canvas2d steady frame");
            let cur = renderer.gpu_alloc_metrics();
            let delta = cur.delta_since(prev);

            if device.is_hardware_accelerated() {
                assert_eq!(
                    (
                        delta.textures_created,
                        delta.buffers_created,
                        delta.bind_groups_created,
                        delta.buffer_bytes_allocated,
                    ),
                    (0, 0, 0, 0),
                    "Canvas2D frame {frame_idx} must perform 0 GPU allocations in steady state: {delta:?}"
                );
                assert!(
                    delta.texture_reuses > 0
                        && delta.buffer_reuses > 0
                        && delta.bind_group_reuses > 0,
                    "Canvas2D frame {frame_idx} must reuse pooled GPU resources: {delta:?}"
                );
            }

            assert_eq!(
                out.rgba8, frame1.rgba8,
                "Canvas2D steady-state frame {frame_idx} RGBA8 must match frame 1"
            );
            assert_eq!(
                out.sdf_distances, frame1.sdf_distances,
                "Canvas2D steady-state frame {frame_idx} JFA SDF must match frame 1"
            );
            prev = cur;
        }

        eprintln!(
            "[bench] Canvas2DGpuRenderer 128x64: f1_alloc=(tex={}, buf={}, bg={}, bytes={}), f2..4_delta=(0,0,0,0)",
            after_f1.textures_created,
            after_f1.buffers_created,
            after_f1.bind_groups_created,
            after_f1.buffer_bytes_allocated,
        );
    }
}
