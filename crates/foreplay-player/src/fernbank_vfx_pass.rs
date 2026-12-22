// SPDX-License-Identifier: MPL-2.0
//! Live GPU instanced atmospheric particle pass for Fernbank (`--fernbank`).
//!
//! Renders camera-centered stateless volumetric particles (`36 m × 18 m × 36 m`
//! wrapped box around `eye`) with zero per-frame CPU particle loops:
//! - Rain / Storm (`wetness > 0.15`): 4,096 wind-slanted luminous rain streaks
//!   falling at 14 m/s, elongated along velocity and catching warm/cool sky light.
//! - Clear / Golden Hour / Coastal (`wetness <= 0.15`): 768 drifting golden
//!   atmospheric sun-motes and soft coastal sea-spray mist wisps.
//!
//! Strictly gated to `AssetProfile::Fernbank` in `hyper_draw.rs` so Track H
//! (`--hyper`) remains 100% untouched.

use bevy_math::{Mat4, Vec3};
use wgpu::*;

/// Number of instanced rain streaks rendered when `wetness > RAIN_WETNESS_THRESHOLD`.
pub const RAIN_INSTANCE_COUNT: u32 = 4096;
/// Number of instanced golden sun-motes & coastal mist wisps rendered in clear weather.
pub const MOTE_INSTANCE_COUNT: u32 = 768;
/// Maximum number of concurrent 3D world-space combat tracers, muzzle flashes, and parry sparks.
pub const MAX_TRACERS: usize = 32;
/// Default lifetime in seconds for a standard luminous combat tracer streak.
pub const DEFAULT_TRACER_MAX_AGE_S: f32 = 0.18;
/// Wetness threshold above which the pass switches from golden motes/mist to rain streaks.
pub const RAIN_WETNESS_THRESHOLD: f32 = 0.15;
/// Camera-centered wrapping volume dimensions in world meters (`36 m × 18 m × 36 m`).
pub const VOLUME_EXTENT_M: [f32; 3] = [36.0, 18.0, 36.0];

/// Live 3D world-space combat tracer, muzzle flash, or parry spark burst.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TracerBurst {
    /// World-space spawn origin in meters.
    pub origin: [f32; 3],
    /// Normalized world-space travel / streak direction.
    pub dir: [f32; 3],
    /// Linear HDR RGB color (values > 1.0 bloom brightly through AgX).
    pub color: [f32; 3],
    /// Elapsed age in seconds since spawn.
    pub age_s: f32,
    /// Total lifetime in seconds before the burst expires.
    pub max_age_s: f32,
}

impl TracerBurst {
    /// Normalized age in `[0.0, 1.0]`.
    #[inline]
    pub fn age_norm(&self) -> f32 {
        if !self.max_age_s.is_finite() || self.max_age_s <= 1e-5 {
            1.0
        } else {
            (self.age_s / self.max_age_s).clamp(0.0, 1.0)
        }
    }
}

/// GPU-packed 48-byte tracer instance entry (16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTracer {
    /// `[origin.x, origin.y, origin.z, age_norm]`
    pub origin_age: [f32; 4],
    /// `[dir.x, dir.y, dir.z, streak_len_m]`
    pub dir_len: [f32; 4],
    /// `[color.r, color.g, color.b, intensity]`
    pub color_intensity: [f32; 4],
}

/// GPU uniform table holding up to [`MAX_TRACERS`] live 3D combat streaks (1,552 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTracerTable {
    /// `[active_count, 0, 0, 0]`
    pub meta: [u32; 4],
    /// Packed active tracer slots `[0..active_count]`.
    pub entries: [GpuTracer; MAX_TRACERS],
}

/// GPU uniform block for [`FernbankVfxPass`] (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FernbankVfxUniform {
    /// Column-major clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `[eye.x, eye.y, eye.z, time_s]` in world meters and seconds.
    pub eye_time: [f32; 4],
    /// `[sun_r, sun_g, sun_b, wetness]` with wetness in `[0.0, 1.0]`.
    pub sun_wet: [f32; 4],
    /// `[box_x, box_y, box_z, is_srgb]`.
    pub volume_meta: [f32; 4],
}

/// Zero-CPU-loop instanced GPU atmospheric particle shader for Fernbank.
///
/// Uses stateless camera-centered `wrap_mod()` volume wrapping (`36 m × 18 m × 36 m`)
/// and switches cleanly between 4,096 wind-slanted rain streaks (`wetness > 0.15`)
/// and 768 drifting golden sun-motes + coastal sea-spray mist wisps (`wetness <= 0.15`).
pub const FERNBANK_VFX_WGSL: &str = r#"
struct VfxUniform {
    view_proj: mat4x4f,
    eye_time: vec4f,    // xyz: eye (m), w: time_s
    sun_wet: vec4f,     // rgb: sun light tint, w: wetness [0..1]
    volume_meta: vec4f, // xyz: volume extent (m), w: is_srgb (0 or 1)
}

struct GpuTracer {
    origin_age: vec4f,      // xyz: origin (m), w: age_norm [0..1]
    dir_len: vec4f,         // xyz: unit dir, w: streak length (m)
    color_intensity: vec4f, // rgb: HDR linear tint, w: intensity scale
}

struct TracerTable {
    counts: vec4u, // x: active_count
    entries: array<GpuTracer, 32>,
}

@group(0) @binding(0) var<uniform> vfx: VfxUniform;
@group(0) @binding(1) var<uniform> tracers: TracerTable;

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) local_uv: vec2f,
    @location(1) color: vec3f,
    @location(2) alpha: f32,
    @location(3) kind: f32, // 0.0 = rain streak, 1.0 = golden mote, 2.0 = mist wisp
}

const QUAD_OFFSETS = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0,  1.0),
);

fn hash11(p: u32) -> f32 {
    var x = p * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x) * (1.0 / 4294967296.0);
}

fn wrap_mod(x: f32, span: f32) -> f32 {
    return x - span * floor(x / span);
}

fn wrap_vec3(p: vec3f, span: vec3f) -> vec3f {
    return vec3f(
        wrap_mod(p.x, span.x),
        wrap_mod(p.y, span.y),
        wrap_mod(p.z, span.z),
    );
}

fn safe_normalize(v: vec3f, fallback: vec3f) -> vec3f {
    let len_sq = dot(v, v);
    if (len_sq > 1e-8) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn to_output(c: vec3f) -> vec3f {
    let clamped = max(c, vec3f(0.0));
    return select(pow(clamped, vec3f(1.0 / 2.2)), clamped, vfx.volume_meta.w > 0.5);
}

@vertex
fn vs(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> VertexOut {
    let quad = QUAD_OFFSETS[vert_idx % 6u];
    let eye = vfx.eye_time.xyz;
    let time = vfx.eye_time.w;
    let sun_rgb = max(vfx.sun_wet.rgb, vec3f(0.05));
    let wetness = clamp(vfx.sun_wet.w, 0.0, 1.0);
    let box_size = max(vfx.volume_meta.xyz, vec3f(1.0));
    let half_box = box_size * 0.5;

    let base_seed = inst_idx * 4u + 17u;
    let r0 = hash11(base_seed);
    let r1 = hash11(base_seed + 1u);
    let r2 = hash11(base_seed + 2u);
    let r3 = hash11(base_seed + 3u);

    let seed_pos = vec3f(r0, r1, r2) * box_size;
    let is_rain = wetness > 0.15;

    var world_center: vec3f;
    var axis_x: vec3f;
    var axis_y: vec3f;
    var half_w: f32;
    var half_h: f32;
    var color: vec3f;
    var alpha: f32;
    var kind: f32;

    if (is_rain) {
        let rain_t = smoothstep(0.15, 0.85, wetness);
        let fall_speed = 14.0 * (0.85 + 0.30 * r3);
        let wind_x = 2.6 + 0.7 * sin(time * 0.35 + r0 * 6.2831853);
        let wind_z = 1.3 + 0.5 * cos(time * 0.27 + r1 * 6.2831853);
        let vel = vec3f(wind_x, -fall_speed, wind_z);

        let drifted = seed_pos + vel * time;
        let rel = wrap_vec3(drifted - eye + half_box, box_size) - half_box;
        world_center = eye + rel;

        let norm_d = abs(rel) / half_box;
        let edge_fade = (1.0 - smoothstep(0.70, 1.0, norm_d.x))
                      * (1.0 - smoothstep(0.65, 1.0, norm_d.y))
                      * (1.0 - smoothstep(0.70, 1.0, norm_d.z));
        let dist = length(rel);
        let near_fade = smoothstep(0.55, 1.85, dist);
        let far_fade = 1.0 - smoothstep(14.0, 22.0, dist);

        let to_cam = safe_normalize(eye - world_center, vec3f(0.0, 0.0, 1.0));
        axis_y = safe_normalize(vel, vec3f(0.0, -1.0, 0.0));
        axis_x = safe_normalize(cross(axis_y, to_cam), vec3f(1.0, 0.0, 0.0));

        half_w = 0.0085 + 0.0045 * r3;
        half_h = 0.24 + 0.18 * r3;

        let cool_sky = vec3f(0.72, 0.84, 1.04);
        let warm_catch = sun_rgb * vec3f(1.12, 1.04, 0.94);
        let glint = 0.85 + 0.55 * pow(r3, 3.0);
        color = mix(cool_sky, warm_catch, 0.32 + 0.18 * r0) * glint;
        alpha = edge_fade * near_fade * far_fade * (0.14 + 0.28 * rain_t);
        kind = 0.0;
    } else {
        let phase = r3 * 6.2831853 + time * (0.32 + 0.30 * r0);
        let wind_drift = vec3f(
            time * (0.42 + 0.28 * r1) + sin(phase) * 0.65,
            sin(phase * 0.71 + r2 * 6.2831853) * 0.48 + time * 0.06,
            time * (0.26 + 0.22 * r2) + cos(phase * 0.83) * 0.65,
        );
        let drifted = seed_pos + wind_drift;
        let rel = wrap_vec3(drifted - eye + half_box, box_size) - half_box;
        world_center = eye + rel;

        let norm_d = abs(rel) / half_box;
        let edge_fade = (1.0 - smoothstep(0.68, 1.0, norm_d.x))
                      * (1.0 - smoothstep(0.62, 1.0, norm_d.y))
                      * (1.0 - smoothstep(0.68, 1.0, norm_d.z));
        let dist = length(rel);
        let near_fade = smoothstep(0.65, 2.2, dist);
        let far_fade = 1.0 - smoothstep(13.0, 21.0, dist);
        let clear_weight = 1.0 - smoothstep(0.08, 0.15, wetness);

        let to_cam = safe_normalize(eye - world_center, vec3f(0.0, 0.0, 1.0));
        let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(to_cam.y) > 0.98);
        axis_x = safe_normalize(cross(up_ref, to_cam), vec3f(1.0, 0.0, 0.0));
        axis_y = cross(to_cam, axis_x);

        if (r3 < 0.72) {
            // Drifting golden atmospheric sun-motes.
            let twinkle = 0.62 + 0.38 * sin(time * (1.6 + 1.4 * r1) + r0 * 25.1327);
            let radius = 0.024 + 0.032 * (r3 / 0.72);
            half_w = radius;
            half_h = radius;
            color = sun_rgb * vec3f(1.32, 1.08, 0.74) * (0.95 + 0.45 * twinkle);
            alpha = edge_fade * near_fade * far_fade * clear_weight * (0.28 + 0.24 * twinkle);
            kind = 1.0;
        } else {
            // Soft coastal sea-spray mist wisps.
            let wisp_t = (r3 - 0.72) / 0.28;
            half_w = 0.34 + 0.28 * wisp_t;
            half_h = 0.22 + 0.18 * wisp_t;
            color = mix(vec3f(0.84, 0.93, 0.99), sun_rgb * vec3f(1.08, 1.00, 0.90), 0.38);
            alpha = edge_fade * near_fade * far_fade * clear_weight * (0.045 + 0.045 * (1.0 - wisp_t));
            kind = 2.0;
        }
    }

    let world_pos = world_center + axis_x * (quad.x * half_w) + axis_y * (quad.y * half_h);
    let clip_pos = vfx.view_proj * vec4f(world_pos, 1.0);
    return VertexOut(clip_pos, quad, color, alpha, kind);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
    var shape = 0.0;
    if (in.kind < 0.5) {
        // Luminous rain streak: crisp across width, tapered smoothly along motion.
        let across = exp(-in.local_uv.x * in.local_uv.x * 5.2);
        let along = clamp(1.0 - in.local_uv.y * in.local_uv.y, 0.0, 1.0);
        let taper = 0.65 + 0.35 * (0.5 - 0.5 * in.local_uv.y);
        shape = across * along * taper;
    } else if (in.kind < 1.5) {
        // Golden sun-mote: bright glowing core with soft airy halo.
        let r2 = dot(in.local_uv, in.local_uv);
        if (r2 > 1.0) {
            discard;
        }
        shape = exp(-r2 * 4.4) * (1.0 - r2);
    } else {
        // Coastal sea-spray mist wisp: ultra-soft translucent puff.
        let r2 = dot(in.local_uv, in.local_uv);
        if (r2 > 1.0) {
            discard;
        }
        let soft = 1.0 - r2;
        shape = soft * soft;
    }

    let final_alpha = clamp(in.alpha * shape, 0.0, 0.92);
    if (final_alpha < 0.002) {
        discard;
    }
    return vec4f(to_output(in.color), final_alpha);
}

struct TracerVertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) local_uv: vec2f,
    @location(1) color: vec3f,
    @location(2) alpha: f32,
}

@vertex
fn vs_tracer(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> TracerVertexOut {
    let quad = QUAD_OFFSETS[vert_idx % 6u];
    if (inst_idx >= tracers.counts.x || inst_idx >= 32u) {
        return TracerVertexOut(vec4f(0.0, 0.0, 2.0, 1.0), quad, vec3f(0.0), 0.0);
    }

    let tr = tracers.entries[inst_idx];
    let age = clamp(tr.origin_age.w, 0.0, 1.0);
    let dir = safe_normalize(tr.dir_len.xyz, vec3f(0.0, 0.0, -1.0));
    let streak_len = max(tr.dir_len.w, 0.05);
    let eye = vfx.eye_time.xyz;

    // Advance the luminous streak along its velocity axis while tapering tail width.
    let travel = age * streak_len * 3.2;
    let world_center = tr.origin_age.xyz + dir * (travel + streak_len * 0.5);
    let to_cam = safe_normalize(eye - world_center, vec3f(0.0, 0.0, 1.0));
    var axis_x = cross(dir, to_cam);
    if (dot(axis_x, axis_x) < 1e-6) {
        let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(dir.y) > 0.95);
        axis_x = cross(dir, up_ref);
    }
    axis_x = safe_normalize(axis_x, vec3f(1.0, 0.0, 0.0));

    let fade = pow(1.0 - age, 1.35);
    let half_w = 0.016 + 0.026 * (1.0 - age);
    let half_h = streak_len * (0.45 + 0.55 * (1.0 - age * 0.5));
    let world_pos = world_center + axis_x * (quad.x * half_w) + dir * (quad.y * half_h);
    let clip_pos = vfx.view_proj * vec4f(world_pos, 1.0);

    let hdr_color = max(tr.color_intensity.rgb, vec3f(0.0)) * tr.color_intensity.w * (0.45 + 1.55 * fade);
    return TracerVertexOut(clip_pos, quad, hdr_color, fade);
}

@fragment
fn fs_tracer(in: TracerVertexOut) -> @location(0) vec4f {
    // Incandescent core + elongated luminous trail for AgX bloom pickup.
    let across = exp(-in.local_uv.x * in.local_uv.x * 8.5);
    let along = clamp(1.0 - in.local_uv.y * in.local_uv.y, 0.0, 1.0);
    let head_boost = 0.55 + 0.75 * smoothstep(-0.6, 0.85, in.local_uv.y);
    let core = exp(-in.local_uv.x * in.local_uv.x * 24.0) * smoothstep(-0.2, 0.9, in.local_uv.y);

    let alpha = clamp(in.alpha * across * along * head_boost, 0.0, 1.0);
    if (alpha < 0.002) {
        discard;
    }
    let rgb = in.color * (0.85 + 1.45 * core);
    return vec4f(to_output(rgb), alpha);
}
"#;

/// Return the active instanced particle count for the given `wetness`.
pub fn active_instance_count(wetness: f32) -> u32 {
    if wetness > RAIN_WETNESS_THRESHOLD {
        RAIN_INSTANCE_COUNT
    } else {
        MOTE_INSTANCE_COUNT
    }
}

/// Derive a warm/cool sun tint RGB from the current sun direction and daylight factor.
pub fn sun_tint_for_sky(sun_dir: Vec3, day: f32) -> [f32; 3] {
    let day = day.clamp(0.0, 1.0);
    let elev = sun_dir.y.clamp(0.0, 1.0);
    // Low sun angles warm into golden-hour amber; high sun is crisp daylight; night cools to moonlight.
    let golden = (1.0 - (elev / 0.45).clamp(0.0, 1.0)) * day;
    let noon = [1.02_f32, 0.98, 0.92];
    let dusk = [1.14_f32, 0.84, 0.56];
    let night = [0.46_f32, 0.60, 0.86];
    let day_rgb = [
        noon[0] + (dusk[0] - noon[0]) * golden,
        noon[1] + (dusk[1] - noon[1]) * golden,
        noon[2] + (dusk[2] - noon[2]) * golden,
    ];
    [
        night[0] + (day_rgb[0] - night[0]) * day,
        night[1] + (day_rgb[1] - night[1]) * day,
        night[2] + (day_rgb[2] - night[2]) * day,
    ]
}

/// Live `wgpu 30` instanced GPU atmospheric particle & 3D combat tracer pass for Fernbank.
#[derive(Debug)]
pub struct FernbankVfxPass {
    color_format: TextureFormat,
    pipeline: RenderPipeline,
    tracer_pipeline: RenderPipeline,
    uniform: Buffer,
    tracer_uniform: Buffer,
    bind_group: BindGroup,
    tracers: [Option<TracerBurst>; MAX_TRACERS],
    tracer_cursor: usize,
}

impl FernbankVfxPass {
    /// Compile `FERNBANK_VFX_WGSL` and build the depth-tested instanced particle & combat tracer pipelines.
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fernbank atmospheric VFX"),
            source: ShaderSource::Wgsl(FERNBANK_VFX_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank VFX bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Fernbank VFX pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let depth_stencil = Some(DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::Less),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank VFX pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let tracer_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank 3D combat tracer pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_tracer"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_tracer"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::SrcAlpha,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("Fernbank VFX uniform"),
            size: std::mem::size_of::<FernbankVfxUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tracer_uniform = device.create_buffer(&BufferDescriptor {
            label: Some("Fernbank 3D combat tracer uniform"),
            size: std::mem::size_of::<GpuTracerTable>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank VFX bind group"),
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: tracer_uniform.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            color_format,
            pipeline,
            tracer_pipeline,
            uniform,
            tracer_uniform,
            bind_group,
            tracers: [None; MAX_TRACERS],
            tracer_cursor: 0,
        })
    }

    /// Spawn a luminous 3D world-space combat tracer streak into the 32-slot ring.
    pub fn spawn_tracer(&mut self, origin: [f32; 3], dir: [f32; 3], color: [f32; 3]) {
        self.spawn_tracer_with_lifetime(origin, dir, color, DEFAULT_TRACER_MAX_AGE_S);
    }

    /// Spawn a luminous 3D combat tracer/flash/spark with an explicit lifetime in seconds.
    pub fn spawn_tracer_with_lifetime(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        color: [f32; 3],
        max_age_s: f32,
    ) {
        let dir_v = Vec3::from_array(dir);
        let unit_dir = if dir_v.is_finite() && dir_v.length_squared() > 1e-8 {
            dir_v.normalize().to_array()
        } else {
            [0.0, 0.0, -1.0]
        };
        let safe_origin = [
            if origin[0].is_finite() {
                origin[0]
            } else {
                0.0
            },
            if origin[1].is_finite() {
                origin[1]
            } else {
                0.0
            },
            if origin[2].is_finite() {
                origin[2]
            } else {
                0.0
            },
        ];
        let safe_color = [
            if color[0].is_finite() {
                color[0].max(0.0)
            } else {
                1.0
            },
            if color[1].is_finite() {
                color[1].max(0.0)
            } else {
                0.85
            },
            if color[2].is_finite() {
                color[2].max(0.0)
            } else {
                0.45
            },
        ];
        let lifetime = if max_age_s.is_finite() {
            max_age_s.clamp(0.02, 2.0)
        } else {
            DEFAULT_TRACER_MAX_AGE_S
        };

        let slot = self.tracer_cursor;
        self.tracer_cursor = (self.tracer_cursor + 1) % MAX_TRACERS;
        self.tracers[slot] = Some(TracerBurst {
            origin: safe_origin,
            dir: unit_dir,
            color: safe_color,
            age_s: 0.0,
            max_age_s: lifetime,
        });
    }

    /// Spawn a Voyager Carbine muzzle flash core + elongated luminous HDR tracer streak.
    #[allow(dead_code)]
    pub fn spawn_muzzle_flash(&mut self, origin: [f32; 3], dir: [f32; 3]) {
        // Short incandescent muzzle flash bloom burst.
        self.spawn_tracer_with_lifetime(origin, dir, [2.6, 1.85, 0.95], 0.065);
        // Primary supersonic golden-amber combat tracer streak.
        self.spawn_tracer_with_lifetime(origin, dir, [2.2, 1.55, 0.72], DEFAULT_TRACER_MAX_AGE_S);
    }

    /// Spawn a fan of 5 steel-on-steel parry sparks radiating around `normal`.
    #[allow(dead_code)]
    pub fn spawn_parry_sparks(&mut self, origin: [f32; 3], normal: [f32; 3]) {
        let n = Vec3::from_array(normal).try_normalize().unwrap_or(Vec3::Y);
        let ref_up = if n.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        let tangent = n.cross(ref_up).normalize_or_zero();
        let bitangent = n.cross(tangent).normalize_or_zero();
        const ANGLES: [f32; 5] = [-0.95, -0.45, 0.0, 0.48, 0.92];
        for (i, &ang) in ANGLES.iter().enumerate() {
            let (s, c) = ang.sin_cos();
            let elev = 0.25 + 0.14 * ((i as f32) % 3.0);
            let spark_dir = (n * 0.65 + tangent * (s * 0.75) + bitangent * (c * 0.35 + elev))
                .normalize_or_zero();
            let tint = if i % 2 == 0 {
                [2.4, 1.75, 0.80]
            } else {
                [2.8, 2.35, 1.45]
            };
            self.spawn_tracer_with_lifetime(
                origin,
                spark_dir.to_array(),
                tint,
                0.16 + 0.025 * (i as f32),
            );
        }
    }

    /// Advance all active 3D combat tracers by `dt` seconds and expire finished bursts.
    pub fn step_tracers(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for slot in &mut self.tracers {
            if let Some(burst) = slot {
                burst.age_s += dt;
                if !burst.age_s.is_finite() || burst.age_s >= burst.max_age_s {
                    *slot = None;
                }
            }
        }
    }

    /// Clear all active combat tracers (used on scene reset/teleport).
    pub fn clear_tracers(&mut self) {
        self.tracers.fill(None);
        self.tracer_cursor = 0;
    }

    /// Number of currently live 3D combat tracers/sparks in the ring.
    #[allow(dead_code)]
    pub fn active_tracer_count(&self) -> usize {
        self.tracers.iter().filter(|slot| slot.is_some()).count()
    }

    /// Pack live tracers into the GPU uniform table for instanced draw submission.
    fn pack_tracers(&self) -> GpuTracerTable {
        let mut table = GpuTracerTable {
            meta: [0; 4],
            entries: [GpuTracer {
                origin_age: [0.0; 4],
                dir_len: [0.0, 0.0, -1.0, 0.0],
                color_intensity: [0.0; 4],
            }; MAX_TRACERS],
        };
        let mut count = 0usize;
        for burst in self.tracers.iter().flatten() {
            if count >= MAX_TRACERS {
                break;
            }
            // Shorter lifetimes correspond to compact flashes/sparks; longer ones stretch into full tracer streaks.
            let streak_len_m = if burst.max_age_s < 0.09 { 0.42 } else { 1.65 };
            table.entries[count] = GpuTracer {
                origin_age: [
                    burst.origin[0],
                    burst.origin[1],
                    burst.origin[2],
                    burst.age_norm(),
                ],
                dir_len: [burst.dir[0], burst.dir[1], burst.dir[2], streak_len_m],
                color_intensity: [burst.color[0], burst.color[1], burst.color[2], 1.35],
            };
            count += 1;
        }
        table.meta[0] = count as u32;
        table
    }

    /// Upload the current camera/weather uniforms and draw the instanced particle field
    /// plus any live 3D world-space combat tracers, muzzle flashes, and parry sparks.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        queue: &Queue,
        pass: &mut RenderPass<'_>,
        view_proj: Mat4,
        eye: Vec3,
        time_s: f32,
        wetness: f32,
        sun_rgb: [f32; 3],
    ) {
        let wetness = wetness.clamp(0.0, 1.0);
        let data = FernbankVfxUniform {
            view_proj: view_proj.to_cols_array_2d(),
            eye_time: [eye.x, eye.y, eye.z, time_s],
            sun_wet: [sun_rgb[0], sun_rgb[1], sun_rgb[2], wetness],
            volume_meta: [
                VOLUME_EXTENT_M[0],
                VOLUME_EXTENT_M[1],
                VOLUME_EXTENT_M[2],
                if self.color_format.is_srgb() {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&data));

        let instances = active_instance_count(wetness);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..6, 0..instances);

        let tracer_table = self.pack_tracers();
        if tracer_table.meta[0] > 0 {
            queue.write_buffer(&self.tracer_uniform, 0, bytemuck::bytes_of(&tracer_table));
            pass.set_pipeline(&self.tracer_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..6, 0..tracer_table.meta[0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;

    #[test]
    fn fernbank_vfx_uniforms_are_16_byte_aligned() {
        let size = std::mem::size_of::<FernbankVfxUniform>();
        assert_eq!(size, 112, "FernbankVfxUniform should be 112 bytes");
        assert_eq!(size % 16, 0, "uniform block must be 16-byte aligned");
        assert_eq!(active_instance_count(0.0), MOTE_INSTANCE_COUNT);
        assert_eq!(active_instance_count(0.15), MOTE_INSTANCE_COUNT);
        assert_eq!(active_instance_count(0.16), RAIN_INSTANCE_COUNT);
        assert_eq!(active_instance_count(1.0), RAIN_INSTANCE_COUNT);
    }

    #[test]
    fn fernbank_vfx_sun_tint_shifts_warm_at_golden_hour_and_cool_at_night() {
        let golden = sun_tint_for_sky(Vec3::new(0.95, 0.12, 0.28).normalize(), 1.0);
        let night = sun_tint_for_sky(Vec3::new(0.0, -0.4, 0.9).normalize(), 0.0);
        assert!(
            golden[0] > golden[2],
            "golden hour should be warm: {golden:?}"
        );
        assert!(night[2] > night[0], "night tint should be cool: {night:?}");
    }

    #[test]
    fn fernbank_vfx_wgsl_validates_on_wgpu_device() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank VFX test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let depth_format = TextureFormat::Depth32Float;
        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("VFX test depth"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: depth_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.065, 500.0)
            * Mat4::from_translation(-Vec3::new(0.0, 2.0, 5.0));

        for color_format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba8Unorm] {
            let mut vfx = FernbankVfxPass::new(&device, color_format, depth_format)
                .expect("FERNBANK_VFX_WGSL should compile and validate cleanly");
            vfx.spawn_muzzle_flash([0.25, 1.85, 4.2], [0.0, -0.05, -1.0]);
            vfx.spawn_parry_sparks([0.0, 1.6, 2.0], [0.0, 0.2, 1.0]);
            assert_eq!(vfx.active_tracer_count(), 7);

            let color_view = device
                .create_texture(&TextureDescriptor {
                    label: Some("VFX test color"),
                    size: Extent3d {
                        width: 64,
                        height: 64,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: color_format,
                    usage: TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default());

            for wetness in [0.05_f32, 0.75_f32] {
                let guard = device.push_error_scope(ErrorFilter::Validation);
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Fernbank VFX validation pass"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Clear(Color::BLACK),
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &depth_view,
                            depth_ops: Some(Operations {
                                load: LoadOp::Clear(1.0),
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    vfx.draw(
                        &queue,
                        &mut pass,
                        view_proj,
                        Vec3::new(0.0, 2.0, 5.0),
                        12.5,
                        wetness,
                        [1.08, 0.92, 0.70],
                    );
                }
                queue.submit([encoder.finish()]);
                let _ = device.poll(PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                });
                assert!(
                    pollster::block_on(guard.pop()).is_none(),
                    "Fernbank VFX pass should produce zero wgpu validation errors for {color_format:?} (wetness={wetness})"
                );
            }
        }
    }

    #[test]
    fn fernbank_vfx_tracer_ring_spawns_steps_and_expires_cleanly() {
        assert_eq!(std::mem::size_of::<GpuTracer>(), 48);
        assert_eq!(std::mem::size_of::<GpuTracerTable>() % 16, 0);

        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank tracer lifecycle test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let mut vfx = FernbankVfxPass::new(
            &device,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Depth32Float,
        )
        .expect("FernbankVfxPass should initialize");

        assert_eq!(vfx.active_tracer_count(), 0);
        vfx.spawn_tracer([0.0, 1.5, 0.0], [0.0, 0.0, -2.0], [2.4, 1.6, 0.7]);
        assert_eq!(vfx.active_tracer_count(), 1);
        let first = vfx.tracers[0].expect("slot 0 should be populated");
        assert!((Vec3::from_array(first.dir).length() - 1.0).abs() < 1e-5);
        assert_eq!(first.age_s, 0.0);

        // Step halfway through lifetime: tracer stays alive and age_norm advances.
        vfx.step_tracers(DEFAULT_TRACER_MAX_AGE_S * 0.5);
        assert_eq!(vfx.active_tracer_count(), 1);
        let aged = vfx.tracers[0].expect("slot 0 should still be alive");
        assert!((aged.age_norm() - 0.5).abs() < 1e-4);

        // Stepping past max_age_s expires the tracer cleanly.
        vfx.step_tracers(DEFAULT_TRACER_MAX_AGE_S);
        assert_eq!(vfx.active_tracer_count(), 0);

        // Ring wraps cleanly when more than MAX_TRACERS are spawned.
        for i in 0..(MAX_TRACERS + 8) {
            vfx.spawn_tracer([i as f32, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.2, 0.5]);
        }
        assert_eq!(vfx.active_tracer_count(), MAX_TRACERS);
        let packed = vfx.pack_tracers();
        assert_eq!(packed.meta[0] as usize, MAX_TRACERS);

        vfx.clear_tracers();
        assert_eq!(vfx.active_tracer_count(), 0);
    }
}
