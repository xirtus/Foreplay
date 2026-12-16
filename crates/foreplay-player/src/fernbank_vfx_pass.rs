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
/// Wetness threshold above which the pass switches from golden motes/mist to rain streaks.
pub const RAIN_WETNESS_THRESHOLD: f32 = 0.15;
/// Camera-centered wrapping volume dimensions in world meters (`36 m × 18 m × 36 m`).
pub const VOLUME_EXTENT_M: [f32; 3] = [36.0, 18.0, 36.0];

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

@group(0) @binding(0) var<uniform> vfx: VfxUniform;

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

/// Live `wgpu 30` instanced GPU atmospheric particle pass for Fernbank.
#[derive(Debug)]
pub struct FernbankVfxPass {
    color_format: TextureFormat,
    pipeline: RenderPipeline,
    uniform: Buffer,
    bind_group: BindGroup,
}

impl FernbankVfxPass {
    /// Compile `FERNBANK_VFX_WGSL` and build the depth-tested instanced particle pipeline.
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
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Fernbank VFX pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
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
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::Less),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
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
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank VFX bind group"),
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        Ok(Self {
            color_format,
            pipeline,
            uniform,
            bind_group,
        })
    }

    /// Upload the current camera/weather uniforms and draw the instanced particle field.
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
                if self.color_format.is_srgb() { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&data));

        let instances = active_instance_count(wetness);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..6, 0..instances);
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
        assert!(golden[0] > golden[2], "golden hour should be warm: {golden:?}");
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
            let vfx = FernbankVfxPass::new(&device, color_format, depth_format)
                .expect("FERNBANK_VFX_WGSL should compile and validate cleanly");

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
}
