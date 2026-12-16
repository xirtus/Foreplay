// SPDX-License-Identifier: MPL-2.0
//! Fernbank HDR filmic grading (AgX-inspired) and subtle wide-angle barrel/fisheye
//! lens post-process pass.
//!
//! Strictly gated to `AssetProfile::Fernbank` in `hyper_draw.rs` so Track H
//! (`--hyper`) remains 100% pixel-identical.

use wgpu::*;

/// Default barrel/fisheye radial distortion coefficient (`k1`) in first-person.
pub const FISHEYE_K1_FIRST_PERSON: f32 = 0.048;
/// Subtle wide-angle optical curvature coefficient (`k1`) in third-person.
pub const FISHEYE_K1_THIRD_PERSON: f32 = 0.014;
/// Default Fernbank HDR exposure multiplier.
pub const DEFAULT_EXPOSURE: f32 = 1.08;
/// Minimal radial chromatic aberration offset near frame edges.
pub const CHROMATIC_ABERRATION_STRENGTH: f32 = 0.0012;
/// Subtle optical vignette strength at frame corners.
pub const VIGNETTE_STRENGTH: f32 = 0.14;

/// Runtime parameters for the Fernbank HDR & lens post-process pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankGradeParams {
    pub first_person: bool,
    pub wetness: f32,
    pub exposure: f32,
    pub fisheye_strength: f32,
}

impl FernbankGradeParams {
    /// Build tuned defaults for the current camera perspective and surface wetness.
    pub fn for_view(first_person: bool, wetness: f32) -> Self {
        let wetness = wetness.clamp(0.0, 1.0);
        Self {
            first_person,
            wetness,
            exposure: DEFAULT_EXPOSURE - wetness * 0.03,
            fisheye_strength: if first_person {
                FISHEYE_K1_FIRST_PERSON
            } else {
                FISHEYE_K1_THIRD_PERSON
            },
        }
    }
}

impl Default for FernbankGradeParams {
    fn default() -> Self {
        Self::for_view(false, 0.0)
    }
}

/// GPU uniform layout (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GradeUniform {
    /// `[fisheye_k1, exposure, wetness, is_srgb]`
    lens_and_tone: [f32; 4],
    /// `[ca_strength, vignette_strength, first_person, _pad]`
    optics: [f32; 4],
}

/// Fullscreen WGSL shader performing:
/// 1. Edge-preserving Brown-Conrady radial barrel/fisheye distortion (`r' = r * (1 + k1 * r^2)`).
/// 2. Minimal radial chromatic aberration near frame edges.
/// 3. Subtle 4-tap highlight bloom/glow.
/// 4. Split-tone sun warmth vs. cool sky shadow depth + AgX-inspired filmic curve.
/// 5. +18% vibrance/saturation lift + subtle optical vignette.
pub const FERNBANK_GRADE_WGSL: &str = r#"
struct GradeUniform {
    lens_and_tone: vec4f, // x: k1, y: exposure, z: wetness, w: is_srgb
    optics: vec4f,        // x: ca_strength, y: vignette_strength, z: first_person, w: pad
}

@group(0) @binding(0) var<uniform> params: GradeUniform;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_sampler: sampler;

struct VertexOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VertexOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    // Flip Y so UV (0, 0) is top-left of the texture.
    let pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return VertexOut(pos, uv);
}

fn to_linear(c: vec3f) -> vec3f {
    return select(pow(max(c, vec3f(0.0)), vec3f(2.2)), max(c, vec3f(0.0)), params.lens_and_tone.w > 0.5);
}

fn to_output(c: vec3f) -> vec3f {
    let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
    return select(pow(clamped, vec3f(1.0 / 2.2)), clamped, params.lens_and_tone.w > 0.5);
}

fn remap_fisheye(uv: vec2f, k1: f32) -> vec2f {
    let p = uv * 2.0 - 1.0;
    let r2 = dot(p, p);
    // Edge-preserving zoom compensation: corners have r^2 = 2.0, so dividing by
    // (1 + 2 * k1) keeps every corner inside [-1, 1] with zero black borders.
    let k = max(k1, 0.0);
    let scale = 1.0 + 2.0 * k;
    let distorted = p * ((1.0 + k * r2) / scale);
    return clamp(distorted * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
}

fn agx_curve(x: vec3f) -> vec3f {
    // Smooth AgX-inspired S-curve: power toe deepens washed-out grey shadows
    // while the rational shoulder rolls off HDR highlights cleanly without clipping.
    let v = max(x, vec3f(0.0));
    let u = pow(v, vec3f(1.18));
    return (u * (2.40 * u + 0.08)) / (u * (2.35 * u + 0.62) + 0.18);
}

fn agx_grade(rgb_in: vec3f, exposure: f32, wetness: f32) -> vec3f {
    var c = max(rgb_in, vec3f(0.0)) * exposure;

    // Split-tone: cool sky shadows vs. warm golden sun highlights.
    let luma_in = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let shadow_w = 1.0 - smoothstep(0.0, 0.34, luma_in);
    let hi_w = smoothstep(0.30, 0.95, luma_in);
    let cool_shadow = mix(vec3f(0.93, 0.98, 1.08), vec3f(0.90, 0.97, 1.11), wetness);
    let warm_hi = mix(vec3f(1.07, 1.01, 0.93), vec3f(1.03, 1.00, 0.97), wetness);
    c *= mix(vec3f(1.0), cool_shadow, shadow_w * 0.55);
    c *= mix(vec3f(1.0), warm_hi, hi_w * 0.50);

    // AgX inset matrix (column-major in WGSL, rows sum to 1.0 to preserve white).
    let inset = mat3x3f(
        vec3f(0.842479, 0.042328, 0.042376),
        vec3f(0.078434, 0.878469, 0.078434),
        vec3f(0.079224, 0.079166, 0.879143),
    );
    let outset = mat3x3f(
        vec3f( 1.196879, -0.052897, -0.052972),
        vec3f(-0.098021,  1.151903, -0.098043),
        vec3f(-0.099030, -0.098961,  1.151074),
    );

    let mapped = outset * agx_curve(inset * c);
    c = max(mapped, vec3f(0.0));

    // +18% vibrance-weighted saturation lift so natural foliage & materials pop.
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let max_c = max(c.r, max(c.g, c.b));
    let min_c = min(c.r, min(c.g, c.b));
    let sat = max_c - min_c;
    let vibrance = 1.0 + 0.18 * (1.0 - sat * 0.35);
    c = max(mix(vec3f(luma), c, vibrance), vec3f(0.0));
    return c;
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
    let k1 = params.lens_and_tone.x;
    let exposure = params.lens_and_tone.y;
    let wetness = params.lens_and_tone.z;
    let ca_strength = params.optics.x;
    let vignette_strength = params.optics.y;

    let uv_base = remap_fisheye(in.uv, k1);
    let centered = in.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);

    // Minimal optical chromatic aberration ramping smoothly toward the edges.
    let ca_shift = centered * (ca_strength * r2 * 0.5);
    let uv_r = clamp(uv_base + ca_shift, vec2f(0.0), vec2f(1.0));
    let uv_b = clamp(uv_base - ca_shift, vec2f(0.0), vec2f(1.0));

    let raw_r = textureSampleLevel(scene_tex, scene_sampler, uv_r, 0.0).r;
    let raw_g = textureSampleLevel(scene_tex, scene_sampler, uv_base, 0.0).g;
    let raw_b = textureSampleLevel(scene_tex, scene_sampler, uv_b, 0.0).b;
    var linear = to_linear(vec3f(raw_r, raw_g, raw_b));

    // Subtle 4-tap diagonal highlight bloom/glow.
    let dim = vec2f(textureDimensions(scene_tex, 0));
    let texel = 2.5 / max(dim, vec2f(1.0));
    let b0 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_base + vec2f( texel.x,  texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b1 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_base + vec2f(-texel.x,  texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b2 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_base + vec2f( texel.x, -texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b3 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_base + vec2f(-texel.x, -texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let avg_nb = (b0 + b1 + b2 + b3) * 0.25;
    let bloom = max(avg_nb - vec3f(0.72), vec3f(0.0)) * vec3f(1.05, 1.00, 0.94);
    linear += bloom * 0.14;

    var graded = agx_grade(linear, exposure, wetness);

    // Subtle optical vignette.
    let vignette = 1.0 - vignette_strength * smoothstep(0.32, 1.85, r2);
    graded *= vignette;

    return vec4f(to_output(graded), 1.0);
}
"#;

/// Live `wgpu 30` fullscreen HDR grading & wide-angle lens distortion pass for Fernbank.
#[derive(Debug)]
pub struct FernbankGradePass {
    format: TextureFormat,
    pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    uniform: Buffer,
    sampler: Sampler,
}

impl FernbankGradePass {
    /// Compile the WGSL shader and build the fullscreen render pipeline for `format`.
    pub fn new(device: &Device, format: TextureFormat) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fernbank HDR & lens grade"),
            source: ShaderSource::Wgsl(FERNBANK_GRADE_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank grade bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Fernbank grade pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank grade pipeline"),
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
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("Fernbank grade uniform"),
            size: std::mem::size_of::<GradeUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Fernbank grade linear sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Ok(Self {
            format,
            pipeline,
            bind_group_layout,
            uniform,
            sampler,
        })
    }

    /// Run the fullscreen HDR grade + lens pass from `src_view` into `dst_view`.
    pub fn render(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        src_view: &TextureView,
        dst_view: &TextureView,
        params: FernbankGradeParams,
    ) {
        let uniform_data = GradeUniform {
            lens_and_tone: [
                params.fisheye_strength.max(0.0),
                params.exposure.max(0.05),
                params.wetness.clamp(0.0, 1.0),
                f32::from(self.format.is_srgb()),
            ],
            optics: [
                CHROMATIC_ABERRATION_STRENGTH,
                VIGNETTE_STRENGTH,
                f32::from(params.first_person),
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform_data));

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank grade frame inputs"),
            layout: &self.bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(src_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Fernbank HDR & lens grade"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// CPU mirror of the Brown-Conrady edge-preserving fisheye UV remap used by `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn remap_fisheye_uv(uv: [f32; 2], k1: f32) -> [f32; 2] {
    let px = uv[0] * 2.0 - 1.0;
    let py = uv[1] * 2.0 - 1.0;
    let r2 = px * px + py * py;
    let k = k1.max(0.0);
    let scale = 1.0 + 2.0 * k;
    let factor = (1.0 + k * r2) / scale;
    [
        (px * factor * 0.5 + 0.5).clamp(0.0, 1.0),
        (py * factor * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

/// CPU mirror of the AgX-inspired HDR grading & split-tone curve used by `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn apply_agx_grade(rgb_in: [f32; 3], exposure: f32, wetness: f32) -> [f32; 3] {
    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    fn mix(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
    fn agx_scalar(x: f32) -> f32 {
        let v = x.max(0.0);
        let u = v.powf(1.18);
        (u * (2.40 * u + 0.08)) / (u * (2.35 * u + 0.62) + 0.18)
    }

    let w = wetness.clamp(0.0, 1.0);
    let mut c = [
        rgb_in[0].max(0.0) * exposure,
        rgb_in[1].max(0.0) * exposure,
        rgb_in[2].max(0.0) * exposure,
    ];
    let luma_in = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let shadow_w = 1.0 - smoothstep(0.0, 0.34, luma_in);
    let hi_w = smoothstep(0.30, 0.95, luma_in);
    let cool_shadow = [
        mix(0.93, 0.90, w),
        mix(0.98, 0.97, w),
        mix(1.08, 1.11, w),
    ];
    let warm_hi = [
        mix(1.07, 1.03, w),
        mix(1.01, 1.00, w),
        mix(0.93, 0.97, w),
    ];
    for i in 0..3 {
        c[i] *= mix(1.0, cool_shadow[i], shadow_w * 0.55);
        c[i] *= mix(1.0, warm_hi[i], hi_w * 0.50);
    }

    let inset = [
        0.842479 * c[0] + 0.078434 * c[1] + 0.079224 * c[2],
        0.042328 * c[0] + 0.878469 * c[1] + 0.079166 * c[2],
        0.042376 * c[0] + 0.078434 * c[1] + 0.879143 * c[2],
    ];
    let curved = [
        agx_scalar(inset[0]),
        agx_scalar(inset[1]),
        agx_scalar(inset[2]),
    ];
    let mut mapped = [
        (1.196879 * curved[0] - 0.098021 * curved[1] - 0.099030 * curved[2]).max(0.0),
        (-0.052897 * curved[0] + 1.151903 * curved[1] - 0.098961 * curved[2]).max(0.0),
        (-0.052972 * curved[0] - 0.098043 * curved[1] + 1.151074 * curved[2]).max(0.0),
    ];

    let luma = 0.2126 * mapped[0] + 0.7152 * mapped[1] + 0.0722 * mapped[2];
    let max_c = mapped[0].max(mapped[1]).max(mapped[2]);
    let min_c = mapped[0].min(mapped[1]).min(mapped[2]);
    let sat = max_c - min_c;
    let vibrance = 1.0 + 0.18 * (1.0 - sat * 0.35);
    for ch in &mut mapped {
        *ch = mix(luma, *ch, vibrance).max(0.0);
    }
    mapped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agx_grade_lifts_contrast_and_preserves_highlights() {
        let shadow = apply_agx_grade([0.08, 0.08, 0.08], DEFAULT_EXPOSURE, 0.0);
        let mid = apply_agx_grade([0.38, 0.36, 0.34], DEFAULT_EXPOSURE, 0.0);
        let bright_sun = apply_agx_grade([1.8, 1.65, 1.4], DEFAULT_EXPOSURE, 0.0);
        let extreme_hdr = apply_agx_grade([4.5, 4.2, 3.8], DEFAULT_EXPOSURE, 0.0);

        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        // Shadow depth is richer than flat grey, while midtones gain dynamic contrast.
        assert!(luma(shadow) < 0.075, "shadow should deepen: {shadow:?}");
        assert!(
            luma(mid) / luma(shadow) > 5.5,
            "mid-to-shadow contrast ratio should lift: mid={mid:?}, shadow={shadow:?}"
        );
        // Cool sky shadow tint vs. warm highlight rolloff.
        assert!(shadow[2] > shadow[0], "shadows should lean cool: {shadow:?}");
        assert!(bright_sun[0] > bright_sun[2], "highlights should stay warm: {bright_sun:?}");
        // HDR highlights roll off smoothly without NaN or clipping inversion.
        assert!(luma(extreme_hdr) > luma(bright_sun));
        assert!(extreme_hdr.iter().all(|v| v.is_finite() && *v <= 1.05));
    }

    #[test]
    fn fisheye_uv_remap_keeps_center_fixed_and_avoids_black_corners() {
        for k1 in [FISHEYE_K1_THIRD_PERSON, FISHEYE_K1_FIRST_PERSON, 0.08] {
            let center = remap_fisheye_uv([0.5, 0.5], k1);
            assert!((center[0] - 0.5).abs() < 1e-6);
            assert!((center[1] - 0.5).abs() < 1e-6);

            // Corners must map onto the valid [0, 1] boundary with zero black border.
            for corner in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                let mapped = remap_fisheye_uv(corner, k1);
                assert!((mapped[0] - corner[0]).abs() < 1e-5, "corner {corner:?} -> {mapped:?}");
                assert!((mapped[1] - corner[1]).abs() < 1e-5, "corner {corner:?} -> {mapped:?}");
            }

            // Interior edge midpoints are pulled slightly inward (barrel magnification).
            let right_edge = remap_fisheye_uv([1.0, 0.5], k1);
            assert!(right_edge[0] < 1.0 && right_edge[0] > 0.9);
            assert!((right_edge[1] - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn fernbank_grade_wgsl_validates_on_wgpu_device() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank grade test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        for format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba8Unorm] {
            let pass = FernbankGradePass::new(&device, format)
                .expect("FERNBANK_GRADE_WGSL should compile and validate cleanly");

            let desc = TextureDescriptor {
                label: Some("Grade test target"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            };
            let src = device.create_texture(&desc).create_view(&Default::default());
            let dst = device.create_texture(&desc).create_view(&Default::default());

            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.render(
                &device,
                &queue,
                &mut encoder,
                &src,
                &dst,
                FernbankGradeParams::for_view(true, 0.25),
            );
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "Fernbank grade render pass should produce zero wgpu validation errors for {format:?}"
            );
        }
    }
}
