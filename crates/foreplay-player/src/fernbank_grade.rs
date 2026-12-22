// SPDX-License-Identifier: MPL-2.0
//! Fernbank HDR filmic grading (AgX-inspired), subtle wide-angle barrel/fisheye
//! lens distortion, edge-preserving Contrast Adaptive Sharpening (CAS),
//! distance-adaptive atmospheric aerial perspective + sun-shaft contrast,
//! radial volumetric sun god-rays, peripheral optical softness, deterministic
//! micro film-grain, rain-wetness lens micro-sheen, and radial lens
//! water-droplet refraction beads.
//!
//! Strictly gated to `AssetProfile::Fernbank` in `hyper_draw.rs` so Track H
//! (`--hyper`) remains 100% pixel-identical and the HUD (drawn after grade) stays
//! razor-sharp.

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
    /// `[fisheye_k1, exposure, wetness, dst_is_srgb]`
    lens_and_tone: [f32; 4],
    /// `[ca_strength, vignette_strength, first_person, src_is_srgb]`
    optics: [f32; 4],
}

/// Fullscreen WGSL shader performing:
/// 1. Edge-preserving Brown-Conrady radial barrel/fisheye distortion (`r' = r * (1 + k1 * r^2)`).
/// 2. Radial lens water-droplet refraction beads & sunlight rim shimmer (`wetness > 0.05`).
/// 3. Minimal radial chromatic aberration near frame edges.
/// 4. Edge-preserving Contrast Adaptive Sharpening (CAS) for crisp terrain, foliage, & car paint.
/// 5. Subtle 4-tap highlight bloom/glow + peripheral optical softness (`r > 0.72`).
/// 6. Distance-adaptive atmospheric aerial perspective + sun-shaft contrast (`luma > 0.82`).
/// 7. Split-tone sun warmth vs. cool sky shadow depth + AgX-inspired filmic curve.
/// 8. +18% vibrance/saturation lift + rain-wetness lens micro-sheen (`wetness > 0.2`).
/// 9. Subtle optical vignette + deterministic sub-1% perceptual luminance film-grain.
pub const FERNBANK_GRADE_WGSL: &str = r#"
struct GradeUniform {
    lens_and_tone: vec4f, // x: k1, y: exposure, z: wetness, w: dst_is_srgb
    optics: vec4f,        // x: ca_strength, y: vignette_strength, z: first_person, w: src_is_srgb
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
    return select(pow(max(c, vec3f(0.0)), vec3f(2.2)), max(c, vec3f(0.0)), params.optics.w > 0.5);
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

fn hash22(p: vec2f) -> vec2f {
    let p3 = fract(vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.1030, 0.0973));
    let p3s = p3 + dot(p3, vec3f(p3.y, p3.z, p3.x) + 33.33);
    return fract((vec2f(p3s.x, p3s.x) + vec2f(p3s.y, p3s.z)) * vec2f(p3s.z, p3s.y));
}

// Evaluates deterministic circular water-droplet beads on the outer lens rim when wetness > 0.05.
// Returns vec4f(uv_offset.x, uv_offset.y, mask, sun_shimmer).
fn eval_lens_droplets(uv: vec2f, centered: vec2f, r: f32, wetness: f32) -> vec4f {
    let wet_act = smoothstep(0.05, 0.65, wetness);
    let rim_mask = smoothstep(0.50, 0.84, r);
    if (wet_act <= 0.001 || rim_mask <= 0.001) {
        return vec4f(0.0);
    }

    let grid_uv = uv * vec2f(16.0, 9.0);
    let cell = floor(grid_uv);
    let local = fract(grid_uv) - 0.5;
    let rnd = hash22(cell);

    // Droplet density scales smoothly with wetness.
    if (rnd.x > 0.22 + 0.58 * wet_act) {
        return vec4f(0.0);
    }

    let jitter = (rnd - 0.5) * 0.48;
    let delta = local - jitter;
    let radius = mix(0.12, 0.28, rnd.y) * (0.75 + 0.25 * wet_act);
    let dist = length(delta);
    if (dist >= radius) {
        return vec4f(0.0);
    }

    let d_norm = dist / max(radius, 0.001);
    let edge = 1.0 - smoothstep(0.72, 1.0, d_norm);
    let dome = sqrt(max(1.0 - d_norm * d_norm, 0.0));
    let normal_2d = delta / max(radius, 0.001);

    // Spherical refraction offset magnifies and bends light inside the bead.
    let refract_offset = -normal_2d * (0.022 * dome * rim_mask * wet_act);

    // Sunlight rim shimmer oriented toward the upper-sky sun anchor (0.5, 0.18).
    let to_sun = normalize(vec2f(0.0, -0.65) - centered * 0.35);
    let spec_align = max(dot(normal_2d, to_sun), 0.0);
    let shimmer = pow(spec_align, 6.0) * edge * rim_mask * wet_act * 0.55;

    return vec4f(refract_offset.x, refract_offset.y, edge * rim_mask * wet_act, shimmer);
}

// Edge-preserving FidelityFX-style Contrast Adaptive Sharpening (CAS) in HDR linear space.
fn apply_cas_5tap(
    center: vec3f,
    n: vec3f,
    s: vec3f,
    e: vec3f,
    w: vec3f,
    sharpness: f32,
) -> vec3f {
    let mn = min(center, min(min(n, s), min(e, w)));
    let mx = max(center, max(max(n, s), max(e, w)));
    let luma_mn = dot(mn, vec3f(0.2126, 0.7152, 0.0722));
    let luma_mx = dot(mx, vec3f(0.2126, 0.7152, 0.0722));

    // Normalize into [0, 1] relative to local HDR peak so bright highlights never ring.
    let norm_peak = max(luma_mx, 1.0);
    let amp = clamp(min(luma_mn / norm_peak, max(1.0 - luma_mx / norm_peak, 0.0)) / max(luma_mx / norm_peak, 1e-4), 0.0, 1.0);
    let weight = -sqrt(amp) * mix(0.0, 0.155, clamp(sharpness, 0.0, 1.0));
    let sharpened = (center + (n + s + e + w) * weight) / max(1.0 + 4.0 * weight, 0.25);
    return clamp(sharpened, mn, mx);
}

fn god_ray_threshold(rgb: vec3f) -> vec3f {
    // Strictly zero for luma <= 0.82 so midtones and shadowed silhouettes never wash out;
    // soft-knee ramp lifts bright sunlit sky/sun luminance smoothly.
    let luma = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
    let excess = max(luma - 0.82, 0.0);
    let mask = excess / (0.18 + excess);
    return rgb * mask;
}

fn film_grain_noise(pixel_pos: vec2f) -> f32 {
    // Deterministic interleaved gradient noise in [-1.0, 1.0] to eliminate 8-bit sky banding.
    let p = floor(pixel_pos);
    let n = fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
    return n * 2.0 - 1.0;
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

    // Rain-wetness lens micro-sheen: active only when wetness > 0.2.
    // Gently deepens contrast and adds a cool rain-sheen specular lift on bright highlights.
    let rain_t = smoothstep(0.2, 1.0, wetness);
    if (rain_t > 0.0) {
        let pivot = vec3f(0.36);
        let contrast = 1.0 + 0.08 * rain_t;
        c = max((c - pivot) * contrast + pivot, vec3f(0.0));
        let wet_luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
        let sheen_mask = smoothstep(0.58, 0.96, wet_luma);
        c += vec3f(0.84, 0.94, 1.12) * (0.045 * rain_t * sheen_mask);
    }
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
    let r = sqrt(r2);

    // Radial lens water-droplet refraction beads on outer rim when wetness > 0.05.
    let droplet = eval_lens_droplets(uv_base, centered, r, wetness);
    let uv_lens = clamp(uv_base + droplet.xy, vec2f(0.0), vec2f(1.0));

    // Minimal optical chromatic aberration ramping smoothly toward the edges.
    let ca_shift = centered * (ca_strength * r2 * 0.5);
    let uv_r = clamp(uv_lens + ca_shift, vec2f(0.0), vec2f(1.0));
    let uv_b = clamp(uv_lens - ca_shift, vec2f(0.0), vec2f(1.0));

    let raw_r = textureSampleLevel(scene_tex, scene_sampler, uv_r, 0.0).r;
    let raw_g = textureSampleLevel(scene_tex, scene_sampler, uv_lens, 0.0).g;
    let raw_b = textureSampleLevel(scene_tex, scene_sampler, uv_b, 0.0).b;
    var linear = to_linear(vec3f(raw_r, raw_g, raw_b));

    // Edge-preserving CAS (Contrast Adaptive Sharpening) on 1-texel cardinal neighbors.
    let dim = vec2f(textureDimensions(scene_tex, 0));
    let px1 = 1.0 / max(dim, vec2f(1.0));
    let n_lin = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f(0.0, -px1.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let s_lin = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f(0.0,  px1.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let e_lin = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f( px1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let w_lin = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f(-px1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb);

    // Ultra-subtle peripheral optical softness blended strictly outside r > 0.72.
    let edge_soft = smoothstep(0.72, 1.38, r) * 0.18;
    let cas_strength = (1.0 - edge_soft * 4.5) * (1.0 - droplet.z * 0.85);
    linear = apply_cas_5tap(linear, n_lin, s_lin, e_lin, w_lin, max(cas_strength, 0.0));

    // Subtle 4-tap diagonal highlight bloom/glow.
    let texel = 2.5 / max(dim, vec2f(1.0));
    let b0 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f( texel.x,  texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b1 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f(-texel.x,  texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b2 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f( texel.x, -texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let b3 = to_linear(textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2f(-texel.x, -texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let avg_nb = (b0 + b1 + b2 + b3) * 0.25;

    linear = mix(linear, avg_nb, edge_soft);

    let bloom = max(avg_nb - vec3f(0.72), vec3f(0.0)) * vec3f(1.05, 1.00, 0.94);
    linear += bloom * 0.14;

    // Distance-adaptive atmospheric aerial perspective: subtle Rayleigh/Mie scatter near horizon.
    let sun_anchor = vec2f(0.5, 0.18);
    let dist_sun = length(uv_base - sun_anchor);
    let local_contrast = length(max(max(n_lin, s_lin), max(e_lin, w_lin)) - min(min(n_lin, s_lin), min(e_lin, w_lin)));
    let horizon_band = smoothstep(0.68, 0.24, uv_base.y) * smoothstep(0.04, 0.26, uv_base.y);
    let dist_flatness = 1.0 - smoothstep(0.03, 0.22, local_contrast);
    let aerial_t = horizon_band * dist_flatness * mix(0.055, 0.11, wetness);
    let sun_align = exp(-dist_sun * 2.6);
    let aerial_tint = mix(vec3f(0.74, 0.87, 1.04), vec3f(1.08, 0.95, 0.76), sun_align * (1.0 - wetness * 0.6));
    linear = mix(linear, aerial_tint * max(dot(linear, vec3f(0.2126, 0.7152, 0.0722)), 0.22), aerial_t);

    // 6-tap exponentially decaying radial volumetric sun god-rays toward upper-sky anchor.
    let march_step = (sun_anchor - uv_base) * (0.45 / 6.0);
    var ray_uv = uv_base;
    var ray_accum = vec3f(0.0);
    var decay = 1.0;
    var weight_sum = 0.0;
    for (var i: i32 = 0; i < 6; i = i + 1) {
        ray_uv = clamp(ray_uv + march_step, vec2f(0.0), vec2f(1.0));
        let tap = to_linear(textureSampleLevel(scene_tex, scene_sampler, ray_uv, 0.0).rgb);
        ray_accum += god_ray_threshold(tap) * decay;
        weight_sum += decay;
        decay *= 0.72;
    }
    let radial_fade = mix(1.0, 0.35, smoothstep(0.25, 1.15, dist_sun));
    let sun_clarity = mix(1.0, 0.45, wetness);
    let shaft_contrast = mix(0.88, 1.24, sun_align);
    let shafts = (ray_accum / max(weight_sum, 0.001)) * vec3f(1.08, 0.97, 0.82) * (0.13 * radial_fade * sun_clarity * shaft_contrast);
    linear += shafts;

    // Subtle sunlight rim shimmer on refracting lens water droplets.
    linear += vec3f(1.05, 1.02, 0.96) * droplet.w;

    var graded = agx_grade(linear, exposure, wetness);

    // Subtle optical vignette.
    let vignette = 1.0 - vignette_strength * smoothstep(0.32, 1.85, r2);
    graded *= vignette;

    // Deterministic sub-1% perceptual luminance film-grain to eliminate 8-bit sky gradient banding.
    let grain_luma = dot(graded, vec3f(0.2126, 0.7152, 0.0722));
    let grain_env = smoothstep(0.02, 0.18, grain_luma) * (1.0 - 0.35 * smoothstep(0.80, 1.0, grain_luma));
    let grain = film_grain_noise(in.pos.xy) * (0.0055 * grain_env);
    graded = max(graded + vec3f(grain), vec3f(0.0));

    return vec4f(to_output(graded), 1.0);
}
"#;

/// Live `wgpu 30` fullscreen HDR grading & wide-angle lens distortion pass for Fernbank.
#[derive(Debug)]
pub struct FernbankGradePass {
    src_format: TextureFormat,
    format: TextureFormat,
    pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    uniform: Buffer,
    sampler: Sampler,
    cached_bind_group: std::sync::Mutex<Option<(TextureView, BindGroup)>>,
}

impl FernbankGradePass {
    /// Compile the WGSL shader and build the fullscreen render pipeline for `format`
    /// (assuming source and destination share `format`).
    #[allow(dead_code)]
    pub fn new(device: &Device, format: TextureFormat) -> Result<Self, String> {
        Self::new_hdr(device, format, format)
    }

    /// Compile the WGSL shader and build the fullscreen render pipeline reading from
    /// `src_format` (e.g., `TextureFormat::Rgba16Float` HDR offscreen target) and
    /// writing into swapchain/output `dst_format`.
    pub fn new_hdr(
        device: &Device,
        src_format: TextureFormat,
        dst_format: TextureFormat,
    ) -> Result<Self, String> {
        let format = dst_format;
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
            src_format,
            format,
            pipeline,
            bind_group_layout,
            uniform,
            sampler,
            cached_bind_group: std::sync::Mutex::new(None),
        })
    }

    /// Format expected for the pre-grade offscreen scene texture.
    #[allow(dead_code)]
    pub fn src_format(&self) -> TextureFormat {
        self.src_format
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
                f32::from(self.src_format.is_srgb()),
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform_data));

        let mut cache = self
            .cached_bind_group
            .lock()
            .expect("Fernbank grade bind group cache lock poisoned");
        if cache
            .as_ref()
            .is_none_or(|(cached_view, _)| cached_view != src_view)
        {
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
            *cache = Some((src_view.clone(), bind_group));
        }
        let bind_group = &cache.as_ref().unwrap().1;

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
        pass.set_bind_group(0, bind_group, &[]);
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
    let cool_shadow = [mix(0.93, 0.90, w), mix(0.98, 0.97, w), mix(1.08, 1.11, w)];
    let warm_hi = [mix(1.07, 1.03, w), mix(1.01, 1.00, w), mix(0.93, 0.97, w)];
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

    let rain_t = smoothstep(0.2, 1.0, w);
    if rain_t > 0.0 {
        let contrast = 1.0 + 0.08 * rain_t;
        for ch in &mut mapped {
            *ch = ((*ch - 0.36) * contrast + 0.36).max(0.0);
        }
        let wet_luma = 0.2126 * mapped[0] + 0.7152 * mapped[1] + 0.0722 * mapped[2];
        let sheen_mask = smoothstep(0.58, 0.96, wet_luma);
        let sheen = [0.84, 0.94, 1.12];
        for i in 0..3 {
            mapped[i] += sheen[i] * (0.045 * rain_t * sheen_mask);
        }
    }
    mapped
}

/// CPU mirror of the radial sun god-ray luminance threshold (`luma > 0.82`) in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn god_ray_threshold(rgb: [f32; 3]) -> [f32; 3] {
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let excess = (luma - 0.82).max(0.0);
    let mask = excess / (0.18 + excess);
    [rgb[0] * mask, rgb[1] * mask, rgb[2] * mask]
}

/// CPU mirror of the 6-tap exponentially decaying radial god-ray accumulator in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn compute_god_ray_shafts(taps: &[[f32; 3]; 6], uv_base: [f32; 2], wetness: f32) -> [f32; 3] {
    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    fn mix(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
    let mut accum = [0.0f32; 3];
    let mut decay = 1.0f32;
    let mut weight_sum = 0.0f32;
    for tap in taps {
        let contrib = god_ray_threshold(*tap);
        for i in 0..3 {
            accum[i] += contrib[i] * decay;
        }
        weight_sum += decay;
        decay *= 0.72;
    }
    let dx = uv_base[0] - 0.5;
    let dy = uv_base[1] - 0.18;
    let dist_sun = (dx * dx + dy * dy).sqrt();
    let radial_fade = mix(1.0, 0.35, smoothstep(0.25, 1.15, dist_sun));
    let sun_clarity = mix(1.0, 0.45, wetness.clamp(0.0, 1.0));
    let warm_tint = [1.08, 0.97, 0.82];
    let scale = (0.13 * radial_fade * sun_clarity) / weight_sum.max(0.001);
    [
        accum[0] * warm_tint[0] * scale,
        accum[1] * warm_tint[1] * scale,
        accum[2] * warm_tint[2] * scale,
    ]
}

/// CPU mirror of peripheral optical softness (`r > 0.72`) and sub-1% perceptual grain in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn peripheral_softness_weight(uv: [f32; 2]) -> f32 {
    let cx = uv[0] * 2.0 - 1.0;
    let cy = uv[1] * 2.0 - 1.0;
    let r = (cx * cx + cy * cy).sqrt();
    let t = ((r - 0.72) / (1.38 - 0.72)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t) * 0.18
}

/// CPU mirror of deterministic interleaved-gradient film-grain delta in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn film_grain_delta(pixel_pos: [f32; 2], luma: f32) -> f32 {
    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    let px = pixel_pos[0].floor();
    let py = pixel_pos[1].floor();
    let inner = (px * 0.06711056 + py * 0.00583715).fract();
    let n = (52.9829189 * inner).fract() * 2.0 - 1.0;
    let env = smoothstep(0.02, 0.18, luma) * (1.0 - 0.35 * smoothstep(0.80, 1.0, luma));
    n * (0.0055 * env)
}

/// CPU mirror of the 5-tap edge-preserving Contrast Adaptive Sharpening (CAS) in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn apply_cas_5tap_cpu(
    center: [f32; 3],
    n: [f32; 3],
    s: [f32; 3],
    e: [f32; 3],
    w: [f32; 3],
    sharpness: f32,
) -> [f32; 3] {
    let mut mn = [0.0f32; 3];
    let mut mx = [0.0f32; 3];
    for i in 0..3 {
        mn[i] = center[i].min(n[i]).min(s[i]).min(e[i]).min(w[i]);
        mx[i] = center[i].max(n[i]).max(s[i]).max(e[i]).max(w[i]);
    }
    let luma_mn = 0.2126 * mn[0] + 0.7152 * mn[1] + 0.0722 * mn[2];
    let luma_mx = 0.2126 * mx[0] + 0.7152 * mx[1] + 0.0722 * mx[2];
    let norm_peak = luma_mx.max(1.0);
    let amp = ((luma_mn / norm_peak).min((1.0 - luma_mx / norm_peak).max(0.0))
        / (luma_mx / norm_peak).max(1e-4))
    .clamp(0.0, 1.0);
    let weight = -amp.sqrt() * (0.155 * sharpness.clamp(0.0, 1.0));
    let denom = (1.0 + 4.0 * weight).max(0.25);
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let sharpened = (center[i] + (n[i] + s[i] + e[i] + w[i]) * weight) / denom;
        out[i] = sharpened.clamp(mn[i], mx[i]);
    }
    out
}

/// CPU mirror of the radial lens water-droplet refraction beads in `FERNBANK_GRADE_WGSL`.
#[cfg(test)]
pub fn eval_lens_droplets_cpu(uv: [f32; 2], wetness: f32) -> [f32; 4] {
    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    fn mix(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
    fn hash22(px: f32, py: f32) -> [f32; 2] {
        let mut p3 = [
            (px * 0.1031).fract(),
            (py * 0.1030).fract(),
            (px * 0.0973).fract(),
        ];
        let d = p3[0] * (p3[1] + 33.33) + p3[1] * (p3[2] + 33.33) + p3[2] * (p3[0] + 33.33);
        for v in &mut p3 {
            *v += d;
        }
        [
            ((p3[0] + p3[1]) * p3[2]).fract(),
            ((p3[0] + p3[2]) * p3[1]).fract(),
        ]
    }
    let cx = uv[0] * 2.0 - 1.0;
    let cy = uv[1] * 2.0 - 1.0;
    let r = (cx * cx + cy * cy).sqrt();
    let wet_act = smoothstep(0.05, 0.65, wetness);
    let rim_mask = smoothstep(0.50, 0.84, r);
    if wet_act <= 0.001 || rim_mask <= 0.001 {
        return [0.0; 4];
    }
    let gx = uv[0] * 16.0;
    let gy = uv[1] * 9.0;
    let cell_x = gx.floor();
    let cell_y = gy.floor();
    let local_x = gx.fract() - 0.5;
    let local_y = gy.fract() - 0.5;
    let rnd = hash22(cell_x, cell_y);
    if rnd[0] > 0.22 + 0.58 * wet_act {
        return [0.0; 4];
    }
    let dx = local_x - (rnd[0] - 0.5) * 0.48;
    let dy = local_y - (rnd[1] - 0.5) * 0.48;
    let radius = mix(0.12, 0.28, rnd[1]) * (0.75 + 0.25 * wet_act);
    let dist = (dx * dx + dy * dy).sqrt();
    if dist >= radius {
        return [0.0; 4];
    }
    let d_norm = dist / radius.max(0.001);
    let edge = 1.0 - smoothstep(0.72, 1.0, d_norm);
    let dome = (1.0 - d_norm * d_norm).max(0.0).sqrt();
    let nx = dx / radius.max(0.001);
    let ny = dy / radius.max(0.001);
    let refract_x = -nx * (0.022 * dome * rim_mask * wet_act);
    let refract_y = -ny * (0.022 * dome * rim_mask * wet_act);
    let sx = -cx * 0.35;
    let sy = -0.65 - cy * 0.35;
    let slen = (sx * sx + sy * sy).sqrt().max(1e-5);
    let spec_align = (nx * (sx / slen) + ny * (sy / slen)).max(0.0);
    let shimmer = spec_align.powf(6.0) * edge * rim_mask * wet_act * 0.55;
    [refract_x, refract_y, edge * rim_mask * wet_act, shimmer]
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
        assert!(
            shadow[2] > shadow[0],
            "shadows should lean cool: {shadow:?}"
        );
        assert!(
            bright_sun[0] > bright_sun[2],
            "highlights should stay warm: {bright_sun:?}"
        );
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
                assert!(
                    (mapped[0] - corner[0]).abs() < 1e-5,
                    "corner {corner:?} -> {mapped:?}"
                );
                assert!(
                    (mapped[1] - corner[1]).abs() < 1e-5,
                    "corner {corner:?} -> {mapped:?}"
                );
            }

            // Interior edge midpoints are pulled slightly inward (barrel magnification).
            let right_edge = remap_fisheye_uv([1.0, 0.5], k1);
            assert!(right_edge[0] < 1.0 && right_edge[0] > 0.9);
            assert!((right_edge[1] - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn god_ray_threshold_zero_on_midtones_and_lifts_warm_sky_smoothly() {
        // Dark and midtone pixels (luma <= 0.82) must produce strictly 0.0 god-ray energy.
        for dark_or_mid in [
            [0.0, 0.0, 0.0],
            [0.12, 0.18, 0.10],
            [0.45, 0.42, 0.38],
            [0.80, 0.80, 0.80],
            [0.82, 0.82, 0.82],
        ] {
            let out = god_ray_threshold(dark_or_mid);
            assert_eq!(
                out,
                [0.0, 0.0, 0.0],
                "midtone {dark_or_mid:?} must have strictly zero god-ray bleed"
            );
        }

        // Bright sunlit sky / HDR sun lifts monotonically and warmly without NaN or washout.
        let sky_soft = god_ray_threshold([0.92, 0.90, 0.88]);
        let sky_peak = god_ray_threshold([1.15, 1.10, 1.02]);
        let sun_hdr = god_ray_threshold([2.40, 2.25, 1.95]);
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(
            luma(sky_soft) > 0.0,
            "bright sky above 0.82 should lift smoothly"
        );
        assert!(luma(sky_peak) > luma(sky_soft));
        assert!(luma(sun_hdr) > luma(sky_peak));

        let mid_taps = [[0.55, 0.50, 0.46]; 6];
        assert_eq!(
            compute_god_ray_shafts(&mid_taps, [0.5, 0.4], 0.0),
            [0.0, 0.0, 0.0]
        );

        let sky_taps = [[1.15, 1.12, 1.06]; 6];
        let dry_shaft = compute_god_ray_shafts(&sky_taps, [0.5, 0.32], 0.0);
        let wet_shaft = compute_god_ray_shafts(&sky_taps, [0.5, 0.32], 0.85);
        assert!(
            dry_shaft[0] > dry_shaft[2],
            "sun shafts should carry warm golden tint: {dry_shaft:?}"
        );
        assert!(
            luma(dry_shaft) > 0.05 && luma(dry_shaft) < 0.25,
            "shaft lift should be atmospheric: {dry_shaft:?}"
        );
        assert!(
            luma(wet_shaft) < luma(dry_shaft),
            "rain wetness should soften direct sun shafts"
        );
    }

    #[test]
    fn peripheral_softness_grain_and_wetness_sheen_behave_cleanly() {
        // Focal center and inner 72% radius must have zero peripheral softness.
        assert_eq!(peripheral_softness_weight([0.5, 0.5]), 0.0);
        assert_eq!(peripheral_softness_weight([0.85, 0.5]), 0.0); // r = 0.70 <= 0.72
        let corner_soft = peripheral_softness_weight([0.0, 0.0]); // r = sqrt(2)
        assert!(
            corner_soft > 0.10 && corner_soft <= 0.18,
            "corner softness should be subtle: {corner_soft}"
        );

        // Film grain is deterministic and strictly sub-1% perceptual luminance.
        let g1 = film_grain_delta([320.0, 180.0], 0.55);
        let g2 = film_grain_delta([320.0, 180.0], 0.55);
        assert_eq!(g1, g2, "grain must be deterministic");
        assert!(g1.abs() < 0.01, "grain must remain sub-1%: {g1}");
        assert_eq!(
            film_grain_delta([320.0, 180.0], 0.0),
            0.0,
            "pure black should stay clean"
        );

        // Wetness > 0.2 adds subtle cool specular sheen on bright highlights and deepens contrast.
        let dry_hi = apply_agx_grade([1.4, 1.4, 1.4], DEFAULT_EXPOSURE, 0.15);
        let wet_hi = apply_agx_grade([1.4, 1.4, 1.4], DEFAULT_EXPOSURE, 0.85);
        assert!(
            wet_hi[2] - wet_hi[0] > dry_hi[2] - dry_hi[0],
            "wetness > 0.2 should add cool rain-sheen on highlights: dry={dry_hi:?}, wet={wet_hi:?}"
        );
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
            let src = device
                .create_texture(&desc)
                .create_view(&Default::default());
            let dst = device
                .create_texture(&desc)
                .create_view(&Default::default());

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

        // Validate true Rgba16Float HDR source -> swapchain/LDR destination on Metal.
        let hdr_src = device
            .create_texture(&TextureDescriptor {
                label: Some("Grade HDR Rgba16Float test source"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        for dst_format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba8Unorm] {
            let pass = FernbankGradePass::new_hdr(&device, TextureFormat::Rgba16Float, dst_format)
                .expect("FERNBANK_GRADE_WGSL should compile for Rgba16Float HDR source");
            assert_eq!(pass.src_format(), TextureFormat::Rgba16Float);
            let dst = device
                .create_texture(&TextureDescriptor {
                    label: Some("Grade HDR test dst"),
                    size: Extent3d {
                        width: 64,
                        height: 64,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: dst_format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.render(
                &device,
                &queue,
                &mut encoder,
                &hdr_src,
                &dst,
                FernbankGradeParams::for_view(false, 0.35),
            );
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "Fernbank Rgba16Float HDR -> {dst_format:?} grade pass should produce zero wgpu validation errors"
            );
        }
    }

    #[test]
    fn cas_sharpening_preserves_flats_and_enhances_edges_without_ringing() {
        let flat = apply_cas_5tap_cpu(
            [0.42, 0.45, 0.48],
            [0.42, 0.45, 0.48],
            [0.42, 0.45, 0.48],
            [0.42, 0.45, 0.48],
            [0.42, 0.45, 0.48],
            1.0,
        );
        assert!((flat[0] - 0.42).abs() < 1e-6);
        assert!((flat[1] - 0.45).abs() < 1e-6);

        // Brighter center surrounded by darker rock/foliage neighbors should lift contrast within bounds.
        let edge = apply_cas_5tap_cpu(
            [0.62, 0.60, 0.56],
            [0.32, 0.30, 0.28],
            [0.34, 0.32, 0.30],
            [0.30, 0.28, 0.26],
            [0.35, 0.33, 0.31],
            1.0,
        );
        assert!(edge[0] >= 0.62 && edge[0] <= 0.62 + 1e-5);
        // Darker center surrounded by brighter sky should deepen cleanly without going negative.
        let dark_edge = apply_cas_5tap_cpu(
            [0.24, 0.25, 0.26],
            [0.58, 0.60, 0.62],
            [0.55, 0.57, 0.59],
            [0.56, 0.58, 0.60],
            [0.54, 0.56, 0.58],
            1.0,
        );
        assert!(dark_edge[0] <= 0.24 && dark_edge[0] >= 0.0);
    }

    #[test]
    fn lens_droplets_respect_wetness_threshold_and_keep_center_clear() {
        // Dry or mist <= 0.05 produces zero droplet refraction.
        assert_eq!(eval_lens_droplets_cpu([0.08, 0.12], 0.04), [0.0; 4]);
        // Center of lens must always remain unobstructed even in heavy rain.
        assert_eq!(eval_lens_droplets_cpu([0.50, 0.50], 0.95), [0.0; 4]);
        assert_eq!(eval_lens_droplets_cpu([0.62, 0.50], 0.95), [0.0; 4]);

        // Outer lens rim under wetness > 0.05 produces active refracting droplets with shimmer.
        let mut active_hits = 0usize;
        let mut max_shimmer = 0.0f32;
        for gy in 0..36 {
            for gx in 0..64 {
                let uv = [(gx as f32 + 0.5) / 64.0, (gy as f32 + 0.5) / 36.0];
                let d = eval_lens_droplets_cpu(uv, 0.85);
                if d[2] > 0.01 {
                    active_hits += 1;
                    assert!(d[0].abs() > 0.0 || d[1].abs() > 0.0);
                    max_shimmer = max_shimmer.max(d[3]);
                }
            }
        }
        assert!(
            active_hits > 0,
            "expected outer-rim lens droplets at wetness=0.85"
        );
        assert!(
            max_shimmer > 0.01,
            "expected sunlight rim shimmer on droplets"
        );
    }

    #[test]
    fn bind_group_cache_reuses_same_view_and_updates_on_swap() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank grade cache test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let pass = FernbankGradePass::new(&device, TextureFormat::Rgba8Unorm)
            .expect("FernbankGradePass should initialize");
        let desc = TextureDescriptor {
            label: Some("Grade cache test target"),
            size: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let src_a = device
            .create_texture(&desc)
            .create_view(&Default::default());
        let src_b = device
            .create_texture(&desc)
            .create_view(&Default::default());
        let dst = device
            .create_texture(&desc)
            .create_view(&Default::default());

        let guard = device.push_error_scope(ErrorFilter::Validation);
        let run_once = |src: &TextureView| {
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.render(
                &device,
                &queue,
                &mut encoder,
                src,
                &dst,
                FernbankGradeParams::for_view(false, 0.2),
            );
            queue.submit([encoder.finish()]);
            pass.cached_bind_group
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .1
                .clone()
        };
        let bg_a1 = run_once(&src_a);
        let bg_a2 = run_once(&src_a);
        assert_eq!(bg_a1, bg_a2, "same TextureView must reuse cached BindGroup");
        let bg_b = run_once(&src_b);
        assert_ne!(bg_a1, bg_b, "new TextureView must rebuild cached BindGroup");
        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "BindGroup cache hit and swap must produce zero wgpu validation errors"
        );
    }
}
