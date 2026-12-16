// SPDX-License-Identifier: MPL-2.0
//! Live 3D GPU World Props, Translucent Waterfall Curtain, Deformable Vehicles & Arena Renderer.
//!
//! Dual-pipeline Apple Silicon Metal / `wgpu 30` 3D mesh render pass for Fernbank (`--fernbank`),
//! rendering all dynamic 3D world geometry directly into Fernbank's `Rgba16Float` HDR (or sRGB/UNORM)
//! color attachment + `Depth32Float` scene buffer:
//!
//! 1. **Opaque PBR Pipeline (`opaque_pipe`)** — `Depth32Float` write/test:
//!    - CitySample deformable vehicle chassis, wheels, headlights/taillights, flying detached debris.
//!    - Concrete crash barriers & stunt ramps.
//!    - Voyager steel targets, tactical cover walls, and hovering drones.
//!    - X-Tricky snow kickers & carved snow berms.
//!    - Skate3 brushed-steel grind rails, UBER emissive rails, and quarter-pipes.
//!    - Shaded with height-correlated Smith-GGX sun specular, clearcoat car-paint lobe, brushed steel
//!      anisotropy, snow-crystal glints, sky hemisphere bounce, Fresnel rim, HDR emissive bloom cores,
//!      and height-fog aerial perspective.
//!
//! 2. **Translucent Animated Waterfall Curtain Pipeline (`waterfall_pipe`)** — alpha-blended,
//!    `Depth32Float` read-only depth test, double-sided:
//!    - Renders the real 3D curved ballistic waterfall sheet pouring over the Fernbank cliff.
//!    - Multi-layer scrolling vertical whitewater foam streaks, normal-perturbed sunlit specular
//!      sparkles, backlit emerald-turquoise subsurface scattering, aerated plunge-pool mist fade,
//!      and `KeyY` Mountain Flood Surge velocity & boil amplification.
//!
//! Strictly `MPL-2.0` and zero per-frame GPU buffer reallocation once warmed up.

use std::f32::consts::TAU;

use bevy_math::{Mat4, Quat, Vec3};
use wgpu::*;

/// Initial GPU vertex buffer capacity for opaque world props (4,096 vertices = 256 KiB).
pub const INITIAL_OPAQUE_VERTEX_CAPACITY: usize = 4096;
/// Initial GPU vertex buffer capacity for translucent waterfall geometry (1,024 vertices = 64 KiB).
pub const INITIAL_WATERFALL_VERTEX_CAPACITY: usize = 1024;

/// Material kind discriminants packed into [`PropVertex::metal_emissive`]`[2]`.
pub mod material_kind {
    /// Standard Cook-Torrance GGX PBR surface (general props, wood, plastic, painted metal).
    pub const GENERIC_PBR: f32 = 0.0;
    /// CitySample deformable vehicle chassis: dual-lobe clearcoat + subtle metallic flake sparkle.
    pub const CAR_PAINT: f32 = 1.0;
    /// Vehicle wheel rubber with procedural tread rib modulation and dusty sidewall sheen.
    pub const TIRE_RUBBER: f32 = 2.0;
    /// Concrete crash barriers, stunt ramps & foundations with aggregate micro-grain and edge grime.
    pub const CONCRETE: f32 = 3.0;
    /// Voyager steel targets & Skate3 grind rails with directional brushed-metal streaks.
    pub const BRUSHED_STEEL: f32 = 4.0;
    /// X-Tricky snow kickers & carved snow berms with cool blue shadow fill & crystal sparkles.
    pub const SNOW_PACK: f32 = 5.0;
    /// Voyager drone cores, headlights, taillights & UBER rails with pulsing HDR bloom emission.
    pub const EMISSIVE_TECH: f32 = 6.0;
    /// Translucent ballistic waterfall curtain sheet rendered by `waterfall_pipe`.
    pub const WATERFALL: f32 = 7.0;
}

/// GPU-aligned dynamic 3D world-prop vertex (64 bytes = 4 × 16-byte SIMD/GPU lanes, zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PropVertex {
    /// World-space vertex position in meters (Y-up).
    pub pos: [f32; 3],
    /// World-space outward unit normal.
    pub normal: [f32; 3],
    /// Surface UV coordinates (`[u, v]` in `[0, 1]`; for waterfall, `u` = lateral, `v` = cliff-to-plunge).
    pub uv: [f32; 2],
    /// `[r, g, b, roughness]` — linear RGB albedo + perceptual roughness in `[0.04, 1.0]`.
    pub color_rough: [f32; 4],
    /// `[metallic, emissive_strength, material_kind, alpha]`
    /// (for waterfall vertices: `x` = `foam_weight`, `y` = glint boost, `z` = `WATERFALL`, `w` = `alpha`).
    pub metal_emissive: [f32; 4],
}

impl PropVertex {
    /// Vertex attribute descriptors for `PropVertex`.
    pub const ATTRIBS: [VertexAttribute; 5] = vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Float32x4,
    ];

    /// `wgpu` vertex buffer layout matching `PropVertex`.
    pub const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<PropVertex>() as BufferAddress,
        step_mode: VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };

    /// Construct a `PropVertex` with sanitized roughness/metallic/alpha ranges.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
        alpha: f32,
    ) -> Self {
        let n = normal.try_normalize().unwrap_or(Vec3::Y);
        Self {
            pos: pos.to_array(),
            normal: n.to_array(),
            uv,
            color_rough: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                roughness.clamp(0.04, 1.0),
            ],
            metal_emissive: [
                metallic.clamp(0.0, 1.0),
                emissive.max(0.0),
                material_kind,
                alpha.clamp(0.0, 1.0),
            ],
        }
    }
}

/// GPU uniform block for [`FernbankWorldPropsPass`] (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldPropsUniform {
    /// Column-major clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `[eye.x, eye.y, eye.z, time_s]` in world meters and seconds.
    pub eye_time: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, flood_surge]` (unit sun dir, flood surge in `[0, 1]`).
    pub sun_surge: [f32; 4],
    /// `[sun_r, sun_g, sun_b, fog_density]` (HDR sun radiance + aerial fog density).
    pub sun_fog: [f32; 4],
    /// `[sky_r, sky_g, sky_b, linear_target]` (zenith sky tint; `w = 1.0` for HDR/sRGB targets).
    pub sky_meta: [f32; 4],
    /// `[fog_r, fog_g, fog_b, ground_y]` (horizon fog tint + sea/ground height reference).
    pub fog_ground: [f32; 4],
}

/// Derive physically plausible sun radiance, zenith sky tint, and horizon fog color from `sun_dir`.
pub fn atmosphere_for_sun(sun_dir: Vec3) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let elev = sun_dir.y.clamp(-0.3, 1.0);
    let day = ((elev + 0.08) / 0.28).clamp(0.0, 1.0);
    let golden = (1.0 - (elev.max(0.0) / 0.42).clamp(0.0, 1.0)) * day;

    let noon_sun = [2.45_f32, 2.32, 2.10];
    let dusk_sun = [2.65_f32, 1.52, 0.82];
    let night_sun = [0.22_f32, 0.30, 0.48];
    let sun_day = lerp3(noon_sun, dusk_sun, golden);
    let sun_rgb = lerp3(night_sun, sun_day, day);

    let noon_sky = [0.34_f32, 0.56, 0.92];
    let dusk_sky = [0.44_f32, 0.36, 0.52];
    let night_sky = [0.05_f32, 0.08, 0.16];
    let sky_day = lerp3(noon_sky, dusk_sky, golden);
    let sky_rgb = lerp3(night_sky, sky_day, day);

    let noon_fog = [0.64_f32, 0.77, 0.90];
    let dusk_fog = [0.82_f32, 0.58, 0.44];
    let night_fog = [0.06_f32, 0.09, 0.16];
    let fog_day = lerp3(noon_fog, dusk_fog, golden);
    let fog_rgb = lerp3(night_fog, fog_day, day);

    (sun_rgb, sky_rgb, fog_rgb)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Returns `true` when the render target expects linear RGB values directly
/// (either a floating-point HDR attachment like `Rgba16Float` or a hardware sRGB target).
#[inline]
fn target_expects_linear(format: TextureFormat) -> bool {
    format.is_srgb()
        || matches!(
            format,
            TextureFormat::Rgba16Float
                | TextureFormat::Rgba32Float
                | TextureFormat::Rg11b10Ufloat
        )
}

/// WGSL shader module containing both the Opaque PBR World Props pipeline (`vs_opaque`/`fs_opaque`)
/// and the Translucent Animated Waterfall Curtain pipeline (`vs_waterfall`/`fs_waterfall`).
pub const FERNBANK_WORLD_PROPS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct WorldPropsUniform {
    view_proj: mat4x4f,
    eye_time: vec4f,    // xyz: camera eye (m), w: time_s
    sun_surge: vec4f,   // xyz: unit sun dir, w: flood_surge [0..1]
    sun_fog: vec4f,     // rgb: HDR sun radiance, w: fog_density
    sky_meta: vec4f,    // rgb: zenith sky tint, w: linear_target (1.0 = HDR/sRGB, 0.0 = gamma)
    fog_ground: vec4f,  // rgb: horizon fog color, w: ground_y
}

@group(0) @binding(0) var<uniform> u: WorldPropsUniform;

struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
}

fn safe_normalize(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2f(0.0, 0.0));
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn fbm2(p: vec2f) -> f32 {
    var v = 0.0;
    var amp = 0.55;
    var freq = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += amp * value_noise(freq);
        freq = freq * 2.07 + vec2f(17.3, 9.1);
        amp *= 0.5;
    }
    return v;
}

fn d_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn v_smith_ggx_correlated(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ggxv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let ggxl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(ggxv + ggxl, 1e-5);
}

fn f_schlick(vdot_h: f32, f0: vec3f) -> vec3f {
    let f = pow(clamp(1.0 - vdot_h, 0.0, 1.0), 5.0);
    return f0 + (vec3f(1.0) - f0) * f;
}

fn sample_env_sky(dir: vec3f, sun_dir: vec3f, sky_rgb: vec3f, fog_rgb: vec3f, sun_rgb: vec3f) -> vec3f {
    let up = clamp(dir.y, -1.0, 1.0);
    let ground = vec3f(0.11, 0.12, 0.10) * (0.45 + 0.55 * clamp(sun_dir.y + 0.25, 0.0, 1.0));
    let horizon_mix = smoothstep(-0.15, 0.45, up);
    let zenith_mix = smoothstep(0.05, 0.85, up);
    var env = mix(ground, fog_rgb * 0.85, horizon_mix);
    env = mix(env, sky_rgb * 1.15, zenith_mix);
    let sun_glow = pow(max(dot(dir, sun_dir), 0.0), 32.0);
    env += sun_rgb * (0.28 * sun_glow);
    return env;
}

fn apply_height_fog(color: vec3f, world_pos: vec3f, view_dir: vec3f) -> vec3f {
    let eye = u.eye_time.xyz;
    let sun_dir = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));
    let dist = length(world_pos - eye);
    let density = u.sun_fog.w;
    let h_above = max(world_pos.y - u.fog_ground.w, 0.0);
    let height_att = exp(-h_above * 0.018);
    let fog_amount = 1.0 - exp(-dist * density * (0.35 + 0.65 * height_att));
    let mie = pow(max(dot(-view_dir, sun_dir), 0.0), 6.0);
    let fog_color = u.fog_ground.rgb + u.sun_fog.rgb * (0.22 * mie);
    return mix(color, fog_color, clamp(fog_amount, 0.0, 0.88));
}

fn encode_output(linear_rgb: vec3f) -> vec3f {
    let c = max(linear_rgb, vec3f(0.0));
    return select(pow(c, vec3f(1.0 / 2.2)), c, u.sky_meta.w > 0.5);
}

// ============================================================================
// 1. Opaque PBR World Props Pipeline
// ============================================================================

@vertex
fn vs_opaque(in: VertexIn) -> VertexOut {
    let clip = u.view_proj * vec4f(in.pos, 1.0);
    let n = safe_normalize(in.normal, vec3f(0.0, 1.0, 0.0));
    return VertexOut(clip, in.pos, n, in.uv, in.color_rough, in.metal_emissive);
}

@fragment
fn fs_opaque(in: VertexOut) -> @location(0) vec4f {
    let N = safe_normalize(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let V = safe_normalize(u.eye_time.xyz - in.world_pos, vec3f(0.0, 0.0, 1.0));
    let L = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));
    let H = safe_normalize(L + V, N);
    let time = u.eye_time.w;

    var albedo = max(in.color_rough.rgb, vec3f(0.0));
    var roughness = clamp(in.color_rough.w, 0.04, 1.0);
    var metallic = clamp(in.metal_emissive.x, 0.0, 1.0);
    var emissive = max(in.metal_emissive.y, 0.0);
    let kind = in.metal_emissive.z;

    // Material-kind procedural micro-detail without texture bindings.
    var clearcoat = 0.0;
    var snow_glint = 0.0;

    if (kind > 0.5 && kind < 1.5) {
        // MAT_CAR_PAINT: metallic flake shimmer + automotive clearcoat.
        let flake = value_noise(in.world_pos.xz * 26.0 + in.world_pos.yy * 18.0);
        albedo *= 0.94 + 0.12 * flake;
        clearcoat = 0.85;
    } else if (kind >= 1.5 && kind < 2.5) {
        // MAT_TIRE_RUBBER: subtle tread rib grooves and matte dusty rim.
        let tread = 0.86 + 0.14 * sin(in.uv.y * 42.0);
        albedo *= tread;
        roughness = max(roughness, 0.72);
    } else if (kind >= 2.5 && kind < 3.5) {
        // MAT_CONCRETE: aggregate grain + subtle bottom-edge weathering.
        let grain = fbm2(in.world_pos.xz * 2.4 + in.world_pos.xy * 1.9);
        let grime = smoothstep(0.0, 0.35, in.uv.y);
        albedo *= (0.82 + 0.30 * grain) * (0.78 + 0.22 * grime);
        roughness = clamp(roughness + (0.5 - grain) * 0.18, 0.45, 0.98);
    } else if (kind >= 3.5 && kind < 4.5) {
        // MAT_BRUSHED_STEEL: directional brushed streaks along rail/panel UV.
        let brush = value_noise(vec2f(in.uv.x * 6.0, in.uv.y * 64.0));
        albedo *= 0.90 + 0.18 * brush;
        roughness = clamp(roughness + (0.5 - brush) * 0.12, 0.08, 0.55);
    } else if (kind >= 4.5 && kind < 5.5) {
        // MAT_SNOW_PACK: snowpack grain + view-dependent ice crystal glints.
        let drift = value_noise(in.world_pos.xz * 1.6);
        albedo *= 0.94 + 0.08 * drift;
        let cell = floor(in.world_pos.xz * 18.0 + in.world_pos.y * 9.0);
        let rnd = hash21(cell);
        let view_spark = pow(max(dot(H, N), 0.0), 24.0);
        snow_glint = step(0.92, rnd) * view_spark * 2.2;
    } else if (kind >= 5.5 && kind < 6.5) {
        // MAT_EMISSIVE_TECH: subtle harmonic pulse on drone cores / UBER neon rails.
        let pulse = 0.88 + 0.12 * sin(time * 5.2 + in.world_pos.x * 0.7 + in.world_pos.z * 0.7);
        emissive *= pulse;
    }

    let ndotv = max(dot(N, V), 1e-4);
    let ndotl = max(dot(N, L), 0.0);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3f(0.04), albedo, metallic);
    let d_term = d_ggx(ndoth, roughness);
    let v_term = v_smith_ggx_correlated(ndotv, max(ndotl, 1e-4), roughness);
    let f_term = f_schlick(vdoth, f0);

    let spec = (d_term * v_term) * f_term;
    let kd = (vec3f(1.0) - f_term) * (1.0 - metallic);
    let diffuse = kd * albedo * (1.0 / PI);

    let sun_rgb = u.sun_fog.rgb;
    var color = (diffuse + spec) * sun_rgb * ndotl;

    // Optional clearcoat lobe for deformable CitySample vehicles.
    if (clearcoat > 0.01) {
        let cc_d = d_ggx(ndoth, 0.07);
        let cc_v = v_smith_ggx_correlated(ndotv, max(ndotl, 1e-4), 0.07);
        let cc_f = f_schlick(vdoth, vec3f(0.04));
        color += (cc_d * cc_v) * cc_f * sun_rgb * ndotl * clearcoat;
    }

    // Sky hemisphere ambient + ground bounce + analytical IBL reflection.
    let sky_rgb = u.sky_meta.rgb;
    let fog_rgb = u.fog_ground.rgb;
    let ground_bounce = mix(vec3f(0.10, 0.11, 0.09), vec3f(0.24, 0.34, 0.52), select(0.0, 0.75, kind >= 4.5 && kind < 5.5));
    let hemi = mix(ground_bounce, sky_rgb * 0.85, 0.5 + 0.5 * N.y);
    color += albedo * (1.0 - metallic * 0.85) * hemi * 0.55;

    let R = reflect(-V, N);
    let env_spec = sample_env_sky(R, L, sky_rgb, fog_rgb, sun_rgb);
    let fresnel_view = f_schlick(ndotv, f0);
    let env_strength = mix(0.85, 0.12, roughness * roughness);
    color += env_spec * fresnel_view * env_strength * (0.45 + 0.55 * metallic + 0.45 * clearcoat);

    // Crisp grazing Fresnel rim catching sun + sky.
    let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.0);
    color += (sky_rgb * 0.30 + sun_rgb * 0.14 * max(dot(N, L) * 0.5 + 0.5, 0.0)) * rim * (1.0 - roughness * 0.55);

    // Snow crystal sparkle & HDR emissive glow (triggers AgX bloom in Rgba16Float).
    color += sun_rgb * snow_glint;
    color += albedo * emissive;

    // Height-fog aerial perspective.
    color = apply_height_fog(color, in.world_pos, V);
    return vec4f(encode_output(color), 1.0);
}

// ============================================================================
// 2. Translucent Animated Waterfall Curtain Pipeline
// ============================================================================

@vertex
fn vs_waterfall(in: VertexIn) -> VertexOut {
    let time = u.eye_time.w;
    let surge = clamp(u.sun_surge.w, 0.0, 1.0);
    let n = safe_normalize(in.normal, vec3f(0.0, 0.0, 1.0));

    // Live hydrodynamic curtain undulation amplified during KeyY Mountain Flood Surges.
    let fall_speed = 6.5 + 9.5 * surge;
    let v = in.uv.y;
    let u_coord = in.uv.x;
    let edge_env = sin(clamp(u_coord, 0.0, 1.0) * PI);
    let wave_a = sin(v * 15.0 - time * fall_speed + u_coord * 5.0);
    let wave_b = cos(v * 27.0 - time * (fall_speed * 1.45) - u_coord * 9.0);
    let amp = (0.06 + 0.16 * surge) * edge_env * smoothstep(0.02, 0.25, v);
    let displaced = in.pos + n * ((wave_a * 0.65 + wave_b * 0.35) * amp);

    let clip = u.view_proj * vec4f(displaced, 1.0);
    return VertexOut(clip, displaced, n, in.uv, in.color_rough, in.metal_emissive);
}

@fragment
fn fs_waterfall(in: VertexOut) -> @location(0) vec4f {
    let time = u.eye_time.w;
    let surge = clamp(u.sun_surge.w, 0.0, 1.0);
    let V = safe_normalize(u.eye_time.xyz - in.world_pos, vec3f(0.0, 0.0, 1.0));
    let L = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));

    // Double-sided normal orientation so wingsuit fly-throughs behind the curtain shade cleanly.
    var N = safe_normalize(in.world_normal, vec3f(0.0, 0.0, 1.0));
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    let uv = in.uv;
    let base_foam = clamp(in.metal_emissive.x, 0.0, 1.0);
    let glint_boost = max(in.metal_emissive.y, 0.5);
    let base_alpha = clamp(in.metal_emissive.w, 0.0, 1.0);

    // Multi-layer vertical scrolling whitewater foam streaks (surge-amplified velocity).
    let flow_vel = 1.65 + 2.85 * surge;
    let stretch_y = uv.y * (1.0 + 0.35 * uv.y);

    let uv_coarse = vec2f(uv.x * 7.5, stretch_y * 3.8 - time * flow_vel);
    let uv_mid    = vec2f(uv.x * 16.0 + 3.1, stretch_y * 8.5 - time * (flow_vel * 1.48));
    let uv_fine   = vec2f(uv.x * 34.0 - 1.7, stretch_y * 17.0 - time * (flow_vel * 2.15));

    let streak_coarse = fbm2(uv_coarse);
    let streak_mid    = value_noise(uv_mid);
    let streak_fine   = value_noise(uv_fine);

    // Finite-difference normal perturbation for sunlit ripples & sparkles.
    let eps = 0.035;
    let h_u = value_noise(uv_mid + vec2f(eps, 0.0)) - streak_mid;
    let h_v = value_noise(uv_mid + vec2f(0.0, eps)) - streak_mid;
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.94);
    let T = safe_normalize(cross(up_ref, N), vec3f(1.0, 0.0, 0.0));
    let B = safe_normalize(cross(N, T), vec3f(0.0, 1.0, 0.0));
    let ripple_strength = 0.55 + 0.45 * surge;
    let Np = safe_normalize(N + (T * h_u + B * h_v) * (ripple_strength * 4.2), N);

    // Combine aerated foam layers: cliff lip crest + streaks + plunge boil.
    let lip_crest = 1.0 - smoothstep(0.0, 0.14, uv.y);
    let plunge_boil = smoothstep(0.66, 0.96, uv.y);
    let streak_comb = streak_coarse * 0.50 + streak_mid * 0.32 + streak_fine * 0.18;
    let foam_mask = clamp(
        smoothstep(0.36 - 0.16 * surge, 0.78, streak_comb + base_foam * 0.45)
            + lip_crest * 0.42
            + plunge_boil * (0.48 + 0.25 * surge),
        0.0,
        1.0
    );

    // Backlit emerald-turquoise subsurface scattering (SSS) + deep coastal water core.
    let water_deep = vec3f(0.05, 0.34, 0.42);
    let water_jade = vec3f(0.14, 0.68, 0.66);
    let sss_dir = safe_normalize(-L + Np * 0.42, -L);
    let sss_trans = pow(max(dot(V, sss_dir), 0.0), 3.2) * (0.45 + 0.55 * (1.0 - foam_mask * 0.6));
    let ndotl = max(dot(Np, L), 0.0);
    let sun_rgb = u.sun_fog.rgb;
    let sky_rgb = u.sky_meta.rgb;

    var water_rgb = mix(water_deep, water_jade, 0.35 + 0.45 * streak_coarse);
    water_rgb = water_rgb * (sky_rgb * 0.65 + sun_rgb * (0.28 + 0.55 * ndotl))
              + water_jade * sun_rgb * (0.85 * sss_trans);

    // Bright aerated whitewater foam lit by sun + cool sky shadow.
    let foam_tint = mix(vec3f(0.84, 0.93, 0.98), vec3f(1.0, 0.99, 0.97), clamp(ndotl + 0.25, 0.0, 1.0));
    let foam_rgb = foam_tint * (sky_rgb * 0.52 + sun_rgb * (0.45 + 0.65 * ndotl));

    var color = mix(water_rgb, foam_rgb, foam_mask);

    // Normal-perturbed sunlit specular sparkles & Fresnel sky glint.
    let H = safe_normalize(L + V, Np);
    let ndoth = max(dot(Np, H), 0.0);
    let ndotv = max(dot(Np, V), 1e-4);
    let spec_broad = pow(ndoth, 48.0) * 0.85;
    let sparkle = pow(ndoth, 220.0) * smoothstep(0.45, 0.88, streak_fine) * 4.5 * glint_boost;
    let fresnel = pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.0);
    color += sun_rgb * (spec_broad + sparkle) + sky_rgb * (0.42 * fresnel);

    // Soft lateral edge fade + aerated plunge-pool mist fade at the base.
    let edge_fade = smoothstep(0.0, 0.14, uv.x) * (1.0 - smoothstep(0.86, 1.0, uv.x));
    let top_fade = smoothstep(0.0, 0.03, uv.y);
    let mist_base_fade = 1.0 - smoothstep(0.82, 1.0, uv.y);
    let alpha = clamp(
        base_alpha * edge_fade * top_fade * (0.25 + 0.75 * mist_base_fade)
            * (0.42 + 0.48 * foam_mask + 0.18 * surge),
        0.0,
        0.95
    );
    if (alpha < 0.004) {
        discard;
    }

    color = apply_height_fog(color, in.world_pos, V);
    return vec4f(encode_output(color), alpha);
}
"#;

/// Dual-pipeline GPU 3D world-props & translucent waterfall curtain renderer for Fernbank.
#[derive(Debug)]
pub struct FernbankWorldPropsPass {
    color_format: TextureFormat,
    opaque_pipe: RenderPipeline,
    waterfall_pipe: RenderPipeline,
    uniform_buf: Buffer,
    bind_group: BindGroup,
    opaque_vb: Buffer,
    opaque_vb_cap: usize,
    waterfall_vb: Buffer,
    waterfall_vb_cap: usize,
    opaque_verts: Vec<PropVertex>,
    waterfall_verts: Vec<PropVertex>,
    fog_density: f32,
    ground_y: f32,
}

impl FernbankWorldPropsPass {
    /// Compile `FERNBANK_WORLD_PROPS_WGSL` and build both `opaque_pipe` and `waterfall_pipe`
    /// targeting `color_format` (typically `TextureFormat::Rgba16Float`) + `depth_format` (`Depth32Float`).
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fernbank world props & waterfall shader"),
            source: ShaderSource::Wgsl(FERNBANK_WORLD_PROPS_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank world props bind group layout"),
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
            label: Some("Fernbank world props pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let opaque_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank world props opaque PBR pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_opaque"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_opaque"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let waterfall_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank translucent waterfall curtain pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_waterfall"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_waterfall"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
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

        let uniform_buf = device.create_buffer(&BufferDescriptor {
            label: Some("Fernbank world props uniform"),
            size: std::mem::size_of::<WorldPropsUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank world props bind group"),
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let opaque_vb = create_vertex_buffer(
            device,
            "Fernbank world props opaque VB",
            INITIAL_OPAQUE_VERTEX_CAPACITY,
        );
        let waterfall_vb = create_vertex_buffer(
            device,
            "Fernbank world props waterfall VB",
            INITIAL_WATERFALL_VERTEX_CAPACITY,
        );

        Ok(Self {
            color_format,
            opaque_pipe,
            waterfall_pipe,
            uniform_buf,
            bind_group,
            opaque_vb,
            opaque_vb_cap: INITIAL_OPAQUE_VERTEX_CAPACITY,
            waterfall_vb,
            waterfall_vb_cap: INITIAL_WATERFALL_VERTEX_CAPACITY,
            opaque_verts: Vec::with_capacity(INITIAL_OPAQUE_VERTEX_CAPACITY),
            waterfall_verts: Vec::with_capacity(INITIAL_WATERFALL_VERTEX_CAPACITY),
            fog_density: 0.0022,
            ground_y: 0.0,
        })
    }

    /// Configure aerial height-fog density and sea/ground reference altitude in meters.
    pub fn set_fog_params(&mut self, fog_density: f32, ground_y: f32) {
        if fog_density.is_finite() {
            self.fog_density = fog_density.clamp(0.0, 0.05);
        }
        if ground_y.is_finite() {
            self.ground_y = ground_y;
        }
    }

    /// Clear staged opaque and waterfall vertices for the next frame while retaining heap capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.opaque_verts.clear();
        self.waterfall_verts.clear();
    }

    /// Number of staged opaque prop vertices queued for this frame.
    #[inline]
    pub fn opaque_vertex_count(&self) -> usize {
        self.opaque_verts.len()
    }

    /// Number of staged translucent waterfall vertices queued for this frame.
    #[inline]
    pub fn waterfall_vertex_count(&self) -> usize {
        self.waterfall_verts.len()
    }

    /// Current GPU vertex buffer capacity for opaque props.
    #[inline]
    pub fn opaque_buffer_capacity(&self) -> usize {
        self.opaque_vb_cap
    }

    /// Current GPU vertex buffer capacity for translucent waterfall geometry.
    #[inline]
    pub fn waterfall_buffer_capacity(&self) -> usize {
        self.waterfall_vb_cap
    }

    /// Push a single CCW opaque triangle.
    #[inline]
    pub fn push_opaque_triangle(&mut self, a: PropVertex, b: PropVertex, c: PropVertex) {
        self.opaque_verts.push(a);
        self.opaque_verts.push(b);
        self.opaque_verts.push(c);
    }

    /// Push a CCW opaque quad `(a, b, c, d)` split into `(a, b, c)` and `(a, c, d)`.
    #[inline]
    pub fn push_opaque_quad(
        &mut self,
        a: PropVertex,
        b: PropVertex,
        c: PropVertex,
        d: PropVertex,
    ) {
        self.push_opaque_triangle(a, b, c);
        self.push_opaque_triangle(a, c, d);
    }

    /// Push an oriented 3D PBR box (12 triangles, 36 vertices, strictly CCW outward normals).
    ///
    /// Used for deformable vehicle chassis segments, detached crash debris, concrete barriers,
    /// Voyager tactical cover walls, and arena structures.
    #[allow(clippy::too_many_arguments)]
    pub fn push_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rot: Quat,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let hx = half_extents.x.abs().max(1e-4);
        let hy = half_extents.y.abs().max(1e-4);
        let hz = half_extents.z.abs().max(1e-4);
        let q = rot.normalize();

        let p = |x: f32, y: f32, z: f32| center + q * Vec3::new(x, y, z);
        let faces: [([Vec3; 4], Vec3); 6] = [
            // +Z front
            ([p(-hx, -hy, hz), p(hx, -hy, hz), p(hx, hy, hz), p(-hx, hy, hz)], q * Vec3::Z),
            // -Z back
            ([p(hx, -hy, -hz), p(-hx, -hy, -hz), p(-hx, hy, -hz), p(hx, hy, -hz)], q * Vec3::NEG_Z),
            // +X right
            ([p(hx, -hy, hz), p(hx, -hy, -hz), p(hx, hy, -hz), p(hx, hy, hz)], q * Vec3::X),
            // -X left
            ([p(-hx, -hy, -hz), p(-hx, -hy, hz), p(-hx, hy, hz), p(-hx, hy, -hz)], q * Vec3::NEG_X),
            // +Y top
            ([p(-hx, hy, hz), p(hx, hy, hz), p(hx, hy, -hz), p(-hx, hy, -hz)], q * Vec3::Y),
            // -Y bottom
            ([p(-hx, -hy, -hz), p(hx, -hy, -hz), p(hx, -hy, hz), p(-hx, -hy, hz)], q * Vec3::NEG_Y),
        ];

        const UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (corners, normal) in faces {
            let v0 = PropVertex::new(corners[0], normal, UVS[0], color, roughness, metallic, emissive, material_kind, 1.0);
            let v1 = PropVertex::new(corners[1], normal, UVS[1], color, roughness, metallic, emissive, material_kind, 1.0);
            let v2 = PropVertex::new(corners[2], normal, UVS[2], color, roughness, metallic, emissive, material_kind, 1.0);
            let v3 = PropVertex::new(corners[3], normal, UVS[3], color, roughness, metallic, emissive, material_kind, 1.0);
            self.push_opaque_quad(v0, v1, v2, v3);
        }
    }

    /// Push an oriented 3D wedge / stunt ramp (8 triangles, 24 vertices, CCW outward normals).
    ///
    /// Slopes upward from the low entry lip at local `-Z` (`y = -hy`) to the high launch lip
    /// at local `+Z` (`y = +hy`). Ideal for CitySample stunt ramps, X-Tricky snow kickers,
    /// and Skate3 launch wedges.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ramp(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rot: Quat,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let hx = half_extents.x.abs().max(1e-4);
        let hy = half_extents.y.abs().max(1e-4);
        let hz = half_extents.z.abs().max(1e-4);
        let q = rot.normalize();
        let p = |x: f32, y: f32, z: f32| center + q * Vec3::new(x, y, z);

        // 6 wedge corners:
        // Low entry lip (-Z, -Y)
        let lb_low = p(-hx, -hy, -hz);
        let rb_low = p(hx, -hy, -hz);
        // High launch back bottom (+Z, -Y)
        let lb_high = p(-hx, -hy, hz);
        let rb_high = p(hx, -hy, hz);
        // High launch lip (+Z, +Y)
        let lt_high = p(-hx, hy, hz);
        let rt_high = p(hx, hy, hz);

        let mk = |pos: Vec3, n: Vec3, uv: [f32; 2]| {
            PropVertex::new(pos, n, uv, color, roughness, metallic, emissive, material_kind, 1.0)
        };

        // 1. Sloped launch deck: normal points upward & toward -Z.
        let slope_n = q * Vec3::new(0.0, hz, -hy).normalize();
        self.push_opaque_quad(
            mk(lb_low, slope_n, [0.0, 0.0]),
            mk(lt_high, slope_n, [0.0, 1.0]),
            mk(rt_high, slope_n, [1.0, 1.0]),
            mk(rb_low, slope_n, [1.0, 0.0]),
        );

        // 2. Vertical +Z back wall.
        let back_n = q * Vec3::Z;
        self.push_opaque_quad(
            mk(lb_high, back_n, [0.0, 0.0]),
            mk(rb_high, back_n, [1.0, 0.0]),
            mk(rt_high, back_n, [1.0, 1.0]),
            mk(lt_high, back_n, [0.0, 1.0]),
        );

        // 3. Flat -Y bottom face.
        let bot_n = q * Vec3::NEG_Y;
        self.push_opaque_quad(
            mk(lb_low, bot_n, [0.0, 0.0]),
            mk(rb_low, bot_n, [1.0, 0.0]),
            mk(rb_high, bot_n, [1.0, 1.0]),
            mk(lb_high, bot_n, [0.0, 1.0]),
        );

        // 4. +X right triangular cheek.
        let right_n = q * Vec3::X;
        self.push_opaque_triangle(
            mk(rb_low, right_n, [0.0, 0.0]),
            mk(rt_high, right_n, [1.0, 1.0]),
            mk(rb_high, right_n, [1.0, 0.0]),
        );

        // 5. -X left triangular cheek.
        let left_n = q * Vec3::NEG_X;
        self.push_opaque_triangle(
            mk(lb_low, left_n, [0.0, 0.0]),
            mk(lb_high, left_n, [1.0, 0.0]),
            mk(lt_high, left_n, [1.0, 1.0]),
        );
    }

    /// Push an oriented 3D cylinder aligned along its local `Y` axis (`±half_length`)
    /// with smooth radial barrel normals and flat top/bottom caps.
    ///
    /// Used for vehicle wheels, Skate3 brushed-steel/UBER grind rails, Voyager circular steel
    /// targets, and hovering drone housings.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        center: Vec3,
        radius: f32,
        half_length: f32,
        rot: Quat,
        segments: u32,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let r = radius.abs().max(1e-4);
        let hl = half_length.abs().max(1e-4);
        let segs = segments.clamp(6, 48);
        let q = rot.normalize();

        let top_center = center + q * Vec3::new(0.0, hl, 0.0);
        let bot_center = center + q * Vec3::new(0.0, -hl, 0.0);
        let top_n = q * Vec3::Y;
        let bot_n = q * Vec3::NEG_Y;

        let mk = |pos: Vec3, n: Vec3, uv: [f32; 2]| {
            PropVertex::new(pos, n, uv, color, roughness, metallic, emissive, material_kind, 1.0)
        };

        for i in 0..segs {
            let u0 = (i as f32) / (segs as f32);
            let u1 = ((i + 1) as f32) / (segs as f32);
            let a0 = u0 * TAU;
            let a1 = u1 * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            // Local radial vectors (CCW around +Y when viewed from +Y: angle increases from +X toward -Z).
            let r0_local = Vec3::new(c0, 0.0, -s0);
            let r1_local = Vec3::new(c1, 0.0, -s1);
            let n0 = q * r0_local;
            let n1 = q * r1_local;

            let p0_bot = bot_center + n0 * r;
            let p1_bot = bot_center + n1 * r;
            let p0_top = top_center + n0 * r;
            let p1_top = top_center + n1 * r;

            // Barrel quad (CCW outward).
            self.push_opaque_quad(
                mk(p0_bot, n0, [u0, 0.0]),
                mk(p1_bot, n1, [u1, 0.0]),
                mk(p1_top, n1, [u1, 1.0]),
                mk(p0_top, n0, [u0, 1.0]),
            );

            // Top cap triangle (+Y outward).
            self.push_opaque_triangle(
                mk(top_center, top_n, [0.5, 0.5]),
                mk(p0_top, top_n, [0.5 + 0.5 * c0, 0.5 - 0.5 * s0]),
                mk(p1_top, top_n, [0.5 + 0.5 * c1, 0.5 - 0.5 * s1]),
            );

            // Bottom cap triangle (-Y outward).
            self.push_opaque_triangle(
                mk(bot_center, bot_n, [0.5, 0.5]),
                mk(p1_bot, bot_n, [0.5 + 0.5 * c1, 0.5 - 0.5 * s1]),
                mk(p0_bot, bot_n, [0.5 + 0.5 * c0, 0.5 - 0.5 * s0]),
            );
        }
    }

    /// Convenience helper: push a cylindrical grind rail or strut connecting `start` to `end`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_rail(
        &mut self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        segments: u32,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let delta = end - start;
        let len = delta.length();
        if len < 1e-4 {
            return;
        }
        let dir = delta / len;
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        self.push_cylinder(
            (start + end) * 0.5,
            radius,
            len * 0.5,
            rot,
            segments,
            color,
            roughness,
            metallic,
            emissive,
            material_kind,
        );
    }

    /// Push a translucent animated waterfall curtain quad (`p00 -> p10 -> p11 -> p01`) into the
    /// `waterfall_pipe` staging buffer.
    ///
    /// Convention: `uv.x` spans `[0, 1]` across curtain width, `uv.y` spans `[0, 1]` from cliff
    /// spillway lip (`0.0`) down to plunge pool impact (`1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_waterfall_quad(
        &mut self,
        p00: Vec3,
        p10: Vec3,
        p11: Vec3,
        p01: Vec3,
        n00: Vec3,
        n10: Vec3,
        n11: Vec3,
        n01: Vec3,
        uv00: [f32; 2],
        uv10: [f32; 2],
        uv11: [f32; 2],
        uv01: [f32; 2],
        foam_weight: f32,
        alpha: f32,
    ) {
        let foam = foam_weight.clamp(0.0, 1.0);
        let a = alpha.clamp(0.0, 1.0);
        let tint = [0.82, 0.94, 0.98];
        let v00 = PropVertex::new(p00, n00, uv00, tint, 0.12, foam, 1.0, material_kind::WATERFALL, a);
        let v10 = PropVertex::new(p10, n10, uv10, tint, 0.12, foam, 1.0, material_kind::WATERFALL, a);
        let v11 = PropVertex::new(p11, n11, uv11, tint, 0.12, foam, 1.0, material_kind::WATERFALL, a);
        let v01 = PropVertex::new(p01, n01, uv01, tint, 0.12, foam, 1.0, material_kind::WATERFALL, a);

        self.waterfall_verts.push(v00);
        self.waterfall_verts.push(v10);
        self.waterfall_verts.push(v11);

        self.waterfall_verts.push(v00);
        self.waterfall_verts.push(v11);
        self.waterfall_verts.push(v01);
    }

    /// Push an indexed waterfall ribbon mesh (such as `WaterfallCascadeMesh` from `fernbank_waterfall.rs`).
    pub fn push_waterfall_indexed(
        &mut self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        foam_weights: &[f32],
        indices: &[u32],
        alpha: f32,
    ) {
        let len = positions
            .len()
            .min(normals.len())
            .min(uvs.len())
            .min(foam_weights.len());
        if len == 0 || indices.len() < 3 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let tint = [0.82, 0.94, 0.98];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= len || i1 >= len || i2 >= len {
                continue;
            }
            for idx in [i0, i1, i2] {
                self.waterfall_verts.push(PropVertex::new(
                    Vec3::from_array(positions[idx]),
                    Vec3::from_array(normals[idx]),
                    uvs[idx],
                    tint,
                    0.12,
                    foam_weights[idx].clamp(0.0, 1.0),
                    1.0,
                    material_kind::WATERFALL,
                    a,
                ));
            }
        }
    }

    /// Grow GPU vertex buffers (power-of-two growth) if the current frame exceeds capacity.
    /// Zero allocations once the scene's peak vertex count has been warmed up.
    pub fn ensure_gpu_capacity(&mut self, device: &Device) {
        if self.opaque_verts.len() > self.opaque_vb_cap {
            let new_cap = self
                .opaque_verts
                .len()
                .next_power_of_two()
                .max(INITIAL_OPAQUE_VERTEX_CAPACITY);
            self.opaque_vb = create_vertex_buffer(device, "Fernbank world props opaque VB", new_cap);
            self.opaque_vb_cap = new_cap;
        }
        if self.waterfall_verts.len() > self.waterfall_vb_cap {
            let new_cap = self
                .waterfall_verts
                .len()
                .next_power_of_two()
                .max(INITIAL_WATERFALL_VERTEX_CAPACITY);
            self.waterfall_vb =
                create_vertex_buffer(device, "Fernbank world props waterfall VB", new_cap);
            self.waterfall_vb_cap = new_cap;
        }
    }

    /// Upload uniforms + staged dynamic vertex buffers (auto-growing GPU buffers if needed) and
    /// issue both `opaque_pipe` and `waterfall_pipe` draw calls into `render_pass`.
    ///
    /// Safe no-op when both vertex lists are empty (zero panics on empty buffers).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_draw(
        &mut self,
        device: &Device,
        queue: &Queue,
        render_pass: &mut RenderPass<'_>,
        view_proj: Mat4,
        camera_eye: Vec3,
        sun_dir: Vec3,
        time_s: f32,
        flood_surge: f32,
    ) {
        if self.opaque_verts.is_empty() && self.waterfall_verts.is_empty() {
            return;
        }

        self.ensure_gpu_capacity(device);

        let unit_sun = sun_dir.try_normalize().unwrap_or(Vec3::new(0.45, 0.80, 0.39).normalize());
        let (sun_rgb, sky_rgb, fog_rgb) = atmosphere_for_sun(unit_sun);
        let surge = if flood_surge.is_finite() {
            flood_surge.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let uniform = WorldPropsUniform {
            view_proj: view_proj.to_cols_array_2d(),
            eye_time: [camera_eye.x, camera_eye.y, camera_eye.z, time_s],
            sun_surge: [unit_sun.x, unit_sun.y, unit_sun.z, surge],
            sun_fog: [sun_rgb[0], sun_rgb[1], sun_rgb[2], self.fog_density],
            sky_meta: [
                sky_rgb[0],
                sky_rgb[1],
                sky_rgb[2],
                if target_expects_linear(self.color_format) {
                    1.0
                } else {
                    0.0
                },
            ],
            fog_ground: [fog_rgb[0], fog_rgb[1], fog_rgb[2], self.ground_y],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        if !self.opaque_verts.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.opaque_verts);
            queue.write_buffer(&self.opaque_vb, 0, bytes);
            render_pass.set_pipeline(&self.opaque_pipe);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.opaque_vb.slice(..bytes.len() as u64));
            render_pass.draw(0..self.opaque_verts.len() as u32, 0..1);
        }

        if !self.waterfall_verts.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.waterfall_verts);
            queue.write_buffer(&self.waterfall_vb, 0, bytes);
            render_pass.set_pipeline(&self.waterfall_pipe);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.waterfall_vb.slice(..bytes.len() as u64));
            render_pass.draw(0..self.waterfall_verts.len() as u32, 0..1);
        }
    }
}

fn create_vertex_buffer(device: &Device, label: &str, vertex_capacity: usize) -> Buffer {
    let cap = vertex_capacity.max(1);
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: (cap * std::mem::size_of::<PropVertex>()) as u64,
        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;

    #[test]
    fn prop_vertex_and_uniform_layouts_are_gpu_aligned() {
        assert_eq!(std::mem::size_of::<PropVertex>(), 64);
        assert_eq!(std::mem::size_of::<PropVertex>() % 16, 0);
        assert_eq!(PropVertex::LAYOUT.array_stride, 64);
        assert_eq!(PropVertex::ATTRIBS.len(), 5);

        assert_eq!(std::mem::size_of::<WorldPropsUniform>(), 144);
        assert_eq!(std::mem::size_of::<WorldPropsUniform>() % 16, 0);

        assert!(target_expects_linear(TextureFormat::Rgba16Float));
        assert!(target_expects_linear(TextureFormat::Bgra8UnormSrgb));
        assert!(!target_expects_linear(TextureFormat::Rgba8Unorm));
    }

    #[test]
    fn mesh_builders_emit_valid_ccw_geometry_and_unit_normals() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank world props builder test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let mut pass = FernbankWorldPropsPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("pass should initialize");

        // Box: 6 faces × 2 tris × 3 verts = 36 verts.
        pass.push_box(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.5, 2.2),
            Quat::from_rotation_y(0.35),
            [0.85, 0.14, 0.12],
            0.22,
            0.65,
            0.0,
            material_kind::CAR_PAINT,
        );
        assert_eq!(pass.opaque_vertex_count(), 36);

        // Ramp: 8 tris × 3 verts = 24 verts.
        pass.push_ramp(
            Vec3::new(6.0, 0.75, -4.0),
            Vec3::new(2.0, 0.75, 3.0),
            Quat::IDENTITY,
            [0.62, 0.64, 0.66],
            0.85,
            0.0,
            0.0,
            material_kind::CONCRETE,
        );
        assert_eq!(pass.opaque_vertex_count(), 36 + 24);

        // Cylinder (12 segments): 12 * (6 barrel + 3 top + 3 bot) = 144 verts.
        pass.push_cylinder(
            Vec3::new(-1.0, 0.35, 1.5),
            0.35,
            0.14,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            12,
            [0.10, 0.10, 0.11],
            0.82,
            0.0,
            0.0,
            material_kind::TIRE_RUBBER,
        );
        assert_eq!(pass.opaque_vertex_count(), 36 + 24 + 144);

        // Verify every emitted vertex has finite positions and unit normals, and every triangle
        // has positive outward winding consistent with its vertex normals.
        for tri in pass.opaque_verts.chunks_exact(3) {
            let p0 = Vec3::from_array(tri[0].pos);
            let p1 = Vec3::from_array(tri[1].pos);
            let p2 = Vec3::from_array(tri[2].pos);
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(face_n.length() > 1e-6, "degenerate triangle emitted");
            for v in tri {
                let n = Vec3::from_array(v.normal);
                assert!(n.is_finite());
                assert!((n.length() - 1.0).abs() < 1e-4, "normal must be unit length");
                assert!(
                    face_n.dot(n) > 0.0,
                    "triangle winding must be CCW outward relative to vertex normal"
                );
            }
        }

        // Waterfall quad emits 6 vertices.
        pass.push_waterfall_quad(
            Vec3::new(-4.0, 24.0, -20.0),
            Vec3::new(4.0, 24.0, -20.0),
            Vec3::new(5.0, 0.0, -14.0),
            Vec3::new(-5.0, 0.0, -14.0),
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            0.45,
            0.88,
        );
        assert_eq!(pass.waterfall_vertex_count(), 6);

        pass.clear();
        assert_eq!(pass.opaque_vertex_count(), 0);
        assert_eq!(pass.waterfall_vertex_count(), 0);
    }

    #[test]
    fn fernbank_world_props_wgsl_validates_on_wgpu_device() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank world props validation device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let color_format = TextureFormat::Rgba16Float;
        let depth_format = TextureFormat::Depth32Float;

        let mut props = FernbankWorldPropsPass::new(&device, color_format, depth_format)
            .expect("FERNBANK_WORLD_PROPS_WGSL should compile both pipelines cleanly on Metal");

        let color_view = device
            .create_texture(&TextureDescriptor {
                label: Some("World props HDR test color"),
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

        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("World props test depth"),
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

        let eye = Vec3::new(0.0, 4.0, 12.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 500.0)
            * Mat4::from_translation(-eye);
        let sun_dir = Vec3::new(0.55, 0.65, 0.52).normalize();

        // 1. Empty-buffer draw must be a safe no-op with zero validation errors.
        {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("World props empty pass"),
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
                props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, 1.0, 0.0);
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(pollster::block_on(guard.pop()).is_none());
        }

        // 2. Populate sample deformable vehicle + wheels + stunt ramp + grind rail + snow kicker
        //    + curved ballistic waterfall curtain, and encode a full dual-pipeline render pass.
        props.clear();
        // Vehicle chassis + emissive headlights
        props.push_box(
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::new(0.95, 0.42, 2.25),
            Quat::from_rotation_y(0.2),
            [0.82, 0.16, 0.14],
            0.18,
            0.72,
            0.0,
            material_kind::CAR_PAINT,
        );
        props.push_box(
            Vec3::new(0.0, 0.85, -2.28),
            Vec3::new(0.70, 0.10, 0.06),
            Quat::from_rotation_y(0.2),
            [1.0, 0.92, 0.72],
            0.10,
            0.0,
            3.5,
            material_kind::EMISSIVE_TECH,
        );
        // Vehicle wheel
        props.push_cylinder(
            Vec3::new(0.95, 0.38, 1.35),
            0.38,
            0.14,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            16,
            [0.09, 0.09, 0.10],
            0.82,
            0.0,
            0.0,
            material_kind::TIRE_RUBBER,
        );
        // X-Tricky snow kicker ramp
        props.push_ramp(
            Vec3::new(-5.0, 1.0, -6.0),
            Vec3::new(2.5, 1.0, 3.5),
            Quat::IDENTITY,
            [0.92, 0.96, 1.0],
            0.48,
            0.0,
            0.0,
            material_kind::SNOW_PACK,
        );
        // Skate3 brushed-steel grind rail
        props.push_rail(
            Vec3::new(4.0, 0.9, -2.0),
            Vec3::new(4.0, 0.9, -10.0),
            0.055,
            10,
            [0.82, 0.86, 0.90],
            0.22,
            0.94,
            0.0,
            material_kind::BRUSHED_STEEL,
        );
        // Curved ballistic waterfall curtain (4 vertical slices)
        for i in 0..4 {
            let v0 = i as f32 / 4.0;
            let v1 = (i + 1) as f32 / 4.0;
            let y0 = 24.0 * (1.0 - v0 * v0);
            let y1 = 24.0 * (1.0 - v1 * v1);
            let z0 = -22.0 + 5.5 * v0;
            let z1 = -22.0 + 5.5 * v1;
            let w0 = 4.5 * (1.0 + 0.22 * v0 * v0);
            let w1 = 4.5 * (1.0 + 0.22 * v1 * v1);
            props.push_waterfall_quad(
                Vec3::new(-w0, y0, z0),
                Vec3::new(w0, y0, z0),
                Vec3::new(w1, y1, z1),
                Vec3::new(-w1, y1, z1),
                Vec3::new(0.0, 0.2, 0.98).normalize(),
                Vec3::new(0.0, 0.2, 0.98).normalize(),
                Vec3::new(0.0, 0.1, 0.99).normalize(),
                Vec3::new(0.0, 0.1, 0.99).normalize(),
                [0.0, v0],
                [1.0, v0],
                [1.0, v1],
                [0.0, v1],
                0.25 + 0.55 * v1,
                0.88,
            );
        }

        // Encode normal flow + flood surge passes against Rgba16Float + Depth32Float.
        for flood_surge in [0.0_f32, 0.85_f32] {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Fernbank world props validation pass"),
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
                props.upload_and_draw(
                    &device,
                    &queue,
                    &mut rp,
                    view_proj,
                    eye,
                    sun_dir,
                    14.2,
                    flood_surge,
                );
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "FernbankWorldPropsPass should produce zero Metal/wgpu validation errors (surge={flood_surge})"
            );
        }

        // 3. Verify automatic GPU vertex buffer growth when exceeding INITIAL_OPAQUE_VERTEX_CAPACITY.
        let initial_cap = props.opaque_buffer_capacity();
        for i in 0..140 {
            props.push_box(
                Vec3::new(i as f32 * 0.5, 0.5, -10.0),
                Vec3::splat(0.25),
                Quat::IDENTITY,
                [0.5, 0.5, 0.5],
                0.5,
                0.1,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }
        assert!(props.opaque_vertex_count() > initial_cap);
        props.ensure_gpu_capacity(&device);
        assert!(props.opaque_buffer_capacity() >= props.opaque_vertex_count());
        assert!(props.opaque_buffer_capacity().is_power_of_two());
    }
}
