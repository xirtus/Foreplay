// SPDX-License-Identifier: MPL-2.0
//! Shared Hardware Metal / `wgpu 30` AAA PBR Renderer for **The Vibe (Project Starlight — KOTOR 3)**:
//! - **2048×2048 Directional 3×3 PCF Soft Shadow Map** pass (`Depth32Float` + comparison sampler)
//! - **World-Space Triplanar / Micro-Detail Cook-Torrance GGX PBR WGSL Shader** across 6 distinct material classes:
//!   - `MAT_ID_TEXTURED_GLB (0)`: Full PBR GLB albedo/MR/normal maps + GGX + rim + PCF shadows + ACES
//!   - `MAT_ID_STARSHIP_METAL (1)`: Brushed titanium bulkhead seams, diamond floor tread micro-normals, point-light pools
//!   - `MAT_ID_TERRAIN_ROCK_MOSS (2)`: Slope-blended stratified canyon sandstone/basalt + organic moss + FBM bump + AO
//!   - `MAT_ID_DESERT_SAND (3)`: Directional aeolian sand ripples + sunlit quartz micro-sparkle
//!   - `MAT_ID_NEPTUNE_WATER (4)`: Multi-octave Gerstner wave height + analytical normals + Fresnel reflection +
//!     deep-to-shallow Beer-Lambert turquoise absorption + underwater caustics + shore/cascade foam + Cymatic rings
//!   - `MAT_ID_EMISSIVE_FX (5)`: HDR emissive neon / hologram / Voltekka beam / blaster bolts / sun glow
//! - **Seamless Atmospheric Horizon & Height Fog + Sky Dome** (twin binary suns, nebula starfield, alpine mist, Pacific sky)
//! - **Crisp Built-in 2D HUD Overlay Pass** (pure `wgpu` quads + embedded 5×7 pixel-crisp bitmap font atlas, zero external fonts)

use std::f32::consts::{PI, TAU};
use std::fmt;
use std::sync::mpsc;
use std::time::Instant;

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgba};
use wgpu::util::DeviceExt;

pub const SHADOW_MAP_SIZE: u32 = 2048;
pub const MSAA_SAMPLES: u32 = 4;

// Material IDs encoded into `GpuVertex::extra[0]`
pub const MAT_ID_TEXTURED_GLB: f32 = 0.0;
pub const MAT_ID_STARSHIP_METAL: f32 = 1.0;
pub const MAT_ID_TERRAIN_ROCK_MOSS: f32 = 2.0;
pub const MAT_ID_DESERT_SAND: f32 = 3.0;
pub const MAT_ID_NEPTUNE_WATER: f32 = 4.0;
pub const MAT_ID_EMISSIVE_FX: f32 = 5.0;

// ============================================================================
// WGSL Shaders (Shadow + Sky Dome + 6-Material PBR + Neptune Water + 2D HUD)
// ============================================================================

const PBR_SHADER_WGSL: &str = r#"
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,         // .xyz = pos, .w = sky_mode (0=space, 1=interior/studio, 2=waldaria, 3=ahto, 4=helios)
    key_light_dir: vec4<f32>,      // .xyz = dir_to_light, .w = intensity
    key_light_color: vec4<f32>,    // .xyz = rgb, .w = exposure
    rim_light_dir: vec4<f32>,      // .xyz = dir_to_rim, .w = intensity
    rim_light_color: vec4<f32>,    // .xyz = rgb, .w = fresnel_rim_gain
    fill_light_dir: vec4<f32>,     // .xyz = dir_to_fill, .w = intensity
    fill_light_color: vec4<f32>,   // .xyz = rgb, .w = ambient_gain
    sky_zenith: vec4<f32>,         // .xyz = rgb, .w = nebula_gain
    sky_horizon: vec4<f32>,        // .xyz = rgb, .w = star_gain
    sky_ground: vec4<f32>,         // .xyz = rgb, .w = sun_disc_gain
    fog_params: vec4<f32>,         // .xyz = fog_color, .w = fog_density
    fog_height_params: vec4<f32>,  // .x = base_y, .y = height_falloff, .z = max_fog, .w = time_secs
    shadow_params: vec4<f32>,      // .x = depth_bias, .y = normal_bias, .z = shadow_strength, .w = inv_shadow_res
    cymatic_ring: vec4<f32>,       // .xyz = world_center, .w = ring_radius (>0 active)
    water_params: vec4<f32>,       // .x = swell_amplitude, .y = choppiness, .z = cymatic_damping, .w = water_level_y
    point_light_0_pos: vec4<f32>,
    point_light_0_color: vec4<f32>,
    point_light_1_pos: vec4<f32>,
    point_light_1_color: vec4<f32>,
    point_light_2_pos: vec4<f32>,
    point_light_2_color: vec4<f32>,
    point_light_3_pos: vec4<f32>,
    point_light_3_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var mr_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mat_sampler: sampler;

const PI: f32 = 3.14159265359;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * value_noise2(q);
        q = q * 2.03 + vec2<f32>(17.3, 9.1);
        amp *= 0.5;
    }
    return acc;
}

fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * value_noise3(q);
        q = q * 2.07 + vec3<f32>(13.1, 7.7, 5.3);
        amp *= 0.5;
    }
    return acc;
}

fn sample_sky_radiance(dir_in: vec3<f32>) -> vec3<f32> {
    let dir = normalize(dir_in);
    let up = dir.y;
    let horizon_blend = pow(1.0 - clamp(abs(up), 0.0, 1.0), 3.0);
    var col = select(
        mix(u.sky_horizon.xyz, u.sky_ground.xyz, pow(clamp(-up, 0.0, 1.0), 0.65)),
        mix(u.sky_horizon.xyz, u.sky_zenith.xyz, pow(clamp(up, 0.0, 1.0), 0.58)),
        up >= 0.0
    );
    col += u.sky_horizon.xyz * horizon_blend * 0.25;

    // Subtle cirrus cloud wisps for daylight/alpine/Pacific skies (modes 2 & 3)
    if (u.camera_pos.w > 1.5 && u.camera_pos.w < 3.5 && up > 0.02) {
        let cloud_uv = dir.xz / (up + 0.16) * 1.4 + vec2<f32>(u.fog_height_params.w * 0.012, 0.0);
        let c_n = fbm2(cloud_uv * 2.2);
        let cloud_mask = smoothstep(0.52, 0.82, c_n) * smoothstep(0.02, 0.22, up) * smoothstep(0.95, 0.35, up);
        let cloud_col = mix(u.sky_horizon.xyz * 1.25, vec3<f32>(1.0, 0.98, 0.94), 0.65);
        col = mix(col, cloud_col, cloud_mask * 0.42);
    }

    // Space nebula ribbons (magenta/indigo/cyan)
    if (u.sky_zenith.w > 0.001) {
        let band = exp(-pow(dir.y * 2.4 + dir.x * 0.72 - 0.12, 2.0) * 3.2);
        let n1 = fbm3(dir * 4.2 + vec3<f32>(1.2, 0.4, 2.1));
        let n2 = fbm3(dir * 8.5 + vec3<f32>(4.7, 3.1, -1.9));
        let cyan_neb = vec3<f32>(0.08, 0.48, 0.85) * smoothstep(0.36, 0.78, n1) * band;
        let mag_neb = vec3<f32>(0.62, 0.14, 0.66) * smoothstep(0.42, 0.84, n2) * (0.45 + 0.55 * band);
        col += (cyan_neb + mag_neb) * u.sky_zenith.w;
    }

    // Crisp multi-tier procedural starfield
    if (u.sky_horizon.w > 0.001) {
        let grid = floor(dir * 260.0);
        let h = hash31(grid);
        let cell_center = normalize((grid + vec3<f32>(0.5)) / 260.0);
        let ang_dist = length(dir - cell_center) * 260.0;
        let star = smoothstep(0.9935, 0.9998, h) * smoothstep(0.50, 0.07, ang_dist);
        let tint = mix(vec3<f32>(0.74, 0.88, 1.0), vec3<f32>(1.0, 0.88, 0.70), hash31(grid + 19.3));
        col += tint * star * 2.8 * u.sky_horizon.w;
    }

    // Sun halo + Helios Dust twin binary suns
    if (u.sky_ground.w > 0.001) {
        let key_dir = normalize(u.key_light_dir.xyz);
        let sdot = max(dot(dir, key_dir), 0.0);
        let glow = pow(sdot, 14.0) * 0.48 + pow(sdot, 160.0) * 1.55;
        col += u.key_light_color.xyz * glow * u.sky_ground.w;
        if (u.camera_pos.w > 3.5) {
            let disc1 = smoothstep(0.9984, 0.9994, sdot);
            col += vec3<f32>(3.2, 2.35, 1.30) * disc1;
            let sun2_dir = normalize(key_dir + vec3<f32>(0.20, -0.06, 0.08));
            let s2dot = max(dot(dir, sun2_dir), 0.0);
            let glow2 = pow(s2dot, 24.0) * 0.34 + pow(s2dot, 200.0) * 1.15;
            let disc2 = smoothstep(0.9988, 0.9996, s2dot);
            col += vec3<f32>(1.55, 0.36, 0.09) * glow2 * u.sky_ground.w + vec3<f32>(3.4, 0.92, 0.24) * disc2;
        }
    }

    return col;
}

// ============================================================================
// Sky Fullscreen Pass
// ============================================================================

struct SkyVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = pts[vid];
    var out: SkyVsOut;
    out.clip_pos = vec4<f32>(p, 0.99999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyVsOut) -> @location(0) vec4<f32> {
    let far_clip = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world_far = far_clip.xyz / max(abs(far_clip.w), 1e-6);
    let ray_dir = normalize(world_far - u.camera_pos.xyz);
    var col = sample_sky_radiance(ray_dir);
    let vig = 1.0 - 0.12 * dot(in.ndc * vec2<f32>(0.75, 0.9), in.ndc * vec2<f32>(0.75, 0.9));
    col *= clamp(vig, 0.76, 1.0);
    return vec4<f32>(aces_tonemap(col * u.key_light_color.w), 1.0);
}

// ============================================================================
// Vertex Input & Neptune Gerstner Wave Evaluation
// ============================================================================

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) mat_params: vec4<f32>, // roughness, metallic, emissive_strength, reserved
    @location(5) extra: vec4<f32>,      // mat_id, tex_flags, detail_scale, aux (depth/cascade/ao)
};

// 2048x2048 Directional Shadow Depth-Only Vertex Pass
@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    return u.light_view_proj * vec4<f32>(in.position, 1.0);
}

struct GerstnerResult {
    pos_offset: vec3<f32>,
    normal: vec3<f32>,
    crest_foam: f32,
};

fn eval_neptune_gerstner(xz: vec2<f32>, time: f32, amp_scale: f32, chop_scale: f32) -> GerstnerResult {
    // 4-octave directional Gerstner wave spectrum
    let dirs = array<vec2<f32>, 4>(
        normalize(vec2<f32>(0.85, 0.52)),
        normalize(vec2<f32>(-0.42, 0.91)),
        normalize(vec2<f32>(0.94, -0.34)),
        normalize(vec2<f32>(-0.76, -0.65))
    );
    let freqs = array<f32, 4>(0.14, 0.24, 0.42, 0.72);
    let amps  = array<f32, 4>(0.34, 0.20, 0.10, 0.045);
    let speeds = array<f32, 4>(1.35, 1.85, 2.50, 3.20);
    let steep  = array<f32, 4>(0.38, 0.34, 0.28, 0.22);

    var disp = vec3<f32>(0.0);
    var d_x = vec3<f32>(1.0, 0.0, 0.0);
    var d_z = vec3<f32>(0.0, 0.0, 1.0);
    var crest = 0.0;

    for (var i = 0; i < 4; i = i + 1) {
        let d = dirs[i];
        let k = freqs[i];
        let a = amps[i] * amp_scale;
        let q = steep[i] * chop_scale;
        let phase = dot(d, xz) * k + time * speeds[i];
        let s = sin(phase);
        let c = cos(phase);

        disp.x += q * a * d.x * c;
        disp.y += a * s;
        disp.z += q * a * d.y * c;

        let wa = k * a;
        d_x += vec3<f32>(-q * d.x * d.x * wa * s, d.x * wa * c, -q * d.x * d.y * wa * s);
        d_z += vec3<f32>(-q * d.x * d.y * wa * s, d.y * wa * c, -q * d.y * d.y * wa * s);
        crest += max(s, 0.0) * a;
    }

    var res: GerstnerResult;
    res.pos_offset = disp;
    res.normal = normalize(cross(d_z, d_x));
    res.crest_foam = clamp(crest * 1.45, 0.0, 1.0);
    return res;
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) mat_params: vec4<f32>,
    @location(5) extra: vec4<f32>,
    @location(6) wave_crest: f32,
};

@vertex
fn vs_mesh(in: VertexIn) -> VertexOut {
    var wp = in.position;
    var wn = in.normal;
    var wave_crest = 0.0;

    // Mat 4: Neptune Animated Water Gerstner vertex displacement for ocean/calm surfaces (aux >= 0)
    if (in.extra.x > 3.5 && in.extra.x < 4.5 && in.extra.w >= 0.0) {
        let depth = in.extra.w;
        let depth_damp = clamp(depth / 4.5, 0.12, 1.0);
        let dist_damp = clamp(1.0 - length(wp.xz - u.camera_pos.xz) / 360.0, 0.18, 1.0);
        let wp_swell = select(max(u.water_params.x, 0.05), 1.0, u.water_params.x <= 0.0001 && u.water_params.z <= 0.0001);
        let wp_chop = select(clamp(u.water_params.y, 0.05, 2.0), 1.0, u.water_params.y <= 0.0001 && u.water_params.z <= 0.0001);
        let wp_cym = select(clamp(u.water_params.z, 0.05, 1.0), 1.0, u.water_params.z <= 0.0001);
        var local_cym = wp_cym;
        if (u.cymatic_ring.w > 0.05) {
            let d_cym = length(wp.xz - u.cymatic_ring.xz);
            let cym_falloff = 1.0 - smoothstep(u.cymatic_ring.w * 0.45, u.cymatic_ring.w * 1.6, d_cym);
            local_cym = mix(1.0, wp_cym, clamp(0.45 + 0.55 * cym_falloff, 0.0, 1.0));
        }
        let amp_scale = depth_damp * dist_damp * in.extra.z * wp_swell * local_cym;
        let chop_scale = wp_chop * (0.25 + 0.75 * local_cym);
        let g = eval_neptune_gerstner(wp.xz, u.fog_height_params.w, amp_scale, chop_scale);
        wp += g.pos_offset;
        wn = g.normal;
        wave_crest = g.crest_foam * clamp(0.45 + 0.55 * chop_scale, 0.25, 1.45);
    }

    var out: VertexOut;
    out.world_pos = wp;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.world_normal = wn;
    out.uv = in.uv;
    out.color = in.color;
    out.mat_params = in.mat_params;
    out.extra = in.extra;
    out.wave_crest = wave_crest;
    return out;
}

// ============================================================================
// 3x3 PCF Directional Shadow Sampling
// ============================================================================

fn sample_shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    if (u.shadow_params.z <= 0.001) {
        return 1.0;
    }
    let l_dir = normalize(u.key_light_dir.xyz);
    let n_dot_l = max(dot(n, l_dir), 0.0);
    let biased_pos = world_pos + n * (u.shadow_params.y * (1.2 - 0.6 * n_dot_l));
    let light_clip = u.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / max(abs(light_clip.w), 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    let cmp_depth = ndc.z - u.shadow_params.x;
    let texel = u.shadow_params.w;

    var vis = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.45;
            vis += textureSampleCompare(shadow_tex, shadow_sampler, uv + off, cmp_depth);
        }
    }
    vis /= 9.0;

    // Smoothly fade shadow edges near the ortho frustum boundary so zero hard shadow box appears
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let edge_fade = smoothstep(0.0, 0.08, edge);
    let shadowed = mix(1.0, vis, u.shadow_params.z * edge_fade);
    return shadowed;
}

// ============================================================================
// Cook-Torrance GGX Lighting Helpers
// ============================================================================

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn eval_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0001) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geo = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fres = fresnel_schlick(h_dot_v, f0);
    let spec = (ndf * geo * fres) / max(4.0 * n_dot_v * n_dot_l, 0.001);
    let kd = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * n_dot_l;
}

fn eval_point_light(
    world_pos: vec3<f32>,
    light_pos_rad: vec4<f32>,
    light_col_int: vec4<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    if (light_col_int.w <= 0.0001) {
        return vec3<f32>(0.0);
    }
    let delta = light_pos_rad.xyz - world_pos;
    let dist = length(delta);
    let rad = max(light_pos_rad.w, 0.1);
    if (dist > rad * 2.6) {
        return vec3<f32>(0.0);
    }
    let l = delta / max(dist, 1e-4);
    let atten = 1.0 / (1.0 + (dist / rad) * (dist / rad) * 2.0);
    let fade = smoothstep(rad * 2.6, rad * 0.35, dist);
    return eval_pbr_light(n, v, l, light_col_int.xyz * light_col_int.w * atten * fade, albedo, roughness, metallic, f0);
}

fn perturb_normal(n: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>, map_n: vec3<f32>) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax_sq = max(dot(t, t), dot(b, b));
    if (invmax_sq < 1e-9) {
        return n;
    }
    let invmax = inverseSqrt(invmax_sq);
    return normalize(t * (invmax * map_n.x) + b * (invmax * map_n.y) + n * map_n.z);
}

// ============================================================================
// Procedural World-Space Micro-Detail & Neptune Water Fragment Shader
// ============================================================================

fn apply_height_distance_fog(color: vec3<f32>, world_pos: vec3<f32>, view_ray: vec3<f32>, emissive: vec3<f32>) -> vec3<f32> {
    if (u.fog_params.w <= 0.00001) {
        return color + emissive;
    }
    let dist = length(u.camera_pos.xyz - world_pos);
    let h_above = max(world_pos.y - u.fog_height_params.x, 0.0);
    let h_factor = exp(-h_above * max(u.fog_height_params.y, 0.0));
    let fog_dist = 1.0 - exp(-dist * u.fog_params.w * (0.45 + 0.55 * h_factor));
    let fog_t = clamp(fog_dist, 0.0, clamp(u.fog_height_params.z, 0.2, 0.98));

    // Blend seamlessly toward actual sky horizon radiance + solar in-scattering!
    let sky_horiz = sample_sky_radiance(normalize(vec3<f32>(view_ray.x, max(view_ray.y, 0.015), view_ray.z)));
    let sun_dot = max(dot(view_ray, normalize(u.key_light_dir.xyz)), 0.0);
    let fog_col = mix(u.fog_params.xyz, sky_horiz, 0.62) + u.key_light_color.xyz * pow(sun_dot, 8.0) * 0.16;
    return mix(color, fog_col, fog_t) + emissive * (1.0 - fog_t * 0.22);
}

fn caustics_pattern(uv: vec2<f32>, t: f32) -> f32 {
    let p1 = uv * 0.85 + vec2<f32>(t * 0.28, -t * 0.21);
    let p2 = uv * 1.15 + vec2<f32>(-t * 0.24, t * 0.31);
    let n1 = sin(p1.x * 3.1 + sin(p1.y * 2.7 + t)) * cos(p1.y * 2.9 - cos(p1.x * 2.3));
    let n2 = sin(p2.x * 3.7 - cos(p2.y * 3.1 - t * 1.2)) * cos(p2.y * 3.3 + sin(p2.x * 2.5));
    return pow(clamp(1.0 - abs(n1 + n2) * 0.55, 0.0, 1.0), 4.0);
}

@fragment
fn fs_mesh(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mat_id = in.extra.x;
    let tex_flags = in.extra.y;
    let detail_scale = max(in.extra.z, 0.1);
    let aux = in.extra.w;
    let time = u.fog_height_params.w;

    let sampled_albedo = textureSample(albedo_tex, mat_sampler, in.uv);
    let sampled_mr = textureSample(mr_tex, mat_sampler, in.uv);
    let sampled_norm = textureSample(normal_tex, mat_sampler, in.uv);

    var base_rgba = in.color;
    if (tex_flags >= 0.5) {
        base_rgba = vec4<f32>(in.color.rgb * sampled_albedo.rgb, in.color.a * sampled_albedo.a);
    }
    var albedo = base_rgba.rgb;
    var alpha = base_rgba.a;

    var roughness = clamp(in.mat_params.x, 0.05, 0.98);
    var metallic = clamp(in.mat_params.y, 0.0, 1.0);
    var emissive_str = in.mat_params.z;
    if (tex_flags >= 1.5) {
        roughness = clamp(in.mat_params.x * sampled_mr.g, 0.07, 0.98);
        metallic = clamp(in.mat_params.y * sampled_mr.b, 0.0, 1.0);
    }

    let n_geo = normalize(in.world_normal);
    var n = select(-n_geo, n_geo, is_front);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let view_ray = -v;

    // ------------------------------------------------------------------------
    // MAT 5: Emissive Neon / Hologram / Voltekka / Ceiling Light Strips
    // ------------------------------------------------------------------------
    if (mat_id > 4.5) {
        let ndv = max(dot(n, v), 0.0);
        let core_boost = 0.72 + 0.65 * pow(1.0 - ndv, 1.8);
        let em = albedo * max(emissive_str, 1.2) * core_boost;
        let col = apply_height_distance_fog(albedo * 0.15, in.world_pos, view_ray, em);
        return vec4<f32>(aces_tonemap(col * u.key_light_color.w), alpha);
    }

    // ------------------------------------------------------------------------
    // MAT 4: Neptune Animated Water (Gerstner + Fresnel + Caustics + Foam + Cymatics)
    // ------------------------------------------------------------------------
    if (mat_id > 3.5 && mat_id <= 4.5) {
        let is_waterfall = aux < 0.0;
        let depth = abs(aux);

        // Live Neptune water uniforms: [swell_amplitude, choppiness, cymatic_damping, water_level_y]
        let wp_swell = select(max(u.water_params.x, 0.05), 1.0, u.water_params.x <= 0.0001 && u.water_params.z <= 0.0001);
        let wp_chop = select(clamp(u.water_params.y, 0.05, 2.0), 1.0, u.water_params.y <= 0.0001 && u.water_params.z <= 0.0001);
        let wp_cym = select(clamp(u.water_params.z, 0.05, 1.0), 1.0, u.water_params.z <= 0.0001);
        let water_level_y = u.water_params.w;

        var local_cym = wp_cym;
        if (u.cymatic_ring.w > 0.05) {
            let d_cym_xz = length(in.world_pos.xz - u.cymatic_ring.xz);
            let cym_falloff = 1.0 - smoothstep(u.cymatic_ring.w * 0.45, u.cymatic_ring.w * 1.6, d_cym_xz);
            local_cym = mix(1.0, wp_cym, clamp(0.45 + 0.55 * cym_falloff, 0.0, 1.0));
        }
        let calm_gain = clamp(wp_chop * (0.22 + 0.78 * local_cym), 0.08, 1.85);

        // Multi-layer animated capillary ripple normal perturbation driven by live choppiness & Cymatic calming
        let flow_uv = select(
            in.world_pos.xz * 0.45 * detail_scale,
            vec2<f32>(in.uv.x * 5.2, in.uv.y * 2.2 - time * 2.6),
            is_waterfall
        );
        let r1 = fbm2(flow_uv * 2.2 + vec2<f32>(time * 0.35, -time * 0.28));
        let r2 = fbm2(flow_uv * 4.8 + vec2<f32>(-time * 0.48, time * 0.40));
        let r3 = fbm2(flow_uv * 9.5 + vec2<f32>(time * 0.62, time * 0.51));
        let bump_x = ((r1 - 0.5) * 0.22 + (r2 - 0.5) * 0.16 + (r3 - 0.5) * 0.08) * calm_gain;
        let bump_z = ((r2 - 0.5) * 0.22 - (r1 - 0.5) * 0.16 + (r3 - 0.5) * 0.08) * calm_gain;
        n = normalize(n + vec3<f32>(bump_x, 0.0, bump_z));

        // Beer-Lambert shallow-to-deep ocean absorption
        let shallow_col = vec3<f32>(0.025, 0.42, 0.48);
        let mid_col     = vec3<f32>(0.008, 0.16, 0.34);
        let deep_col    = vec3<f32>(0.003, 0.042, 0.14);
        let absorb_t = clamp(depth / 18.0, 0.0, 1.0);
        var water_col = select(
            mix(shallow_col, mid_col, clamp(depth / 5.5, 0.0, 1.0)),
            mix(mid_col, deep_col, clamp((depth - 5.5) / 18.0, 0.0, 1.0)),
            depth > 5.5
        );
        // Tint lightly by vertex biome color
        water_col = mix(water_col, albedo, 0.26);

        // Animated underwater caustics shining through shallow lagoon & plunge pools
        let caust = caustics_pattern(in.world_pos.xz * 0.45, time) * exp(-depth * 0.18);
        water_col += vec3<f32>(0.10, 0.42, 0.48) * caust * 0.55;

        // Shore, crest, and waterfall cascade whitewater foam driven by live choppiness & swell
        let foam_noise = fbm2(flow_uv * 3.8 + vec2<f32>(time * 0.25, -time * 0.35));
        let foam_energy = clamp((0.55 + 0.45 * wp_chop) * (0.45 + 0.55 * local_cym) * (0.70 + 0.30 * wp_swell), 0.25, 1.45);
        let shore_foam = smoothstep(2.2, 0.05, depth) * smoothstep(0.32, 0.72, foam_noise + (1.0 - clamp(depth / 2.2, 0.0, 1.0)) * 0.45);
        let cascade_foam = select(
            in.wave_crest * smoothstep(0.46, 0.80, foam_noise) * 0.48 * foam_energy,
            smoothstep(0.30, 0.80, foam_noise + 0.18) * 0.64 * clamp(0.65 + 0.35 * local_cym, 0.45, 1.15),
            is_waterfall
        );
        var foam = clamp(shore_foam * 0.92 * foam_energy + cascade_foam, 0.0, 1.0);

        // Concentric Harmonic Cymatic shimmer — gated to horizontal water plane near water_level_y
        // so vertical waterfall drops never exhibit harsh concentric arch artifacts!
        var cymatic_glow = vec3<f32>(0.0);
        let cym_active = max(select(0.0, 1.0, u.cymatic_ring.w > 0.05), clamp((1.0 - wp_cym) * 1.25, 0.0, 1.0));
        if (cym_active > 0.02 && !is_waterfall) {
            let ring_center_xz = select(vec2<f32>(0.0), u.cymatic_ring.xz, u.cymatic_ring.w > 0.05);
            let ref_y = select(water_level_y, u.cymatic_ring.y, u.cymatic_ring.w > 0.05);
            let vert_mask = exp(-pow((in.world_pos.y - ref_y) * 0.65, 2.0)) * smoothstep(0.55, 0.88, n_geo.y);
            let d_ring = length(in.world_pos.xz - ring_center_xz);
            let target_rad = select(12.0, u.cymatic_ring.w, u.cymatic_ring.w > 0.05);
            let ring_band = exp(-pow((d_ring - target_rad) * 0.55, 2.0)) * select(0.35, 1.0, u.cymatic_ring.w > 0.05);
            let harmonics = (sin(d_ring * 2.4 - time * 4.2) * 0.5 + 0.5) * exp(-d_ring * 0.14);
            let shimmer_gain = cym_active * vert_mask * (0.45 + 0.55 * (1.0 - wp_cym));
            foam = clamp(foam + ring_band * 0.28 * vert_mask * cym_active, 0.0, 1.0);
            cymatic_glow = vec3<f32>(0.12, 0.88, 1.0) * (ring_band * 0.85 + harmonics * 0.32) * shimmer_gain;
        }

        // Physical Fresnel sky reflection + crisp GGX sun glitter specular
        let ndv = max(dot(n, v), 0.001);
        let fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        let refl_dir = reflect(-v, n);
        let sky_refl = sample_sky_radiance(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z));

        let key_dir = normalize(u.key_light_dir.xyz);
        let shadow = sample_shadow_pcf(in.world_pos, n);
        let h_vec = normalize(v + key_dir);
        let sun_spec = pow(max(dot(n, h_vec), 0.0), 220.0) * 3.2 * shadow;
        let sun_glint = pow(max(dot(n, h_vec), 0.0), 28.0) * 0.22 * shadow;
        let sss = pow(clamp(dot(v, -key_dir + n * 0.45), 0.0, 1.0), 4.0) * 0.24 * (1.0 - absorb_t * 0.6);

        var col = mix(water_col * (0.55 + 0.45 * shadow), sky_refl, clamp(fres * 0.92, 0.06, 0.94));
        col += u.key_light_color.xyz * (sun_spec + sun_glint) + vec3<f32>(0.05, 0.46, 0.52) * sss;
        let foam_lit = vec3<f32>(0.86, 0.95, 0.98) * (0.42 + 0.58 * max(dot(n, key_dir), 0.0) * shadow);
        col = mix(col, foam_lit, foam);

        let water_alpha = clamp(select(alpha, 0.92, is_waterfall) + foam * 0.35 + fres * 0.22, 0.48, 0.97);
        let final_col = apply_height_distance_fog(col, in.world_pos, view_ray, cymatic_glow + albedo * emissive_str);
        return vec4<f32>(aces_tonemap(final_col * u.key_light_color.w), water_alpha);
    }

    // ------------------------------------------------------------------------
    // MAT 0..3: Procedural World-Space Micro-Detail & Normal Perturbation
    // ------------------------------------------------------------------------
    var proc_ao = 1.0;

    if (mat_id < 0.5) {
        // MAT 0: Textured PBR GLB (normal map if present)
        if (tex_flags >= 2.5) {
            let map_n = sampled_norm.xyz * 2.0 - vec3<f32>(1.0);
            if (dot(map_n, map_n) > 0.05) {
                let bumped = perturb_normal(n, in.world_pos, in.uv, normalize(vec3<f32>(map_n.x, map_n.y, max(map_n.z, 0.15))));
                n = normalize(mix(n, bumped, 0.85));
            }
        }
    } else if (mat_id < 1.5) {
        // MAT 1: Starship Brushed Titanium Bulkheads & Diamond Deck Grating
        let wp = in.world_pos * detail_scale;
        let is_floor = abs(n.y) > 0.72;
        if (is_floor) {
            // Industrial starship diamond tread & deck seam grid
            let grid = fract(wp.xz * 0.5);
            let seam = smoothstep(0.025, 0.0, min(min(grid.x, 1.0 - grid.x), min(grid.y, 1.0 - grid.y)));
            let diag_a = abs(fract((wp.x + wp.z) * 4.5) - 0.5);
            let diag_b = abs(fract((wp.x - wp.z) * 4.5) - 0.5);
            let tread = smoothstep(0.22, 0.10, min(diag_a, diag_b));
            albedo *= (1.0 - seam * 0.28 + tread * 0.05);
            roughness = clamp(roughness + seam * 0.20 - tread * 0.06, 0.12, 0.92);
            let bx = (sin((wp.x + wp.z) * 28.0) + sin((wp.x - wp.z) * 28.0)) * 0.04;
            let bz = (cos((wp.x + wp.z) * 28.0) - cos((wp.x - wp.z) * 28.0)) * 0.04;
            n = normalize(n + vec3<f32>(bx, 0.0, bz));
            proc_ao = 1.0 - seam * 0.25;
        } else {
            // Brushed horizontal titanium wall panels with bolted vertical rib seams
            let brush = (value_noise2(vec2<f32>(wp.x * 18.0 + wp.z * 18.0, wp.y * 42.0)) - 0.5) * 0.08;
            let panel_x = fract((wp.x + wp.z) * 0.35);
            let panel_y = fract(wp.y * 0.65);
            let seam = smoothstep(0.022, 0.0, min(min(panel_x, 1.0 - panel_x), min(panel_y, 1.0 - panel_y)));
            let bolt = smoothstep(0.07, 0.02, length(vec2<f32>(panel_x - 0.08, panel_y - 0.08)));
            albedo *= (1.0 + brush - seam * 0.32 + bolt * 0.08);
            roughness = clamp(roughness + seam * 0.22 + brush * 0.4, 0.14, 0.88);
            let bn = (fbm2(vec2<f32>(wp.x + wp.z, wp.y) * 5.0) - 0.5) * 0.07;
            n = normalize(n + vec3<f32>(bn, (panel_y - 0.5) * seam * 0.18, -bn));
            proc_ao = 1.0 - seam * 0.28;
        }
    } else if (mat_id < 2.5) {
        // MAT 2: Terrain Rock / Forest Moss / Stratified Canyon Sandstone (World-Space Triplanar)
        let wp = in.world_pos * 0.24 * detail_scale;
        let strata = sin(in.world_pos.y * 1.45 + fbm2(wp.xz * 1.8) * 3.2) * 0.5 + 0.5;
        let macro_n = fbm3(wp * 1.6);
        let micro_n = fbm3(wp * 6.5);
        let slope = 1.0 - clamp(n.y, 0.0, 1.0);

        // Stratified band modulation on cliffs + lush mottled detail on flat ground
        let rock_var = mix(0.76, 1.24, strata * 0.65 + macro_n * 0.35);
        let flat_var = mix(0.84, 1.18, micro_n);
        albedo *= mix(flat_var, rock_var, smoothstep(0.14, 0.55, slope));
        roughness = clamp(roughness + (micro_n - 0.5) * 0.18, 0.22, 0.96);

        // World-space FBM micro-normal perturbation
        let eps = 0.16;
        let h0 = fbm3(wp * 4.5);
        let hx = fbm3((wp + vec3<f32>(eps, 0.0, 0.0)) * 4.5);
        let hy = fbm3((wp + vec3<f32>(0.0, eps, 0.0)) * 4.5);
        let hz = fbm3((wp + vec3<f32>(0.0, 0.0, eps)) * 4.5);
        let grad = vec3<f32>(hx - h0, hy - h0, hz - h0) / eps;
        let bump_gain = mix(0.16, 0.34, slope);
        n = normalize(n - (grad - n * dot(grad, n)) * bump_gain);
        proc_ao = clamp(0.72 + 0.28 * macro_n, 0.55, 1.0);
    } else if (mat_id < 3.5) {
        // MAT 3: Wind-Rippled Aeolian Desert Sand + Sunset Quartz Sparkle
        let wp = in.world_pos * detail_scale;
        let warp = fbm2(wp.xz * 0.12) * 2.6;
        let rip1 = sin(wp.x * 2.4 + wp.z * 1.35 + warp);
        let rip2 = sin(wp.x * 5.8 + wp.z * 3.1 - warp * 0.6) * 0.4;
        let ripple = rip1 + rip2;
        let slope_s = 1.0 - clamp(n.y, 0.0, 1.0);
        let rip_mask = 1.0 - smoothstep(0.32, 0.68, slope_s);

        let d_rip = (cos(wp.x * 2.4 + wp.z * 1.35 + warp) * 0.16 + cos(wp.x * 5.8 + wp.z * 3.1 - warp * 0.6) * 0.09) * rip_mask;
        n = normalize(n + vec3<f32>(d_rip, 0.0, d_rip * 0.56));
        albedo *= (0.94 + 0.08 * ripple * rip_mask);

        // Micro quartz sand glint along sunlit crests
        let spark_cell = floor(wp.xz * 14.0);
        let spark_h = hash21(spark_cell);
        let l_dir = normalize(u.key_light_dir.xyz);
        let h_vec = normalize(v + l_dir);
        let glint = smoothstep(0.965, 0.999, spark_h) * pow(max(dot(n, h_vec), 0.0), 18.0);
        emissive_str += glint * 0.55;
        roughness = clamp(roughness - glint * 0.25, 0.35, 0.94);
    }

    // ------------------------------------------------------------------------
    // PBR Direct + Shadowed Key + Rim + Fill + 4 Point Lights + Hemisphere IBL
    // ------------------------------------------------------------------------
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let shadow = sample_shadow_pcf(in.world_pos, n);

    var lo = vec3<f32>(0.0);
    // 1. Key directional light modulated by 3x3 PCF shadow map!
    lo += eval_pbr_light(
        n, v, normalize(u.key_light_dir.xyz),
        u.key_light_color.xyz * u.key_light_dir.w * shadow,
        albedo, roughness, metallic, f0
    );
    // 2. Rim directional light
    lo += eval_pbr_light(
        n, v, normalize(u.rim_light_dir.xyz),
        u.rim_light_color.xyz * u.rim_light_dir.w,
        albedo, roughness, metallic, f0
    );
    // 3. Soft sky bounce fill light
    lo += eval_pbr_light(
        n, v, normalize(u.fill_light_dir.xyz),
        u.fill_light_color.xyz * u.fill_light_dir.w,
        albedo, roughness, metallic, f0
    );
    // 4. Four local point lights (cabin glow, holo-table, hyperdrives, Voltekka beam, oasis)
    lo += eval_point_light(in.world_pos, u.point_light_0_pos, u.point_light_0_color, n, v, albedo, roughness, metallic, f0);
    lo += eval_point_light(in.world_pos, u.point_light_1_pos, u.point_light_1_color, n, v, albedo, roughness, metallic, f0);
    lo += eval_point_light(in.world_pos, u.point_light_2_pos, u.point_light_2_color, n, v, albedo, roughness, metallic, f0);
    lo += eval_point_light(in.world_pos, u.point_light_3_pos, u.point_light_3_color, n, v, albedo, roughness, metallic, f0);

    // 5. Hemisphere sky/ground diffuse IBL + environment specular
    let hemi = n.y * 0.5 + 0.5;
    let amb_irrad = mix(u.sky_ground.xyz * 0.70 + vec3<f32>(0.04), u.sky_zenith.xyz * 0.85 + u.sky_horizon.xyz * 0.58, hemi);
    let n_dot_v = max(dot(n, v), 0.001);
    let fres_env = fresnel_schlick(n_dot_v, f0);
    let kd_env = (vec3<f32>(1.0) - fres_env) * (1.0 - metallic);
    let r_dir = reflect(-v, n);
    let env_spec_col = mix(sample_sky_radiance(r_dir), amb_irrad, roughness * roughness);
    let spec_ibl_weight = mix(1.0, 0.24, roughness);
    let ambient = (kd_env * albedo * amb_irrad + fres_env * env_spec_col * spec_ibl_weight) * u.fill_light_color.w * proc_ao;

    // 6. Grazing Fresnel Vibe rim lift
    let rim_fresnel = pow(1.0 - n_dot_v, 3.2) * max(dot(n, normalize(u.rim_light_dir.xyz)) * 0.5 + 0.5, 0.15);
    let rim_glow = u.rim_light_color.xyz * rim_fresnel * u.rim_light_color.w;

    let emissive = albedo * emissive_str;
    let lit = ambient + lo + rim_glow;
    let fogged = apply_height_distance_fog(lit, in.world_pos, view_ray, emissive);
    let mapped = aces_tonemap(fogged * u.key_light_color.w);
    return vec4<f32>(mapped, alpha);
}
"#;

const HUD_SHADER_WGSL: &str = r#"
@group(0) @binding(0) var font_tex: texture_2d<f32>;
@group(0) @binding(1) var font_sampler: sampler;

struct HudVertexIn {
    @location(0) pos_ndc: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct HudVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_hud(in: HudVertexIn) -> HudVertexOut {
    var out: HudVertexOut;
    out.clip_pos = vec4<f32>(in.pos_ndc, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_hud(in: HudVertexOut) -> @location(0) vec4<f32> {
    let sample = textureSample(font_tex, font_sampler, in.uv);
    return vec4<f32>(in.color.rgb * sample.rgb, in.color.a * sample.a);
}
"#;

// ============================================================================
// GPU Structs (100% Pod + Zeroable + Debug)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub key_light_dir: [f32; 4],
    pub key_light_color: [f32; 4],
    pub rim_light_dir: [f32; 4],
    pub rim_light_color: [f32; 4],
    pub fill_light_dir: [f32; 4],
    pub fill_light_color: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sky_ground: [f32; 4],
    pub fog_params: [f32; 4],
    pub fog_height_params: [f32; 4],
    pub shadow_params: [f32; 4],
    pub cymatic_ring: [f32; 4],
    /// Live Neptune water parameters: `[swell_amplitude, choppiness, cymatic_damping, water_level_y]`.
    pub water_params: [f32; 4],
    pub point_light_0_pos: [f32; 4],
    pub point_light_0_color: [f32; 4],
    pub point_light_1_pos: [f32; 4],
    pub point_light_1_color: [f32; 4],
    pub point_light_2_pos: [f32; 4],
    pub point_light_2_color: [f32; 4],
    pub point_light_3_pos: [f32; 4],
    pub point_light_3_color: [f32; 4],
}

impl Default for SceneUniforms {
    fn default() -> Self {
        make_camera_uniforms(
            Vec3::new(0.0, 4.0, 10.0),
            Vec3::ZERO,
            45.0,
            16.0 / 9.0,
            0.1,
            400.0,
            0.0,
        )
    }
}

/// Converts live `WaterGameplayState` (backed by `neptune::OceanWaveField` + active Harmonic Cymatics
/// pulses) into the 16-byte GPU uniform `[swell_amplitude, choppiness, cymatic_damping, water_level_y]`.
#[must_use]
pub fn water_uniforms_from_state(
    water: &crate::world_water::WaterGameplayState,
    water_level_y: f32,
) -> [f32; 4] {
    let field = water.neptune_wave_field();
    let cascade_amp: f32 = field.cascades.iter().map(|c| c.amplitude).sum();
    let swell_amplitude = (field.swell_scale * (cascade_amp / 0.62).clamp(0.25, 2.5)).clamp(0.05, 3.0);
    let choppiness = field.choppiness.clamp(0.05, 2.0);
    let mut cymatic_energy_scale = 1.0_f32;
    for pulse in &water.cymatic_pulses {
        if pulse.ttl_secs > 0.0 {
            cymatic_energy_scale *= 1.0 - pulse.damping.clamp(0.0, 0.95);
        }
    }
    let cymatic_damping = cymatic_energy_scale.clamp(0.05, 1.0);
    [swell_amplitude, choppiness, cymatic_damping, water_level_y + field.base_level]
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    /// `[roughness, metallic, emissive_strength, reserved]`
    pub mat_params: [f32; 4],
    /// `[mat_id (0..5), tex_flags (0..3), detail_scale, aux (depth/cascade/ao)]`
    pub extra: [f32; 4],
}

impl GpuVertex {
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        color: [f32; 4],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        mat_id: f32,
    ) -> Self {
        Self {
            position,
            normal,
            uv,
            color,
            mat_params: [roughness, metallic, emissive, 0.0],
            extra: [mat_id, 0.0, 1.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HudVertex {
    pub pos_ndc: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct DecodedRgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct MaterialTextures {
    pub albedo: Option<DecodedRgbaImage>,
    pub metallic_roughness: Option<DecodedRgbaImage>,
    pub normal: Option<DecodedRgbaImage>,
}

#[derive(Clone, Debug)]
pub struct MeshBatch {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub textures: MaterialTextures,
    pub translucent: bool,
    pub casts_shadow: bool,
}

impl MeshBatch {
    #[must_use]
    pub fn new_vertex_colored(translucent: bool) -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            textures: MaterialTextures::default(),
            translucent,
            casts_shadow: !translucent,
        }
    }

    pub fn push_tri(&mut self, a: GpuVertex, b: GpuVertex, c: GpuVertex) {
        let base = self.vertices.len() as u32;
        self.vertices.push(a);
        self.vertices.push(b);
        self.vertices.push(c);
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

/// Cached GPU-resident mesh batch for 60–120+ FPS interactive rendering with zero per-frame re-upload.
pub struct GpuMeshBatch {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    mat_bg: wgpu::BindGroup,
    translucent: bool,
    casts_shadow: bool,
}

impl fmt::Debug for GpuMeshBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuMeshBatch")
            .field("index_count", &self.index_count)
            .field("translucent", &self.translucent)
            .field("casts_shadow", &self.casts_shadow)
            .finish()
    }
}

// ============================================================================
// Pure-Rust 5x7 Pixel-Crisp Bitmap Font Atlas & 2D HUD Builder
// ============================================================================

const FONT_ATLAS_W: u32 = 512;
const FONT_ATLAS_H: u32 = 32;
const FONT_CELL_W: u32 = 6;

/// Returns 7 rows of 5-bit pixel masks (bit 4 = leftmost pixel) for printable ASCII `32..=95`.
fn glyph_5x7(ch: char) -> [u8; 7] {
    let c = ch.to_ascii_uppercase();
    match c {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '>' => [0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000],
        '<' => [0b00001, 0b00010, 0b00100, 0b01000, 0b00100, 0b00010, 0b00001],
        '\'' => [0b00100, 0b00100, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000],
        '"' => [0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        _ => [0b00000; 7],
    }
}

/// Generates the 512×32 RGBA8 font atlas texture in pure Rust.
/// Row 0..8 holds glyphs for ASCII 32..=95 (64 cells × 6px = 384px).
/// Pixels `(500..512, 20..32)` hold solid white `(255,255,255,255)` for solid HUD quads.
fn build_font_atlas_rgba() -> Vec<u8> {
    let mut buf = vec![0u8; (FONT_ATLAS_W * FONT_ATLAS_H * 4) as usize];
    for code in 32u32..=95u32 {
        let cell = code - 32;
        let x0 = cell * FONT_CELL_W;
        let rows = glyph_5x7(char::from_u32(code).unwrap_or(' '));
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    let px = x0 + rx;
                    let py = ry as u32;
                    let idx = ((py * FONT_ATLAS_W + px) * 4) as usize;
                    buf[idx] = 255;
                    buf[idx + 1] = 255;
                    buf[idx + 2] = 255;
                    buf[idx + 3] = 255;
                }
            }
        }
    }
    // Solid white swatch at bottom-right corner for arbitrary UI rectangles & bars
    for py in 20..32u32 {
        for px in 500..512u32 {
            let idx = ((py * FONT_ATLAS_W + px) * 4) as usize;
            buf[idx] = 255;
            buf[idx + 1] = 255;
            buf[idx + 2] = 255;
            buf[idx + 3] = 255;
        }
    }
    buf
}

/// Immediate-mode 2D HUD quad list rendered cleanly in a single GPU draw call.
#[derive(Clone, Debug)]
pub struct HudDrawList {
    pub width: f32,
    pub height: f32,
    pub vertices: Vec<HudVertex>,
    pub indices: Vec<u32>,
}

impl HudDrawList {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1) as f32,
            height: height.max(1) as f32,
            vertices: Vec::with_capacity(2048),
            indices: Vec::with_capacity(3072),
        }
    }

    fn px_to_ndc(&self, x: f32, y: f32) -> [f32; 2] {
        [(x / self.width) * 2.0 - 1.0, 1.0 - (y / self.height) * 2.0]
    }

    pub fn quad_uv(&mut self, x: f32, y: f32, w: f32, h: f32, u0: f32, v0: f32, u1: f32, v1: f32, color: [f32; 4]) {
        if w <= 0.0 || h <= 0.0 || color[3] <= 0.001 {
            return;
        }
        let base = self.vertices.len() as u32;
        let p0 = self.px_to_ndc(x, y);
        let p1 = self.px_to_ndc(x + w, y);
        let p2 = self.px_to_ndc(x + w, y + h);
        let p3 = self.px_to_ndc(x, y + h);
        self.vertices.push(HudVertex { pos_ndc: p0, uv: [u0, v0], color });
        self.vertices.push(HudVertex { pos_ndc: p1, uv: [u1, v0], color });
        self.vertices.push(HudVertex { pos_ndc: p2, uv: [u1, v1], color });
        self.vertices.push(HudVertex { pos_ndc: p3, uv: [u0, v1], color });
        self.indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        let su = 506.0 / FONT_ATLAS_W as f32;
        let sv = 26.0 / FONT_ATLAS_H as f32;
        self.quad_uv(x, y, w, h, su, sv, su, sv, color);
    }

    pub fn panel(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        bg: [f32; 4],
        border: [f32; 4],
        accent_top: [f32; 4],
    ) {
        self.rect(x, y, w, h, bg);
        let b = 1.5;
        self.rect(x, y, w, 2.5, accent_top);
        self.rect(x, y + h - b, w, b, border);
        self.rect(x, y, b, h, border);
        self.rect(x + w - b, y, b, h, border);
    }

    pub fn bar(&mut self, x: f32, y: f32, w: f32, h: f32, frac: f32, fill: [f32; 4], bg: [f32; 4]) {
        self.rect(x, y, w, h, bg);
        let clamped = frac.clamp(0.0, 1.0);
        if clamped > 0.001 {
            self.rect(x + 1.0, y + 1.0, (w - 2.0) * clamped, (h - 2.0).max(1.0), fill);
        }
    }

    pub fn text(&mut self, x: f32, y: f32, scale: f32, color: [f32; 4], s: &str) {
        let cw = 5.0 * scale;
        let ch = 7.0 * scale;
        let adv = 6.0 * scale;
        let mut cx = x;
        for raw_ch in s.chars() {
            let up = raw_ch.to_ascii_uppercase();
            if up == ' ' {
                cx += adv;
                continue;
            }
            let code = up as u32;
            if (32..=95).contains(&code) {
                let cell = code - 32;
                let u0 = (cell * FONT_CELL_W) as f32 / FONT_ATLAS_W as f32;
                let u1 = (cell * FONT_CELL_W + 5) as f32 / FONT_ATLAS_W as f32;
                let v0 = 0.0;
                let v1 = 7.0 / FONT_ATLAS_H as f32;
                // Subtle drop shadow for razor legibility over bright sky/water
                self.quad_uv(
                    cx + scale * 0.6,
                    y + scale * 0.6,
                    cw,
                    ch,
                    u0,
                    v0,
                    u1,
                    v1,
                    [0.02, 0.03, 0.06, color[3] * 0.85],
                );
                self.quad_uv(cx, y, cw, ch, u0, v0, u1, v1, color);
            }
            cx += adv;
        }
    }

    pub fn text_wrapped(&mut self, x: f32, y: f32, max_chars: usize, scale: f32, color: [f32; 4], s: &str) {
        let line_h = 10.0 * scale;
        let mut cur_y = y;
        let mut line = String::new();
        for word in s.split_whitespace() {
            if !line.is_empty() && line.len() + 1 + word.len() > max_chars {
                self.text(x, cur_y, scale, color, &line);
                cur_y += line_h;
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            self.text(x, cur_y, scale, color, &line);
        }
    }
}

// ============================================================================
// Starlight KOTOR 3 HUD Data Model & Builder
// ============================================================================

#[derive(Clone, Debug)]
pub struct PartyMemberHud {
    pub name: String,
    pub role: String,
    pub hp: i32,
    pub max_hp: i32,
    pub vibe_pct: f32,
    pub accent_rgb: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct DialogueChoiceHud {
    pub key: u8,
    pub tag: String,
    pub text: String,
    pub polarity: i32, // >0 Good Vibe cyan, <0 Bad Vibe magenta, 0 neutral/skill gold
}

#[derive(Clone, Debug)]
pub struct DialogueHudState {
    pub speaker: String,
    pub line: String,
    pub choices: Vec<DialogueChoiceHud>,
}

#[derive(Clone, Debug)]
pub struct GalaxyPlanetHud {
    pub id: String,
    pub name: String,
    pub biome: String,
    pub map_x: f32,
    pub map_y: f32,
    pub fuel_cost: u32,
    pub has_relay: bool,
    pub relay_collected: bool,
    pub current: bool,
}

#[derive(Clone, Debug)]
pub struct MinimapRoomRect {
    pub min_x: f32,
    pub max_x: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub is_water: bool,
}

#[derive(Clone, Debug)]
pub struct MinimapBlip {
    pub x: f32,
    pub z: f32,
    pub color: [f32; 4],
    pub size: f32,
}

#[derive(Clone, Debug)]
pub struct StarlightHudState {
    pub world_name: String,
    pub room_name: String,
    pub quest_objective: String,
    pub status_toast: Option<String>,
    pub fps: f32,
    pub frame_ms: f32,
    pub harmony_ego: i32,
    pub vibe_label: String,
    pub voltekka_charge_pct: f32,
    pub tactical_paused: bool,
    pub active_slot: Option<u8>,
    pub party: Vec<PartyMemberHud>,
    pub bpm: f32,
    pub bar_beat: String,
    pub beat_phase: f32,
    pub stem_levels: [f32; 5],
    pub player_xz: [f32; 2],
    pub player_yaw_rad: f32,
    pub minimap_extent: f32,
    pub minimap_rooms: Vec<MinimapRoomRect>,
    pub minimap_blips: Vec<MinimapBlip>,
    pub dialogue: Option<DialogueHudState>,
    pub galaxy_map_open: bool,
    pub galaxy_selected_idx: usize,
    pub galaxy_fuel: u32,
    pub galaxy_planets: Vec<GalaxyPlanetHud>,
}

/// Builds the complete KOTOR 3 / Starlight 2D HUD overlay (`HudDrawList`) for any viewport size.
#[must_use]
pub fn build_starlight_hud(hud: &StarlightHudState, width: u32, height: u32) -> HudDrawList {
    let mut dl = HudDrawList::new(width, height);
    let w = width as f32;
    let h = height as f32;
    let bg_dark = [0.035, 0.055, 0.095, 0.84];
    let border_cyan = [0.16, 0.72, 0.92, 0.75];
    let accent_cyan = [0.18, 0.94, 1.0, 0.95];
    let accent_gold = [1.0, 0.76, 0.24, 0.95];
    let accent_mag = [0.96, 0.26, 0.76, 0.95];
    let text_white = [0.94, 0.97, 1.0, 1.0];
    let text_dim = [0.66, 0.78, 0.88, 1.0];

    // 1. TOP-LEFT: Active World & Room + Quest Objective Banner
    dl.panel(16.0, 14.0, 386.0, 68.0, bg_dark, border_cyan, accent_cyan);
    dl.text(28.0, 24.0, 1.8, accent_cyan, &hud.world_name);
    dl.text(28.0, 44.0, 1.35, accent_gold, &format!("ZONE: {}", hud.room_name));
    dl.text(28.0, 60.0, 1.25, text_white, &format!("OBJ: {}", hud.quest_objective));

    // TOP-RIGHT: Telemetry Pill (FPS / MS / Tactical Pause badge)
    dl.panel(w - 236.0, 14.0, 220.0, 42.0, bg_dark, border_cyan, if hud.tactical_paused { accent_gold } else { accent_cyan });
    dl.text(
        w - 224.0,
        23.0,
        1.4,
        text_white,
        &format!("{:4.0} FPS | {:4.1} MS", hud.fps, hud.frame_ms),
    );
    let mode_txt = if hud.tactical_paused {
        "MODE: TACTICAL PAUSE"
    } else {
        "MODE: ACTION DUEL"
    };
    dl.text(
        w - 224.0,
        39.0,
        1.3,
        if hud.tactical_paused { accent_gold } else { accent_cyan },
        mode_txt,
    );

    if let Some(toast) = &hud.status_toast {
        let tw = (toast.len() as f32 * 8.0 + 28.0).clamp(260.0, 520.0);
        let tx = (w - tw) * 0.5;
        let ty = 90.0; // Strictly below top-left/top-right headers so ZERO overlap ever occurs
        dl.panel(tx, ty, tw, 28.0, [0.05, 0.08, 0.14, 0.90], accent_gold, accent_gold);
        dl.text(tx + 14.0, ty + 9.0, 1.3, accent_gold, toast);
    }

    // 2. BOTTOM-LEFT: Party Portrait Bars (Star Light / Bramble / Chime-01) + Vibe Polarity + Voltekka Charge
    let party_panel_h = 166.0;
    let party_y = h - party_panel_h - 14.0;
    dl.panel(16.0, party_y, 286.0, party_panel_h, bg_dark, border_cyan, accent_cyan);
    for (i, m) in hud.party.iter().take(3).enumerate() {
        let ry = party_y + 10.0 + i as f32 * 38.0;
        // Portrait swatch badge
        let badge_col = [m.accent_rgb[0], m.accent_rgb[1], m.accent_rgb[2], 0.95];
        dl.rect(26.0, ry, 28.0, 30.0, [0.08, 0.11, 0.18, 0.95]);
        dl.rect(28.0, ry + 2.0, 24.0, 26.0, badge_col);
        let init = m.name.chars().next().unwrap_or('S').to_string();
        dl.text(35.0, ry + 8.0, 2.0, [0.04, 0.05, 0.08, 1.0], &init);

        dl.text(62.0, ry + 1.0, 1.4, text_white, &m.name);
        dl.text(178.0, ry + 1.0, 1.2, text_dim, &format!("{}/{}", m.hp, m.max_hp));
        let hp_frac = (m.hp as f32 / m.max_hp.max(1) as f32).clamp(0.0, 1.0);
        dl.bar(62.0, ry + 15.0, 160.0, 7.0, hp_frac, [0.16, 0.88, 0.44, 0.95], [0.08, 0.14, 0.16, 0.9]);
        dl.bar(62.0, ry + 24.0, 160.0, 5.0, m.vibe_pct, accent_cyan, [0.08, 0.10, 0.18, 0.9]);
        dl.text(228.0, ry + 16.0, 1.1, text_dim, &m.role);
    }

    // Vibe Polarity & Voltekka Charge strip inside Bottom-Left panel
    let vy = party_y + 126.0;
    let vibe_norm = ((hud.harmony_ego as f32 + 100.0) / 200.0).clamp(0.0, 1.0);
    let vibe_col = if hud.harmony_ego >= 20 {
        accent_cyan
    } else if hud.harmony_ego <= -20 {
        accent_mag
    } else {
        accent_gold
    };
    dl.text(26.0, vy, 1.15, vibe_col, &format!("VIBE {} ({:+})", hud.vibe_label, hud.harmony_ego));
    dl.bar(26.0, vy + 12.0, 126.0, 6.0, vibe_norm, vibe_col, [0.10, 0.08, 0.16, 0.95]);
    dl.text(168.0, vy, 1.15, accent_gold, &format!("VOLTEKKA {:3.0}%", hud.voltekka_charge_pct * 100.0));
    dl.bar(168.0, vy + 12.0, 122.0, 6.0, hud.voltekka_charge_pct, accent_gold, [0.14, 0.10, 0.08, 0.95]);

    // 3. BOTTOM-CENTER: DualCombat Action Bar (hidden only while dialogue modal occupies bottom-center)
    if hud.dialogue.is_none() {
        let slots: [(u8, &str, &str, [f32; 4]); 8] = [
            (1, "1", "VIBE", accent_cyan),
            (2, "2", "VOLTEK", accent_gold),
            (3, "3", "DECOY", [0.46, 0.78, 1.0, 0.95]),
            (4, "4", "BLSTR", accent_mag),
            (5, "SPC", "PAUSE", [0.85, 0.90, 1.0, 0.95]),
            (6, "F", "TALK", [0.35, 0.95, 0.65, 0.95]),
            (7, "M", "MAP", [0.76, 0.56, 1.0, 0.95]),
            (8, "F5", "SAVE", [0.95, 0.80, 0.40, 0.95]),
        ];
        let slot_w = 68.0;
        let gap = 6.0;
        let bar_w = slots.len() as f32 * slot_w + (slots.len() as f32 - 1.0) * gap + 18.0;
        let bar_x = (w - bar_w) * 0.5;
        let bar_y = h - 68.0;
        dl.panel(bar_x, bar_y, bar_w, 54.0, bg_dark, border_cyan, accent_cyan);
        for (idx, &(id, key, label, col)) in slots.iter().enumerate() {
            let sx = bar_x + 9.0 + idx as f32 * (slot_w + gap);
            let sy = bar_y + 7.0;
            let active = hud.active_slot == Some(id) || (id == 5 && hud.tactical_paused);
            let slot_bg = if active {
                [col[0] * 0.35, col[1] * 0.35, col[2] * 0.35, 0.95]
            } else {
                [0.06, 0.09, 0.15, 0.90]
            };
            dl.panel(sx, sy, slot_w, 40.0, slot_bg, col, col);
            dl.text(sx + 6.0, sy + 6.0, 1.3, col, &format!("[{key}]"));
            dl.text(sx + 6.0, sy + 23.0, 1.2, text_white, label);
        }
    }

    // 4. BOTTOM-RIGHT: Harmonix 960-PPQ Beat & 5-Stem EQ Meter + 2D Walkmesh Minimap
    let br_w = 270.0;
    let br_h = 166.0;
    let br_x = w - br_w - 16.0;
    let br_y = h - br_h - 14.0;
    dl.panel(br_x, br_y, br_w, br_h, bg_dark, border_cyan, accent_cyan);

    // 4a. Harmonix 960-PPQ 5-Stem EQ (left half of bottom-right panel)
    let eq_x = br_x + 10.0;
    dl.text(eq_x, br_y + 10.0, 1.2, accent_cyan, &format!("HARMONIX {:3.0} BPM", hud.bpm));
    dl.text(eq_x, br_y + 24.0, 1.2, accent_gold, &hud.bar_beat);
    // Live beat pulse dot
    let pulse = (1.0 - hud.beat_phase).powf(2.4);
    dl.rect(eq_x + 98.0, br_y + 22.0, 14.0, 10.0, [0.16 + 0.84 * pulse, 0.88 * pulse + 0.12, 1.0, 0.95]);
    let stem_labels = ["B", "D", "K", "G", "V"];
    let stem_colors: [[f32; 4]; 5] = [
        [0.18, 0.86, 1.0, 0.95],
        [0.24, 0.95, 0.62, 0.95],
        [0.98, 0.78, 0.22, 0.95],
        [0.98, 0.42, 0.26, 0.95],
        [0.92, 0.28, 0.96, 0.95],
    ];
    for i in 0..5 {
        let bx = eq_x + i as f32 * 22.0;
        let by = br_y + 42.0;
        let bh = 94.0;
        dl.rect(bx, by, 16.0, bh, [0.06, 0.08, 0.14, 0.92]);
        let lvl = (hud.stem_levels[i] * (0.72 + 0.28 * pulse)).clamp(0.08, 1.0);
        let fill_h = (bh - 4.0) * lvl;
        dl.rect(bx + 2.0, by + bh - 2.0 - fill_h, 12.0, fill_h, stem_colors[i]);
        dl.text(bx + 4.0, by + bh + 6.0, 1.2, text_dim, stem_labels[i]);
    }

    // 4b. 2D Walkmesh Minimap (right half of bottom-right panel)
    let mm_size = 128.0;
    let mm_x = br_x + br_w - mm_size - 10.0;
    let mm_y = br_y + 24.0;
    dl.text(mm_x, br_y + 10.0, 1.2, text_white, "WALKMESH RADAR");
    dl.panel(mm_x, mm_y, mm_size, mm_size, [0.02, 0.04, 0.07, 0.94], border_cyan, border_cyan);
    let ext = hud.minimap_extent.max(10.0);
    let to_mm = |wx: f32, wz: f32| -> (f32, f32) {
        let nx = ((wx / ext) * 0.5 + 0.5).clamp(0.04, 0.96);
        let nz = ((wz / ext) * 0.5 + 0.5).clamp(0.04, 0.96);
        (mm_x + nx * mm_size, mm_y + nz * mm_size)
    };
    for rm in &hud.minimap_rooms {
        let (x0, y0) = to_mm(rm.min_x, rm.min_z);
        let (x1, y1) = to_mm(rm.max_x, rm.max_z);
        let rw = (x1 - x0).max(2.0);
        let rh = (y1 - y0).max(2.0);
        let col = if rm.is_water {
            [0.08, 0.44, 0.64, 0.70]
        } else {
            [0.16, 0.28, 0.40, 0.72]
        };
        dl.rect(x0, y0, rw, rh, col);
    }
    for blip in &hud.minimap_blips {
        let (bx, by) = to_mm(blip.x, blip.z);
        let s = blip.size.max(3.0);
        dl.rect(bx - s * 0.5, by - s * 0.5, s, s, blip.color);
    }
    // Player arrow dot + facing tick
    let (px, py) = to_mm(hud.player_xz[0], hud.player_xz[1]);
    dl.rect(px - 3.5, py - 3.5, 7.0, 7.0, accent_gold);
    let fx = px + hud.player_yaw_rad.sin() * 7.0;
    let fy = py - hud.player_yaw_rad.cos() * 7.0;
    dl.rect(fx - 2.0, fy - 2.0, 4.0, 4.0, [1.0, 1.0, 1.0, 1.0]);

    // 5. CONTEXT MODAL: Branching KOTOR Dialogue Box
    if let Some(dlg) = &hud.dialogue {
        let dw = (w - 640.0).clamp(520.0, 680.0);
        let dh = 186.0;
        let dx = (w - dw) * 0.5;
        let dy = h - dh - 14.0;
        dl.panel(dx, dy, dw, dh, [0.025, 0.04, 0.08, 0.94], accent_gold, accent_gold);
        dl.text(dx + 16.0, dy + 12.0, 1.8, accent_gold, &dlg.speaker);
        dl.text_wrapped(dx + 16.0, dy + 34.0, 64, 1.4, text_white, &dlg.line);

        let mut cy = dy + 86.0;
        for ch in &dlg.choices {
            let tag_col = if ch.polarity > 0 {
                accent_cyan
            } else if ch.polarity < 0 {
                accent_mag
            } else {
                accent_gold
            };
            dl.rect(dx + 14.0, cy - 3.0, dw - 28.0, 26.0, [0.06, 0.09, 0.16, 0.88]);
            dl.text(
                dx + 22.0,
                cy + 3.0,
                1.35,
                tag_col,
                &format!("[{}] [{}]", ch.key, ch.tag),
            );
            dl.text(dx + 184.0, cy + 3.0, 1.3, text_white, &ch.text);
            cy += 30.0;
        }
    }

    // 6. CONTEXT MODAL: 17-Planet Galaxy Map Selector
    if hud.galaxy_map_open {
        let gw = 780.0_f32.min(w - 80.0);
        let gh = 450.0_f32.min(h - 110.0);
        let gx = (w - gw) * 0.5;
        let gy = (h - gh) * 0.5 - 16.0;
        dl.panel(gx, gy, gw, gh, [0.02, 0.035, 0.075, 0.94], accent_cyan, accent_cyan);
        dl.text(gx + 18.0, gy + 14.0, 2.0, accent_cyan, "PLATINUM DOVE // 17-PLANET GALAXY MAP");
        dl.text(
            gx + gw - 210.0,
            gy + 16.0,
            1.4,
            accent_gold,
            &format!("FUEL: {} | [ENTER] JUMP", hud.galaxy_fuel),
        );

        // Left: Star chart plot
        let chart_x = gx + 18.0;
        let chart_y = gy + 48.0;
        let chart_w = gw * 0.48;
        let chart_h = gh - 70.0;
        dl.panel(chart_x, chart_y, chart_w, chart_h, [0.012, 0.02, 0.05, 0.95], border_cyan, border_cyan);
        for (i, p) in hud.galaxy_planets.iter().enumerate() {
            let px = chart_x + (p.map_x.clamp(0.05, 0.95)) * chart_w;
            let py = chart_y + (p.map_y.clamp(0.08, 0.92)) * chart_h;
            let selected = i == hud.galaxy_selected_idx;
            let col = if p.current {
                accent_gold
            } else if selected {
                accent_cyan
            } else if p.has_relay && !p.relay_collected {
                accent_mag
            } else {
                [0.52, 0.72, 0.92, 0.9]
            };
            let s = if selected || p.current { 9.0 } else { 6.0 };
            dl.rect(px - s * 0.5, py - s * 0.5, s, s, col);
            if selected || p.current {
                dl.text(px + 8.0, py - 4.0, 1.1, col, &p.name);
            }
        }

        // Right: Planet directory list
        let list_x = chart_x + chart_w + 16.0;
        let list_w = gx + gw - list_x - 16.0;
        for (i, p) in hud.galaxy_planets.iter().take(17).enumerate() {
            let ry = chart_y + i as f32 * 22.0;
            let selected = i == hud.galaxy_selected_idx;
            if selected {
                dl.rect(list_x, ry - 2.0, list_w, 20.0, [0.10, 0.24, 0.36, 0.92]);
            }
            let tag = if p.current {
                "HERE"
            } else if p.relay_collected {
                "RLY*"
            } else if p.has_relay {
                "RLY "
            } else {
                "    "
            };
            let row_col = if selected {
                accent_cyan
            } else if p.current {
                accent_gold
            } else {
                text_white
            };
            dl.text(
                list_x + 6.0,
                ry + 2.0,
                1.2,
                row_col,
                &format!("{:2}. {} [{}] F:{}", i + 1, p.name, tag, p.fuel_cost),
            );
        }
    }

    dl
}

// ============================================================================
// Shared PbrRenderer (Headless Offscreen + Live Interactive Surface)
// ============================================================================

pub struct PbrRenderer {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub adapter_device_type: String,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub color_format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,
    shadow_pass_bgl: wgpu::BindGroupLayout,
    scene_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    shadow_view: wgpu::TextureView,
    white_srgb_view: wgpu::TextureView,
    white_linear_view: wgpu::TextureView,
    flat_normal_view: wgpu::TextureView,
    hud_bg: wgpu::BindGroup,
    msaa_color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    // Offscreen readback targets (for capture & showcase)
    resolve_color_tex: wgpu::Texture,
    resolve_color_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl fmt::Debug for PbrRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PbrRenderer")
            .field("adapter_name", &self.adapter_name)
            .field("adapter_backend", &self.adapter_backend)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl PbrRenderer {
    /// Creates a headless hardware GPU Metal/Vulkan/DX12 renderer (for offscreen PNG capture & benchmarks).
    pub fn new_headless(width: u32, height: u32) -> Result<Self, String> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu request_adapter failed: {e}"))?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Starlight PBR + Shadow GPU Device"),
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu request_device failed: {e}"))?;

        Ok(Self::from_device_queue(
            info.name,
            format!("{:?}", info.backend),
            format!("{:?}", info.device_type),
            device,
            queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            width,
            height,
        ))
    }

    /// Constructs the renderer atop an already-created `(device, queue)` (e.g. bound to a `winit` surface).
    #[allow(clippy::too_many_arguments)]
    pub fn from_device_queue(
        adapter_name: String,
        adapter_backend: String,
        adapter_device_type: String,
        device: wgpu::Device,
        queue: wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Starlight AAA PBR + Shadow + Neptune WGSL"),
            source: wgpu::ShaderSource::Wgsl(PBR_SHADER_WGSL.into()),
        });
        let hud_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Starlight 2D HUD WGSL"),
            source: wgpu::ShaderSource::Wgsl(HUD_SHADER_WGSL.into()),
        });

        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow Pass Uniform-Only BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene + Shadow BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PBR Material BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let hud_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HUD Font Atlas BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let depth_format = wgpu::TextureFormat::Depth32Float;
        let vertex_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 64,
                shader_location: 5,
                format: wgpu::VertexFormat::Float32x4,
            },
        ];
        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attrs,
        };

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow Pipeline Layout"),
            bind_group_layouts: &[Some(&shadow_pass_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Directional 2048 Shadow Pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(vbuf_layout.clone())],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sky Pipeline Layout"),
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sky Dome Pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("PBR Mesh Pipeline Layout"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Opaque AAA PBR Pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[Some(vbuf_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_mesh"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let translucent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Translucent Water/Glass/FX Pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[Some(vbuf_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_mesh"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let hud_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 8,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
        ];
        let hud_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HUD Pipeline Layout"),
            bind_group_layouts: &[Some(&hud_bgl)],
            immediate_size: 0,
        });
        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("2D HUD Overlay Pipeline"),
            layout: Some(&hud_layout),
            vertex: wgpu::VertexState {
                module: &hud_shader,
                entry_point: Some("vs_hud"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<HudVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &hud_attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_shader,
                entry_point: Some("fs_hud"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear Repeat Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow PCF Comparison Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("2048x2048 Directional Shadow Map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let white_srgb_view = upload_rgba_texture(
            &device,
            &queue,
            &[255, 255, 255, 255],
            1,
            1,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let white_linear_view = upload_rgba_texture(
            &device,
            &queue,
            &[255, 255, 255, 255],
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let flat_normal_view = upload_rgba_texture(
            &device,
            &queue,
            &[128, 128, 255, 255],
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let font_pixels = build_font_atlas_rgba();
        let font_view = upload_rgba_texture(
            &device,
            &queue,
            &font_pixels,
            FONT_ATLAS_W,
            FONT_ATLAS_H,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("HUD Crisp Nearest Sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let hud_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HUD Font BG"),
            layout: &hud_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&font_sampler),
                },
            ],
        });

        let w = width.max(1);
        let h = height.max(1);
        let (msaa_color_view, depth_view, resolve_color_tex, resolve_color_view, readback_buf, padded_bytes_per_row) =
            create_viewport_targets(&device, color_format, w, h);

        Self {
            adapter_name,
            adapter_backend,
            adapter_device_type,
            device,
            queue,
            color_format,
            width: w,
            height: h,
            shadow_pipeline,
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            hud_pipeline,
            shadow_pass_bgl,
            scene_bgl,
            mat_bgl,
            sampler,
            shadow_sampler,
            shadow_view,
            white_srgb_view,
            white_linear_view,
            flat_normal_view,
            hud_bg,
            msaa_color_view,
            depth_view,
            resolve_color_tex,
            resolve_color_view,
            readback_buf,
            padded_bytes_per_row,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        let (msaa, depth, rtex, rview, rbuf, pbpr) =
            create_viewport_targets(&self.device, self.color_format, w, h);
        self.msaa_color_view = msaa;
        self.depth_view = depth;
        self.resolve_color_tex = rtex;
        self.resolve_color_view = rview;
        self.readback_buf = rbuf;
        self.padded_bytes_per_row = pbpr;
    }

    /// Uploads a CPU `MeshBatch` into a cached `GpuMeshBatch` for fast multi-frame rendering.
    #[must_use]
    pub fn upload_batch(&self, batch: &MeshBatch) -> Option<GpuMeshBatch> {
        if batch.indices.is_empty() || batch.vertices.is_empty() {
            return None;
        }
        let vbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Cached PBR VB"),
                contents: bytemuck::cast_slice(&batch.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let ibuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Cached PBR IB"),
                contents: bytemuck::cast_slice(&batch.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        let albedo_owned = batch.textures.albedo.as_ref().map(|img| {
            upload_rgba_texture(
                &self.device,
                &self.queue,
                &img.pixels,
                img.width,
                img.height,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            )
        });
        let mr_owned = batch.textures.metallic_roughness.as_ref().map(|img| {
            upload_rgba_texture(
                &self.device,
                &self.queue,
                &img.pixels,
                img.width,
                img.height,
                wgpu::TextureFormat::Rgba8Unorm,
            )
        });
        let norm_owned = batch.textures.normal.as_ref().map(|img| {
            upload_rgba_texture(
                &self.device,
                &self.queue,
                &img.pixels,
                img.width,
                img.height,
                wgpu::TextureFormat::Rgba8Unorm,
            )
        });

        let mat_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("PBR Material BG"),
            layout: &self.mat_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        albedo_owned.as_ref().unwrap_or(&self.white_srgb_view),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        mr_owned.as_ref().unwrap_or(&self.white_linear_view),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        norm_owned.as_ref().unwrap_or(&self.flat_normal_view),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        Some(GpuMeshBatch {
            vbuf,
            ibuf,
            index_count: batch.indices.len() as u32,
            mat_bg,
            translucent: batch.translucent,
            casts_shadow: batch.casts_shadow,
        })
    }

    fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        uniforms: &SceneUniforms,
        static_batches: &[GpuMeshBatch],
        dynamic_gpu: &[GpuMeshBatch],
        hud: Option<&HudDrawList>,
    ) {
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scene Uniform Buffer"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let shadow_pass_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow Pass Uniform BG"),
            layout: &self.shadow_pass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let scene_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene + Shadow BG"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });

        // Pass 1: 2048x2048 Directional Shadow Map Depth Pass
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Directional Shadow Map Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            spass.set_pipeline(&self.shadow_pipeline);
            spass.set_bind_group(0, &shadow_pass_bg, &[]);
            for b in static_batches.iter().chain(dynamic_gpu.iter()) {
                if !b.casts_shadow {
                    continue;
                }
                spass.set_vertex_buffer(0, b.vbuf.slice(..));
                spass.set_index_buffer(b.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                spass.draw_indexed(0..b.index_count, 0, 0..1);
            }
        }

        // Pass 2: 4x-MSAA Sky Dome + Opaque PBR + Translucent Neptune Water/Glass/FX
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Starlight Main PBR Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(target_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.01,
                            g: 0.015,
                            b: 0.03,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 2a. Sky Dome
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &scene_bg, &[]);
            pass.draw(0..3, 0..1);

            // 2b. Opaque PBR Meshes
            pass.set_pipeline(&self.opaque_pipeline);
            pass.set_bind_group(0, &scene_bg, &[]);
            for b in static_batches
                .iter()
                .chain(dynamic_gpu.iter())
                .filter(|b| !b.translucent)
            {
                pass.set_bind_group(1, &b.mat_bg, &[]);
                pass.set_vertex_buffer(0, b.vbuf.slice(..));
                pass.set_index_buffer(b.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..b.index_count, 0, 0..1);
            }

            // 2c. Translucent Neptune Water / Glass / FX Meshes
            pass.set_pipeline(&self.translucent_pipeline);
            pass.set_bind_group(0, &scene_bg, &[]);
            for b in static_batches
                .iter()
                .chain(dynamic_gpu.iter())
                .filter(|b| b.translucent)
            {
                pass.set_bind_group(1, &b.mat_bg, &[]);
                pass.set_vertex_buffer(0, b.vbuf.slice(..));
                pass.set_index_buffer(b.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..b.index_count, 0, 0..1);
            }
        }

        // Pass 3: Crisp Pixel-Aligned 2D HUD Overlay directly onto resolved target
        if let Some(hud_list) = hud
            && !hud_list.indices.is_empty()
            && !hud_list.vertices.is_empty()
        {
            let hud_vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("HUD VB"),
                    contents: bytemuck::cast_slice(&hud_list.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let hud_ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("HUD IB"),
                    contents: bytemuck::cast_slice(&hud_list.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            let mut hpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Starlight 2D HUD Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            hpass.set_pipeline(&self.hud_pipeline);
            hpass.set_bind_group(0, &self.hud_bg, &[]);
            hpass.set_vertex_buffer(0, hud_vb.slice(..));
            hpass.set_index_buffer(hud_ib.slice(..), wgpu::IndexFormat::Uint32);
            hpass.draw_indexed(0..hud_list.indices.len() as u32, 0, 0..1);
        }
    }

    /// Renders a live interactive frame directly to a swapchain surface texture view.
    pub fn render_to_view(
        &self,
        target_view: &wgpu::TextureView,
        uniforms: &SceneUniforms,
        static_batches: &[GpuMeshBatch],
        dynamic_batches: &[MeshBatch],
        hud: Option<&HudDrawList>,
    ) {
        let dyn_gpu: Vec<GpuMeshBatch> = dynamic_batches
            .iter()
            .filter_map(|b| self.upload_batch(b))
            .collect();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Interactive Frame Encoder"),
            });
        self.encode_frame(&mut encoder, target_view, uniforms, static_batches, &dyn_gpu, hud);
        self.queue.submit(Some(encoder.finish()));
    }

    /// Renders a single offscreen frame and waits for GPU completion (for accurate GPU benchmarking).
    pub fn render_offscreen_benchmark_frame(
        &self,
        uniforms: &SceneUniforms,
        static_batches: &[GpuMeshBatch],
        dynamic_batches: &[MeshBatch],
        hud: Option<&HudDrawList>,
    ) -> Result<f64, String> {
        let dyn_gpu: Vec<GpuMeshBatch> = dynamic_batches
            .iter()
            .filter_map(|b| self.upload_batch(b))
            .collect();
        let t0 = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Benchmark Frame Encoder"),
            });
        self.encode_frame(
            &mut encoder,
            &self.resolve_color_view,
            uniforms,
            static_batches,
            &dyn_gpu,
            hud,
        );
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("device.poll failed: {e:?}"))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Renders an offscreen frame with shadow pass + PBR + HUD and reads back RGBA8 pixels.
    pub fn render_offscreen_rgba(
        &self,
        uniforms: &SceneUniforms,
        static_batches: &[GpuMeshBatch],
        dynamic_batches: &[MeshBatch],
        hud: Option<&HudDrawList>,
    ) -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, f64), String> {
        let dyn_gpu: Vec<GpuMeshBatch> = dynamic_batches
            .iter()
            .filter_map(|b| self.upload_batch(b))
            .collect();

        let gpu_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Offscreen Capture Encoder"),
            });
        self.encode_frame(
            &mut encoder,
            &self.resolve_color_view,
            uniforms,
            static_batches,
            &dyn_gpu,
            hud,
        );

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.resolve_color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("device.poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map_async channel error: {e}"))?
            .map_err(|e| format!("map_async buffer error: {e:?}"))?;

        let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e:?}"))?;
        let unpadded = (self.width * 4) as usize;
        let padded = self.padded_bytes_per_row as usize;
        let mut pixels = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in 0..self.height as usize {
            let start = row * padded;
            pixels.extend_from_slice(&mapped[start..start + unpadded]);
        }
        drop(mapped);
        self.readback_buf.unmap();

        let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(self.width, self.height, pixels)
            .ok_or_else(|| "failed to construct ImageBuffer from GPU readback".to_string())?;
        Ok((img, gpu_ms))
    }
}

fn create_viewport_targets(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Buffer,
    u32,
) {
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MSAA Color Target"),
        size: extent,
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let msaa_view = msaa_tex.create_view(&Default::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MSAA Depth Target"),
        size: extent,
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());

    let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Resolve Color Target"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let resolve_view = resolve_tex.create_view(&Default::default());

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Offscreen Readback Buffer"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    (msaa_view, depth_view, resolve_tex, resolve_view, readback_buf, padded_bpr)
}

fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixels: &[u8],
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Uploaded RGBA Texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        size,
    );
    tex.create_view(&Default::default())
}

// ============================================================================
// Camera, Shadow Frustum & Procedural Geometry Helpers
// ============================================================================

#[must_use]
pub fn look_at_rh_mat4(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

#[must_use]
pub fn perspective_rh_wgpu(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let r = far / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect.max(0.1), 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * near, 0.0),
    )
}

#[must_use]
pub fn ortho_rh_wgpu(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rml = right - left;
    let tmb = top - bottom;
    let fmn = far - near;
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

/// Computes a tight directional shadow light view-projection matrix centered on `center` with extent `radius`.
#[must_use]
pub fn compute_directional_light_vp(center: Vec3, radius: f32, dir_to_light: Vec3) -> Mat4 {
    let l = dir_to_light.normalize_or(Vec3::Y);
    let up = if l.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let eye = center + l * (radius * 2.2);
    let view = look_at_rh_mat4(eye, center, up);
    let proj = ortho_rh_wgpu(-radius, radius, -radius, radius, 0.2, radius * 5.2);
    proj * view
}

#[must_use]
pub fn make_camera_uniforms(
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
    aspect: f32,
    near: f32,
    far: f32,
    sky_mode: f32,
) -> SceneUniforms {
    let view = look_at_rh_mat4(eye, target, Vec3::Y);
    let proj = perspective_rh_wgpu(fov_deg.to_radians(), aspect, near, far);
    let vp = proj * view;
    let inv_vp = vp.inverse();
    let key_dir = Vec3::new(0.55, 0.72, 0.42).normalize();
    let light_vp = compute_directional_light_vp(target, 42.0, key_dir);

    SceneUniforms {
        view_proj: vp.to_cols_array_2d(),
        inv_view_proj: inv_vp.to_cols_array_2d(),
        light_view_proj: light_vp.to_cols_array_2d(),
        camera_pos: [eye.x, eye.y, eye.z, sky_mode],
        key_light_dir: [key_dir.x, key_dir.y, key_dir.z, 3.0],
        key_light_color: [1.0, 0.93, 0.84, 1.08],
        rim_light_dir: [-0.65, 0.35, -0.68, 2.2],
        rim_light_color: [0.35, 0.78, 1.0, 0.50],
        fill_light_dir: [-0.45, 0.55, 0.70, 0.85],
        fill_light_color: [0.55, 0.68, 0.92, 0.62],
        sky_zenith: [0.03, 0.05, 0.14, 0.0],
        sky_horizon: [0.10, 0.14, 0.28, 0.0],
        sky_ground: [0.03, 0.035, 0.06, 0.0],
        fog_params: [0.10, 0.14, 0.24, 0.0],
        fog_height_params: [0.0, 0.04, 0.86, 0.0],
        shadow_params: [0.0012, 0.045, 0.78, 1.0 / SHADOW_MAP_SIZE as f32],
        cymatic_ring: [0.0; 4],
        water_params: [1.0, 1.0, 1.0, 0.0],
        point_light_0_pos: [0.0; 4],
        point_light_0_color: [0.0; 4],
        point_light_1_pos: [0.0; 4],
        point_light_1_color: [0.0; 4],
        point_light_2_pos: [0.0; 4],
        point_light_2_color: [0.0; 4],
        point_light_3_pos: [0.0; 4],
        point_light_3_color: [0.0; 4],
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_prism_cylinder(
    batch: &mut MeshBatch,
    center: Vec3,
    r_bottom: f32,
    r_top: f32,
    height: f32,
    sides: usize,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_id: f32,
) {
    let y0 = center.y;
    let y1 = center.y + height;
    let mp = [roughness, metallic, emissive, 0.0];
    let ex = [mat_id, 0.0, 1.0, 0.0];
    for i in 0..sides {
        let a0 = TAU * (i as f32 / sides as f32);
        let a1 = TAU * ((i + 1) as f32 / sides as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let p00 = Vec3::new(center.x + r_bottom * c0, y0, center.z + r_bottom * s0);
        let p10 = Vec3::new(center.x + r_bottom * c1, y0, center.z + r_bottom * s1);
        let p11 = Vec3::new(center.x + r_top * c1, y1, center.z + r_top * s1);
        let p01 = Vec3::new(center.x + r_top * c0, y1, center.z + r_top * s0);

        let n0 = Vec3::new(c0, (r_bottom - r_top) / height.max(0.05), s0).normalize();
        let n1 = Vec3::new(c1, (r_bottom - r_top) / height.max(0.05), s1).normalize();

        let v00 = GpuVertex { position: p00.to_array(), normal: n0.to_array(), uv: [0.0, 0.0], color, mat_params: mp, extra: ex };
        let v10 = GpuVertex { position: p10.to_array(), normal: n1.to_array(), uv: [1.0, 0.0], color, mat_params: mp, extra: ex };
        let v11 = GpuVertex { position: p11.to_array(), normal: n1.to_array(), uv: [1.0, 1.0], color, mat_params: mp, extra: ex };
        let v01 = GpuVertex { position: p01.to_array(), normal: n0.to_array(), uv: [0.0, 1.0], color, mat_params: mp, extra: ex };
        batch.push_tri(v00, v11, v10);
        batch.push_tri(v00, v01, v11);

        let tc = GpuVertex { position: [center.x, y1, center.z], normal: [0.0, 1.0, 0.0], uv: [0.5, 0.5], color, mat_params: mp, extra: ex };
        let t0 = GpuVertex { position: p01.to_array(), normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], color, mat_params: mp, extra: ex };
        let t1 = GpuVertex { position: p11.to_array(), normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0], color, mat_params: mp, extra: ex };
        batch.push_tri(tc, t1, t0);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_torus_ring(
    batch: &mut MeshBatch,
    center: Vec3,
    major_r: f32,
    minor_r: f32,
    seg_u: usize,
    seg_v: usize,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_id: f32,
) {
    let mp = [roughness, metallic, emissive, 0.0];
    let ex = [mat_id, 0.0, 1.0, 0.0];
    let pt = |iu: usize, iv: usize| -> (Vec3, Vec3) {
        let u = TAU * (iu as f32 / seg_u as f32);
        let v = TAU * (iv as f32 / seg_v as f32);
        let dir_xz = Vec3::new(u.cos(), 0.0, u.sin());
        let n = (dir_xz * v.cos() + Vec3::Y * v.sin()).normalize();
        let p = center + dir_xz * (major_r + minor_r * v.cos()) + Vec3::Y * (minor_r * v.sin());
        (p, n)
    };
    for iu in 0..seg_u {
        for iv in 0..seg_v {
            let (p00, n00) = pt(iu, iv);
            let (p10, n10) = pt(iu + 1, iv);
            let (p11, n11) = pt(iu + 1, iv + 1);
            let (p01, n01) = pt(iu, iv + 1);
            let v00 = GpuVertex { position: p00.to_array(), normal: n00.to_array(), uv: [0.0, 0.0], color, mat_params: mp, extra: ex };
            let v10 = GpuVertex { position: p10.to_array(), normal: n10.to_array(), uv: [1.0, 0.0], color, mat_params: mp, extra: ex };
            let v11 = GpuVertex { position: p11.to_array(), normal: n11.to_array(), uv: [1.0, 1.0], color, mat_params: mp, extra: ex };
            let v01 = GpuVertex { position: p01.to_array(), normal: n01.to_array(), uv: [0.0, 1.0], color, mat_params: mp, extra: ex };
            batch.push_tri(v00, v10, v11);
            batch.push_tri(v00, v11, v01);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_uv_sphere(
    batch: &mut MeshBatch,
    center: Vec3,
    scale: Vec3,
    rings: usize,
    sectors: usize,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_id: f32,
) {
    let mp = [roughness, metallic, emissive, 0.0];
    let ex = [mat_id, 0.0, 1.0, 0.0];
    let sample = |ir: usize, is: usize| -> (Vec3, Vec3) {
        let phi = PI * (ir as f32 / rings as f32);
        let theta = TAU * (is as f32 / sectors as f32);
        let unit = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
        let p = center + unit * scale;
        let n = (unit / scale.max(Vec3::splat(0.01))).normalize();
        (p, n)
    };
    for ir in 0..rings {
        for is in 0..sectors {
            let (p00, n00) = sample(ir, is);
            let (p10, n10) = sample(ir + 1, is);
            let (p11, n11) = sample(ir + 1, is + 1);
            let (p01, n01) = sample(ir, is + 1);
            let v00 = GpuVertex { position: p00.to_array(), normal: n00.to_array(), uv: [0.0, 0.0], color, mat_params: mp, extra: ex };
            let v10 = GpuVertex { position: p10.to_array(), normal: n10.to_array(), uv: [0.0, 1.0], color, mat_params: mp, extra: ex };
            let v11 = GpuVertex { position: p11.to_array(), normal: n11.to_array(), uv: [1.0, 1.0], color, mat_params: mp, extra: ex };
            let v01 = GpuVertex { position: p01.to_array(), normal: n01.to_array(), uv: [1.0, 0.0], color, mat_params: mp, extra: ex };
            if ir > 0 {
                batch.push_tri(v00, v10, v11);
            }
            if ir + 1 < rings {
                batch.push_tri(v00, v11, v01);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_box_mesh(
    batch: &mut MeshBatch,
    center: Vec3,
    half_extents: Vec3,
    yaw_rad: f32,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_id: f32,
) {
    let (sy, cy) = yaw_rad.sin_cos();
    let rot = |v: Vec3| -> Vec3 { Vec3::new(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy) };
    let hx = half_extents.x;
    let hy = half_extents.y;
    let hz = half_extents.z;
    let faces: [([Vec3; 4], Vec3); 6] = [
        ([Vec3::new(-hx, -hy, hz), Vec3::new(hx, -hy, hz), Vec3::new(hx, hy, hz), Vec3::new(-hx, hy, hz)], Vec3::Z),
        ([Vec3::new(hx, -hy, -hz), Vec3::new(-hx, -hy, -hz), Vec3::new(-hx, hy, -hz), Vec3::new(hx, hy, -hz)], Vec3::NEG_Z),
        ([Vec3::new(hx, -hy, hz), Vec3::new(hx, -hy, -hz), Vec3::new(hx, hy, -hz), Vec3::new(hx, hy, hz)], Vec3::X),
        ([Vec3::new(-hx, -hy, -hz), Vec3::new(-hx, -hy, hz), Vec3::new(-hx, hy, hz), Vec3::new(-hx, hy, -hz)], Vec3::NEG_X),
        ([Vec3::new(-hx, hy, hz), Vec3::new(hx, hy, hz), Vec3::new(hx, hy, -hz), Vec3::new(-hx, hy, -hz)], Vec3::Y),
        ([Vec3::new(-hx, -hy, -hz), Vec3::new(hx, -hy, -hz), Vec3::new(hx, -hy, hz), Vec3::new(-hx, -hy, hz)], Vec3::NEG_Y),
    ];
    let mp = [roughness, metallic, emissive, 0.0];
    let ex = [mat_id, 0.0, 1.0, 0.0];
    for (quad, n_local) in faces {
        let wn = rot(n_local).normalize();
        let v = |i: usize, uv: [f32; 2]| GpuVertex {
            position: (center + rot(quad[i])).to_array(),
            normal: wn.to_array(),
            uv,
            color,
            mat_params: mp,
            extra: ex,
        };
        let v0 = v(0, [0.0, 0.0]);
        let v1 = v(1, [1.0, 0.0]);
        let v2 = v(2, [1.0, 1.0]);
        let v3 = v(3, [0.0, 1.0]);
        batch.push_tri(v0, v1, v2);
        batch.push_tri(v0, v2, v3);
    }
}

/// Appends a sleek stylized 3D beam cylinder between world points `start` and `end` (Voltekka / blaster bolts).
pub fn append_beam_segment(
    batch: &mut MeshBatch,
    start: Vec3,
    end: Vec3,
    radius: f32,
    sides: usize,
    color: [f32; 4],
    emissive: f32,
) {
    let axis = end - start;
    let len = axis.length();
    if len < 1e-4 {
        return;
    }
    let dir = axis / len;
    let ref_up = if dir.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
    let right = dir.cross(ref_up).normalize();
    let up = right.cross(dir).normalize();
    let mp = [0.12, 0.0, emissive, 0.0];
    let ex = [MAT_ID_EMISSIVE_FX, 0.0, 1.0, 0.0];
    for i in 0..sides {
        let a0 = TAU * (i as f32 / sides as f32);
        let a1 = TAU * ((i + 1) as f32 / sides as f32);
        let n0 = (right * a0.cos() + up * a0.sin()).normalize();
        let n1 = (right * a1.cos() + up * a1.sin()).normalize();
        let p00 = start + n0 * radius;
        let p10 = start + n1 * radius;
        let p11 = end + n1 * radius;
        let p01 = end + n0 * radius;
        let v00 = GpuVertex { position: p00.to_array(), normal: n0.to_array(), uv: [0.0, 0.0], color, mat_params: mp, extra: ex };
        let v10 = GpuVertex { position: p10.to_array(), normal: n1.to_array(), uv: [1.0, 0.0], color, mat_params: mp, extra: ex };
        let v11 = GpuVertex { position: p11.to_array(), normal: n1.to_array(), uv: [1.0, 1.0], color, mat_params: mp, extra: ex };
        let v01 = GpuVertex { position: p01.to_array(), normal: n0.to_array(), uv: [0.0, 1.0], color, mat_params: mp, extra: ex };
        batch.push_tri(v00, v10, v11);
        batch.push_tri(v00, v11, v01);
    }
}

/// Stitches up to 8 equal-sized frames into a crisp 4×2 contact sheet image (half-scale tiles = 2560×720).
#[must_use]
pub fn stitch_contact_sheet_4x2(frames: &[ImageBuffer<Rgba<u8>, Vec<u8>>]) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
    if frames.is_empty() {
        return ImageBuffer::new(1280, 720);
    }
    let tile_w = (frames[0].width() / 2).max(1);
    let tile_h = (frames[0].height() / 2).max(1);
    let out_w = tile_w * 4;
    let out_h = tile_h * 2;
    let mut sheet = ImageBuffer::from_pixel(out_w, out_h, Rgba([10, 14, 24, 255]));
    for (idx, frame) in frames.iter().take(8).enumerate() {
        let col = (idx % 4) as u32;
        let row = (idx / 4) as u32;
        let ox = col * tile_w;
        let oy = row * tile_h;
        for ty in 0..tile_h {
            let sy = (ty * 2).min(frame.height() - 1);
            for tx in 0..tile_w {
                let sx = (tx * 2).min(frame.width() - 1);
                let px = *frame.get_pixel(sx, sy);
                sheet.put_pixel(ox + tx, oy + ty, px);
            }
        }
    }
    sheet
}

/// Measures non-blank pixel percentage and luminance diagnostics on a rendered RGBA8 frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameImageStats {
    pub non_blank_pct: f64,
    pub mean_luminance: f64,
    pub luminance_stddev: f64,
}

#[must_use]
pub fn measure_frame_stats(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> FrameImageStats {
    let total = (img.width() as usize) * (img.height() as usize);
    if total == 0 {
        return FrameImageStats {
            non_blank_pct: 0.0,
            mean_luminance: 0.0,
            luminance_stddev: 0.0,
        };
    }
    let mut non_blank = 0usize;
    let mut lum_sum = 0.0_f64;
    let mut lum_sq = 0.0_f64;
    for p in img.pixels() {
        let r = f64::from(p[0]) / 255.0;
        let g = f64::from(p[1]) / 255.0;
        let b = f64::from(p[2]) / 255.0;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lum_sum += lum;
        lum_sq += lum * lum;
        if p[0] > 4 || p[1] > 4 || p[2] > 4 {
            non_blank += 1;
        }
    }
    let n = total as f64;
    let mean = lum_sum / n;
    let std = (lum_sq / n - mean * mean).max(0.0).sqrt();
    FrameImageStats {
        non_blank_pct: (non_blank as f64 / n) * 100.0,
        mean_luminance: mean,
        luminance_stddev: std,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_water::{WaterBiomeKind, WaterGameplayState};

    #[test]
    fn water_uniforms_from_state_tracks_neptune_waves_and_cymatic_damping() {
        assert_eq!(std::mem::size_of::<SceneUniforms>() % 16, 0);
        let def = SceneUniforms::default();
        assert_eq!(def.water_params, [1.0, 1.0, 1.0, 0.0]);

        let mut water = WaterGameplayState::for_biome(WaterBiomeKind::WaldariaRiverRapids);
        let base = water_uniforms_from_state(&water, 1.5);
        assert!(base[0] > 0.2, "swell_amplitude must be positive: {base:?}");
        assert!(base[1] > 0.5, "choppiness must reflect rapids: {base:?}");
        assert!((base[2] - 1.0).abs() < 1e-5, "undamped cymatic_damping should be 1.0");
        assert!((base[3] - 1.5).abs() < 1e-3, "water_level_y should match baseline");

        // Activating Harmonic Cymatics visibly damps GPU wave energy uniform
        water.emit_cymatic_calming_pulse(Vec3::new(20.0, 1.5, -24.0), 1.2);
        let calmed = water_uniforms_from_state(&water, 1.5);
        assert!(
            calmed[2] < 0.35,
            "Harmonic Cymatics must reduce cymatic_damping uniform: before={:?}, after={:?}",
            base,
            calmed
        );
    }
}
