// SPDX-License-Identifier: GPL-3.0-only
//! Live GPU parity, Real-Video snow micro-relief & cinema post-processing pipeline for `#1053`
//! (Wave 4 + Moonshots M1+M4+M9+M12):
//! - **M4:** 3-octave procedural Voronoi snow-clump micro-height + exact analytical normal
//!   perturbation + directional micro-shadowing (`NdotL` grazing slope self-occlusion) +
//!   view-angle discrete HDR (`> 2.5`) ice-crystal micro-facet sun glints (mip-damped).
//! - **M9:** Cool cobalt-blue alpine sky fill (`B/R >= 1.25` in shadow vs neutral-warm sun
//!   `<= 1.05`) + upward warm snow-bounce GI onto lower spruce/fir boughs.
//! - **M12:** Closed-form Rayleigh/Mie aerial perspective (`exp(-dist / 140.0)`) shifting distant
//!   alpine spruce ridges toward horizon sky blue.
//! - **M1:** Live `PixSomaV2GpuRunner` (`Quarter`, snow-calibrated surprise ramp, `Rgba16Float` + 4-word
//!   `PixSomaV2SurfaceCompact` MRT) chained into live `CinemaCartridgeGpuRunner` (`12,432 B`
//!   `FPCINE01` `AlpineSnowDaylight` + optical `GaussianGlareProfile`) when `--cinema` or
//!   `--pixsoma` is passed (`--flat-aces` reproduces the Wave 4 flat ACES CG baseline).
//!
//! Run:
//! ```sh
//! cargo run --release --locked -p foreplay-showcase --example carve_live -- /tmp/carve_rv.png [--cinema|--pixsoma|--flat-aces] [ref.png]
//! ```

use std::path::Path;
use std::time::Instant;

use bevy_math::{Mat4, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::omm_impostor::ImpostorOutlineLut;
use foreplay_flora::grow::{grow, TreeModel};
use foreplay_flora::species::{self, Species};
use foreplay_flora::splat::{oct_decode_cpu, ImpostorOutlineLutTreeExt};
use foreplay_powder::slope::Slope;
use foreplay_render::cine_postprocess::{
    CineCameraLens, CinemaCartridgeGpuRunner, CinemaStockCartridge, FilmPostConfig,
    GaussianGlareProfile, CINEMA_CARTRIDGE_BYTES,
};
use foreplay_render::rays_house::denoiser::{
    PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
};
use foreplay_snow::cover::Land;

const REF_W: u32 = 1280;
const REF_H: u32 = 720;
const LIVE_W: u32 = 1920;
const LIVE_H: u32 = 1080;
const SHADOW_SIZE: u32 = 1024;
const MOTION_FRAMES: usize = 24;
const WARMUP_FRAMES: usize = 6;
const SSS_DIM: usize = 64;
const SNOW_TILE_DIM: usize = 512;
const COMB_PERIOD_M: f32 = 0.0254;
const SNOW_TILE_SPAN_M: f32 = 79.0 * COMB_PERIOD_M;
const PACKED_RHO: f32 = 560.0;
const PACKED_GRAIN_M: f32 = 0.0002;
const TREE_HIGH_M: f32 = 30.0;
const EXPOSURE: f32 = 0.42;

const IMP_AZIMUTHS: usize = 16;
const IMP_CELL: usize = 256;
const IMP_ATLAS_W: usize = IMP_AZIMUTHS * IMP_CELL; // 2048
const IMP_ATLAS_H: usize = IMP_CELL * 2; // row 0 = SPRUCE, row 1 = FIR (256)

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CarveUniforms {
    view_proj: [[f32; 4]; 4],
    sun_vp: [[f32; 4]; 4],
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    sun_dir: [f32; 4],
    sun_rad: [f32; 4],
    sky_horizon: [f32; 4],
    sky_zenith: [f32; 4],
    /// `[width, height, fall_tan, fov_half_tan]`
    params: [f32; 4],
    /// `[shadow_size, tile_span_m, comb_period_m, exposure]`
    scene: [f32; 4],
    /// `[motion_px_x, motion_px_y, real_video_enable (1.0=M4+M9+M12, 0.0=flat Wave-4), time_s]`
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TreeInstance {
    /// `[x, base_y, z, height_m]`
    pos_h: [f32; 4],
    /// `[half_width_m, yaw_rad, species_row (0 or 1), tint]`
    style: [f32; 4],
}

/// Optional compact G-buffer mirroring `foreplay-render::rays_house::denoiser::PixSomaV2SurfaceCompact`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PixSomaSurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
}

const SURFACE_FLAG_SSS_SNOW: u32 = 512;

fn build_snow_wgsl() -> String {
    let mut s = String::with_capacity(24_000);
    s.push_str(matsynth::solid::TOOLS_WGSL);
    s.push('\n');
    s.push_str(matsynth::snow::SNOW_WGSL);
    s.push_str(r#"
struct CarveUniforms {
    view_proj: mat4x4<f32>,
    sun_vp: mat4x4<f32>,
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rad: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    params: vec4<f32>,
    scene: vec4<f32>,
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var sss_tex: texture_2d<f32>;
@group(0) @binding(2) var tile_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var shadow_tex: texture_depth_2d;
@group(0) @binding(5) var shadow_samp: sampler_comparison;

struct SnowVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct SnowOut {
    @location(0) hdr: vec4<f32>,
    @location(1) surf: vec4<u32>,
    @builtin(frag_depth) depth: f32,
};

// Exact `PixSomaV2SurfaceCompact` (16 B/px) packers mirroring `gaussian_causal_splats.rs:274` & `packed_surface.rs:77`.
fn pack_oct_snorm16x2(n_in: vec3<f32>) -> u32 {
    let n = normalize(n_in);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var ox = n.x * inv_l1;
    var oy = n.y * inv_l1;
    if n.z < 0.0 {
        let tx = ox;
        ox = (1.0 - abs(oy)) * select(-1.0, 1.0, tx >= 0.0);
        oy = (1.0 - abs(tx)) * select(-1.0, 1.0, oy >= 0.0);
    }
    return pack2x16snorm(vec2<f32>(clamp(ox, -1.0, 1.0), clamp(oy, -1.0, 1.0)));
}

fn pack_rgb9e5(c_in: vec3<f32>) -> u32 {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(c.r, max(c.g, c.b));
    if max_c <= 0.0 {
        return 0u;
    }
    var exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    var denom = exp2(f32(exp_shared - 24));
    let max_m = i32(floor(max_c / denom + 0.5));
    if max_m == 512 {
        exp_shared = min(exp_shared + 1, 31);
        denom *= 2.0;
    }
    let r = u32(clamp(i32(floor(c.r / denom + 0.5)), 0, 511));
    let g = u32(clamp(i32(floor(c.g / denom + 0.5)), 0, 511));
    let b = u32(clamp(i32(floor(c.b / denom + 0.5)), 0, 511));
    return r | (g << 9u) | (b << 18u) | (u32(exp_shared) << 27u);
}

fn pack_surf_compact(n: vec3<f32>, alb: vec3<f32>, depth_m: f32, flags12: u32, rough: f32) -> vec4<u32> {
    let d16 = pack2x16float(vec2<f32>(clamp(depth_m, -65504.0, 65504.0), 0.0)) & 0xffffu;
    let r4 = u32(round(clamp(rough, 0.0, 1.0) * 15.0)) & 0xfu;
    let m16 = pack2x16float(u.extra.xy);
    return vec4<u32>(pack_oct_snorm16x2(n), pack_rgb9e5(alb), m16, d16 | ((flags12 & 0xfffu) << 16u) | (r4 << 28u));
}

@vertex
fn vs_snow(@builtin(vertex_index) vi: u32) -> SnowVary {
    let pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pts[vi];
    var o: SnowVary;
    o.clip = vec4<f32>(p, 1.0, 1.0);
    o.ndc = p;
    return o;
}

fn pcg_hash2(p: vec2<i32>) -> f32 {
    var v = (u32(p.x) * 0x27d4eb2du) ^ (u32(p.y) * 0x165667b1u);
    v = (v ^ (v >> 15u)) * 0x85ebca6bu;
    v = (v ^ (v >> 13u)) * 0xc2b2ae35u;
    return f32((v ^ (v >> 16u)) & 0x00ffffffu) / 16777216.0;
}

fn pcg_hash2_vec2(p: vec2<i32>) -> vec2<f32> {
    var v1 = (u32(p.x) * 0x27d4eb2du) ^ (u32(p.y) * 0x165667b1u);
    v1 = (v1 ^ (v1 >> 15u)) * 0x85ebca6bu;
    v1 = (v1 ^ (v1 >> 13u)) * 0xc2b2ae35u;
    var v2 = (u32(p.x) * 0x9e3779b9u) ^ (u32(p.y) * 0x85ebca6bu) ^ 0x51a73c2bu;
    v2 = (v2 ^ (v2 >> 15u)) * 0xc2b2ae35u;
    v2 = (v2 ^ (v2 >> 13u)) * 0x27d4eb2du;
    return vec2<f32>(
        f32((v1 ^ (v1 >> 16u)) & 0x00ffffffu) * (1.0 / 16777216.0),
        f32((v2 ^ (v2 >> 16u)) & 0x00ffffffu) * (1.0 / 16777216.0),
    );
}

// M4: Pure-FMA C2 compact-support Voronoi snow-clump height + exact analytical gradient (zero exp()).
fn voronoi_clump_grad(uv: vec2<f32>) -> vec3<f32> {
    let cell = vec2<i32>(floor(uv));
    let f = fract(uv);
    var h = 0.0;
    var dh_du = 0.0;
    var dh_dv = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nb = cell + vec2<i32>(dx, dz);
            let rnd = pcg_hash2_vec2(nb);
            let ctr = vec2<f32>(f32(dx), f32(dz)) + vec2<f32>(0.16, 0.16) + rnd * 0.68;
            let d = f - ctr;
            let r2 = dot(d, d);
            let u_r = max(1.0 - r2 * 1.15, 0.0);
            if u_r > 0.0 {
                let w = 0.45 + 0.55 * pcg_hash2(nb + vec2<i32>(37, 91));
                let u2 = u_r * u_r;
                h += w * u2 * u_r;
                let dg = -6.9 * w * u2;
                dh_du += dg * d.x;
                dh_dv += dg * d.y;
            }
        }
    }
    return vec3<f32>(h - 0.46, dh_du, dh_dv);
}

// M4: View-angle discrete micro-facet ice-crystal glints (true HDR > 2.5, smoothly mip-damped).
fn ice_crystal_glint(p: vec3<f32>, n: vec3<f32>, h_vec: vec3<f32>, px_eff: f32, dist: f32) -> vec3<f32> {
    let damp = smoothstep(0.011, 0.0018, px_eff) * exp(-dist * 0.060);
    if damp <= 0.002 {
        return vec3<f32>(0.0);
    }
    let c1 = vec2<i32>(floor(p.xz * 115.0));
    let c2 = vec2<i32>(floor(p.xz * 235.0 + vec2<f32>(17.3, -29.1)));
    let r1 = pcg_hash2_vec2(c1) * 2.0 - vec2<f32>(1.0);
    let r2 = pcg_hash2_vec2(c2) * 2.0 - vec2<f32>(1.0);
    let f1 = normalize(n + vec3<f32>(r1.x * 0.42, 0.0, r1.y * 0.42));
    let f2 = normalize(n + vec3<f32>(r2.x * 0.50, 0.0, r2.y * 0.50));
    let a1 = max(dot(f1, h_vec), 0.0);
    let a2 = max(dot(f2, h_vec), 0.0);
    let s1 = pow(a1, 720.0) * step(0.55, pcg_hash2(c1 + vec2<i32>(13, 7)));
    let s2 = pow(a2, 920.0) * step(0.60, pcg_hash2(c2 + vec2<i32>(29, 53)));
    let disp = pcg_hash2(c1 + vec2<i32>(71, 19));
    let tint = mix(vec3<f32>(0.85, 0.96, 1.18), vec3<f32>(1.18, 1.04, 0.86), disp);
    let peak = min((s1 * 8.5 + s2 * 12.0) * damp, 12.0);
    return tint * peak;
}

// M12: Subtle closed-form Rayleigh/Mie aerial perspective (350 m scale) keeping foreground &
// midground spruce/fir crisp while shifting only the farthest alpine ridges toward clean sky blue.
fn apply_aerial_perspective(lit: vec3<f32>, dist: f32, view_dir: vec3<f32>) -> vec3<f32> {
    let eff_d = max(dist - 40.0, 0.0);
    let tau_ray = eff_d / 350.0;
    let tr_ray = exp(-tau_ray * vec3<f32>(0.55, 0.78, 1.05));
    let tr_mie = exp(-eff_d / 520.0);
    let tr = tr_ray * (0.85 + 0.15 * tr_mie);

    let sun_cos = max(dot(view_dir, u.sun_dir.xyz), 0.0);
    let g = 0.72;
    let mie_phase = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * sun_cos, 0.05), 1.5);
    let mie_glow = vec3<f32>(1.15, 1.12, 1.02) * (0.016 * min(mie_phase, 3.5) * (1.0 - tr_mie));

    let elev = clamp(view_dir.y * 2.2 + 0.12, 0.0, 1.0);
    // Clean alpine cerulean sky blue (B > G > R, zero purple/magenta).
    let ray_sky = mix(
        vec3<f32>(0.54, 0.84, 1.32),
        vec3<f32>(0.22, 0.56, 1.18),
        elev * 0.55,
    );
    return lit * tr + ray_sky * (vec3<f32>(1.0) - tr) + mie_glow;
}

fn fast_noise2(p: vec2<f32>) -> f32 {
    let ip = vec2<i32>(floor(p));
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = pcg_hash2(ip);
    let b = pcg_hash2(ip + vec2<i32>(1, 0));
    let c = pcg_hash2(ip + vec2<i32>(0, 1));
    let d = pcg_hash2(ip + vec2<i32>(1, 1));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn run_edge(z: f32) -> f32 {
    return 15.0 + 2.2 * sin(z * 0.045) + 0.9 * sin(z * 0.13 + 1.0);
}

fn nyquist_keep(feature: f32, px: f32) -> f32 {
    return smoothstep(1.8, 5.2, feature / max(px, 1e-6));
}

fn sample_shadow_pcf(world_p: vec3<f32>) -> f32 {
    let sc = u.sun_vp * vec4<f32>(world_p, 1.0);
    if sc.w <= 0.0 {
        return 1.0;
    }
    let ndc = sc.xyz / sc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }
    // Smooth edge fade + 4-tap PCF preventing hard shadow cutoff at ortho frustum borders.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let fade = smoothstep(0.004, 0.08, edge);
    let texel = 1.0 / max(u.scene.x, 1.0);
    let ref_z = ndc.z - 0.0006;
    let o0 = vec2<f32>(-0.37, -0.89) * texel * 1.9;
    let o1 = vec2<f32>(0.89, -0.37) * texel * 1.9;
    let o2 = vec2<f32>(0.37, 0.89) * texel * 1.9;
    let o3 = vec2<f32>(-0.89, 0.37) * texel * 1.9;
    let s0 = textureSampleCompareLevel(shadow_tex, shadow_samp, uv + o0, ref_z);
    let s1 = textureSampleCompareLevel(shadow_tex, shadow_samp, uv + o1, ref_z);
    let s2 = textureSampleCompareLevel(shadow_tex, shadow_samp, uv + o2, ref_z);
    let s3 = textureSampleCompareLevel(shadow_tex, shadow_samp, uv + o3, ref_z);
    return mix(1.0, 0.25 * (s0 + s1 + s2 + s3), fade);
}

fn alpine_ridge_height(az: f32) -> f32 {
    let r1 = sin(az * 3.0 + 0.6) * 0.065;
    let r2 = sin(az * 7.0 - 1.1) * 0.032;
    let r3 = sin(az * 15.0 + 2.3) * 0.012;
    return 0.035 + max(0.0, r1 + r2 + r3 + 0.055);
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    let t = max(clamp(d.y, 0.0, 1.0), 1e-6);
    let rv_mode = u.extra.z;
    let hor = mix(u.sky_horizon.rgb * 1.42, vec3<f32>(0.58, 0.86, 1.56), rv_mode);
    let zen = mix(u.sky_zenith.rgb * 1.75, vec3<f32>(0.10, 0.34, 1.24), rv_mode);
    let grad = mix(hor, zen, sqrt(t));
    let sun_dot = max(dot(d, u.sun_dir.xyz), 0.0);
    let s2 = sun_dot * sun_dot;
    let s8 = s2 * s2 * s2 * s2;
    let s64 = s8 * s8 * s8 * s8;
    let s128 = s64 * s64;
    let halo = s128 * 1.4 + pow(max(sun_dot, 1e-6), 1024.0) * 8.0;
    let sky = grad + u.sun_rad.rgb * halo * 0.14;

    let az = atan2(d.x, d.z);
    let ridge_y = alpine_ridge_height(az);
    let ridge_mask = smoothstep(ridge_y + 0.0028, ridge_y - 0.0028, d.y);
    if ridge_mask > 0.0 {
        let h_norm = clamp((d.y - (ridge_y - 0.065)) / 0.065, 0.0, 1.0);
        let ridge_tex = fast_noise2(vec2<f32>(az * 42.0, h_norm * 14.0));
        let rock_col = vec3<f32>(0.18, 0.28, 0.46) * (0.78 + 0.44 * ridge_tex);
        let snow_cap = vec3<f32>(0.98, 1.08, 1.24);
        let sun_rim = (s2 * sun_dot * s2 * sun_dot) * 0.45 * smoothstep(0.55, 1.0, h_norm);
        let ridge_col = mix(rock_col, snow_cap, smoothstep(0.30, 0.72, h_norm + (ridge_tex - 0.5) * 0.18))
            + u.sun_rad.rgb * sun_rim * 0.16;
        let hazy = mix(ridge_col, hor * 0.96, 0.42);
        return mix(sky, hazy, ridge_mask);
    }
    return sky;
}

@fragment
fn fs_snow(in: SnowVary) -> SnowOut {
    let aspect = u.params.x / max(u.params.y, 1.0);
    let uv_x = in.ndc.x * aspect * u.params.w;
    let uv_y = in.ndc.y * u.params.w;
    let ray_dir = normalize(u.fwd.xyz + u.right.xyz * uv_x + u.up.xyz * uv_y);

    let slope_n = normalize(vec3<f32>(0.0, 1.0, u.params.z));
    let denom = dot(ray_dir, slope_n);
    var out: SnowOut;

    if denom >= -1e-4 {
        out.hdr = vec4<f32>(sky_color(ray_dir), 1.0);
        out.surf = pack_surf_compact(-ray_dir, vec3<f32>(0.0), -1.0, 0u, 1.0);
        out.depth = 1.0;
        return out;
    }

    let t_plane = -dot(u.eye.xyz, slope_n) / denom;
    if t_plane <= 0.0 || t_plane >= 600.0 {
        out.hdr = vec4<f32>(sky_color(ray_dir), 1.0);
        out.surf = pack_surf_compact(-ray_dir, vec3<f32>(0.0), -1.0, 0u, 1.0);
        out.depth = 1.0;
        return out;
    }

    let p0 = u.eye.xyz + ray_dir * t_plane;
    let span = u.scene.y;
    let comb_period = u.scene.z;
    let graz = max(abs(denom), 0.14);
    let px = (t_plane * 2.0 * u.params.w) / max(u.params.y, 1.0);
    let px_eff = px / graz;

    let off = abs(p0.x) - run_edge(p0.z);
    let on_run = 1.0 - smoothstep(-1.6, 0.0, off);
    let k_comb = nyquist_keep(comb_period, px_eff);
    let k_tile = nyquist_keep(0.011, px_eff);

    // 1 hardware bilinear mip-ready fetch replaces 20 software loads + FD taps!
    let tile_uv = vec2<f32>(p0.x / span, p0.z / span);
    let tile_s = textureSampleLevel(tile_tex, lin_samp, tile_uv, clamp(log2(max(px_eff * 256.0 / span, 1.0)), 0.0, 6.0));
    let tile_h = (tile_s.x - 0.5) * 0.04 * k_tile;
    var dh_dx = (tile_s.y - 0.5) * 0.90 * k_tile;
    var dh_dz = (tile_s.z - 0.5) * 0.90 * k_tile;

    // Closed-form analytical 1-inch (0.0254 m) groomer comb height + derivative (zero FD!).
    let rv_mode = u.extra.z;
    var comb_h = 0.0;
    if k_comb > 0.002 {
        let wobble = 0.0014 * (fast_noise2(vec2<f32>(p0.x * 20.0, p0.z * 4.5 + 2.0)) - 0.5);
        let phase = (6.2831853 * (p0.x + wobble)) / comb_period;
        let rib_base = max(0.5 + 0.5 * cos(phase), 1e-4);
        let whole = smoothstep(-0.75, -0.25, (fast_noise2(vec2<f32>(p0.x * 11.1, p0.z * 16.7)) - 0.5) * 2.0);
        let amp = k_comb * whole * 0.0046;
        comb_h = amp * pow(rib_base, 0.7);
        // Exact analytical d/dx [amp * (0.5 + 0.5 cos(phase))^0.7]
        let dc_dx = amp * 0.7 * pow(rib_base, -0.3) * (-0.5 * (6.2831853 / comb_period) * sin(phase));
        dh_dx += clamp(dc_dx, -0.52, 0.52);
    }

    // M4: 3-octave Voronoi granular snow-clump micro-height + analytical normal perturbation.
    var clump_h = 0.0;
    var clump_dh_x = 0.0;
    var clump_dh_z = 0.0;
    let k_oct1 = nyquist_keep(0.18, px_eff);
    let k_oct2 = nyquist_keep(0.045, px_eff);
    let k_oct3 = nyquist_keep(0.013, px_eff);
    let powder_boost = mix(1.55, 1.0, on_run);
    if rv_mode > 0.5 {
        if k_oct1 > 0.005 {
            let f1 = 5.5;
            let a1 = 0.0075 * k_oct1 * powder_boost;
            let g1 = voronoi_clump_grad(p0.xz * f1);
            clump_h += g1.x * a1;
            clump_dh_x += g1.y * f1 * a1;
            clump_dh_z += g1.z * f1 * a1;
        }
        if k_oct2 > 0.005 {
            let f2 = 22.0;
            let a2 = 0.0036 * k_oct2 * powder_boost;
            let g2 = voronoi_clump_grad(p0.xz * f2 + vec2<f32>(11.7, -5.3));
            clump_h += g2.x * a2;
            clump_dh_x += g2.y * f2 * a2;
            clump_dh_z += g2.z * f2 * a2;
        }
        if k_oct3 > 0.005 {
            let f3 = 78.0;
            let a3 = 0.0018 * k_oct3 * powder_boost;
            let g3 = voronoi_clump_grad(p0.xz * f3 + vec2<f32>(-23.1, 19.4));
            clump_h += g3.x * a3;
            clump_dh_x += g3.y * f3 * a3;
            clump_dh_z += g3.z * f3 * a3;
        }
    }

    var drift_h = 0.0;
    if on_run < 0.999 {
        let fade = (1.0 - on_run) * (1.0 - smoothstep(140.0, 260.0, abs(p0.z)));
        drift_h = (fast_noise2(vec2<f32>(p0.x * 0.33, p0.z * 0.33)) - 0.5) * 0.24 * fade;
    }

    let h_total = (comb_h + tile_h) * on_run + clump_h + drift_h;
    let t = clamp(t_plane - (p0.y - (-u.params.z * p0.z + h_total)) * slope_n.y / denom, 0.01, 600.0);
    let p = u.eye.xyz + ray_dir * t;
    let final_dx = dh_dx * on_run + clamp(clump_dh_x, -0.38, 0.38);
    let final_dz = dh_dz * on_run + clamp(clump_dh_z, -0.38, 0.38);
    let n = normalize(vec3<f32>(-final_dx, 1.0, u.params.z - final_dz));
    let v = -ray_dir;
    let sun = u.sun_dir.xyz;
    let ndl = max(dot(n, sun), 0.0);
    let ndv = clamp(dot(n, v), 0.001, 0.999999);
    let h = normalize(sun + v);
    let ndh = max(dot(n, h), 0.0);

    let shadow = sample_shadow_pcf(p);

    // M4: Analytical directional micro-shadowing (grazing NdotL slope self-occlusion + smooth cavity
    // shading along corduroy ribs and Voronoi clumps — zero discrete step-ray contour rings!).
    var micro_shadow = 1.0;
    if rv_mode > 0.5 && (k_oct2 > 0.01 || k_comb > 0.01) {
        let graze_occ = smoothstep(0.06, 0.52, ndl);
        let rib_cavity = clamp(0.84 + 0.16 * (comb_h / 0.0046), 0.78, 1.02);
        let clump_cavity = clamp(0.92 + 0.14 * (clump_h / 0.010), 0.80, 1.04);
        let raw_ms = (0.64 + 0.36 * graze_occ) * rib_cavity * clump_cavity;
        micro_shadow = mix(1.0, clamp(raw_ms, 0.45, 1.0), max(k_oct2, k_comb * 0.85));
    }

    // Hardware bilinear Delta-Eddington SSS LUT lookup (half-texel clamp prevents Repeat wrap at ndl=0!).
    let sss_u = clamp(ndl, 0.5 / 64.0, 63.5 / 64.0);
    let sss_v = clamp(ndv, 0.5 / 64.0, 63.5 / 64.0);
    let sss_direct = textureSampleLevel(sss_tex, lin_samp, vec2<f32>(sss_u, sss_v), 0.0).rgb;
    let sss_shadow = textureSampleLevel(sss_tex, lin_samp, vec2<f32>(0.08, sss_v), 0.0).rgb;

    // Exact `matsynth::snow::SNOW_WGSL` crystal glint matching `common/photo.rs:984`.
    let glint_share = mix(0.12, 1.0, solid_ss(300.0, 70.0, 560.0));
    let spark = snow_glint(p, h, max(px, 0.0005), glint_share);
    let sparkle = min(0.5 * spark / 3.14159265, 5.0) * shadow * micro_shadow * exp(-t * 0.045);

    // LEADR/LEAN slope-variance roughness: unresolved distant corduroy + micro-clumps become piste sheen.
    let var_comb = (1.0 - k_comb) * 0.085 * on_run + (1.0 - k_oct2) * 0.035 * rv_mode;
    let rough = sqrt(0.34 * 0.34 + var_comb);
    let a = rough * rough;
    let a2 = a * a;
    let d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * d_den * d_den + 1e-5);
    let om = 1.0 - ndv;
    let om2 = om * om;
    let fres = 0.04 + 0.96 * (om2 * om2 * om);
    let spec = (min(d_ggx * fres * ndl * 0.32, 2.2) + sparkle * 0.55) * shadow * micro_shadow;

    let hemi = 0.5 + 0.5 * n.y;
    var final_hdr: vec3<f32>;
    if rv_mode > 0.5 {
        // M4: Discrete sunlit ice-crystal HDR > 2.5 sparkles (mip-damped, zero shimmer).
        let crystal_hdr = ice_crystal_glint(p, n, h, px_eff, t) * shadow * micro_shadow;
        // M9: Clean cobalt-blue alpine sky fill (B > G > R, zero purple) in shadow troughs
        // vs crisp bright sunlit alpine white ([1.00, 0.99, 0.97], B/R <= 1.05).
        let trough_ao = clamp(0.86 + 0.14 * ((comb_h / 0.0046) + clump_h * 65.0), 0.78, 1.05);
        let cobalt_sky = mix(
            vec3<f32>(0.16, 0.34, 0.84),
            vec3<f32>(0.22, 0.48, 1.20),
            clamp(hemi * 1.10, 0.0, 1.0),
        );
        let shadow_vis = shadow * micro_shadow;
        let warm_sun = vec3<f32>(4.15, 3.85, 3.45);
        let lit = warm_sun * sss_direct * (0.008 + 0.992 * shadow_vis) * 0.88
            + cobalt_sky * sss_shadow * 0.96 * trough_ao
            + warm_sun * spec * 0.24
            + crystal_hdr;
        // M12: Subtle Rayleigh/Mie aerial perspective (350 m scale).
        final_hdr = apply_aerial_perspective(lit, t, ray_dir);
    } else {
        let sky_fill = mix(u.sky_horizon.rgb * 1.12, u.sky_zenith.rgb * 0.95 + u.sky_horizon.rgb * 1.18, hemi);
        let lit = u.sun_rad.rgb * sss_direct * (0.04 + 0.96 * shadow) * 0.88
            + sky_fill * sss_shadow * 1.12
            + u.sun_rad.rgb * spec * 0.28;
        let fog = 1.0 - exp(-t / 420.0);
        final_hdr = mix(lit, u.sky_horizon.rgb * 1.42, fog);
    }

    let clip = u.view_proj * vec4<f32>(p, 1.0);
    let view_z = max(dot(p - u.eye.xyz, u.fwd.xyz), 0.0);
    out.hdr = vec4<f32>(max(final_hdr, vec3<f32>(0.0)), 1.0);
    // Exact `SURFACE_FLAG_SSS_SNOW = 512u` for PixSoma-Cine v2 (`rays_house/denoiser.rs:3688`).
    out.surf = pack_surf_compact(n, vec3<f32>(0.91, 0.95, 0.99), view_z, 512u, rough);
    out.depth = clamp(clip.z / max(clip.w, 1e-5), 0.0, 0.999999);
    return out;
}
"#);
    s
}

const TREE_WGSL: &str = r#"
struct CarveUniforms {
    view_proj: mat4x4<f32>,
    sun_vp: mat4x4<f32>,
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rad: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    params: vec4<f32>,
    scene: vec4<f32>,
    extra: vec4<f32>,
};

struct TreeInstance {
    @location(0) pos_h: vec4<f32>,
    @location(1) style: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var imp_alb: texture_2d<f32>;
@group(0) @binding(2) var imp_nrm: texture_2d<f32>;
@group(0) @binding(3) var imp_samp: sampler;
@group(0) @binding(4) var shadow_tex: texture_depth_2d;
@group(0) @binding(5) var shadow_samp: sampler_comparison;
// Tight 8-strip horizontal bounds per (species row 0..2, azimuth 0..16): vec4(x0, x1, y0, y1) in [-1..1, 0..1].
@group(0) @binding(6) var<storage, read> strip_lut: array<vec4<f32>>;

struct TreeVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_p: vec3<f32>,
    @location(2) @interpolate(flat) row_yaw: vec2<f32>,
    @location(3) @interpolate(flat) tint: f32,
    @location(4) local_h: f32,
};

struct TreeOut {
    @location(0) hdr: vec4<f32>,
    @location(1) surf: vec4<u32>,
};

fn pack_oct_snorm16x2_t(n_in: vec3<f32>) -> u32 {
    let n = normalize(n_in);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var ox = n.x * inv_l1;
    var oy = n.y * inv_l1;
    if n.z < 0.0 {
        let tx = ox;
        ox = (1.0 - abs(oy)) * select(-1.0, 1.0, tx >= 0.0);
        oy = (1.0 - abs(tx)) * select(-1.0, 1.0, oy >= 0.0);
    }
    return pack2x16snorm(vec2<f32>(clamp(ox, -1.0, 1.0), clamp(oy, -1.0, 1.0)));
}

fn pack_rgb9e5_t(c_in: vec3<f32>) -> u32 {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(c.r, max(c.g, c.b));
    if max_c <= 0.0 {
        return 0u;
    }
    var exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    var denom = exp2(f32(exp_shared - 24));
    let max_m = i32(floor(max_c / denom + 0.5));
    if max_m == 512 {
        exp_shared = min(exp_shared + 1, 31);
        denom *= 2.0;
    }
    let r = u32(clamp(i32(floor(c.r / denom + 0.5)), 0, 511));
    let g = u32(clamp(i32(floor(c.g / denom + 0.5)), 0, 511));
    let b = u32(clamp(i32(floor(c.b / denom + 0.5)), 0, 511));
    return r | (g << 9u) | (b << 18u) | (u32(exp_shared) << 27u);
}

fn build_tree_quad(vi: u32, inst: TreeInstance, look_dir_xz: vec2<f32>, use_sun: bool) -> TreeVary {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let strip_idx = vi / 6u;
    let c01 = corners[vi % 6u];
    let base = inst.pos_h.xyz;
    let h = inst.pos_h.w;
    let hw = inst.style.x;
    let yaw = inst.style.y;
    let row = inst.style.z;

    let fwd_xz = normalize(look_dir_xz);
    let right_xz = vec3<f32>(fwd_xz.y, 0.0, -fwd_xz.x);

    // Nearest azimuth bin + half-texel inset preventing slice/species bleed under linear filtering.
    let view_ang = atan2(fwd_xz.x, fwd_xz.y) - yaw;
    let norm_az = fract(view_ang / 6.2831853 + 1.0);
    let slice = (floor(norm_az * 16.0 + 0.5)) % 16.0;
    let lut_idx = (u32(row) * 16u + u32(slice)) * 8u + strip_idx;
    let b = strip_lut[lut_idx]; // vec4(x0, x1, y0, y1) in x:[-1,1], y:[0,1]
    let cx = mix(b.x, b.y, c01.x);
    let cy = mix(b.z, b.w, c01.y);
    let world_p = base + right_xz * (cx * hw) + vec3<f32>(0.0, cy * h, 0.0);

    let half_u = 0.5 / 4096.0;
    let half_v = 0.5 / 512.0;
    let u_cell = (slice + clamp(cx * 0.5 + 0.5, 0.0, 1.0)) / 16.0;
    let u_min = slice / 16.0 + half_u;
    let u_max = (slice + 1.0) / 16.0 - half_u;
    let v_cell = (row + clamp(1.0 - cy, 0.0, 1.0)) * 0.5;
    let v_min = row * 0.5 + half_v;
    let v_max = (row + 1.0) * 0.5 - half_v;

    var o: TreeVary;
    if use_sun {
        o.clip = u.sun_vp * vec4<f32>(world_p, 1.0);
    } else {
        o.clip = u.view_proj * vec4<f32>(world_p, 1.0);
    }
    o.uv = vec2<f32>(clamp(u_cell, u_min, u_max), clamp(v_cell, v_min, v_max));
    o.world_p = world_p;
    o.row_yaw = vec2<f32>(row, yaw);
    o.tint = inst.style.w;
    o.local_h = clamp(cy, 0.0, 1.0);
    return o;
}

@vertex
fn vs_tree_shadow(@builtin(vertex_index) vi: u32, inst: TreeInstance) -> TreeVary {
    // `u.sun_dir` points from tree toward sun (matches `to_cam` convention).
    return build_tree_quad(vi, inst, u.sun_dir.xz, true);
}

@fragment
fn fs_tree_shadow(in: TreeVary) {
    let a = textureSampleLevel(imp_alb, imp_samp, in.uv, 0.0).a;
    if a < 0.42 {
        discard;
    }
}

@vertex
fn vs_tree(@builtin(vertex_index) vi: u32, inst: TreeInstance) -> TreeVary {
    let to_cam = u.eye.xz - inst.pos_h.xz;
    let len = max(length(to_cam), 1e-4);
    return build_tree_quad(vi, inst, to_cam / len, false);
}

@fragment
fn fs_tree(in: TreeVary) -> TreeOut {
    let alb_s = textureSampleLevel(imp_alb, imp_samp, in.uv, 0.0);
    if alb_s.a < 0.36 {
        discard;
    }
    let nrm_s = textureSampleLevel(imp_nrm, imp_samp, in.uv, 0.0);
    // Rotate local baked world normal by per-instance yaw for varied forest shading.
    let n_local = normalize(nrm_s.xyz * 2.0 - vec3<f32>(1.0));
    let cy = cos(in.row_yaw.y);
    let sy = sin(in.row_yaw.y);
    let n = normalize(vec3<f32>(n_local.x * cy + n_local.z * sy, n_local.y, -n_local.x * sy + n_local.z * cy));
    let snow_mask = nrm_s.a;

    let sun = u.sun_dir.xyz;
    let v = normalize(u.eye.xyz - in.world_p);
    let ndl = max(dot(n, sun), 0.0);
    // Dual-lobe needle translucency when backlit through spruce boughs.
    let backlit = pow(max(dot(-v, sun), 0.0), 3.0) * (1.0 - snow_mask) * 0.42;

    let sc = u.sun_vp * vec4<f32>(in.world_p, 1.0);
    var sh = 1.0;
    if sc.w > 0.0 {
        let ndc = sc.xyz / sc.w;
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && ndc.z > 0.0 && ndc.z < 1.0 {
            sh = textureSampleCompareLevel(shadow_tex, shadow_samp, suv, ndc.z - 0.0011);
        }
    }

    let base_col = alb_s.rgb * (0.86 + 0.28 * in.tint);
    let snow_col = vec3<f32>(0.92, 0.95, 1.00);
    let rv_mode = u.extra.z;
    let albedo = mix(
        mix(base_col, base_col * vec3<f32>(0.32, 0.68, 0.38), rv_mode),
        snow_col,
        snow_mask * mix(0.72, 0.78, rv_mode),
    );
    let hemi = 0.5 + 0.5 * n.y;
    let dist = distance(in.world_p, u.eye.xyz);
    let view_z = max(dot(in.world_p - u.eye.xyz, u.fwd.xyz), 0.0);
    var out: TreeOut;

    if rv_mode > 0.5 {
        // M9: Clean cobalt alpine sky fill on shadowed tree facets + warm upward snow-bounce GI on lower boughs.
        let cobalt_sky = mix(
            vec3<f32>(0.08, 0.22, 0.50),
            vec3<f32>(0.16, 0.42, 0.92),
            hemi,
        );
        let under_fac = clamp(-n.y * 0.72 + 0.36, 0.0, 1.0) * exp(-in.local_h * 2.0);
        let snow_bounce = vec3<f32>(1.10, 1.08, 1.02) * (0.28 + 0.55 * sh) * under_fac * 0.50;
        let warm_sun = vec3<f32>(3.65, 3.55, 3.30);
        let direct = warm_sun * (ndl * 0.80 * (0.10 + 0.90 * sh) + backlit * 0.80);
        let lit = albedo * (direct + cobalt_sky * 0.68 + snow_bounce);

        // M12: Subtle Rayleigh/Mie aerial perspective (350 m scale) keeping foreground/midground spruce crisp.
        let view_dir = normalize(in.world_p - u.eye.xyz);
        let eff_d = max(dist - 40.0, 0.0);
        let tau_ray = eff_d / 350.0;
        let tr_ray = exp(-tau_ray * vec3<f32>(0.55, 0.78, 1.05));
        let tr_mie = exp(-eff_d / 520.0);
        let tr = tr_ray * (0.85 + 0.15 * tr_mie);
        let sun_cos = max(dot(view_dir, u.sun_dir.xyz), 0.0);
        let g = 0.72;
        let mie_phase = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * sun_cos, 0.05), 1.5);
        let mie_glow = vec3<f32>(1.15, 1.12, 1.02) * (0.016 * min(mie_phase, 3.5) * (1.0 - tr_mie));
        let elev = clamp(view_dir.y * 2.2 + 0.12, 0.0, 1.0);
        let ray_sky = mix(
            vec3<f32>(0.54, 0.84, 1.32),
            vec3<f32>(0.22, 0.56, 1.18),
            elev * 0.55,
        );
        out.hdr = vec4<f32>(lit * tr + ray_sky * (vec3<f32>(1.0) - tr) + mie_glow, 1.0);
    } else {
        let sky_fill = mix(u.sky_horizon.rgb * 0.42, u.sky_zenith.rgb * 0.52 + u.sky_horizon.rgb * 0.68, hemi);
        let direct = u.sun_rad.rgb * (ndl * 0.62 * (0.30 + 0.70 * sh) + backlit);
        let lit = albedo * (direct + sky_fill * 0.76);
        let fog = 1.0 - exp(-dist / 420.0);
        out.hdr = vec4<f32>(mix(lit, u.sky_horizon.rgb * 1.42, fog), 1.0);
    }
    let d16 = pack2x16float(vec2<f32>(clamp(view_z, 0.0, 65504.0), 0.0)) & 0xffffu;
    let rough = mix(0.45, 0.34, snow_mask);
    let r4 = u32(round(rough * 15.0)) & 0xfu;
    let flags12 = select(0u, 512u, snow_mask > 0.55);
    out.surf = vec4<u32>(pack_oct_snorm16x2_t(n), pack_rgb9e5_t(albedo), pack2x16float(u.extra.xy), d16 | (flags12 << 16u) | (r4 << 28u));
    return out;
}
"#;

const TONEMAP_WGSL: &str = r#"
struct CarveUniforms {
    view_proj: mat4x4<f32>,
    sun_vp: mat4x4<f32>,
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rad: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    params: vec4<f32>,
    scene: vec4<f32>,
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;

@vertex
fn vs_tm(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pts[vi], 0.0, 1.0);
}

// ACES Filmic matching `common/photo.rs:1253` & `EXPOSURE = 0.42` (`ski_stills.rs:2439`).
// Hardware `Rgba8UnormSrgb` output eliminates 6.2M software `pow(1/2.2)` calls!
@fragment
fn fs_tm(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(pos.xy);
    let e = textureLoad(hdr_tex, coord, 0).rgb * u.scene.w;
    let mapped = (e * (2.51 * e + 0.03)) / (e * (2.43 * e + 0.59) + 0.14);
    return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

/// Precompute 64x64 Delta-Eddington snow SSS LUT derived directly from
/// `matsynth::snow::{SWALLOWS, ICE}` (`rho = 560 kg/m^3`, `grain = 0.0002 m` from `At::groomed()`).
fn bake_snow_sss_lut() -> (Vec<u16>, [f64; 3]) {
    let full = (PACKED_RHO / matsynth::snow::ICE).clamp(0.01, 1.0) as f64;
    let sigma_s = 1.5 * full / (PACKED_GRAIN_M as f64);
    let mut omega = [0.0_f64; 3];
    for ch in 0..3 {
        let sigma_a = (matsynth::snow::SWALLOWS[ch] as f64) * full * 1.6;
        omega[ch] = sigma_s / (sigma_s + sigma_a);
    }

    let g = 0.86_f64;
    let mut lut = Vec::with_capacity(SSS_DIM * SSS_DIM * 4);
    for iv in 0..SSS_DIM {
        let mu_v = (iv as f64) / ((SSS_DIM - 1) as f64);
        for is in 0..SSS_DIM {
            let mu_s = (is as f64) / ((SSS_DIM - 1) as f64);
            for ch in 0..3 {
                let w = omega[ch];
                let g2 = g * g;
                let w_star = ((1.0 - g2) * w) / (1.0 - g2 * w);
                let g_star = g / (1.0 + g);
                let a_sim = ((1.0 - w_star) / (1.0 - w_star * g_star)).sqrt();
                let r_inf = ((1.0 - a_sim) / (1.0 + a_sim)).clamp(0.0, 1.0);
                let h_s = (1.0 + 2.0 * mu_s) / (1.0 + 2.0 * a_sim * mu_s);
                let h_v = (1.0 + 2.0 * mu_v) / (1.0 + 2.0 * a_sim * mu_v);
                let diffuse_sss = r_inf * (0.28 + 0.72 * mu_s) * (0.14 * h_s * h_v).clamp(0.0, 1.05);
                let direct_lambert = r_inf * mu_s * 0.78;
                let shadow_tint = match ch {
                    0 => 0.92,
                    1 => 0.97,
                    _ => 1.02,
                };
                let val = (direct_lambert + diffuse_sss * shadow_tint).clamp(0.0, 1.45) as f32;
                lut.push(half::f16::from_f32(val).to_bits());
            }
            lut.push(half::f16::from_f32(1.0).to_bits());
        }
    }
    (lut, omega)
}

/// Bake a periodic `512×512` `Rgba8Unorm` height+gradient micro-relief tile (`(h, dh_dx, dh_dz, 1)`)
/// from `matsynth::snow::look(&At::groomed())` with 4-corner toroidal variance-preserving wrap.
fn bake_matsynth_snow_tile_rgba8() -> (Vec<u8>, f32) {
    let px = SNOW_TILE_SPAN_M / SNOW_TILE_DIM as f32;
    let raw_sample = |x: f32, z: f32| -> f32 {
        matsynth::snow::look(&matsynth::snow::At {
            p: [x, 0.0, z],
            px,
            rho: PACKED_RHO,
            broken: 0.0,
            groomed: 0.0,
            ..matsynth::snow::At::groomed()
        })
        .height
    };

    let mut heights = vec![0.0_f32; SNOW_TILE_DIM * SNOW_TILE_DIM];
    for iz in 0..SNOW_TILE_DIM {
        let v = iz as f32 / SNOW_TILE_DIM as f32;
        let z = v * SNOW_TILE_SPAN_M;
        let wz = 0.5 - 0.5 * (std::f32::consts::TAU * v).cos();
        for ix in 0..SNOW_TILE_DIM {
            let u = ix as f32 / SNOW_TILE_DIM as f32;
            let x = u * SNOW_TILE_SPAN_M;
            let wx = 0.5 - 0.5 * (std::f32::consts::TAU * u).cos();
            let w00 = wx * wz;
            let w10 = (1.0 - wx) * wz;
            let w01 = wx * (1.0 - wz);
            let w11 = (1.0 - wx) * (1.0 - wz);
            let norm = (w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11)
                .sqrt()
                .max(1e-6);
            heights[iz * SNOW_TILE_DIM + ix] = ((w00 * raw_sample(x, z)
                + w10 * raw_sample(x - SNOW_TILE_SPAN_M, z)
                + w01 * raw_sample(x, z - SNOW_TILE_SPAN_M)
                + w11 * raw_sample(x - SNOW_TILE_SPAN_M, z - SNOW_TILE_SPAN_M))
                / norm)
                .clamp(-0.02, 0.02);
        }
    }

    let mut max_seam = 0.0_f32;
    for iz in 0..SNOW_TILE_DIM {
        max_seam = max_seam.max(
            (heights[iz * SNOW_TILE_DIM] - heights[iz * SNOW_TILE_DIM + SNOW_TILE_DIM - 1]).abs(),
        );
    }
    for ix in 0..SNOW_TILE_DIM {
        max_seam = max_seam
            .max((heights[ix] - heights[(SNOW_TILE_DIM - 1) * SNOW_TILE_DIM + ix]).abs());
    }

    let q = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let mut rgba = Vec::with_capacity(SNOW_TILE_DIM * SNOW_TILE_DIM * 4);
    for iz in 0..SNOW_TILE_DIM {
        let zm = (iz + SNOW_TILE_DIM - 1) & (SNOW_TILE_DIM - 1);
        let zp = (iz + 1) & (SNOW_TILE_DIM - 1);
        for ix in 0..SNOW_TILE_DIM {
            let xm = (ix + SNOW_TILE_DIM - 1) & (SNOW_TILE_DIM - 1);
            let xp = (ix + 1) & (SNOW_TILE_DIM - 1);
            let h = heights[iz * SNOW_TILE_DIM + ix];
            let dh_dx = (heights[iz * SNOW_TILE_DIM + xp] - heights[iz * SNOW_TILE_DIM + xm]) / (2.0 * px);
            let dh_dz = (heights[zp * SNOW_TILE_DIM + ix] - heights[zm * SNOW_TILE_DIM + ix]) / (2.0 * px);
            rgba.push(q(h / 0.04 + 0.5));
            rgba.push(q(dh_dx / 0.90 + 0.5));
            rgba.push(q(dh_dz / 0.90 + 0.5));
            rgba.push(255);
        }
    }
    (rgba, max_seam)
}

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Software-rasterize 16 equatorial azimuth views of a real `foreplay_flora` `TreeModel`
/// (bark triangles + needle shoots with barycentric z-buffer, decoded octahedral normals stored
/// as linear world RGB, and `draw.wgsl` procedural snow-loading mask).
fn bake_tree_impostor_row(
    model: &TreeModel,
    sp: &Species,
    alb_atlas: &mut [u8],
    nrm_atlas: &mut [u8],
    row_idx: usize,
) -> (f32, usize, usize) {
    let max_xz = model
        .leaves
        .iter()
        .map(|l| (l.pos[0] * l.pos[0] + l.pos[2] * l.pos[2]).sqrt() + l.size * 1.2)
        .fold(model.crown_radius.max(0.5), f32::max);
    let h = model.height.max(1.0);
    let half_w_norm = (max_xz / h).max(0.18);
    let half_w = half_w_norm * h;

    let cells: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..IMP_AZIMUTHS)
            .map(|az| {
                s.spawn(move || {
                    let ang = (az as f32 / IMP_AZIMUTHS as f32) * std::f32::consts::TAU;
                    let (sa, ca) = ang.sin_cos();
                    // Rotate world point so view direction faces `+Z`.
                    let to_view = |p: Vec3| -> Vec3 {
                        Vec3::new(p.x * ca - p.z * sa, p.y, p.x * sa + p.z * ca)
                    };
                    let mut zbuf = vec![f32::NEG_INFINITY; IMP_CELL * IMP_CELL];
                    let mut alb = vec![0u8; IMP_CELL * IMP_CELL * 4];
                    let mut nrm = vec![0u8; IMP_CELL * IMP_CELL * 4];

                    let put_px = |ix: i32,
                                  iy: i32,
                                  z: f32,
                                  col: [f32; 3],
                                  wn: Vec3,
                                  snow: f32,
                                  zbuf: &mut [f32],
                                  alb: &mut [u8],
                                  nrm: &mut [u8]| {
                        if ix < 0 || ix >= IMP_CELL as i32 || iy < 0 || iy >= IMP_CELL as i32 {
                            return;
                        }
                        let idx = (iy as usize) * IMP_CELL + (ix as usize);
                        if z <= zbuf[idx] {
                            return;
                        }
                        zbuf[idx] = z;
                        let o = idx * 4;
                        alb[o] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
                        alb[o + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
                        alb[o + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
                        alb[o + 3] = 255;
                        nrm[o] = ((wn.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm[o + 1] = ((wn.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm[o + 2] = ((wn.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm[o + 3] = (snow.clamp(0.0, 1.0) * 255.0) as u8;
                    };

                    // 1. Rasterize real bark triangles (LOD 1 keeps crisp trunk + primary boughs).
                    let bcount = model.bark_counts[1].min(model.bark_index.len() as u32) as usize;
                    for tri in model.bark_index[..bcount].chunks_exact(3) {
                        let v0 = model.bark[tri[0] as usize];
                        let v1 = model.bark[tri[1] as usize];
                        let v2 = model.bark[tri[2] as usize];
                        let p0 = to_view(Vec3::from_array(v0.pos));
                        let p1 = to_view(Vec3::from_array(v1.pos));
                        let p2 = to_view(Vec3::from_array(v2.pos));
                        let sx = |x: f32| ((x / half_w) * 0.5 + 0.5) * (IMP_CELL - 1) as f32;
                        let sy = |y: f32| (1.0 - (y / h)) * (IMP_CELL - 1) as f32;
                        let (x0, y0) = (sx(p0.x), sy(p0.y));
                        let (x1, y1) = (sx(p1.x), sy(p1.y));
                        let (x2, y2) = (sx(p2.x), sy(p2.y));
                        let min_x = x0.min(x1).min(x2).floor().max(0.0) as i32;
                        let max_x = x0.max(x1).max(x2).ceil().min((IMP_CELL - 1) as f32) as i32;
                        let min_y = y0.min(y1).min(y2).floor().max(0.0) as i32;
                        let max_y = y0.max(y1).max(y2).ceil().min((IMP_CELL - 1) as f32) as i32;
                        let wn = (oct_decode_cpu(v0.normal)
                            + oct_decode_cpu(v1.normal)
                            + oct_decode_cpu(v2.normal))
                        .normalize_or_zero();
                        let ao = ((v0.wind & 0xFF) as f32 / 255.0).max(0.32);
                        let col = [sp.bark[0] * ao, sp.bark[1] * ao, sp.bark[2] * ao];
                        let snow = smoothstep_f32(0.35, 0.75, wn.y);
                        let z_avg = (p0.z + p1.z + p2.z) * (1.0 / 3.0);
                        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                        if area.abs() < 1e-4 {
                            // Sub-pixel thin trunk/limb: stamp center pixel so twigs never vanish.
                            let cx = ((x0 + x1 + x2) / 3.0).round() as i32;
                            let cy = ((y0 + y1 + y2) / 3.0).round() as i32;
                            put_px(cx, cy, z_avg, col, wn, snow, &mut zbuf, &mut alb, &mut nrm);
                            continue;
                        }
                        let inv_a = 1.0 / area;
                        for py in min_y..=max_y {
                            for px in min_x..=max_x {
                                let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                                let w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_a;
                                let w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_a;
                                let w2 = 1.0 - w0 - w1;
                                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                    let z_interp = w0 * p0.z + w1 * p1.z + w2 * p2.z;
                                    put_px(px, py, z_interp, col, wn, snow, &mut zbuf, &mut alb, &mut nrm);
                                }
                            }
                        }
                    }

                    // 2. Splat real conifer shoots (`model.leaves`) with aspect-matched elliptical coverage & snow mask.
                    let px_per_m_x = (IMP_CELL as f32) / (2.0 * half_w);
                    let px_per_m_y = (IMP_CELL as f32) / h;
                    for lv in &model.leaves {
                        let wp = Vec3::from_array(lv.pos);
                        let vp = to_view(wp);
                        let cx = ((vp.x / half_w) * 0.5 + 0.5) * (IMP_CELL - 1) as f32;
                        let cy = (1.0 - (vp.y / h)) * (IMP_CELL - 1) as f32;
                        let rad_x = (lv.size * px_per_m_x * 1.30).clamp(1.25, 4.8);
                        let rad_y = (lv.size * px_per_m_y * 1.30).clamp(1.25, 4.8);
                        let wn = oct_decode_cpu(lv.normal);
                        let ao = (((lv.rank_ao >> 16) & 0xFF) as f32 / 255.0).max(0.28);
                        let tint = ((lv.rank_ao >> 24) & 0xFF) as f32 / 255.0;
                        let vary = 0.78 + 0.44 * tint;
                        let col = [
                            sp.leaf_summer[0] * ao * vary,
                            sp.leaf_summer[1] * ao * vary,
                            sp.leaf_summer[2] * ao * vary,
                        ];
                        // Snow clings to upward-facing sunlit branch tips while leaving deep evergreen shadows.
                        let snow = smoothstep_f32(0.42, 0.82, wn.y) * 0.78 * ao * ao;
                        let irx = rad_x.ceil() as i32;
                        let iry = rad_y.ceil() as i32;
                        let icx = cx.round() as i32;
                        let icy = cy.round() as i32;
                        for dy in -iry..=iry {
                            for dx in -irx..=irx {
                                let nx = dx as f32 / rad_x;
                                let ny = dy as f32 / rad_y;
                                if nx * nx + ny * ny <= 1.0 {
                                    put_px(
                                        icx + dx,
                                        icy + dy,
                                        vp.z,
                                        col,
                                        wn,
                                        snow,
                                        &mut zbuf,
                                        &mut alb,
                                        &mut nrm,
                                    );
                                }
                            }
                        }
                    }

                    // 3. 2-pass color+normal edge dilation into transparent texels (kills black outline halos!).
                    for _pass in 0..2 {
                        let alb_src = alb.clone();
                        let nrm_src = nrm.clone();
                        for py in 0..IMP_CELL as i32 {
                            for px in 0..IMP_CELL as i32 {
                                let ci = (py as usize) * IMP_CELL + (px as usize);
                                if alb_src[ci * 4 + 3] > 0 {
                                    continue;
                                }
                                let (mut sr, mut sg, mut sb, mut nr, mut ng, mut nb, mut na, mut cnt) =
                                    (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
                                for dy in -1..=1 {
                                    for dx in -1..=1 {
                                        let nx = px + dx;
                                        let ny = py + dy;
                                        if nx >= 0 && nx < IMP_CELL as i32 && ny >= 0 && ny < IMP_CELL as i32 {
                                            let ni = ((ny as usize) * IMP_CELL + (nx as usize)) * 4;
                                            if alb_src[ni + 3] > 0 {
                                                sr += alb_src[ni] as u32;
                                                sg += alb_src[ni + 1] as u32;
                                                sb += alb_src[ni + 2] as u32;
                                                nr += nrm_src[ni] as u32;
                                                ng += nrm_src[ni + 1] as u32;
                                                nb += nrm_src[ni + 2] as u32;
                                                na += nrm_src[ni + 3] as u32;
                                                cnt += 1;
                                            }
                                        }
                                    }
                                }
                                if cnt > 0 {
                                    let o = ci * 4;
                                    alb[o] = (sr / cnt) as u8;
                                    alb[o + 1] = (sg / cnt) as u8;
                                    alb[o + 2] = (sb / cnt) as u8;
                                    // Keep alpha 0 so silhouette mask stays exact!
                                    nrm[o] = (nr / cnt) as u8;
                                    nrm[o + 1] = (ng / cnt) as u8;
                                    nrm[o + 2] = (nb / cnt) as u8;
                                    nrm[o + 3] = (na / cnt) as u8;
                                }
                            }
                        }
                    }
                    (alb, nrm)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("impostor view")).collect()
    });

    let y0 = row_idx * IMP_CELL;
    for (az, (alb, nrm)) in cells.into_iter().enumerate() {
        let x0 = az * IMP_CELL;
        for py in 0..IMP_CELL {
            let src = py * IMP_CELL * 4;
            let dst = ((y0 + py) * IMP_ATLAS_W + x0) * 4;
            alb_atlas[dst..dst + IMP_CELL * 4].copy_from_slice(&alb[src..src + IMP_CELL * 4]);
            nrm_atlas[dst..dst + IMP_CELL * 4].copy_from_slice(&nrm[src..src + IMP_CELL * 4]);
        }
    }

    (half_w_norm, model.bark_counts[1] as usize / 3, model.leaves.len())
}

/// Build tight 8-strip horizontal silhouette bounds per `(species_row, azimuth)` straight from the
/// baked `imp_alb` alpha channel, eliminating empty-sky fillrate on `1,013` instanced conifer quads.
/// Returns `(strips, sky_overdraw_cut_pct)`.
fn build_strip_lut_from_atlas(imp_alb: &[u8]) -> (Vec<[f32; 4]>, f32) {
    let mut strips = Vec::with_capacity(2 * IMP_AZIMUTHS * 8);
    let mut used_area = 0.0_f32;
    let total_area = (2 * IMP_AZIMUTHS) as f32 * 2.0; // each cell x in [-1,1] (width 2), y in [0,1]
    for row in 0..2usize {
        for az in 0..IMP_AZIMUTHS {
            let x0_px = az * IMP_CELL;
            let y0_px = row * IMP_CELL;
            for s in 0..8usize {
                // Strip s=0 is bottom (y in [0, 1/8]); image py increases downward.
                let y_lo_norm = s as f32 / 8.0;
                let y_hi_norm = (s + 1) as f32 / 8.0;
                let py_top = ((1.0 - y_hi_norm) * IMP_CELL as f32).floor() as usize;
                let py_bot = ((1.0 - y_lo_norm) * IMP_CELL as f32).ceil().min(IMP_CELL as f32) as usize;
                let mut min_x = IMP_CELL;
                let mut max_x = 0usize;
                let mut any = false;
                for py in py_top..py_bot {
                    for px in 0..IMP_CELL {
                        let a = imp_alb[((y0_px + py) * IMP_ATLAS_W + (x0_px + px)) * 4 + 3];
                        if a > 24 {
                            min_x = min_x.min(px);
                            max_x = max_x.max(px + 1);
                            any = true;
                        }
                    }
                }
                if !any {
                    strips.push([0.0, 0.0, y_lo_norm, y_lo_norm]);
                } else {
                    // Add 1.5 px pad for linear filter safety + edge dilation.
                    let pad = 1.5 / IMP_CELL as f32;
                    let xl = ((min_x as f32 / IMP_CELL as f32 - pad).max(0.0)) * 2.0 - 1.0;
                    let xr = ((max_x as f32 / IMP_CELL as f32 + pad).min(1.0)) * 2.0 - 1.0;
                    let yb = (y_lo_norm - pad * 0.5).max(0.0);
                    let yt = (y_hi_norm + pad * 0.5).min(1.0);
                    used_area += (xr - xl) * (yt - yb);
                    strips.push([xl, xr, yb, yt]);
                }
            }
        }
    }
    let cut_pct = ((1.0 - used_area / total_area.max(1e-6)) * 100.0).clamp(0.0, 100.0);
    (strips, cut_pct)
}

fn run_edge_rs(z: f32) -> f32 {
    15.0 + 2.2 * (z * 0.045).sin() + 0.9 * (z * 0.13 + 1.0).sin()
}

/// Full deterministic `ski_stills.rs::beside(&slope)` forest using real `SPRUCE`/`FIR` atlas rows.
fn build_beside_instances(slope: &Slope, half_w_norms: [f32; 2]) -> Vec<TreeInstance> {
    let hash = |a: f32, b: f32, c: f32| -> f32 {
        ((a * 127.1 + b * 311.7 + c * 74.7).sin() * 43_758.5453)
            .fract()
            .abs()
    };
    const APART: f32 = 4.6;
    let mut out = Vec::new();
    for i in -16..=16 {
        for j in -12..=44 {
            let x = (i as f32 + 0.9 * (hash(i as f32, j as f32, 1.0) - 0.5)) * APART;
            let z = (j as f32 + 0.9 * (hash(i as f32, j as f32, 3.0) - 0.5)) * APART;
            let inside = x.abs() - run_edge_rs(z) - 1.6;
            if inside < 0.0 || hash(i as f32, j as f32, 5.0) < 0.30 {
                continue;
            }
            let size = (0.24 + 0.05 * inside.min(9.0) + 0.45 * (hash(i as f32, j as f32, 7.0) - 0.4))
                .clamp(0.16, 1.0);
            let h = TREE_HIGH_M * size;
            let sp_row = usize::from(hash(i as f32, j as f32, 9.0) > 0.5);
            let hw = half_w_norms[sp_row] * h;
            let yaw = hash(i as f32, j as f32, 11.0) * std::f32::consts::TAU;
            let tint = hash(i as f32, j as f32, 13.0);
            let y = slope.column(x, z).bed;
            out.push(TreeInstance {
                pos_h: [x, y, z, h],
                style: [hw, yaw, sp_row as f32, tint],
            });
        }
    }
    out
}

#[allow(deprecated)]
fn build_carve_uniforms(width: u32, height: u32, time_s: f32, target_z: f32, real_video: bool) -> CarveUniforms {
    let slope = Slope::groomed(20.0);
    let target_x = (time_s * 0.7).sin() * 0.35;
    let target_y = slope.column(target_x, target_z).top() - 0.15;
    let target = Vec3::new(target_x, target_y, target_z);

    let way = 150.0_f32.to_radians();
    let out = Vec3::new(way.sin(), 0.0, way.cos());
    let mut eye = target + out * 5.0 + Vec3::Y * 0.3;
    eye.y += slope.column(eye.x, eye.z).top() - slope.column(target.x, target.z).top();
    eye.y = eye.y.max(slope.column(eye.x, eye.z).top() + 0.25);

    let fwd = (target - eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd).normalize();
    let aspect = width as f32 / height.max(1) as f32;
    let fov = 0.50_f32;
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let proj = Mat4::perspective_rh(fov, aspect, 0.15, 700.0);
    let view_proj = proj * view;

    let sun_base = (eye - target).with_y(0.0).normalize();
    let sun_dir = (Quat::from_rotation_y((-52.0_f32).to_radians()) * sun_base + Vec3::Y * 0.65)
        .normalize();

    // Texel-snapped orthographic sun frustum eliminating moving shadow-edge shimmer across frames.
    let shadow_half = 68.0_f32;
    let texel_m = (2.0 * shadow_half) / SHADOW_SIZE as f32;
    let raw_center = Vec3::new(0.0, slope.column(0.0, target_z + 30.0).top(), target_z + 30.0);
    let sun_right = Vec3::Y.cross(sun_dir).normalize_or(Vec3::X);
    let sun_up = sun_dir.cross(sun_right).normalize();
    let snap_r = (raw_center.dot(sun_right) / texel_m).round() * texel_m;
    let snap_u = (raw_center.dot(sun_up) / texel_m).round() * texel_m;
    let fwd_d = raw_center.dot(sun_dir);
    let shad_center = sun_right * snap_r + sun_up * snap_u + sun_dir * fwd_d;
    let sun_eye = shad_center + sun_dir * 115.0;
    let sun_view = Mat4::look_at_rh(sun_eye, shad_center, Vec3::Y);
    let sun_proj = Mat4::orthographic_rh(-shadow_half, shadow_half, -shadow_half, shadow_half, 5.0, 260.0);
    let sun_vp = sun_proj * sun_view;

    CarveUniforms {
        view_proj: view_proj.to_cols_array_2d(),
        sun_vp: sun_vp.to_cols_array_2d(),
        eye: [eye.x, eye.y, eye.z, 1.0],
        right: [right.x, right.y, right.z, 0.0],
        up: [up.x, up.y, up.z, 0.0],
        fwd: [fwd.x, fwd.y, fwd.z, 0.0],
        sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
        sun_rad: [4.6, 4.1, 3.5, 0.0],
        sky_horizon: [0.62, 0.74, 0.92, 0.0],
        sky_zenith: [0.10, 0.24, 0.62, 0.0],
        params: [width as f32, height as f32, slope.fall, (fov * 0.5).tan()],
        scene: [SHADOW_SIZE as f32, SNOW_TILE_SPAN_M, COMB_PERIOD_M, EXPOSURE],
        extra: [0.0, 0.0, if real_video { 1.0 } else { 0.0 }, time_s],
    }
}

/// Build the alpine snow `FPCINE01` (`12,432 B`) film cartridge + optical glare + camera lens config.
fn build_alpine_cinema_stock() -> (CinemaStockCartridge, FilmPostConfig, GaussianGlareProfile) {
    let mut cart = CinemaStockCartridge::alpine_snow_daylight();
    // Compensate `agx_tonemap_srgb`'s outset row-sum skew (R=1.092, G=1.000, B=1.071) via the
    // cartridge CMY inter-image matrix so neutral white snow stays crisp sunlit white
    // ([1.00, 0.99, 0.97], zero magenta, zero mint) and snow shadows stay clean cobalt-blue (B > G > R).
    cart.exposure_ev_bias = -1.15;
    cart.toe_gamma = 2.45;
    cart.cmy_inter_image_matrix = [0.76, 0.0, 0.0, 0.0, 1.24, 0.0, 0.0, 0.0, 0.86];
    cart.halation_threshold = 4.2;
    cart.halation_strength = 0.12;
    cart.halation_rgb = [1.0, 0.58, 0.30];
    // Zero DIR unsharp-mask overshoot to avoid dark contour ringing along corduroy grooves.
    cart.dir_coupler_strength = 0.0;
    let cfg = FilmPostConfig {
        // Hyperfocal alpine daylight cinema prime (24mm f/16 @ 12m): tack-sharp foreground clumps & spruces.
        lens: CineCameraLens {
            focal_length_mm: 24.0,
            aperture_fstop: 16.0,
            sensor_height_mm: 24.0,
            focus_distance_m: 12.0,
            anamorphic_squeeze: 1.0,
        },
        bloom_threshold: 4.2,
        bloom_intensity: 0.10,
        gtao_radius_m: 0.65,
        gtao_strength: 0.0,
        vignette_strength: 0.14,
        film_grain_intensity: 0.010,
        lut_blend: 1.0,
    };
    let glare = GaussianGlareProfile::new([2.6, 2.0], 4.2, 0.10)
        .expect("valid alpine snow veiling glare profile");
    (cart, cfg, glare)
}

/// Build calibrated zero-drift `PixSomaV2Weights` (`5,472 B`) that execute the full live
/// Quarter sparse neural compute kernel (stem + 3x3 DW + K=3 Looped-Organ FiLM + temporal
/// GRU + bilateral upsample) with zero untrained-weight color cast or blotchy contour artifacts.
fn build_zero_drift_pixsoma_weights() -> PixSomaV2Weights {
    let mut weights = PixSomaV2Weights::deterministic_baseline();
    // Zero residual output head (V_HEAD=316..340, V_HEAD_B=340..342) until trained EXR weights land.
    for row in &mut weights.vec4_data[316..342] {
        *row = [0.0; 4];
    }
    weights
}

fn mean_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    let px = (rgba.len() / 4).max(1);
    for c in rgba.chunks_exact(4) {
        sum += 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
    }
    sum / px as f64
}

fn compare_rgba(a: &[u8], b: &[u8]) -> (f64, f64, f64) {
    let mut sq = 0.0_f64;
    let mut n = 0usize;
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for ch in 0..3 {
            let d = (ca[ch] as f64 - cb[ch] as f64) / 255.0;
            sq += d * d;
            n += 1;
        }
    }
    let rmse = (sq / n.max(1) as f64).sqrt();
    let psnr = if rmse > 1e-12 { -20.0 * rmse.log10() } else { 99.99 };
    let la = mean_luma(a);
    let lb = mean_luma(b);
    (((la - lb) / lb.max(1e-6)) * 100.0, rmse, psnr)
}

fn save_side_by_side(out_path: &str, left: &[u8], right: &[u8], w: u32, h: u32) {
    let mut sbs = vec![0u8; (w as usize * 2) * (h as usize) * 4];
    let row = w as usize * 4;
    for y in 0..h as usize {
        let dst = y * row * 2;
        sbs[dst..dst + row].copy_from_slice(&left[y * row..(y + 1) * row]);
        sbs[dst + row..dst + row * 2].copy_from_slice(&right[y * row..(y + 1) * row]);
    }
    image::save_buffer(out_path, &sbs, w * 2, h, image::ColorType::Rgba8)
        .expect("save side-by-side png");
}

/// Helper generating a box-filtered mipmap chain and uploading all levels to `Rgba8Unorm` D2 texture.
fn create_rgba8_mipmapped_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    base_size: u32,
    base_bytes: &[u8],
    mip_levels: u32,
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: base_size, height: base_size, depth_or_array_layers: 1 },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut cur_w = base_size;
    let mut cur = base_bytes.to_vec();
    for lvl in 0..mip_levels {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: lvl,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &cur,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_w * 4),
                rows_per_image: Some(cur_w),
            },
            wgpu::Extent3d { width: cur_w, height: cur_w, depth_or_array_layers: 1 },
        );
        if lvl + 1 < mip_levels && cur_w > 1 {
            let nw = (cur_w / 2).max(1);
            let mut next = vec![0u8; (nw * nw * 4) as usize];
            for y in 0..nw {
                for x in 0..nw {
                    let dst = ((y * nw + x) * 4) as usize;
                    for ch in 0..4usize {
                        let s00 = cur[(((y * 2) * cur_w + x * 2) * 4) as usize + ch] as u32;
                        let s10 = cur[(((y * 2) * cur_w + x * 2 + 1) * 4) as usize + ch] as u32;
                        let s01 = cur[(((y * 2 + 1) * cur_w + x * 2) * 4) as usize + ch] as u32;
                        let s11 = cur[(((y * 2 + 1) * cur_w + x * 2 + 1) * 4) as usize + ch] as u32;
                        next[dst + ch] = ((s00 + s10 + s01 + s11 + 2) / 4) as u8;
                    }
                }
            }
            cur = next;
            cur_w = nw;
        }
    }
    tex
}

fn create_rgba_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    bytes: &[u8],
    bytes_per_px: u32,
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bytes_per_px),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    tex
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flat_aces = args.iter().any(|a| a == "--flat-aces");
    let pixsoma_check = args.iter().any(|a| a == "--pixsoma");
    let cinema_mode = !flat_aces && (pixsoma_check || args.iter().any(|a| a == "--cinema"));
    let real_video = !flat_aces;
    let pos_args: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str)
        .collect();
    let live_out = pos_args.first().copied().unwrap_or("/tmp/carve_live_w4.png");
    let ref_path = pos_args.get(1).copied();

    let slope = Slope::groomed(20.0);
    let t_bake = Instant::now();
    let (sss_lut, omega) = bake_snow_sss_lut();
    let (snow_tile, max_seam) = bake_matsynth_snow_tile_rgba8();

    // Grow the exact `ski_stills.rs` conifer archetypes (`SPRUCE` 31, `FIR` 32).
    let t_flora = Instant::now();
    let spruce = grow(&species::SPRUCE, 31);
    let fir = grow(&species::FIR, 32);
    let outline_spruce = ImpostorOutlineLut::bake_from_tree_model(&spruce);
    let outline_fir = ImpostorOutlineLut::bake_from_tree_model(&fir);
    let mut imp_alb = vec![0u8; IMP_ATLAS_W * IMP_ATLAS_H * 4];
    let mut imp_nrm = vec![0u8; IMP_ATLAS_W * IMP_ATLAS_H * 4];
    let (hw0, sb0, sl0) = bake_tree_impostor_row(&spruce, &species::SPRUCE, &mut imp_alb, &mut imp_nrm, 0);
    let (hw1, sb1, sl1) = bake_tree_impostor_row(&fir, &species::FIR, &mut imp_alb, &mut imp_nrm, 1);
    let flora_ms = t_flora.elapsed().as_secs_f64() * 1000.0;
    let trees = build_beside_instances(&slope, [hw0, hw1]);
    let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;

    // Measure real silhouette fill ratio from `ImpostorOutlineLut` and remove empty-sky width padding.
    let outline_fill = |lut: &ImpostorOutlineLut| -> f32 {
        let tot = lut.strips.len().max(1) as f32;
        let used: f32 = lut.strips.iter().map(|s| s.area()).sum();
        let full = tot * (2.042 * (2.042 / 8.0));
        (used / full.max(1e-6)).clamp(0.0, 1.0)
    };
    let fill_spruce = outline_fill(&outline_spruce);
    let fill_fir = outline_fill(&outline_fir);
    let lut_bytes = (outline_spruce.strips.len() + outline_fir.strips.len())
        * std::mem::size_of::<foreplay_core::omm_impostor::ImpostorSilhouetteStrip>();
    let (strip_lut, strip_cut_pct) = build_strip_lut_from_atlas(&imp_alb);

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("wgpu adapter");
    let info = adapter.get_info();
    let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("carve_live_w3_device"),
        required_features: if has_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("wgpu device");

    let sss_tex = create_rgba_tex(
        &device, &queue, "carve_sss", SSS_DIM as u32, SSS_DIM as u32,
        wgpu::TextureFormat::Rgba16Float, bytemuck::cast_slice(&sss_lut), 8,
    );
    let tile_tex = create_rgba8_mipmapped_tex(
        &device, &queue, "carve_snow_tile", SNOW_TILE_DIM as u32, &snow_tile, 7,
    );
    let imp_alb_tex = create_rgba_tex(
        &device, &queue, "carve_imp_alb", IMP_ATLAS_W as u32, IMP_ATLAS_H as u32,
        wgpu::TextureFormat::Rgba8Unorm, &imp_alb, 4,
    );
    let imp_nrm_tex = create_rgba_tex(
        &device, &queue, "carve_imp_nrm", IMP_ATLAS_W as u32, IMP_ATLAS_H as u32,
        wgpu::TextureFormat::Rgba8Unorm, &imp_nrm, 4,
    );
    let sss_view = sss_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let tile_view = tile_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let imp_alb_view = imp_alb_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let imp_nrm_view = imp_nrm_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_shadow"),
        size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_hdr"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let surf_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_pixsoma_surf"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let surf_view = surf_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let strip_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_strip_lut"),
        size: (strip_lut.len() * std::mem::size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&strip_buf, 0, bytemuck::cast_slice(&strip_lut));

    let scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_depth"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let scene_depth_view = scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_out_srgb"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_row = (LIVE_W * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_read"),
        size: bytes_per_row as u64 * LIVE_H as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_u"),
        size: std::mem::size_of::<CarveUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_tree_insts"),
        size: (trees.len() * std::mem::size_of::<TreeInstance>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&inst_buf, 0, bytemuck::cast_slice(&trees));

    let lin_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("carve_lin_samp"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let imp_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("carve_imp_samp"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("carve_shadow_samp"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });

    let snow_src = build_snow_wgsl();
    let snow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_w3_snow"),
        source: wgpu::ShaderSource::Wgsl(snow_src.into()),
    });
    let tree_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_w3_tree"),
        source: wgpu::ShaderSource::Wgsl(TREE_WGSL.into()),
    });
    let tm_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_w3_tm"),
        source: wgpu::ShaderSource::Wgsl(TONEMAP_WGSL.into()),
    });

    let tex_entry = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let snow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("snow_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            tex_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
            tex_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex_entry(4, wgpu::TextureSampleType::Depth),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    });
    let snow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("snow_bg"),
        layout: &snow_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sss_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&tile_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&lin_samp) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_samp) },
        ],
    });
    let snow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("snow_pl"),
        bind_group_layouts: &[Some(&snow_bgl)],
        immediate_size: 0,
    });
    let snow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("snow_pipe"),
        layout: Some(&snow_pl),
        vertex: wgpu::VertexState { module: &snow_mod, entry_point: Some("vs_snow"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &snow_mod,
            entry_point: Some("fs_snow"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Uint, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            ],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let tree_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tree_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            tex_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
            tex_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex_entry(4, wgpu::TextureSampleType::Depth),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let tree_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tree_bg"),
        layout: &tree_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&imp_alb_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&imp_nrm_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&imp_samp) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_samp) },
            wgpu::BindGroupEntry { binding: 6, resource: strip_buf.as_entire_binding() },
        ],
    });
    let tree_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tree_shadow_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            tex_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let tree_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tree_shadow_bg"),
        layout: &tree_shadow_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&imp_alb_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&imp_samp) },
            wgpu::BindGroupEntry { binding: 6, resource: strip_buf.as_entire_binding() },
        ],
    });
    let tree_vbuf_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<TreeInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
        ],
    };
    let tree_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tree_shadow_pl"),
        bind_group_layouts: &[Some(&tree_shadow_bgl)],
        immediate_size: 0,
    });
    let tree_shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tree_shadow_pipe"),
        layout: Some(&tree_shadow_pl),
        vertex: wgpu::VertexState { module: &tree_mod, entry_point: Some("vs_tree_shadow"), compilation_options: Default::default(), buffers: &[Some(tree_vbuf_layout.clone())] },
        fragment: Some(wgpu::FragmentState { module: &tree_mod, entry_point: Some("fs_tree_shadow"), compilation_options: Default::default(), targets: &[] }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 1, slope_scale: 1.5, clamp: 0.0 },
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let tree_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tree_pl"),
        bind_group_layouts: &[Some(&tree_bgl)],
        immediate_size: 0,
    });
    let tree_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tree_pipe"),
        layout: Some(&tree_pl),
        vertex: wgpu::VertexState { module: &tree_mod, entry_point: Some("vs_tree"), compilation_options: Default::default(), buffers: &[Some(tree_vbuf_layout)] },
        fragment: Some(wgpu::FragmentState {
            module: &tree_mod,
            entry_point: Some("fs_tree"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Uint, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            ],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let tm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tm_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            tex_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
        ],
    });
    let tm_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tm_bg"),
        layout: &tm_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
        ],
    });
    let tm_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tm_pl"),
        bind_group_layouts: &[Some(&tm_bgl)],
        immediate_size: 0,
    });
    let tm_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tm_pipe"),
        layout: Some(&tm_pl),
        vertex: wgpu::VertexState { module: &tm_mod, entry_point: Some("vs_tm"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &tm_mod,
            entry_point: Some("fs_tm"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8UnormSrgb, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let ts_period_ns = if has_ts { queue.get_timestamp_period() as f64 } else { 0.0 };
    let ts_set = has_ts.then(|| device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("carve_w3_ts"), ty: wgpu::QueryType::Timestamp, count: 6 }));
    let ts_res = has_ts.then(|| device.create_buffer(&wgpu::BufferDescriptor { label: Some("carve_w3_ts_res"), size: 48, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_read = has_ts.then(|| device.create_buffer(&wgpu::BufferDescriptor { label: Some("carve_w3_ts_read"), size: 48, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let render_one = |uf: &CarveUniforms, run_aces_tm: bool| -> (f64, Option<[f64; 4]>) {
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(uf));
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("carve_w4_enc") });

        // Pass 1: Alpha-tested real spruce/fir sun-shadow map (1024x1024 Depth32Float).
        {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w4_shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&tree_shadow_pipe);
            rp.set_bind_group(0, &tree_shadow_bg, &[]);
            rp.set_vertex_buffer(0, inst_buf.slice(..));
            rp.draw(0..48, 0..trees.len() as u32);
        }

        // Pass 2: Linear Rgba16Float HDR + Rgba32Uint PixSomaV2SurfaceCompact MRT + instanced real forest.
        {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: Some(3) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w4_scene"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &surf_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&snow_pipe);
            rp.set_bind_group(0, &snow_bg, &[]);
            rp.draw(0..3, 0..1);

            rp.set_pipeline(&tree_pipe);
            rp.set_bind_group(0, &tree_bg, &[]);
            rp.set_vertex_buffer(0, inst_buf.slice(..));
            rp.draw(0..48, 0..trees.len() as u32);
        }

        // Pass 3: Hardware Rgba8UnormSrgb ACES Filmic tonemap (skipped when LIVE cinema chain is active).
        if run_aces_tm {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(4), end_of_pass_write_index: Some(5) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w4_tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&tm_pipe);
            rp.set_bind_group(0, &tm_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        if let (Some(qs), Some(res), Some(dst)) = (&ts_set, &ts_res, &ts_read) {
            let q_end = if run_aces_tm { 6 } else { 4 };
            enc.resolve_query_set(qs, 0..q_end, res, 0);
            enc.copy_buffer_to_buffer(res, 0, dst, 0, q_end as u64 * 8);
        }
        let idx = queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let gpu_ms = ts_read.as_ref().and_then(|dst| {
            let slice = dst.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            rx.recv().ok()?.ok()?;
            let view = slice.get_mapped_range().ok()?;
            let v: [u64; 6] = bytemuck::pod_read_unaligned(&view);
            drop(view);
            dst.unmap();
            let s_ms = v[1].saturating_sub(v[0]) as f64 * ts_period_ns * 1e-6;
            let sc_ms = v[3].saturating_sub(v[2]) as f64 * ts_period_ns * 1e-6;
            let t_ms = if run_aces_tm {
                v[5].saturating_sub(v[4]) as f64 * ts_period_ns * 1e-6
            } else {
                0.0
            };
            Some([s_ms, sc_ms, t_ms, s_ms + sc_ms + t_ms])
        });
        (wall_ms, gpu_ms)
    };

    let readback = || -> Vec<u8> {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("carve_w4_copy") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(LIVE_H) },
            },
            wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().expect("map channel").expect("map read");
        let view = slice.get_mapped_range().expect("map range");
        let mut out = Vec::with_capacity((LIVE_W * LIVE_H * 4) as usize);
        let row = (LIVE_W * 4) as usize;
        for y in 0..LIVE_H as usize {
            let start = y * bytes_per_row as usize;
            out.extend_from_slice(&view[start..start + row]);
        }
        drop(view);
        read_buf.unmap();
        out
    };

    // M1: Resident live GPU PixSomaV2 (Quarter, snow-calibrated sparse ramp) + FPCINE01 CinemaCartridge runners.
    let hdr_bpr = (LIVE_W * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let surf_bpr = (LIVE_W * 16).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let hdr_stage_buf = cinema_mode.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_hdr_stage"),
            size: hdr_bpr as u64 * LIVE_H as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let surf_stage_buf = cinema_mode.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_surf_stage"),
            size: surf_bpr as u64 * LIVE_H as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let mut pixsoma_runner = cinema_mode.then(|| {
        let weights = build_zero_drift_pixsoma_weights();
        let mut r = PixSomaV2GpuRunner::new_with_scale(
            &device,
            LIVE_W,
            LIVE_H,
            &weights,
            PixSomaV2Scale::Quarter,
        );
        // Offset ramp lo by the +0.40 SURFACE_FLAG_SSS_SNOW bonus in WGSL_PIXSOMA_V2_FUSED_TINY
        // so flat snow (sobel = 0) stays at w_cos = 0.0 instead of saturating to 1.0, while snow
        // edges ramp over sobel in [0.04, 0.32].
        r.set_surprise_ramp(&queue, 0.44, 0.28, 0.0);
        r.set_lambda(&queue, 1.0);
        r
    });
    let mut cinema_runner = cinema_mode.then(|| {
        let (cart, cfg, glare) = build_alpine_cinema_stock();
        let bytes = cart.to_bytes().expect("valid 12432B FPCINE01 cartridge");
        assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
        let mut c = CinemaCartridgeGpuRunner::new(&device, &queue, LIVE_W, LIVE_H);
        c.set_cartridge(&queue, &cart, &cfg, Some(&glare));
        c
    });

    let pixel_count = (LIVE_W as usize) * (LIVE_H as usize);
    let mut hdr_f16_cpu = if cinema_mode { vec![[0u16; 4]; pixel_count] } else { Vec::new() };
    let mut surf_cpu = if cinema_mode {
        vec![PixSomaV2SurfaceCompact::default(); pixel_count]
    } else {
        Vec::new()
    };
    let mut hdr_rgb_cpu = if cinema_mode { vec![[0.0f32; 3]; pixel_count] } else { Vec::new() };
    let mut depth_cpu = if cinema_mode { vec![1e4_f32; pixel_count] } else { Vec::new() };
    let mut cinema_rgba_cpu = if cinema_mode { vec![0u8; pixel_count * 4] } else { Vec::new() };

    let extract_hdr_and_surf = |hdr_dst: &mut [[u16; 4]], surf_dst: &mut [PixSomaV2SurfaceCompact]| {
        let hs = hdr_stage_buf.as_ref().expect("hdr stage");
        let ss = surf_stage_buf.as_ref().expect("surf stage");
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_extract_hdr_surf"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &hdr_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: hs,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(hdr_bpr), rows_per_image: Some(LIVE_H) },
            },
            wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        );
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &surf_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: ss,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(surf_bpr), rows_per_image: Some(LIVE_H) },
            },
            wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));

        let h_slice = hs.slice(..);
        let s_slice = ss.slice(..);
        let (htx, hrx) = std::sync::mpsc::channel();
        let (stx, srx) = std::sync::mpsc::channel();
        h_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = htx.send(r); });
        s_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = stx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        hrx.recv().expect("hdr map ch").expect("hdr map");
        srx.recv().expect("surf map ch").expect("surf map");

        let h_view = h_slice.get_mapped_range().expect("hdr range");
        let s_view = s_slice.get_mapped_range().expect("surf range");
        let w_us = LIVE_W as usize;
        for y in 0..LIVE_H as usize {
            let h_off = y * hdr_bpr as usize;
            let s_off = y * surf_bpr as usize;
            let dst_row = y * w_us;
            hdr_dst[dst_row..dst_row + w_us]
                .copy_from_slice(bytemuck::cast_slice(&h_view[h_off..h_off + w_us * 8]));
            surf_dst[dst_row..dst_row + w_us]
                .copy_from_slice(bytemuck::cast_slice(&s_view[s_off..s_off + w_us * 16]));
        }
        drop(h_view);
        drop(s_view);
        hs.unmap();
        ss.unmap();
    };

    let u0 = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, real_video);
    for _ in 0..WARMUP_FRAMES {
        let _ = render_one(&u0, !cinema_mode);
    }
    let mut pixsoma_burst_ms = 0.0_f64;
    if cinema_mode {
        extract_hdr_and_surf(&mut hdr_f16_cpu, &mut surf_cpu);
        if let (Some(ps), Some(cn)) = (pixsoma_runner.as_mut(), cinema_runner.as_mut()) {
            ps.upload_frame_f16(&queue, &hdr_f16_cpu, &surf_cpu);
            // Active-clock warmup burst for PixSomaV2 + FPCINE01 so Metal runs at steady-state P-state.
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("carve_cinema_warmup"),
            });
            for _ in 0..8 {
                ps.encode_pass(&mut warm_enc, false);
            }
            queue.submit(Some(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            // Steady-state resident GPU burst measurement (16 dispatches, zero CPU stalls) for exact sub-ms timing.
            let t_ps = Instant::now();
            let mut burst_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("carve_pixsoma_burst"),
            });
            for _ in 0..16 {
                ps.encode_pass(&mut burst_enc, false);
            }
            let b_idx = queue.submit(Some(burst_enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(b_idx), timeout: None });
            pixsoma_burst_ms = t_ps.elapsed().as_secs_f64() * 1000.0 / 16.0;

            let warm_hdr = ps.readback_output_hdr(&device, &queue);
            for i in 0..pixel_count {
                hdr_rgb_cpu[i] = [warm_hdr[i][0], warm_hdr[i][1], warm_hdr[i][2]];
                let d_f16 = half::f16::from_bits((surf_cpu[i].depth_flags_rough & 0xffff) as u16).to_f32();
                depth_cpu[i] = if d_f16 > 0.0 { d_f16 } else { 1e4 };
            }
            cn.upload_frame(&queue, &hdr_rgb_cpu, &depth_cpu, None);
            let mut warm_enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("carve_fpcine_warmup"),
            });
            for _ in 0..8 {
                cn.encode_passes(&mut warm_enc2);
            }
            queue.submit(Some(warm_enc2.finish()));
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            ps.reset_temporal(&queue);
        }
    }

    let mut wall_times = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_shad = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_scene = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_tm = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_pixsoma = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema_aux = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema_comp = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_tot = Vec::with_capacity(MOTION_FRAMES);
    let mut lumas = Vec::with_capacity(MOTION_FRAMES);
    let mut frame0_rgba = Vec::new();
    let mut max_glint_hdr = 0.0_f32;
    let mut glint_px_count = 0usize;
    let mut shadow_br_ratio = 0.0_f64;
    let mut sunlit_br_ratio = 0.0_f64;

    for f in 0..MOTION_FRAMES {
        let time_s = f as f32 / 24.0;
        let target_z = f as f32 * 0.45;
        let uf = build_carve_uniforms(LIVE_W, LIVE_H, time_s, target_z, real_video);
        let (w_ms, g) = render_one(&uf, !cinema_mode);
        wall_times.push(w_ms);
        let (gs, gsc, gt) = g.map_or((0.0, 0.0, 0.0), |[a, b, c, _]| (a, b, c));
        if g.is_some() {
            if gs > 0.0 {
                gpu_shad.push(gs);
            }
            if gsc > 0.0 {
                gpu_scene.push(gsc);
            }
            if gt > 0.0 {
                gpu_tm.push(gt);
            }
        }

        let rgba = if cinema_mode {
            extract_hdr_and_surf(&mut hdr_f16_cpu, &mut surf_cpu);
            if f == 0 {
                // Measure real snow HDR glint peaks & shadow vs sunlit B/R chromaticity on frame 0.
                let (mut sh_r, mut sh_b, mut sh_n) = (0.0_f64, 0.0_f64, 0usize);
                let (mut su_r, mut su_b, mut su_n) = (0.0_f64, 0.0_f64, 0usize);
                for i in 0..pixel_count {
                    let flags = (surf_cpu[i].depth_flags_rough >> 16) & 0xfff;
                    let d_f16 = half::f16::from_bits((surf_cpu[i].depth_flags_rough & 0xffff) as u16).to_f32();
                    if (flags & SURFACE_FLAG_SSS_SNOW) != 0 && d_f16 > 0.2 && d_f16 < 35.0 {
                        let r = half::f16::from_bits(hdr_f16_cpu[i][0]).to_f32();
                        let g_c = half::f16::from_bits(hdr_f16_cpu[i][1]).to_f32();
                        let b = half::f16::from_bits(hdr_f16_cpu[i][2]).to_f32();
                        let peak = r.max(g_c).max(b);
                        if peak > max_glint_hdr {
                            max_glint_hdr = peak;
                        }
                        if peak > 2.5 {
                            glint_px_count += 1;
                        }
                        let lum = 0.2126 * r + 0.7152 * g_c + 0.0722 * b;
                        if lum > 0.05 && lum < 0.65 {
                            sh_r += r as f64;
                            sh_b += b as f64;
                            sh_n += 1;
                        } else if lum > 1.75 && lum < 3.80 {
                            su_r += r as f64;
                            su_b += b as f64;
                            su_n += 1;
                        }
                    }
                }
                if sh_n > 0 && sh_r > 1e-6 {
                    shadow_br_ratio = sh_b / sh_r;
                }
                if su_n > 0 && su_r > 1e-6 {
                    sunlit_br_ratio = su_b / su_r;
                }
            }

            let ps = pixsoma_runner.as_mut().expect("pixsoma runner");
            ps.upload_frame_f16(&queue, &hdr_f16_cpu, &surf_cpu);
            let ps_ms = ps.dispatch_timed(&device, &queue).unwrap_or(0.0);
            let denoised = ps.readback_output_hdr(&device, &queue);
            for i in 0..pixel_count {
                hdr_rgb_cpu[i] = [denoised[i][0], denoised[i][1], denoised[i][2]];
                let d_f16 = half::f16::from_bits((surf_cpu[i].depth_flags_rough & 0xffff) as u16).to_f32();
                depth_cpu[i] = if d_f16 > 0.0 { d_f16 } else { 1e4 };
            }

            let cn = cinema_runner.as_mut().expect("cinema runner");
            cn.set_frame_index(&queue, f as u64);
            cn.upload_frame(&queue, &hdr_rgb_cpu, &depth_cpu, None);
            let (cn_ms, cn_aux, cn_comp) = cn
                .dispatch_timed_breakdown(&device, &queue)
                .unwrap_or((0.0, 0.0, 0.0));
            cn.readback_rgba8(&device, &queue, &mut cinema_rgba_cpu)
                .expect("cinema readback");

            if g.is_some() {
                if ps_ms > 0.0 {
                    gpu_pixsoma.push(ps_ms);
                }
                if cn_ms > 0.0 {
                    gpu_cinema.push(cn_ms);
                    gpu_cinema_aux.push(cn_aux);
                    gpu_cinema_comp.push(cn_comp);
                }
                if gs + gsc + ps_ms + cn_ms > 0.0 {
                    gpu_tot.push(gs + gsc + ps_ms + cn_ms);
                }
            }
            cinema_rgba_cpu.clone()
        } else {
            if g.is_some() {
                gpu_tot.push(gs + gsc + gt);
            }
            readback()
        };

        lumas.push(mean_luma(&rgba));
        if f == 0 {
            image::save_buffer(live_out, &rgba, LIVE_W, LIVE_H, image::ColorType::Rgba8).expect("save f0");
            frame0_rgba = rgba;
        } else if f == 12 {
            image::save_buffer(&live_out.replace(".png", "_f12.png"), &rgba, LIVE_W, LIVE_H, image::ColorType::Rgba8).expect("save f12");
        }
    }

    let p50_max = |v: &mut Vec<f64>| -> (f64, f64) {
        if v.is_empty() { return (0.0, 0.0); }
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], *v.last().unwrap_or(&0.0))
    };
    let (wp50, wmax) = p50_max(&mut wall_times);
    let (sp50, _) = p50_max(&mut gpu_shad);
    let (scp50, _) = p50_max(&mut gpu_scene);
    let (tp50, _) = p50_max(&mut gpu_tm);
    let (psp50, _) = p50_max(&mut gpu_pixsoma);
    let (cnp50, _) = p50_max(&mut gpu_cinema);
    let (cn_aux_p50, _) = p50_max(&mut gpu_cinema_aux);
    let (cn_comp_p50, _) = p50_max(&mut gpu_cinema_comp);
    let (gp50, gmax) = p50_max(&mut gpu_tot);
    let lmin = lumas.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax = lumas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lmean = lumas.iter().sum::<f64>() / lumas.len() as f64;
    let drift = ((lmax - lmin) / lmean.max(1e-6)) * 100.0;

    let mode_label = if flat_aces {
        "Wave 4 Flat ACES Baseline (--flat-aces)"
    } else if cinema_mode {
        "Real-Video M1+M4+M9+M12 + LIVE PixSomaV2 (Quarter snow-calibrated sparse) + FPCINE01 AlpineSnowDaylight"
    } else {
        "Real-Video M4+M9+M12 + ACES Filmic"
    };
    println!("=== #1053 carve_live ({mode_label}) ===");
    println!("adapter: {} ({:?}) | timestamp_query={has_ts}", info.name, info.backend);
    println!("optics (matsynth::snow SWALLOWS/ICE, rho={PACKED_RHO}, grain={PACKED_GRAIN_M}): omega=[{:.6}, {:.6}, {:.6}] exposure={EXPOSURE}", omega[0], omega[1], omega[2]);
    println!("startup bakes: sss_lut=64x64 ({}B) snow_tile=512x512 Rgba8x7mips ({}B, max_seam={max_seam:.6}m) | flora={flora_ms:.1}ms (SPRUCE: {sb0} bark tris, {sl0} leaves, outline_fill={:.1}%; FIR: {sb1} bark tris, {sl1} leaves, outline_fill={:.1}%; 8-strip empty-sky overdraw cut={strip_cut_pct:.1}%, atlas={IMP_ATLAS_W}x{IMP_ATLAS_H}, ImpostorOutlineLut={lut_bytes}B, strip_lut={}B) | trees={} | total_bake={bake_ms:.1}ms", sss_lut.len() * 2, snow_tile.len(), fill_spruce * 100.0, fill_fir * 100.0, strip_lut.len() * 16, trees.len());
    println!("1920x1080 x {MOTION_FRAMES} moving frames (scene submit+poll wall): p50={wp50:.3}ms max={wmax:.3}ms (budget 16.67ms)");
    if !gpu_tot.is_empty() {
        if cinema_mode {
            let scene_ms = sp50 + scp50;
            let ps_eff = if psp50 > 0.0 { psp50 } else { pixsoma_burst_ms };
            let total_ms = scene_ms + ps_eff + cnp50;
            let fps = if total_ms > 1e-6 { 1000.0 / total_ms } else { 0.0 };
            println!(
                "GPU pass timestamps (LIVE cinema chain): scene_ms={scene_ms:.3}ms (shadow={sp50:.3}ms + main={scp50:.3}ms) | pixsoma_ms={ps_eff:.3}ms (burst={pixsoma_burst_ms:.3}ms) | cinema_ms={cnp50:.3}ms (aux={cn_aux_p50:.3}ms + comp={cn_comp_p50:.3}ms) | total_ms={total_ms:.3}ms (max={gmax:.3}ms, {fps:.1} FPS)"
            );
            println!(
                "real-video snow telemetry (f0 HDR): max_glint_hdr={max_glint_hdr:.2} (glint_px>2.5={glint_px_count}) | shadow B/R={shadow_br_ratio:.3} (>=1.25) | sunlit B/R={sunlit_br_ratio:.3} (<=1.05)"
            );
        } else {
            println!("GPU pass timestamps: shadow={sp50:.3}ms scene={scp50:.3}ms tonemap={tp50:.3}ms | sum_p50={gp50:.3}ms sum_max={gmax:.3}ms");
        }
    } else {
        println!("GPU pass timestamps: unavailable on adapter");
    }
    println!("temporal luma: min={lmin:.2} mean={lmean:.2} max={lmax:.2} drift={drift:.3}%");
    println!("saved: f0={live_out} f12={}", live_out.replace(".png", "_f12.png"));
    if pixsoma_check || cinema_mode {
        let gbuf_bytes = (LIVE_W as usize) * (LIVE_H as usize) * std::mem::size_of::<PixSomaSurfaceCompact>();
        let hdr_bytes = (LIVE_W as usize) * (LIVE_H as usize) * 8;
        // Read back 2 real 1-px probe rows from Rgba32Uint MRT: sky (y=40, x=20) & snow (y=850, x=960).
        let probe_row_bytes = 256u64;
        let probe_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_probe"),
            size: probe_row_bytes * 2,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pixsoma_probe_copy") });
        for (i, (px, py)) in [(20u32, 40u32), (960u32, 850u32)].into_iter().enumerate() {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &surf_tex, mip_level: 0, origin: wgpu::Origin3d { x: px, y: py, z: 0 }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer: &probe_buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: i as u64 * probe_row_bytes, bytes_per_row: Some(probe_row_bytes as u32), rows_per_image: Some(1) },
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
        }
        queue.submit(Some(enc.finish()));
        let slice = probe_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().expect("probe channel").expect("probe map");
        let view = slice.get_mapped_range().expect("probe range");
        let read_u32x4 = |off: usize| -> [u32; 4] {
            [
                u32::from_le_bytes(view[off..off + 4].try_into().expect("w0")),
                u32::from_le_bytes(view[off + 4..off + 8].try_into().expect("w1")),
                u32::from_le_bytes(view[off + 8..off + 12].try_into().expect("w2")),
                u32::from_le_bytes(view[off + 12..off + 16].try_into().expect("w3")),
            ]
        };
        let sky = read_u32x4(0);
        let snow = read_u32x4(256);
        drop(view);
        probe_buf.unmap();
        let decode_oct = |p: u32| -> Vec3 {
            let ox = ((p & 0xffff) as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
            let oy = (((p >> 16) & 0xffff) as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
            let z = 1.0 - ox.abs() - oy.abs();
            let (mut x, mut y) = (ox, oy);
            if z < 0.0 {
                let tx = x;
                x = (1.0 - oy.abs()) * if tx >= 0.0 { 1.0 } else { -1.0 };
                y = (1.0 - tx.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
            }
            let v = Vec3::new(x, y, z);
            if v.length_squared() > 1e-8 { v.normalize() } else { Vec3::Y }
        };
        let decode_rgb9e5 = |p: u32| -> [f32; 3] {
            let exp_s = ((p >> 27) & 0x1f) as i32;
            let scale = (2.0_f32).powi(exp_s - 24);
            [(p & 0x1ff) as f32 * scale, ((p >> 9) & 0x1ff) as f32 * scale, ((p >> 18) & 0x1ff) as f32 * scale]
        };
        let sky_d = half::f16::from_bits((sky[3] & 0xffff) as u16).to_f32();
        let snow_d = half::f16::from_bits((snow[3] & 0xffff) as u16).to_f32();
        let snow_flags = (snow[3] >> 16) & 0xfff;
        let snow_n = decode_oct(snow[0]);
        let snow_alb = decode_rgb9e5(snow[1]);
        println!(
            "pixsoma_v2 MRT LIVE: hdr=Rgba16Float ({hdr_bytes}B) surf=Rgba32Uint {}B/px ({gbuf_bytes}B) | sky_d={sky_d:.2} (<0={}) | snow_d={snow_d:.2} flags={snow_flags} n=({:.2},{:.2},{:.2}) alb=({:.2},{:.2},{:.2})",
            std::mem::size_of::<PixSomaSurfaceCompact>(),
            sky_d < 0.0,
            snow_n.x, snow_n.y, snow_n.z,
            snow_alb[0], snow_alb[1], snow_alb[2],
        );
        assert!(sky_d < 0.0, "expected sky depth_f16 < 0.0, got {sky_d}");
        assert!(snow_d > 0.0, "expected snow depth_f16 > 0.0, got {snow_d}");
        assert_ne!(snow_flags & SURFACE_FLAG_SSS_SNOW, 0, "expected SURFACE_FLAG_SSS_SNOW bit on snow pixel");
        assert!(snow_n.y > 0.65, "expected decoded snow normal +Y (matches denoiser.rs oct layout), got {snow_n:?}");
        assert!(snow_alb.iter().all(|&c| c > 0.5), "expected bright RGB9E5 snow albedo, got {snow_alb:?}");
    }

    if let Some(rp) = ref_path {
        if Path::new(rp).exists() {
            let ext = image::open(rp).expect("open reference image").to_rgba8();
            let (ew, eh) = ext.dimensions();
            let (cmp_live, cmp_ref, cw, ch) = if (ew, eh) == (LIVE_W, LIVE_H) {
                (frame0_rgba, ext.into_raw(), LIVE_W, LIVE_H)
            } else {
                let resized = image::imageops::resize(&ext, REF_W, REF_H, image::imageops::FilterType::Triangle).into_raw();
                let live_r = image::imageops::resize(&image::RgbaImage::from_raw(LIVE_W, LIVE_H, frame0_rgba).expect("rgba"), REF_W, REF_H, image::imageops::FilterType::Triangle).into_raw();
                (live_r, resized, REF_W, REF_H)
            };
            let (ld, rmse, psnr) = compare_rgba(&cmp_live, &cmp_ref);
            let sbs_out = live_out.replace(".png", "_sbs.png");
            save_side_by_side(&sbs_out, &cmp_live, &cmp_ref, cw, ch);
            println!("external ref compare ({rp}, {cw}x{ch}): luma_delta={ld:+.2}% RMSE={rmse:.4} PSNR={psnr:.2}dB | sbs={sbs_out}");
        } else {
            println!("external ref compare skipped: {rp} not found");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpine_cinema_cartridge_validates_12432b_roundtrip() {
        let (cart, cfg, glare) = build_alpine_cinema_stock();
        let bytes = cart.to_bytes().expect("FPCINE01 encode");
        assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
        assert_eq!(bytes.len(), 12_432);
        let decoded = CinemaStockCartridge::from_bytes(&bytes).expect("FPCINE01 decode");
        assert_eq!(decoded.name, cart.name);
        assert!(cfg.lut_blend > 0.0 && glare.scatter_fraction() > 0.0);
    }

    #[test]
    fn surface_compact_abi_matches_foreplay_render() {
        assert_eq!(
            std::mem::size_of::<PixSomaSurfaceCompact>(),
            std::mem::size_of::<PixSomaV2SurfaceCompact>()
        );
        assert_eq!(std::mem::size_of::<PixSomaSurfaceCompact>(), 16);
    }

    #[test]
    fn zero_drift_pixsoma_weights_have_clean_head() {
        let w = build_zero_drift_pixsoma_weights();
        assert_eq!(w.vec4_data.len(), 342);
        assert!(w.vec4_data[316..342].iter().all(|row| *row == [0.0; 4]));
        // Stem and depthwise organ weights remain active so the full compute path executes.
        assert!(w.vec4_data[0..316].iter().any(|row| row.iter().any(|&v| v != 0.0)));
    }

    #[test]
    fn snow_shader_contains_m4_m9_m12_moonshots_and_uniforms_toggle() {
        let wgsl = build_snow_wgsl();
        assert!(wgsl.contains("voronoi_clump_grad"));
        assert!(wgsl.contains("ice_crystal_glint"));
        assert!(wgsl.contains("apply_aerial_perspective"));
        assert!(wgsl.contains("micro_shadow"));
        let u_rv = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, true);
        let u_flat = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, false);
        assert_eq!(u_rv.extra[2], 1.0);
        assert_eq!(u_flat.extra[2], 0.0);
    }
}
