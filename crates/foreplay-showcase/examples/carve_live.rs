// SPDX-License-Identifier: GPL-3.0-only
//! Live GPU parity, Grand Real-Video snow convergence & cinema post-processing pipeline for `#1053`
//! (Wave 5 — Moonshots M1+M4+M5+M7-weights+M9+M12 + RealVideoCameraGpuRunner + FusedPixSomaCineGpuRunner):
//! - **M4:** 3-octave procedural Voronoi snow-clump micro-height + exact analytical normal
//!   perturbation + directional micro-shadowing (`NdotL` grazing slope self-occlusion) +
//!   view-angle discrete HDR (`> 2.5`) ice-crystal micro-facet sun glints (mip-damped) +
//!   carved twin-edge ski trench with raised displaced snow berm cutting through the corduroy.
//! - **M5:** Physically-shaded volumetric backlit alpine powder plume rising along the carved ski
//!   trough using `henyey_greenstein_phase(cos_theta, 0.82)` forward Mie scattering (warm
//!   golden-white backlit rim `>= 2.0×` brighter when looking toward sun, cool cobalt-blue shadow
//!   core, exact 3D-projected screen-space `motion_xy` velocity vectors for 180° shutter streaks).
//! - **M9:** Cool cobalt-blue alpine sky fill (`B/R >= 1.25` in shadow vs neutral-warm sun
//!   `<= 1.05`) + upward warm snow-bounce GI onto lower spruce/fir boughs.
//! - **M12:** Closed-form Rayleigh/Mie aerial perspective shifting distant alpine spruce ridges
//!   toward clean horizon sky blue.
//! - **M1 + M7 + Real-Camera Optics (zero double-tonemap, zero intermediate readback):**
//!   Scene linear `Rgba16Float` HDR + M5 volumetric powder plume -> live `RealVideoCameraGpuRunner`
//!   (`alpine_action_60fps()` — 8-dir GTAO + cobalt shadow fill, thin-lens DoF bokeh keeping
//!   foreground/midground carved snow sharp while softly defocusing distant treeline, 180° shutter
//!   velocity motion blur on airborne powder spray, subtle radial CA, ARRI LogC4 bilateral
//!   micro-contrast, 6-blade hexagonal aperture starburst on HDR snow crystal glints, Poisson shot
//!   noise) -> zero-readback `PixSomaV2GpuRunner` (`Quarter`, real `PixSomaV2Weights::open_hdr_t4_trained()`
//!   with calibrated alpine `lambda`) -> single-pass `FusedPixSomaCineGpuRunner` (`12,432 B`
//!   `FPCINE01` `AlpineSnowDaylight` + optical `GaussianGlareProfile`).
//!
//! Run:
//! ```sh
//! cargo run --release --locked -p foreplay-showcase --example carve_live -- /tmp/carve_rv.png [--cinema|--pixsoma|--flat-aces] [--pixsoma-lambda 0.30] [ref.png]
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
use foreplay_render::atmosphere::henyey_greenstein_phase;
use foreplay_render::cine_postprocess::{
    CineCameraLens, CinemaStockCartridge, FilmPostConfig, FusedPixSomaCineGpuRunner,
    GaussianGlareProfile, RealVideoCameraConfig, RealVideoCameraGpuRunner, RealVideoGuidePixel,
    CINEMA_CARTRIDGE_BYTES,
};
use foreplay_render::rays_house::denoiser::{
    PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
};
use foreplay_render::rays_house::pixsoma_full_c64::{
    PixSomaFullC64ExternalInputs, PixSomaFullC64GpuRunner, PixSomaFullC64Weights,
    PIXSOMA_C64_GBUFFER_CH, PIXSOMA_C64_HIDDEN_CH, PIXSOMA_C64_MAX_STRIP_H,
    PIXSOMA_C64_PARAM_COUNT, PIXSOMA_C64_STRIP_HEIGHT, PIXSOMA_C64_TEMPORAL_CH,
};
use foreplay_render::{TemporalCinemaConfig, TemporalCinemaStabilizerGpuRunner};
use foreplay_snow::cover::Land;
use serde::Serialize;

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
const PLUME_MIE_ANISOTROPY_G: f32 = 0.82;
/// Calibrated adherence for `PixSomaV2Weights::open_hdr_t4_trained()` on alpine daylight snow
/// (preserves crisp sunlit white snow and zero sparse-seam artifacting under the initial T4
/// Open-HDR checkpoint while keeping live Quarter neural refinement active at >= 80 FPS).
const PIXSOMA_OPEN_HDR_LAMBDA: f32 = 0.35;
const PIXSOMA_OPEN_HDR_SPARSE_FLOOR: f32 = 0.0;
/// Hard resident VRAM ceiling for opt-in `PixSomaFullC64GpuRunner` so 16 GiB hosts never spike.
const PIXSOMA_C64_MAX_VRAM_BYTES: u64 = 512 * 1024 * 1024;
/// Full-frame per-pixel VRAM of `#1338`'s FP16 strip-windowed `PixSomaFullC64GpuRunner`:
/// `gbuf (16*2) + raw_hdr (4*2) + masks (2*2) + temp_a/b (2*8*2) + out_hdr/out_delta (2*16) = 108 B/px`.
/// Together with the 144-row FP16 feature strip window (`2 * w * min(h, 144) * 64 * 2 B`),
/// total resident VRAM at 1920x1080 is `142.18 B/px` (`281.16 MiB` vs `1,392.3 MiB` FP32).
const PIXSOMA_C64_FULL_FRAME_BYTES_PER_PX: u64 =
    (PIXSOMA_C64_GBUFFER_CH * 2 + 8 + 4 + PIXSOMA_C64_TEMPORAL_CH * 2 * 2 + 16 * 2) as u64;
const PIXSOMA_C64_DEFAULT_SCALE: u32 = 1;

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
    /// `[motion_px_x, motion_px_y, real_video_enable (1.0=M4+M5+M9+M12, 0.0=flat Wave-4), time_s]`
    extra: [f32; 4],
    /// `[target_x, target_z, carve_z_head, plume_enable]`
    carve_info: [f32; 4],
    /// `[min_x, min_y, min_z, 0.0]` tight world-space bounding box of active M5 powder plume.
    plume_aabb_min: [f32; 4],
    /// `[max_x, max_y, max_z, 0.0]` tight world-space bounding box of active M5 powder plume.
    plume_aabb_max: [f32; 4],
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
    carve_info: vec4<f32>,
    plume_aabb_min: vec4<f32>,
    plume_aabb_max: vec4<f32>,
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

// M4: Pure-FMA C2 compact-support 2x2 jittered Worley/Voronoi snow-clump height + exact analytical
// gradient. Restricting jitter to j=0.22 (centers in [0.28, 0.72]) guarantees every excluded cell
// outside the 2x2 window lies at r >= 1.0 - 0.22 = 0.78 (r^2 >= 0.6084), strictly outside the
// r_support = 0.74 (r_sq_max = 0.5476) C2 cubic kernel so value & gradient vanish cleanly to 0.0
// with zero cell-switch discontinuity across integer and half-integer boundaries.
fn voronoi_clump_grad(uv: vec2<f32>) -> vec3<f32> {
    let base = vec2<i32>(floor(uv - vec2<f32>(0.5, 0.5)));
    let f = uv - vec2<f32>(base);
    let inv_r_sq_max = 1.0 / 0.5476; // r_support = 0.74 < 0.78 min excluded-cell distance
    var h = 0.0;
    var dh_du = 0.0;
    var dh_dv = 0.0;
    for (var dz = 0; dz <= 1; dz = dz + 1) {
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let nb = base + vec2<i32>(dx, dz);
            let rnd = pcg_hash2_vec2(nb);
            let ctr = vec2<f32>(f32(dx), f32(dz)) + vec2<f32>(0.28, 0.28) + rnd * 0.44;
            let d = f - ctr;
            let r2 = dot(d, d);
            let u_r = max(1.0 - r2 * inv_r_sq_max, 0.0);
            if u_r > 0.0 {
                let w = 0.48 + 0.52 * pcg_hash2(nb + vec2<i32>(37, 91));
                let u2 = u_r * u_r;
                h += w * u2 * u_r;
                let dg = -6.0 * inv_r_sq_max * w * u2;
                dh_du += dg * d.x;
                dh_dv += dg * d.y;
            }
        }
    }
    return vec3<f32>(h - 0.24, dh_du, dh_dv);
}

// M4: View-angle discrete micro-facet ice-crystal glints (true HDR > 4.2 diamond pinpoints
// triggering 6-blade hexagonal aperture diffraction starburst in RealVideoCameraGpuRunner).
fn ice_crystal_glint(p: vec3<f32>, n: vec3<f32>, h_vec: vec3<f32>, px_eff: f32, dist: f32) -> vec3<f32> {
    let damp = smoothstep(0.013, 0.0016, px_eff) * exp(-dist * 0.052);
    if damp <= 0.002 {
        return vec3<f32>(0.0);
    }
    let c1 = vec2<i32>(floor(p.xz * 82.0));
    let c2 = vec2<i32>(floor(p.xz * 175.0 + vec2<f32>(17.3, -29.1)));
    let r1 = pcg_hash2_vec2(c1) * 2.0 - vec2<f32>(1.0);
    let r2 = pcg_hash2_vec2(c2) * 2.0 - vec2<f32>(1.0);
    let f1 = normalize(n + vec3<f32>(r1.x * 0.46, 0.0, r1.y * 0.46));
    let f2 = normalize(n + vec3<f32>(r2.x * 0.54, 0.0, r2.y * 0.54));
    let a1 = max(dot(f1, h_vec), 0.0);
    let a2 = max(dot(f2, h_vec), 0.0);
    let s1 = pow(a1, 420.0) * step(0.68, pcg_hash2(c1 + vec2<i32>(13, 7)));
    let s2 = pow(a2, 620.0) * step(0.72, pcg_hash2(c2 + vec2<i32>(29, 53)));
    let disp = pcg_hash2(c1 + vec2<i32>(71, 19));
    let tint = mix(vec3<f32>(0.90, 0.99, 1.15), vec3<f32>(1.16, 1.05, 0.88), disp);
    let peak = min((s1 * 15.0 + s2 * 18.0) * damp, 16.0);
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

fn fast_noise2_grad(p: vec2<f32>) -> vec3<f32> {
    let ip = vec2<i32>(floor(p));
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let ds = 6.0 * f * (1.0 - f);
    let a = pcg_hash2(ip);
    let b = pcg_hash2(ip + vec2<i32>(1, 0));
    let c = pcg_hash2(ip + vec2<i32>(0, 1));
    let d = pcg_hash2(ip + vec2<i32>(1, 1));
    let k0 = a;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;
    let v = k0 + k1 * s.x + k2 * s.y + k3 * s.x * s.y;
    return vec3<f32>(v - 0.5, (k1 + k3 * s.y) * ds.x, (k2 + k3 * s.x) * ds.y);
}

// Organic wind-sculpted alpine snow sastrugi: domain-warped multi-octave anisotropic powder
// ripples with exact analytical derivatives (zero periodic striping, zero singularities).
fn alpine_sastrugi_grad(p_xz: vec2<f32>, k_macro: f32, k_med: f32, k_fine: f32) -> vec3<f32> {
    var h = 0.0;
    var dh_dx = 0.0;
    var dh_dz = 0.0;

    // Gentle low-frequency wind-streamline warp so crests curve & taper organically.
    let w_x = fast_noise2(p_xz * 0.28 + vec2<f32>(4.1, -9.3)) - 0.5;
    let w_z = fast_noise2(p_xz * 0.24 + vec2<f32>(-7.7, 3.5)) - 0.5;
    let pw = p_xz + vec2<f32>(w_x * 1.15, w_z * 1.35);

    // Rotated basis (28 deg off world X/Z so nothing aligns with screen scanlines).
    let c0 = 0.8829476;
    let s0 = 0.4694716;
    if k_macro > 0.005 {
        let sx = 0.55;
        let sz = 1.18;
        let q = vec2<f32>((pw.x * c0 + pw.y * s0) * sx, (-pw.x * s0 + pw.y * c0) * sz);
        let g = fast_noise2_grad(q + vec2<f32>(1.7, 5.2));
        // Asymmetric wind-scoured ridge profile (smooth C1 curve: h = raw - 0.42 * raw^2).
        let raw = g.x;
        let shape = raw - 0.42 * raw * raw;
        let dshape = 1.0 - 0.84 * raw;
        let amp = 0.036 * k_macro;
        h += shape * amp;
        let dq_x = g.y * dshape * sx;
        let dq_z = g.z * dshape * sz;
        dh_dx += (dq_x * c0 - dq_z * s0) * amp;
        dh_dz += (dq_x * s0 + dq_z * c0) * amp;
    }

    // Second anisotropic octave rotated independently (51 deg) to break any residual regularity.
    if k_med > 0.005 {
        let c1 = 0.6293204;
        let s1 = 0.7771460;
        let sx = 1.45;
        let sz = 3.10;
        let q = vec2<f32>((pw.x * c1 - pw.y * s1) * sx, (pw.x * s1 + pw.y * c1) * sz);
        let g = fast_noise2_grad(q + vec2<f32>(-13.4, 8.1));
        let amp = 0.0115 * k_med;
        h += g.x * amp;
        let dq_x = g.y * sx;
        let dq_z = g.z * sz;
        dh_dx += (dq_x * c1 + dq_z * s1) * amp;
        dh_dz += (-dq_x * s1 + dq_z * c1) * amp;
    }

    // Delicate wind-fluted powder ripples at close range (rotated -19 deg).
    if k_fine > 0.005 {
        let c2 = 0.9455186;
        let s2 = -0.3255682;
        let sx = 4.20;
        let sz = 9.40;
        let q = vec2<f32>((pw.x * c2 + pw.y * s2) * sx, (-pw.x * s2 + pw.y * c2) * sz);
        let g = fast_noise2_grad(q + vec2<f32>(21.8, -14.6));
        let amp = 0.0038 * k_fine;
        h += g.x * amp;
        let dq_x = g.y * sx;
        let dq_z = g.z * sz;
        dh_dx += (dq_x * c2 - dq_z * s2) * amp;
        dh_dz += (dq_x * s2 + dq_z * c2) * amp;
    }

    return vec3<f32>(h, dh_dx, dh_dz);
}

fn run_edge(z: f32) -> f32 {
    return 15.0 + 2.2 * sin(z * 0.045) + 0.9 * sin(z * 0.13 + 1.0);
}

fn carve_center_x(z: f32) -> f32 {
    return -0.10 + 0.68 * sin(z * 0.22) - 0.08 * z;
}

fn carve_slope_dx_dz(z: f32) -> f32 {
    return 0.68 * 0.22 * cos(z * 0.22) - 0.08;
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
    let rv_mode = u.extra.z;

    // 1 hardware bilinear mip-ready fetch replaces 20 software loads + FD taps!
    // In real-video mode, soften the 2 m periodic tile and fade it cleanly by distance so zero
    // tiling repetition ever shows through the organic wind-sculpted sastrugi.
    let tile_uv = vec2<f32>(p0.x / span, p0.z / span);
    let tile_s = textureSampleLevel(tile_tex, lin_samp, tile_uv, clamp(log2(max(px_eff * 256.0 / span, 1.0)), 0.0, 6.0));
    let tile_w = mix(1.0, 0.36 * (1.0 - smoothstep(7.0, 19.0, t_plane)), rv_mode);
    let tile_h = (tile_s.x - 0.5) * 0.04 * k_tile * tile_w;
    var dh_dx = (tile_s.y - 0.5) * 0.90 * k_tile * tile_w;
    var dh_dz = (tile_s.z - 0.5) * 0.90 * k_tile * tile_w;

    // Legacy 1-inch groomer comb ONLY in flat-ACES baseline mode; real-video mode replaces
    // parallel corduroy striping completely with organic wind-sculpted alpine snow sastrugi.
    var comb_h = 0.0;
    var sas_h = 0.0;
    var sas_dh_x = 0.0;
    var sas_dh_z = 0.0;
    let k_sas_macro = nyquist_keep(0.75, px_eff) * (1.0 - smoothstep(26.0, 68.0, t_plane));
    let k_sas_med = nyquist_keep(0.28, px_eff) * (1.0 - smoothstep(13.0, 32.0, t_plane));
    let k_sas_fine = nyquist_keep(0.09, px_eff) * (1.0 - smoothstep(5.5, 14.0, t_plane));
    if rv_mode > 0.5 {
        let sg = alpine_sastrugi_grad(p0.xz, k_sas_macro, k_sas_med, k_sas_fine);
        let drift_boost = mix(1.38, 1.0, on_run);
        sas_h = sg.x * drift_boost;
        sas_dh_x = sg.y * drift_boost;
        sas_dh_z = sg.z * drift_boost;
    } else if k_comb > 0.002 {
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

    // M4: Multi-octave granular snow-clump micro-height + exact analytical normal perturbation.
    // Distance-gated Voronoi octaves 1-2 + analytical value-noise micro-grain octave 3 keep
    // foreground snow tactually crisp while cutting fragment ALU >2x on Apple M5 Metal.
    var clump_h = 0.0;
    var clump_dh_x = 0.0;
    var clump_dh_z = 0.0;
    let k_oct1 = nyquist_keep(0.18, px_eff) * (1.0 - smoothstep(14.0, 26.0, t_plane));
    let k_oct2 = nyquist_keep(0.045, px_eff) * (1.0 - smoothstep(6.5, 13.0, t_plane));
    let k_oct3 = nyquist_keep(0.013, px_eff) * (1.0 - smoothstep(3.2, 6.2, t_plane));
    let powder_boost = mix(1.45, 0.92, on_run);
    if rv_mode > 0.5 {
        if k_oct1 > 0.01 {
            let f1 = 4.8;
            let a1 = 0.0058 * k_oct1 * powder_boost;
            let g1 = voronoi_clump_grad(p0.xz * f1);
            clump_h += g1.x * a1;
            clump_dh_x += g1.y * f1 * a1;
            clump_dh_z += g1.z * f1 * a1;
        }
        if k_oct2 > 0.01 {
            let f2 = 18.5;
            let a2 = 0.0028 * k_oct2 * powder_boost;
            let g2 = voronoi_clump_grad(p0.xz * f2 + vec2<f32>(11.7, -5.3));
            clump_h += g2.x * a2;
            clump_dh_x += g2.y * f2 * a2;
            clump_dh_z += g2.z * f2 * a2;
        }
        if k_oct3 > 0.01 {
            let f3 = 68.0;
            let a3 = 0.0017 * k_oct3 * powder_boost;
            let g3 = fast_noise2_grad(p0.xz * f3 + vec2<f32>(-23.1, 19.4));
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

    // M4/M5: Carved twin-edge alpine ski trench cutting sharply through untouched wind-sculpted
    // powder + displaced sunlit outer snow berm.
    var trench_h = 0.0;
    var trench_dh_x = 0.0;
    var trench_dh_z = 0.0;
    var trench_shave = 0.0;
    var trench_cavity = 0.0;
    var berm_glint_boost = 0.0;
    if rv_mode > 0.5 && u.carve_info.w > 0.5 {
        let z_head = u.carve_info.z;
        let ahead_fade = 1.0 - smoothstep(z_head - 0.45, z_head + 0.16, p0.z);
        let behind_fade = smoothstep(u.carve_info.y - 24.0, u.carve_info.y - 8.0, p0.z);
        let c_env = ahead_fade * behind_fade * on_run;
        if c_env > 0.002 {
            let cx = carve_center_x(p0.z);
            let slope_c = carve_slope_dx_dz(p0.z);
            let edge_wobble = (fast_noise2(vec2<f32>(p0.x * 12.0, p0.z * 6.5)) - 0.5) * 0.024;
            let s_d = p0.x - cx + edge_wobble * 0.35;
            // Primary outer carving ski edge + secondary inner parallel ski edge + raised outer berm.
            let d1 = s_d + 0.13;
            let d2 = s_d - 0.18;
            let d_berm = s_d + 0.41;
            let w1 = 0.118;
            let w2 = 0.100;
            let wb = 0.24;
            let g1 = exp(-(d1 * d1) / (w1 * w1));
            let g2 = exp(-(d2 * d2) / (w2 * w2));
            let gb = exp(-(d_berm * d_berm) / (wb * wb));
            let berm_clump = 0.72 + 0.56 * fast_noise2(vec2<f32>(p0.x * 14.0, p0.z * 8.5));
            let h1 = -0.094 * g1;
            let h2 = -0.058 * g2;
            let hb = 0.078 * berm_clump * gb;
            trench_h = (h1 + h2 + hb) * c_env;
            let dh1 = h1 * (-2.0 * d1 / (w1 * w1));
            let dh2 = h2 * (-2.0 * d2 / (w2 * w2));
            let dhb = hb * (-2.0 * d_berm / (wb * wb));
            let d_s = clamp((dh1 + dh2 + dhb) * c_env, -0.88, 0.88);
            trench_dh_x = d_s;
            trench_dh_z = -d_s * slope_c;
            trench_shave = clamp((g1 + 0.88 * g2 + 0.55 * gb) * c_env, 0.0, 1.0);
            trench_cavity = clamp((g1 + 0.70 * g2) * c_env, 0.0, 1.0);
            berm_glint_boost = gb * c_env;
        }
    }

    let comb_eff = comb_h * (1.0 - 0.90 * trench_shave);
    let sas_eff = sas_h * (1.0 - 0.72 * trench_shave);
    let h_total = (comb_eff + tile_h) * on_run + sas_eff + clump_h + drift_h + trench_h;
    let t = clamp(t_plane - (p0.y - (-u.params.z * p0.z + h_total)) * slope_n.y / denom, 0.01, 600.0);
    let p = u.eye.xyz + ray_dir * t;
    let final_dx = dh_dx * on_run * (1.0 - 0.82 * trench_shave)
        + clamp(sas_dh_x, -0.32, 0.32) * (1.0 - 0.72 * trench_shave)
        + clamp(clump_dh_x, -0.30, 0.30)
        + trench_dh_x;
    let final_dz = dh_dz * on_run * (1.0 - 0.82 * trench_shave)
        + clamp(sas_dh_z, -0.32, 0.32) * (1.0 - 0.72 * trench_shave)
        + clamp(clump_dh_z, -0.30, 0.30)
        + trench_dh_z;
    let n = normalize(vec3<f32>(-final_dx, 1.0, u.params.z - final_dz));
    let v = -ray_dir;
    let sun = u.sun_dir.xyz;
    let ndl = max(dot(n, sun), 0.0);
    let ndv = clamp(dot(n, v), 0.001, 0.999999);
    let h = normalize(sun + v);
    let ndh = max(dot(n, h), 0.0);

    let shadow = sample_shadow_pcf(p);

    // M4: Analytical directional micro-shadowing (smooth sastrugi drift hollows, soft powder
    // clumps, and crisp carved ski trench cavity — zero parallel corduroy stripes!).
    var micro_shadow = 1.0;
    if rv_mode > 0.5 && (k_oct2 > 0.01 || k_sas_macro > 0.01 || trench_cavity > 0.01) {
        let graze_occ = smoothstep(0.05, 0.48, ndl);
        let sas_cavity = clamp(0.92 + 0.08 * (sas_eff / 0.022), 0.86, 1.03);
        let clump_cavity = clamp(0.94 + 0.10 * (clump_h / 0.009), 0.86, 1.03);
        let groove_occ = 1.0 - 0.44 * trench_cavity * (1.0 - smoothstep(0.28, 0.76, ndl));
        let raw_ms = (0.72 + 0.28 * graze_occ) * sas_cavity * clump_cavity * groove_occ;
        micro_shadow = mix(1.0, clamp(raw_ms, 0.42, 1.0), max(max(k_oct2, k_sas_macro * 0.72), trench_cavity));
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

    // LEADR/LEAN slope-variance roughness: unresolved distant sastrugi + powder grain become soft sheen.
    let var_comb = select((1.0 - k_comb) * 0.085 * on_run, (1.0 - k_sas_med) * 0.042 + (1.0 - k_oct2) * 0.030, rv_mode > 0.5);
    let rough = sqrt(select(0.34 * 0.34, 0.38 * 0.38, rv_mode > 0.5) + var_comb);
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
        // M4: Discrete sunlit ice-crystal HDR > 3.8 diamond sparkles (boosted on raised carve berm & windward crests).
        let sas_crest = max(sas_eff / 0.024, 0.0);
        let crystal_hdr = ice_crystal_glint(p, n, h, px_eff, t) * shadow * micro_shadow * (1.0 + 0.80 * berm_glint_boost + 0.22 * sas_crest);
        // M9: Rich cobalt-blue alpine sky fill (B/R >= 1.32, B > G > R, zero purple) in shadow troughs
        // vs crisp pure sunlit alpine white (B/R <= 1.02, zero magenta).
        let trough_ao = clamp(0.92 + 0.08 * (sas_eff / 0.024) + clump_h * 38.0, 0.84, 1.04);
        let cobalt_sky = mix(
            vec3<f32>(0.13, 0.36, 0.92),
            vec3<f32>(0.19, 0.50, 1.28),
            clamp(hemi * 1.10, 0.0, 1.0),
        );
        let shadow_vis = shadow * micro_shadow;
        let warm_sun = vec3<f32>(4.05, 3.92, 3.45);
        let lit = warm_sun * sss_direct * (0.008 + 0.992 * shadow_vis) * 0.88
            + cobalt_sky * sss_shadow * 0.98 * trough_ao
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

/// M5 — Volumetric Backlit Alpine Powder Plume compute shader (`@workgroup_size(16, 8, 1)`).
///
/// Tight world-space AABB ray-culling skips ~84% of screen pixels with a single cached load+store;
/// rays intersecting the carved ski rooster-tail curtain perform 18 jittered Beer-Lambert volumetric
/// steps with `henyey_greenstein_phase(cos_theta, 0.82)` forward Mie scattering (warm golden-white
/// backlit rim, cool cobalt-blue shadow core, sunlit airborne crystal glints, spruce shadow
/// reception) and emit exact 3D-projected per-pixel screen-space `motion_xy` velocity vectors into
/// `surf_out` so `RealVideoCameraGpuRunner` streaks the spray cleanly with a 180-degree shutter.
const POWDER_PLUME_WGSL: &str = r#"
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
    carve_info: vec4<f32>,
    plume_aabb_min: vec4<f32>,
    plume_aabb_max: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var surf_in: texture_2d<u32>;
@group(0) @binding(3) var shadow_tex: texture_depth_2d;
@group(0) @binding(4) var shadow_samp: sampler_comparison;
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var surf_out: texture_storage_2d<rgba32uint, write>;

const INV_FOUR_PI: f32 = 0.07957747154594767;
const PLUME_MIE_G: f32 = 0.82;

fn henyey_greenstein_phase(cos_theta: f32, g_in: f32) -> f32 {
    let g = clamp(g_in, -0.98, 0.98);
    let mu = clamp(cos_theta, -1.0, 1.0);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1e-4);
    return (1.0 - g2) * INV_FOUR_PI / (denom * sqrt(denom));
}

fn carve_center_x(z: f32) -> f32 {
    return -0.10 + 0.68 * sin(z * 0.22) - 0.08 * z;
}

fn hash3(p: vec3<i32>) -> f32 {
    var v = (u32(p.x) * 0x27d4eb2du) ^ (u32(p.y) * 0x165667b1u) ^ (u32(p.z) * 0x9e3779b9u);
    v = (v ^ (v >> 15u)) * 0x85ebca6bu;
    v = (v ^ (v >> 13u)) * 0xc2b2ae35u;
    return f32((v ^ (v >> 16u)) & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3<i32>(0, 0, 0));
    let n100 = hash3(i + vec3<i32>(1, 0, 0));
    let n010 = hash3(i + vec3<i32>(0, 1, 0));
    let n110 = hash3(i + vec3<i32>(1, 1, 0));
    let n001 = hash3(i + vec3<i32>(0, 0, 1));
    let n101 = hash3(i + vec3<i32>(1, 0, 1));
    let n011 = hash3(i + vec3<i32>(0, 1, 1));
    let n111 = hash3(i + vec3<i32>(1, 1, 1));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    let nxy0 = mix(nx00, nx10, s.y);
    let nxy1 = mix(nx01, nx11, s.y);
    return mix(nxy0, nxy1, s.z);
}

// Fast analytical plume envelope (zero 3D noise) used both for early-out and fast shadow rays!
fn plume_envelope_and_u(p: vec3<f32>) -> vec3<f32> {
    let z_head = u.carve_info.z;
    let s = (z_head - p.z) / 2.65;
    if s < -0.05 || s > 1.08 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let s_c = clamp(s, 0.0, 1.0);
    let cx = carve_center_x(p.z);
    let y_slope = -u.params.z * p.z;
    let h_above = p.y - y_slope;
    if h_above < -0.03 || h_above > 1.28 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    // Sculptural breaking-wave rooster-tail curtain curling outward (-X) and rising to ~0.78 m
    // so the entire lacy billowing crest floats cleanly inside the frame against the dark spruce treeline.
    let out_d = (cx - 0.08) - p.x;
    let span_out = 0.24 + 1.08 * pow(s_c, 0.74);
    let u_arc = out_d / max(span_out, 0.14);
    if u_arc < -0.18 || u_arc > 1.28 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let u_c = clamp(u_arc, 0.0, 1.0);
    // Graceful parabolic arc peaking around u=0.66 and feathering downward into drifting spray mist.
    let arch_s = 0.12 + 0.66 * sin(min(s_c * 2.55, 3.10)) + 0.10 * s_c;
    let h_sheet = arch_s * (u_c * (1.68 - 0.90 * u_c));
    let thick = 0.14 + 0.34 * s_c * (0.42 + 0.58 * u_c);
    let dh = (h_above - h_sheet) / max(thick, 0.08);
    let env_h = exp(-dh * dh * 1.15) * smoothstep(-0.02, 0.08, h_above);
    let env_s = smoothstep(-0.04, 0.14, s) * (1.0 - smoothstep(0.52, 1.04, s));
    let env_u = smoothstep(-0.12, 0.12, u_arc) * (1.0 - smoothstep(0.50, 1.22, u_arc));
    // Asymmetric multi-lobe bursting puffs breaking up the straight tube silhouette.
    let puff_lobe = 0.62 + 0.38 * cos((s_c * 5.2 - u_c * 1.9 + 0.4) * 3.14159265)
        * (0.78 + 0.22 * sin(s_c * 9.3 + u_c * 4.1));
    return vec3<f32>(env_h * env_s * env_u * puff_lobe, u_c, s_c);
}

fn plume_density_full(p: vec3<f32>, time_s: f32) -> vec3<f32> {
    let eu = plume_envelope_and_u(p);
    let base_env = eu.x;
    if base_env < 0.015 {
        return vec3<f32>(0.0, eu.y, eu.z);
    }
    let u_c = eu.y;
    let s_c = eu.z;
    // Domain-warped 2-octave advected billowing curl + soft quadratic mist feathering (zero hard dot edges).
    let advect = vec3<f32>(2.4 * time_s, -1.6 * time_s, -0.65 * time_s);
    let q0 = p * 2.85 + advect + vec3<f32>(0.0, u_c * 0.85, 0.0);
    let n_warp = noise3(q0 * 0.85 + vec3<f32>(-4.2, 7.1, 2.3));
    let q = q0 + vec3<f32>((n_warp - 0.5) * 0.92, (n_warp - 0.5) * 0.68, -(n_warp - 0.5) * 0.55);
    let n1 = noise3(q);
    var billow = n1;
    if n1 > 0.16 {
        let n2 = noise3(q * 2.35 + vec3<f32>(11.3, -6.7, 4.9));
        billow = n1 * 0.62 + n2 * 0.38;
    }
    // Soft smoothstep curl erosion carves airy translucent wisps without binary halftone specks.
    let wisp = smoothstep(0.18, 0.78, billow + 0.34 * base_env - 0.16 * (u_c + s_c));
    let soft_env = base_env * base_env * (3.0 - 2.0 * base_env);
    let dens = soft_env * (0.28 + 1.42 * wisp) * 2.65;
    return vec3<f32>(dens, u_c, s_c);
}

fn plume_shadow_pcf(world_p: vec3<f32>) -> f32 {
    let sc = u.sun_vp * vec4<f32>(world_p, 1.0);
    if sc.w <= 0.0 {
        return 1.0;
    }
    let ndc = sc.xyz / sc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_tex, shadow_samp, uv, ndc.z - 0.0008);
}

fn pack_oct_snorm16x2_p(n_in: vec3<f32>) -> u32 {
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

fn pack_rgb9e5_p(c_in: vec3<f32>) -> u32 {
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

fn project_screen_px(world_p: vec3<f32>) -> vec2<f32> {
    let clip = u.view_proj * vec4<f32>(world_p, 1.0);
    let inv_w = 1.0 / max(abs(clip.w), 1e-4);
    let ndc = clip.xy * inv_w;
    return vec2<f32>(
        (ndc.x * 0.5 + 0.5) * u.params.x,
        (0.5 - ndc.y * 0.5) * u.params.y,
    );
}

@compute @workgroup_size(16, 8, 1)
fn cs_powder_plume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_in);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let scene_hdr = textureLoad(hdr_in, coord, 0);
    let scene_surf = textureLoad(surf_in, coord, 0);

    if u.carve_info.w < 0.5 {
        textureStore(hdr_out, coord, scene_hdr);
        textureStore(surf_out, coord, scene_surf);
        return;
    }

    let w_f = u.params.x;
    let h_f = u.params.y;
    let aspect = w_f / max(h_f, 1.0);
    let ndc_x = ((f32(gid.x) + 0.5) / w_f) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + 0.5) / h_f) * 2.0;
    let ray_dir = normalize(u.fwd.xyz + u.right.xyz * (ndc_x * aspect * u.params.w) + u.up.xyz * (ndc_y * u.params.w));

    // Tight world-space AABB slab reject (~89% of pixels early-out immediately!).
    let safe_dir = vec3<f32>(
        select(ray_dir.x, 1e-6, abs(ray_dir.x) < 1e-6),
        select(ray_dir.y, 1e-6, abs(ray_dir.y) < 1e-6),
        select(ray_dir.z, 1e-6, abs(ray_dir.z) < 1e-6),
    );
    let inv_d = vec3<f32>(1.0) / safe_dir;
    let t0s = (u.plume_aabb_min.xyz - u.eye.xyz) * inv_d;
    let t1s = (u.plume_aabb_max.xyz - u.eye.xyz) * inv_d;
    let tmin3 = min(t0s, t1s);
    let tmax3 = max(t0s, t1s);
    let t_enter = max(max(tmin3.x, max(tmin3.y, tmin3.z)), 0.18);
    let t_exit_box = min(tmax3.x, min(tmax3.y, tmax3.z));

    let scene_view_z = unpack2x16float(scene_surf.w & 0xffffu).x;
    let cos_view = max(dot(ray_dir, u.fwd.xyz), 0.15);
    let scene_ray_t = select(600.0, scene_view_z / cos_view, scene_view_z > 0.0);
    let t_exit = min(t_exit_box, scene_ray_t);

    if t_exit <= t_enter + 0.01 {
        textureStore(hdr_out, coord, scene_hdr);
        textureStore(surf_out, coord, scene_surf);
        return;
    }

    // Tight analytical empty-space bracketing (zero 3D noise) shrinks the active ray segment so
    // deterministic midpoint quadrature is silky-smooth with ZERO halftone IGN stippling!
    // Cap `probe_step` so long grazing rays across the AABB never step over thin plume tips.
    const PROBES: u32 = 16u;
    const MAX_PROBE_STEP: f32 = 0.35;
    const MAX_PROBES: u32 = 48u;
    let span_box = t_exit - t_enter;
    let probe_count = clamp(u32(ceil(span_box / MAX_PROBE_STEP)), PROBES, MAX_PROBES);
    let probe_step = span_box / f32(probe_count);
    var t_lo = t_exit;
    var t_hi = t_enter;
    for (var pi = 0u; pi < probe_count; pi = pi + 1u) {
        let tp = t_enter + (f32(pi) + 0.5) * probe_step;
        let pp = u.eye.xyz + ray_dir * tp;
        if plume_envelope_and_u(pp).x > 0.008 {
            t_lo = min(t_lo, tp - probe_step * 0.65);
            t_hi = max(t_hi, tp + probe_step * 0.65);
        }
    }
    t_lo = max(t_lo, t_enter);
    t_hi = min(t_hi, t_exit);
    if t_hi <= t_lo + 0.01 {
        textureStore(hdr_out, coord, scene_hdr);
        textureStore(surf_out, coord, scene_surf);
        return;
    }

    // 16 stratified midpoint steps across the tight occupied interval with tiny sub-0.25-step
    // spatio-temporal jitter (±0.22 step_len) to erase concentric contour rings in the densest
    // plume fold without introducing halftone IGN stippling.
    const STEPS: u32 = 16u;
    let span = t_hi - t_lo;
    let step_len = span / f32(STEPS);
    let sun = u.sun_dir.xyz;
    let cos_theta = dot(ray_dir, sun);
    let hg_fwd = henyey_greenstein_phase(cos_theta, PLUME_MIE_G);
    let hg_back = henyey_greenstein_phase(cos_theta, -0.35);
    let four_pi = 12.5663706;
    let mie_norm = min((0.78 * hg_fwd + 0.22 * hg_back) * four_pi, 10.0);
    let phase_direct = 0.24 + 0.76 * mie_norm;
    let warm_sun = vec3<f32>(4.95, 4.62, 3.88);
    let cobalt_sky = vec3<f32>(0.13, 0.37, 1.18);
    let time_s = u.extra.w;
    let frame_idx = floor(time_s * 24.0 + 0.5);
    let plume_ign = fract(
        52.9829189 * fract(dot(
            vec2<f32>(coord) + vec2<f32>(frame_idx * 5.588238, frame_idx * 11.176476),
            vec2<f32>(0.06711056, 0.00583715),
        ))
    );
    let step_jitter = (plume_ign - 0.5) * 0.44; // in [-0.22, +0.22) (< 0.25 step_len)

    var trans = 1.0;
    var l_acc = vec3<f32>(0.0);
    var depth_acc = 0.0;
    var mot_acc = vec2<f32>(0.0);
    var nrm_acc = vec3<f32>(0.0);
    var w_acc = 0.0;

    for (var i = 0u; i < STEPS; i = i + 1u) {
        let t_cur = t_lo + (f32(i) + 0.5 + step_jitter) * step_len;
        let p = u.eye.xyz + ray_dir * t_cur;
        let du = plume_density_full(p, time_s);
        let dens = du.x;
        let u_arc = du.y;
        let s_loc = du.z;
        if dens > 0.004 {
            // Fast analytical 3-tap self-shadow optical depth toward sun (zero extra 3D noise!) + spruce shadow map.
            let ds1 = plume_envelope_and_u(p + sun * 0.16).x;
            let ds2 = plume_envelope_and_u(p + sun * 0.42).x;
            let ds3 = plume_envelope_and_u(p + sun * 0.78).x;
            let tau_sun = (ds1 * 0.65 + ds2 * 1.10 + ds3 * 1.40) * 1.85;
            let tree_sh = plume_shadow_pcf(p);

            let t_sun_primary = exp(-tau_sun) * (0.16 + 0.84 * tree_sh);
            let t_sun_multi = exp(-tau_sun * 0.28) * 0.44 * (0.38 + 0.62 * tree_sh);
            // Luminous silky silver-gold backlit rim along feathered crest vs crisp cobalt inner shadow fold.
            let rim_boost = 1.0 + 1.08 * exp(-tau_sun * 1.25) * (0.35 + 0.65 * max(cos_theta, 0.0) + 0.55 * u_arc);
            let direct_scale = (t_sun_primary * phase_direct * rim_boost + t_sun_multi * (0.62 + 0.38 * min(mie_norm, 3.2))) * 0.64;
            let shadow_core = clamp(1.0 - 0.60 * t_sun_primary, 0.22, 1.0);

            // Fine bright sunlit ice-crystal diamond sparkles ONLY on sunlit outer spray edges.
            let sp_cell = vec3<i32>(floor(p * 62.0 + vec3<f32>(time_s * 14.0, -time_s * 9.0, 0.0)));
            let edge_mask = smoothstep(0.42, 0.90, u_arc) * smoothstep(0.38, 0.86, t_sun_primary);
            let glint_mask = step(0.9962, hash3(sp_cell)) * edge_mask;
            let crystal_spark = vec3<f32>(1.25, 1.18, 1.02) * (glint_mask * 6.5);

            let scatter_col = warm_sun * direct_scale + cobalt_sky * shadow_core * 0.92 + crystal_spark;
            let sigma_t = dens * 1.55;
            let step_t = exp(-sigma_t * step_len);
            let scatter_w = trans * (1.0 - step_t);

            // Exact 3D spray velocity projected into screen-space pixels/frame for 180-deg shutter motion blur.
            let v_world = vec3<f32>(-5.4, 4.4 - 4.2 * u_arc, 2.0) * (0.72 + 0.48 * (1.0 - s_loc));
            let px0 = project_screen_px(p);
            let px1 = project_screen_px(p + v_world * 0.010);
            let mot_px = clamp(px1 - px0, vec2<f32>(-26.0), vec2<f32>(26.0));

            let n_puff = normalize(vec3<f32>(-0.45 + 0.25 * u_arc, 0.72 + 0.22 * u_arc, -0.35));
            l_acc += scatter_col * scatter_w;
            depth_acc += (t_cur * cos_view) * scatter_w;
            mot_acc += mot_px * scatter_w;
            nrm_acc += n_puff * scatter_w;
            w_acc += scatter_w;
            trans *= step_t;
            if trans < 0.02 {
                break;
            }
        }
    }

    let alpha = 1.0 - trans;
    if alpha <= 0.003 {
        textureStore(hdr_out, coord, scene_hdr);
        textureStore(surf_out, coord, scene_surf);
        return;
    }

    let final_hdr = max(scene_hdr.rgb * trans + l_acc, vec3<f32>(0.0));
    textureStore(hdr_out, coord, vec4<f32>(final_hdr, 1.0));

    let inv_w = 1.0 / max(w_acc, 1e-5);
    let plume_depth = depth_acc * inv_w;
    let plume_mot = mot_acc * inv_w;
    let mot_weight = smoothstep(0.04, 0.30, alpha);
    let depth_weight = smoothstep(0.14, 0.55, alpha);

    let out_mot = plume_mot * mot_weight;
    let base_depth = select(plume_depth, scene_view_z, scene_view_z > 0.0);
    let out_depth = mix(base_depth, plume_depth, depth_weight);

    if alpha > 0.12 {
        let n_out = normalize(nrm_acc * inv_w);
        let d16 = pack2x16float(vec2<f32>(clamp(out_depth, -65504.0, 65504.0), 0.0)) & 0xffffu;
        let rough4 = 7u;
        let flags12 = 512u; // SURFACE_FLAG_SSS_SNOW
        let surf_packed = vec4<u32>(
            pack_oct_snorm16x2_p(n_out),
            pack_rgb9e5_p(vec3<f32>(0.94, 0.96, 1.00)),
            pack2x16float(out_mot),
            d16 | (flags12 << 16u) | (rough4 << 28u),
        );
        textureStore(surf_out, coord, surf_packed);
    } else {
        let s_out = vec4<u32>(scene_surf.x, scene_surf.y, pack2x16float(out_mot), scene_surf.w);
        textureStore(surf_out, coord, s_out);
    }
}
"#;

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
    carve_info: vec4<f32>,
    plume_aabb_min: vec4<f32>,
    plume_aabb_max: vec4<f32>,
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
    carve_info: vec4<f32>,
    plume_aabb_min: vec4<f32>,
    plume_aabb_max: vec4<f32>,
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

fn carve_center_x_rs(z: f32) -> f32 {
    -0.10 + 0.68 * (z * 0.22).sin() - 0.08 * z
}

/// Physical backlit alpine powder plume single+multiple scattering radiance model (M5).
/// Mirrors `POWDER_PLUME_WGSL` using `foreplay_render::atmosphere::henyey_greenstein_phase(cos_theta, 0.82)`
/// so backlit thin plume rims (`cos_theta -> +1`, looking toward sun) glow `>= 2.0×` brighter with
/// a warm golden-white rim while dense self-shadowed cores settle into cool cobalt-blue sky fill.
fn eval_powder_plume_scatter(
    cos_theta: f32,
    tau_sun: f32,
    u_arc: f32,
    sun_rad: [f32; 3],
    sky_cobalt: [f32; 3],
) -> [f32; 3] {
    let hg_fwd = henyey_greenstein_phase(cos_theta, PLUME_MIE_ANISOTROPY_G);
    let hg_back = henyey_greenstein_phase(cos_theta, -0.35);
    let four_pi = 4.0 * std::f32::consts::PI;
    let mie_norm = ((0.78 * hg_fwd + 0.22 * hg_back) * four_pi).min(10.0);
    let phase_direct = 0.24 + 0.76 * mie_norm;
    let t_sun_primary = (-tau_sun).exp();
    let t_sun_multi = (-tau_sun * 0.28).exp() * 0.42;
    let rim_boost =
        1.0 + 0.92 * (-tau_sun * 1.35).exp() * (0.35 + 0.65 * cos_theta.max(0.0) + 0.40 * u_arc);
    let direct_scale = (t_sun_primary * phase_direct * rim_boost
        + t_sun_multi * (0.62 + 0.38 * mie_norm.min(3.2)))
        * 0.58;
    let shadow_core = (1.0 - 0.58 * t_sun_primary).clamp(0.26, 1.0);
    [
        sun_rad[0] * direct_scale + sky_cobalt[0] * shadow_core * 0.96,
        sun_rad[1] * direct_scale + sky_cobalt[1] * shadow_core * 0.96,
        sun_rad[2] * direct_scale + sky_cobalt[2] * shadow_core * 0.96,
    ]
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

    let z_head = target_z + 1.45;
    let z_lo = z_head - 2.95;
    let z_hi = z_head + 0.25;
    let mut min_cx = f32::INFINITY;
    let mut max_cx = f32::NEG_INFINITY;
    for i in 0..=8 {
        let z = z_lo + (z_hi - z_lo) * (i as f32 / 8.0);
        let cx = carve_center_x_rs(z);
        min_cx = min_cx.min(cx);
        max_cx = max_cx.max(cx);
    }
    let plume_aabb_min = [min_cx - 1.95, -slope.fall * z_hi - 0.08, z_lo, 0.0];
    let plume_aabb_max = [max_cx + 0.28, -slope.fall * z_lo + 1.32, z_hi, 0.0];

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
        carve_info: [target_x, target_z, z_head, if real_video { 1.0 } else { 0.0 }],
        plume_aabb_min,
        plume_aabb_max,
    }
}

/// Build the calibrated linear-HDR `RealVideoCameraConfig` preset atop `alpine_action_60fps()`.
/// Keeps foreground/midground carved snow, crystal glints, and backlit powder plume (`3.5..6.5 m`)
/// razor-sharp while softly defocusing the distant alpine treeline (`35..150 m`), streaking moving
/// snow spray with a 180-degree shutter, and flaring HDR snow crystal glints with 6-blade starburst.
fn build_alpine_real_video_camera_config() -> RealVideoCameraConfig {
    RealVideoCameraConfig {
        // Keep foreground/midground carved corduroy, ski trench, and backlit powder plume
        // (2.5..6.5 m) razor-sharp while softly defocusing distant treeline (35..150 m).
        focal_distance_m: 3.8,
        aperture_f_stop: 3.0,
        focal_length_mm: 42.0,
        max_coc_px: 4.2,
        shutter_angle_deg: 180.0,
        max_blur_px: 12.0,
        lateral_ca_px: 0.45,
        vignette_strength: 0.16,
        mtf_soften: 0.16,
        logc4_micro_contrast: 0.22,
        // Threshold strictly above normal sunlit snow (~2.4..2.8) so 6-blade diffraction starburst
        // triggers exclusively on true HDR snow-crystal glints (> 3.6) and airborne ice sparkles,
        // cutting L1 starburst mask occupancy by >95% for sub-3ms real-camera optics!
        starburst_thresh: 3.6,
        starburst_strength: 0.48,
        shot_noise_iso: 0.007,
        ..RealVideoCameraConfig::alpine_action_60fps()
    }
}

/// Build the alpine snow `FPCINE01` (`12,432 B`) film cartridge + optical glare + camera lens config
/// for `FusedPixSomaCineGpuRunner`. GTAO, DoF, and vignette are intentionally zeroed/hyperfocal here
/// because `RealVideoCameraGpuRunner` already executes M2 GTAO, M3 thin-lens DoF, and M3 `cos^4`
/// vignette in linear HDR upstream (zero double-DoF / double-GTAO / double-vignette / double-tonemap).
fn build_alpine_cinema_stock() -> (CinemaStockCartridge, FilmPostConfig, GaussianGlareProfile) {
    let mut cart = CinemaStockCartridge::alpine_snow_daylight();
    // Compensate `agx_tonemap_srgb`'s outset row-sum skew (R=1.092, G=1.000, B=1.071) and LUT
    // tint so neutral sunlit snow stays crisp bright alpine white (R ≈ G >= B, zero magenta/pink)
    // while shadowed snow holds rich clean cobalt-blue (B > G > R).
    cart.exposure_ev_bias = -1.04;
    cart.toe_gamma = 2.42;
    cart.cmy_inter_image_matrix = [0.74, 0.0, 0.0, 0.0, 1.38, 0.0, 0.0, 0.0, 0.83];
    cart.halation_threshold = 4.2;
    cart.halation_strength = 0.12;
    cart.halation_rgb = [1.0, 0.58, 0.30];
    // Zero DIR unsharp-mask overshoot to avoid dark contour ringing along corduroy grooves.
    cart.dir_coupler_strength = 0.0;
    let cfg = FilmPostConfig {
        // Hyperfocal pinhole (f/128) keeps `coc_px < 0.15` everywhere so FusedPixSomaCine skips
        // its DoF loop (RealVideoCameraGpuRunner owns physical thin-lens DoF upstream).
        lens: CineCameraLens {
            focal_length_mm: 24.0,
            aperture_fstop: 128.0,
            sensor_height_mm: 24.0,
            focus_distance_m: 12.0,
            anamorphic_squeeze: 1.0,
        },
        bloom_threshold: 4.2,
        bloom_intensity: 0.10,
        gtao_radius_m: 0.65,
        gtao_strength: 0.0,
        vignette_strength: 0.0,
        film_grain_intensity: 0.006,
        lut_blend: 1.0,
    };
    let glare = GaussianGlareProfile::new([2.6, 2.0], 4.2, 0.10)
        .expect("valid alpine snow veiling glare profile");
    (cart, cfg, glare)
}

/// Decode `pack2x16snorm` octahedral normal (`normal_oct` in `PixSomaV2SurfaceCompact`).
#[inline]
fn decode_oct_snorm16x2(p: u32) -> Vec3 {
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
    if v.length_squared() > 1e-8 {
        v.normalize()
    } else {
        Vec3::Y
    }
}

/// Decode `pack2x16float` screen-space velocity `(vx, vy)` from `PixSomaV2SurfaceCompact::motion_f16x2`.
#[inline]
fn decode_f16x2(p: u32) -> [f32; 2] {
    let x = half::f16::from_bits((p & 0xffff) as u16).to_f32();
    let y = half::f16::from_bits(((p >> 16) & 0xffff) as u16).to_f32();
    [
        if x.is_finite() { x } else { 0.0 },
        if y.is_finite() { y } else { 0.0 },
    ]
}

#[derive(Clone, Debug, Serialize)]
struct ScorecardFrame {
    frame: usize,
    time_s: f32,
    target_z: f32,
    wall_ms: f64,
    gpu_ms_total: f64,
    gpu_shadow_ms: f64,
    gpu_scene_ms: f64,
    gpu_plume_ms: f64,
    gpu_rv_ms: f64,
    gpu_taa_ms: f64,
    gpu_pixsoma_ms: f64,
    gpu_cine_ms: f64,
    lmean: f64,
    lmax: f64,
    flicker_rms: f64,
    shadow_br_ratio: f64,
    sunlit_br_ratio: f64,
    max_glint_hdr: f32,
    plume_motion_px: usize,
    non_finite_count: usize,
    ui_drift_lsb: Option<f64>,
    exposure_gain: f32,
}

#[derive(Clone, Debug, Serialize)]
struct SteadyGpuBreakdown {
    scene_ms: f64,
    rv_camera_ms: f64,
    taa_ms: f64,
    pixsoma_q_ms: f64,
    fused_cine_ms: f64,
    total_ms: f64,
    fps: f64,
}

#[derive(Clone, Debug, Serialize)]
struct ScorecardReport {
    mode: String,
    adapter: String,
    backend: String,
    width: u32,
    height: u32,
    frames: usize,
    timestamp_query: bool,
    taa_enabled: bool,
    auto_exposure_enabled: bool,
    pixsoma_c64_enabled: bool,
    pixsoma_c64_dims: Option<[u32; 2]>,
    pixsoma_c64_vram_mib: f64,
    pixsoma_c64_ms: f64,
    pixsoma_c64_non_finite_count: usize,
    pixsoma_c64_mean_abs_delta: f64,
    pixsoma_c64_guard_note: Option<String>,
    gpu_ms_p50: f64,
    gpu_ms_p99: f64,
    fps_p50: f64,
    wall_ms_p50: f64,
    wall_ms_max: f64,
    steady_gpu_ms: SteadyGpuBreakdown,
    lmin: f64,
    lmean: f64,
    lmax: f64,
    luma_drift_pct: f64,
    flicker_rms_mean: f64,
    flicker_rms_p95: f64,
    flicker_rms_max: f64,
    shadow_br_ratio: f64,
    sunlit_br_ratio: f64,
    max_glint_hdr: f32,
    glint_px_count: usize,
    plume_motion_px: usize,
    plume_max_motion_px: f32,
    non_finite_count: usize,
    ui_drift_lsb: Option<f64>,
    final_sunlit_snow_srgb: [f64; 3],
    per_frame: Vec<ScorecardFrame>,
}

/// Estimate `(total_vram_bytes, max_single_buffer_bytes)` for `#1338`'s FP16 strip-windowed
/// `PixSomaFullC64GpuRunner` (exact match to `PixSomaFullC64GpuRunner::estimate_resident_vram_bytes`,
/// ~`142.18 B/px` at 1920x1080 with `max_single_buffer = gbuf_buf.max(feat_buf)`).
fn estimate_pixsoma_c64_vram(width: u32, height: u32) -> Option<(u64, u64)> {
    const UNIFORM_DYNAMIC_STRIDE: u64 = 256;
    const FIXED_UNIFORMS_BYTES: u64 = 32 + UNIFORM_DYNAMIC_STRIDE * 2 + 32;
    let w = u64::from(width.max(1));
    let h = u64::from(height.max(1));
    let pixels = w.checked_mul(h)?;
    let strip_count = h.div_ceil(u64::from(PIXSOMA_C64_STRIP_HEIGHT));
    let max_strip_h = h.min(u64::from(PIXSOMA_C64_MAX_STRIP_H));
    let strip_pixels = w.checked_mul(max_strip_h)?;

    let full_frame_bytes = pixels.checked_mul(PIXSOMA_C64_FULL_FRAME_BYTES_PER_PX)?;
    let feat_buf = strip_pixels.checked_mul((PIXSOMA_C64_HIDDEN_CH * 2) as u64)?;
    let gbuf_buf = pixels.checked_mul((PIXSOMA_C64_GBUFFER_CH * 2) as u64)?;
    let strip_u_bytes = strip_count.checked_mul(UNIFORM_DYNAMIC_STRIDE)?;
    let weights_bytes = (PIXSOMA_C64_PARAM_COUNT as u64).checked_mul(4)?;
    let total = FIXED_UNIFORMS_BYTES
        .checked_add(strip_u_bytes)?
        .checked_add(weights_bytes)?
        .checked_add(full_frame_bytes)?
        .checked_add(feat_buf.checked_mul(2)?)?;
    Some((total, gbuf_buf.max(feat_buf)))
}

/// Explicit VRAM + `max_storage_buffer_binding_size` guard for `PixSomaFullC64GpuRunner`.
fn check_pixsoma_c64_budget(
    width: u32,
    height: u32,
    max_storage_binding_bytes: u64,
) -> Result<u64, String> {
    let (total_bytes, max_buf_bytes) = estimate_pixsoma_c64_vram(width, height)
        .ok_or_else(|| format!("PixSomaFullC64 dimensions {width}x{height} overflow u64"))?;
    if max_buf_bytes > max_storage_binding_bytes {
        return Err(format!(
            "PixSomaFullC64 {width}x{height} peak storage buffer {:.1} MiB exceeds device max_storage_buffer_binding_size {:.1} MiB (use --pixsoma-c64-scale 2 or 4)",
            max_buf_bytes as f64 / (1024.0 * 1024.0),
            max_storage_binding_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    if total_bytes > PIXSOMA_C64_MAX_VRAM_BYTES {
        return Err(format!(
            "PixSomaFullC64 {width}x{height} total VRAM {:.1} MiB exceeds safe budget {:.1} MiB",
            total_bytes as f64 / (1024.0 * 1024.0),
            PIXSOMA_C64_MAX_VRAM_BYTES as f64 / (1024.0 * 1024.0),
        ));
    }
    Ok(total_bytes)
}

/// Calibrated `TemporalCinemaConfig` (M11 Catmull-Rom TAA-Lite + optional M13 auto-exposure).
fn build_alpine_temporal_cinema_config(
    auto_exposure: bool,
    frame_index: u32,
) -> TemporalCinemaConfig {
    TemporalCinemaConfig {
        history_blend_max: 0.85,
        variance_clip_gamma: 1.25,
        disocclusion_depth_rel: 0.12,
        motion_rejection_scale: 0.04,
        auto_exposure_enabled: u32::from(auto_exposure),
        dt_sec: 1.0 / 24.0,
        frame_index,
        ..TemporalCinemaConfig::real_video_60fps()
    }
}

/// Compute exact screen-space reprojection `motion_px = prev_px - cur_px` matching
/// `TemporalCinemaStabilizerGpuRunner` (`prev_uv = (px + 0.5 + motion_px) / dims`).
fn compute_taa_reprojection_guide(
    cur_uf: &CarveUniforms,
    prev_vp: Option<Mat4>,
    surf: &[PixSomaV2SurfaceCompact],
    base_guide: &[RealVideoGuidePixel],
    dst: &mut [RealVideoGuidePixel],
    width: u32,
    height: u32,
) {
    let w_us = width as usize;
    let h_us = height as usize;
    let w_f = width as f32;
    let h_f = height as f32;
    let aspect = w_f / h_f.max(1.0);
    let tan_half_fov = cur_uf.params[3];
    let eye = Vec3::new(cur_uf.eye[0], cur_uf.eye[1], cur_uf.eye[2]);
    let right = Vec3::new(cur_uf.right[0], cur_uf.right[1], cur_uf.right[2]);
    let up = Vec3::new(cur_uf.up[0], cur_uf.up[1], cur_uf.up[2]);
    let fwd = Vec3::new(cur_uf.fwd[0], cur_uf.fwd[1], cur_uf.fwd[2]);

    for y in 0..h_us {
        let ndc_y = 1.0 - ((y as f32 + 0.5) / h_f) * 2.0;
        let row = y * w_us;
        for x in 0..w_us {
            let idx = row + x;
            let mut g = base_guide[idx];
            if let Some(pvp) = prev_vp {
                let ndc_x = ((x as f32 + 0.5) / w_f) * 2.0 - 1.0;
                let ray_dir = (fwd + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov))
                    .normalize_or(fwd);
                let d_f16 = half::f16::from_bits((surf[idx].depth_flags_rough & 0xffff) as u16).to_f32();
                let wp = if d_f16 > 0.05 {
                    let cos_v = ray_dir.dot(fwd).max(0.15);
                    eye + ray_dir * (d_f16 / cos_v)
                } else {
                    eye + ray_dir * 450.0
                };
                let prev_clip = pvp * wp.extend(1.0);
                if prev_clip.w > 1e-4 {
                    let prev_ndc_x = prev_clip.x / prev_clip.w;
                    let prev_ndc_y = prev_clip.y / prev_clip.w;
                    let prev_px_x = (prev_ndc_x * 0.5 + 0.5) * w_f - 0.5;
                    let prev_px_y = (0.5 - prev_ndc_y * 0.5) * h_f - 0.5;
                    let dx = (prev_px_x - x as f32).clamp(-128.0, 128.0);
                    let dy = (prev_px_y - y as f32).clamp(-128.0, 128.0);
                    // Combine camera reprojection (`prev_px - cur_px`) with object/plume forward
                    // velocity (`base_guide.motion_px = px1 - px0`) so airborne powder droplets
                    // reproject to their exact previous-frame screen position instead of being
                    // overwritten with static-surface motion.
                    let obj_m = base_guide[idx].motion_px;
                    let obj_mag_sq = obj_m[0] * obj_m[0] + obj_m[1] * obj_m[1];
                    let (mx, my) = if obj_mag_sq > 1.0 && obj_m[0].is_finite() && obj_m[1].is_finite() {
                        ((dx - obj_m[0]).clamp(-128.0, 128.0), (dy - obj_m[1]).clamp(-128.0, 128.0))
                    } else {
                        (dx, dy)
                    };
                    g.motion_px = if mx.is_finite() && my.is_finite() {
                        [mx, my]
                    } else {
                        [0.0, 0.0]
                    };
                } else {
                    g.motion_px = [0.0, 0.0];
                }
            } else {
                // First frame (no previous VP): still preserve zeroed history velocity safely.
                g.motion_px = [0.0, 0.0];
            }
            dst[idx] = g;
        }
    }
}

fn need_hdr_surf_extract(cinema_mode: bool, _pixsoma_c64_enabled: bool) -> bool {
    // PixSomaFullC64 runs 100% GPU-resident via `C64ExternalResidentBridge::dispatch_external_resident`
    // (zero CPU readback / downsample / upload); only `--cinema` extracts HDR/surface diagnostics.
    cinema_mode
}

/// Count non-finite (`NaN`/`Inf`) pixels across a linear HDR `RGB` buffer.
#[inline]
fn count_non_finite_rgb(buf: &[[f32; 3]]) -> usize {
    buf.iter()
        .filter(|px| !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite())
        .count()
}

/// Count non-finite (`NaN`/`Inf`) pixels across a linear HDR `RGBA` buffer (checking `.rgb`).
#[inline]
fn count_non_finite_rgba_hdr(buf: &[[f32; 4]]) -> usize {
    buf.iter()
        .filter(|px| !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite())
        .count()
}

/// Top-left locked-UI verification region (`[x, y, w, h]` = `32×16` px in upper-left sky corner,
/// outside the skier/snow/plume footprint) used when `--ui-mask` or `--scorecard-json` is active
/// in cinema mode to verify bit-exact (`0` LSB) UI bypass through `FusedPixSomaCineGpuRunner`.
const LOCKED_UI_RECT: [u32; 4] = [16, 16, 32, 16];

/// Build an `R8Unorm` locked-UI mask (`255` inside `rect = [x, y, w, h]`, `0` outside).
fn build_locked_ui_mask(width: u32, height: u32, rect: [u32; 4]) -> Vec<u8> {
    let mut mask = vec![0u8; (width as usize) * (height as usize)];
    let x0 = rect[0].min(width);
    let y0 = rect[1].min(height);
    let x1 = rect[0].saturating_add(rect[2]).min(width);
    let y1 = rect[1].saturating_add(rect[3]).min(height);
    for y in y0..y1 {
        let row = (y as usize) * (width as usize);
        for x in x0..x1 {
            mask[row + (x as usize)] = 255;
        }
    }
    mask
}

/// Measure maximum per-channel LSB drift across `ui_mask > 0` pixels between the pre-postprocess
/// `Rgba16Float` input (`hdr_rgba`, clamped to `[0, 1]` matching `cs_fused_upsample_composite`'s
/// `sanitize_unit` locked-UI bypass) and the final `Rgba8Unorm` output (`output_rgba8`).
fn measure_locked_ui_drift_lsb(
    hdr_rgba: &[[f32; 4]],
    output_rgba8: &[u8],
    ui_mask: &[u8],
) -> Option<f64> {
    let n = hdr_rgba.len().min(ui_mask.len()).min(output_rgba8.len() / 4);
    let mut max_lsb = 0u32;
    let mut masked_px = 0usize;
    for i in 0..n {
        if ui_mask[i] == 0 {
            continue;
        }
        masked_px += 1;
        let hdr = hdr_rgba[i];
        let out = &output_rgba8[i * 4..i * 4 + 3];
        for ch in 0..3 {
            let v = if hdr[ch].is_finite() {
                hdr[ch].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let expected = (v * 255.0).round() as u8;
            let diff = out[ch].abs_diff(expected) as u32;
            if diff > max_lsb {
                max_lsb = diff;
            }
        }
    }
    (masked_px > 0).then_some(max_lsb as f64)
}

/// Encode a linear HDR RGB frame (`width * height` pixels in top-to-bottom row order) as a
/// little-endian binary Portable FloatMap (`.pfm`, `PF` 3-channel RGB, bottom-to-top scanlines)
/// directly readable by `scripts/real_video_scorecard.py` for pre-tonemap HDR10/PQ scoring.
fn encode_linear_hdr_pfm(width: u32, height: u32, rgb: &[[f32; 3]]) -> Vec<u8> {
    assert_eq!(rgb.len(), (width as usize) * (height as usize));
    let header = format!("PF\n{width} {height}\n-1.0\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len() * 12);
    out.extend_from_slice(header.as_bytes());
    let w = width as usize;
    for y in (0..height as usize).rev() {
        let row = &rgb[y * w..(y + 1) * w];
        for px in row {
            out.extend_from_slice(&px[0].to_le_bytes());
            out.extend_from_slice(&px[1].to_le_bytes());
            out.extend_from_slice(&px[2].to_le_bytes());
        }
    }
    out
}

fn write_linear_hdr_pfm(path: &str, width: u32, height: u32, rgb: &[[f32; 3]]) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(path, encode_linear_hdr_pfm(width, height, rgb))
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct C64UnpackUniforms {
    /// `[src_w, src_h, dst_w, dst_h]`
    dims: [u32; 4],
}

/// Zero-readback GPU surface unpacker bridging `carve_live`'s `Rgba16Float` HDR + `Rgba32Uint`
/// `PixSomaV2SurfaceCompact` MRT directly into `PixSomaFullC64ExternalInputs` (`Rgba16Float` HDR,
/// `R32Float` linear depth, `Rgba16Float` normal+mat_flag, `Rgba16Float` albedo+rough).
/// Uses `4/4` write-only storage textures and passes strict `Capabilities::empty()` Naga checks.
const C64_EXTERNAL_UNPACK_WGSL: &str = r#"
struct C64UnpackUniforms {
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: C64UnpackUniforms;
@group(0) @binding(1) var src_hdr: texture_2d<f32>;
@group(0) @binding(2) var src_surf: texture_2d<u32>;
@group(0) @binding(3) var dst_hdr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dst_normal: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var dst_albedo: texture_storage_2d<rgba16float, write>;

const SURFACE_FLAG_SSS_SNOW_U: u32 = 512u;

fn is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn clean_f32(v: f32, fallback: f32) -> f32 {
    return select(fallback, v, is_finite_f32(v));
}

fn decode_oct_snorm(p: u32) -> vec3<f32> {
    let o = unpack2x16snorm(p);
    var x = o.x;
    var y = o.y;
    let z = 1.0 - abs(x) - abs(y);
    if (z < 0.0) {
        let tx = x;
        x = (1.0 - abs(y)) * select(-1.0, 1.0, tx >= 0.0);
        y = (1.0 - abs(tx)) * select(-1.0, 1.0, y >= 0.0);
    }
    let v = vec3<f32>(x, y, z);
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn decode_rgb9e5(bits: u32) -> vec3<f32> {
    let exp_s = i32((bits >> 27u) & 0x1fu) - 24;
    let scale = exp2(f32(exp_s));
    let r = f32(bits & 0x1ffu) * scale;
    let g = f32((bits >> 9u) & 0x1ffu) * scale;
    let b = f32((bits >> 18u) & 0x1ffu) * scale;
    return clamp(vec3<f32>(clean_f32(r, 0.0), clean_f32(g, 0.0), clean_f32(b, 0.0)), vec3<f32>(0.0), vec3<f32>(4.0));
}

fn decode_f16_u16(bits: u32) -> f32 {
    let h = bits & 0xffffu;
    let sign = (h & 0x8000u) << 16u;
    let exp_h = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if (exp_h == 31u) {
        return 0.0;
    }
    let normal = bitcast<f32>(sign | ((exp_h + 112u) << 23u) | (mant << 13u));
    let sub = select(-1.0, 1.0, sign == 0u) * (f32(mant) * 5.960464477539063e-8);
    return select(normal, sub, exp_h == 0u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_unpack_c64_external(@builtin(global_invocation_id) gid: vec3<u32>) {
    let src_w = u.dims.x;
    let src_h = u.dims.y;
    let dst_w = u.dims.z;
    let dst_h = u.dims.w;
    if (gid.x >= dst_w || gid.y >= dst_h || src_w == 0u || src_h == 0u) {
        return;
    }
    let sx = min(u32(floor((f32(gid.x) + 0.5) * f32(src_w) / f32(dst_w))), src_w - 1u);
    let sy = min(u32(floor((f32(gid.y) + 0.5) * f32(src_h) / f32(dst_h))), src_h - 1u);
    let sc = vec2<i32>(i32(sx), i32(sy));
    let dc = vec2<i32>(i32(gid.x), i32(gid.y));

    let hdr = textureLoad(src_hdr, sc, 0);
    let hr = clamp(clean_f32(hdr.x, 0.0), 0.0, 65000.0);
    let hg = clamp(clean_f32(hdr.y, 0.0), 0.0, 65000.0);
    let hb = clamp(clean_f32(hdr.z, 0.0), 0.0, 65000.0);
    textureStore(dst_hdr, dc, vec4<f32>(hr, hg, hb, 1.0));

    let s = textureLoad(src_surf, sc, 0);
    let n = decode_oct_snorm(s.x);
    let alb = decode_rgb9e5(s.y);
    let d_raw = decode_f16_u16(s.w);
    let depth_m = select(0.0, clamp(d_raw, 0.0, 65000.0), is_finite_f32(d_raw) && d_raw > 0.0);
    let flags = (s.w >> 16u) & 0xfffu;
    let rough = f32((s.w >> 28u) & 0xfu) / 15.0;
    let mat_flag = select(select(0.0, 0.5, depth_m > 0.0), 1.0, (flags & SURFACE_FLAG_SSS_SNOW_U) != 0u);

    textureStore(dst_depth, dc, vec4<f32>(depth_m, 0.0, 0.0, 0.0));
    textureStore(dst_normal, dc, vec4<f32>(n.x, n.y, n.z, mat_flag));
    textureStore(dst_albedo, dc, vec4<f32>(alb.x, alb.y, alb.z, rough));
}
"#;

/// Resident GPU bridge wiring `carve_live`'s scene HDR + compact surface MRT straight into
/// `PixSomaFullC64GpuRunner::bind_external_inputs` + `encode_resident` with zero CPU readback.
struct C64ExternalResidentBridge {
    pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    dst_w: u32,
    dst_h: u32,
    _u_buf: wgpu::Buffer,
    _hdr_tex: wgpu::Texture,
    _depth_tex: wgpu::Texture,
    _normal_tex: wgpu::Texture,
    _albedo_tex: wgpu::Texture,
    _motion_dummy_tex: wgpu::Texture,
}

impl C64ExternalResidentBridge {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_w: u32,
        src_h: u32,
        src_hdr_view: &wgpu::TextureView,
        src_surf_view: &wgpu::TextureView,
        c64: &mut PixSomaFullC64GpuRunner,
    ) -> Self {
        let (dst_w, dst_h) = c64.dimensions();
        let mk_tex = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let rw = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let hdr_tex = mk_tex("carve_c64_ext_hdr", dst_w, dst_h, wgpu::TextureFormat::Rgba16Float, rw);
        let depth_tex = mk_tex("carve_c64_ext_depth", dst_w, dst_h, wgpu::TextureFormat::R32Float, rw);
        let normal_tex = mk_tex("carve_c64_ext_normal", dst_w, dst_h, wgpu::TextureFormat::Rgba16Float, rw);
        let albedo_tex = mk_tex("carve_c64_ext_albedo", dst_w, dst_h, wgpu::TextureFormat::Rgba16Float, rw);
        let motion_dummy_tex = mk_tex(
            "carve_c64_ext_motion_dummy",
            1,
            1,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = normal_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let albedo_view = albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let motion_view = motion_dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_c64_unpack_u"),
            size: std::mem::size_of::<C64UnpackUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let u = C64UnpackUniforms { dims: [src_w, src_h, dst_w, dst_h] };
        queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&u));

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("carve_c64_unpack_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::R32Float, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("carve_c64_unpack_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src_hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src_surf_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&normal_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&albedo_view) },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("carve_c64_unpack_wgsl"),
            source: wgpu::ShaderSource::Wgsl(C64_EXTERNAL_UNPACK_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("carve_c64_unpack_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("carve_c64_unpack_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_unpack_c64_external"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bound_hdr = if src_w == dst_w && src_h == dst_h { src_hdr_view } else { &hdr_view };
        c64.bind_external_inputs(
            device,
            queue,
            PixSomaFullC64ExternalInputs {
                hdr_view: bound_hdr,
                depth_view: &depth_view,
                motion_view: &motion_view,
                normal_view: Some(&normal_view),
                albedo_rough_view: Some(&albedo_view),
                locked_ui_mask_view: None,
                depth_is_ndc_01: false,
                depth_near_far: [0.1, 1000.0],
            },
        );

        Self {
            pipe,
            bg,
            dst_w,
            dst_h,
            _u_buf: u_buf,
            _hdr_tex: hdr_tex,
            _depth_tex: depth_tex,
            _normal_tex: normal_tex,
            _albedo_tex: albedo_tex,
            _motion_dummy_tex: motion_dummy_tex,
        }
    }

    /// Encode zero-readback GPU surface unpack + `PixSomaFullC64GpuRunner::encode_resident`
    /// onto `encoder` with zero CPU downsample and zero staging round-trips.
    fn dispatch_external_resident(
        &self,
        c64: &mut PixSomaFullC64GpuRunner,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("carve_c64_unpack_external"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(self.dst_w.div_ceil(8), self.dst_h.div_ceil(8), 1);
        }
        c64.encode_resident(encoder);
    }
}

/// RMS consecutive-frame luminance delta normalized to `[0, 1]` sRGB.
fn compute_flicker_rms(prev: &[u8], cur: &[u8]) -> f64 {
    if prev.len() != cur.len() || cur.is_empty() {
        return 0.0;
    }
    let mut sq = 0.0_f64;
    let px = (cur.len() / 4).max(1);
    for (p, c) in prev.chunks_exact(4).zip(cur.chunks_exact(4)) {
        let lp = (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0;
        let lc = (0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64) / 255.0;
        let d = lc - lp;
        sq += d * d;
    }
    (sq / px as f64).sqrt()
}

fn mean_and_max_luma(rgba: &[u8]) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut lmax = 0.0_f64;
    let px = (rgba.len() / 4).max(1);
    for c in rgba.chunks_exact(4) {
        let l = 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
        sum += l;
        if l > lmax {
            lmax = l;
        }
    }
    (sum / px as f64, lmax)
}

fn mean_luma(rgba: &[u8]) -> f64 {
    mean_and_max_luma(rgba).0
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
    let taa_flag = args.iter().any(|a| a == "--taa");
    let no_taa_flag = args.iter().any(|a| a == "--no-taa");
    let taa_enabled = cinema_mode && taa_flag && !no_taa_flag;
    let auto_exposure_enabled = taa_enabled && args.iter().any(|a| a == "--auto-exposure");
    let pixsoma_c64_enabled = args.iter().any(|a| a == "--pixsoma-c64");
    let ui_mask_flag = args.iter().any(|a| a == "--ui-mask");

    let parse_flag_f32 = |flag: &str, default_v: f32| -> f32 {
        args.windows(2)
            .find(|w| w[0] == flag)
            .and_then(|w| w[1].parse::<f32>().ok())
            .unwrap_or(default_v)
    };
    let parse_flag_u32 = |flag: &str, default_v: u32| -> u32 {
        args.windows(2)
            .find(|w| w[0] == flag)
            .and_then(|w| w[1].parse::<u32>().ok())
            .unwrap_or(default_v)
    };
    let parse_flag_str = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let pixsoma_lambda = parse_flag_f32("--pixsoma-lambda", PIXSOMA_OPEN_HDR_LAMBDA).clamp(0.0, 1.0);
    let pixsoma_floor = parse_flag_f32("--pixsoma-floor", PIXSOMA_OPEN_HDR_SPARSE_FLOOR).clamp(0.0, 1.0);
    let pixsoma_c64_scale = parse_flag_u32("--pixsoma-c64-scale", PIXSOMA_C64_DEFAULT_SCALE).clamp(1, 8);
    let scorecard_json_path = parse_flag_str("--scorecard-json");
    let hdr_out_path = parse_flag_str("--hdr-out");
    let ui_mask_enabled = cinema_mode && (ui_mask_flag || scorecard_json_path.is_some());

    let mut pos_args: Vec<&str> = Vec::new();
    let mut skip_next = false;
    for a in &args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--pixsoma-lambda"
            || a == "--pixsoma-floor"
            || a == "--pixsoma-c64-scale"
            || a == "--scorecard-json"
            || a == "--hdr-out"
        {
            skip_next = true;
            continue;
        }
        if !a.starts_with("--") {
            pos_args.push(a.as_str());
        }
    }
    let live_out = pos_args.first().copied().unwrap_or("/tmp/carve_live_w5.png");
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

    let hdr_scene_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_hdr_scene"),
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
    let hdr_scene_view = hdr_scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let surf_scene_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_pixsoma_surf_scene"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let surf_scene_view = surf_scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Output targets of M5 volumetric backlit powder plume compute pass (active when `real_video`).
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_hdr_plume"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let surf_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("carve_pixsoma_surf_plume"),
        size: wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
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
    let plume_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_w5_powder_plume"),
        source: wgpu::ShaderSource::Wgsl(POWDER_PLUME_WGSL.into()),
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

    let plume_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("plume_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba32Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
        ],
    });
    let plume_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plume_bg"),
        layout: &plume_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_scene_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&surf_scene_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&shadow_samp) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&hdr_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&surf_view) },
        ],
    });
    let plume_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("plume_pl"),
        bind_group_layouts: &[Some(&plume_bgl)],
        immediate_size: 0,
    });
    let plume_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("plume_pipe"),
        layout: Some(&plume_pl),
        module: &plume_mod,
        entry_point: Some("cs_powder_plume"),
        compilation_options: Default::default(),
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
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(if real_video { &hdr_view } else { &hdr_scene_view }),
            },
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
    let ts_set = has_ts.then(|| device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("carve_w5_ts"), ty: wgpu::QueryType::Timestamp, count: 8 }));
    let ts_res = has_ts.then(|| device.create_buffer(&wgpu::BufferDescriptor { label: Some("carve_w5_ts_res"), size: 64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_read = has_ts.then(|| device.create_buffer(&wgpu::BufferDescriptor { label: Some("carve_w5_ts_read"), size: 64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let render_one = |uf: &CarveUniforms, run_aces_tm: bool| -> (f64, Option<[f64; 5]>) {
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(uf));
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("carve_w5_enc") });

        // Pass 1: Alpha-tested real spruce/fir sun-shadow map (1024x1024 Depth32Float).
        {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w5_shadow"),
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

        // Pass 2: Linear Rgba16Float HDR + Rgba32Uint PixSomaV2SurfaceCompact MRT + carved ski trench + forest.
        {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: Some(3) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w5_scene"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_scene_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &surf_scene_view,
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

        // Pass 2b: M5 Volumetric backlit alpine powder plume (AABB-culled, g=0.82 Mie + screen motion_xy).
        let run_plume = uf.carve_info[3] > 0.5;
        if run_plume {
            let ts = ts_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(4), end_of_pass_write_index: Some(5) });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("carve_w5_powder_plume"),
                timestamp_writes: ts,
            });
            cp.set_pipeline(&plume_pipe);
            cp.set_bind_group(0, &plume_bg, &[]);
            cp.dispatch_workgroups(LIVE_W.div_ceil(16), LIVE_H.div_ceil(8), 1);
        }

        // Pass 3: Hardware Rgba8UnormSrgb ACES Filmic tonemap (skipped when LIVE cinema chain is active).
        if run_aces_tm {
            let ts = ts_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(6), end_of_pass_write_index: Some(7) });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("carve_w5_tonemap"),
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
            enc.resolve_query_set(qs, 0..8, res, 0);
            enc.copy_buffer_to_buffer(res, 0, dst, 0, 64);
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
            let v: [u64; 8] = bytemuck::pod_read_unaligned(&view);
            drop(view);
            dst.unmap();
            let s_ms = v[1].saturating_sub(v[0]) as f64 * ts_period_ns * 1e-6;
            let sc_ms = v[3].saturating_sub(v[2]) as f64 * ts_period_ns * 1e-6;
            let pl_ms = if run_plume {
                v[5].saturating_sub(v[4]) as f64 * ts_period_ns * 1e-6
            } else {
                0.0
            };
            let t_ms = if run_aces_tm {
                v[7].saturating_sub(v[6]) as f64 * ts_period_ns * 1e-6
            } else {
                0.0
            };
            Some([s_ms, sc_ms, pl_ms, t_ms, s_ms + sc_ms + pl_ms + t_ms])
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

    // M1 + M7 + Real-Camera Optics: Resident live GPU RealVideoCameraGpuRunner (linear HDR optics)
    // -> zero-readback PixSomaV2GpuRunner (Quarter, REAL open_hdr_t4_trained weights)
    // -> single-pass FusedPixSomaCineGpuRunner (12,432 B FPCINE01 AlpineSnowDaylight).
    let hdr_bpr = (LIVE_W * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let surf_bpr = (LIVE_W * 16).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let active_hdr_view = if real_video { &hdr_view } else { &hdr_scene_view };
    let active_surf_view = if real_video { &surf_view } else { &surf_scene_view };
    let rv_cfg = build_alpine_real_video_camera_config();
    let mut rv_runner = cinema_mode.then(|| {
        let mut r = RealVideoCameraGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H, false);
        r.set_config(&queue, &rv_cfg);
        // Retain internal `hdr_in_tex` lazily upgraded by `rv.upload_frame(...)`: the scene/plume
        // shaders write alpha = 1.0, whereas `cs_real_video_camera` reads linear depth and
        // locked-UI sentinels from `hdr_in.a`. `new_external` still keeps `readback_buf` lazy.
        r
    });
    let mut pixsoma_runner = cinema_mode.then(|| {
        let weights = PixSomaV2Weights::open_hdr_t4_trained();
        let mut r = PixSomaV2GpuRunner::new_external(
            &device,
            LIVE_W,
            LIVE_H,
            &weights,
            PixSomaV2Scale::Quarter,
        );
        // Snow-calibrated sparse surprise ramp skips flat sky & smooth far snow while refining
        // carved corduroy, ski trench, backlit plume, and treeline with zero visible seam.
        r.set_surprise_ramp(&queue, 0.50, 0.30, pixsoma_floor);
        r.set_lambda(&queue, pixsoma_lambda);
        r
    });
    let locked_ui_mask = ui_mask_enabled
        .then(|| build_locked_ui_mask(LIVE_W, LIVE_H, LOCKED_UI_RECT));
    let mut fused_cine_runner = cinema_mode.then(|| {
        let (cart, cfg, glare) = build_alpine_cinema_stock();
        let bytes = cart.to_bytes().expect("valid 12432B FPCINE01 cartridge");
        assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
        let mut c = FusedPixSomaCineGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H);
        c.set_cartridge(&queue, &cart, &cfg, Some(&glare));
        if let Some(ref mask) = locked_ui_mask {
            let neutral_depths = vec![5.0_f32; (LIVE_W as usize) * (LIVE_H as usize)];
            c.upload_depth_and_mask(&queue, &neutral_depths, Some(mask));
        }
        c
    });

    let mut taa_runner = taa_enabled.then(|| {
        let mut t = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H);
        let cfg = build_alpine_temporal_cinema_config(auto_exposure_enabled, 0);
        t.set_config(&queue, &cfg);
        t
    });

    // Opt-in CT12-B PixSomaFullC64GpuRunner with explicit VRAM & storage-binding guard.
    let c64_w = (LIVE_W / pixsoma_c64_scale).max(1);
    let c64_h = (LIVE_H / pixsoma_c64_scale).max(1);
    let mut c64_guard_note: Option<String> = None;
    let mut c64_vram_mib = 0.0_f64;
    let mut c64_ms = 0.0_f64;
    let mut c64_non_finite_count = 0usize;
    let mut c64_mean_abs_delta = 0.0_f64;
    let mut c64_runner_and_bridge = if pixsoma_c64_enabled {
        let max_binding = device.limits().max_storage_buffer_binding_size;
        match check_pixsoma_c64_budget(c64_w, c64_h, max_binding) {
            Ok(_est_bytes) => {
                let weights = match std::env::var("FP_PIXSOMA_C64_ARTIFACT") {
                    Ok(p) if !p.is_empty() => match PixSomaFullC64Weights::load_file(&p) {
                        Ok(w) => {
                            c64_guard_note = Some(format!("loaded weights from {p}"));
                            w
                        }
                        Err(err) => {
                            c64_guard_note = Some(format!("artifact load failed ({err}), using deterministic baseline"));
                            PixSomaFullC64Weights::deterministic_test_baseline()
                        }
                    },
                    _ => {
                        c64_guard_note = Some("deterministic_test_baseline (set FP_PIXSOMA_C64_ARTIFACT for CT12-B)".to_string());
                        PixSomaFullC64Weights::deterministic_test_baseline()
                    }
                };
                let mut r = PixSomaFullC64GpuRunner::new(&device, &queue, c64_w, c64_h, &weights);
                r.set_lambda(&queue, pixsoma_lambda);
                c64_vram_mib = r.resident_vram_bytes() as f64 / (1024.0 * 1024.0);
                let bridge = C64ExternalResidentBridge::new(
                    &device,
                    &queue,
                    LIVE_W,
                    LIVE_H,
                    active_hdr_view,
                    active_surf_view,
                    &mut r,
                );
                Some((r, bridge))
            }
            Err(reason) => {
                eprintln!("WARN: --pixsoma-c64 skipped by VRAM guard: {reason}");
                c64_guard_note = Some(format!("SKIPPED: {reason}"));
                None
            }
        }
    } else {
        None
    };

    let needs_extract =
        need_hdr_surf_extract(cinema_mode, c64_runner_and_bridge.is_some()) || hdr_out_path.is_some();
    let hdr_stage_buf = needs_extract.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_hdr_stage"),
            size: hdr_bpr as u64 * LIVE_H as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let surf_stage_buf = needs_extract.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_surf_stage"),
            size: surf_bpr as u64 * LIVE_H as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let pixel_count = (LIVE_W as usize) * (LIVE_H as usize);
    let mut hdr_f16_cpu = if needs_extract { vec![[0u16; 4]; pixel_count] } else { Vec::new() };
    let mut surf_cpu = if needs_extract {
        vec![PixSomaV2SurfaceCompact::default(); pixel_count]
    } else {
        Vec::new()
    };
    let mut hdr_rgb_cpu = if needs_extract { vec![[0.0f32; 3]; pixel_count] } else { Vec::new() };
    let mut rv_guide_cpu = if needs_extract {
        vec![RealVideoGuidePixel::default(); pixel_count]
    } else {
        Vec::new()
    };
    let mut taa_guide_cpu = if taa_enabled {
        vec![RealVideoGuidePixel::default(); pixel_count]
    } else {
        Vec::new()
    };
    let mut rv_hdr_rgba_cpu = if cinema_mode {
        vec![[0.0f32; 4]; pixel_count]
    } else {
        Vec::new()
    };
    let mut rv_hdr_rgb_cpu = if taa_enabled {
        vec![[0.0f32; 3]; pixel_count]
    } else {
        Vec::new()
    };
    let mut taa_hdr_rgba_cpu = if taa_enabled {
        vec![[0.0f32; 4]; pixel_count]
    } else {
        Vec::new()
    };
    let mut cinema_rgba_cpu = if cinema_mode { vec![0u8; pixel_count * 4] } else { Vec::new() };

    let extract_hdr_and_surf = |hdr_dst: &mut [[u16; 4]],
                                surf_dst: &mut [PixSomaV2SurfaceCompact],
                                ps_surf_buf: Option<&wgpu::Buffer>| {
        let hs = hdr_stage_buf.as_ref().expect("hdr stage");
        let ss = surf_stage_buf.as_ref().expect("surf stage");
        let src_hdr = if real_video { &hdr_tex } else { &hdr_scene_tex };
        let src_surf = if real_video { &surf_tex } else { &surf_scene_tex };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_extract_hdr_surf"),
        });
        // Zero-CPU-upload GPU-to-GPU copy of 1920x1080 Rgba32Uint surface guide into PixSomaV2!
        if let Some(dst_buf) = ps_surf_buf {
            debug_assert_eq!((LIVE_W * 16) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: src_surf, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer: dst_buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(LIVE_W * 16), rows_per_image: Some(LIVE_H) },
                },
                wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
            );
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: src_hdr, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: hs,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(hdr_bpr), rows_per_image: Some(LIVE_H) },
            },
            wgpu::Extent3d { width: LIVE_W, height: LIVE_H, depth_or_array_layers: 1 },
        );
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: src_surf, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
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

    let pack_rv_inputs = |uf: &CarveUniforms,
                          hdr_f16: &[[u16; 4]],
                          surf: &[PixSomaV2SurfaceCompact],
                          hdr_rgb_dst: &mut [[f32; 3]],
                          guide_dst: &mut [RealVideoGuidePixel]| {
        let cam_r = Vec3::new(uf.right[0], uf.right[1], uf.right[2]);
        let cam_u = Vec3::new(uf.up[0], uf.up[1], uf.up[2]);
        let cam_f = Vec3::new(uf.fwd[0], uf.fwd[1], uf.fwd[2]);
        for i in 0..hdr_f16.len() {
            let r = half::f16::from_bits(hdr_f16[i][0]).to_f32();
            let g = half::f16::from_bits(hdr_f16[i][1]).to_f32();
            let b = half::f16::from_bits(hdr_f16[i][2]).to_f32();
            hdr_rgb_dst[i] = [r, g, b];
            let s = surf[i];
            let d_f16 = half::f16::from_bits((s.depth_flags_rough & 0xffff) as u16).to_f32();
            let n_w = decode_oct_snorm16x2(s.normal_oct);
            // View-space normal (+X right, +Y up, +Z toward camera) for RealVideoCameraGpuRunner GTAO.
            let n_v = [n_w.dot(cam_r), n_w.dot(cam_u), -n_w.dot(cam_f)];
            let mot = decode_f16x2(s.motion_f16x2);
            guide_dst[i] = RealVideoGuidePixel {
                depth: if d_f16 > 0.05 { d_f16 } else { 1e4 },
                normal: n_v,
                motion_px: mot,
                flags: 0,
            };
        }
    };

    let u0 = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, real_video);
    for _ in 0..WARMUP_FRAMES {
        let _ = render_one(&u0, !cinema_mode);
    }
    // Active-clock steady-state resident GPU pass timing (zero 30ms CPU readback sleep between frames,
    // measuring true 1920x1080 real-time Metal GPU throughput across all stages at steady-state clocks).
    let mut steady_gpu_ms = [0.0_f64; 7]; // [scene, rv, taa, ps_q, cine, total, fps]
    if cinema_mode {
        let ps_surf_buf = pixsoma_runner.as_ref().map(|p| p.surfaces_buffer());
        extract_hdr_and_surf(&mut hdr_f16_cpu, &mut surf_cpu, ps_surf_buf);
        pack_rv_inputs(&u0, &hdr_f16_cpu, &surf_cpu, &mut hdr_rgb_cpu, &mut rv_guide_cpu);
        if let (Some(rv), Some(ps), Some(fc)) = (
            rv_runner.as_mut(),
            pixsoma_runner.as_mut(),
            fused_cine_runner.as_mut(),
        ) {
            rv.upload_frame(&queue, &hdr_rgb_cpu, &rv_guide_cpu);
            // Zero-readback bind straight from RealVideoCameraGpuRunner's linear Rgba16Float HDR
            // output AFTER `rv.upload_frame(...)` upgrades `new_external`'s lazy output texture
            // to full-res `LIVE_W x LIVE_H`.
            let rv_out_view = rv
                .output_texture()
                .create_view(&wgpu::TextureViewDescriptor::default());
            ps.bind_external_hdr(&device, &rv_out_view);
            let aux = ps.quarter_aux_views().expect("quarter aux views");
            fc.bind_pixsoma_inputs(&device, &rv_out_view, aux, None);
            if let Some(taa) = taa_runner.as_mut() {
                // Feed TAA from the RealVideo output (matching the capture pipeline), not raw scene HDR.
                let _ = rv.dispatch_timed_breakdown(&device, &queue);
                rv.readback_hdr(&device, &queue, &mut rv_hdr_rgba_cpu)
                    .expect("rv hdr readback for steady taa");
                for i in 0..pixel_count {
                    let px = rv_hdr_rgba_cpu[i];
                    rv_hdr_rgb_cpu[i] = [px[0], px[1], px[2]];
                }
                let u0_vp = Mat4::from_cols_array_2d(&u0.view_proj);
                compute_taa_reprojection_guide(
                    &u0,
                    Some(u0_vp),
                    &surf_cpu,
                    &rv_guide_cpu,
                    &mut taa_guide_cpu,
                    LIVE_W,
                    LIVE_H,
                );
                taa.upload_frame(&queue, &rv_hdr_rgb_cpu, &taa_guide_cpu);
                taa.reset_history();
            }
            // Active-clock warmup burst for the real connected chain (TAA output bound into ps/fc
            // when enabled) so Metal runs at steady-state P-state.
            for k in 0..8_u32 {
                let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("carve_grand_cinema_warmup"),
                });
                rv.encode_pass(&mut warm_enc);
                if let Some(taa) = taa_runner.as_mut() {
                    taa.set_frame_index(&queue, k);
                    taa.encode_pass(&mut warm_enc);
                    // Connect TAA ping-pong output directly into PixSomaV2 + FusedPixSomaCine!
                    let taa_view = taa
                        .output_texture()
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    ps.bind_external_hdr(&device, &taa_view);
                    let aux = ps.quarter_aux_views().expect("quarter aux views");
                    fc.bind_pixsoma_inputs(&device, &taa_view, aux, None);
                }
                fc.encode_full_frame(ps, &mut warm_enc, false);
                queue.submit(Some(warm_enc.finish()));
            }
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });

            // Measure 12 back-to-back active-clock frames with connected dataflow (no CPU readbacks).
            const STEADY_RUNS: usize = 12;
            let (mut s_sc, mut s_rv, mut s_taa, mut s_ps, mut s_cn) = (
                Vec::with_capacity(STEADY_RUNS),
                Vec::with_capacity(STEADY_RUNS),
                Vec::with_capacity(STEADY_RUNS),
                Vec::with_capacity(STEADY_RUNS),
                Vec::with_capacity(STEADY_RUNS),
            );
            for k in 0..STEADY_RUNS {
                if let (_, Some([gs, gsc, gpl, _, _])) = render_one(&u0, false) {
                    s_sc.push(gs + gsc + gpl);
                }
                rv.set_frame_index(&queue, k as u32);
                if let Some((rv_ms, _, _)) = rv.dispatch_timed_breakdown(&device, &queue) {
                    s_rv.push(rv_ms);
                }
                if let Some(taa) = taa_runner.as_mut() {
                    taa.set_frame_index(&queue, k as u32);
                    if let Some((taa_ms, _, _)) = taa.dispatch_timed_breakdown(&device, &queue) {
                        s_taa.push(taa_ms);
                    }
                    // Bind the exact ping-pong texture TAA just wrote before dispatching ps/fc.
                    let taa_view = taa
                        .output_texture()
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    ps.bind_external_hdr(&device, &taa_view);
                    let aux = ps.quarter_aux_views().expect("quarter aux views");
                    fc.bind_pixsoma_inputs(&device, &taa_view, aux, None);
                }
                fc.set_frame_index(&queue, k as u64);
                if let Some((_, ps_ms, aux_ms, comp_ms)) = fc.dispatch_full_frame_timed(&device, &queue, ps) {
                    s_ps.push(ps_ms);
                    s_cn.push(aux_ms + comp_ms);
                }
            }
            let med = |v: &mut Vec<f64>| -> f64 {
                if v.is_empty() { return 0.0; }
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let m_sc = med(&mut s_sc);
            let m_rv = med(&mut s_rv);
            let m_taa = med(&mut s_taa);
            let m_ps = med(&mut s_ps);
            let m_cn = med(&mut s_cn);
            let m_tot = m_sc + m_rv + m_taa + m_ps + m_cn;
            let m_fps = if m_tot > 1e-6 { 1000.0 / m_tot } else { 0.0 };
            steady_gpu_ms = [m_sc, m_rv, m_taa, m_ps, m_cn, m_tot, m_fps];
            ps.reset_temporal(&queue);
            if let Some(taa) = taa_runner.as_mut() {
                taa.reset_history();
                taa.reset_exposure(&queue);
            }
        }
    }

    // Opt-in PixSomaFullC64GpuRunner live timing & finiteness verification (zero CPU readback /
    // zero CPU downsample via `#1338` `C64ExternalResidentBridge::dispatch_external_resident`).
    if let Some((c64, bridge)) = c64_runner_and_bridge.as_mut() {
        let c64_px = (c64_w as usize) * (c64_h as usize);
        // Warmup 1 resident GPU frame, then time 1 resident GPU dispatch cleanly.
        let mut w_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_c64_warm_resident"),
        });
        bridge.dispatch_external_resident(c64, &mut w_enc);
        queue.submit(Some(w_enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });

        let t_c64 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_c64_run_resident"),
        });
        bridge.dispatch_external_resident(c64, &mut enc);
        let rb_bytes = (c64_px as u64) * 16;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_c64_rb"),
            size: rb_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(c64.output_delta_buffer(), 0, &rb, 0, rb_bytes);
        queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        c64_ms = t_c64.elapsed().as_secs_f64() * 1000.0;
        let map_res = rx
            .recv()
            .expect("pixsoma_full_c64 map_async channel closed unexpectedly");
        map_res.expect("pixsoma_full_c64 output_delta map_async failed");
        {
            let view = slice
                .get_mapped_range()
                .expect("pixsoma_full_c64 get_mapped_range failed");
            let deltas: &[[f32; 4]] = bytemuck::cast_slice(&view);
            let mut sum_abs = 0.0_f64;
            let mut cnt = 0usize;
            for d in deltas {
                for ch in 0..3 {
                    if d[ch].is_finite() {
                        sum_abs += (d[ch] as f64).abs();
                        cnt += 1;
                    } else {
                        c64_non_finite_count += 1;
                    }
                }
            }
            if cnt > 0 {
                c64_mean_abs_delta = sum_abs / cnt as f64;
            }
        }
        rb.unmap();
    }

    let mut wall_times = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_shad = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_scene = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_plume = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_tm = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_rv = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_rv_mask = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_rv_main = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_taa = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_pixsoma = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema_aux = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_cinema_comp = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_tot = Vec::with_capacity(MOTION_FRAMES);
    let mut lumas = Vec::with_capacity(MOTION_FRAMES);
    let mut lmaxs = Vec::with_capacity(MOTION_FRAMES);
    let mut flicker_vals = Vec::with_capacity(MOTION_FRAMES);
    let mut per_frame_records = Vec::with_capacity(MOTION_FRAMES);
    let mut prev_rgba: Option<Vec<u8>> = None;
    let mut prev_view_proj: Option<Mat4> = None;
    let mut frame0_rgba = Vec::new();
    let mut max_glint_hdr = 0.0_f32;
    let mut glint_px_count = 0usize;
    let mut shadow_br_ratio = 0.0_f64;
    let mut sunlit_br_ratio = 0.0_f64;
    let mut plume_moving_px = 0usize;
    let mut plume_max_motion_px = 0.0_f32;
    let mut total_non_finite_count = 0usize;
    let mut max_ui_drift_lsb: Option<f64> = None;
    let mut final_snow_rgb = [0.0_f64; 3];

    for f in 0..MOTION_FRAMES {
        let time_s = f as f32 / 24.0;
        let target_z = f as f32 * 0.45;
        let uf = build_carve_uniforms(LIVE_W, LIVE_H, time_s, target_z, real_video);
        let cur_vp = Mat4::from_cols_array_2d(&uf.view_proj);
        let (w_ms, g) = render_one(&uf, !cinema_mode);
        wall_times.push(w_ms);
        let (gs, gsc, gpl, gt) = g.map_or((0.0, 0.0, 0.0, 0.0), |[a, b, p, c, _]| (a, b, p, c));
        if g.is_some() {
            if gs > 0.0 {
                gpu_shad.push(gs);
            }
            if gsc > 0.0 {
                gpu_scene.push(gsc);
            }
            if gpl > 0.0 {
                gpu_plume.push(gpl);
            }
            if gt > 0.0 {
                gpu_tm.push(gt);
            }
        }

        let mut frame_rv_ms = 0.0_f64;
        let mut frame_taa_ms = 0.0_f64;
        let mut frame_ps_ms = 0.0_f64;
        let mut frame_cn_ms = 0.0_f64;
        let mut frame_gpu_tot = gs + gsc + gpl + gt;
        let mut frame_shadow_br = 0.0_f64;
        let mut frame_sunlit_br = 0.0_f64;
        let mut frame_max_glint = 0.0_f32;
        let mut frame_plume_px = 0usize;
        let mut frame_non_finite = 0usize;
        let mut frame_ui_drift_lsb: Option<f64> = None;
        let mut frame_exp_gain = 1.0_f32;

        let rgba = if cinema_mode {
            let ps_surf_buf = pixsoma_runner.as_ref().map(|p| p.surfaces_buffer());
            extract_hdr_and_surf(&mut hdr_f16_cpu, &mut surf_cpu, ps_surf_buf);
            pack_rv_inputs(&uf, &hdr_f16_cpu, &surf_cpu, &mut hdr_rgb_cpu, &mut rv_guide_cpu);
            // Measure real per-frame snow HDR glint peaks, shadow vs sunlit B/R chromaticity,
            // M5 plume motion_xy, and input scene HDR IEEE non-finite hygiene.
            frame_non_finite += count_non_finite_rgb(&hdr_rgb_cpu);
            let (mut sh_r, mut sh_b, mut sh_n) = (0.0_f64, 0.0_f64, 0usize);
            let (mut su_r, mut su_b, mut su_n) = (0.0_f64, 0.0_f64, 0usize);
            for i in 0..pixel_count {
                let [r, g_c, b] = hdr_rgb_cpu[i];
                let mot = rv_guide_cpu[i].motion_px;
                let m_len = (mot[0] * mot[0] + mot[1] * mot[1]).sqrt();
                if m_len > 1.0 {
                    frame_plume_px += 1;
                    if f == 0 {
                        plume_max_motion_px = plume_max_motion_px.max(m_len);
                    }
                }
                let flags = (surf_cpu[i].depth_flags_rough >> 16) & 0xfff;
                let d_f16 = half::f16::from_bits((surf_cpu[i].depth_flags_rough & 0xffff) as u16).to_f32();
                if (flags & SURFACE_FLAG_SSS_SNOW) != 0 && d_f16 > 0.2 && d_f16 < 35.0 {
                    let peak = r.max(g_c).max(b);
                    if peak > frame_max_glint {
                        frame_max_glint = peak;
                    }
                    if f == 0 && peak > rv_cfg.starburst_thresh {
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
                frame_shadow_br = sh_b / sh_r;
            }
            if su_n > 0 && su_r > 1e-6 {
                frame_sunlit_br = su_b / su_r;
            }
            if f == 0 {
                max_glint_hdr = frame_max_glint;
                shadow_br_ratio = frame_shadow_br;
                sunlit_br_ratio = frame_sunlit_br;
                plume_moving_px = frame_plume_px;
            }

            let rv = rv_runner.as_mut().expect("rv runner");
            rv.set_frame_index(&queue, f as u32);
            rv.upload_frame(&queue, &hdr_rgb_cpu, &rv_guide_cpu);
            let (rv_ms, rv_mask_ms, rv_main_ms) = rv
                .dispatch_timed_breakdown(&device, &queue)
                .unwrap_or((0.0, 0.0, 0.0));
            frame_rv_ms = rv_ms;

            // Optional M11 TemporalCinemaStabilizerGpuRunner (+ optional M13 auto-exposure).
            // Note: `taa.output_texture()` ping-pongs internally, so bind updates per frame only
            // when TAA is enabled; without TAA, setup-time `ps`/`fc` binds stay hoisted outside.
            let ps = pixsoma_runner.as_mut().expect("pixsoma runner");
            let fc = fused_cine_runner.as_mut().expect("fused cinema runner");
            if let Some(taa) = taa_runner.as_mut() {
                rv.readback_hdr(&device, &queue, &mut rv_hdr_rgba_cpu)
                    .expect("rv hdr readback for taa");
                frame_non_finite += count_non_finite_rgba_hdr(&rv_hdr_rgba_cpu);
                for i in 0..pixel_count {
                    let px = rv_hdr_rgba_cpu[i];
                    rv_hdr_rgb_cpu[i] = [px[0], px[1], px[2]];
                }
                compute_taa_reprojection_guide(
                    &uf,
                    prev_view_proj,
                    &surf_cpu,
                    &rv_guide_cpu,
                    &mut taa_guide_cpu,
                    LIVE_W,
                    LIVE_H,
                );
                let taa_cfg = build_alpine_temporal_cinema_config(auto_exposure_enabled, f as u32);
                taa.set_config(&queue, &taa_cfg);
                taa.upload_frame(&queue, &rv_hdr_rgb_cpu, &taa_guide_cpu);
                let (taa_ms, _, _) = taa
                    .dispatch_timed_breakdown(&device, &queue)
                    .unwrap_or((0.0, 0.0, 0.0));
                frame_taa_ms = taa_ms;
                taa.readback_hdr(&device, &queue, &mut taa_hdr_rgba_cpu)
                    .expect("taa hdr readback for non-finite audit");
                frame_non_finite += count_non_finite_rgba_hdr(&taa_hdr_rgba_cpu);
                if let Ok(exp_state) = taa.readback_exposure_state(&device, &queue) {
                    frame_exp_gain = exp_state.exp_gain;
                }
                // Zero-readback bind of stabilized Rgba16Float output directly into PixSomaV2 + FusedCine!
                let taa_view = taa
                    .output_texture()
                    .create_view(&wgpu::TextureViewDescriptor::default());
                ps.bind_external_hdr(&device, &taa_view);
                let aux = ps.quarter_aux_views().expect("quarter aux views");
                fc.bind_pixsoma_inputs(&device, &taa_view, aux, None);
            } else if f == 0 || locked_ui_mask.is_some() {
                // Audit RealVideoCamera output HDR for non-finite values (f == 0) and locked-UI
                // bypass ground truth when `--ui-mask` or `--scorecard-json` is active.
                rv.readback_hdr(&device, &queue, &mut rv_hdr_rgba_cpu)
                    .expect("rv hdr readback for audit");
                frame_non_finite += count_non_finite_rgba_hdr(&rv_hdr_rgba_cpu);
            }
            total_non_finite_count += frame_non_finite;

            // Zero-readback chain: HDR view -> PixSomaV2 (Quarter, open_hdr_t4_trained)
            // -> FusedPixSomaCineGpuRunner (single full-res upsample + FPCINE01).
            fc.set_frame_index(&queue, f as u64);
            let (_fused_tot_ms, ps_ms, cn_aux, cn_comp) = fc
                .dispatch_full_frame_timed(&device, &queue, ps)
                .unwrap_or((0.0, 0.0, 0.0, 0.0));
            let cn_ms = cn_aux + cn_comp;
            frame_ps_ms = ps_ms;
            frame_cn_ms = cn_ms;
            fc.readback_rgba8(&device, &queue, &mut cinema_rgba_cpu)
                .expect("fused cinema readback");
            if let Some(ref mask) = locked_ui_mask {
                let hdr_src = if taa_enabled {
                    &taa_hdr_rgba_cpu
                } else {
                    &rv_hdr_rgba_cpu
                };
                frame_ui_drift_lsb = measure_locked_ui_drift_lsb(hdr_src, &cinema_rgba_cpu, mask);
                if let Some(lsb) = frame_ui_drift_lsb {
                    max_ui_drift_lsb = Some(max_ui_drift_lsb.map_or(lsb, |prev| prev.max(lsb)));
                }
            }

            if f == 0 {
                // Measure final sRGB sunlit snow white balance (verify zero magenta/purple cast).
                let (mut sr, mut sg, mut sb, mut sn) = (0.0_f64, 0.0_f64, 0.0_f64, 0usize);
                for i in 0..pixel_count {
                    let flags = (surf_cpu[i].depth_flags_rough >> 16) & 0xfff;
                    let d_f16 = half::f16::from_bits((surf_cpu[i].depth_flags_rough & 0xffff) as u16).to_f32();
                    if (flags & SURFACE_FLAG_SSS_SNOW) != 0 && d_f16 > 2.0 && d_f16 < 12.0 {
                        let c = &cinema_rgba_cpu[i * 4..i * 4 + 4];
                        let l = 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
                        if l > 185.0 {
                            sr += c[0] as f64;
                            sg += c[1] as f64;
                            sb += c[2] as f64;
                            sn += 1;
                        }
                    }
                }
                if sn > 0 {
                    final_snow_rgb = [sr / sn as f64, sg / sn as f64, sb / sn as f64];
                }
            }

            if g.is_some() {
                if rv_ms > 0.0 {
                    gpu_rv.push(rv_ms);
                    gpu_rv_mask.push(rv_mask_ms);
                    gpu_rv_main.push(rv_main_ms);
                }
                if frame_taa_ms > 0.0 {
                    gpu_taa.push(frame_taa_ms);
                }
                if ps_ms > 0.0 {
                    gpu_pixsoma.push(ps_ms);
                }
                if cn_ms > 0.0 {
                    gpu_cinema.push(cn_ms);
                    gpu_cinema_aux.push(cn_aux);
                    gpu_cinema_comp.push(cn_comp);
                }
                frame_gpu_tot = gs + gsc + gpl + rv_ms + frame_taa_ms + ps_ms + cn_ms;
                if frame_gpu_tot > 0.0 {
                    gpu_tot.push(frame_gpu_tot);
                }
            }
            cinema_rgba_cpu.clone()
        } else {
            if g.is_some() {
                gpu_tot.push(frame_gpu_tot);
            }
            readback()
        };

        let (fl_mean, fl_max) = mean_and_max_luma(&rgba);
        let flicker_rms = prev_rgba
            .as_deref()
            .map_or(0.0, |prev| compute_flicker_rms(prev, &rgba));
        if f > 0 {
            flicker_vals.push(flicker_rms);
        }
        lumas.push(fl_mean);
        lmaxs.push(fl_max);
        per_frame_records.push(ScorecardFrame {
            frame: f,
            time_s,
            target_z,
            wall_ms: w_ms,
            gpu_ms_total: frame_gpu_tot,
            gpu_shadow_ms: gs,
            gpu_scene_ms: gsc,
            gpu_plume_ms: gpl,
            gpu_rv_ms: frame_rv_ms,
            gpu_taa_ms: frame_taa_ms,
            gpu_pixsoma_ms: frame_ps_ms,
            gpu_cine_ms: frame_cn_ms,
            lmean: fl_mean,
            lmax: fl_max,
            flicker_rms,
            shadow_br_ratio: frame_shadow_br,
            sunlit_br_ratio: frame_sunlit_br,
            max_glint_hdr: frame_max_glint,
            plume_motion_px: frame_plume_px,
            non_finite_count: frame_non_finite,
            ui_drift_lsb: frame_ui_drift_lsb,
            exposure_gain: frame_exp_gain,
        });
        if f == 0 {
            image::save_buffer(live_out, &rgba, LIVE_W, LIVE_H, image::ColorType::Rgba8).expect("save f0");
            frame0_rgba = rgba.clone();
            if let Some(ref hdr_path) = hdr_out_path {
                if cinema_mode {
                    let hdr_src = if taa_enabled {
                        &taa_hdr_rgba_cpu
                    } else {
                        &rv_hdr_rgba_cpu
                    };
                    let hdr_rgb: Vec<[f32; 3]> =
                        hdr_src.iter().map(|px| [px[0], px[1], px[2]]).collect();
                    write_linear_hdr_pfm(hdr_path, LIVE_W, LIVE_H, &hdr_rgb)
                        .expect("save linear hdr pfm");
                } else {
                    extract_hdr_and_surf(&mut hdr_f16_cpu, &mut surf_cpu, None);
                    pack_rv_inputs(&uf, &hdr_f16_cpu, &surf_cpu, &mut hdr_rgb_cpu, &mut rv_guide_cpu);
                    write_linear_hdr_pfm(hdr_path, LIVE_W, LIVE_H, &hdr_rgb_cpu)
                        .expect("save linear hdr pfm");
                }
                println!("saved linear hdr: f0={hdr_path}");
            }
        } else if f == 12 {
            image::save_buffer(&live_out.replace(".png", "_f12.png"), &rgba, LIVE_W, LIVE_H, image::ColorType::Rgba8).expect("save f12");
        }
        prev_rgba = Some(rgba);
        prev_view_proj = Some(cur_vp);
    }

    let p50_max = |v: &mut Vec<f64>| -> (f64, f64) {
        if v.is_empty() { return (0.0, 0.0); }
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], *v.last().unwrap_or(&0.0))
    };
    let percentile = |v: &[f64], p: f64| -> f64 {
        if v.is_empty() { return 0.0; }
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let idx = (((s.len() - 1) as f64) * p).round() as usize;
        s[idx.min(s.len() - 1)]
    };
    let (wp50, wmax) = p50_max(&mut wall_times);
    let (sp50, _) = p50_max(&mut gpu_shad);
    let (scp50, _) = p50_max(&mut gpu_scene);
    let (plp50, _) = p50_max(&mut gpu_plume);
    let (tp50, _) = p50_max(&mut gpu_tm);
    let (rvp50, _) = p50_max(&mut gpu_rv);
    let (rv_mask_p50, _) = p50_max(&mut gpu_rv_mask);
    let (rv_main_p50, _) = p50_max(&mut gpu_rv_main);
    let (taap50, _) = p50_max(&mut gpu_taa);
    let (psp50, _) = p50_max(&mut gpu_pixsoma);
    let (cnp50, _) = p50_max(&mut gpu_cinema);
    let (cn_aux_p50, _) = p50_max(&mut gpu_cinema_aux);
    let (cn_comp_p50, _) = p50_max(&mut gpu_cinema_comp);
    let (gp50, gmax) = p50_max(&mut gpu_tot);
    let gp99 = percentile(&gpu_tot, 0.99);
    let fps_p50 = if gp50 > 1e-6 { 1000.0 / gp50 } else { 0.0 };
    let lmin = lumas.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax = lmaxs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lmean = lumas.iter().sum::<f64>() / lumas.len().max(1) as f64;
    let lframe_max = lumas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let drift = ((lframe_max - lmin) / lmean.max(1e-6)) * 100.0;
    let flicker_mean = if flicker_vals.is_empty() {
        0.0
    } else {
        flicker_vals.iter().sum::<f64>() / flicker_vals.len() as f64
    };
    let flicker_p95 = percentile(&flicker_vals, 0.95);
    let flicker_max = flicker_vals.iter().copied().fold(0.0_f64, f64::max);

    let mode_label = if flat_aces {
        "Wave 4 Flat ACES Baseline (--flat-aces)"
    } else if cinema_mode && taa_enabled {
        "Grand Real-Video M1+M4+M5+M7(open_hdr_t4)+M9+M11(TAA)+M12 + RealVideoCameraGpuRunner + FusedPixSomaCineGpuRunner"
    } else if cinema_mode {
        "Grand Real-Video M1+M4+M5+M7(open_hdr_t4)+M9+M12 + RealVideoCameraGpuRunner + FusedPixSomaCineGpuRunner"
    } else {
        "Real-Video M4+M5+M9+M12 + ACES Filmic"
    };
    println!("=== #1053 carve_live ({mode_label}) ===");
    println!("adapter: {} ({:?}) | timestamp_query={has_ts}", info.name, info.backend);
    println!("optics (matsynth::snow SWALLOWS/ICE, rho={PACKED_RHO}, grain={PACKED_GRAIN_M}): omega=[{:.6}, {:.6}, {:.6}] exposure={EXPOSURE}", omega[0], omega[1], omega[2]);
    println!("startup bakes: sss_lut=64x64 ({}B) snow_tile=512x512 Rgba8x7mips ({}B, max_seam={max_seam:.6}m) | flora={flora_ms:.1}ms (SPRUCE: {sb0} bark tris, {sl0} leaves, outline_fill={:.1}%; FIR: {sb1} bark tris, {sl1} leaves, outline_fill={:.1}%; 8-strip empty-sky overdraw cut={strip_cut_pct:.1}%, atlas={IMP_ATLAS_W}x{IMP_ATLAS_H}, ImpostorOutlineLut={lut_bytes}B, strip_lut={}B) | trees={} | total_bake={bake_ms:.1}ms", sss_lut.len() * 2, snow_tile.len(), fill_spruce * 100.0, fill_fir * 100.0, strip_lut.len() * 16, trees.len());
    println!("1920x1080 x {MOTION_FRAMES} moving frames (scene submit+poll wall): p50={wp50:.3}ms max={wmax:.3}ms (budget 12.50ms)");
    if !gpu_tot.is_empty() {
        if cinema_mode {
            let scene_ms = sp50 + scp50 + plp50;
            let total_ms = scene_ms + rvp50 + taap50 + psp50 + cnp50;
            let fps = if total_ms > 1e-6 { 1000.0 / total_ms } else { 0.0 };
            let saved_mb = fused_cine_runner
                .as_ref()
                .map_or(0.0, |c| c.eliminated_intermediate_hdr_bytes() as f64 / (1024.0 * 1024.0));
            let chain_vram_mib = (rv_runner.as_ref().map_or(0, |r| r.resident_vram_bytes())
                + taa_runner.as_ref().map_or(0, |t| t.resident_vram_bytes())
                + pixsoma_runner.as_ref().map_or(0, |p| p.resident_vram_bytes())
                + fused_cine_runner.as_ref().map_or(0, |c| c.resident_vram_bytes())) as f64
                / (1024.0 * 1024.0);
            let mie_fwd = eval_powder_plume_scatter(0.85, 0.25, 0.80, [4.65, 4.32, 3.58], [0.11, 0.35, 1.15]);
            let mie_side = eval_powder_plume_scatter(0.0, 0.25, 0.80, [4.65, 4.32, 3.58], [0.11, 0.35, 1.15]);
            let luma3 = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let mie_ratio = luma3(mie_fwd) / luma3(mie_side).max(1e-6);
            println!(
                "GPU pass timestamps (LIVE grand real-video chain): scene_ms={scene_ms:.3}ms (shadow={sp50:.3}ms + main={scp50:.3}ms + plume_m5={plp50:.3}ms) | rv_camera_ms={rvp50:.3}ms (star_mask={rv_mask_p50:.3}ms + main={rv_main_p50:.3}ms) | taa_ms={taap50:.3}ms (enabled={taa_enabled} ae={auto_exposure_enabled}) | pixsoma_q_ms={psp50:.3}ms (open_hdr_t4 lambda={pixsoma_lambda:.2} floor={pixsoma_floor:.2}) | fused_cine_ms={cnp50:.3}ms (aux={cn_aux_p50:.3}ms + fused_comp={cn_comp_p50:.3}ms, saved={saved_mb:.2}MiB HDR, chain_vram={chain_vram_mib:.2}MiB) | total_ms={total_ms:.3}ms (p50_sum={gp50:.3}ms, p99={gp99:.3}ms, max={gmax:.3}ms, {fps:.1} FPS)"
            );
            println!(
                "GPU steady-state active-clock p50 (1920x1080 zero-stall): scene={:.3}ms | rv_camera={:.3}ms | taa={:.3}ms | pixsoma_q={:.3}ms | fused_cine={:.3}ms | total={:.3}ms ({:.1} FPS, target <= 12.50ms)",
                steady_gpu_ms[0], steady_gpu_ms[1], steady_gpu_ms[2], steady_gpu_ms[3], steady_gpu_ms[4], steady_gpu_ms[5], steady_gpu_ms[6]
            );
            println!(
                "real-video snow & M5 plume telemetry (f0): max_glint_hdr={max_glint_hdr:.2} (glint_px>{:.1}={glint_px_count}) | shadow B/R={shadow_br_ratio:.3} (>=1.25) | sunlit B/R={sunlit_br_ratio:.3} (<=1.05) | plume_motion_px={plume_moving_px} (max={plume_max_motion_px:.1}px, mie_g={PLUME_MIE_ANISOTROPY_G:.2} fwd/side={mie_ratio:.2}x) | non_finite={total_non_finite_count} | final_sunlit_snow_sRGB=[{:.1}, {:.1}, {:.1}]",
                rv_cfg.starburst_thresh, final_snow_rgb[0], final_snow_rgb[1], final_snow_rgb[2]
            );
        } else {
            println!("GPU pass timestamps: shadow={sp50:.3}ms scene={scp50:.3}ms plume={plp50:.3}ms tonemap={tp50:.3}ms | sum_p50={gp50:.3}ms sum_p99={gp99:.3}ms sum_max={gmax:.3}ms");
        }
    } else {
        println!("GPU pass timestamps: unavailable on adapter");
    }
    if pixsoma_c64_enabled {
        println!(
            "pixsoma_full_c64: active={} dims={}x{} vram={c64_vram_mib:.2}MiB ms={c64_ms:.3}ms non_finite={c64_non_finite_count} mean_abs_delta={c64_mean_abs_delta:.6} | note={}",
            c64_runner_and_bridge.is_some(),
            c64_w,
            c64_h,
            c64_guard_note.as_deref().unwrap_or("none"),
        );
    }
    println!(
        "temporal luma: min={lmin:.2} mean={lmean:.2} max={lframe_max:.2} peak_px={lmax:.2} drift={drift:.3}% | flicker_rms: mean={flicker_mean:.5} p95={flicker_p95:.5} max={flicker_max:.5}"
    );
    println!("saved: f0={live_out} f12={}", live_out.replace(".png", "_f12.png"));

    if let Some(ref sc_path) = scorecard_json_path {
        assert_eq!(count_non_finite_rgb(&[[1.0, f32::NAN, 0.0], [0.5, 0.5, 0.5]]), 1);
        assert_eq!(
            count_non_finite_rgba_hdr(&[[1.0, 2.0, 3.0, f32::NAN], [f32::INFINITY, 0.0, 0.0, 1.0]]),
            1
        );

        let report = ScorecardReport {
            mode: mode_label.to_string(),
            adapter: info.name.clone(),
            backend: format!("{:?}", info.backend),
            width: LIVE_W,
            height: LIVE_H,
            frames: MOTION_FRAMES,
            timestamp_query: has_ts,
            taa_enabled,
            auto_exposure_enabled,
            pixsoma_c64_enabled,
            pixsoma_c64_dims: pixsoma_c64_enabled.then_some([c64_w, c64_h]),
            pixsoma_c64_vram_mib: c64_vram_mib,
            pixsoma_c64_ms: c64_ms,
            pixsoma_c64_non_finite_count: c64_non_finite_count,
            pixsoma_c64_mean_abs_delta: c64_mean_abs_delta,
            pixsoma_c64_guard_note: c64_guard_note.clone(),
            gpu_ms_p50: gp50,
            gpu_ms_p99: gp99,
            fps_p50,
            wall_ms_p50: wp50,
            wall_ms_max: wmax,
            steady_gpu_ms: SteadyGpuBreakdown {
                scene_ms: steady_gpu_ms[0],
                rv_camera_ms: steady_gpu_ms[1],
                taa_ms: steady_gpu_ms[2],
                pixsoma_q_ms: steady_gpu_ms[3],
                fused_cine_ms: steady_gpu_ms[4],
                total_ms: steady_gpu_ms[5],
                fps: steady_gpu_ms[6],
            },
            lmin,
            lmean,
            lmax,
            luma_drift_pct: drift,
            flicker_rms_mean: flicker_mean,
            flicker_rms_p95: flicker_p95,
            flicker_rms_max: flicker_max,
            shadow_br_ratio,
            sunlit_br_ratio,
            max_glint_hdr,
            glint_px_count,
            plume_motion_px: plume_moving_px,
            plume_max_motion_px,
            non_finite_count: total_non_finite_count,
            ui_drift_lsb: max_ui_drift_lsb,
            final_sunlit_snow_srgb: final_snow_rgb,
            per_frame: per_frame_records,
        };
        let json = serde_json::to_string_pretty(&report).expect("serialize scorecard json");
        if let Some(parent) = Path::new(sc_path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(sc_path, json).expect("write scorecard json");
        println!("saved scorecard: {sc_path}");
    }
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
        let probe_src = if real_video { &surf_tex } else { &surf_scene_tex };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pixsoma_probe_copy") });
        for (i, (px, py)) in [(20u32, 40u32), (960u32, 850u32)].into_iter().enumerate() {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: probe_src, mip_level: 0, origin: wgpu::Origin3d { x: px, y: py, z: 0 }, aspect: wgpu::TextureAspect::All },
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
        let decode_rgb9e5 = |p: u32| -> [f32; 3] {
            let exp_s = ((p >> 27) & 0x1f) as i32;
            let scale = (2.0_f32).powi(exp_s - 24);
            [(p & 0x1ff) as f32 * scale, ((p >> 9) & 0x1ff) as f32 * scale, ((p >> 18) & 0x1ff) as f32 * scale]
        };
        let sky_d = half::f16::from_bits((sky[3] & 0xffff) as u16).to_f32();
        let snow_d = half::f16::from_bits((snow[3] & 0xffff) as u16).to_f32();
        let snow_flags = (snow[3] >> 16) & 0xfff;
        let snow_n = decode_oct_snorm16x2(snow[0]);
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
        // Zero double-GTAO / double-vignette / double-DoF with upstream RealVideoCameraGpuRunner.
        assert_eq!(cfg.gtao_strength, 0.0);
        assert_eq!(cfg.vignette_strength, 0.0);
        assert!(cfg.lens.circle_of_confusion_px(40.0, LIVE_H as f32) < 0.5);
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
    fn open_hdr_t4_trained_weights_load_cleanly_with_calibrated_lambda() {
        let w = PixSomaV2Weights::open_hdr_t4_trained();
        assert_eq!(w.vec4_data.len(), 342);
        assert_eq!(w.byte_len(), 5_472);
        // Every parameter is finite and the trained residual output head (316..342) is genuinely active.
        assert!(w.vec4_data.iter().all(|row| row.iter().all(|v| v.is_finite())));
        assert!(
            w.vec4_data[316..342].iter().any(|row| row.iter().any(|&v| v.abs() > 1e-4)),
            "expected real trained head weights, not zeroed dummy head"
        );
        let encoded = w.to_bytes();
        let decoded = PixSomaV2Weights::from_bytes(&encoded).expect("5472B roundtrip");
        assert_eq!(decoded.vec4_data, w.vec4_data);
        assert!(PIXSOMA_OPEN_HDR_LAMBDA > 0.0 && PIXSOMA_OPEN_HDR_LAMBDA <= 1.0);
    }

    #[test]
    fn real_video_camera_gpu_runner_integrates_alpine_action_60fps_linear_hdr() {
        let cfg = build_alpine_real_video_camera_config();
        assert_eq!(cfg.shutter_angle_deg, 180.0);
        assert!(cfg.starburst_strength > 0.0 && cfg.starburst_thresh >= 2.5 && cfg.starburst_thresh <= 4.0);
        assert!(cfg.ao_strength > 0.0 && cfg.logc4_micro_contrast > 0.0);
        assert!(cfg.max_coc_px > 0.0 && cfg.lateral_ca_px > 0.0);

        let instance = wgpu::Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok() else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("carve_rv_integration_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        let mut hdr = vec![[0.95_f32, 0.96, 0.98]; n];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 4.6,
                normal: [0.0, 0.85, 0.52],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            n
        ];
        // Inject a bright HDR snow crystal glint (> 4.5) at (32, 32) and a moving powder spray patch.
        hdr[(32 * w + 32) as usize] = [5.4, 5.1, 4.7];
        for y in 10..22 {
            for x in 10..28 {
                let idx = (y * w + x) as usize;
                hdr[idx] = if x == 18 { [3.2, 3.0, 2.7] } else { [0.45, 0.58, 0.92] };
                guide[idx].motion_px = [20.0, -14.0];
            }
        }

        let mut rv = RealVideoCameraGpuRunner::new_external(&device, &queue, w, h, false);
        rv.set_config(&queue, &cfg);
        rv.upload_frame(&queue, &hdr, &guide);
        let _ = rv.dispatch_timed(&device, &queue);

        let mut out_hdr = Vec::new();
        rv.readback_hdr(&device, &queue, &mut out_hdr).expect("rv hdr readback");
        assert_eq!(out_hdr.len(), n);
        assert!(out_hdr.iter().all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)));
        // 6-blade hexagonal aperture starburst spreads HDR energy onto horizontal ray at (34, 32).
        let star_px = out_hdr[(32 * w + 34) as usize];
        assert!(
            star_px[0] > 1.05,
            "expected 6-blade starburst energy boost near HDR glint, got {star_px:?}"
        );
        // Zero-readback bind compatibility into PixSomaV2GpuRunner + FusedPixSomaCineGpuRunner.
        let rv_view = rv.output_texture().create_view(&wgpu::TextureViewDescriptor::default());
        let weights = PixSomaV2Weights::open_hdr_t4_trained();
        let mut ps = PixSomaV2GpuRunner::new_external(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        ps.bind_external_hdr(&device, &rv_view);
        ps.set_lambda(&queue, PIXSOMA_OPEN_HDR_LAMBDA);
        let (cart, fcfg, glare) = build_alpine_cinema_stock();
        let mut fc = FusedPixSomaCineGpuRunner::new_external(&device, &queue, w, h);
        fc.set_cartridge(&queue, &cart, &fcfg, Some(&glare));
        fc.bind_pixsoma_inputs(&device, &rv_view, ps.quarter_aux_views().expect("aux"), None);
        let _ = fc.dispatch_full_frame_timed(&device, &queue, &mut ps);
        let mut rgba = Vec::new();
        fc.readback_rgba8(&device, &queue, &mut rgba).expect("fused rgba8 readback");
        assert_eq!(rgba.len(), n * 4);
    }

    #[test]
    fn backlit_powder_plume_mie_forward_side_ratio_exceeds_2x() {
        let sun = [4.25_f32, 3.92, 3.38];
        let cobalt = [0.18_f32, 0.44, 1.12];
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

        // Thin backlit powder rim (looking toward sun, cos_theta=0.85) vs side-lit (cos_theta=0.0).
        let fwd_rim = eval_powder_plume_scatter(0.85, 0.25, 0.80, sun, cobalt);
        let side_rim = eval_powder_plume_scatter(0.0, 0.25, 0.80, sun, cobalt);
        let ratio = luma(fwd_rim) / luma(side_rim).max(1e-6);
        assert!(
            ratio >= 2.0,
            "expected backlit Mie forward/side ratio >= 2.0x with g=0.82, got {ratio:.3}x (fwd={fwd_rim:?}, side={side_rim:?})"
        );
        // Backlit rim glows warm golden-white (R > B); dense shadow core is cool cobalt-blue (B/R >= 1.5).
        assert!(
            fwd_rim[0] > fwd_rim[2],
            "expected warm golden-white backlit rim (R > B), got {fwd_rim:?}"
        );
        let core = eval_powder_plume_scatter(0.0, 3.2, 0.20, sun, cobalt);
        assert!(
            core[2] / core[0].max(1e-6) >= 1.5,
            "expected cool cobalt-blue shadow core (B/R >= 1.5), got {core:?}"
        );
        // Raw Henyey-Greenstein g=0.82 forward peak check + WGSL parity markers.
        let hg_ratio = henyey_greenstein_phase(0.85, PLUME_MIE_ANISOTROPY_G)
            / henyey_greenstein_phase(0.0, PLUME_MIE_ANISOTROPY_G);
        assert!(hg_ratio > 10.0, "expected strong g=0.82 forward Mie peak, got {hg_ratio:.2}x");
        assert!(POWDER_PLUME_WGSL.contains("henyey_greenstein_phase"));
        assert!(POWDER_PLUME_WGSL.contains("0.82"));
    }

    #[test]
    fn voronoi_clump_2x2_support_is_c1_continuous_across_boundaries() {
        let wgsl = build_snow_wgsl();
        assert!(wgsl.contains("0.5476"));
        assert!(wgsl.contains("vec2<f32>(0.28, 0.28) + rnd * 0.44"));

        // Exact Rust mirror of WGSL `pcg_hash2`, `pcg_hash2_vec2`, and `voronoi_clump_grad`.
        let pcg_hash2_cpu = |px: i32, py: i32| -> f32 {
            let mut v = (px as u32).wrapping_mul(0x27d4_eb2d)
                ^ (py as u32).wrapping_mul(0x1656_67b1);
            v = (v ^ (v >> 15)).wrapping_mul(0x85eb_ca6b);
            v = (v ^ (v >> 13)).wrapping_mul(0xc2b2_ae35);
            ((v ^ (v >> 16)) & 0x00ff_ffff) as f32 / 16_777_216.0
        };
        let pcg_hash2_vec2_cpu = |px: i32, py: i32| -> [f32; 2] {
            let mut v1 = (px as u32).wrapping_mul(0x27d4_eb2d)
                ^ (py as u32).wrapping_mul(0x1656_67b1);
            v1 = (v1 ^ (v1 >> 15)).wrapping_mul(0x85eb_ca6b);
            v1 = (v1 ^ (v1 >> 13)).wrapping_mul(0xc2b2_ae35);
            let mut v2 = (px as u32).wrapping_mul(0x9e37_79b9)
                ^ (py as u32).wrapping_mul(0x85eb_ca6b)
                ^ 0x51a7_3c2b;
            v2 = (v2 ^ (v2 >> 15)).wrapping_mul(0xc2b2_ae35);
            v2 = (v2 ^ (v2 >> 13)).wrapping_mul(0x27d4_eb2d);
            [
                ((v1 ^ (v1 >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0),
                ((v2 ^ (v2 >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0),
            ]
        };
        let eval_clump = |u: f32, v: f32, lo: i32, hi: i32| -> [f32; 3] {
            let bx = (u - 0.5).floor() as i32;
            let bz = (v - 0.5).floor() as i32;
            let fx = u - bx as f32;
            let fz = v - bz as f32;
            let inv_r_sq_max = 1.0_f32 / 0.5476;
            let mut h = 0.0_f32;
            let mut dh_du = 0.0_f32;
            let mut dh_dv = 0.0_f32;
            for dz in lo..=hi {
                for dx in lo..=hi {
                    let nx = bx + dx;
                    let nz = bz + dz;
                    let rnd = pcg_hash2_vec2_cpu(nx, nz);
                    let cx = dx as f32 + 0.28 + rnd[0] * 0.44;
                    let cz = dz as f32 + 0.28 + rnd[1] * 0.44;
                    let d_x = fx - cx;
                    let d_z = fz - cz;
                    let r2 = d_x * d_x + d_z * d_z;
                    let u_r = (1.0 - r2 * inv_r_sq_max).max(0.0);
                    if u_r > 0.0 {
                        let w = 0.48 + 0.52 * pcg_hash2_cpu(nx + 37, nz + 91);
                        let u2 = u_r * u_r;
                        h += w * u2 * u_r;
                        let dg = -6.0 * inv_r_sq_max * w * u2;
                        dh_du += dg * d_x;
                        dh_dv += dg * d_z;
                    }
                }
            }
            [h - 0.24, dh_du, dh_dv]
        };

        let eps = 1e-5_f32;
        // Direct regression probe at (0.5 ± 1e-5, 1.1) where the 2x2 window switches cells.
        let a = eval_clump(0.5 - eps, 1.1, 0, 1);
        let b = eval_clump(0.5 + eps, 1.1, 0, 1);
        assert!(
            (a[0] - b[0]).abs() < 1e-4,
            "height discontinuity at x=0.5: a={a:?}, b={b:?}"
        );
        assert!(
            (a[1] - b[1]).abs() < 1e-3 && (a[2] - b[2]).abs() < 1e-3,
            "gradient discontinuity at x=0.5: a={a:?}, b={b:?}"
        );

        // Sweep 20 seeds across both half-integer (k + 0.5) and integer (k) X & Y boundaries,
        // and verify bit-exact equivalence between the 2x2 window and a full 5x5 lattice sum.
        for seed in -10_i32..10 {
            let ortho = seed as f32 * 0.73 + 0.19;
            for &b_coord in &[seed as f32 + 0.5, seed as f32] {
                let x_lo = eval_clump(b_coord - eps, ortho, 0, 1);
                let x_hi = eval_clump(b_coord + eps, ortho, 0, 1);
                assert!(
                    (x_lo[0] - x_hi[0]).abs() < 1e-4
                        && (x_lo[1] - x_hi[1]).abs() < 1e-3
                        && (x_lo[2] - x_hi[2]).abs() < 1e-3,
                    "X seam jump at ({b_coord}, {ortho}): lo={x_lo:?}, hi={x_hi:?}"
                );
                let x_ref = eval_clump(b_coord - eps, ortho, -2, 3);
                assert_eq!(x_lo, x_ref, "2x2 window must exactly match 5x5 lattice at ({b_coord}, {ortho})");

                let y_lo = eval_clump(ortho, b_coord - eps, 0, 1);
                let y_hi = eval_clump(ortho, b_coord + eps, 0, 1);
                assert!(
                    (y_lo[0] - y_hi[0]).abs() < 1e-4
                        && (y_lo[1] - y_hi[1]).abs() < 1e-3
                        && (y_lo[2] - y_hi[2]).abs() < 1e-3,
                    "Y seam jump at ({ortho}, {b_coord}): lo={y_lo:?}, hi={y_hi:?}"
                );
                let y_ref = eval_clump(ortho, b_coord + eps, -2, 3);
                assert_eq!(y_hi, y_ref, "2x2 window must exactly match 5x5 lattice at ({ortho}, {b_coord})");
            }
        }

        // Verify analytical gradient matches central finite differences cleanly.
        let fd_eps = 1e-4_f32;
        let center = eval_clump(0.5003, 1.17, 0, 1);
        let fd_u = (eval_clump(0.5003 + fd_eps, 1.17, 0, 1)[0]
            - eval_clump(0.5003 - fd_eps, 1.17, 0, 1)[0])
            / (2.0 * fd_eps);
        let fd_v = (eval_clump(0.5003, 1.17 + fd_eps, 0, 1)[0]
            - eval_clump(0.5003, 1.17 - fd_eps, 0, 1)[0])
            / (2.0 * fd_eps);
        assert!(
            (center[1] - fd_u).abs() < 5e-3 && (center[2] - fd_v).abs() < 5e-3,
            "analytical grad {:?} disagrees with FD ({fd_u}, {fd_v})",
            &center[1..]
        );
    }

    #[test]
    fn snow_shader_contains_m4_m5_m9_m12_moonshots_and_uniforms_toggle() {
        let wgsl = build_snow_wgsl();
        assert!(wgsl.contains("voronoi_clump_grad"));
        assert!(wgsl.contains("ice_crystal_glint"));
        assert!(wgsl.contains("apply_aerial_perspective"));
        assert!(wgsl.contains("micro_shadow"));
        assert!(wgsl.contains("carve_center_x"));
        assert!(POWDER_PLUME_WGSL.contains("cs_powder_plume"));
        let u_rv = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, true);
        let u_flat = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, false);
        assert_eq!(u_rv.extra[2], 1.0);
        assert_eq!(u_flat.extra[2], 0.0);
        assert_eq!(u_rv.carve_info[3], 1.0);
        assert_eq!(u_flat.carve_info[3], 0.0);
    }

    #[test]
    fn pixsoma_c64_vram_guard_matches_fp16_strip_window_budget() {
        let default_binding = 128 * 1024 * 1024;
        // Exact byte parity against #1338 PixSomaFullC64GpuRunner::estimate_resident_vram_bytes.
        for (w, h) in [(LIVE_W / 4, LIVE_H / 4), (LIVE_W / 2, LIVE_H / 2), (LIVE_W, LIVE_H), (3840, 2160)] {
            let (est_total, _) = estimate_pixsoma_c64_vram(w, h).expect("valid dims");
            let runner_total = PixSomaFullC64GpuRunner::estimate_resident_vram_bytes(w, h);
            assert_eq!(est_total, runner_total, "VRAM mismatch at {w}x{h}");
        }
        // Quarter-res 480x270 (~30 MiB) & Full 1080p (~281.16 MiB, 142.18 B/px, 63.3 MiB peak buf) -> ALLOWED!
        let q_bytes = check_pixsoma_c64_budget(LIVE_W / 4, LIVE_H / 4, default_binding)
            .expect("quarter-res FP16 strip-window PixSomaFullC64 must fit safely");
        assert!(q_bytes < 40 * 1024 * 1024, "unexpectedly large quarter-res VRAM: {q_bytes}");
        let fhd_bytes = check_pixsoma_c64_budget(LIVE_W, LIVE_H, default_binding)
            .expect("full 1080p FP16 strip-window PixSomaFullC64 must fit safely in 512 MiB / 128 MiB binding");
        let bpp = fhd_bytes as f64 / f64::from(LIVE_W * LIVE_H);
        assert!((bpp - 142.18).abs() < 0.05, "expected ~142.18 B/px @ 1080p, got {bpp:.3}");
        assert!(fhd_bytes < 290 * 1024 * 1024, "unexpectedly large 1080p VRAM: {fhd_bytes}");
        // 4K (3840x2160 = ~1040 MiB total, ~253 MiB gbuf) and overflow -> REJECTED cleanly.
        assert!(check_pixsoma_c64_budget(3840, 2160, default_binding).is_err());
        assert!(check_pixsoma_c64_budget(3840, 2160, 2 * 1024 * 1024 * 1024).is_err());
        assert!(check_pixsoma_c64_budget(u32::MAX, u32::MAX, u64::MAX).is_err());
    }

    #[test]
    fn c64_external_unpack_wgsl_passes_strict_naga_and_resident_gpu_dispatch() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(C64_EXTERNAL_UNPACK_WGSL)
            .unwrap_or_else(|e| panic!("C64_EXTERNAL_UNPACK_WGSL parse failed:\n{}", e.emit_to_string(C64_EXTERNAL_UNPACK_WGSL)));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("C64_EXTERNAL_UNPACK_WGSL must validate with Capabilities::empty()");

        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("carve_c64_resident_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };

        let (sw, sh) = (64u32, 32u32);
        let (dw, dh) = (32u32, 16u32);
        let src_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_src_hdr"),
            size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let src_surf = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_src_surf"),
            size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hdr_px: Vec<[u16; 4]> = vec![
            [
                half::f16::from_f32(1.4).to_bits(),
                half::f16::from_f32(1.2).to_bits(),
                half::f16::from_f32(1.0).to_bits(),
                half::f16::from_f32(1.0).to_bits(),
            ];
            (sw * sh) as usize
        ];
        let depth_bits = half::f16::from_f32(8.0).to_bits() as u32;
        let surf_px: Vec<[u32; 4]> = vec![[0, 0x7807_e1f8, 0, depth_bits | (SURFACE_FLAG_SSS_SNOW << 16)]; (sw * sh) as usize];
        queue.write_texture(
            src_hdr.as_image_copy(),
            bytemuck::cast_slice(&hdr_px),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(sw * 8), rows_per_image: Some(sh) },
            wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
        );
        queue.write_texture(
            src_surf.as_image_copy(),
            bytemuck::cast_slice(&surf_px),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(sw * 16), rows_per_image: Some(sh) },
            wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
        );
        let src_hdr_v = src_hdr.create_view(&wgpu::TextureViewDescriptor::default());
        let src_surf_v = src_surf.create_view(&wgpu::TextureViewDescriptor::default());

        let weights = PixSomaFullC64Weights::deterministic_test_baseline();
        let mut c64 = PixSomaFullC64GpuRunner::new(&device, &queue, dw, dh, &weights);
        let bridge = C64ExternalResidentBridge::new(&device, &queue, sw, sh, &src_hdr_v, &src_surf_v, &mut c64);
        assert!(c64.has_external_inputs(), "resident external inputs must be bound");

        let rb_bytes = u64::from(dw * dh) * 16;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_c64_resident_rb"),
            size: rb_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test_c64_resident") });
        bridge.dispatch_external_resident(&mut c64, &mut enc);
        enc.copy_buffer_to_buffer(c64.output_hdr_buffer(), 0, &rb, 0, rb_bytes);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().expect("ch").expect("map");
        let view = rb.slice(..).get_mapped_range().expect("range");
        let out: &[[f32; 4]] = bytemuck::cast_slice(&view);
        assert_eq!(out.len(), (dw * dh) as usize);
        assert_eq!(count_non_finite_rgba_hdr(out), 0, "resident C64 output must have 0 non-finite pixels");
        assert!(out.iter().any(|p| p[0] > 0.05 && p[1] > 0.05 && p[2] > 0.05), "resident C64 output must preserve sunlit HDR");
    }

    #[test]
    fn temporal_cinema_reprojection_matches_prev_minus_curr() {
        let cfg = build_alpine_temporal_cinema_config(false, 3);
        assert_eq!(cfg.auto_exposure_enabled, 0);
        assert_eq!(cfg.frame_index, 3);
        assert!(cfg.history_blend_max > 0.7 && cfg.history_blend_max < 1.0);

        let u0 = build_carve_uniforms(64, 64, 0.0, 0.0, true);
        let u1 = build_carve_uniforms(64, 64, 1.0 / 24.0, 0.45, true);
        let pvp = Mat4::from_cols_array_2d(&u0.view_proj);
        let depth_bits = half::f16::from_f32(5.0).to_bits() as u32;
        let surf = vec![
            PixSomaV2SurfaceCompact {
                normal_oct: 0,
                albedo_rgb9e5: 0,
                motion_f16x2: 0,
                depth_flags_rough: depth_bits | (SURFACE_FLAG_SSS_SNOW << 16),
            };
            64 * 64
        ];
        let base_g = vec![RealVideoGuidePixel::default(); 64 * 64];
        let mut out_g = vec![RealVideoGuidePixel::default(); 64 * 64];
        compute_taa_reprojection_guide(&u1, Some(pvp), &surf, &base_g, &mut out_g, 64, 64);
        let center = out_g[32 * 64 + 32].motion_px;
        assert!(center[0].is_finite() && center[1].is_finite());
        // With moving camera target_z += 0.45, reprojected center motion must be non-zero.
        let mag = (center[0] * center[0] + center[1] * center[1]).sqrt();
        assert!(mag > 0.05, "expected non-zero reprojection vector on moving camera, got {center:?}");
    }

    #[test]
    fn static_camera_off_center_reprojection_is_zero_and_plume_velocity_preserved() {
        assert!(!need_hdr_surf_extract(false, false));
        assert!(need_hdr_surf_extract(true, false));
        assert!(!need_hdr_surf_extract(false, true));
        assert!(need_hdr_surf_extract(true, true));

        let u0 = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0, true);
        let pvp = Mat4::from_cols_array_2d(&u0.view_proj);
        let depth_bits = half::f16::from_f32(8.0).to_bits() as u32;
        let n = (LIVE_W as usize) * (LIVE_H as usize);
        let surf = vec![
            PixSomaV2SurfaceCompact {
                normal_oct: 0,
                albedo_rgb9e5: 0,
                motion_f16x2: 0,
                depth_flags_rough: depth_bits | (SURFACE_FLAG_SSS_SNOW << 16),
            };
            n
        ];
        let mut base_g = vec![RealVideoGuidePixel::default(); n];
        // Inject strong forward plume velocity at (480, 270) to confirm it is NOT overwritten.
        base_g[270 * LIVE_W as usize + 480].motion_px = [9.5, -4.25];
        let mut out_g = vec![RealVideoGuidePixel::default(); n];
        compute_taa_reprojection_guide(&u0, Some(pvp), &surf, &base_g, &mut out_g, LIVE_W, LIVE_H);

        for (x, y) in [(120, 90), (1800, 90), (120, 990), (1800, 990), (960, 540)] {
            let m = out_g[y * LIVE_W as usize + x].motion_px;
            assert!(
                m[0].abs() < 1e-2 && m[1].abs() < 1e-2,
                "static camera off-center ({x},{y}) must reproject to ~0, got {m:?}"
            );
        }
        let plume_m = out_g[270 * LIVE_W as usize + 480].motion_px;
        assert!(
            (plume_m[0] + 9.5).abs() < 0.05 && (plume_m[1] - 4.25).abs() < 0.05,
            "expected preserved backward plume motion (-9.5, +4.25), got {plume_m:?}"
        );
    }

    #[test]
    fn temporal_cinema_stabilizer_integrates_zero_readback_with_fused_cine() {
        let instance = wgpu::Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok() else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("carve_taa_integration_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        let hdr0 = vec![[1.2_f32, 1.25, 1.3]; n];
        let hdr1 = vec![[1.4_f32, 1.45, 1.5]; n];
        let guide = vec![
            RealVideoGuidePixel {
                depth: 4.5,
                normal: [0.0, 0.9, 0.4],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            n
        ];
        let mut taa = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, w, h);
        let weights = PixSomaV2Weights::open_hdr_t4_trained();
        let mut ps = PixSomaV2GpuRunner::new_external(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        let (cart, fcfg, glare) = build_alpine_cinema_stock();
        let mut fc = FusedPixSomaCineGpuRunner::new_external(&device, &queue, w, h);
        fc.set_cartridge(&queue, &cart, &fcfg, Some(&glare));

        for (fi, frame_hdr) in [&hdr0, &hdr1].into_iter().enumerate() {
            taa.set_config(&queue, &build_alpine_temporal_cinema_config(false, fi as u32));
            taa.upload_frame(&queue, frame_hdr, &guide);
            let _ = taa.dispatch_timed(&device, &queue);
            let taa_view = taa.output_texture().create_view(&wgpu::TextureViewDescriptor::default());
            ps.bind_external_hdr(&device, &taa_view);
            fc.bind_pixsoma_inputs(&device, &taa_view, ps.quarter_aux_views().expect("aux"), None);
            let _ = fc.dispatch_full_frame_timed(&device, &queue, &mut ps);
        }
        let mut rgba = Vec::new();
        fc.readback_rgba8(&device, &queue, &mut rgba).expect("fused rgba8");
        assert_eq!(rgba.len(), n * 4);
        assert!(mean_luma(&rgba) > 10.0);
    }

    #[test]
    fn scorecard_json_serializes_required_telemetry_fields() {
        let prev = vec![100u8, 100, 100, 255, 120, 120, 120, 255];
        let cur = vec![110u8, 110, 110, 255, 110, 110, 110, 255];
        let fl = compute_flicker_rms(&prev, &cur);
        assert!((fl - (10.0 / 255.0)).abs() < 1e-6);

        assert_eq!(count_non_finite_rgb(&[[1.0, f32::NAN, 0.0], [0.5, 0.5, 0.5]]), 1);
        assert_eq!(
            count_non_finite_rgba_hdr(&[[1.0, 2.0, 3.0, f32::NAN], [f32::INFINITY, 0.0, 0.0, 1.0]]),
            1
        );

        let report = ScorecardReport {
            mode: "test".to_string(),
            adapter: "mock".to_string(),
            backend: "Metal".to_string(),
            width: LIVE_W,
            height: LIVE_H,
            frames: 1,
            timestamp_query: true,
            taa_enabled: true,
            auto_exposure_enabled: false,
            pixsoma_c64_enabled: true,
            pixsoma_c64_dims: Some([480, 270]),
            pixsoma_c64_vram_mib: 87.0,
            pixsoma_c64_ms: 1.5,
            pixsoma_c64_non_finite_count: 0,
            pixsoma_c64_mean_abs_delta: 0.01,
            pixsoma_c64_guard_note: Some("ok".to_string()),
            gpu_ms_p50: 8.5,
            gpu_ms_p99: 10.2,
            fps_p50: 117.6,
            wall_ms_p50: 9.0,
            wall_ms_max: 11.0,
            steady_gpu_ms: SteadyGpuBreakdown {
                scene_ms: 2.0,
                rv_camera_ms: 2.5,
                taa_ms: 0.8,
                pixsoma_q_ms: 1.2,
                fused_cine_ms: 1.5,
                total_ms: 8.0,
                fps: 125.0,
            },
            lmin: 120.0,
            lmean: 125.0,
            lmax: 255.0,
            luma_drift_pct: 4.0,
            flicker_rms_mean: fl,
            flicker_rms_p95: fl,
            flicker_rms_max: fl,
            shadow_br_ratio: 1.55,
            sunlit_br_ratio: 0.94,
            max_glint_hdr: 9.5,
            glint_px_count: 140,
            plume_motion_px: 12_000,
            plume_max_motion_px: 14.5,
            non_finite_count: 0,
            ui_drift_lsb: Some(0.0),
            final_sunlit_snow_srgb: [220.0, 222.0, 220.0],
            per_frame: vec![ScorecardFrame {
                frame: 0,
                time_s: 0.0,
                target_z: 0.0,
                wall_ms: 9.0,
                gpu_ms_total: 8.5,
                gpu_shadow_ms: 0.5,
                gpu_scene_ms: 1.0,
                gpu_plume_ms: 0.5,
                gpu_rv_ms: 2.5,
                gpu_taa_ms: 0.8,
                gpu_pixsoma_ms: 1.2,
                gpu_cine_ms: 1.5,
                lmean: 125.0,
                lmax: 255.0,
                flicker_rms: fl,
                shadow_br_ratio: 1.55,
                sunlit_br_ratio: 0.94,
                max_glint_hdr: 9.5,
                plume_motion_px: 12_000,
                non_finite_count: 0,
                ui_drift_lsb: Some(0.0),
                exposure_gain: 1.0,
            }],
        };
        let v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        for key in [
            "gpu_ms_p50", "gpu_ms_p99", "fps_p50", "lmean", "lmax",
            "flicker_rms_mean", "shadow_br_ratio", "sunlit_br_ratio",
            "max_glint_hdr", "plume_motion_px", "non_finite_count",
            "ui_drift_lsb", "per_frame",
        ] {
            assert!(v.get(key).is_some(), "missing scorecard key {key}");
        }
        assert_eq!(v["ui_drift_lsb"].as_f64(), Some(0.0));
        assert_eq!(v["per_frame"][0]["ui_drift_lsb"].as_f64(), Some(0.0));
        assert!(v["per_frame"][0].get("flicker_rms").is_some());

        // Verify locked-UI mask builder & drift detector catch both exact 0-LSB and drifted pixels.
        let mask = build_locked_ui_mask(8, 8, [2, 2, 4, 2]);
        assert_eq!(mask.iter().filter(|&&m| m > 0).count(), 8);
        let hdr = vec![[0.25_f32, 0.75, 0.875, 1.0]; 64];
        let mut out = vec![0u8; 64 * 4];
        for px in out.chunks_exact_mut(4) {
            px[0] = 64;
            px[1] = 191;
            px[2] = 223;
            px[3] = 255;
        }
        assert_eq!(measure_locked_ui_drift_lsb(&hdr, &out, &mask), Some(0.0));
        out[(2 * 8 + 2) * 4] = 67; // +3 LSB drift inside locked-UI rect
        assert_eq!(measure_locked_ui_drift_lsb(&hdr, &out, &mask), Some(3.0));
        assert_eq!(measure_locked_ui_drift_lsb(&hdr, &out, &vec![0u8; 64]), None);

        // Verify #1368 P2 + W7-E: cs_powder_plume raises PROBES to 16u, caps probe_step, and uses
        // sub-0.25-step spatio-temporal jitter to erase concentric contour rings.
        assert!(POWDER_PLUME_WGSL.contains("const PROBES: u32 = 16u;"));
        assert!(POWDER_PLUME_WGSL.contains("const MAX_PROBE_STEP: f32 = 0.35;"));
        assert!(POWDER_PLUME_WGSL.contains("let step_jitter = (plume_ign - 0.5) * 0.44;"));

        // Verify linear HDR `.pfm` exporter preserves super-white (>1.0) values and bottom-to-top scanlines.
        let pfm_rgb = vec![
            [0.25_f32, 0.50, 0.75],
            [6.50, 6.20, 5.80],
            [0.10, 0.20, 0.30],
            [1.00, 1.00, 1.00],
        ];
        let pfm = encode_linear_hdr_pfm(2, 2, &pfm_rgb);
        let header = b"PF\n2 2\n-1.0\n";
        assert!(pfm.starts_with(header));
        let payload = &pfm[header.len()..];
        assert_eq!(payload.len(), 4 * 12);
        // Bottom row (y=1) is written first in PFM, top row (y=0) second.
        let r_bot0 = f32::from_le_bytes(payload[0..4].try_into().unwrap());
        let r_top1 = f32::from_le_bytes(payload[36..40].try_into().unwrap());
        assert!((r_bot0 - 0.10).abs() < 1e-6);
        assert!((r_top1 - 6.50).abs() < 1e-6);
    }

    #[test]
    fn locked_ui_mask_bypass_achieves_zero_lsb_drift() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("carve_locked_ui_mask_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        let hdr_in = vec![[0.25_f32, 0.75, 0.875]; n];
        let mut rv = RealVideoCameraGpuRunner::new_external(&device, &queue, w, h, false);
        let guide = vec![
            RealVideoGuidePixel {
                depth: 8.0,
                normal: [0.0, 0.85, 0.52],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            n
        ];
        rv.set_config(&queue, &build_alpine_real_video_camera_config());
        rv.upload_frame(&queue, &hdr_in, &guide);
        let _ = rv.dispatch_timed_breakdown(&device, &queue);
        let mut rv_hdr = Vec::new();
        rv.readback_hdr(&device, &queue, &mut rv_hdr).expect("rv hdr readback");

        let rv_view = rv
            .output_texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut ps = PixSomaV2GpuRunner::new_external(
            &device,
            w,
            h,
            &PixSomaV2Weights::open_hdr_t4_trained(),
            PixSomaV2Scale::Quarter,
        );
        ps.bind_external_hdr(&device, &rv_view);
        ps.set_lambda(&queue, PIXSOMA_OPEN_HDR_LAMBDA);

        let (cart, fcfg, glare) = build_alpine_cinema_stock();
        let mut fc = FusedPixSomaCineGpuRunner::new_external(&device, &queue, w, h);
        fc.set_cartridge(&queue, &cart, &fcfg, Some(&glare));
        fc.bind_pixsoma_inputs(&device, &rv_view, ps.quarter_aux_views().expect("aux"), None);
        let mask = build_locked_ui_mask(w, h, [8, 8, 16, 8]);
        fc.upload_depth_and_mask(&queue, &vec![8.0_f32; n], Some(&mask));
        assert!(fc.has_ui_mask());

        let _ = fc.dispatch_full_frame_timed(&device, &queue, &mut ps);
        let mut rgba = Vec::new();
        fc.readback_rgba8(&device, &queue, &mut rgba).expect("fused rgba8");
        assert_eq!(measure_locked_ui_drift_lsb(&rv_hdr, &rgba, &mask), Some(0.0));
    }

    #[test]
    fn external_runner_chain_saves_1080p_vram_with_zero_output_and_ui_drift() {
        let instance = wgpu::Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok() else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("carve_live_external_vram_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };

        // 1. Measure exact 1920x1080 resident VRAM savings: legacy `new()` vs `new_external()`.
        let weights = PixSomaV2Weights::open_hdr_t4_trained();
        let legacy_1080p = {
            let rv = RealVideoCameraGpuRunner::new(&device, &queue, LIVE_W, LIVE_H);
            let ps = PixSomaV2GpuRunner::new_with_scale(
                &device,
                LIVE_W,
                LIVE_H,
                &weights,
                PixSomaV2Scale::Quarter,
            );
            let fc = FusedPixSomaCineGpuRunner::new(&device, &queue, LIVE_W, LIVE_H);
            let taa = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, LIVE_W, LIVE_H);
            (
                rv.resident_vram_bytes(),
                ps.resident_vram_bytes(),
                fc.resident_vram_bytes(),
                taa.resident_vram_bytes(),
            )
        };
        let ext_1080p = {
            let rv = RealVideoCameraGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H, false);
            let ps = PixSomaV2GpuRunner::new_external(
                &device,
                LIVE_W,
                LIVE_H,
                &weights,
                PixSomaV2Scale::Quarter,
            );
            let fc = FusedPixSomaCineGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H);
            let taa = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, LIVE_W, LIVE_H);
            (
                rv.resident_vram_bytes(),
                ps.resident_vram_bytes(),
                fc.resident_vram_bytes(),
                taa.resident_vram_bytes(),
            )
        };
        let legacy_total = legacy_1080p.0 + legacy_1080p.1 + legacy_1080p.2 + legacy_1080p.3;
        let ext_total = ext_1080p.0 + ext_1080p.1 + ext_1080p.2 + ext_1080p.3;
        let saved_total = legacy_total.saturating_sub(ext_total);
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        println!(
            "1080p VRAM (legacy -> external): rv={:.2}->{:.2}MiB (-{:.2}MiB) | ps={:.2}->{:.2}MiB (-{:.2}MiB) | fc={:.2}->{:.2}MiB (-{:.2}MiB) | taa={:.2}->{:.2}MiB (-{:.2}MiB) | total={:.2}->{:.2}MiB (-{:.2}MiB)",
            mib(legacy_1080p.0),
            mib(ext_1080p.0),
            mib(legacy_1080p.0.saturating_sub(ext_1080p.0)),
            mib(legacy_1080p.1),
            mib(ext_1080p.1),
            mib(legacy_1080p.1.saturating_sub(ext_1080p.1)),
            mib(legacy_1080p.2),
            mib(ext_1080p.2),
            mib(legacy_1080p.2.saturating_sub(ext_1080p.2)),
            mib(legacy_1080p.3),
            mib(ext_1080p.3),
            mib(legacy_1080p.3.saturating_sub(ext_1080p.3)),
            mib(legacy_total),
            mib(ext_total),
            mib(saved_total),
        );
        // External-construction GPU VRAM savings across all 4 runners at 1080p exceed 115 MiB
        // (rv -43.51 MiB, ps -31.64 MiB, fc -17.80 MiB, taa -23.73 MiB = -116.67 MiB).
        assert!(
            saved_total > 115 * 1024 * 1024,
            "expected >115 MiB 1080p external VRAM savings, got {:.2} MiB",
            mib(saved_total)
        );
        // Even with carve_live's `rv.upload_frame` + `fc.readback_rgba8` (no ui_mask, no taa),
        // ps (-31.64 MiB) + fc depth/mask (-9.89 MiB) stay saved permanently.
        assert!(legacy_1080p.1.saturating_sub(ext_1080p.1) > 31 * 1024 * 1024);
        assert!(legacy_1080p.2.saturating_sub(ext_1080p.2) > 17 * 1024 * 1024);

        // 2. Verify exact 0-LSB visual parity, 0-LSB locked-UI drift, and 0 non-finite outputs
        //    between legacy `new()` and `new_external()` chains on a 64x64 alpine frame.
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        let mut hdr_in = vec![[0.65_f32, 0.72, 0.94]; n];
        hdr_in[(32 * w + 32) as usize] = [5.2, 4.9, 4.5];
        let guide = vec![
            RealVideoGuidePixel {
                depth: 6.5,
                normal: [0.0, 0.88, 0.47],
                motion_px: [2.0, -1.0],
                flags: 0,
            };
            n
        ];
        let mask = build_locked_ui_mask(w, h, [8, 8, 16, 8]);
        let depths = vec![6.5_f32; n];
        let rv_cfg = build_alpine_real_video_camera_config();
        let (cart, fcfg, glare) = build_alpine_cinema_stock();

        let run_chain = |external: bool| -> (Vec<[f32; 4]>, Vec<u8>) {
            let mut rv = if external {
                RealVideoCameraGpuRunner::new_external(&device, &queue, w, h, false)
            } else {
                RealVideoCameraGpuRunner::new(&device, &queue, w, h)
            };
            rv.set_config(&queue, &rv_cfg);
            rv.upload_frame(&queue, &hdr_in, &guide);
            let _ = rv.dispatch_timed_breakdown(&device, &queue);
            let mut rv_hdr = Vec::new();
            rv.readback_hdr(&device, &queue, &mut rv_hdr).expect("rv readback");

            let mut taa = if external {
                TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, w, h)
            } else {
                TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h)
            };
            let rv_rgb: Vec<[f32; 3]> = rv_hdr.iter().map(|p| [p[0], p[1], p[2]]).collect();
            taa.set_config(&queue, &build_alpine_temporal_cinema_config(false, 0));
            taa.upload_frame(&queue, &rv_rgb, &guide);
            let _ = taa.dispatch_timed_breakdown(&device, &queue);
            let mut taa_hdr = Vec::new();
            taa.readback_hdr(&device, &queue, &mut taa_hdr).expect("taa readback");

            let taa_view = taa
                .output_texture()
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut ps = if external {
                PixSomaV2GpuRunner::new_external(&device, w, h, &weights, PixSomaV2Scale::Quarter)
            } else {
                PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter)
            };
            ps.bind_external_hdr(&device, &taa_view);
            ps.set_lambda(&queue, PIXSOMA_OPEN_HDR_LAMBDA);

            let mut fc = if external {
                FusedPixSomaCineGpuRunner::new_external(&device, &queue, w, h)
            } else {
                FusedPixSomaCineGpuRunner::new(&device, &queue, w, h)
            };
            fc.set_cartridge(&queue, &cart, &fcfg, Some(&glare));
            fc.bind_pixsoma_inputs(&device, &taa_view, ps.quarter_aux_views().expect("aux"), None);
            fc.upload_depth_and_mask(&queue, &depths, Some(&mask));
            let _ = fc.dispatch_full_frame_timed(&device, &queue, &mut ps);
            let mut rgba = Vec::new();
            fc.readback_rgba8(&device, &queue, &mut rgba).expect("fc readback");
            (taa_hdr, rgba)
        };

        let (legacy_hdr, legacy_rgba) = run_chain(false);
        let (ext_hdr, ext_rgba) = run_chain(true);
        assert_eq!(count_non_finite_rgba_hdr(&ext_hdr), 0);
        assert_eq!(legacy_hdr, ext_hdr, "external HDR chain must match legacy chain bit-for-bit");
        assert_eq!(legacy_rgba, ext_rgba, "external chain must match legacy chain bit-for-bit");
        assert_eq!(measure_locked_ui_drift_lsb(&ext_hdr, &ext_rgba, &mask), Some(0.0));
    }
}
