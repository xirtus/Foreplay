// SPDX-License-Identifier: GPL-3.0-only
//! Live GPU parity bench for `#1053` (Wave 2) — the `carve` scene (slope, sun, sky,
//! camera, periodic `matsynth::snow` micro-relief + exact 1-inch `0.0254 m` groomer
//! comb, Delta-Eddington multi-bounce snow SSS LUT derived from `matsynth::snow::{SWALLOWS, ICE}`,
//! side-slope tiered conifer silhouettes/shadows matching the full `beside(&slope)` layout
//! with per-frame frustum + sun-shadow culling, and an anti-aliased alpine ridge horizon),
//! timed on `wgpu` across 24 consecutive moving frames at `1920x1080`.
//!
//! Parameters match `ski_stills.rs` (`"carve"`):
//! - Slope: `foreplay_powder::slope::Slope::groomed(20.0)` (`depth = 0.6 m`, `rho = 560 kg/m^3`)
//! - Sun: `SUN = -52.0 deg` round from `(eye - target).xz`, `HIGH = 0.65`, radiance `[4.6, 4.1, 3.5]`
//! - Sky: horizon `[0.62, 0.74, 0.92]`, zenith `[0.10, 0.24, 0.62]`, gradient exponent `0.5` (`photo.rs:705`)
//! - Tonemap: ACES Filmic (`common/photo.rs:1253`), default exposure `LIGHT = 0.42` (`ski_stills.rs:2439`)
//! - Camera: `way = 150.0 deg`, distance `5.0 m`, height `+0.3 m` (slope-compensated),
//!   target offset `-0.15 m`, `fov = 0.50 rad`
//!
//! Run:
//! ```sh
//! cargo run --release --locked -p foreplay-showcase --example carve_live -- /tmp/carve_live.png /tmp/carve_ref.png
//! ```

use std::path::Path;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_powder::slope::Slope;
use foreplay_snow::cover::Land;

const REF_W: u32 = 1280;
const REF_H: u32 = 720;
const LIVE_W: u32 = 1920;
const LIVE_H: u32 = 1080;
const MOTION_FRAMES: usize = 24;
const WARMUP_FRAMES: usize = 6;
const SSS_DIM: usize = 64;
/// 512x512 periodic tile over `SNOW_TILE_SPAN_M` (~3.9 mm/texel).
const SNOW_TILE_DIM: usize = 512;
/// Exact integer multiple of the 1-inch (0.0254 m) groomer comb spacing (79 * 0.0254 = 2.0066 m).
const COMB_PERIOD_M: f32 = 0.0254;
const SNOW_TILE_SPAN_M: f32 = 79.0 * COMB_PERIOD_M;
const MAX_ACTIVE_VIS: usize = 72;
const MAX_ACTIVE_SHAD: usize = 48;
const MAX_UPLOAD_TREES: usize = MAX_ACTIVE_VIS + MAX_ACTIVE_SHAD;
const PACKED_RHO: f32 = 560.0;
const PACKED_GRAIN_M: f32 = 0.0002;
const TREE_HIGH_M: f32 = 30.0;
const EXPOSURE: f32 = 0.42;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CarveUniforms {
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
    /// `[vis_tree_count, shad_tree_count, tile_span_m, comb_period_m]`
    scene: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TreeCone {
    /// `[x, base_y, z, height_m]`
    pos_h: [f32; 4],
    /// `[base_radius_m, seed, bound_radius_m, center_y]`
    rad_seed: [f32; 4],
}

const CARVE_WGSL: &str = r#"
struct CarveUniforms {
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
};

struct TreeCone {
    pos_h: vec4<f32>,
    rad_seed: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> sss_lut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> snow_tile: array<f32>;
// Layout: [0..vis_count) frustum-culled visible trees, [vis_count..vis_count+shad_count) sun-shadow trees.
@group(0) @binding(4) var<storage, read> trees: array<TreeCone>;

fn hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// Mirrors `ski_stills.rs::run_edge(z)`.
fn run_edge(z: f32) -> f32 {
    return 15.0 + 2.2 * sin(z * 0.045) + 0.9 * sin(z * 0.13 + 1.0);
}

// Mirrors `mapsynth::solid::keep(feature, px)` Nyquist filter.
fn nyquist_keep(feature: f32, px: f32) -> f32 {
    let ratio = feature / max(px, 1e-6);
    return smoothstep(1.8, 5.2, ratio);
}

fn sample_snow_tile(x: f32, z: f32) -> f32 {
    let dim = 512;
    let span = u.scene.z;
    let fx = fract(x / span) * f32(dim);
    let fz = fract(z / span) * f32(dim);
    let ix0 = i32(floor(fx)) & (dim - 1);
    let iz0 = i32(floor(fz)) & (dim - 1);
    let ix1 = (ix0 + 1) & (dim - 1);
    let iz1 = (iz0 + 1) & (dim - 1);
    let tx = fract(fx);
    let tz = fract(fz);
    let h00 = snow_tile[iz0 * dim + ix0];
    let h10 = snow_tile[iz0 * dim + ix1];
    let h01 = snow_tile[iz1 * dim + ix0];
    let h11 = snow_tile[iz1 * dim + ix1];
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

fn sample_sss_lut(mu_sun: f32, mu_view: f32) -> vec3<f32> {
    let dim = 64;
    let fx = clamp(mu_sun, 0.0, 1.0) * f32(dim - 1);
    let fy = clamp(mu_view, 0.0, 1.0) * f32(dim - 1);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, dim - 1);
    let y1 = min(y0 + 1, dim - 1);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = sss_lut[y0 * dim + x0].rgb;
    let c10 = sss_lut[y0 * dim + x1].rgb;
    let c01 = sss_lut[y1 * dim + x0].rgb;
    let c11 = sss_lut[y1 * dim + x1].rgb;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

// Analytical 1-inch (0.0254 m) groomer comb matching `mapsynth::snow::raw` + periodic
// micro-relief tile baked from `matsynth::snow::look(At::groomed())`.
// `px_eff` accounts for grazing-angle anisotropic footprint so midrange ribs fade cleanly.
fn corduroy_height(x: f32, z: f32, px_eff: f32) -> f32 {
    let off = abs(x) - run_edge(z);
    let on_run = 1.0 - smoothstep(-1.6, 0.0, off);
    let k_comb = nyquist_keep(u.scene.w, px_eff);
    let k_tile = nyquist_keep(0.011, px_eff);

    var comb = 0.0;
    if k_comb > 0.002 {
        let wobble = 0.0014 * (value_noise(vec2<f32>(x * 20.0, z * 4.5 + 2.0)) - 0.5);
        let phase = (6.2831853 * (x + wobble)) / u.scene.w;
        let rib_base = max(0.5 + 0.5 * cos(phase), 1e-6);
        let whole = smoothstep(-0.75, -0.25, (value_noise(vec2<f32>(x * 11.1, z * 16.7)) - 0.5) * 2.0);
        comb = k_comb * whole * 0.0046 * pow(rib_base, 0.7);
    }
    var micro = 0.0;
    if k_tile > 0.002 {
        micro = sample_snow_tile(x, z) * k_tile;
    }
    let drift = (value_noise(vec2<f32>(x * 0.33, z * 0.33)) - 0.5) * 0.24 * (1.0 - on_run) * (1.0 - smoothstep(140.0, 260.0, abs(z)));
    return -u.params.z * z + (comb + micro) * on_run + drift;
}

// 3-tap forward finite difference sharing `h0` (25% fewer noise taps than 4-tap central).
fn slope_normal(x: f32, z: f32, h0: f32, px_eff: f32) -> vec3<f32> {
    let eps = max(0.006, px_eff * 0.75);
    let hx = corduroy_height(x + eps, z, px_eff);
    let hz = corduroy_height(x, z + eps, px_eff);
    return normalize(vec3<f32>(h0 - hx, eps, h0 - hz));
}

// Returns tiered spruce bough alpha on the outer cone skirt (1.0 = solid branch whorl, 0.0 = sky notch).
fn spruce_bough_mask(rel: vec3<f32>, tree: TreeCone) -> f32 {
    let h = max(tree.pos_h.w, 1e-4);
    let h_norm = clamp(rel.y / h, 0.0, 1.0);
    let tiers = 9.0 + 4.0 * fract(tree.rad_seed.y * 0.37);
    let theta = atan2(rel.z, rel.x);
    let tier_phase = h_norm * tiers + 0.14 * sin(theta * 6.0 + tree.rad_seed.y);
    let tier_f = fract(tier_phase);
    // Keep wide drooping whorls near bottom of each tier, notch slightly near the top.
    let whorl = 1.0 - smoothstep(0.68, 0.96, tier_f);
    let lobe = 0.5 + 0.5 * sin(theta * 7.0 + floor(tier_phase) * 2.1 + tree.rad_seed.y);
    return smoothstep(0.28, 0.52, whorl * (0.55 + 0.60 * lobe) + 0.32 * (1.0 - h_norm));
}

// Solid inner evergreen core radius ratio so silhouettes are serrated without floating holes.
const TREE_CORE_SCALE: f32 = 0.66;

fn intersect_tree_full(ro: vec3<f32>, rd: vec3<f32>, tree: TreeCone) -> f32 {
    let tc = intersect_cone(ro, rd, tree);
    if tc <= 0.0 {
        return -1.0;
    }
    let p = ro + rd * tc;
    let rel = p - tree.pos_h.xyz;
    if spruce_bough_mask(rel, tree) > 0.45 {
        return tc;
    }
    var inner = tree;
    inner.rad_seed.x = tree.rad_seed.x * TREE_CORE_SCALE;
    return intersect_cone(ro, rd, inner);
}

// Ray-cone intersection with bounding-sphere reject, linear root handling, and base cap.
fn intersect_cone(ro: vec3<f32>, rd: vec3<f32>, tree: TreeCone) -> f32 {
    let base = tree.pos_h.xyz;
    let h = tree.pos_h.w;
    let r = tree.rad_seed.x;
    if h <= 1e-4 || r <= 1e-4 {
        return -1.0;
    }
    let center = vec3<f32>(base.x, tree.rad_seed.w, base.z);
    let oc = ro - center;
    let b_s = dot(oc, rd);
    let br = tree.rad_seed.z;
    let c_s = dot(oc, oc) - br * br;
    if c_s > 0.0 && b_s > 0.0 {
        return -1.0;
    }
    if b_s * b_s - c_s < 0.0 {
        return -1.0;
    }

    let apex = vec3<f32>(base.x, base.y + h, base.z);
    let slope_r = r / h;
    let k = slope_r * slope_r;
    let co = ro - apex;
    let a = rd.x * rd.x + rd.z * rd.z - k * rd.y * rd.y;
    let b = 2.0 * (co.x * rd.x + co.z * rd.z - k * co.y * rd.y);
    let c = co.x * co.x + co.z * co.z - k * co.y * co.y;

    var best = 1e9;
    if abs(a) < 1e-6 {
        if abs(b) > 1e-6 {
            let t = -c / b;
            if t > 0.02 {
                let y = ro.y + rd.y * t;
                if y >= base.y && y <= apex.y {
                    best = min(best, t);
                }
            }
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sd = sqrt(disc);
            let inv_2a = 0.5 / a;
            let t0 = (-b - sd) * inv_2a;
            let t1 = (-b + sd) * inv_2a;
            if t0 > 0.02 {
                let y0 = ro.y + rd.y * t0;
                if y0 >= base.y && y0 <= apex.y {
                    best = min(best, t0);
                }
            }
            if t1 > 0.02 {
                let y1 = ro.y + rd.y * t1;
                if y1 >= base.y && y1 <= apex.y {
                    best = min(best, t1);
                }
            }
        }
    }

    if abs(rd.y) > 1e-6 {
        let t_cap = (base.y - ro.y) / rd.y;
        if t_cap > 0.02 && t_cap < best {
            let dx = ro.x + rd.x * t_cap - base.x;
            let dz = ro.z + rd.z * t_cap - base.z;
            if dx * dx + dz * dz <= r * r {
                best = t_cap;
            }
        }
    }

    if best < 1e8 { return best; }
    return -1.0;
}

// Sun-shadow traversal over culled sun-side trees only (early exit on solid core hit).
fn tree_shadow_factor(p: vec3<f32>, sun: vec3<f32>) -> f32 {
    let vis_count = u32(u.scene.x);
    let shad_count = u32(u.scene.y);
    let ro = p + sun * 0.06;
    var vis = 1.0;
    for (var i = 0u; i < shad_count; i = i + 1u) {
        let tree = trees[vis_count + i];
        let t = intersect_tree_full(ro, sun, tree);
        if t > 0.0 {
            let hit_p = ro + sun * t;
            let rel = hit_p - tree.pos_h.xyz;
            let h_norm = clamp(rel.y / max(tree.pos_h.w, 1e-4), 0.0, 1.0);
            let occ = mix(0.20, 0.46, h_norm);
            vis = min(vis, occ);
            if vis < 0.24 {
                return vis;
            }
        }
    }
    return vis;
}

fn alpine_ridge_height(az: f32) -> f32 {
    let r1 = sin(az * 3.0 + 0.6) * 0.065;
    let r2 = sin(az * 7.0 - 1.1) * 0.032;
    let r3 = sin(az * 15.0 + 2.3) * 0.012;
    return 0.035 + max(0.0, r1 + r2 + r3 + 0.055);
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    let t = max(clamp(d.y, 0.0, 1.0), 1e-6);
    // Exact sky gradient exponent `0.5` (`common/photo.rs:705`), scaled for alpine sky luminance.
    let grad = mix(u.sky_horizon.rgb * 1.55, u.sky_zenith.rgb * 1.65, pow(t, 0.5));
    let sun_dot = max(dot(d, u.sun_dir.xyz), 1e-6);
    let halo = pow(sun_dot, 128.0) * 1.4 + pow(sun_dot, 1024.0) * 8.0;
    let sky = grad + u.sun_rad.rgb * halo * 0.14;

    let az = atan2(d.x, d.z);
    let ridge_y = alpine_ridge_height(az);
    let ridge_mask = smoothstep(ridge_y + 0.0028, ridge_y - 0.0028, d.y);
    if ridge_mask > 0.0 {
        let h_norm = clamp((d.y - (ridge_y - 0.065)) / 0.065, 0.0, 1.0);
        let rock_col = vec3<f32>(0.24, 0.31, 0.44);
        let snow_cap = vec3<f32>(1.15, 1.24, 1.38);
        let sun_rim = pow(sun_dot, 6.0) * 0.35 * smoothstep(0.55, 1.0, h_norm);
        let ridge_col = mix(rock_col, snow_cap, smoothstep(0.32, 0.78, h_norm))
            + u.sun_rad.rgb * sun_rim * 0.20;
        let hazy = mix(ridge_col, u.sky_horizon.rgb * 1.45, 0.38);
        return mix(sky, hazy, ridge_mask);
    }
    return sky;
}

fn shade_snow(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, dist: f32) -> vec3<f32> {
    let sun = u.sun_dir.xyz;
    let ndl = max(dot(n, sun), 0.0);
    let ndv = clamp(dot(n, v), 0.001, 0.999999);
    let h = normalize(sun + v);
    let ndh = max(dot(n, h), 0.0);

    let shadow = tree_shadow_factor(p, sun);

    let sss_direct = sample_sss_lut(ndl, ndv);
    let sss_shadow = sample_sss_lut(0.08, ndv);

    // Distance-gated micro-glint sparkle proxy.
    let glint_cell = floor(p.xz * 28.0);
    let sparkle = step(0.997, hash2(glint_cell)) * ndh * exp(-dist * 0.065) * shadow;

    let rough = 0.34;
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    let fres = 0.04 + 0.96 * pow(max(1.0 - ndv, 1e-6), 5.0);
    let spec = (min(d_ggx * fres * ndl * 0.32, 3.0) + sparkle * 1.2) * shadow;

    let hemi = 0.5 + 0.5 * n.y;
    // Cool azure sky hemisphere fill + warm sunlight bounced through Delta-Eddington snow SSS.
    let sky_fill = mix(u.sky_horizon.rgb * 0.95, u.sky_zenith.rgb * 0.90 + u.sky_horizon.rgb * 0.95, hemi);
    let lit = u.sun_rad.rgb * sss_direct * shadow * 0.88
        + sky_fill * sss_shadow * 0.82
        + u.sun_rad.rgb * spec * 0.24;
    let fog = 1.0 - exp(-dist / 420.0);
    return mix(lit, u.sky_horizon.rgb * 1.55, fog);
}

fn shade_tree(hit_p: vec3<f32>, tree: TreeCone, v: vec3<f32>, dist: f32) -> vec3<f32> {
    let base = tree.pos_h.xyz;
    let h = max(tree.pos_h.w, 1e-4);
    let r = tree.rad_seed.x;
    let rel = hit_p - base;
    let h_norm = clamp(rel.y / h, 0.0, 1.0);
    let theta = atan2(rel.z, rel.x);

    // Tiered spruce whorl normal tilts strongly upward on snow-laden bough tops.
    let tiers = 10.0 + 4.0 * fract(tree.rad_seed.y * 0.37);
    let tier_phase = h_norm * tiers + 0.18 * sin(theta * 5.0 + tree.rad_seed.y);
    let tier_f = fract(tier_phase);
    let bough_top = smoothstep(0.32, 0.72, tier_f);
    let radial_len = max(length(rel.xz), 1e-6);
    let cone_n = normalize(vec3<f32>(rel.x, radial_len * (r / h), rel.z));
    let n = normalize(mix(cone_n, vec3<f32>(0.0, 1.0, 0.0), bough_top * 0.58));

    let sun = u.sun_dir.xyz;
    let ndl = max(dot(n, sun), 0.0);
    let rim = pow(max(1.0 - max(dot(n, v), 0.0), 1e-6), 3.0) * max(dot(-v, sun), 0.0);
    let needle = value_noise(vec2<f32>(theta * 18.0 + tree.rad_seed.y, h_norm * 56.0));
    let clump = value_noise(vec2<f32>(theta * 7.5 - tree.rad_seed.y * 0.6, h_norm * 20.0));
    let fine = value_noise(vec2<f32>(theta * 34.0, h_norm * 92.0 + tree.rad_seed.y));
    let dark_pine = vec3<f32>(0.026, 0.062, 0.040) * (0.50 + 0.65 * needle + 0.35 * fine);
    let under_ao = 0.28 + 0.72 * smoothstep(0.08, 0.68, tier_f);
    // Irregular snow pockets clinging to sun-facing upper branch tips (avoid uniform zebra stripes).
    let shelf_raw = bough_top * (0.45 * clump + 0.40 * needle + 0.25 * fine) + 0.14 * ndl;
    let snow_shelf = smoothstep(0.54, 0.80, shelf_raw);
    let albedo = mix(dark_pine * under_ao, vec3<f32>(0.84, 0.90, 0.98), snow_shelf * 0.78);
    let lit = albedo * (u.sun_rad.rgb * (ndl * 0.62 + rim * 0.18) + u.sky_horizon.rgb * 0.68);
    let fog = 1.0 - exp(-dist / 420.0);
    return mix(lit, u.sky_horizon.rgb * 1.55, fog);
}

// ACES Filmic curve matching `common/photo.rs:1253` and default `LIGHT = 0.42` (`ski_stills.rs:2439`).
fn tonemap_srgb(c: vec3<f32>) -> vec3<f32> {
    let e = c * 0.42;
    let mapped = (e * (2.51 * e + 0.03)) / (e * (2.43 * e + 0.59) + 0.14);
    let clamped = max(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1e-6));
    return pow(clamped, vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.params.x);
    let h = u32(u.params.y);
    if gid.x >= w || gid.y >= h {
        return;
    }

    let aspect = f32(w) / f32(h);
    let uv_x = ((f32(gid.x) + 0.5) / f32(w) * 2.0 - 1.0) * aspect * u.params.w;
    let uv_y = (1.0 - (f32(gid.y) + 0.5) / f32(h) * 2.0) * u.params.w;
    let ray_dir = normalize(u.fwd.xyz + u.right.xyz * uv_x + u.up.xyz * uv_y);

    let slope_n = normalize(vec3<f32>(0.0, 1.0, u.params.z));
    let denom = dot(ray_dir, slope_n);
    var best_t = 1e9;
    var hit_kind = 0; // 0 = sky, 1 = snow, 2 = tree
    var hit_tree = 0u;
    var hit_h0 = 0.0;
    var hit_px = 0.01;

    if denom < -1e-4 {
        let t_plane = -dot(u.eye.xyz, slope_n) / denom;
        if t_plane > 0.0 && t_plane < 600.0 {
            var t = clamp(t_plane, 0.01, 600.0);
            let graz = max(abs(denom), 0.14);
            for (var s = 0; s < 3; s++) {
                let p = u.eye.xyz + ray_dir * t;
                let px_eff = (t * 2.0 * u.params.w) / (max(u.params.y, 1.0) * graz);
                let ch = corduroy_height(p.x, p.z, px_eff);
                t -= (p.y - ch) * slope_n.y / denom;
                t = clamp(t, 0.01, 600.0);
                hit_h0 = ch;
                hit_px = px_eff;
            }
            best_t = t;
            hit_kind = 1;
        }
    }

    let vis_count = u32(u.scene.x);
    for (var i = 0u; i < vis_count; i = i + 1u) {
        let tree = trees[i];
        let tc = intersect_tree_full(u.eye.xyz, ray_dir, tree);
        if tc > 0.0 && tc < best_t {
            best_t = tc;
            hit_kind = 2;
            hit_tree = i;
        }
    }

    var rgb: vec3<f32>;
    if hit_kind == 1 {
        let p = u.eye.xyz + ray_dir * best_t;
        let n = slope_normal(p.x, p.z, hit_h0, hit_px);
        rgb = shade_snow(p, n, -ray_dir, best_t);
    } else if hit_kind == 2 {
        let p = u.eye.xyz + ray_dir * best_t;
        rgb = shade_tree(p, trees[hit_tree], -ray_dir, best_t);
    } else {
        rgb = sky_color(ray_dir);
    }

    let srgb = tonemap_srgb(rgb);
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    out_rgba[gid.y * w + gid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"#;

/// Precompute a 64x64 multi-bounce snow subsurface reflectance LUT with single-scattering
/// albedos derived directly from `matsynth::snow::{SWALLOWS, ICE}` (`rho = 560 kg/m^3`,
/// `grain = 0.0002 m` from `At::groomed()`), Delta-Eddington similarity transform with
/// `g_star` in `r_inf`, and reciprocal Chandrasekhar-style two-stream escape factors.
fn bake_snow_sss_lut() -> (Vec<[f32; 4]>, [f64; 3]) {
    let full = (PACKED_RHO / matsynth::snow::ICE).clamp(0.01, 1.0) as f64;
    let round_factor = 1.6_f64;
    let g = 0.86_f64;
    let sigma_s = 1.5 * full / (PACKED_GRAIN_M as f64);
    let mut omega = [0.0_f64; 3];
    for ch in 0..3 {
        let sigma_a = (matsynth::snow::SWALLOWS[ch] as f64) * full * round_factor;
        omega[ch] = sigma_s / (sigma_s + sigma_a);
    }

    let mut lut = Vec::with_capacity(SSS_DIM * SSS_DIM);
    for iv in 0..SSS_DIM {
        let mu_v = (iv as f64) / ((SSS_DIM - 1) as f64);
        for is in 0..SSS_DIM {
            let mu_s = (is as f64) / ((SSS_DIM - 1) as f64);
            let mut rgb = [0.0_f32; 4];
            for ch in 0..3 {
                let w = omega[ch];
                let g2 = g * g;
                let w_star = ((1.0 - g2) * w) / (1.0 - g2 * w);
                let g_star = g / (1.0 + g);
                let a_sim = ((1.0 - w_star) / (1.0 - w_star * g_star)).sqrt();
                let r_inf = ((1.0 - a_sim) / (1.0 + a_sim)).clamp(0.0, 1.0);
                // Reciprocal Chandrasekhar H-function approximation normalized for HDR radiance.
                let h_s = (1.0 + 2.0 * mu_s) / (1.0 + 2.0 * a_sim * mu_s);
                let h_v = (1.0 + 2.0 * mu_v) / (1.0 + 2.0 * a_sim * mu_v);
                let diffuse_sss = r_inf * (0.28 + 0.72 * mu_s) * (0.14 * h_s * h_v).clamp(0.0, 1.05);
                let direct_lambert = r_inf * mu_s * 0.78;
                // Preserve subtle blue bias in deep shadow bounce where red is swallowed more strongly.
                let shadow_tint = if ch == 0 {
                    0.92
                } else if ch == 1 {
                    0.97
                } else {
                    1.02
                };
                let val = (direct_lambert + diffuse_sss * shadow_tint).clamp(0.0, 1.45);
                rgb[ch] = val as f32;
            }
            rgb[3] = 1.0;
            lut.push(rgb);
        }
    }
    (lut, omega)
}

/// Bake a truly periodic 512x512 packed-snow micro-relief height tile from
/// `matsynth::snow::look(&At::groomed())` (isotropic packed relief toroidally blended).
fn bake_matsynth_snow_tile() -> (Vec<f32>, f32) {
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

    let mut tile = Vec::with_capacity(SNOW_TILE_DIM * SNOW_TILE_DIM);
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
            let h = (w00 * raw_sample(x, z)
                + w10 * raw_sample(x - SNOW_TILE_SPAN_M, z)
                + w01 * raw_sample(x, z - SNOW_TILE_SPAN_M)
                + w11 * raw_sample(x - SNOW_TILE_SPAN_M, z - SNOW_TILE_SPAN_M))
                / norm;
            tile.push(h.clamp(-0.04, 0.04));
        }
    }

    let mut max_seam = 0.0_f32;
    for iz in 0..SNOW_TILE_DIM {
        let a = tile[iz * SNOW_TILE_DIM];
        let b = tile[iz * SNOW_TILE_DIM + (SNOW_TILE_DIM - 1)];
        max_seam = max_seam.max((a - b).abs());
    }
    for ix in 0..SNOW_TILE_DIM {
        let a = tile[ix];
        let b = tile[(SNOW_TILE_DIM - 1) * SNOW_TILE_DIM + ix];
        max_seam = max_seam.max((a - b).abs());
    }
    (tile, max_seam)
}

/// Mirrors `ski_stills.rs::run_edge(z)`.
fn run_edge_rs(z: f32) -> f32 {
    15.0 + 2.2 * (z * 0.045).sin() + 0.9 * (z * 0.13 + 1.0).sin()
}

/// Full deterministic `ski_stills.rs::beside(&slope)` forest (`i in -16..=16, j in -12..=44`).
fn build_beside_trees(slope: &Slope) -> Vec<TreeCone> {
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
            let r = 0.19 * h;
            let y = slope.column(x, z).bed;
            let center_y = y + 0.5 * h;
            let bound_r = (r * r + 0.25 * h * h).sqrt();
            out.push(TreeCone {
                pos_h: [x, y, z, h],
                rad_seed: [r, hash(i as f32, j as f32, 9.0) * 99.0, bound_r, center_y],
            });
        }
    }
    out
}

/// Per-frame CPU frustum cull + sun-side shadow-corridor cull against the full `beside(&slope)` forest.
fn cull_trees_for_frame(all: &[TreeCone], u: &CarveUniforms) -> (Vec<TreeCone>, usize, usize) {
    let eye = Vec3::new(u.eye[0], u.eye[1], u.eye[2]);
    let fwd = Vec3::new(u.fwd[0], u.fwd[1], u.fwd[2]);
    let right = Vec3::new(u.right[0], u.right[1], u.right[2]);
    let up = Vec3::new(u.up[0], u.up[1], u.up[2]);
    let sun = Vec3::new(u.sun_dir[0], u.sun_dir[1], u.sun_dir[2]);
    let aspect = u.params[0] / u.params[1].max(1.0);
    let tan_v = u.params[3];
    let tan_h = tan_v * aspect;

    let mut vis: Vec<(f32, TreeCone)> = Vec::new();
    let mut shad: Vec<(f32, TreeCone)> = Vec::new();
    for &t in all {
        let center = Vec3::new(t.pos_h[0], t.rad_seed[3], t.pos_h[2]);
        let br = t.rad_seed[2];
        let rel = center - eye;
        let z = rel.dot(fwd);
        if z > -br && z < 260.0 {
            let x = rel.dot(right).abs();
            let y = rel.dot(up).abs();
            let zc = z.max(1.0);
            if x <= zc * tan_h + br * 1.15 && y <= zc * tan_v + br * 1.15 {
                vis.push((z, t));
            }
        }
        // Only trees on the sun side of the piste corridor near the camera can shadow visible snow.
        let to_cam_z = t.pos_h[2] - eye.z;
        if to_cam_z > -18.0 && to_cam_z < 90.0 && t.pos_h[0].signum() == sun.x.signum() {
            let dist_sq = (t.pos_h[0] - eye.x).powi(2) + to_cam_z * to_cam_z;
            if dist_sq < 95.0 * 95.0 {
                shad.push((dist_sq, t));
            }
        }
    }
    vis.sort_by(|a, b| a.0.total_cmp(&b.0));
    shad.sort_by(|a, b| a.0.total_cmp(&b.0));
    vis.truncate(MAX_ACTIVE_VIS);
    shad.truncate(MAX_ACTIVE_SHAD);
    let vis_n = vis.len();
    let shad_n = shad.len();
    let mut packed = Vec::with_capacity(MAX_UPLOAD_TREES.max(1));
    for (_, t) in vis {
        packed.push(t);
    }
    for (_, t) in shad {
        packed.push(t);
    }
    if packed.is_empty() {
        packed.push(TreeCone {
            pos_h: [0.0; 4],
            rad_seed: [0.0; 4],
        });
    }
    (packed, vis_n, shad_n)
}

fn build_carve_uniforms(width: u32, height: u32, time_s: f32, target_z: f32) -> CarveUniforms {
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

    let sun_base = (eye - target).with_y(0.0).normalize();
    let sun_dir = (Quat::from_rotation_y((-52.0_f32).to_radians()) * sun_base + Vec3::Y * 0.65)
        .normalize();

    let fov = 0.50_f32;
    CarveUniforms {
        eye: [eye.x, eye.y, eye.z, 1.0],
        right: [right.x, right.y, right.z, 0.0],
        up: [up.x, up.y, up.z, 0.0],
        fwd: [fwd.x, fwd.y, fwd.z, 0.0],
        sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
        sun_rad: [4.6, 4.1, 3.5, 0.0],
        sky_horizon: [0.62, 0.74, 0.92, 0.0],
        sky_zenith: [0.10, 0.24, 0.62, 0.0],
        params: [width as f32, height as f32, slope.fall, (fov * 0.5).tan()],
        scene: [0.0, 0.0, SNOW_TILE_SPAN_M, COMB_PERIOD_M],
    }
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
    let psnr = if rmse > 1e-12 {
        -20.0 * rmse.log10()
    } else {
        99.99
    };
    let la = mean_luma(a);
    let lb = mean_luma(b);
    let luma_delta_pct = ((la - lb) / lb.max(1e-6)) * 100.0;
    (luma_delta_pct, rmse, psnr)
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let live_out = args.first().map_or("/tmp/carve_live_w2.png", String::as_str);
    let ref_path = args.get(1).map(String::as_str);

    let slope = Slope::groomed(20.0);
    let t_bake = Instant::now();
    let (sss_lut, omega) = bake_snow_sss_lut();
    let (snow_tile, max_seam) = bake_matsynth_snow_tile();
    let all_trees = build_beside_trees(&slope);
    let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;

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
    let req_features = if has_ts {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("carve_live_w2_device"),
        required_features: req_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("wgpu device");

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_live_w2"),
        source: wgpu::ShaderSource::Wgsl(CARVE_WGSL.into()),
    });
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_u"),
        size: std::mem::size_of::<CarveUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_bytes = (LIVE_W as u64) * (LIVE_H as u64) * 4;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_read"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sss_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_sss_lut"),
        size: (sss_lut.len() * std::mem::size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&sss_buf, 0, bytemuck::cast_slice(&sss_lut));

    let tile_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_snow_tile"),
        size: (snow_tile.len() * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&tile_buf, 0, bytemuck::cast_slice(&snow_tile));

    let tree_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_trees"),
        size: (MAX_UPLOAD_TREES * std::mem::size_of::<TreeCone>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let ts_period_ns = if has_ts {
        queue.get_timestamp_period() as f64
    } else {
        0.0
    };
    let ts_set = has_ts.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("carve_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let ts_resolve = has_ts.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_ts_resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let ts_read = has_ts.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carve_ts_read"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let ro_buf_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("carve_w2_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ro_buf_entry(2),
            ro_buf_entry(3),
            ro_buf_entry(4),
        ],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("carve_w2_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sss_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tile_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: tree_buf.as_entire_binding(),
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("carve_w2_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("carve_w2_pipe"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let render_one = |u_base: &CarveUniforms, w: u32, h: u32| -> (f64, Option<f64>, usize, usize) {
        let (packed_trees, vis_n, shad_n) = cull_trees_for_frame(&all_trees, u_base);
        let mut uf = *u_base;
        uf.scene[0] = vis_n as f32;
        uf.scene[1] = shad_n as f32;
        queue.write_buffer(&tree_buf, 0, bytemuck::cast_slice(&packed_trees));
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&uf));

        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_w2_enc"),
        });
        {
            let ts_writes = ts_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("carve_w2_pass"),
                timestamp_writes: ts_writes,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        if let (Some(qs), Some(res), Some(dst)) = (&ts_set, &ts_resolve, &ts_read) {
            enc.resolve_query_set(qs, 0..2, res, 0);
            enc.copy_buffer_to_buffer(res, 0, dst, 0, 16);
        }
        let idx = queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        });
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = ts_read.as_ref().and_then(|dst| {
            let slice = dst.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rx.recv().ok()?.ok()?;
            let view = slice.get_mapped_range().ok()?;
            let vals: [u64; 2] = bytemuck::pod_read_unaligned(&view);
            drop(view);
            dst.unmap();
            let dt = vals[1].saturating_sub(vals[0]);
            Some((dt as f64) * ts_period_ns * 1e-6)
        });
        (wall_ms, gpu_ms, vis_n, shad_n)
    };
    let readback = |w: u32, h: u32| -> Vec<u8> {
        let nbytes = (w as u64) * (h as u64) * 4;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_w2_copy"),
        });
        enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, nbytes);
        queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..nbytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().expect("map channel").expect("map read");
        let data = slice.get_mapped_range().expect("map range").to_vec();
        read_buf.unmap();
        data
    };

    let u0 = build_carve_uniforms(LIVE_W, LIVE_H, 0.0, 0.0);
    for _ in 0..WARMUP_FRAMES {
        let _ = render_one(&u0, LIVE_W, LIVE_H);
    }

    let mut wall_times = Vec::with_capacity(MOTION_FRAMES);
    let mut gpu_times = Vec::with_capacity(MOTION_FRAMES);
    let mut lumas = Vec::with_capacity(MOTION_FRAMES);
    let mut last_vis = 0usize;
    let mut last_shad = 0usize;
    let mut frame0_rgba = Vec::new();
    for f in 0..MOTION_FRAMES {
        let time_s = f as f32 / 24.0;
        let target_z = f as f32 * 0.45;
        let uf = build_carve_uniforms(LIVE_W, LIVE_H, time_s, target_z);
        let (wall_ms, gpu_ms, vn, sn) = render_one(&uf, LIVE_W, LIVE_H);
        wall_times.push(wall_ms);
        last_vis = vn;
        last_shad = sn;
        if let Some(gm) = gpu_ms {
            gpu_times.push(gm);
        }
        let rgba = readback(LIVE_W, LIVE_H);
        lumas.push(mean_luma(&rgba));
        if f == 0 {
            image::save_buffer(live_out, &rgba, LIVE_W, LIVE_H, image::ColorType::Rgba8)
                .expect("save frame 0");
            frame0_rgba = rgba;
        } else if f == 12 {
            image::save_buffer(
                &live_out.replace(".png", "_f12.png"),
                &rgba,
                LIVE_W,
                LIVE_H,
                image::ColorType::Rgba8,
            )
            .expect("save frame 12");
        }
    }

    wall_times.sort_by(f64::total_cmp);
    let wall_p50 = wall_times[wall_times.len() / 2];
    let wall_max = *wall_times.last().unwrap_or(&0.0);
    let luma_min = lumas.iter().copied().fold(f64::INFINITY, f64::min);
    let luma_max = lumas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let luma_mean = lumas.iter().sum::<f64>() / lumas.len() as f64;
    let drift_pct = ((luma_max - luma_min) / luma_mean.max(1e-6)) * 100.0;

    println!("=== #1053 carve_live (Wave 2 Kintsugi v2) ===");
    println!("adapter: {} ({:?}) | timestamp_query={has_ts}", info.name, info.backend);
    println!(
        "optics (matsynth::snow SWALLOWS/ICE, rho={PACKED_RHO}, grain={PACKED_GRAIN_M}): omega=[{:.6}, {:.6}, {:.6}] exposure={EXPOSURE} (ACES Filmic)",
        omega[0], omega[1], omega[2]
    );
    println!(
        "startup bakes: sss_lut={SSS_DIM}x{SSS_DIM} ({}B) snow_tile={SNOW_TILE_DIM}x{SNOW_TILE_DIM} ({}B, span={SNOW_TILE_SPAN_M:.4}m, max_seam={max_seam:.6}m) forest={} (last frame active vis={last_vis} shad={last_shad}) | bake={bake_ms:.1}ms",
        sss_lut.len() * 16,
        snow_tile.len() * 4,
        all_trees.len()
    );
    println!(
        "1920x1080 x {MOTION_FRAMES} moving frames (submit+poll wall, cull+write_buffer+readback excluded): p50={wall_p50:.3}ms max={wall_max:.3}ms (budget 16.67ms)"
    );
    if !gpu_times.is_empty() {
        gpu_times.sort_by(f64::total_cmp);
        let gp50 = gpu_times[gpu_times.len() / 2];
        let gmax = *gpu_times.last().unwrap_or(&0.0);
        println!("GPU pass timestamps (compute only): p50={gp50:.3}ms max={gmax:.3}ms");
    } else {
        println!("GPU pass timestamps: unavailable on adapter");
    }
    println!(
        "temporal luma (includes sweeping tree shadows): min={luma_min:.2} mean={luma_mean:.2} max={luma_max:.2} drift={drift_pct:.3}%"
    );
    println!(
        "saved: f0={live_out} f12={}",
        live_out.replace(".png", "_f12.png")
    );

    if let Some(rp) = ref_path {
        if Path::new(rp).exists() {
            let ext = image::open(rp).expect("open reference image").to_rgba8();
            let (ew, eh) = ext.dimensions();
            let (cmp_live, cmp_ref, cw, ch) = if (ew, eh) == (LIVE_W, LIVE_H) {
                (frame0_rgba.clone(), ext.into_raw(), LIVE_W, LIVE_H)
            } else {
                let uref = build_carve_uniforms(REF_W, REF_H, 0.0, 0.0);
                let _ = render_one(&uref, REF_W, REF_H);
                let gpu_ref = readback(REF_W, REF_H);
                let resized = image::imageops::resize(
                    &ext,
                    REF_W,
                    REF_H,
                    image::imageops::FilterType::Triangle,
                )
                .into_raw();
                (gpu_ref, resized, REF_W, REF_H)
            };
            let (luma_d, rmse, psnr) = compare_rgba(&cmp_live, &cmp_ref);
            let sbs_out = live_out.replace(".png", "_sbs.png");
            save_side_by_side(&sbs_out, &cmp_live, &cmp_ref, cw, ch);
            println!(
                "external ref compare ({rp}, {cw}x{ch}): luma_delta={luma_d:+.2}% RMSE={rmse:.4} PSNR={psnr:.2}dB | sbs={sbs_out}"
            );
        } else {
            println!("external ref compare skipped: {rp} not found");
        }
    }
}
