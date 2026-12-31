// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ping-pong GPU compute resource pool, Naga/device WGSL validation helpers,
//! and dual CPU (`std::thread::scope`) / `wgpu` compute backends.

use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::task::{Context, Poll, Waker};

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::gpu_scratch::{
    ComputeBinding, create_buffer_bind_group, create_compute_bgl, create_compute_pipelines,
    create_readback_buffer, create_storage_buffer, create_storage_init_buffer, create_texture_2d,
    create_uniform_buffer, encode_compute_pass, read_mapped_pod_into,
};
use wgpu::naga::{
    front::wgsl as naga_wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

use crate::aeolian::AEOLIAN_DUNES_WGSL;
use crate::colorize::COLORIZE_LUT_WGSL;
use crate::erosion::{STREAM_POWER_EROSION_WGSL, THERMAL_EROSION_WGSL};
use crate::field::{
    HeightField, MaskData, MaskField, RoadsideField, ScatterPoint, TerrainChunkOutput,
};
use crate::glaciation::GLACIATION_SIA_WGSL;
use crate::graph::{CombineOp, NoiseFbmConfig, TerrainNode, TerrainNodeKind};
use crate::hydrology::RIVER_FLOW_CARVE_WGSL;
use crate::noise::{
    DOMAIN_WARP_WGSL, FBM_WGSL, RIDGED_WGSL, fold_seed_u64, generate_noise_heightfield, hash2_u32,
};
use crate::roads::ROADSIDE_GRADE_WGSL;
use crate::vector::VECTOR_POISSON_JACOBI_WGSL;
use crate::{Result, TerrainError};

/// Poll a future to completion using a zero-overhead `Waker::noop()`.
pub(crate) fn block_on_waker<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Request a default hardware `wgpu::Device` & `wgpu::Queue` (Metal / Vulkan / DX12 / WebGPU).
/// Returns `None` in headless environments without a GPU adapter.
#[must_use]
pub fn try_create_default_wgpu_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::default();
    let adapter = block_on_waker(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let (device, queue) = block_on_waker(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("foreplay_terrain_compute"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::default(),
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// WGSL compute shader for combining two heightfields (`Add`, `Subtract`, `Multiply`, `Min`, `Max`, `Lerp`)
/// with optional per-cell modulation mask (`u_comb.dims.w != 0u`).
pub const TERRAIN_COMBINE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Binary Combine Compute Shader
struct CombineUniforms {
    dims: vec4<u32>,   // [w, h, op, has_mask]
    params: vec4<f32>, // [weight, 0, 0, 0]
};

@group(0) @binding(0) var<uniform> u_comb: CombineUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<f32>;
@group(0) @binding(2) var<storage, read> src_b: array<f32>;
@group(0) @binding(3) var<storage, read> src_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_out: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_comb.dims.x;
    let h = u_comb.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let a = src_a[idx];
    let b = src_b[idx];
    var weight = u_comb.params.x;
    if (u_comb.dims.w != 0u) {
        weight = clamp(src_mask[idx] * weight, 0.0, 1.0);
    }
    var res = a;
    switch (u_comb.dims.z) {
        case 0u: { res = a + b * weight; }
        case 1u: { res = a - b * weight; }
        case 2u: { res = a * mix(1.0, b, weight); }
        case 3u: { res = min(a, b); }
        case 4u: { res = max(a, b); }
        default: { res = mix(a, b, clamp(weight, 0.0, 1.0)); }
    }
    dst_out[idx] = res;
}
"#;

/// WGSL compute shader computing slope (radians) and Laplacian curvature from a heightfield.
pub const TERRAIN_ANALYTICAL_MASKS_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Analytical Slope & Curvature Shader
struct AnalyticalUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ana: AnalyticalUniforms;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_slope_curv: array<vec2<f32>>;

fn read_h(ix: i32, iz: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, h - 1);
    return heights[u32(cz) * u32(w) + u32(cx)];
}

@compute @workgroup_size(8, 8, 1)
fn cs_analytical_masks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_ana.dims.x);
    let h = i32(u_ana.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let cell_size = max(u_ana.params.x, 1e-5);
    let x_lo = max(x - 1, 0);
    let x_hi = min(x + 1, w - 1);
    let z_lo = max(z - 1, 0);
    let z_hi = min(z + 1, h - 1);

    let dx = f32(max(x_hi - x_lo, 1)) * cell_size;
    let dz = f32(max(z_hi - z_lo, 1)) * cell_size;
    let dh_dx = (read_h(x_hi, z, w, h) - read_h(x_lo, z, w, h)) / dx;
    let dh_dz = (read_h(x, z_hi, w, h) - read_h(x, z_lo, w, h)) / dz;
    let slope_rad = atan2(sqrt(dh_dx * dh_dx + dh_dz * dh_dz), 1.0);

    let hc = read_h(x, z, w, h);
    let hl = read_h(x - 1, z, w, h);
    let hr = read_h(x + 1, z, w, h);
    let hd = read_h(x, z - 1, w, h);
    let hu = read_h(x, z + 1, w, h);
    let inv_c2 = 1.0 / (cell_size * cell_size);
    let laplacian = (hl - 2.0 * hc + hr + hd - 2.0 * hc + hu) * inv_c2;

    out_slope_curv[gid.y * u_ana.dims.x + gid.x] = vec2<f32>(slope_rad, laplacian);
}
"#;

/// Uniform payload for [`TERRAIN_COMBINE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCombineUniforms {
    pub dims: [u32; 4],
    pub params: [f32; 4],
}

/// Uniform payload for [`TERRAIN_HYDRAULIC_STEP_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuHydraulicStepUniforms {
    /// `[width, height, step_idx, 0]`
    pub dims: [u32; 4],
    /// `[cell_size, rain_rate, evaporation, sediment_capacity]`
    pub sim0: [f32; 4],
    /// `[erode_rate, deposit_rate, 0.0, 0.0]`
    pub sim1: [f32; 4],
}

/// Uniform payload for [`TERRAIN_THERMAL_EXACT_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuThermalStepUniforms {
    /// `[width, height, step_idx, 0]`
    pub dims: [u32; 4],
    /// `[cell_size, tan_talus, transfer_rate, 0.0]`
    pub params: [f32; 4],
}

/// Uniform payload for [`TERRAIN_CLIFF_STRATA_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCliffStrataUniforms {
    /// `[width, height, lut_len, cliff_seed]`
    pub dims: [u32; 4],
    /// `[bounds_min.x, bounds_min.y, cell_size, strata_seed_u32_bits]`
    pub bounds_cell: [f32; 4],
    /// `[strata_seed, fold_seed1, strata_lut_period, fold_amplitude_m]`
    pub strata_seeds: [u32; 4],
    /// `[lut_period_m, fold_amplitude_m, fold_frequency, dip_x]`
    pub strata_f0: [f32; 4],
    /// `[dip_z, disp_scale_m, strata_ledge_gain, fracture_slope_deg]`
    pub cliff_f0: [f32; 4],
    /// `[triplanar_sharpness, detail_frequency, fracture_gain, 0.0]`
    pub cliff_f1: [f32; 4],
}

/// Uniform payload for [`TERRAIN_TERRACE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuTerraceUniforms {
    /// `[width, height, steps, mode]`
    pub dims: [u32; 4],
    /// `[min_h, inv_span, sharpness, strength]`
    pub params: [f32; 4],
}

/// Uniform payload for [`TERRAIN_NORMALIZE_WARP_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuNormalizeWarpUniforms {
    /// `[width, height, mode, seed]` (`0=affine`, `1=normalize01`, `2=domain_warp`)
    pub dims: [u32; 4],
    /// `[min_v, inv_span, scale, bias]`
    pub params0: [f32; 4],
    /// `[warp_amp, warp_freq, cell_size, 0.0]`
    pub params1: [f32; 4],
}

/// WGSL compute shader executing one conservative Eulerian shallow-water hydraulic erosion step
/// (virtual 4-pipe outflow/inflow gather, capacity erosion/deposition, wet hillslope creep).
pub const TERRAIN_HYDRAULIC_STEP_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Eulerian Hydraulic Erosion Step Shader
struct HydraulicStepUniforms {
    dims: vec4<u32>,
    sim0: vec4<f32>, // [cell_size, rain_rate, evaporation, sediment_capacity]
    sim1: vec4<f32>, // [erode_rate, deposit_rate, 0, 0]
};

@group(0) @binding(0) var<uniform> u_hy: HydraulicStepUniforms;
@group(0) @binding(1) var<storage, read> in_state: array<vec4<f32>>;  // [height, water, sed, 0]
@group(0) @binding(2) var<storage, read> in_accum: array<vec4<f32>>;  // [flow_acc, sed_acc, erode_acc, 0]
@group(0) @binding(3) var<storage, read_write> out_state: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_accum: array<vec4<f32>>;

fn load_state(x: i32, z: i32, w: i32, h: i32) -> vec4<f32> {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_state[u32(cz) * u32(w) + u32(cx)];
}

fn pipe_outflow(x: i32, z: i32, w: i32, h: i32, rain: f32) -> vec4<f32> {
    let st = load_state(x, z, w, h);
    let wc = st.y + rain;
    let hc = st.x + wc;
    var f = vec4<f32>(0.0, 0.0, 0.0, 0.0); // L, R, D, U
    if (x > 0) {
        let nb = load_state(x - 1, z, w, h);
        f.x = max(hc - (nb.x + nb.y + rain), 0.0);
    }
    if (x + 1 < w) {
        let nb = load_state(x + 1, z, w, h);
        f.y = max(hc - (nb.x + nb.y + rain), 0.0);
    }
    if (z > 0) {
        let nb = load_state(x, z - 1, w, h);
        f.z = max(hc - (nb.x + nb.y + rain), 0.0);
    }
    if (z + 1 < h) {
        let nb = load_state(x, z + 1, w, h);
        f.w = max(hc - (nb.x + nb.y + rain), 0.0);
    }
    let f_sum = f.x + f.y + f.z + f.w;
    if (f_sum > 1e-8) {
        let scale = min(wc / (f_sum * 0.5), 0.45);
        f = f * scale;
    }
    return f;
}

@compute @workgroup_size(8, 8, 1)
fn cs_hydraulic_erosion_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_hy.dims.x);
    let h = i32(u_hy.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_hy.dims.x + gid.x;
    let cell_size = max(u_hy.sim0.x, 1e-4);
    let rain = max(u_hy.sim0.y, 0.0);
    let evap = clamp(u_hy.sim0.z, 0.01, 0.95);
    let cap_k = max(u_hy.sim0.w, 0.0);
    let erode_rate = clamp(u_hy.sim1.x, 0.0, 1.0);
    let deposit_rate = clamp(u_hy.sim1.y, 0.0, 1.0);

    let st = in_state[idx];
    let ac = in_accum[idx];
    if (w < 2 || h < 2) {
        out_state[idx] = st;
        out_accum[idx] = ac;
        return;
    }

    let f_out = pipe_outflow(x, z, w, h, rain);
    let out_sum = f_out.x + f_out.y + f_out.z + f_out.w;

    var in_sum = 0.0;
    var f_l_r = 0.0;
    var f_r_l = 0.0;
    var f_d_u = 0.0;
    var f_u_d = 0.0;
    var sed_in = 0.0;

    if (x > 0) {
        let fn_l = pipe_outflow(x - 1, z, w, h, rain);
        let nb = load_state(x - 1, z, w, h);
        let nb_w = nb.y + rain;
        let nb_out = fn_l.x + fn_l.y + fn_l.z + fn_l.w;
        f_l_r = fn_l.y;
        in_sum = in_sum + f_l_r;
        if (nb_w > 1e-8 && nb_out > 0.0) {
            let frac = min(nb_out / nb_w, 0.95);
            sed_in = sed_in + nb.z * frac * (f_l_r / nb_out);
        }
    }
    if (x + 1 < w) {
        let fn_r = pipe_outflow(x + 1, z, w, h, rain);
        let nb = load_state(x + 1, z, w, h);
        let nb_w = nb.y + rain;
        let nb_out = fn_r.x + fn_r.y + fn_r.z + fn_r.w;
        f_r_l = fn_r.x;
        in_sum = in_sum + f_r_l;
        if (nb_w > 1e-8 && nb_out > 0.0) {
            let frac = min(nb_out / nb_w, 0.95);
            sed_in = sed_in + nb.z * frac * (f_r_l / nb_out);
        }
    }
    if (z > 0) {
        let fn_d = pipe_outflow(x, z - 1, w, h, rain);
        let nb = load_state(x, z - 1, w, h);
        let nb_w = nb.y + rain;
        let nb_out = fn_d.x + fn_d.y + fn_d.z + fn_d.w;
        f_d_u = fn_d.w;
        in_sum = in_sum + f_d_u;
        if (nb_w > 1e-8 && nb_out > 0.0) {
            let frac = min(nb_out / nb_w, 0.95);
            sed_in = sed_in + nb.z * frac * (f_d_u / nb_out);
        }
    }
    if (z + 1 < h) {
        let fn_u = pipe_outflow(x, z + 1, w, h, rain);
        let nb = load_state(x, z + 1, w, h);
        let nb_w = nb.y + rain;
        let nb_out = fn_u.x + fn_u.y + fn_u.z + fn_u.w;
        f_u_d = fn_u.z;
        in_sum = in_sum + f_u_d;
        if (nb_w > 1e-8 && nb_out > 0.0) {
            let frac = min(nb_out / nb_w, 0.95);
            sed_in = sed_in + nb.z * frac * (f_u_d / nb_out);
        }
    }

    let w_old = st.y + rain;
    let w_new = max(w_old - out_sum + in_sum, 0.0);
    let vx = f_l_r - f_out.x + f_out.y - f_r_l;
    let vz = f_d_u - f_out.z + f_out.w - f_u_d;
    let speed = sqrt(vx * vx + vz * vz);

    let x_lo = max(x - 1, 0);
    let x_hi = min(x + 1, w - 1);
    let z_lo = max(z - 1, 0);
    let z_hi = min(z + 1, h - 1);
    let dx = f32(max(x_hi - x_lo, 1)) * cell_size;
    let dz = f32(max(z_hi - z_lo, 1)) * cell_size;
    let hl = load_state(x_lo, z, w, h).x;
    let hr = load_state(x_hi, z, w, h).x;
    let hd = load_state(x, z_lo, w, h).x;
    let hu = load_state(x, z_hi, w, h).x;
    let gx = (hr - hl) / dx;
    let gz = (hu - hd) / dz;
    let g_mag = sqrt(gx * gx + gz * gz);
    let sin_alpha = max(g_mag / sqrt(1.0 + g_mag * g_mag), 0.015);
    let capacity = cap_k * sin_alpha * speed * 0.4;

    var min_nb = st.x;
    var avg_nb = 0.0;
    var nb_cnt = 0.0;
    if (x > 0) { let v = load_state(x - 1, z, w, h).x; min_nb = min(min_nb, v); avg_nb = avg_nb + v; nb_cnt = nb_cnt + 1.0; }
    if (x + 1 < w) { let v = load_state(x + 1, z, w, h).x; min_nb = min(min_nb, v); avg_nb = avg_nb + v; nb_cnt = nb_cnt + 1.0; }
    if (z > 0) { let v = load_state(x, z - 1, w, h).x; min_nb = min(min_nb, v); avg_nb = avg_nb + v; nb_cnt = nb_cnt + 1.0; }
    if (z + 1 < h) { let v = load_state(x, z + 1, w, h).x; min_nb = min(min_nb, v); avg_nb = avg_nb + v; nb_cnt = nb_cnt + 1.0; }
    avg_nb = avg_nb / max(nb_cnt, 1.0);

    var s_remain = st.z;
    if (w_old > 1e-8 && out_sum > 0.0) {
        s_remain = st.z * (1.0 - min(out_sum / w_old, 0.95));
    }
    var s = s_remain + sed_in;
    var h_cur = st.x;
    var sed_delta = 0.0;
    var erode_delta = 0.0;

    if (s < capacity && h_cur > min_nb) {
        let max_carve = min((h_cur - min_nb) * 0.35, 0.2 * cell_size);
        let delta = min((capacity - s) * erode_rate * 0.16, max_carve);
        h_cur = h_cur - delta;
        s = s + delta;
        erode_delta = erode_delta + delta;
    } else if (s > capacity) {
        let delta = (s - capacity) * deposit_rate * 0.35;
        h_cur = h_cur + delta;
        s = s - delta;
        sed_delta = sed_delta + delta;
    }
    if (w_old > 1e-4 && h_cur > avg_nb) {
        let creep = (h_cur - avg_nb) * 0.08;
        h_cur = h_cur - creep;
        s = s + creep;
        erode_delta = erode_delta + creep;
    }

    out_state[idx] = vec4<f32>(h_cur, w_new * (1.0 - evap), s, 0.0);
    out_accum[idx] = vec4<f32>(ac.x + speed + out_sum, ac.y + sed_delta, ac.z + erode_delta, 0.0);
}
"#;

/// WGSL compute shader executing one exact 8-neighbor mass-conserving thermal talus
/// relaxation pass matching [`crate::erosion::erode_thermal`] via race-free gather.
pub const TERRAIN_THERMAL_EXACT_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Exact Gather Thermal Erosion Shader
struct ThermalStepUniforms {
    dims: vec4<u32>,
    params: vec4<f32>, // [cell_size, tan_talus, rate, 0]
};

@group(0) @binding(0) var<uniform> u_th: ThermalStepUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<f32>;
@group(0) @binding(2) var<storage, read> in_scree: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_height: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_scree: array<f32>;

fn read_h_clamped(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)];
}

fn cell_outflow_stats(cx: i32, cz: i32, w: i32, h: i32, cell_size: f32, tan_talus: f32, rate: f32) -> vec2<f32> {
    let hc = read_h_clamped(cx, cz, w, h);
    var max_ex = 0.0;
    var tot_ex = 0.0;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dz == 0) {
                continue;
            }
            let nx = cx + dx;
            let nz = cz + dz;
            if (nx < 0 || nz < 0 || nx >= w || nz >= h) {
                continue;
            }
            let d_mul = select(1.41421356, 1.0, dx == 0 || dz == 0);
            let talus = tan_talus * cell_size * d_mul;
            let diff = hc - read_h_clamped(nx, nz, w, h);
            if (diff > talus) {
                let ex = diff - talus;
                tot_ex = tot_ex + ex;
                max_ex = max(max_ex, ex);
            }
        }
    }
    if (tot_ex > 1e-8 && max_ex > 0.0) {
        let transfer = rate * 0.5 * max_ex;
        return vec2<f32>(transfer, transfer / tot_ex);
    }
    return vec2<f32>(0.0, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_thermal_erosion_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_th.dims.x);
    let h = i32(u_th.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_th.dims.x + gid.x;
    let hc = in_height[idx];
    if (w < 2 || h < 2) {
        out_height[idx] = hc;
        out_scree[idx] = in_scree[idx];
        return;
    }
    let cell_size = max(u_th.params.x, 1e-4);
    let tan_talus = max(u_th.params.y, 1e-4);
    let rate = clamp(u_th.params.z, 0.0, 0.9);

    let self_stats = cell_outflow_stats(x, z, w, h, cell_size, tan_talus, rate);
    var flux = -self_stats.x;
    var scree_gain = 0.0;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dz == 0) {
                continue;
            }
            let nx = x + dx;
            let nz = z + dz;
            if (nx < 0 || nz < 0 || nx >= w || nz >= h) {
                continue;
            }
            let d_mul = select(1.41421356, 1.0, dx == 0 || dz == 0);
            let talus = tan_talus * cell_size * d_mul;
            let hn = read_h_clamped(nx, nz, w, h);
            let diff = hn - hc;
            if (diff > talus) {
                let nb_stats = cell_outflow_stats(nx, nz, w, h, cell_size, tan_talus, rate);
                let give = (diff - talus) * nb_stats.y;
                flux = flux + give;
                scree_gain = scree_gain + give;
            }
        }
    }

    out_height[idx] = hc + flux;
    out_scree[idx] = in_scree[idx] + scree_gain;
}
"#;

/// WGSL compute shader evaluating 2.7D stratified rock hardness and triplanar cliff
/// vertical displacement on a heightfield grid matching [`TerrainNodeKind::Cliff27D`].
pub const TERRAIN_CLIFF_STRATA_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain 2.7D Cliff Strata Grid Compute Shader
struct CliffStrataUniforms {
    dims: vec4<u32>,         // [w, h, lut_len, cliff_seed]
    bounds_cell: vec4<f32>,  // [bounds_min.x, bounds_min.y, cell_size, 0]
    strata_seeds: vec4<u32>, // [strata_seed0, strata_seed1, cliff_s1, cliff_s2]
    strata_f0: vec4<f32>,    // [lut_period_m, fold_amp_m, fold_freq, dip_x]
    cliff_f0: vec4<f32>,     // [dip_z, disp_scale_m, strata_ledge_gain, fracture_slope_deg]
    cliff_f1: vec4<f32>,     // [triplanar_sharpness, detail_freq, fracture_gain, tri_slope_thresh_deg]
};

@group(0) @binding(0) var<uniform> u_cs: CliffStrataUniforms;
@group(0) @binding(1) var<storage, read> strata_lut: array<f32>;
@group(0) @binding(2) var<storage, read> in_height: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_height: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_masks: array<vec2<f32>>; // [cliff_factor, hardness]

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}

fn simplex_corner(cx: f32, cy: f32, gi: i32, gj: i32, seed: u32) -> f32 {
    var t_att = 0.5 - cx * cx - cy * cy;
    if (t_att <= 0.0) {
        return 0.0;
    }
    t_att = t_att * t_att;
    let g = grad2(hash2_u32(gi, gj, seed));
    return t_att * t_att * (g.x * cx + g.y * cy);
}

fn simplex_2d(x: f32, y: f32, seed: u32) -> f32 {
    let F2 = 0.36602542;
    let G2 = 0.21132487;
    let s = (x + y) * F2;
    let i = i32(floor(x + s));
    let j = i32(floor(y + s));
    let t = f32(i + j) * G2;
    let x0 = x - (f32(i) - t);
    let y0 = y - (f32(j) - t);
    let i1 = select(0, 1, x0 > y0);
    let j1 = select(1, 0, x0 > y0);
    let x1 = x0 - f32(i1) + G2;
    let y1 = y0 - f32(j1) + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;
    let sum = simplex_corner(x0, y0, i, j, seed)
        + simplex_corner(x1, y1, i + i1, j + j1, seed)
        + simplex_corner(x2, y2, i + 1, j + 1, seed);
    return clamp(sum * 70.0, -1.0, 1.0);
}

fn voronoi_f1_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let lx = x - fx;
    let ly = y - fy;
    var d1_sq = 1e9;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let h = hash2_u32(ix + dx, iy + dy, seed);
            let jx = f32(h & 65535u) * (1.0 / 65536.0);
            let jy = f32((h >> 16u) & 65535u) * (1.0 / 65536.0);
            let px = f32(dx) + jx - lx;
            let py = f32(dy) + jy - ly;
            d1_sq = min(d1_sq, px * px + py * py);
        }
    }
    return clamp(sqrt(d1_sq) * 1.4142135 - 1.0, -1.0, 1.0);
}

fn read_h(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)];
}

fn sample_hardness(pos: vec3<f32>) -> f32 {
    let lut_len = max(u_cs.dims.z, 1u);
    let period = max(u_cs.strata_f0.x, 0.5);
    let fold_amp = max(u_cs.strata_f0.y, 0.0);
    let fold_freq = max(u_cs.strata_f0.z, 1e-5);
    let n0 = gradient_2d(pos.x * fold_freq, pos.z * fold_freq, u_cs.strata_seeds.x);
    let n1 = 0.45 * simplex_2d(pos.x * fold_freq * 2.1, pos.z * fold_freq * 2.1, u_cs.strata_seeds.y);
    let dip = pos.x * u_cs.strata_f0.w + pos.z * u_cs.cliff_f0.x;
    let warped_y = pos.y + (n0 + n1) * fold_amp + dip;
    let phase = fract(warped_y / period);
    let f_idx = phase * f32(lut_len);
    let i0 = u32(floor(f_idx)) % lut_len;
    let i1 = (i0 + 1u) % lut_len;
    let t = fract(f_idx);
    return clamp(mix(strata_lut[i0], strata_lut[i1], t), 0.1, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_cliff_strata(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_cs.dims.x);
    let h = i32(u_cs.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_cs.dims.x + gid.x;
    let h0 = in_height[idx];
    let cell_size = max(u_cs.bounds_cell.z, 1e-4);
    let wx = u_cs.bounds_cell.x + f32(x) * cell_size;
    let wz = u_cs.bounds_cell.y + f32(z) * cell_size;

    let x_lo = max(x - 1, 0);
    let x_hi = min(x + 1, w - 1);
    let z_lo = max(z - 1, 0);
    let z_hi = min(z + 1, h - 1);
    let dx = f32(max(x_hi - x_lo, 1)) * cell_size;
    let dz = f32(max(z_hi - z_lo, 1)) * cell_size;
    let dh_dx = (read_h(x_hi, z, w, h) - read_h(x_lo, z, w, h)) / dx;
    let dh_dz = (read_h(x, z_hi, w, h) - read_h(x, z_lo, w, h)) / dz;
    let n = normalize(vec3<f32>(-dh_dx, 1.0, -dh_dz));
    let slope_deg = degrees(atan2(sqrt(dh_dx * dh_dx + dh_dz * dh_dz), 1.0));
    let slope_deg_n = degrees(acos(clamp(n.y, -1.0, 1.0)));

    let pos = vec3<f32>(wx, h0, wz);
    let hardness = sample_hardness(pos);
    let cliff_factor = clamp((slope_deg - u_cs.cliff_f0.w) / 20.0, 0.0, 1.0);

    let thresh = u_cs.cliff_f1.w;
    var slope_mask = 1.0;
    if (thresh > 0.0) {
        let lo = max(thresh - 10.0, 0.0);
        let hi = max(thresh + 12.0, lo + 1.0);
        let t = clamp((slope_deg_n - lo) / (hi - lo), 0.0, 1.0);
        slope_mask = t * t * (3.0 - 2.0 * t);
    }

    var disp_y = 0.0;
    let disp_scale = u_cs.cliff_f0.y;
    if (slope_mask > 1e-5 && abs(disp_scale) > 1e-6) {
        let p = clamp(u_cs.cliff_f1.x, 1.0, 8.0);
        let rw = vec3<f32>(pow(abs(n.x), p), pow(abs(n.y), p), pow(abs(n.z), p));
        let w_sum = rw.x + rw.y + rw.z;
        let tw = select(vec3<f32>(0.0, 1.0, 0.0), rw / w_sum, w_sum > 1e-6);

        let f = max(u_cs.cliff_f1.y, 1e-4);
        let s0 = u_cs.dims.w;
        let s1 = u_cs.strata_seeds.z;
        let s2 = u_cs.strata_seeds.w;

        let yz_b = gradient_2d(pos.y * f * 2.1, pos.z * f * 2.1, s1);
        let sx = select(1.0, -1.0, n.x < 0.0);
        let disp_yz_y = yz_b * 0.25 * sx;

        let xz_a = simplex_2d(pos.x * f, pos.z * f, s1);
        let xz_b = voronoi_f1_2d(pos.x * f * 1.9, pos.z * f * 1.9, s2);
        let disp_xz_y = xz_a * 0.55 + xz_b * 0.35;

        let xy_b = gradient_2d(pos.x * f * 2.1, pos.y * f * 2.1, s0);
        let sz = select(1.0, -1.0, n.z < 0.0);
        let disp_xy_y = xy_b * 0.25 * sz;

        let fracture_y = (disp_yz_y * tw.x + disp_xz_y * tw.y + disp_xy_y * tw.z) * u_cs.cliff_f1.z;
        disp_y = fracture_y * (disp_scale * slope_mask);
    }

    out_height[idx] = h0 + disp_y;
    out_masks[idx] = vec2<f32>(cliff_factor, hardness);
}
"#;

/// WGSL compute shader applying smooth or stepped geological terracing (`cs_terrace`).
pub const TERRAIN_TERRACE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Geological Terracing Compute Shader
struct TerraceUniforms {
    dims: vec4<u32>,   // [w, h, step_count, mode]
    params: vec4<f32>, // [min_h, inv_span, sharpness, strength]
};

@group(0) @binding(0) var<uniform> u_ter: TerraceUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_height: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_mask: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_terrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_ter.dims.x;
    let h = u_ter.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let elev = in_height[idx];
    let steps = f32(max(u_ter.dims.z, 1u));
    let min_h = u_ter.params.x;
    let inv_span = max(u_ter.params.y, 1e-6);
    let sharp = clamp(u_ter.params.z, 0.01, 0.99);
    let strength = clamp(u_ter.params.w, 0.0, 1.0);

    let norm_h = clamp((elev - min_h) * inv_span, 0.0, 1.0);
    let scaled = norm_h * steps;
    let band = floor(scaled);
    let frac = scaled - band;

    var stepped_frac = frac;
    if (u_ter.dims.w == 0u) {
        let edge0 = 0.5 * (1.0 - sharp);
        let edge1 = 1.0 - edge0;
        let t = clamp((frac - edge0) / max(edge1 - edge0, 1e-4), 0.0, 1.0);
        stepped_frac = t * t * (3.0 - 2.0 * t);
    } else {
        let k = 1.0 + sharp * 12.0;
        stepped_frac = clamp(0.5 + 0.5 * tanh(k * (frac - 0.5)) / tanh(k * 0.5), 0.0, 1.0);
    }

    let terraced_norm = (band + stepped_frac) / steps;
    let terraced_h = min_h + terraced_norm / inv_span;
    out_height[idx] = mix(elev, terraced_h, strength);
    out_mask[idx] = clamp(1.0 - abs(frac - 0.5) * 2.0, 0.0, 1.0);
}
"#;

/// WGSL compute shader performing affine scale+bias, `[0, 1]` normalization, or
/// deterministic bilinear domain warping (`cs_normalize_warp`).
pub const TERRAIN_NORMALIZE_WARP_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Normalize & Domain-Warp Compute Shader
struct NormalizeWarpUniforms {
    dims: vec4<u32>,    // [w, h, mode, seed]
    params0: vec4<f32>, // [min_v, inv_span, scale, bias]
    params1: vec4<f32>, // [warp_amp, warp_freq, cell_size, 0]
};

@group(0) @binding(0) var<uniform> u_nw: NormalizeWarpUniforms;
@group(0) @binding(1) var<storage, read> in_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_field: array<f32>;

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}

fn sample_bilinear(gx: f32, gz: f32, w: i32, h: i32) -> f32 {
    let cx = clamp(gx, 0.0, f32(w - 1));
    let cz = clamp(gz, 0.0, f32(h - 1));
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let x1 = min(x0 + 1, w - 1);
    let z1 = min(z0 + 1, h - 1);
    let tx = cx - f32(x0);
    let tz = cz - f32(z0);
    let h00 = in_field[u32(z0) * u32(w) + u32(x0)];
    let h10 = in_field[u32(z0) * u32(w) + u32(x1)];
    let h01 = in_field[u32(z1) * u32(w) + u32(x0)];
    let h11 = in_field[u32(z1) * u32(w) + u32(x1)];
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_normalize_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_nw.dims.x;
    let h = u_nw.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let mode = u_nw.dims.z;
    if (mode == 0u) {
        out_field[idx] = in_field[idx] * u_nw.params0.z + u_nw.params0.w;
    } else if (mode == 1u) {
        out_field[idx] = clamp((in_field[idx] - u_nw.params0.x) * u_nw.params0.y, 0.0, 1.0);
    } else {
        let cell = max(u_nw.params1.z, 1e-4);
        let wx = f32(gid.x) * cell;
        let wz = f32(gid.y) * cell;
        let freq = max(u_nw.params1.y, 1e-5);
        let amp_cells = u_nw.params1.x / cell;
        let s0 = u_nw.dims.w;
        let s1 = s0 ^ 1367130517u;
        let ox = gradient_2d(wx * freq, wz * freq, s0) * amp_cells;
        let oz = gradient_2d(wx * freq + 17.3, wz * freq - 9.1, s1) * amp_cells;
        out_field[idx] = sample_bilinear(f32(gid.x) + ox, f32(gid.y) + oz, i32(w), i32(h));
    }
}
"#;

/// Deterministic CPU reference implementation matching [`TERRAIN_TERRACE_WGSL`].
pub fn apply_terrace_cpu(
    field: &HeightField,
    steps: u32,
    smooth_mode: bool,
    sharpness: f32,
    strength: f32,
) -> Result<(HeightField, MaskField)> {
    let (min_h, max_h) = field.min_max();
    let inv_span = 1.0 / (max_h - min_h).max(1e-6);
    let steps_f = steps.max(1) as f32;
    let sharp = sharpness.clamp(0.01, 0.99);
    let str_w = strength.clamp(0.0, 1.0);
    let mut out_h = Vec::with_capacity(field.data.len());
    let mut out_m = Vec::with_capacity(field.data.len());
    for &elev in &field.data {
        let norm_h = ((elev - min_h) * inv_span).clamp(0.0, 1.0);
        let scaled = norm_h * steps_f;
        let band = libm::floorf(scaled);
        let frac = scaled - band;
        let stepped_frac = if smooth_mode {
            let edge0 = 0.5 * (1.0 - sharp);
            let edge1 = 1.0 - edge0;
            let t = ((frac - edge0) / (edge1 - edge0).max(1e-4)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else {
            let k = 1.0 + sharp * 12.0;
            (0.5 + 0.5 * libm::tanhf(k * (frac - 0.5)) / libm::tanhf(k * 0.5)).clamp(0.0, 1.0)
        };
        let terraced_norm = (band + stepped_frac) / steps_f;
        let terraced_h = min_h + terraced_norm / inv_span;
        out_h.push(elev + (terraced_h - elev) * str_w);
        out_m.push((1.0 - (frac - 0.5).abs() * 2.0).clamp(0.0, 1.0));
    }
    Ok((
        HeightField::from_data(
            field.width,
            field.height,
            field.bounds_min,
            field.cell_size,
            out_h,
        )?,
        MaskField::from_f32("terrace_mask", field.width, field.height, out_m)?,
    ))
}

/// Deterministic CPU reference implementation matching [`TERRAIN_NORMALIZE_WARP_WGSL`] mode `2` (domain warp).
pub fn apply_domain_warp_field_cpu(
    field: &HeightField,
    warp_amp_m: f32,
    warp_freq: f32,
    seed: u64,
) -> Result<HeightField> {
    let s0 = fold_seed_u64(seed);
    let s1 = s0 ^ 1_367_130_517_u32;
    let cell = field.cell_size.max(1e-4);
    let freq = warp_freq.max(1e-5);
    let amp_cells = warp_amp_m / cell;
    let mut out = Vec::with_capacity(field.data.len());
    for z in 0..field.height {
        let wz = z as f32 * cell;
        for x in 0..field.width {
            let wx = x as f32 * cell;
            let ox = crate::noise::gradient_2d(wx * freq, wz * freq, s0) * amp_cells;
            let oz = crate::noise::gradient_2d(wx * freq + 17.3, wz * freq - 9.1, s1) * amp_cells;
            out.push(field.sample_bilinear_grid(x as f32 + ox, z as f32 + oz));
        }
    }
    HeightField::from_data(
        field.width,
        field.height,
        field.bounds_min,
        field.cell_size,
        out,
    )
}

/// Summary extracted from validating a WGSL module with Naga.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WgslReflectionSummary {
    pub label: String,
    pub entry_points: Vec<String>,
}

/// Parse and validate a WGSL shader string using `wgpu::naga` (requires no GPU adapter).
pub fn validate_wgsl_naga(label: &str, wgsl: &str) -> Result<WgslReflectionSummary> {
    let module = naga_wgsl::parse_str(wgsl).map_err(|err| TerrainError::WgslValidation {
        label: label.to_owned(),
        message: err.emit_to_string(wgsl),
    })?;
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .map_err(|err| TerrainError::WgslValidation {
            label: label.to_owned(),
            message: err.emit_to_string(wgsl),
        })?;
    let entry_points = module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect();
    Ok(WgslReflectionSummary {
        label: label.to_owned(),
        entry_points,
    })
}

/// Compile and validate a WGSL shader against a live [`wgpu::Device`] error scope.
pub fn validate_wgsl_on_device(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
) -> Result<wgpu::ShaderModule> {
    let _ = validate_wgsl_naga(label, wgsl)?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mut fut = std::pin::pin!(scope.pop());
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Some(err)) => {
                return Err(TerrainError::WgslValidation {
                    label: label.to_owned(),
                    message: err.to_string(),
                });
            }
            Poll::Ready(None) => break,
            Poll::Pending => {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                std::thread::yield_now();
            }
        }
    }
    Ok(module)
}

/// Descriptor for a 2D GPU texture managed inside [`GpuComputePool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureSlotDesc {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}

impl TextureSlotDesc {
    /// Convert to a [`wgpu::TextureDescriptor`] borrowing `self.label`.
    #[must_use]
    pub fn to_wgpu_descriptor(&self) -> wgpu::TextureDescriptor<'_> {
        wgpu::TextureDescriptor {
            label: Some(&self.label),
            size: wgpu::Extent3d {
                width: self.width.max(1),
                height: self.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: self.usage,
            view_formats: &[],
        }
    }

    /// Estimated byte footprint for one 2D mip0 slice of this texture.
    #[must_use]
    pub fn byte_size(&self) -> u64 {
        let bpp = match self.format {
            wgpu::TextureFormat::R8Unorm | wgpu::TextureFormat::R8Uint => 1,
            wgpu::TextureFormat::R16Float | wgpu::TextureFormat::R16Uint => 2,
            wgpu::TextureFormat::R32Float
            | wgpu::TextureFormat::Rg16Float
            | wgpu::TextureFormat::Rgba8Unorm => 4,
            wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rg32Float => 8,
            wgpu::TextureFormat::Rgba32Float => 16,
            _ => 4,
        };
        u64::from(self.width) * u64::from(self.height) * bpp
    }
}

/// Descriptor for a GPU storage/uniform buffer managed inside [`GpuComputePool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSlotDesc {
    pub label: String,
    pub size_bytes: u64,
    pub usage: wgpu::BufferUsages,
}

impl BufferSlotDesc {
    /// Convert to a [`wgpu::BufferDescriptor`] borrowing `self.label`.
    #[must_use]
    pub fn to_wgpu_descriptor(&self) -> wgpu::BufferDescriptor<'_> {
        wgpu::BufferDescriptor {
            label: Some(&self.label),
            size: self.size_bytes.max(16),
            usage: self.usage,
            mapped_at_creation: false,
        }
    }
}

/// Double-buffered ping-pong pair supporting atomic front/back swaps across compute passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PingPongPair<T> {
    front: T,
    back: T,
    swap_count: u64,
}

impl<T> PingPongPair<T> {
    /// Construct a new ping-pong pair with `front` (read) and `back` (write).
    #[must_use]
    pub const fn new(front: T, back: T) -> Self {
        Self {
            front,
            back,
            swap_count: 0,
        }
    }

    /// Borrow the current read (front) buffer/texture.
    #[inline]
    #[must_use]
    pub const fn read(&self) -> &T {
        &self.front
    }

    /// Borrow the current write (back) buffer/texture.
    #[inline]
    #[must_use]
    pub const fn write(&self) -> &T {
        &self.back
    }

    /// Swap front and back slots and increment the swap counter.
    #[inline]
    pub fn swap(&mut self) {
        std::mem::swap(&mut self.front, &mut self.back);
        self.swap_count += 1;
    }

    /// Number of ping-pong swaps performed so far.
    #[inline]
    #[must_use]
    pub const fn swap_count(&self) -> u64 {
        self.swap_count
    }
}

#[derive(Debug)]
struct RealizedTextureSlot {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Debug)]
struct RealizedGpuResources {
    textures: BTreeMap<String, PingPongPair<RealizedTextureSlot>>,
    buffers: BTreeMap<String, PingPongPair<wgpu::Buffer>>,
}

/// Manages ping-pong `wgpu::Texture` and storage buffer descriptors (plus optional live GPU
/// handles when realized on a `wgpu::Device`).
#[derive(Debug)]
pub struct GpuComputePool {
    default_resolution: u32,
    texture_pairs: BTreeMap<String, PingPongPair<TextureSlotDesc>>,
    buffer_pairs: BTreeMap<String, PingPongPair<BufferSlotDesc>>,
    realized: Option<RealizedGpuResources>,
}

impl GpuComputePool {
    /// Create an empty compute pool targeting `default_resolution x default_resolution`.
    pub fn new(default_resolution: u32) -> Result<Self> {
        if default_resolution == 0 {
            return Err(TerrainError::InvalidDimensions {
                width: default_resolution,
                height: default_resolution,
            });
        }
        Ok(Self {
            default_resolution,
            texture_pairs: BTreeMap::new(),
            buffer_pairs: BTreeMap::new(),
            realized: None,
        })
    }

    /// Default tile resolution configured on the pool.
    #[must_use]
    pub const fn default_resolution(&self) -> u32 {
        self.default_resolution
    }

    /// Register a ping-pong `R32Float` texture pair for heightfields or scalar masks.
    pub fn allocate_height_pair(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.allocate_texture_pair(
            name,
            width,
            height,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        )
    }

    /// Register a ping-pong `Rgba16Float` texture pair for [`crate::field::RoadsideField`].
    pub fn allocate_roadside_pair(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.allocate_texture_pair(
            name,
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        )
    }

    /// Register a typed ping-pong 2D texture descriptor pair.
    pub fn allocate_texture_pair(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(TerrainError::InvalidDimensions { width, height });
        }
        let key = name.into();
        let front = TextureSlotDesc {
            label: format!("{key}_ping"),
            width,
            height,
            format,
            usage,
        };
        let back = TextureSlotDesc {
            label: format!("{key}_pong"),
            width,
            height,
            format,
            usage,
        };
        self.texture_pairs
            .insert(key, PingPongPair::new(front, back));
        self.realized = None;
        Ok(())
    }

    /// Register a ping-pong storage buffer pair (`element_bytes * count` per buffer).
    pub fn allocate_storage_pair(
        &mut self,
        name: impl Into<String>,
        element_bytes: u64,
        count: u64,
    ) -> Result<()> {
        let size_bytes = element_bytes
            .checked_mul(count)
            .filter(|&sz| sz > 0)
            .ok_or_else(|| {
                TerrainError::InvalidParameter("storage buffer size must be > 0".into())
            })?;
        let key = name.into();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let front = BufferSlotDesc {
            label: format!("{key}_buf_ping"),
            size_bytes,
            usage,
        };
        let back = BufferSlotDesc {
            label: format!("{key}_buf_pong"),
            size_bytes,
            usage,
        };
        self.buffer_pairs
            .insert(key, PingPongPair::new(front, back));
        self.realized = None;
        Ok(())
    }

    /// Borrow a texture ping-pong pair by name.
    pub fn texture_pair(&self, name: &str) -> Result<&PingPongPair<TextureSlotDesc>> {
        self.texture_pairs
            .get(name)
            .ok_or_else(|| TerrainError::UnknownPoolSlot(name.to_owned()))
    }

    /// Borrow a storage buffer ping-pong pair by name.
    pub fn buffer_pair(&self, name: &str) -> Result<&PingPongPair<BufferSlotDesc>> {
        self.buffer_pairs
            .get(name)
            .ok_or_else(|| TerrainError::UnknownPoolSlot(name.to_owned()))
    }

    /// Swap front/back for named texture pair (both descriptor and realized handles if present).
    pub fn swap_textures(&mut self, name: &str) -> Result<()> {
        let pair = self
            .texture_pairs
            .get_mut(name)
            .ok_or_else(|| TerrainError::UnknownPoolSlot(name.to_owned()))?;
        pair.swap();
        if let Some(realized) = self.realized.as_mut()
            && let Some(rpair) = realized.textures.get_mut(name)
        {
            rpair.swap();
        }
        Ok(())
    }

    /// Swap front/back for named buffer pair (both descriptor and realized handles if present).
    pub fn swap_buffers(&mut self, name: &str) -> Result<()> {
        let pair = self
            .buffer_pairs
            .get_mut(name)
            .ok_or_else(|| TerrainError::UnknownPoolSlot(name.to_owned()))?;
        pair.swap();
        if let Some(realized) = self.realized.as_mut()
            && let Some(rpair) = realized.buffers.get_mut(name)
        {
            rpair.swap();
        }
        Ok(())
    }

    /// Resize all registered texture pairs to `new_resolution x new_resolution` and invalidate
    /// previously realized GPU handles.
    pub fn resize_all(&mut self, new_resolution: u32) -> Result<()> {
        if new_resolution == 0 {
            return Err(TerrainError::InvalidDimensions {
                width: new_resolution,
                height: new_resolution,
            });
        }
        self.default_resolution = new_resolution;
        for pair in self.texture_pairs.values_mut() {
            pair.front.width = new_resolution;
            pair.front.height = new_resolution;
            pair.back.width = new_resolution;
            pair.back.height = new_resolution;
        }
        self.realized = None;
        Ok(())
    }

    /// Instantiate concrete `wgpu::Texture`s, `wgpu::TextureView`s, and `wgpu::Buffer`s
    /// on `device` via `foreplay_render::gpu_scratch`.
    pub fn realize_on_device(&mut self, device: &wgpu::Device) {
        let mut textures = BTreeMap::new();
        for (name, pair) in &self.texture_pairs {
            let mk = |desc: &TextureSlotDesc| {
                let texture = create_texture_2d(
                    device,
                    &desc.label,
                    desc.width,
                    desc.height,
                    1,
                    1,
                    desc.format,
                    desc.usage,
                );
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                RealizedTextureSlot {
                    _texture: texture,
                    view,
                }
            };
            textures.insert(
                name.clone(),
                PingPongPair::new(mk(&pair.front), mk(&pair.back)),
            );
        }
        let mut buffers = BTreeMap::new();
        for (name, pair) in &self.buffer_pairs {
            let copy_src = pair.front.usage.contains(wgpu::BufferUsages::COPY_SRC);
            let front =
                create_storage_buffer(device, &pair.front.label, pair.front.size_bytes, copy_src);
            let back =
                create_storage_buffer(device, &pair.back.label, pair.back.size_bytes, copy_src);
            buffers.insert(name.clone(), PingPongPair::new(front, back));
        }
        self.realized = Some(RealizedGpuResources { textures, buffers });
    }

    /// Whether GPU textures/buffers have been realized on a live `wgpu::Device`.
    #[must_use]
    pub const fn is_realized(&self) -> bool {
        self.realized.is_some()
    }

    /// Borrow the active read `TextureView` for `name` if realized on device.
    #[must_use]
    pub fn realized_read_texture_view(&self, name: &str) -> Option<&wgpu::TextureView> {
        self.realized
            .as_ref()?
            .textures
            .get(name)
            .map(|p| &p.read().view)
    }

    /// Total estimated VRAM footprint across all registered ping-pong textures and buffers.
    #[must_use]
    pub fn total_estimated_vram_bytes(&self) -> u64 {
        let tex_bytes: u64 = self
            .texture_pairs
            .values()
            .map(|p| p.front.byte_size() + p.back.byte_size())
            .sum();
        let buf_bytes: u64 = self
            .buffer_pairs
            .values()
            .map(|p| p.front.size_bytes + p.back.size_bytes)
            .sum();
        tex_bytes + buf_bytes
    }
}

/// Abstract compute execution backend for evaluating [`TerrainGraph`](crate::graph::TerrainGraph) nodes.
pub trait TerrainComputeBackend: std::fmt::Debug + Send + Sync {
    /// Human-readable backend identifier (`"CpuParallel"` or `"WgpuCompute"`).
    fn name(&self) -> &'static str;

    /// Synthesize a `NoiseFbm` heightfield directly.
    fn eval_noise_fbm(
        &self,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        params: &NoiseFbmConfig,
    ) -> Result<HeightField>;

    /// Evaluate one DAG node given already-evaluated upstream input chunks.
    fn eval_node(
        &self,
        node: &TerrainNode,
        inputs: &[&TerrainChunkOutput],
        resolution: u32,
        bounds_min: Vec2,
        world_size_m: f32,
    ) -> Result<TerrainChunkOutput>;
}

/// Deterministic CPU backend parallelized across horizontal row strips via [`std::thread::scope`].
///
/// Guarantees bit-exact output regardless of `thread_count` (`1` vs `N`).
#[derive(Clone, Debug)]
pub struct CpuParallelBackend {
    thread_count: usize,
}

impl Default for CpuParallelBackend {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CpuParallelBackend {
    /// Create a CPU backend (`thread_count == 0` uses hardware parallelism; `1` runs sequentially).
    #[must_use]
    pub const fn new(thread_count: usize) -> Self {
        Self { thread_count }
    }

    /// Configured worker count (`0` means auto hardware parallelism).
    #[must_use]
    pub const fn thread_count(&self) -> usize {
        self.thread_count
    }

    fn effective_workers(&self, rows: usize) -> usize {
        let count = if self.thread_count == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            self.thread_count
        };
        count.clamp(1, rows.max(1))
    }

    fn parallel_fill_rows<T: Send>(
        &self,
        width: usize,
        height: usize,
        dst: &mut [T],
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let workers = self.effective_workers(height);
        if workers <= 1 || width * height < 256 {
            for (z, row) in dst.chunks_exact_mut(width).enumerate() {
                f(z, row);
            }
            return;
        }
        let rows_per_worker = height.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut remaining = dst;
            let mut row_cursor = 0_usize;
            while !remaining.is_empty() {
                let take_rows = rows_per_worker.min(height - row_cursor);
                let (chunk, rest) = remaining.split_at_mut(take_rows * width);
                let start = row_cursor;
                let f_ref = &f;
                scope.spawn(move || {
                    for (local_z, row) in chunk.chunks_exact_mut(width).enumerate() {
                        f_ref(start + local_z, row);
                    }
                });
                remaining = rest;
                row_cursor += take_rows;
            }
        });
    }
}

impl TerrainComputeBackend for CpuParallelBackend {
    fn name(&self) -> &'static str {
        "CpuParallel"
    }

    fn eval_noise_fbm(
        &self,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        params: &NoiseFbmConfig,
    ) -> Result<HeightField> {
        let mut hf = generate_noise_heightfield(
            width,
            height,
            bounds_min,
            cell_size,
            &params.noise,
            self.thread_count,
        )?;
        if params.base_height_m != 0.0 {
            for h in &mut hf.data {
                *h += params.base_height_m;
            }
        }
        Ok(hf)
    }

    fn eval_node(
        &self,
        node: &TerrainNode,
        inputs: &[&TerrainChunkOutput],
        resolution: u32,
        bounds_min: Vec2,
        world_size_m: f32,
    ) -> Result<TerrainChunkOutput> {
        let cell_size = HeightField::cell_size_for_world_extent(resolution, world_size_m)?;
        let w = resolution as usize;
        let h = resolution as usize;

        match &node.kind {
            TerrainNodeKind::NoiseFbm(cfg) => {
                let mut hf =
                    self.eval_noise_fbm(resolution, resolution, bounds_min, cell_size, cfg)?;
                if let Some(base) = inputs.first() {
                    let resampled = base.resample_to(resolution)?;
                    for (dst, src) in hf.data.iter_mut().zip(resampled.heightfield.data.iter()) {
                        *dst += *src;
                    }
                }
                TerrainChunkOutput::from_heightfield(hf)
            }
            TerrainNodeKind::Mountain(cfg) => {
                let mut base = if let Some(in0) = inputs.first() {
                    in0.resample_to(resolution)?
                } else {
                    TerrainChunkOutput::from_heightfield(HeightField::new(
                        resolution, resolution, bounds_min, cell_size,
                    )?)?
                };
                let mountain = crate::erosion::apply_mountain(&base.heightfield, cfg)?;
                base.heightfield = mountain.heightfield;
                base.insert_mask(mountain.ridge_mask)?;
                base.insert_mask(mountain.drainage_area)?;
                base.insert_mask(mountain.cirque_mask)?;
                Ok(base)
            }
            TerrainNodeKind::Combine(cfg) => {
                if inputs.len() < 2 {
                    return Err(TerrainError::MissingRequiredInput {
                        node: node.id,
                        port: inputs.len(),
                    });
                }
                let mut out = inputs[0].resample_to(resolution)?;
                let rhs = inputs[1].resample_to(resolution)?;
                let mask = if let Some(m) = inputs.get(2) {
                    Some(m.resample_to(resolution)?)
                } else {
                    None
                };
                let mut next_h = vec![0.0_f32; w * h];
                let a_data = &out.heightfield.data;
                let b_data = &rhs.heightfield.data;
                let w_param = cfg.weight;
                self.parallel_fill_rows(w, h, &mut next_h, |z, row| {
                    for (x, out_val) in row.iter_mut().enumerate() {
                        let idx = z * w + x;
                        let a = a_data[idx];
                        let b = b_data[idx];
                        let t = mask.as_ref().map_or(w_param, |m| {
                            (m.heightfield.data[idx] * w_param).clamp(0.0, 1.0)
                        });
                        *out_val = match cfg.op {
                            CombineOp::Add => a + b * t,
                            CombineOp::Subtract => a - b * t,
                            CombineOp::Multiply => a * (1.0 + (b - 1.0) * t),
                            CombineOp::Min => a.min(b),
                            CombineOp::Max => a.max(b),
                            CombineOp::Lerp => a + (b - a) * t.clamp(0.0, 1.0),
                        };
                    }
                });
                out.heightfield.data = next_h;
                for (k, v) in rhs.masks {
                    out.masks.entry(k).or_insert(v);
                }
                Ok(out)
            }
            TerrainNodeKind::RoadNetwork(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let profile = crate::roads::RoadWidthProfile::from(cfg);
                let spline = crate::roads::RoadSpline::new(cfg.waypoints.clone(), profile);
                if let Some(style) = cfg.corridor_style {
                    let (road, height, roadside) = crate::roads::cook_road_corridor(
                        &out.heightfield,
                        &spline,
                        style,
                        crate::roads::RoadRouteConfig::default(),
                    );
                    let ecology = crate::roadside::generate_roadside_scatter(
                        &height,
                        &roadside,
                        &[road],
                        cfg.seed,
                    );
                    out.heightfield = height;
                    out.roadside = roadside;
                    out.scatter_points = ecology.scatter_points;
                    return Ok(out);
                }
                let graded =
                    crate::roads::refit_road_elevation(&spline, &out.heightfield, 0.12, 0.01);
                if graded.stations.len() >= 2 {
                    let graded_roads = [graded];
                    let (graded_hf, mut graded_rf) = crate::roads::grade_terrain_with_roads(
                        &out.heightfield,
                        &graded_roads,
                        None,
                    );
                    let crown_snap_r = cfg.road_half_width_m.max(0.5) * 0.5;
                    for cell in &mut graded_rf.cells {
                        if cell.signed_dist.abs() <= crown_snap_r {
                            cell.zone_blend = 0.0;
                        }
                    }
                    let ecology = crate::roadside::generate_roadside_scatter(
                        &graded_hf,
                        &graded_rf,
                        &graded_roads,
                        cfg.seed,
                    );
                    out.heightfield = graded_hf;
                    out.roadside = graded_rf;
                    out.scatter_points = ecology.scatter_points;
                }
                Ok(out)
            }
            TerrainNodeKind::SRiver(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let hydro_cfg = map_graph_s_river_config(cfg);
                let mut river_out = crate::hydrology::carve_s_river(&out.heightfield, &hydro_cfg);
                let speed_scale = (cfg.flow_speed_mps.max(0.0) / 2.4).clamp(0.0, 8.0);
                if (speed_scale - 1.0).abs() > 1e-6 {
                    for v in &mut river_out.flow_velocity {
                        *v *= speed_scale;
                    }
                }
                out.heightfield = river_out.height;
                out.flow_velocity = river_out.flow_velocity;
                out.insert_mask(river_out.river_mask)?;
                out.insert_mask(river_out.oxbow_mask)?;
                out.insert_mask(river_out.alluvial_band_mask)?;
                out.insert_mask(river_out.wet_bank_mask)?;
                Ok(out)
            }
            TerrainNodeKind::ThermalErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let thermal = crate::erosion::erode_thermal(&out.heightfield, cfg)?;
                out.heightfield = thermal.height;
                out.insert_mask(thermal.scree_mask)?;
                Ok(out)
            }
            TerrainNodeKind::LayeredErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                crate::layered_erosion::eval_node(&mut out, cfg)?;
                Ok(out)
            }
            TerrainNodeKind::HydraulicErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                const HYDRAULIC_NODE_SEED: u64 = 0x4859_4452_4F5F_0001;
                let hydro =
                    crate::erosion::erode_hydraulic(&out.heightfield, cfg, HYDRAULIC_NODE_SEED)?;
                out.heightfield = hydro.eroded_height;
                out.insert_mask(hydro.flow_mask)?;
                out.insert_mask(hydro.sediment_mask)?;
                out.insert_mask(hydro.erosion_mask)?;
                Ok(out)
            }
            TerrainNodeKind::StochasticTransport(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let stoch =
                    crate::erosion::erode_stochastic_transport(&out.heightfield, cfg, cfg.seed)?;
                out.heightfield = stoch.height;
                out.insert_mask(stoch.flow_mask)?;
                out.insert_mask(stoch.sediment_mask)?;
                out.insert_mask(stoch.fan_mask)?;
                Ok(out)
            }
            TerrainNodeKind::LivingWeathering(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                const WEATHERING_NODE_SEED: u64 = 0x4C49_5649_4E47_5731;
                let weather = crate::erosion::apply_living_weathering(
                    &out.heightfield,
                    &out.roadside,
                    cfg,
                    WEATHERING_NODE_SEED,
                )?;
                out.heightfield = weather.height;
                out.insert_mask(weather.runoff_mask)?;
                out.insert_mask(weather.sediment_mask)?;
                out.insert_mask(weather.talus_mask)?;
                Ok(out)
            }
            TerrainNodeKind::AeolianDunes(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let dunes = crate::aeolian::simulate_dunes(&out.heightfield, None, cfg)?;
                out.heightfield = dunes.heightfield;
                out.insert_mask(MaskField::from_f32(
                    "sand_depth",
                    resolution,
                    resolution,
                    dunes.sand_depth.data,
                )?)?;
                out.insert_mask(dunes.wind_shadow_mask)?;
                out.insert_mask(dunes.dune_crest_mask)?;
                Ok(out)
            }
            TerrainNodeKind::Glaciation(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let glacier = crate::glaciation::simulate_glaciation(&out.heightfield, cfg)?;
                out.heightfield = glacier.bedrock;
                out.insert_mask(glacier.snow_mask)?;
                out.insert_mask(glacier.glacier_mask)?;
                out.insert_mask(glacier.moraine_scree_mask)?;
                Ok(out)
            }
            TerrainNodeKind::VectorReshape(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let v_cfg = map_graph_vector_reshape_config(cfg);
                let (reshaped, mut vector_mask) = crate::vector::apply_vector_reshape(
                    &out.heightfield,
                    &v_cfg,
                    cfg.poisson_iterations,
                );
                vector_mask.name = "vector_mask".to_owned();
                out.heightfield = reshaped;
                out.insert_mask(vector_mask)?;
                Ok(out)
            }
            TerrainNodeKind::Cliff27D(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let strata = crate::cliffs::StrataStack::from_cliff_config(cfg);
                let tri_cfg = crate::cliffs::TriplanarCliffConfig {
                    displacement_scale_m: (cfg.overhang_depth_m.max(0.0) * 0.35).clamp(0.0, 4.0),
                    strata_ledge_gain: cfg.strata_hardness_contrast.clamp(0.0, 2.0),
                    slope_threshold_deg: cfg.fracture_slope_deg.clamp(15.0, 85.0),
                    seed: cfg.seed,
                    ..Default::default()
                };
                let mut next_h = vec![0.0_f32; w * h];
                let mut cliff_vals = vec![0.0_f32; w * h];
                let mut hardness_vals = vec![0.0_f32; w * h];
                let mut row_tmp = vec![(0.0_f32, 0.0_f32, 0.0_f32); w * h];
                let hf_ref = &out.heightfield;
                self.parallel_fill_rows(w, h, &mut row_tmp, |z, row| {
                    let wz = bounds_min.y + z as f32 * cell_size;
                    for (x, slot) in row.iter_mut().enumerate() {
                        let wx = bounds_min.x + x as f32 * cell_size;
                        let h0 = hf_ref.data[z * w + x];
                        let normal = hf_ref.normal_at_cell(x as u32, z as u32);
                        let slope_deg = hf_ref.slope_degrees_at_cell(x as u32, z as u32);
                        let pos3 = Vec3::new(wx, h0, wz);
                        let strata_sample = strata.sample(pos3, normal);
                        let disp = crate::cliffs::compute_triplanar_displacement(
                            pos3, normal, &strata, &tri_cfg,
                        );
                        let cliff_factor =
                            ((slope_deg - cfg.fracture_slope_deg) / 20.0).clamp(0.0, 1.0);
                        *slot = (h0 + disp.y, cliff_factor, strata_sample.hardness);
                    }
                });
                for (i, (hv, cm, hm)) in row_tmp.into_iter().enumerate() {
                    next_h[i] = hv;
                    cliff_vals[i] = cm;
                    hardness_vals[i] = hm;
                }
                out.heightfield.data = next_h;
                let cliff_mask =
                    MaskField::from_f32("cliff_mask", resolution, resolution, cliff_vals.clone())?;
                let skirt_cfg = crate::cliffs::CliffSkirtConfig {
                    steep_slope_deg: 55.0_f32.min(cfg.fracture_slope_deg.clamp(15.0, 85.0)),
                    overhang_depth_m: cfg.overhang_depth_m.max(0.0),
                    strata_ledge_m: cfg.strata_hardness_contrast.max(0.0) * 2.0,
                    seed: cfg.seed,
                    ..Default::default()
                };
                let _steep_tiles = crate::cliffs::detect_steep_tiles(
                    &out.heightfield,
                    Some(&cliff_mask),
                    &skirt_cfg,
                );
                out.insert_mask(cliff_mask)?;
                out.insert_mask(MaskField::from_f32(
                    "cliff_27d_mask",
                    resolution,
                    resolution,
                    cliff_vals,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "strata_hardness_mask",
                    resolution,
                    resolution,
                    hardness_vals,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::Colorize(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let sun_dir = Vec3::new(0.4, 0.8, 0.3).normalize();
                let masks = crate::colorize::compute_analytical_masks(&out.heightfield, sun_dir);
                let colorized = crate::colorize::apply_colorize(
                    &out.heightfield,
                    &masks,
                    Some(&out.roadside),
                    cfg.preset,
                );
                let mut snow = vec![0.0_f32; w * h];
                let mut rock = vec![0.0_f32; w * h];
                let mut veg = vec![0.0_f32; w * h];
                let slope_slice = match &masks.slope_deg.data {
                    MaskData::F32(v) => v.as_slice(),
                    MaskData::U8(_) => &[],
                };
                for i in 0..(w * h) {
                    let mat = colorized.material_id[i];
                    let elev = out.heightfield.data[i];
                    let slope_deg = slope_slice.get(i).copied().unwrap_or(0.0);
                    let s_alt = ((elev - cfg.snow_altitude_m) / 35.0).clamp(0.0, 1.0)
                        * (1.0 - (slope_deg - 55.0).max(0.0) / 30.0).clamp(0.0, 1.0);
                    let s_mat = if mat == crate::colorize::MAT_SNOW_OR_ASH {
                        1.0_f32
                    } else {
                        0.0
                    };
                    snow[i] = s_alt.max(s_mat);
                    let r_slope = ((slope_deg - cfg.rock_slope_deg) / 18.0).clamp(0.0, 1.0);
                    let r_mat = if mat == crate::colorize::MAT_ROCK_CLIFF {
                        1.0_f32
                    } else {
                        0.0
                    };
                    rock[i] = r_slope.max(r_mat);
                    veg[i] = if mat == crate::colorize::MAT_VEGETATION {
                        1.0
                    } else {
                        ((1.0 - snow[i])
                            * (1.0 - rock[i])
                            * out.roadside.cells[i].zone_blend.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0)
                            * 0.5
                    };
                }
                out.insert_mask(masks.slope_deg)?;
                out.insert_mask(masks.horizon_ao)?;
                out.insert_mask(masks.scree)?;
                out.insert_mask(masks.moisture)?;
                out.insert_mask(MaskField::from_u8(
                    "material_id",
                    resolution,
                    resolution,
                    colorized.material_id,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_snow",
                    resolution,
                    resolution,
                    snow,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_rock",
                    resolution,
                    resolution,
                    rock,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_vegetation",
                    resolution,
                    resolution,
                    veg,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::CarveBedrock(_)
            | TerrainNodeKind::CarveWithRoutes(_)
            | TerrainNodeKind::Terrace(_)
            | TerrainNodeKind::Distort(_)
            | TerrainNodeKind::FeatureMask(_)
            | TerrainNodeKind::PaintGround(_) => crate::landform::apply_node(
                &node.kind,
                require_primary_input(node, inputs)?,
                resolution,
            ),
            TerrainNodeKind::Output(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                if cfg.emit_analytical_masks {
                    let mut slope_vals = vec![0.0_f32; w * h];
                    let mut curv_vals = vec![0.0_f32; w * h];
                    let mut packed = vec![(0.0_f32, 0.0_f32); w * h];
                    let hf = &out.heightfield;
                    self.parallel_fill_rows(w, h, &mut packed, |z, row| {
                        for (x, slot) in row.iter_mut().enumerate() {
                            let s = hf.slope_radians_at_cell(x as u32, z as u32);
                            let c = hf.curvature_at_cell(x as u32, z as u32);
                            *slot = (s, c);
                        }
                    });
                    for (i, (s, c)) in packed.into_iter().enumerate() {
                        slope_vals[i] = s;
                        curv_vals[i] = c;
                    }
                    out.insert_mask(MaskField::from_f32(
                        "slope_radians",
                        resolution,
                        resolution,
                        slope_vals,
                    )?)?;
                    out.insert_mask(MaskField::from_f32(
                        "curvature_laplacian",
                        resolution,
                        resolution,
                        curv_vals,
                    )?)?;
                }
                if cfg.emit_scatter {
                    if out.scatter_points.is_empty() {
                        out.scatter_points =
                            generate_deterministic_scatter(&out, cfg.scatter_spacing_m);
                    }
                } else {
                    out.scatter_points.clear();
                }
                Ok(out)
            }
        }
    }
}

/// Built-in WGSL compute shader slots managed by [`WgpuComputeBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TerrainPipelineKind {
    FbmNoise,
    RidgedNoise,
    DomainWarpNoise,
    CombineFields,
    AnalyticalMasks,
    HydraulicErosionStep,
    ThermalErosionStep,
    StreamPowerErosion,
    AeolianDunesStep,
    GlaciationSiaStep,
    CliffStrata,
    HydrologyCarve,
    Terrace,
    NormalizeWarp,
    ColorizeLut,
    VectorPoissonJacobi,
    RoadsideGrade,
}

impl TerrainPipelineKind {
    /// Complete list of all built-in terrain WGSL compute operators.
    pub const ALL: &'static [Self] = &[
        Self::FbmNoise,
        Self::RidgedNoise,
        Self::DomainWarpNoise,
        Self::CombineFields,
        Self::AnalyticalMasks,
        Self::HydraulicErosionStep,
        Self::ThermalErosionStep,
        Self::StreamPowerErosion,
        Self::AeolianDunesStep,
        Self::GlaciationSiaStep,
        Self::CliffStrata,
        Self::HydrologyCarve,
        Self::Terrace,
        Self::NormalizeWarp,
        Self::ColorizeLut,
        Self::VectorPoissonJacobi,
        Self::RoadsideGrade,
    ];

    /// Label, WGSL source, and compute entry point for this built-in pipeline.
    #[must_use]
    pub const fn spec(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::FbmNoise => ("terrain_fbm", FBM_WGSL, "cs_fbm"),
            Self::RidgedNoise => ("terrain_ridged", RIDGED_WGSL, "cs_ridged"),
            Self::DomainWarpNoise => ("terrain_domain_warp", DOMAIN_WARP_WGSL, "cs_domain_warp"),
            Self::CombineFields => ("terrain_combine", TERRAIN_COMBINE_WGSL, "cs_combine"),
            Self::AnalyticalMasks => (
                "terrain_analytical_masks",
                TERRAIN_ANALYTICAL_MASKS_WGSL,
                "cs_analytical_masks",
            ),
            Self::HydraulicErosionStep => (
                "terrain_hydraulic_step",
                TERRAIN_HYDRAULIC_STEP_WGSL,
                "cs_hydraulic_erosion_step",
            ),
            Self::ThermalErosionStep => (
                "terrain_thermal_step",
                TERRAIN_THERMAL_EXACT_WGSL,
                "cs_thermal_erosion_step",
            ),
            Self::StreamPowerErosion => (
                "terrain_stream_power",
                STREAM_POWER_EROSION_WGSL,
                "cs_stream_power_erosion",
            ),
            Self::AeolianDunesStep => (
                "terrain_aeolian_dunes",
                AEOLIAN_DUNES_WGSL,
                "cs_aeolian_dunes",
            ),
            Self::GlaciationSiaStep => (
                "terrain_glaciation_sia",
                GLACIATION_SIA_WGSL,
                "cs_glaciation_sia",
            ),
            Self::CliffStrata => (
                "terrain_cliff_strata",
                TERRAIN_CLIFF_STRATA_WGSL,
                "cs_cliff_strata",
            ),
            Self::HydrologyCarve => (
                "terrain_hydrology_carve",
                RIVER_FLOW_CARVE_WGSL,
                "cs_river_flow_carve",
            ),
            Self::Terrace => ("terrain_terrace", TERRAIN_TERRACE_WGSL, "cs_terrace"),
            Self::NormalizeWarp => (
                "terrain_normalize_warp",
                TERRAIN_NORMALIZE_WARP_WGSL,
                "cs_normalize_warp",
            ),
            Self::ColorizeLut => ("terrain_colorize_lut", COLORIZE_LUT_WGSL, "cs_colorize_lut"),
            Self::VectorPoissonJacobi => (
                "terrain_vector_jacobi",
                VECTOR_POISSON_JACOBI_WGSL,
                "cs_vector_poisson_jacobi",
            ),
            Self::RoadsideGrade => (
                "terrain_roadside_grade",
                ROADSIDE_GRADE_WGSL,
                "cs_roadside_grade",
            ),
        }
    }

    /// Expected sequential `@group(0)` binding signature for this compute pipeline.
    #[must_use]
    pub const fn binding_signature(self) -> &'static [ComputeBinding] {
        use ComputeBinding::{StorageRo, StorageRw, Uniform};
        match self {
            Self::FbmNoise | Self::RidgedNoise | Self::DomainWarpNoise => &[Uniform, StorageRw],
            Self::CombineFields => &[Uniform, StorageRo, StorageRo, StorageRo, StorageRw],
            Self::AnalyticalMasks | Self::NormalizeWarp => &[Uniform, StorageRo, StorageRw],
            Self::HydraulicErosionStep
            | Self::ThermalErosionStep
            | Self::AeolianDunesStep
            | Self::CliffStrata => &[Uniform, StorageRo, StorageRo, StorageRw, StorageRw],
            Self::StreamPowerErosion | Self::RoadsideGrade => &[
                Uniform, StorageRo, StorageRo, StorageRo, StorageRw, StorageRw,
            ],
            Self::GlaciationSiaStep | Self::HydrologyCarve => &[
                Uniform, StorageRo, StorageRo, StorageRw, StorageRw, StorageRw,
            ],
            Self::Terrace => &[Uniform, StorageRo, StorageRw, StorageRw],
            Self::VectorPoissonJacobi => &[Uniform, StorageRo, StorageRo, StorageRw],
            Self::ColorizeLut => &[
                Uniform, StorageRo, StorageRo, StorageRo, StorageRo, StorageRw, StorageRw,
            ],
        }
    }
}

/// Execution behavior when [`WgpuComputeBackend`] has or lacks a live `wgpu::Device`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuExecutionMode {
    #[default]
    DispatchOrCpuFallback,
    StrictGpuOnly,
}

struct GpuScratchBuffers {
    capacity_bytes: u64,
    ping_a: wgpu::Buffer,
    ping_b: wgpu::Buffer,
    aux_a: wgpu::Buffer,
    aux_b: wgpu::Buffer,
    aux_c: wgpu::Buffer,
    aux_d: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl GpuScratchBuffers {
    fn new(device: &wgpu::Device, initial_bytes: u64) -> Self {
        let cap = initial_bytes.max(1024);
        let mk = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            capacity_bytes: cap,
            ping_a: mk("terrain_ping_a"),
            ping_b: mk("terrain_ping_b"),
            aux_a: mk("terrain_aux_a"),
            aux_b: mk("terrain_aux_b"),
            aux_c: mk("terrain_aux_c"),
            aux_d: mk("terrain_aux_d"),
            readback: create_readback_buffer(device, "terrain_readback", cap),
        }
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, needed_bytes: u64) {
        if needed_bytes <= self.capacity_bytes {
            return;
        }
        *self = Self::new(device, needed_bytes.next_power_of_two());
    }
}

struct LiveWgpuPipelines {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgls: BTreeMap<TerrainPipelineKind, wgpu::BindGroupLayout>,
    pipelines: BTreeMap<TerrainPipelineKind, wgpu::ComputePipeline>,
    scratch: Mutex<GpuScratchBuffers>,
    dispatch_count: AtomicU64,
}

impl std::fmt::Debug for LiveWgpuPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveWgpuPipelines")
            .field("pipeline_count", &self.pipelines.len())
            .field(
                "dispatch_count",
                &self.dispatch_count.load(Ordering::Relaxed),
            )
            .finish()
    }
}

/// `wgpu` WGSL compute backend holding validated pipeline specs, [`GpuComputePool`],
/// live compiled `wgpu::ComputePipeline` cache, and deterministic [`CpuParallelBackend`]
/// fallback ONLY when initialized headless without a GPU adapter.
#[derive(Debug)]
pub struct WgpuComputeBackend {
    pub pool: GpuComputePool,
    pub mode: GpuExecutionMode,
    validated_shaders: BTreeMap<TerrainPipelineKind, WgslReflectionSummary>,
    live: Option<LiveWgpuPipelines>,
    cpu_fallback: CpuParallelBackend,
}

impl WgpuComputeBackend {
    /// Construct a headless offline [`WgpuComputeBackend`] validating all WGSL compute shaders
    /// via Naga (uses `cpu_fallback` unless `mode` is [`GpuExecutionMode::StrictGpuOnly`]).
    pub fn new_offline(resolution: u32) -> Result<Self> {
        let mut pool = GpuComputePool::new(resolution)?;
        let cell_count = u64::from(resolution) * u64::from(resolution);
        pool.allocate_height_pair("height", resolution, resolution)?;
        pool.allocate_roadside_pair("roadside", resolution, resolution)?;
        pool.allocate_storage_pair("flow", 8, cell_count)?;
        pool.allocate_storage_pair("terrain_state", 16, cell_count)?;
        pool.allocate_storage_pair("terrain_accum", 16, cell_count)?;

        let mut validated_shaders = BTreeMap::new();
        for &kind in TerrainPipelineKind::ALL {
            let (label, wgsl, entry) = kind.spec();
            let summary = validate_wgsl_naga(label, wgsl)?;
            if !summary.entry_points.iter().any(|e| e == entry) {
                return Err(TerrainError::WgslValidation {
                    label: label.to_owned(),
                    message: format!("missing expected entry point `{entry}`"),
                });
            }
            validated_shaders.insert(kind, summary);
        }

        // Also validate auxiliary legacy THERMAL_EROSION_WGSL shader cleanly
        let _ = validate_wgsl_naga("legacy_thermal_erosion", THERMAL_EROSION_WGSL)?;

        Ok(Self {
            pool,
            mode: GpuExecutionMode::DispatchOrCpuFallback,
            validated_shaders,
            live: None,
            cpu_fallback: CpuParallelBackend::default(),
        })
    }

    /// Explicit headless constructor (alias for [`Self::new_offline`]).
    pub fn new_headless(resolution: u32) -> Result<Self> {
        Self::new_offline(resolution)
    }

    /// Attempt to acquire a hardware `wgpu::Device` & `wgpu::Queue`; falls back to
    /// [`Self::new_headless`] ONLY when no GPU adapter is available.
    pub fn try_from_default_adapter(resolution: u32) -> Result<Self> {
        if let Some((device, queue)) = try_create_default_wgpu_device() {
            Self::from_device(device, queue, resolution)
        } else {
            Self::new_headless(resolution)
        }
    }

    /// Construct a hardware-backed [`WgpuComputeBackend`] compiling all WGSL compute pipelines
    /// and realizing [`GpuComputePool`] textures/buffers on `device`.
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        resolution: u32,
    ) -> Result<Self> {
        let mut backend = Self::new_offline(resolution)?;
        backend.pool.realize_on_device(&device);

        let mut bgls = BTreeMap::new();
        let mut pipelines = BTreeMap::new();
        for &kind in TerrainPipelineKind::ALL {
            let (label, wgsl, entry) = kind.spec();
            let _ = validate_wgsl_on_device(&device, label, wgsl)?;
            let bgl_label = format!("{label}_bgl");
            let bgl = create_compute_bgl(&device, &bgl_label, kind.binding_signature());
            let mut built = create_compute_pipelines(&device, label, wgsl, &bgl, &[entry], None);
            pipelines.insert(kind, built.remove(0));
            bgls.insert(kind, bgl);
        }

        let initial_bytes = u64::from(resolution) * u64::from(resolution) * 16;
        let scratch = Mutex::new(GpuScratchBuffers::new(&device, initial_bytes));

        backend.live = Some(LiveWgpuPipelines {
            device,
            queue,
            bgls,
            pipelines,
            scratch,
            dispatch_count: AtomicU64::new(0),
        });
        Ok(backend)
    }

    /// Borrow Naga reflection summaries for all validated WGSL compute shaders.
    #[must_use]
    pub const fn validated_shaders(&self) -> &BTreeMap<TerrainPipelineKind, WgslReflectionSummary> {
        &self.validated_shaders
    }

    /// Whether a live `wgpu::Device` and compiled compute pipelines are attached.
    #[must_use]
    pub const fn has_live_device(&self) -> bool {
        self.live.is_some()
    }

    /// Total number of real GPU compute submissions dispatched on the attached `wgpu::Device`.
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.live
            .as_ref()
            .map_or(0, |l| l.dispatch_count.load(Ordering::Relaxed))
    }

    /// Borrow a compiled [`wgpu::ComputePipeline`] when attached to a live device.
    #[must_use]
    pub fn pipeline(&self, kind: TerrainPipelineKind) -> Option<&wgpu::ComputePipeline> {
        self.live.as_ref()?.pipelines.get(&kind)
    }

    /// Borrow a cached [`wgpu::BindGroupLayout`] when attached to a live device.
    #[must_use]
    pub fn bind_group_layout(&self, kind: TerrainPipelineKind) -> Option<&wgpu::BindGroupLayout> {
        self.live.as_ref()?.bgls.get(&kind)
    }

    /// Reference to the attached [`wgpu::Device`], if any.
    #[must_use]
    pub fn device(&self) -> Option<&wgpu::Device> {
        self.live.as_ref().map(|l| l.device.as_ref())
    }

    fn require_live(&self) -> Result<&LiveWgpuPipelines> {
        self.live.as_ref().ok_or_else(|| {
            TerrainError::BackendExecution("live wgpu::Device is not attached".into())
        })
    }

    /// Execute `FbmNoise` / `RidgedNoise` / `DomainWarpNoise` on the GPU and read back `HeightField`.
    pub fn dispatch_noise_gpu(
        &self,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        params: &NoiseFbmConfig,
    ) -> Result<HeightField> {
        let live = self.require_live()?;
        let len = crate::field::checked_grid_len(width, height)?;
        let out_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let kind = match params.noise.mode {
            crate::noise::NoiseMode::Fbm => TerrainPipelineKind::FbmNoise,
            crate::noise::NoiseMode::Ridged => TerrainPipelineKind::RidgedNoise,
            crate::noise::NoiseMode::DomainWarp => TerrainPipelineKind::DomainWarpNoise,
        };
        let uniforms = params
            .noise
            .to_gpu_uniforms(width, height, bounds_min, cell_size);
        let u_buf = create_uniform_buffer(&live.device, "noise_uniforms", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, out_bytes);

        let bg = create_buffer_bind_group(
            &live.device,
            "noise_bg",
            &live.bgls[&kind],
            &[&u_buf, &scratch.ping_a],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_noise_enc"),
            });
        let wg = [width.div_ceil(8), height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_noise_pass",
            &live.pipelines[&kind],
            &[&bg],
            wg,
        );

        let mut result_buf = &scratch.ping_a;
        let mut _bias_ubuf: Option<wgpu::Buffer> = None;
        let mut _bias_bg: Option<wgpu::BindGroup> = None;
        if params.base_height_m != 0.0 {
            let nw_u = GpuNormalizeWarpUniforms {
                dims: [width, height, 0, 0],
                params0: [0.0, 1.0, 1.0, params.base_height_m],
                params1: [0.0; 4],
            };
            let ub = create_uniform_buffer(&live.device, "noise_bias_u", &nw_u);
            let b_bg = create_buffer_bind_group(
                &live.device,
                "noise_bias_bg",
                &live.bgls[&TerrainPipelineKind::NormalizeWarp],
                &[&ub, &scratch.ping_a, &scratch.ping_b],
            );
            encode_compute_pass(
                &mut encoder,
                "terrain_noise_bias_pass",
                &live.pipelines[&TerrainPipelineKind::NormalizeWarp],
                &[&b_bg],
                wg,
            );
            _bias_ubuf = Some(ub);
            _bias_bg = Some(b_bg);
            result_buf = &scratch.ping_b;
        }

        encoder.copy_buffer_to_buffer(result_buf, 0, &scratch.readback, 0, out_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut data = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut data)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        HeightField::from_data(width, height, bounds_min, cell_size, data)
    }

    /// Execute binary [`TERRAIN_COMBINE_WGSL`] on the GPU with optional mask modulation.
    pub fn dispatch_combine_gpu(
        &self,
        a: &HeightField,
        b: &HeightField,
        mask: Option<&HeightField>,
        op: CombineOp,
        weight: f32,
    ) -> Result<HeightField> {
        let live = self.require_live()?;
        if a.width != b.width || a.height != b.height {
            return Err(TerrainError::DimensionMismatch {
                expected_w: a.width,
                expected_h: a.height,
                got_w: b.width,
                got_h: b.height,
            });
        }
        let len = a.data.len();
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let op_u32 = match op {
            CombineOp::Add => 0,
            CombineOp::Subtract => 1,
            CombineOp::Multiply => 2,
            CombineOp::Min => 3,
            CombineOp::Max => 4,
            CombineOp::Lerp => 5,
        };
        let has_mask = u32::from(mask.is_some());
        let uniforms = GpuCombineUniforms {
            dims: [a.width, a.height, op_u32, has_mask],
            params: [weight, 0.0, 0.0, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "combine_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&a.data));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&b.data));
        if let Some(m) = mask {
            live.queue
                .write_buffer(&scratch.aux_b, 0, bytemuck::cast_slice(&m.data));
        }

        let bg = create_buffer_bind_group(
            &live.device,
            "combine_bg",
            &live.bgls[&TerrainPipelineKind::CombineFields],
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.aux_b,
                &scratch.ping_b,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_combine_enc"),
            });
        let wg = [a.width.div_ceil(8), a.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_combine_pass",
            &live.pipelines[&TerrainPipelineKind::CombineFields],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut data = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut data)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        HeightField::from_data(a.width, a.height, a.bounds_min, a.cell_size, data)
    }

    /// Execute [`TERRAIN_ANALYTICAL_MASKS_WGSL`] on the GPU, returning `(slope_radians, curvature_laplacian)`.
    pub fn dispatch_analytical_masks_gpu(
        &self,
        height: &HeightField,
    ) -> Result<(MaskField, MaskField)> {
        let live = self.require_live()?;
        let len = height.data.len();
        let in_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let out_bytes = (len * std::mem::size_of::<[f32; 2]>()) as u64;
        let uniforms = GpuCombineUniforms {
            dims: [height.width, height.height, 0, 0],
            params: [height.cell_size, 0.0, 0.0, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "ana_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, out_bytes.max(in_bytes));
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));

        let bg = create_buffer_bind_group(
            &live.device,
            "ana_bg",
            &live.bgls[&TerrainPipelineKind::AnalyticalMasks],
            &[&u_buf, &scratch.ping_a, &scratch.ping_b],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_ana_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_ana_pass",
            &live.pipelines[&TerrainPipelineKind::AnalyticalMasks],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, out_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut packed: Vec<[f32; 2]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut packed)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut slopes = Vec::with_capacity(len);
        let mut curvs = Vec::with_capacity(len);
        for [s, c] in packed {
            slopes.push(s);
            curvs.push(c);
        }
        Ok((
            MaskField::from_f32("slope_radians", height.width, height.height, slopes)?,
            MaskField::from_f32("curvature_laplacian", height.width, height.height, curvs)?,
        ))
    }

    /// Execute `iterations` ping-pong passes of [`TERRAIN_THERMAL_EXACT_WGSL`] on the GPU.
    pub fn dispatch_thermal_erosion_gpu(
        &self,
        height: &HeightField,
        cfg: &crate::graph::ThermalErosionConfig,
    ) -> Result<crate::erosion::ThermalErosionOutput> {
        let live = self.require_live()?;
        if !cfg.talus_angle_deg.is_finite() || !(1.0..89.0).contains(&cfg.talus_angle_deg) {
            return Err(TerrainError::InvalidParameter(format!(
                "ThermalErosionConfig.talus_angle_deg must be in (1, 89), got {}",
                cfg.talus_angle_deg
            )));
        }
        if height.width < 2 || height.height < 2 || cfg.iterations == 0 {
            return Ok(crate::erosion::ThermalErosionOutput {
                height: height.clone(),
                scree_mask: MaskField::new_f32("scree_mask", height.width, height.height, 0.0)?,
            });
        }

        let len = height.data.len();
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let tan_talus = libm::tanf(cfg.talus_angle_deg.to_radians());
        let rate = cfg.transfer_rate.clamp(0.0, 0.9);
        let uniforms = GpuThermalStepUniforms {
            dims: [height.width, height.height, cfg.iterations, 0],
            params: [height.cell_size.max(1e-4), tan_talus, rate, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "thermal_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        let zeros = vec![0.0_f32; len];
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&zeros));

        let bgl = &live.bgls[&TerrainPipelineKind::ThermalErosionStep];
        let bg_even = create_buffer_bind_group(
            &live.device,
            "thermal_bg_even",
            bgl,
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.ping_b,
                &scratch.aux_b,
            ],
        );
        let bg_odd = create_buffer_bind_group(
            &live.device,
            "thermal_bg_odd",
            bgl,
            &[
                &u_buf,
                &scratch.ping_b,
                &scratch.aux_b,
                &scratch.ping_a,
                &scratch.aux_a,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_thermal_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        for it in 0..cfg.iterations {
            let bg = if it % 2 == 0 { &bg_even } else { &bg_odd };
            encode_compute_pass(
                &mut encoder,
                "terrain_thermal_pass",
                &live.pipelines[&TerrainPipelineKind::ThermalErosionStep],
                &[bg],
                wg,
            );
        }

        let (final_h, final_scree) = if cfg.iterations % 2 == 1 {
            (&scratch.ping_b, &scratch.aux_b)
        } else {
            (&scratch.ping_a, &scratch.aux_a)
        };
        encoder.copy_buffer_to_buffer(final_h, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out_h = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_h)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        // Read back accumulated scree and normalize
        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_thermal_scree_enc"),
            });
        enc2.copy_buffer_to_buffer(final_scree, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut scree_acc = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut scree_acc)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let scree_norm = normalize_vec_01(scree_acc);
        Ok(crate::erosion::ThermalErosionOutput {
            height: HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            scree_mask: MaskField::from_f32("scree_mask", height.width, height.height, scree_norm)?,
        })
    }

    /// Execute `iterations` ping-pong Eulerian shallow-water passes of [`TERRAIN_HYDRAULIC_STEP_WGSL`] on the GPU.
    pub fn dispatch_hydraulic_erosion_gpu(
        &self,
        height: &HeightField,
        cfg: &crate::graph::HydraulicErosionConfig,
    ) -> Result<crate::erosion::HydraulicErosionOutput> {
        let live = self.require_live()?;
        if height.width < 2 || height.height < 2 || cfg.iterations == 0 {
            return Ok(crate::erosion::HydraulicErosionOutput {
                eroded_height: height.clone(),
                flow_mask: MaskField::new_f32("flow_mask", height.width, height.height, 0.0)?,
                sediment_mask: MaskField::new_f32(
                    "sediment_mask",
                    height.width,
                    height.height,
                    0.0,
                )?,
                erosion_mask: MaskField::new_f32("erosion_mask", height.width, height.height, 0.0)?,
            });
        }
        let len = height.data.len();
        let vec4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;
        let state_init: Vec<[f32; 4]> = height.data.iter().map(|&h| [h, 0.0, 0.0, 0.0]).collect();
        let accum_init = vec![[0.0_f32; 4]; len];

        let uniforms = GpuHydraulicStepUniforms {
            dims: [height.width, height.height, cfg.iterations, 0],
            sim0: [
                height.cell_size.max(1e-4),
                cfg.rain_rate.max(0.0),
                cfg.evaporation.clamp(0.01, 0.95),
                cfg.sediment_capacity.max(0.0),
            ],
            sim1: [
                cfg.erode_rate.clamp(0.0, 1.0),
                cfg.deposit_rate.clamp(0.0, 1.0),
                0.0,
                0.0,
            ],
        };
        let u_buf = create_uniform_buffer(&live.device, "hydraulic_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, vec4_bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&state_init));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&accum_init));

        let bgl = &live.bgls[&TerrainPipelineKind::HydraulicErosionStep];
        let bg_even = create_buffer_bind_group(
            &live.device,
            "hy_bg_even",
            bgl,
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.ping_b,
                &scratch.aux_b,
            ],
        );
        let bg_odd = create_buffer_bind_group(
            &live.device,
            "hy_bg_odd",
            bgl,
            &[
                &u_buf,
                &scratch.ping_b,
                &scratch.aux_b,
                &scratch.ping_a,
                &scratch.aux_a,
            ],
        );

        let steps = cfg.iterations.clamp(1, 64);
        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_hydraulic_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        for it in 0..steps {
            let bg = if it % 2 == 0 { &bg_even } else { &bg_odd };
            encode_compute_pass(
                &mut encoder,
                "terrain_hydraulic_pass",
                &live.pipelines[&TerrainPipelineKind::HydraulicErosionStep],
                &[bg],
                wg,
            );
        }
        let (final_state, final_accum) = if steps % 2 == 1 {
            (&scratch.ping_b, &scratch.aux_b)
        } else {
            (&scratch.ping_a, &scratch.aux_a)
        };
        encoder.copy_buffer_to_buffer(final_state, 0, &scratch.readback, 0, vec4_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut states: Vec<[f32; 4]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut states)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_hydraulic_acc_enc"),
            });
        enc2.copy_buffer_to_buffer(final_accum, 0, &scratch.readback, 0, vec4_bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut accums: Vec<[f32; 4]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut accums)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut out_h = Vec::with_capacity(len);
        let mut flow_raw = Vec::with_capacity(len);
        let mut sed_raw = Vec::with_capacity(len);
        let mut erode_raw = Vec::with_capacity(len);
        for (i, st) in states.iter().enumerate() {
            // Settle remaining suspended sediment back onto terrain to conserve mass
            let h_settled = st[0] + st[2];
            out_h.push(h_settled);
            flow_raw.push(accums[i][0]);
            sed_raw.push(accums[i][1] + st[2]);
            erode_raw.push((height.data[i] - h_settled).max(accums[i][2]));
        }

        Ok(crate::erosion::HydraulicErosionOutput {
            eroded_height: HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            flow_mask: MaskField::from_f32(
                "flow_mask",
                height.width,
                height.height,
                normalize_vec_01(flow_raw),
            )?,
            sediment_mask: MaskField::from_f32(
                "sediment_mask",
                height.width,
                height.height,
                normalize_vec_01(sed_raw),
            )?,
            erosion_mask: MaskField::from_f32(
                "erosion_mask",
                height.width,
                height.height,
                normalize_vec_01(erode_raw),
            )?,
        })
    }

    /// Execute `iterations` ping-pong passes of [`AEOLIAN_DUNES_WGSL`] on the GPU.
    pub fn dispatch_aeolian_dunes_gpu(
        &self,
        bedrock: &HeightField,
        initial_sand: Option<&HeightField>,
        cfg: &crate::graph::AeolianDunesConfig,
    ) -> Result<crate::aeolian::AeolianOutput> {
        let live = self.require_live()?;
        if !cfg.repose_angle_deg.is_finite() || !(1.0..=85.0).contains(&cfg.repose_angle_deg) {
            return Err(TerrainError::InvalidParameter(format!(
                "AeolianDunesConfig.repose_angle_deg must be in [1, 85], got {}",
                cfg.repose_angle_deg
            )));
        }
        let w = bedrock.width as usize;
        let h = bedrock.height as usize;
        let len = w * h;
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let wind = cfg.wind_dir.normalize_or(Vec2::X);
        let cell_size = bedrock.cell_size.max(1e-4);
        let seed32 = fold_seed_u64(cfg.seed);

        let sand_init: Vec<f32> = if let Some(s_in) = initial_sand {
            s_in.data.iter().map(|&v| v.max(0.0)).collect()
        } else {
            let mut init = Vec::with_capacity(len);
            for z in 0..h {
                let wz = bedrock.bounds_min.y + z as f32 * cell_size;
                for x in 0..w {
                    let wx = bedrock.bounds_min.x + x as f32 * cell_size;
                    let slope_deg = bedrock.slope_degrees_at_cell(x as u32, z as u32);
                    let slope_trap = (1.0 - (slope_deg - 28.0).max(0.0) / 22.0).clamp(0.05, 1.0);
                    let n = 0.5
                        + 0.5
                            * crate::noise::sample_basis_2d(
                                crate::noise::NoiseBasis::Simplex,
                                wx * 0.035,
                                wz * 0.035,
                                seed32,
                            );
                    let along = Vec2::new(wx, wz).dot(wind);
                    let ripple = 0.72 + 0.28 * libm::sinf(along * 0.12 + n * 2.4);
                    init.push((cfg.sand_supply * slope_trap * ripple * (0.65 + 0.7 * n)).max(0.0));
                }
            }
            init
        };

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct AeolianUniforms {
            dims: [u32; 4],
            wind_params: [f32; 4],
            sim_params: [f32; 4],
        }
        let tan_repose = libm::tanf((cfg.repose_angle_deg - 1.1).max(1.0).to_radians());
        let hop_cells = (1.4 + cfg.wind_speed.clamp(0.0, 3.0) * 1.1).clamp(1.0, 4.5);
        let salt_rate = (0.28 * cfg.wind_speed.clamp(0.0, 3.0)).clamp(0.0, 0.7);
        let uniforms = AeolianUniforms {
            dims: [bedrock.width, bedrock.height, cfg.iterations, 0],
            wind_params: [wind.x, wind.y, cfg.wind_speed.max(0.0), cell_size],
            sim_params: [tan_repose, salt_rate, hop_cells, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "aeolian_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&bedrock.data));
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&sand_init));

        let bgl = &live.bgls[&TerrainPipelineKind::AeolianDunesStep];
        let bg_even = create_buffer_bind_group(
            &live.device,
            "aeo_bg_even",
            bgl,
            &[
                &u_buf,
                &scratch.aux_a,
                &scratch.ping_a,
                &scratch.ping_b,
                &scratch.aux_b,
            ],
        );
        let bg_odd = create_buffer_bind_group(
            &live.device,
            "aeo_bg_odd",
            bgl,
            &[
                &u_buf,
                &scratch.aux_a,
                &scratch.ping_b,
                &scratch.ping_a,
                &scratch.aux_b,
            ],
        );

        let steps = cfg.iterations.max(1);
        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_aeolian_enc"),
            });
        let wg = [bedrock.width.div_ceil(8), bedrock.height.div_ceil(8), 1];
        for it in 0..steps {
            let bg = if it % 2 == 0 { &bg_even } else { &bg_odd };
            encode_compute_pass(
                &mut encoder,
                "terrain_aeolian_pass",
                &live.pipelines[&TerrainPipelineKind::AeolianDunesStep],
                &[bg],
                wg,
            );
        }
        let final_sand = if steps % 2 == 1 {
            &scratch.ping_b
        } else {
            &scratch.ping_a
        };
        encoder.copy_buffer_to_buffer(final_sand, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut sand = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut sand)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_aeolian_shadow_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.aux_b, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut wind_shadow: Vec<f32> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut wind_shadow)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let surface: Vec<f32> = bedrock
            .data
            .iter()
            .zip(sand.iter())
            .map(|(&b, &s)| b + s)
            .collect();
        let heightfield = HeightField::from_data(
            bedrock.width,
            bedrock.height,
            bedrock.bounds_min,
            bedrock.cell_size,
            surface,
        )?;
        let sand_depth = HeightField::from_data(
            bedrock.width,
            bedrock.height,
            bedrock.bounds_min,
            bedrock.cell_size,
            sand,
        )?;
        let mut crest_vals = vec![0.0_f32; len];
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let s = sand_depth.data[idx];
                if s <= 0.05 {
                    continue;
                }
                let lap = heightfield.curvature_at_cell(x as u32, z as u32);
                let convex = (-lap * cell_size).clamp(0.0, 1.0);
                let dx = (x as f32 + wind.x).round().clamp(0.0, (w - 1) as f32) as usize;
                let dz = (z as f32 + wind.y).round().clamp(0.0, (h - 1) as f32) as usize;
                let lee_shadow = wind_shadow[dz * w + dx];
                let sand_w = (s / (cfg.sand_supply.max(0.5) * 0.6)).clamp(0.0, 1.0);
                crest_vals[idx] = (convex * (0.45 + 0.55 * lee_shadow) * sand_w).clamp(0.0, 1.0);
            }
        }
        let crest_norm = normalize_vec_01(crest_vals);

        Ok(crate::aeolian::AeolianOutput {
            heightfield,
            sand_depth,
            wind_shadow_mask: MaskField::from_f32(
                "wind_shadow_mask",
                bedrock.width,
                bedrock.height,
                wind_shadow,
            )?,
            dune_crest_mask: MaskField::from_f32(
                "dune_crest_mask",
                bedrock.width,
                bedrock.height,
                crest_norm,
            )?,
        })
    }

    /// Execute `GLACIATION_SIA_WGSL` on the GPU.
    pub fn dispatch_glaciation_gpu(
        &self,
        bedrock: &HeightField,
        cfg: &crate::graph::GlaciationConfig,
    ) -> Result<crate::glaciation::GlaciationOutput> {
        let live = self.require_live()?;
        let len = bedrock.data.len();
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let precip = 0.45_f32;
        let mut ice_init = vec![0.0_f32; len];
        for (i, &b) in bedrock.data.iter().enumerate() {
            let rel = b - cfg.snowline_m;
            if rel > 0.0 {
                ice_init[i] = precip * 8.0 * (rel / 60.0).clamp(0.05, 1.5);
            }
        }

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct GlaciationUniforms {
            dims: [u32; 4],
            climate: [f32; 4],
            physics: [f32; 4],
        }
        let steps = cfg.iterations.max(1) * 2;
        let uniforms = GlaciationUniforms {
            dims: [bedrock.width, bedrock.height, steps, 0],
            climate: [bedrock.cell_size.max(1e-4), cfg.snowline_m, precip, 0.5],
            physics: [
                cfg.ice_flow_rate.max(0.0),
                cfg.abrasion_rate.max(0.0),
                cfg.moraine_deposit.max(0.0),
                16.0,
            ],
        };
        let u_buf = create_uniform_buffer(&live.device, "glac_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&bedrock.data));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&ice_init));

        let bgl = &live.bgls[&TerrainPipelineKind::GlaciationSiaStep];
        let bg_even = create_buffer_bind_group(
            &live.device,
            "glac_bg_even",
            bgl,
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.ping_b,
                &scratch.aux_b,
                &scratch.aux_c,
            ],
        );
        let bg_odd = create_buffer_bind_group(
            &live.device,
            "glac_bg_odd",
            bgl,
            &[
                &u_buf,
                &scratch.ping_b,
                &scratch.aux_b,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.aux_c,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_glac_enc"),
            });
        let wg = [bedrock.width.div_ceil(8), bedrock.height.div_ceil(8), 1];
        for it in 0..steps {
            let bg = if it % 2 == 0 { &bg_even } else { &bg_odd };
            encode_compute_pass(
                &mut encoder,
                "terrain_glac_pass",
                &live.pipelines[&TerrainPipelineKind::GlaciationSiaStep],
                &[bg],
                wg,
            );
        }

        let (final_bed, final_ice) = if steps % 2 == 1 {
            (&scratch.ping_b, &scratch.aux_b)
        } else {
            (&scratch.ping_a, &scratch.aux_a)
        };
        encoder.copy_buffer_to_buffer(final_bed, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut bed_out: Vec<f32> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut bed_out)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_glac_ice_enc"),
            });
        enc2.copy_buffer_to_buffer(final_ice, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut ice_out: Vec<f32> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut ice_out)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc3 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_glac_mor_enc"),
            });
        enc3.copy_buffer_to_buffer(&scratch.aux_c, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(enc3.finish()));
        let mut mor_out = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut mor_out)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let snow_vals: Vec<f32> = ice_out
            .iter()
            .zip(bed_out.iter())
            .map(|(&ic, &b)| {
                let s = ((b + ic - cfg.snowline_m) / 30.0).clamp(0.0, 1.0);
                s.max((ic / 4.0).clamp(0.0, 1.0))
            })
            .collect();
        let glacier_vals: Vec<f32> = ice_out
            .iter()
            .map(|&ic| (ic / 8.0).clamp(0.0, 1.0))
            .collect();
        let moraine_vals = normalize_vec_01(mor_out);

        Ok(crate::glaciation::GlaciationOutput {
            bedrock: HeightField::from_data(
                bedrock.width,
                bedrock.height,
                bedrock.bounds_min,
                bedrock.cell_size,
                bed_out,
            )?,
            ice_thickness: HeightField::from_data(
                bedrock.width,
                bedrock.height,
                bedrock.bounds_min,
                bedrock.cell_size,
                ice_out,
            )?,
            snow_mask: MaskField::from_f32("snow_mask", bedrock.width, bedrock.height, snow_vals)?,
            glacier_mask: MaskField::from_f32(
                "glacier_mask",
                bedrock.width,
                bedrock.height,
                glacier_vals,
            )?,
            moraine_scree_mask: MaskField::from_f32(
                "moraine_scree_mask",
                bedrock.width,
                bedrock.height,
                moraine_vals,
            )?,
        })
    }

    /// Execute [`TERRAIN_CLIFF_STRATA_WGSL`] on the GPU matching `Cliff27D` CPU evaluation.
    pub fn dispatch_cliff_strata_gpu(
        &self,
        height: &HeightField,
        cfg: &crate::graph::Cliff27DConfig,
    ) -> Result<(HeightField, MaskField, MaskField)> {
        let live = self.require_live()?;
        let strata = crate::cliffs::StrataStack::from_cliff_config(cfg);
        let tri_cfg = crate::cliffs::TriplanarCliffConfig {
            displacement_scale_m: (cfg.overhang_depth_m.max(0.0) * 0.35).clamp(0.0, 4.0),
            strata_ledge_gain: cfg.strata_hardness_contrast.clamp(0.0, 2.0),
            slope_threshold_deg: cfg.fracture_slope_deg.clamp(15.0, 85.0),
            seed: cfg.seed,
            ..Default::default()
        };
        let len = height.data.len();
        let h_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let m_bytes = (len * std::mem::size_of::<[f32; 2]>()) as u64;

        let uniforms = GpuCliffStrataUniforms {
            dims: [
                height.width,
                height.height,
                strata.lut.len().max(1) as u32,
                fold_seed_u64(tri_cfg.seed),
            ],
            bounds_cell: [
                height.bounds_min.x,
                height.bounds_min.y,
                height.cell_size,
                0.0,
            ],
            strata_seeds: [
                fold_seed_u64(strata.seed),
                fold_seed_u64(strata.seed ^ 0x9E37_79B9_7F4A_7C15),
                fold_seed_u64(tri_cfg.seed ^ 0x517C_C1B7_2722_0A95),
                fold_seed_u64(tri_cfg.seed ^ 0xA24B_AED4_963E_E407),
            ],
            strata_f0: [
                strata.lut_period_m,
                strata.fold_amplitude_m,
                strata.fold_frequency,
                strata.dip_tilt_xz.x,
            ],
            cliff_f0: [
                strata.dip_tilt_xz.y,
                tri_cfg.displacement_scale_m,
                tri_cfg.strata_ledge_gain,
                cfg.fracture_slope_deg,
            ],
            cliff_f1: [
                tri_cfg.triplanar_sharpness,
                tri_cfg.detail_frequency,
                tri_cfg.fracture_gain,
                tri_cfg.slope_threshold_deg,
            ],
        };
        let u_buf = create_uniform_buffer(&live.device, "cliff_strata_u", &uniforms);
        let lut_buf = create_storage_init_buffer(
            &live.device,
            "cliff_strata_lut",
            &strata.lut,
            wgpu::BufferUsages::empty(),
        );

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, m_bytes.max(h_bytes));
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));

        let bg = create_buffer_bind_group(
            &live.device,
            "cliff_strata_bg",
            &live.bgls[&TerrainPipelineKind::CliffStrata],
            &[
                &u_buf,
                &lut_buf,
                &scratch.ping_a,
                &scratch.ping_b,
                &scratch.aux_a,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_cliff_strata_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_cliff_strata_pass",
            &live.pipelines[&TerrainPipelineKind::CliffStrata],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, h_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out_h = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_h)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_cliff_masks_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.aux_a, 0, &scratch.readback, 0, m_bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut mask_pairs: Vec<[f32; 2]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut mask_pairs)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut cliff_vals = Vec::with_capacity(len);
        let mut hard_vals = Vec::with_capacity(len);
        for [c, h_val] in mask_pairs {
            cliff_vals.push(c);
            hard_vals.push(h_val);
        }

        Ok((
            HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            MaskField::from_f32("cliff_mask", height.width, height.height, cliff_vals)?,
            MaskField::from_f32(
                "strata_hardness_mask",
                height.width,
                height.height,
                hard_vals,
            )?,
        ))
    }

    /// Execute [`RIVER_FLOW_CARVE_WGSL`] on the GPU for a list of river stations.
    pub fn dispatch_hydrology_carve_gpu(
        &self,
        height: &HeightField,
        stations: &[crate::hydrology::GpuRiverStation],
        bank_slope: f32,
        flow_speed_scale: f32,
        depth_scale: f32,
    ) -> Result<(HeightField, Vec<Vec2>, MaskField, MaskField)> {
        let live = self.require_live()?;
        let len = height.data.len();
        let f_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let v2_bytes = (len * std::mem::size_of::<[f32; 2]>()) as u64;
        let v4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;

        let uniforms = crate::hydrology::GpuRiverUniforms {
            dims: [height.width, height.height, stations.len() as u32, 0],
            bounds_params: [
                height.bounds_min.x,
                height.bounds_min.y,
                height.cell_size,
                bank_slope,
            ],
            flow_params: [flow_speed_scale, depth_scale, 0.0, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "hydro_u", &uniforms);
        let dummy_station = [crate::hydrology::GpuRiverStation::zeroed()];
        let station_slice = if stations.is_empty() {
            &dummy_station[..]
        } else {
            stations
        };
        let st_buf = create_storage_init_buffer(
            &live.device,
            "hydro_stations",
            station_slice,
            wgpu::BufferUsages::empty(),
        );

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, v4_bytes.max(f_bytes));
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));

        let bg = create_buffer_bind_group(
            &live.device,
            "hydro_bg",
            &live.bgls[&TerrainPipelineKind::HydrologyCarve],
            &[
                &u_buf,
                &st_buf,
                &scratch.ping_a,
                &scratch.ping_b,
                &scratch.aux_a,
                &scratch.aux_b,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_hydro_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_hydro_pass",
            &live.pipelines[&TerrainPipelineKind::HydrologyCarve],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, f_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out_h = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_h)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_hydro_flow_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.aux_a, 0, &scratch.readback, 0, v2_bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut raw_flow: Vec<[f32; 2]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut raw_flow)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc3 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_hydro_mask_enc"),
            });
        enc3.copy_buffer_to_buffer(&scratch.aux_b, 0, &scratch.readback, 0, v4_bytes);
        live.queue.submit(Some(enc3.finish()));
        let mut raw_masks: Vec<[f32; 4]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut raw_masks)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let flow = raw_flow.into_iter().map(|[x, z]| Vec2::new(x, z)).collect();
        let river_vals: Vec<f32> = raw_masks.iter().map(|m| m[0]).collect();
        let wet_vals: Vec<f32> = raw_masks.iter().map(|m| m[3]).collect();

        Ok((
            HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            flow,
            MaskField::from_f32("river_mask", height.width, height.height, river_vals)?,
            MaskField::from_f32("wet_bank_mask", height.width, height.height, wet_vals)?,
        ))
    }

    /// Execute [`TERRAIN_TERRACE_WGSL`] on the GPU.
    pub fn dispatch_terrace_gpu(
        &self,
        height: &HeightField,
        steps: u32,
        smooth_mode: bool,
        sharpness: f32,
        strength: f32,
    ) -> Result<(HeightField, MaskField)> {
        let live = self.require_live()?;
        let len = height.data.len();
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let (min_h, max_h) = height.min_max();
        let inv_span = 1.0 / (max_h - min_h).max(1e-6);
        let uniforms = GpuTerraceUniforms {
            dims: [
                height.width,
                height.height,
                steps.max(1),
                u32::from(!smooth_mode),
            ],
            params: [
                min_h,
                inv_span,
                sharpness.clamp(0.01, 0.99),
                strength.clamp(0.0, 1.0),
            ],
        };
        let u_buf = create_uniform_buffer(&live.device, "terrace_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));

        let bg = create_buffer_bind_group(
            &live.device,
            "terrace_bg",
            &live.bgls[&TerrainPipelineKind::Terrace],
            &[&u_buf, &scratch.ping_a, &scratch.ping_b, &scratch.aux_a],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_terrace_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_terrace_pass",
            &live.pipelines[&TerrainPipelineKind::Terrace],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out_h = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_h)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_terrace_mask_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.aux_a, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut out_m = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_m)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        Ok((
            HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            MaskField::from_f32("terrace_mask", height.width, height.height, out_m)?,
        ))
    }

    /// Execute [`TERRAIN_NORMALIZE_WARP_WGSL`] on the GPU (`mode`: `0=affine`, `1=normalize01`, `2=domain_warp`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_normalize_warp_gpu(
        &self,
        field: &HeightField,
        mode: u32,
        scale: f32,
        bias: f32,
        warp_amp_m: f32,
        warp_freq: f32,
        seed: u64,
    ) -> Result<HeightField> {
        let live = self.require_live()?;
        let len = field.data.len();
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let (min_v, max_v) = field.min_max();
        let inv_span = 1.0 / (max_v - min_v).max(1e-6);
        let uniforms = GpuNormalizeWarpUniforms {
            dims: [field.width, field.height, mode, fold_seed_u64(seed)],
            params0: [min_v, inv_span, scale, bias],
            params1: [warp_amp_m, warp_freq, field.cell_size, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "nw_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&field.data));

        let bg = create_buffer_bind_group(
            &live.device,
            "nw_bg",
            &live.bgls[&TerrainPipelineKind::NormalizeWarp],
            &[&u_buf, &scratch.ping_a, &scratch.ping_b],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_nw_enc"),
            });
        let wg = [field.width.div_ceil(8), field.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_nw_pass",
            &live.pipelines[&TerrainPipelineKind::NormalizeWarp],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        HeightField::from_data(
            field.width,
            field.height,
            field.bounds_min,
            field.cell_size,
            out,
        )
    }

    /// Execute [`COLORIZE_LUT_WGSL`] on the GPU.
    pub fn dispatch_colorize_gpu(
        &self,
        height: &HeightField,
        masks: &crate::colorize::AnalyticalMasks,
        roadside: Option<&RoadsideField>,
        preset: crate::graph::ColorizePreset,
    ) -> Result<(Vec<u32>, Vec<[f32; 4]>)> {
        let live = self.require_live()?;
        let len = height.data.len();
        let u32_bytes = (len * std::mem::size_of::<u32>()) as u64;
        let vec4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;

        let uniforms =
            crate::colorize::GpuColorizeUniforms::new(height, preset, roadside.is_some());
        let u_buf = create_uniform_buffer(&live.device, "colorize_u", &uniforms);

        let mut m0 = Vec::with_capacity(len);
        let mut m1 = Vec::with_capacity(len);
        for i in 0..len {
            let x = (i as u32) % height.width;
            let z = (i as u32) / height.width;
            m0.push([
                masks.slope_deg.get_f32(x, z),
                masks.horizon_ao.get_f32(x, z),
                masks.flow_accum.get_f32(x, z),
                masks.scree.get_f32(x, z),
            ]);
            m1.push([
                masks.moisture.get_f32(x, z),
                masks.solar_insolation.get_f32(x, z),
                masks.plan_curvature.get_f32(x, z),
                masks.profile_curvature.get_f32(x, z),
            ]);
        }
        let rs_dummy = vec![[0.0_f32; 4]; len];
        let rs_slice: &[[f32; 4]] = roadside.map_or(&rs_dummy, RoadsideField::as_raw_f32x4);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, vec4_bytes);
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&m0));
        live.queue
            .write_buffer(&scratch.aux_b, 0, bytemuck::cast_slice(&m1));
        live.queue
            .write_buffer(&scratch.aux_c, 0, bytemuck::cast_slice(rs_slice));

        let bg = create_buffer_bind_group(
            &live.device,
            "colorize_bg",
            &live.bgls[&TerrainPipelineKind::ColorizeLut],
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &scratch.aux_b,
                &scratch.aux_c,
                &scratch.aux_d,
                &scratch.ping_b,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_colorize_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_colorize_pass",
            &live.pipelines[&TerrainPipelineKind::ColorizeLut],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.aux_d, 0, &scratch.readback, 0, u32_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut albedo_u32 = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut albedo_u32)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_colorize_pbr_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, vec4_bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut pbr_mat = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut pbr_mat)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        Ok((albedo_u32, pbr_mat))
    }

    /// Execute [`VECTOR_POISSON_JACOBI_WGSL`] ping-pong passes on the GPU.
    pub fn dispatch_vector_jacobi_gpu(
        &self,
        width: u32,
        height: u32,
        constraints: &[[f32; 4]],
        iterations: u32,
    ) -> Result<Vec<f32>> {
        let live = self.require_live()?;
        let len = crate::field::checked_grid_len(width, height)?;
        let f_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let v4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;

        let uniforms = crate::vector::GpuVectorJacobiUniforms {
            dims: [width, height, iterations, 0],
            params: [0.85, 1.0, 0.0, 0.0],
        };
        let u_buf = create_uniform_buffer(&live.device, "vec_jac_u", &uniforms);

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, v4_bytes.max(f_bytes));
        let zeros = vec![0.0_f32; len];
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&zeros));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(constraints));

        let bgl = &live.bgls[&TerrainPipelineKind::VectorPoissonJacobi];
        let bg_even = create_buffer_bind_group(
            &live.device,
            "vec_jac_even",
            bgl,
            &[&u_buf, &scratch.ping_a, &scratch.aux_a, &scratch.ping_b],
        );
        let bg_odd = create_buffer_bind_group(
            &live.device,
            "vec_jac_odd",
            bgl,
            &[&u_buf, &scratch.ping_b, &scratch.aux_a, &scratch.ping_a],
        );

        let iters = iterations.max(1);
        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_vec_jac_enc"),
            });
        let wg = [width.div_ceil(8), height.div_ceil(8), 1];
        for it in 0..iters {
            let bg = if it % 2 == 0 { &bg_even } else { &bg_odd };
            encode_compute_pass(
                &mut encoder,
                "terrain_vec_jac_pass",
                &live.pipelines[&TerrainPipelineKind::VectorPoissonJacobi],
                &[bg],
                wg,
            );
        }
        let final_buf = if iters % 2 == 1 {
            &scratch.ping_b
        } else {
            &scratch.ping_a
        };
        encoder.copy_buffer_to_buffer(final_buf, 0, &scratch.readback, 0, f_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut delta = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut delta)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        Ok(delta)
    }

    /// Execute [`ROADSIDE_GRADE_WGSL`] on the GPU for a graded road polyline.
    pub fn dispatch_roadside_grade_gpu(
        &self,
        height: &HeightField,
        road: &crate::roads::GradedRoadPolyline,
        cfg: &crate::graph::RoadNetworkConfig,
    ) -> Result<(HeightField, RoadsideField)> {
        let live = self.require_live()?;
        let len = height.data.len();
        let f_bytes = (len * std::mem::size_of::<f32>()) as u64;
        let v4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;

        let segments = crate::roads::road_to_gpu_segments(road);
        let uniforms = crate::roads::GpuRoadGradeUniforms {
            dims: [
                height.width,
                height.height,
                segments.len() as u32,
                fold_seed_u64(cfg.seed),
            ],
            world_bounds: [
                height.bounds_min.x,
                height.bounds_min.y,
                height.cell_size,
                18.0,
            ],
            profile0: [
                cfg.road_half_width_m.max(0.5),
                cfg.shoulder_width_m.max(0.1),
                cfg.ditch_width_m.max(0.1),
                0.08,
            ],
            profile1: [
                libm::tanf(cfg.cut_angle_deg.clamp(10.0, 85.0).to_radians()),
                libm::tanf(cfg.fill_angle_deg.clamp(10.0, 85.0).to_radians()),
                cfg.ditch_depth_m.max(0.0),
                cfg.noise_fray.max(0.0),
            ],
        };
        let u_buf = create_uniform_buffer(&live.device, "road_grade_u", &uniforms);
        let dummy_seg = [crate::roads::GpuRoadSegment::zeroed()];
        let seg_slice = if segments.is_empty() {
            &dummy_seg[..]
        } else {
            &segments
        };
        let seg_buf = create_storage_init_buffer(
            &live.device,
            "road_segments",
            seg_slice,
            wgpu::BufferUsages::empty(),
        );
        let ones = vec![0.5_f32; len];

        let mut scratch = live
            .scratch
            .lock()
            .map_err(|_| TerrainError::BackendExecution("GPU scratch mutex poisoned".into()))?;
        scratch.ensure_capacity(&live.device, v4_bytes.max(f_bytes));
        live.queue
            .write_buffer(&scratch.ping_a, 0, bytemuck::cast_slice(&height.data));
        live.queue
            .write_buffer(&scratch.aux_a, 0, bytemuck::cast_slice(&ones));

        let bg = create_buffer_bind_group(
            &live.device,
            "road_grade_bg",
            &live.bgls[&TerrainPipelineKind::RoadsideGrade],
            &[
                &u_buf,
                &scratch.ping_a,
                &scratch.aux_a,
                &seg_buf,
                &scratch.ping_b,
                &scratch.aux_b,
            ],
        );

        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_road_enc"),
            });
        let wg = [height.width.div_ceil(8), height.height.div_ceil(8), 1];
        encode_compute_pass(
            &mut encoder,
            "terrain_road_pass",
            &live.pipelines[&TerrainPipelineKind::RoadsideGrade],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.ping_b, 0, &scratch.readback, 0, f_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out_h = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out_h)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let mut enc2 = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain_road_rf_enc"),
            });
        enc2.copy_buffer_to_buffer(&scratch.aux_b, 0, &scratch.readback, 0, v4_bytes);
        live.queue.submit(Some(enc2.finish()));
        let mut raw_rf: Vec<[f32; 4]> = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut raw_rf)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        Ok((
            HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                out_h,
            )?,
            RoadsideField::from_raw_f32x4(height.width, height.height, &raw_rf)?,
        ))
    }

    fn eval_node_gpu(
        &self,
        node: &TerrainNode,
        inputs: &[&TerrainChunkOutput],
        resolution: u32,
        bounds_min: Vec2,
        world_size_m: f32,
    ) -> Result<TerrainChunkOutput> {
        let cell_size = HeightField::cell_size_for_world_extent(resolution, world_size_m)?;
        let len = crate::field::checked_grid_len(resolution, resolution)?;

        match &node.kind {
            TerrainNodeKind::NoiseFbm(cfg) => {
                let mut hf =
                    self.dispatch_noise_gpu(resolution, resolution, bounds_min, cell_size, cfg)?;
                if let Some(base) = inputs.first() {
                    let resampled = base.resample_to(resolution)?;
                    hf = self.dispatch_combine_gpu(
                        &hf,
                        &resampled.heightfield,
                        None,
                        CombineOp::Add,
                        1.0,
                    )?;
                }
                TerrainChunkOutput::from_heightfield(hf)
            }
            TerrainNodeKind::Mountain(cfg) => {
                let ridge_cfg = NoiseFbmConfig {
                    noise: crate::noise::NoiseConfig {
                        seed: cfg.seed,
                        basis: crate::noise::NoiseBasis::Simplex,
                        mode: crate::noise::NoiseMode::Ridged,
                        frequency: 2.6 / cfg.radius_m.max(1.0),
                        octaves: 5,
                        amplitude: cfg.peak_height_m * 0.55,
                        ..Default::default()
                    },
                    base_height_m: 0.0,
                };
                let mut m_hf = self.dispatch_noise_gpu(
                    resolution, resolution, bounds_min, cell_size, &ridge_cfg,
                )?;
                let mut ridge_vals = Vec::with_capacity(len);
                let mut drain_vals = Vec::with_capacity(len);
                let mut cirque_vals = Vec::with_capacity(len);
                let sharp = cfg.ridge_sharpness.clamp(0.25, 6.0);
                for z in 0..resolution {
                    let wz = bounds_min.y + z as f32 * cell_size;
                    for x in 0..resolution {
                        let wx = bounds_min.x + x as f32 * cell_size;
                        let r = (Vec2::new(wx, wz) - cfg.center).length() / cfg.radius_m.max(1.0);
                        let env = (1.0 - r.clamp(0.0, 1.0)).powf(sharp);
                        let idx = z as usize * resolution as usize + x as usize;
                        let raw_r = (m_hf.data[idx] / cfg.peak_height_m.max(1.0)).clamp(0.0, 1.0);
                        m_hf.data[idx] = env * (cfg.peak_height_m * 0.45 + m_hf.data[idx]);
                        ridge_vals.push((env * raw_r).clamp(0.0, 1.0));
                        drain_vals.push((env * (1.0 - raw_r)).clamp(0.0, 1.0));
                        cirque_vals.push((env * (1.0 - r.clamp(0.0, 1.0)) * 0.5).clamp(0.0, 1.0));
                    }
                }
                let mut out = if let Some(in0) = inputs.first() {
                    let mut base = in0.resample_to(resolution)?;
                    base.heightfield = self.dispatch_combine_gpu(
                        &base.heightfield,
                        &m_hf,
                        None,
                        CombineOp::Add,
                        1.0,
                    )?;
                    base
                } else {
                    TerrainChunkOutput::from_heightfield(m_hf)?
                };
                out.insert_mask(MaskField::from_f32(
                    "mountain_ridge_mask",
                    resolution,
                    resolution,
                    ridge_vals,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "mountain_drainage_area",
                    resolution,
                    resolution,
                    drain_vals,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "mountain_cirque_mask",
                    resolution,
                    resolution,
                    cirque_vals,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::Combine(cfg) => {
                if inputs.len() < 2 {
                    return Err(TerrainError::MissingRequiredInput {
                        node: node.id,
                        port: inputs.len(),
                    });
                }
                let mut out = inputs[0].resample_to(resolution)?;
                let rhs = inputs[1].resample_to(resolution)?;
                let mask = if let Some(m) = inputs.get(2) {
                    Some(m.resample_to(resolution)?)
                } else {
                    None
                };
                out.heightfield = self.dispatch_combine_gpu(
                    &out.heightfield,
                    &rhs.heightfield,
                    mask.as_ref().map(|m| &m.heightfield),
                    cfg.op,
                    cfg.weight,
                )?;
                for (k, v) in rhs.masks {
                    out.masks.entry(k).or_insert(v);
                }
                Ok(out)
            }
            TerrainNodeKind::ThermalErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let thermal = self.dispatch_thermal_erosion_gpu(&out.heightfield, cfg)?;
                out.heightfield = thermal.height;
                out.insert_mask(thermal.scree_mask)?;
                Ok(out)
            }
            TerrainNodeKind::LayeredErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                crate::layered_erosion::eval_node(&mut out, cfg)?;
                Ok(out)
            }
            TerrainNodeKind::HydraulicErosion(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let hydro = self.dispatch_hydraulic_erosion_gpu(&out.heightfield, cfg)?;
                out.heightfield = hydro.eroded_height;
                out.insert_mask(hydro.flow_mask)?;
                out.insert_mask(hydro.sediment_mask)?;
                out.insert_mask(hydro.erosion_mask)?;
                Ok(out)
            }
            TerrainNodeKind::StochasticTransport(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let hy_cfg = crate::graph::HydraulicErosionConfig {
                    iterations: cfg.iterations,
                    rain_rate: 0.02,
                    evaporation: (1.0 - cfg.momentum_retention).clamp(0.05, 0.9),
                    sediment_capacity: 1.5,
                    erode_rate: cfg.entrainment.clamp(0.0, 1.0),
                    deposit_rate: cfg.deposition.clamp(0.0, 1.0),
                };
                let hydro = self.dispatch_hydraulic_erosion_gpu(&out.heightfield, &hy_cfg)?;
                let (slopes, _) = self.dispatch_analytical_masks_gpu(&hydro.eroded_height)?;
                let mut fan_vals = Vec::with_capacity(len);
                for i in 0..len {
                    let x = (i as u32) % resolution;
                    let z = (i as u32) / resolution;
                    let flat = (1.0 - slopes.get_f32(x, z) * 2.0).clamp(0.0, 1.0);
                    fan_vals.push((hydro.sediment_mask.get_f32(x, z) * flat).clamp(0.0, 1.0));
                }
                out.heightfield = hydro.eroded_height;
                out.insert_mask(hydro.flow_mask)?;
                out.insert_mask(hydro.sediment_mask)?;
                out.insert_mask(MaskField::from_f32(
                    "fan_mask", resolution, resolution, fan_vals,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::LivingWeathering(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let hy_cfg = crate::graph::HydraulicErosionConfig {
                    iterations: cfg.iterations,
                    rain_rate: cfg.rain_intensity * 0.08,
                    evaporation: 0.15,
                    sediment_capacity: 1.2,
                    erode_rate: cfg.cut_erodibility.clamp(0.0, 1.0),
                    deposit_rate: 0.35,
                };
                let hydro = self.dispatch_hydraulic_erosion_gpu(&out.heightfield, &hy_cfg)?;
                let th_cfg = crate::graph::ThermalErosionConfig {
                    iterations: cfg.iterations.min(4),
                    talus_angle_deg: 38.0,
                    transfer_rate: 0.25,
                };
                let thermal = self.dispatch_thermal_erosion_gpu(&hydro.eroded_height, &th_cfg)?;
                // Preserve paved roadway crown via roadside zone_blend
                let mut final_h = thermal.height;
                for i in 0..len {
                    let zb = out.roadside.cells[i].zone_blend;
                    let k = if zb < 0.2 {
                        cfg.road_erodibility
                    } else if zb < 0.45 {
                        cfg.shoulder_erodibility
                    } else {
                        1.0
                    };
                    final_h.data[i] =
                        out.heightfield.data[i] + (final_h.data[i] - out.heightfield.data[i]) * k;
                }
                out.heightfield = final_h;
                let mut runoff = hydro.flow_mask;
                runoff.name = "runoff_mask".to_owned();
                let mut talus = thermal.scree_mask;
                talus.name = "talus_mask".to_owned();
                out.insert_mask(runoff)?;
                out.insert_mask(hydro.sediment_mask)?;
                out.insert_mask(talus)?;
                Ok(out)
            }
            TerrainNodeKind::AeolianDunes(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let dunes = self.dispatch_aeolian_dunes_gpu(&out.heightfield, None, cfg)?;
                out.heightfield = dunes.heightfield;
                out.insert_mask(MaskField::from_f32(
                    "sand_depth",
                    resolution,
                    resolution,
                    dunes.sand_depth.data,
                )?)?;
                out.insert_mask(dunes.wind_shadow_mask)?;
                out.insert_mask(dunes.dune_crest_mask)?;
                Ok(out)
            }
            TerrainNodeKind::Glaciation(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let glacier = self.dispatch_glaciation_gpu(&out.heightfield, cfg)?;
                out.heightfield = glacier.bedrock;
                out.insert_mask(glacier.snow_mask)?;
                out.insert_mask(glacier.glacier_mask)?;
                out.insert_mask(glacier.moraine_scree_mask)?;
                Ok(out)
            }
            TerrainNodeKind::Cliff27D(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let (hf, cliff_mask, hard_mask) =
                    self.dispatch_cliff_strata_gpu(&out.heightfield, cfg)?;
                out.heightfield = hf;
                let mut cliff_27d = cliff_mask.clone();
                cliff_27d.name = "cliff_27d_mask".to_owned();
                out.insert_mask(cliff_mask)?;
                out.insert_mask(cliff_27d)?;
                out.insert_mask(hard_mask)?;
                Ok(out)
            }
            TerrainNodeKind::SRiver(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let hydro_cfg = map_graph_s_river_config(cfg);
                let planform =
                    crate::hydrology::simulate_meander_planform(&hydro_cfg, Some(&out.heightfield));
                let speed_scale = (cfg.flow_speed_mps.max(0.0) / 2.4).clamp(0.0, 8.0);
                let gpu_stations: Vec<crate::hydrology::GpuRiverStation> = planform
                    .stations
                    .iter()
                    .map(|st| crate::hydrology::GpuRiverStation {
                        pos_water_s: [st.pos.x, st.pos.y, st.water_surface_y, st.arc_length_s],
                        tan_curv_width: [
                            st.tangent.x,
                            st.tangent.y,
                            st.curvature_r0,
                            st.hydraulic.width_m,
                        ],
                        depth_flow_bank: [
                            st.hydraulic.depth_m,
                            cfg.flow_speed_mps.max(0.5),
                            cfg.bank_shoulder_m,
                            0.0,
                        ],
                    })
                    .collect();
                let (hf, flow, river_mask, wet_bank_mask) = self.dispatch_hydrology_carve_gpu(
                    &out.heightfield,
                    &gpu_stations,
                    hydro_cfg.bank_slope,
                    speed_scale,
                    hydro_cfg.channel_depth_scale,
                )?;
                let oxbow_mask = MaskField::new_f32("oxbow_mask", resolution, resolution, 0.0)?;
                let mut alluvial_vals = vec![0.0_f32; len];
                for (i, dst) in alluvial_vals.iter_mut().enumerate() {
                    let x = (i as u32) % resolution;
                    let z = (i as u32) / resolution;
                    *dst = river_mask.get_f32(x, z).max(wet_bank_mask.get_f32(x, z));
                }
                let alluvial_band_mask = MaskField::from_f32(
                    "alluvial_band_mask",
                    resolution,
                    resolution,
                    alluvial_vals,
                )?;
                out.heightfield = hf;
                out.flow_velocity = flow;
                out.insert_mask(river_mask)?;
                out.insert_mask(oxbow_mask)?;
                out.insert_mask(alluvial_band_mask)?;
                out.insert_mask(wet_bank_mask)?;
                Ok(out)
            }
            TerrainNodeKind::VectorReshape(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let v_cfg = map_graph_vector_reshape_config(cfg);
                let mut constraints = vec![[0.0_f32; 4]; len];
                let mut v_mask = vec![0.0_f32; len];
                if let Some(poly) = v_cfg.polygons.first() {
                    for z in 0..resolution {
                        for x in 0..resolution {
                            let wp = out.heightfield.cell_world_pos(x, z);
                            let sd = crate::vector::signed_distance_to_polygon(
                                wp,
                                poly,
                                out.heightfield.cell_size,
                            );
                            let r = poly.falloff_radius.max(1.0);
                            if sd <= r {
                                let t = (1.0 - (sd.max(0.0) / r)).clamp(0.0, 1.0);
                                let pin = if sd <= 0.0 {
                                    1.0
                                } else {
                                    t * t * (3.0 - 2.0 * t) * 0.25
                                };
                                let idx = z as usize * resolution as usize + x as usize;
                                constraints[idx] = [poly.target_value, pin, 1.0, 0.0];
                                v_mask[idx] = t;
                            }
                        }
                    }
                }
                let delta = self.dispatch_vector_jacobi_gpu(
                    resolution,
                    resolution,
                    &constraints,
                    cfg.poisson_iterations,
                )?;
                let delta_hf =
                    HeightField::from_data(resolution, resolution, bounds_min, cell_size, delta)?;
                out.heightfield = self.dispatch_combine_gpu(
                    &out.heightfield,
                    &delta_hf,
                    None,
                    CombineOp::Add,
                    1.0,
                )?;
                out.insert_mask(MaskField::from_f32(
                    "vector_mask",
                    resolution,
                    resolution,
                    v_mask,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::RoadNetwork(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let profile = crate::roads::RoadWidthProfile::from(cfg);
                let spline = crate::roads::RoadSpline::new(cfg.waypoints.clone(), profile);
                let graded =
                    crate::roads::refit_road_elevation(&spline, &out.heightfield, 0.12, 0.01);
                if graded.stations.len() >= 2 {
                    let (graded_hf, mut graded_rf) =
                        self.dispatch_roadside_grade_gpu(&out.heightfield, &graded, cfg)?;
                    let crown_snap_r = cfg.road_half_width_m.max(0.5) * 0.5;
                    for cell in &mut graded_rf.cells {
                        if cell.signed_dist.abs() <= crown_snap_r {
                            cell.zone_blend = 0.0;
                        }
                    }
                    let ecology = crate::roadside::generate_roadside_scatter(
                        &graded_hf,
                        &graded_rf,
                        &[graded],
                        cfg.seed,
                    );
                    out.heightfield = graded_hf;
                    out.roadside = graded_rf;
                    out.scatter_points = ecology.scatter_points;
                }
                Ok(out)
            }
            TerrainNodeKind::Colorize(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                let sun_dir = Vec3::new(0.4, 0.8, 0.3).normalize();
                let masks = crate::colorize::compute_analytical_masks(&out.heightfield, sun_dir);
                let (_albedo_u32, pbr_mat) = self.dispatch_colorize_gpu(
                    &out.heightfield,
                    &masks,
                    Some(&out.roadside),
                    cfg.preset,
                )?;
                let mut mat_ids = Vec::with_capacity(len);
                let mut snow = Vec::with_capacity(len);
                let mut rock = Vec::with_capacity(len);
                let mut veg = Vec::with_capacity(len);
                for (i, pbr) in pbr_mat.iter().enumerate() {
                    let mat = pbr[2].round().clamp(0.0, 255.0) as u8;
                    mat_ids.push(mat);
                    let x = (i as u32) % resolution;
                    let z = (i as u32) / resolution;
                    let elev = out.heightfield.data[i];
                    let slope_deg = masks.slope_deg.get_f32(x, z);
                    let s_alt = ((elev - cfg.snow_altitude_m) / 35.0).clamp(0.0, 1.0)
                        * (1.0 - (slope_deg - 55.0).max(0.0) / 30.0).clamp(0.0, 1.0);
                    snow.push(s_alt.max(if mat == crate::colorize::MAT_SNOW_OR_ASH {
                        1.0
                    } else {
                        0.0
                    }));
                    let r_slope = ((slope_deg - cfg.rock_slope_deg) / 18.0).clamp(0.0, 1.0);
                    rock.push(r_slope.max(if mat == crate::colorize::MAT_ROCK_CLIFF {
                        1.0
                    } else {
                        0.0
                    }));
                    veg.push(if mat == crate::colorize::MAT_VEGETATION {
                        1.0
                    } else {
                        ((1.0 - snow[i])
                            * (1.0 - rock[i])
                            * out.roadside.cells[i].zone_blend.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0)
                            * 0.5
                    });
                }
                out.insert_mask(masks.slope_deg)?;
                out.insert_mask(masks.horizon_ao)?;
                out.insert_mask(masks.scree)?;
                out.insert_mask(masks.moisture)?;
                out.insert_mask(MaskField::from_u8(
                    "material_id",
                    resolution,
                    resolution,
                    mat_ids,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_snow",
                    resolution,
                    resolution,
                    snow,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_rock",
                    resolution,
                    resolution,
                    rock,
                )?)?;
                out.insert_mask(MaskField::from_f32(
                    "biome_vegetation",
                    resolution,
                    resolution,
                    veg,
                )?)?;
                Ok(out)
            }
            TerrainNodeKind::CarveBedrock(_)
            | TerrainNodeKind::CarveWithRoutes(_)
            | TerrainNodeKind::Terrace(_)
            | TerrainNodeKind::Distort(_)
            | TerrainNodeKind::FeatureMask(_)
            | TerrainNodeKind::PaintGround(_) => {
                // These walk the ground in height order, which has no GPU form yet.
                if self.mode == GpuExecutionMode::StrictGpuOnly {
                    return Err(TerrainError::BackendExecution(
                        "Landform nodes require the CPU or hybrid terrain backend".into(),
                    ));
                }
                self.cpu_fallback
                    .eval_node(node, inputs, resolution, bounds_min, world_size_m)
            }
            TerrainNodeKind::Output(cfg) => {
                let mut out = require_primary_input(node, inputs)?.resample_to(resolution)?;
                if cfg.emit_analytical_masks {
                    let (slope_mask, curv_mask) =
                        self.dispatch_analytical_masks_gpu(&out.heightfield)?;
                    out.insert_mask(slope_mask)?;
                    out.insert_mask(curv_mask)?;
                }
                if cfg.emit_scatter {
                    if out.scatter_points.is_empty() {
                        out.scatter_points =
                            generate_deterministic_scatter(&out, cfg.scatter_spacing_m);
                    }
                } else {
                    out.scatter_points.clear();
                }
                Ok(out)
            }
        }
    }
}

fn normalize_vec_01(mut vals: Vec<f32>) -> Vec<f32> {
    let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
    if max_v > 1e-6 {
        let inv = 1.0 / max_v;
        for v in &mut vals {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    } else {
        vals.fill(0.0);
    }
    vals
}

impl TerrainComputeBackend for WgpuComputeBackend {
    fn name(&self) -> &'static str {
        "WgpuCompute"
    }

    fn eval_noise_fbm(
        &self,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        params: &NoiseFbmConfig,
    ) -> Result<HeightField> {
        if self.live.is_some() {
            return self.dispatch_noise_gpu(width, height, bounds_min, cell_size, params);
        }
        if self.mode == GpuExecutionMode::StrictGpuOnly {
            return Err(TerrainError::BackendExecution(
                "StrictGpuOnly mode requires a live wgpu::Device".into(),
            ));
        }
        self.cpu_fallback
            .eval_noise_fbm(width, height, bounds_min, cell_size, params)
    }

    fn eval_node(
        &self,
        node: &TerrainNode,
        inputs: &[&TerrainChunkOutput],
        resolution: u32,
        bounds_min: Vec2,
        world_size_m: f32,
    ) -> Result<TerrainChunkOutput> {
        if matches!(&node.kind, TerrainNodeKind::RoadNetwork(cfg) if cfg.corridor_style.is_some()) {
            if self.mode == GpuExecutionMode::StrictGpuOnly {
                return Err(TerrainError::BackendExecution(
                    "Styled road corridors require the CPU or hybrid terrain backend".into(),
                ));
            }
            return self
                .cpu_fallback
                .eval_node(node, inputs, resolution, bounds_min, world_size_m);
        }
        if self.live.is_some() {
            return self.eval_node_gpu(node, inputs, resolution, bounds_min, world_size_m);
        }
        if self.mode == GpuExecutionMode::StrictGpuOnly {
            return Err(TerrainError::BackendExecution(
                "StrictGpuOnly mode requires a live wgpu::Device".into(),
            ));
        }
        self.cpu_fallback
            .eval_node(node, inputs, resolution, bounds_min, world_size_m)
    }
}

fn require_primary_input<'a>(
    node: &TerrainNode,
    inputs: &'a [&'a TerrainChunkOutput],
) -> Result<&'a TerrainChunkOutput> {
    inputs
        .first()
        .copied()
        .ok_or(TerrainError::MissingRequiredInput {
            node: node.id,
            port: 0,
        })
}

fn map_graph_s_river_config(cfg: &crate::graph::SRiverConfig) -> crate::hydrology::SRiverConfig {
    let guide_spline = if cfg.waypoints.len() < 2 {
        cfg.waypoints.clone()
    } else {
        let p0 = cfg.waypoints[0];
        let p1 = cfg.waypoints[cfg.waypoints.len() - 1];
        let chord = p1 - p0;
        let chord_len = chord.length();
        let dir = if chord_len > 1e-4 {
            chord / chord_len
        } else {
            Vec2::Y
        };
        let perp = Vec2::new(-dir.y, dir.x);
        let max_dev = cfg
            .waypoints
            .iter()
            .map(|&p| (p - p0).dot(perp).abs())
            .fold(0.0_f32, f32::max);

        if cfg.waypoints.len() == 2 || max_dev < 1.0 {
            let total_len: f32 = cfg
                .waypoints
                .windows(2)
                .map(|w| (w[1] - w[0]).length())
                .sum();
            if total_len > 1e-3 && cfg.meander_amplitude_m > 0.0 {
                let wl = cfg.meander_wavelength_m.max(10.0);
                let step = (wl / 12.0).clamp(4.0, 16.0);
                let sampled = crate::hydrology::resample_polyline_uniform(&cfg.waypoints, step);
                let phase =
                    (fold_seed_u64(cfg.seed) as f32 / u32::MAX as f32) * std::f32::consts::TAU;
                let amp = cfg.meander_amplitude_m.min(total_len * 0.22) * 0.45;
                let mut s_acc = 0.0_f32;
                let mut out_pts = Vec::with_capacity(sampled.len());
                for i in 0..sampled.len() {
                    if i > 0 {
                        s_acc += (sampled[i] - sampled[i - 1]).length();
                    }
                    let u = (s_acc / total_len).clamp(0.0, 1.0);
                    let taper = libm::sinf(u * std::f32::consts::PI);
                    let tangent = if i == 0 {
                        sampled[1] - sampled[0]
                    } else if i + 1 == sampled.len() {
                        sampled[i] - sampled[i - 1]
                    } else {
                        sampled[i + 1] - sampled[i - 1]
                    }
                    .normalize_or(dir);
                    let normal = Vec2::new(-tangent.y, tangent.x);
                    let wave = libm::sinf((s_acc / wl) * std::f32::consts::TAU + phase);
                    out_pts.push(sampled[i] + normal * (amp * taper * wave));
                }
                out_pts
            } else {
                cfg.waypoints.clone()
            }
        } else {
            cfg.waypoints.clone()
        }
    };

    let q = (cfg.channel_width_m.max(1.0) / 2.6).powi(2);
    let depth_scale = (cfg.channel_depth_m.max(0.1) / (0.45 * libm::powf(q, 0.4))).clamp(0.2, 8.0);
    let bank_slope = (cfg.channel_depth_m.max(0.1) / cfg.bank_shoulder_m.max(0.5)).clamp(0.1, 2.0);
    let (meander_steps, migration_rate, cutoff_mult) = if cfg.meander_amplitude_m > 0.0 {
        let amp_ratio = cfg.meander_amplitude_m / 28.0;
        let rate = (cfg.flow_speed_mps.max(0.1) / 2.4) * amp_ratio.clamp(0.4, 1.6) * 1.25;
        let steps = (amp_ratio * 48.0).round().clamp(32.0, 96.0) as u32;
        let cutoff = (1.5 + (amp_ratio - 1.0).max(0.0) * 0.5).clamp(1.5, 2.0);
        (steps, rate, cutoff)
    } else {
        (0, 0.0, 1.5)
    };

    crate::hydrology::SRiverConfig {
        guide_spline,
        base_discharge: q,
        meander_steps,
        migration_rate,
        curvature_decay_alpha: (4.0 / cfg.meander_wavelength_m.max(20.0)).clamp(0.01, 0.08),
        cutoff_distance_mult: cutoff_mult,
        channel_depth_scale: depth_scale,
        bank_slope,
    }
}

fn map_graph_vector_reshape_config(
    cfg: &crate::graph::VectorReshapeConfig,
) -> crate::vector::VectorReshapeConfig {
    let polygons = if cfg.control_points.is_empty() {
        Vec::new()
    } else if cfg.control_points.len() >= 3
        && cfg.control_points.first() == cfg.control_points.last()
    {
        vec![crate::vector::VectorMaskPolygon::closed_delta(
            cfg.control_points.clone(),
            cfg.target_delta_m,
            cfg.influence_radius_m.max(1.0),
        )]
    } else {
        vec![crate::vector::VectorMaskPolygon::open_stroke(
            cfg.control_points.clone(),
            cfg.target_delta_m,
            cfg.influence_radius_m.max(1.0),
            crate::vector::VectorBlendMode::AdditiveDelta,
        )]
    };
    crate::vector::VectorReshapeConfig { polygons }
}

fn generate_deterministic_scatter(chunk: &TerrainChunkOutput, spacing_m: f32) -> Vec<ScatterPoint> {
    let hf = &chunk.heightfield;
    let step = ((spacing_m.max(hf.cell_size) / hf.cell_size).round() as u32).max(2);
    // Both CPU and GPU output use this same ecological draw. Keep unpainted
    // graphs on their original scatter contract.
    let ecology = chunk.masks.get("ground_trees").zip(chunk.masks.get("ground_grass"))
        .zip(chunk.masks.get("ground_debris"));
    let mut points = Vec::new();
    let w = hf.width;
    let h = hf.height;
    for z in (step / 2..h).step_by(step as usize) {
        for x in (step / 2..w).step_by(step as usize) {
            let idx = z as usize * w as usize + x as usize;
            let rc = chunk.roadside.cells[idx];
            if rc.zone_blend < 0.45 {
                continue;
            }
            let slope = hf.slope_degrees_at_cell(x, z);
            if slope > 42.0 {
                continue;
            }
            let hash = hash2_u32(x as i32, z as i32, 0x5CA7_7E12);
            let jitter_x = (((hash & 0xFF) as f32) / 255.0 - 0.5) * hf.cell_size * 0.8;
            let jitter_z = ((((hash >> 8) & 0xFF) as f32) / 255.0 - 0.5) * hf.cell_size * 0.8;
            let wp = hf.cell_world_pos(x, z) + Vec2::new(jitter_x, jitter_z);
            let y = hf.sample_bilinear(wp);
            let normal = hf.normal_at(wp);
            let scale = 0.75 + (((hash >> 16) & 0xFF) as f32 / 255.0) * 0.65;
            let yaw_rad = (((hash >> 24) & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;
            let (kind_id, density_weight) = if let Some(((trees, grass), debris)) = ecology {
                if ["road_footprint","path_trodden"].iter().any(|name| chunk.masks.get(*name)
                    .is_some_and(|m| m.get_f32(x,z)>0.05)) {continue;}
                let t = trees.get_f32(x,z);
                let g = grass.get_f32(x,z);
                let d = debris.get_f32(x,z);
                let sum = t+g+d;
                let weight = rc.zone_blend*sum.min(1.0);
                let pick = hash2_u32(x as i32,z as i32,0x827a_86ed) as f32 / 4294967296.0;
                if pick >= weight { continue; }
                let role = hash2_u32(x as i32,z as i32,0x2a40_df66) as f32 / 4294967296.0 * sum;
                let id = if role<t {0} else if role<t+g {1} else {2};
                (id,weight)
            } else {(hash%4,rc.zone_blend)};
            points.push(ScatterPoint {
                position: Vec3::new(wp.x, y, wp.y),
                normal,
                scale,
                yaw_rad,
                kind_id,
                density_weight,
            });
        }
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{
        HydraulicErosionConfig, NoiseFbmConfig, OutputConfig, ResolutionTier, RoadNetworkConfig,
        TerrainGraph, TerrainNodeKind, ThermalErosionConfig,
    };

    #[test]
    fn naga_validates_all_builtin_terrain_wgsl_shaders() {
        let backend = WgpuComputeBackend::new_offline(256).unwrap();
        let validated = backend.validated_shaders();
        assert_eq!(validated.len(), TerrainPipelineKind::ALL.len());
        for &kind in TerrainPipelineKind::ALL {
            let (label, _, expected_entry) = kind.spec();
            let summary = &validated[&kind];
            assert_eq!(summary.label, label);
            assert!(
                summary.entry_points.iter().any(|e| e == expected_entry),
                "missing entry `{expected_entry}` in `{label}`"
            );
        }
        assert!(!backend.has_live_device());
        let headless = WgpuComputeBackend::new_headless(128).unwrap();
        assert!(!headless.has_live_device());
    }

    #[test]
    fn gpu_compute_pool_ping_pong_and_vram_accounting() {
        let mut pool = GpuComputePool::new(512).unwrap();
        pool.allocate_height_pair("height", 512, 512).unwrap();
        pool.allocate_roadside_pair("roadside", 512, 512).unwrap();
        pool.allocate_storage_pair("erosion", 4, 512 * 512).unwrap();

        assert_eq!(
            pool.texture_pair("height").unwrap().read().label,
            "height_ping"
        );
        assert_eq!(
            pool.texture_pair("height").unwrap().write().label,
            "height_pong"
        );
        pool.swap_textures("height").unwrap();
        assert_eq!(
            pool.texture_pair("height").unwrap().read().label,
            "height_pong"
        );
        assert_eq!(pool.texture_pair("height").unwrap().swap_count(), 1);

        // 512*512 * (4*2 height + 8*2 roadside + 4*2 storage) = 262144 * 32 = 8,388,608 bytes
        assert_eq!(pool.total_estimated_vram_bytes(), 512 * 512 * 32);

        pool.resize_all(1024).unwrap();
        assert_eq!(pool.texture_pair("roadside").unwrap().read().width, 1024);
        assert_eq!(pool.texture_pair("roadside").unwrap().read().height, 1024);
    }

    #[test]
    fn deterministic_multithread_dag_parity_vs_single_thread() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let thermal = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 4,
            ..Default::default()
        }));
        let hydro = graph.add_node(TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
            iterations: 4,
            ..Default::default()
        }));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig::default()));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(noise, thermal, 0).unwrap();
        graph.connect(thermal, hydro, 0).unwrap();
        graph.connect(hydro, road, 0).unwrap();
        graph.connect(road, out, 0).unwrap();

        let single_backend = CpuParallelBackend::new(1);
        let multi_backend = CpuParallelBackend::new(4);

        let mut cache_single = crate::graph::GraphCache::new();
        let mut cache_multi = crate::graph::GraphCache::new();

        let rep_s = graph.evaluate(&mut cache_single, &single_backend).unwrap();
        let rep_m = graph.evaluate(&mut cache_multi, &multi_backend).unwrap();

        assert_eq!(rep_s.target_hash, rep_m.target_hash);
        assert_eq!(
            rep_s.output.heightfield.data.len(),
            rep_m.output.heightfield.data.len()
        );
        for (i, (a, b)) in rep_s
            .output
            .heightfield
            .data
            .iter()
            .zip(rep_m.output.heightfield.data.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "height mismatch at cell {i}: {a} vs {b}"
            );
        }
        assert_eq!(rep_s.output.roadside, rep_m.output.roadside);
        assert_eq!(rep_s.output.masks, rep_m.output.masks);
        assert_eq!(rep_s.output.scatter_points, rep_m.output.scatter_points);
    }

    #[test]
    fn all_fifteen_node_kinds_evaluate_and_emit_expected_layers() {
        use crate::graph::{
            AeolianDunesConfig, Cliff27DConfig, ColorizeConfig, CombineConfig, CombineOp,
            GlaciationConfig, GraphCache, LivingWeatheringConfig, MountainConfig, SRiverConfig,
            StochasticTransportConfig, VectorReshapeConfig,
        };

        let mut graph = TerrainGraph::new(Vec2::ZERO, 256.0, ResolutionTier::Res256);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let mountain = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
            center: Vec2::splat(128.0),
            radius_m: 100.0,
            ..Default::default()
        }));
        let combine = graph.add_node(TerrainNodeKind::Combine(CombineConfig {
            op: CombineOp::Add,
            weight: 1.0,
        }));
        let thermal = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 2,
            ..Default::default()
        }));
        let hydro = graph.add_node(TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
            iterations: 2,
            ..Default::default()
        }));
        let stoch = graph.add_node(TerrainNodeKind::StochasticTransport(
            StochasticTransportConfig {
                iterations: 2,
                ..Default::default()
            },
        ));
        let river = graph.add_node(TerrainNodeKind::SRiver(SRiverConfig {
            waypoints: vec![Vec2::new(64.0, 16.0), Vec2::new(64.0, 240.0)],
            ..Default::default()
        }));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![Vec2::new(16.0, 128.0), Vec2::new(240.0, 128.0)],
            ..Default::default()
        }));
        let weather = graph.add_node(TerrainNodeKind::LivingWeathering(LivingWeatheringConfig {
            iterations: 2,
            ..Default::default()
        }));
        let dunes = graph.add_node(TerrainNodeKind::AeolianDunes(AeolianDunesConfig {
            iterations: 2,
            ..Default::default()
        }));
        let glacier = graph.add_node(TerrainNodeKind::Glaciation(GlaciationConfig {
            iterations: 2,
            ..Default::default()
        }));
        let vector = graph.add_node(TerrainNodeKind::VectorReshape(VectorReshapeConfig {
            control_points: vec![Vec2::new(180.0, 180.0)],
            poisson_iterations: 3,
            ..Default::default()
        }));
        let cliff = graph.add_node(TerrainNodeKind::Cliff27D(Cliff27DConfig::default()));
        let color = graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig::default()));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(noise, combine, 0).unwrap();
        graph.connect(mountain, combine, 1).unwrap();
        graph.connect(combine, thermal, 0).unwrap();
        graph.connect(thermal, hydro, 0).unwrap();
        graph.connect(hydro, stoch, 0).unwrap();
        graph.connect(stoch, river, 0).unwrap();
        graph.connect(river, road, 0).unwrap();
        graph.connect(road, weather, 0).unwrap();
        graph.connect(weather, dunes, 0).unwrap();
        graph.connect(dunes, glacier, 0).unwrap();
        graph.connect(glacier, vector, 0).unwrap();
        graph.connect(vector, cliff, 0).unwrap();
        graph.connect(cliff, color, 0).unwrap();
        graph.connect(color, out, 0).unwrap();

        let backend = WgpuComputeBackend::new_offline(256).unwrap();
        let mut cache = GraphCache::new();
        let rep = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(rep.misses, 15);
        assert_eq!(rep.output.heightfield.width, 256);

        for mask_name in [
            "mountain_ridge_mask",
            "mountain_drainage_area",
            "mountain_cirque_mask",
            "scree_mask",
            "flow_mask",
            "sediment_mask",
            "erosion_mask",
            "fan_mask",
            "river_mask",
            "oxbow_mask",
            "alluvial_band_mask",
            "wet_bank_mask",
            "runoff_mask",
            "talus_mask",
            "sand_depth",
            "wind_shadow_mask",
            "dune_crest_mask",
            "snow_mask",
            "glacier_mask",
            "moraine_scree_mask",
            "vector_mask",
            "cliff_mask",
            "cliff_27d_mask",
            "strata_hardness_mask",
            "slope_deg",
            "horizon_ao",
            "scree",
            "moisture",
            "material_id",
            "biome_snow",
            "biome_rock",
            "biome_vegetation",
            "slope_radians",
            "curvature_laplacian",
        ] {
            assert!(
                rep.output.masks.contains_key(mask_name),
                "missing expected mask `{mask_name}`"
            );
        }
        assert!(matches!(
            rep.output.masks["material_id"].data,
            MaskData::U8(_)
        ));

        // Verify roadside ecology scatter points (non-empty, >= 0.45 density, no TravelledWay trespass)
        assert!(!rep.output.scatter_points.is_empty());
        assert!(
            rep.output
                .scatter_points
                .iter()
                .all(|pt| pt.density_weight >= 0.45)
        );
        assert!(
            rep.output
                .scatter_points
                .iter()
                .any(|pt| pt.kind_id >= crate::roadside::KIND_CRACK_WEED),
            "expected real roadside ecology scatter kind_ids"
        );

        // Verify StrictGpuOnly rejects offline execution cleanly, and broken WGSL is rejected
        let mut strict = WgpuComputeBackend::new_offline(256).unwrap();
        strict.mode = GpuExecutionMode::StrictGpuOnly;
        assert!(matches!(
            strict.eval_noise_fbm(64, 64, Vec2::ZERO, 1.0, &NoiseFbmConfig::default()),
            Err(TerrainError::BackendExecution(_))
        ));
        assert!(matches!(
            validate_wgsl_naga("broken", "@compute fn bad() { let x: u32 = 1.0; }"),
            Err(TerrainError::WgslValidation { .. })
        ));
    }

    fn mask_max_f32(m: &MaskField) -> f32 {
        match &m.data {
            MaskData::F32(v) => v.iter().copied().fold(0.0_f32, f32::max),
            MaskData::U8(v) => v
                .iter()
                .copied()
                .map(|b| f32::from(b) / 255.0)
                .fold(0.0_f32, f32::max),
        }
    }

    #[test]
    fn wave2_to_4_nodes_emit_real_oxbow_cliff_scatter_vector_and_material_outputs() {
        use crate::graph::{
            Cliff27DConfig, ColorizeConfig, ColorizePreset, GraphCache, SRiverConfig,
            VectorReshapeConfig,
        };

        let backend = CpuParallelBackend::new(2);

        // 1. SRiver neck cutoff -> real non-zero oxbow_mask, wet_bank_mask, river_mask, flow_velocity
        let mut river_graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);
        let base_flat = river_graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: crate::noise::NoiseConfig {
                amplitude: 0.0,
                ..Default::default()
            },
            base_height_m: 40.0,
        }));
        let s_loop_river = river_graph.add_node(TerrainNodeKind::SRiver(SRiverConfig {
            waypoints: vec![
                Vec2::new(32.0, 256.0),
                Vec2::new(160.0, 256.0),
                Vec2::new(220.0, 256.0),
                Vec2::new(205.0, 345.0),
                Vec2::new(256.0, 385.0),
                Vec2::new(307.0, 345.0),
                Vec2::new(292.0, 256.0),
                Vec2::new(352.0, 256.0),
                Vec2::new(480.0, 256.0),
            ],
            channel_width_m: 14.0,
            channel_depth_m: 3.0,
            meander_amplitude_m: 45.0,
            meander_wavelength_m: 160.0,
            bank_shoulder_m: 12.0,
            flow_speed_mps: 3.6,
            seed: 909,
        }));
        let river_out = river_graph.add_node(TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: false,
            emit_scatter: false,
            scatter_spacing_m: 16.0,
        }));
        river_graph.connect(base_flat, s_loop_river, 0).unwrap();
        river_graph.connect(s_loop_river, river_out, 0).unwrap();

        let mut cache = GraphCache::new();
        let rep_river = river_graph.evaluate(&mut cache, &backend).unwrap();
        let max_oxbow = mask_max_f32(&rep_river.output.masks["oxbow_mask"]);
        let max_wet = mask_max_f32(&rep_river.output.masks["wet_bank_mask"]);
        let max_river = mask_max_f32(&rep_river.output.masks["river_mask"]);
        assert!(
            max_oxbow > 0.5,
            "expected non-zero oxbow_mask, got {max_oxbow}"
        );
        assert!(
            max_wet > 0.9,
            "expected saturated wet_bank_mask, got {max_wet}"
        );
        assert!(
            max_river > 0.9,
            "expected active river_mask, got {max_river}"
        );
        assert!(
            rep_river
                .output
                .flow_velocity
                .iter()
                .any(|v| v.length() > 0.5)
        );

        // 2. Steep Mountain -> Cliff27D -> VectorReshape -> RoadNetwork -> Colorize -> Output
        let mut terrain_graph = TerrainGraph::new(Vec2::ZERO, 256.0, ResolutionTier::Res256);
        let mountain =
            terrain_graph.add_node(TerrainNodeKind::Mountain(crate::graph::MountainConfig {
                center: Vec2::splat(128.0),
                radius_m: 96.0,
                peak_height_m: 360.0,
                ridge_sharpness: 2.2,
                ..Default::default()
            }));
        let cliff = terrain_graph.add_node(TerrainNodeKind::Cliff27D(Cliff27DConfig {
            fracture_slope_deg: 55.0,
            overhang_depth_m: 3.5,
            ..Default::default()
        }));
        let vector = terrain_graph.add_node(TerrainNodeKind::VectorReshape(VectorReshapeConfig {
            control_points: vec![Vec2::new(64.0, 64.0)],
            target_delta_m: 18.0,
            influence_radius_m: 32.0,
            poisson_iterations: 8,
        }));
        let road = terrain_graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![Vec2::new(16.0, 200.0), Vec2::new(240.0, 200.0)],
            road_half_width_m: 4.5,
            ..Default::default()
        }));
        let color = terrain_graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig {
            preset: ColorizePreset::RealisticAlpine,
            ..Default::default()
        }));
        let out = terrain_graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        terrain_graph.connect(mountain, cliff, 0).unwrap();
        terrain_graph.connect(cliff, vector, 0).unwrap();
        terrain_graph.connect(vector, road, 0).unwrap();
        terrain_graph.connect(road, color, 0).unwrap();
        terrain_graph.connect(color, out, 0).unwrap();

        let mut cache2 = GraphCache::new();
        let rep = terrain_graph.evaluate(&mut cache2, &backend).unwrap();

        let max_cliff = mask_max_f32(&rep.output.masks["cliff_mask"]);
        assert!(
            max_cliff > 0.25,
            "expected steep cliff_mask > 0.25, got {max_cliff}"
        );

        let strata_mask = &rep.output.masks["strata_hardness_mask"];
        let mut min_s = f32::INFINITY;
        let mut max_s = f32::NEG_INFINITY;
        for z in 0..256 {
            for x in 0..256 {
                let s = strata_mask.get_f32(x, z);
                min_s = min_s.min(s);
                max_s = max_s.max(s);
            }
        }
        assert!(min_s >= 0.09 && max_s <= 1.01 && max_s > min_s + 0.15);

        let max_vec = mask_max_f32(&rep.output.masks["vector_mask"]);
        assert!(
            max_vec > 0.8,
            "expected vector_mask > 0.8 near control point, got {max_vec}"
        );

        // Verify roadside scatter excludes Zone 0 along road span x in [16..=240] and emits real roadside kind_ids
        assert!(!rep.output.scatter_points.is_empty());
        assert!(rep.output.scatter_points.iter().all(|pt| {
            !(16.0..=240.0).contains(&pt.position.x) || (pt.position.z - 200.0).abs() > 4.5
        }));
        assert!(
            rep.output
                .scatter_points
                .iter()
                .any(|pt| crate::roadside::RoadsideScatterKind::from_kind_id(pt.kind_id).is_some())
        );

        // Verify Colorize analytical masks & u8 material_id (including asphalt along roadway)
        let mat_mask = &rep.output.masks["material_id"];
        assert!(matches!(mat_mask.data, MaskData::U8(_)));
        let mut has_road_mat = false;
        if let MaskData::U8(ids) = &mat_mask.data {
            assert!(
                ids.iter()
                    .all(|&id| id <= crate::colorize::MAT_ROAD_SHOULDER)
            );
            has_road_mat = ids.contains(&crate::colorize::MAT_ROAD_ASPHALT);
        }
        assert!(
            has_road_mat,
            "expected MAT_ROAD_ASPHALT along road corridor"
        );
        assert!(mask_max_f32(&rep.output.masks["horizon_ao"]) <= 1.0);
        assert!(mask_max_f32(&rep.output.masks["moisture"]) > 0.1);
    }

    #[test]
    fn live_wgpu_all_operators_execute_on_gpu_with_cpu_parity() {
        let Some((device, queue)) = try_create_default_wgpu_device() else {
            return;
        };
        let gpu = WgpuComputeBackend::from_device(device, queue, 64).unwrap();
        assert!(gpu.has_live_device());
        for &kind in TerrainPipelineKind::ALL {
            assert!(
                gpu.pipeline(kind).is_some(),
                "missing compiled pipeline {kind:?}"
            );
            assert!(
                gpu.bind_group_layout(kind).is_some(),
                "missing BGL {kind:?}"
            );
        }

        let cpu = CpuParallelBackend::new(1);
        let res = 64_u32;
        let world_size_m = 128.0_f32;
        let cell_size = HeightField::cell_size_for_world_extent(res, world_size_m).unwrap();
        let mut graph = TerrainGraph::new(Vec2::ZERO, world_size_m, ResolutionTier::Res256);

        // 1. NoiseFbm (Fbm, Ridged, DomainWarp + base_height_m) parity
        for mode in [
            crate::noise::NoiseMode::Fbm,
            crate::noise::NoiseMode::Ridged,
            crate::noise::NoiseMode::DomainWarp,
        ] {
            let cfg = NoiseFbmConfig {
                noise: crate::noise::NoiseConfig {
                    seed: 777,
                    basis: crate::noise::NoiseBasis::Simplex,
                    mode,
                    frequency: 0.02,
                    octaves: 4,
                    amplitude: 40.0,
                    ..Default::default()
                },
                base_height_m: 12.5,
            };
            let prev_dispatches = gpu.gpu_dispatch_count();
            let hf_gpu = gpu
                .eval_noise_fbm(res, res, Vec2::ZERO, cell_size, &cfg)
                .unwrap();
            assert!(gpu.gpu_dispatch_count() > prev_dispatches);
            let hf_cpu = cpu
                .eval_noise_fbm(res, res, Vec2::ZERO, cell_size, &cfg)
                .unwrap();
            let max_err = hf_gpu
                .data
                .iter()
                .zip(hf_cpu.data.iter())
                .map(|(g, c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-3,
                "Noise mode {mode:?} GPU/CPU max_err = {max_err}"
            );
        }

        // 2. CombineFields (Add + Lerp with mask) parity via eval_node
        let n_a = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let n_b = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: crate::noise::NoiseConfig {
                seed: 999,
                mode: crate::noise::NoiseMode::Ridged,
                ..Default::default()
            },
            base_height_m: 5.0,
        }));
        let n_mask = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: crate::noise::NoiseConfig {
                seed: 111,
                amplitude: 0.4,
                ..Default::default()
            },
            base_height_m: 0.5,
        }));
        let comb_node = graph.add_node(TerrainNodeKind::Combine(crate::graph::CombineConfig {
            op: CombineOp::Lerp,
            weight: 0.75,
        }));
        let a_cpu = cpu
            .eval_node(
                graph.get_node(n_a).unwrap(),
                &[],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let b_cpu = cpu
            .eval_node(
                graph.get_node(n_b).unwrap(),
                &[],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let m_cpu = cpu
            .eval_node(
                graph.get_node(n_mask).unwrap(),
                &[],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();

        let comb_cpu = cpu
            .eval_node(
                graph.get_node(comb_node).unwrap(),
                &[&a_cpu, &b_cpu, &m_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let d0 = gpu.gpu_dispatch_count();
        let comb_gpu = gpu
            .eval_node(
                graph.get_node(comb_node).unwrap(),
                &[&a_cpu, &b_cpu, &m_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        assert!(gpu.gpu_dispatch_count() > d0);
        let comb_err = comb_gpu
            .heightfield
            .data
            .iter()
            .zip(comb_cpu.heightfield.data.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        assert!(comb_err < 1e-4, "Combine GPU/CPU max_err = {comb_err}");

        // 3. ThermalErosion exact ping-pong GPU vs CPU parity
        let th_node = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 6,
            talus_angle_deg: 28.0,
            transfer_rate: 0.45,
        }));
        let th_cpu = cpu
            .eval_node(
                graph.get_node(th_node).unwrap(),
                &[&comb_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let d1 = gpu.gpu_dispatch_count();
        let th_gpu = gpu
            .eval_node(
                graph.get_node(th_node).unwrap(),
                &[&comb_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        assert!(gpu.gpu_dispatch_count() > d1);
        let th_err = th_gpu
            .heightfield
            .data
            .iter()
            .zip(th_cpu.heightfield.data.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        assert!(th_err < 1e-3, "ThermalErosion GPU/CPU max_err = {th_err}");

        // 4. AnalyticalMasks (Output node) GPU vs CPU parity
        let out_node = graph.add_node(TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: true,
            emit_scatter: false,
            scatter_spacing_m: 16.0,
        }));
        let out_cpu = cpu
            .eval_node(
                graph.get_node(out_node).unwrap(),
                &[&th_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let d2 = gpu.gpu_dispatch_count();
        let out_gpu = gpu
            .eval_node(
                graph.get_node(out_node).unwrap(),
                &[&th_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        assert!(gpu.gpu_dispatch_count() > d2);
        for mask_name in ["slope_radians", "curvature_laplacian"] {
            let mut max_m_err = 0.0_f32;
            for z in 0..res {
                for x in 0..res {
                    let g = out_gpu.masks[mask_name].get_f32(x, z);
                    let c = out_cpu.masks[mask_name].get_f32(x, z);
                    max_m_err = max_m_err.max((g - c).abs());
                }
            }
            assert!(
                max_m_err < 1e-4,
                "Analytical mask `{mask_name}` GPU/CPU max_err = {max_m_err}"
            );
        }

        // 5. Cliff27D GPU vs CPU parity
        let cliff_node = graph.add_node(TerrainNodeKind::Cliff27D(crate::graph::Cliff27DConfig {
            fracture_slope_deg: 25.0,
            overhang_depth_m: 2.5,
            ..Default::default()
        }));
        let cliff_cpu = cpu
            .eval_node(
                graph.get_node(cliff_node).unwrap(),
                &[&th_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let cliff_gpu = gpu
            .eval_node(
                graph.get_node(cliff_node).unwrap(),
                &[&th_cpu],
                res,
                Vec2::ZERO,
                world_size_m,
            )
            .unwrap();
        let cliff_err = cliff_gpu
            .heightfield
            .data
            .iter()
            .zip(cliff_cpu.heightfield.data.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        assert!(cliff_err < 1e-3, "Cliff27D GPU/CPU max_err = {cliff_err}");

        // 6. Terrace & NormalizeWarp GPU vs CPU parity
        let (ter_gpu, ter_m_gpu) = gpu
            .dispatch_terrace_gpu(&th_cpu.heightfield, 6, true, 0.7, 0.85)
            .unwrap();
        let (ter_cpu, ter_m_cpu) =
            apply_terrace_cpu(&th_cpu.heightfield, 6, true, 0.7, 0.85).unwrap();
        let ter_err = ter_gpu
            .data
            .iter()
            .zip(ter_cpu.data.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        assert!(ter_err < 1e-4, "Terrace GPU/CPU max_err = {ter_err}");
        assert!((ter_m_gpu.get_f32(10, 10) - ter_m_cpu.get_f32(10, 10)).abs() < 1e-4);

        let warp_gpu = gpu
            .dispatch_normalize_warp_gpu(&th_cpu.heightfield, 2, 1.0, 0.0, 6.0, 0.04, 42)
            .unwrap();
        let warp_cpu = apply_domain_warp_field_cpu(&th_cpu.heightfield, 6.0, 0.04, 42).unwrap();
        let warp_err = warp_gpu
            .data
            .iter()
            .zip(warp_cpu.data.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        assert!(warp_err < 1e-3, "DomainWarp GPU/CPU max_err = {warp_err}");

        // 7. HydraulicErosion, AeolianDunes, Glaciation, SRiver, VectorReshape, Colorize, RoadNetwork on GPU
        for kind in [
            TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
                iterations: 4,
                ..Default::default()
            }),
            TerrainNodeKind::AeolianDunes(crate::graph::AeolianDunesConfig {
                iterations: 3,
                ..Default::default()
            }),
            TerrainNodeKind::Glaciation(crate::graph::GlaciationConfig {
                iterations: 2,
                snowline_m: 10.0,
                ..Default::default()
            }),
            TerrainNodeKind::SRiver(crate::graph::SRiverConfig {
                waypoints: vec![Vec2::new(16.0, 64.0), Vec2::new(112.0, 64.0)],
                ..Default::default()
            }),
            TerrainNodeKind::VectorReshape(crate::graph::VectorReshapeConfig {
                control_points: vec![Vec2::new(64.0, 64.0)],
                poisson_iterations: 4,
                ..Default::default()
            }),
            TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
                waypoints: vec![Vec2::new(16.0, 32.0), Vec2::new(112.0, 32.0)],
                ..Default::default()
            }),
            TerrainNodeKind::Colorize(crate::graph::ColorizeConfig::default()),
        ] {
            let n = graph.add_node(kind);
            let before = gpu.gpu_dispatch_count();
            let res_out = gpu
                .eval_node(
                    graph.get_node(n).unwrap(),
                    &[&th_cpu],
                    res,
                    Vec2::ZERO,
                    world_size_m,
                )
                .unwrap();
            assert!(
                gpu.gpu_dispatch_count() > before,
                "node {:?} did not dispatch on GPU",
                graph.get_node(n).unwrap().kind
            );
            assert!(res_out.heightfield.data.iter().all(|v| v.is_finite()));
        }
    }
}
