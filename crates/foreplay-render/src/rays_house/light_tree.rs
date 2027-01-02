// SPDX-License-Identifier: MPL-2.0
//! GPU Binary-Heap `LightTree` + `0.125` Defensive Mixture (`foreplay-render::rays_house::light_tree`).
//!
//! Implements:
//! - Exact `LightPower` calculation (luminance * area for emissive triangles, sphere/spot power).
//! - Spatial 30-bit Morton-ordered slot clustering.
//! - Complete 1-based binary heap `LightTree` built on GPU via `Leaves` + `Levels` WGSL
//!   compute shaders (plus bit-consistent CPU parity builder).
//! - Hesterberg (1995) / `rayengine` `LightTree.h` defensive mixture (`LIGHT_TREE_POWER_SHARE = 0.125`)
//!   combining global power-weighted CDF (`12.5%`) with spatial-importance tree traversal (`87.5%`).
//! - Power-weighted CDF baseline and A/B Monte Carlo variance benchmarking.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;

use super::RaysHouseLight;

/// Defensive mixture weight allocated to the global power-weighted CDF (`12.5%`),
/// matching `rayengine`'s `LightTree.h` + Hesterberg (1995) defensive importance sampling.
pub const LIGHT_TREE_POWER_SHARE: f32 = 0.125;

/// Storage buffers bound by [`WGSL_LIGHT_TREE_LEAVES_COMPUTE`] (`lights`, `morton_to_orig`,
/// `morton_codes`, `nodes`). Strictly within WebGPU core `Limits::default()` (`<= 8`).
pub const LIGHT_TREE_LEAVES_STORAGE_BUFFERS: u32 = 4;
/// Storage buffers bound by [`WGSL_LIGHT_TREE_LEVELS_COMPUTE`] (`nodes`).
pub const LIGHT_TREE_LEVELS_STORAGE_BUFFERS: u32 = 1;
/// Maximum storage buffers bound by any `light_tree` compute shader stage.
pub const LIGHT_TREE_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 4;

const _: () = assert!(LIGHT_TREE_LEAVES_STORAGE_BUFFERS <= 8);
const _: () = assert!(LIGHT_TREE_LEVELS_STORAGE_BUFFERS <= 8);
const _: () = assert!(LIGHT_TREE_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

#[inline]
fn finite_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

#[inline]
fn finite_power_cap(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 3.4e38)
    } else if v.is_sign_positive() && v.is_infinite() {
        3.4e38
    } else {
        0.0
    }
}

/// Compute scalar radiant power of a [`RaysHouseLight`].
///
/// - `kind == 0` (point): `4 * PI * luminance` or stored `color_power[3]` if positive.
/// - `kind == 1` (directional): `luminance` or stored `color_power[3]`.
/// - `kind == 2` (spot): `2 * PI * (1 - cos_half_angle) * luminance` (uses `pos_radius[3]` as `cos_half_angle` if in `(0, 1)`).
/// - `kind == 3` (emissive triangle): `PI * luminance * area` when `tri_verts` is provided, else `color_power[3]`.
///
/// Non-finite (`NaN`/`Inf`) or negative intensities are sanitized to `0.0`.
#[inline]
#[must_use]
pub fn compute_light_power(light: &RaysHouseLight, tri_verts: Option<[Vec3; 3]>) -> f32 {
    let r = finite_non_neg(light.color_power[0]);
    let g = finite_non_neg(light.color_power[1]);
    let b = finite_non_neg(light.color_power[2]);
    let luma = finite_non_neg(0.2126 * r + 0.7152 * g + 0.0722 * b);
    let kind = if light.dir_kind[3].is_finite() && light.dir_kind[3] >= 0.0 {
        light.dir_kind[3].round() as u32
    } else {
        0
    };
    if kind == 3
        && let Some([p0, p1, p2]) = tri_verts
    {
        if p0.is_finite() && p1.is_finite() && p2.is_finite() {
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            return finite_non_neg(PI * luma * area);
        }
        return 0.0;
    }
    let stored = light.color_power[3];
    if !stored.is_finite() || stored < 0.0 {
        return 0.0;
    }
    if stored > 0.0 {
        return stored;
    }
    match kind {
        0 => finite_non_neg(4.0 * PI * luma),
        1 => luma,
        2 => {
            let cos_half = if light.pos_radius[3].is_finite() {
                light.pos_radius[3].clamp(0.0, 0.999)
            } else {
                0.0
            };
            finite_non_neg(2.0 * PI * (1.0 - cos_half) * luma)
        }
        _ => {
            let radius = if light.pos_radius[3].is_finite() {
                light.pos_radius[3].max(1e-3)
            } else {
                1e-3
            };
            finite_non_neg(PI * luma * radius)
        }
    }
}

/// Expand 10-bit integer into 30-bit Morton bit-spread (`x -> x00x00x...`).
#[inline]
#[must_use]
pub const fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Compute 30-bit spatial Morton code for `pos` normalized inside `[bounds_min, bounds_max]`.
#[inline]
#[must_use]
pub fn encode_morton_3d(pos: Vec3, bounds_min: Vec3, bounds_max: Vec3) -> u32 {
    if !pos.is_finite() || !bounds_min.is_finite() || !bounds_max.is_finite() {
        return 0;
    }
    let extent = (bounds_max - bounds_min).max(Vec3::splat(1e-4));
    let norm = ((pos - bounds_min) / extent).clamp(Vec3::ZERO, Vec3::splat(1.0));
    if !norm.is_finite() {
        return 0;
    }
    let ix = (norm.x * 1023.0).round() as u32;
    let iy = (norm.y * 1023.0).round() as u32;
    let iz = (norm.z * 1023.0).round() as u32;
    expand_bits_10(ix) | (expand_bits_10(iy) << 1) | (expand_bits_10(iz) << 2)
}

/// `64`-byte GPU-aligned binary-heap `LightTree` node (`#[repr(C)]`, `Pod + Zeroable`).
///
/// Stored in 1-based complete binary heap indexing (`root = 1`, `left = 2*i`, `right = 2*i+1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightTreeNode {
    /// `xyz` = AABB minimum, `w` = total radiant power in subtree.
    pub bounds_min_power: [f32; 4],
    /// `xyz` = AABB maximum, `w` = `cos(theta_o)` emitter axis spread cosine (`-1.0` for omni).
    pub bounds_max_theta_o: [f32; 4],
    /// `xyz` = normalized average emission axis, `w` = `cos(theta_e)` emission cone cutoff.
    pub cone_axis_theta_e: [f32; 4],
    /// `x` = original light slot (`u32::MAX` for internal/empty nodes), `y` = Morton code,
    /// `z` = active leaf count in subtree, `w` = heap node index.
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<LightTreeNode>() == 64);

impl Default for LightTreeNode {
    fn default() -> Self {
        Self {
            bounds_min_power: [1e30, 1e30, 1e30, 0.0],
            bounds_max_theta_o: [-1e30, -1e30, -1e30, -1.0],
            cone_axis_theta_e: [0.0, 1.0, 0.0, -1.0],
            meta: [u32::MAX, 0, 0, 0],
        }
    }
}

/// Sample returned by [`LightTree::sample_light_defensive`] or [`LightTree::sample_power_cdf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTreeSample {
    /// Original light index in the input `lights` slice.
    pub light_slot: u32,
    /// Combined mixture (or baseline CDF) sampling probability `p(light_slot)`.
    pub pdf: f32,
    /// Spatial tree component probability `p_tree(light_slot)`.
    pub tree_pdf: f32,
    /// Power-CDF component probability `p_power(light_slot)`.
    pub power_pdf: f32,
}

/// Result of A/B Monte Carlo variance benchmark comparing `LightTree (0.125)` vs `PowerCdfBaseline`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTreeVarianceReport {
    pub light_count: usize,
    pub shading_points: usize,
    pub samples_per_point: u32,
    pub tree_mean_variance: f64,
    pub cdf_mean_variance: f64,
    pub tree_mse_vs_exact: f64,
    pub cdf_mse_vs_exact: f64,
    pub variance_reduction_factor: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct LightTreeBuildUniforms {
    /// `x` = active light count, `y` = padded leaf capacity (power of 2),
    /// `z` = current level start index (for `Levels` pass), `w` = current level count.
    params: [u32; 4],
}

/// WGSL compute shader initializing the padded binary-heap `Leaves` in Morton-sorted order.
/// Uses `4` storage buffers (`<= 8` WebGPU `Limits::default()`) and sanitizes non-finite/negative
/// light attributes so `non_finite == 0` is guaranteed for all output nodes.
pub const WGSL_LIGHT_TREE_LEAVES_COMPUTE: &str = r#"
struct BuildUniforms {
    params: vec4<u32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct LightTreeNode {
    bounds_min_power: vec4<f32>,
    bounds_max_theta_o: vec4<f32>,
    cone_axis_theta_e: vec4<f32>,
    node_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: BuildUniforms;
@group(0) @binding(1) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(2) var<storage, read> morton_to_orig: array<u32>;
@group(0) @binding(3) var<storage, read> morton_codes: array<u32>;
@group(0) @binding(4) var<storage, read_write> nodes: array<LightTreeNode>;

const LT_PI: f32 = 3.14159265359;

fn lt_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}

fn lt_is_finite3(v: vec3<f32>) -> bool {
    return lt_is_finite(v.x) && lt_is_finite(v.y) && lt_is_finite(v.z);
}

fn lt_finite_non_neg(v: f32) -> f32 {
    return select(0.0, max(v, 0.0), lt_is_finite(v));
}

fn lt_empty_node(heap_idx: u32) -> LightTreeNode {
    return LightTreeNode(
        vec4<f32>(1e30, 1e30, 1e30, 0.0),
        vec4<f32>(-1e30, -1e30, -1e30, -1.0),
        vec4<f32>(0.0, 1.0, 0.0, -1.0),
        vec4<u32>(0xFFFFFFFFu, 0u, 0u, heap_idx),
    );
}

fn lt_compute_power(light: RaysHouseLight, kind: u32) -> f32 {
    let stored = light.color_power.w;
    if (!lt_is_finite(stored) || stored < 0.0) {
        return 0.0;
    }
    if (stored > 0.0) {
        return stored;
    }
    let r = lt_finite_non_neg(light.color_power.x);
    let g = lt_finite_non_neg(light.color_power.y);
    let b = lt_finite_non_neg(light.color_power.z);
    let luma = lt_finite_non_neg(0.2126 * r + 0.7152 * g + 0.0722 * b);
    if (kind == 0u) {
        return lt_finite_non_neg(4.0 * LT_PI * luma);
    }
    if (kind == 1u) {
        return luma;
    }
    if (kind == 2u) {
        let cos_half = select(0.0, clamp(light.pos_radius.w, 0.0, 0.999), lt_is_finite(light.pos_radius.w));
        return lt_finite_non_neg(2.0 * LT_PI * (1.0 - cos_half) * luma);
    }
    let rad = select(1e-3, max(light.pos_radius.w, 1e-3), lt_is_finite(light.pos_radius.w));
    return lt_finite_non_neg(LT_PI * luma * rad);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    if (idx == 0u) {
        nodes[0] = lt_empty_node(0u);
    }
    let active_count = u.params.x;
    let leaf_cap = u.params.y;
    if (idx >= leaf_cap) {
        return;
    }
    let heap_idx = leaf_cap + idx;
    if (idx >= active_count) {
        nodes[heap_idx] = lt_empty_node(heap_idx);
        return;
    }
    let orig_slot = morton_to_orig[idx];
    let light = lights[orig_slot];
    let p = light.pos_radius.xyz;
    if (!lt_is_finite3(p)) {
        nodes[heap_idx] = lt_empty_node(heap_idx);
        return;
    }
    let kind_f = light.dir_kind.w;
    let kind = select(0u, u32(round(kind_f)), lt_is_finite(kind_f) && kind_f >= 0.0);
    let power = lt_compute_power(light, kind);
    let r_raw = select(0.01, max(light.pos_radius.w, 0.01), lt_is_finite(light.pos_radius.w));
    let r = min(r_raw, 1e15);
    let bmin = p - vec3<f32>(r);
    let bmax = p + vec3<f32>(r);
    if (!lt_is_finite3(bmin) || !lt_is_finite3(bmax)) {
        nodes[heap_idx] = lt_empty_node(heap_idx);
        return;
    }
    let dir_raw = light.dir_kind.xyz;
    let dir_len_sq = dot(dir_raw, dir_raw);
    let axis_ok = lt_is_finite3(dir_raw) && lt_is_finite(dir_len_sq) && dir_len_sq > 1e-10;
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), dir_raw * inverseSqrt(max(dir_len_sq, 1e-10)), axis_ok);
    let cos_theta_o = select(-1.0, 1.0, kind == 2u || kind == 3u);
    let cos_theta_e = select(-1.0, 0.0, kind == 3u);
    nodes[heap_idx] = LightTreeNode(
        vec4<f32>(bmin, power),
        vec4<f32>(bmax, cos_theta_o),
        vec4<f32>(axis, cos_theta_e),
        vec4<u32>(orig_slot, morton_codes[idx], 1u, heap_idx),
    );
}
"#;

/// WGSL compute shader reducing internal binary-heap `Levels` bottom-up (`i = level_start + idx`).
/// Uses `1` storage buffer (`<= 8` WebGPU `Limits::default()`) with non-finite guards.
pub const WGSL_LIGHT_TREE_LEVELS_COMPUTE: &str = r#"
struct BuildUniforms {
    params: vec4<u32>,
};

struct LightTreeNode {
    bounds_min_power: vec4<f32>,
    bounds_max_theta_o: vec4<f32>,
    cone_axis_theta_e: vec4<f32>,
    node_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: BuildUniforms;
@group(0) @binding(1) var<storage, read_write> nodes: array<LightTreeNode>;

fn lt_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}

fn lt_is_finite3(v: vec3<f32>) -> bool {
    return lt_is_finite(v.x) && lt_is_finite(v.y) && lt_is_finite(v.z);
}

fn lt_finite_non_neg(v: f32) -> f32 {
    return select(0.0, max(v, 0.0), lt_is_finite(v));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    let level_start = u.params.z;
    let level_count = u.params.w;
    if (idx >= level_count) {
        return;
    }
    let heap_idx = level_start + idx;
    let left = nodes[heap_idx * 2u];
    let right = nodes[heap_idx * 2u + 1u];

    let p_l = lt_finite_non_neg(left.bounds_min_power.w);
    let p_r = lt_finite_non_neg(right.bounds_min_power.w);
    let p_sum_raw = p_l + p_r;
    let total_p = select(3.4e38, max(p_sum_raw, 0.0), lt_is_finite(p_sum_raw));
    let active_cnt = left.node_meta.z + right.node_meta.z;

    if (active_cnt == 0u) {
        nodes[heap_idx] = LightTreeNode(
            vec4<f32>(1e30, 1e30, 1e30, 0.0),
            vec4<f32>(-1e30, -1e30, -1e30, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, -1.0),
            vec4<u32>(0xFFFFFFFFu, 0u, 0u, heap_idx),
        );
        return;
    }
    if (left.node_meta.z == 0u) {
        var out_n = right;
        out_n.bounds_min_power.w = p_r;
        out_n.node_meta.x = 0xFFFFFFFFu;
        out_n.node_meta.w = heap_idx;
        nodes[heap_idx] = out_n;
        return;
    }
    if (right.node_meta.z == 0u) {
        var out_n = left;
        out_n.bounds_min_power.w = p_l;
        out_n.node_meta.x = 0xFFFFFFFFu;
        out_n.node_meta.w = heap_idx;
        nodes[heap_idx] = out_n;
        return;
    }

    let bmin = min(left.bounds_min_power.xyz, right.bounds_min_power.xyz);
    let bmax = max(left.bounds_max_theta_o.xyz, right.bounds_max_theta_o.xyz);
    let axis_sum = left.cone_axis_theta_e.xyz * p_l + right.cone_axis_theta_e.xyz * p_r;
    let axis_len_sq = dot(axis_sum, axis_sum);
    let axis_ok = lt_is_finite3(axis_sum) && lt_is_finite(axis_len_sq) && axis_len_sq > 1e-12;
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), axis_sum * inverseSqrt(max(axis_len_sq, 1e-12)), axis_ok);
    let cos_to = min(left.bounds_max_theta_o.w, right.bounds_max_theta_o.w);
    let cos_te = min(left.cone_axis_theta_e.w, right.cone_axis_theta_e.w);

    nodes[heap_idx] = LightTreeNode(
        vec4<f32>(bmin, total_p),
        vec4<f32>(bmax, cos_to),
        vec4<f32>(axis, cos_te),
        vec4<u32>(0xFFFFFFFFu, left.node_meta.y, active_cnt, heap_idx),
    );
}
"#;

/// Reusable WGSL light-tree traversal & `0.125` defensive mixture helper library.
pub const WGSL_LIGHT_TREE_SAMPLE_LIB: &str = r#"
const LIGHT_TREE_POWER_SHARE: f32 = 0.125;

fn lt_sample_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}

fn lt_sample_is_finite3(v: vec3<f32>) -> bool {
    return lt_sample_is_finite(v.x) && lt_sample_is_finite(v.y) && lt_sample_is_finite(v.z);
}

fn eval_light_node_importance(node: LightTreeNode, shading_pos: vec3<f32>, shading_normal: vec3<f32>) -> f32 {
    let p = node.bounds_min_power.w;
    if (!lt_sample_is_finite(p) || p <= 0.0 || node.node_meta.z == 0u) {
        return 0.0;
    }
    let bmin = node.bounds_min_power.xyz;
    let bmax = node.bounds_max_theta_o.xyz;
    if (!lt_sample_is_finite3(bmin) || !lt_sample_is_finite3(bmax) || !lt_sample_is_finite3(shading_pos) || !lt_sample_is_finite3(shading_normal)) {
        return 0.0;
    }
    let center = 0.5 * (bmin + bmax);
    let half_ext = 0.5 * max(bmax - bmin, vec3<f32>(0.0));
    let r2 = dot(half_ext, half_ext);
    let diff = center - shading_pos;
    let d2 = max(dot(diff, diff), max(0.25 * r2, 1e-3));
    if (!lt_sample_is_finite(r2) || !lt_sample_is_finite(d2) || d2 <= 0.0) {
        return 0.0;
    }
    let d = sqrt(d2);
    let dir = diff / d;
    let radius = sqrt(max(r2, 0.0));
    let sin_bound = clamp(radius / d, 0.0, 1.0);
    let cos_i = max(dot(shading_normal, dir) + sin_bound, 0.05);
    let imp = (p * cos_i) / d2;
    return select(0.0, imp, lt_sample_is_finite(imp) && imp > 0.0);
}
"#;

/// Errors returned by GPU light-tree build and Idle-safe staging readback.
#[derive(Debug)]
pub enum LightTreeGpuError {
    /// The `map_async` callback channel closed before reporting a status.
    MapCancelled,
    /// `wgpu::Device::poll` returned an error before readback completed.
    PollFailed(wgpu::PollError),
    /// `wgpu::BufferSlice::map_async` returned an error.
    BufferAsync(wgpu::BufferAsyncError),
    /// `wgpu::BufferSlice::get_mapped_range` returned an error.
    MapRange(wgpu::MapRangeError),
    /// The staging buffer is smaller than `count * size_of::<T>()`.
    SizeMismatch { expected_bytes: usize, actual_bytes: usize },
}

impl std::fmt::Display for LightTreeGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MapCancelled => f.write_str("light tree readback map_async channel closed"),
            Self::PollFailed(err) => write!(f, "light tree readback device.poll failed: {err}"),
            Self::BufferAsync(err) => write!(f, "light tree readback map_async failed: {err}"),
            Self::MapRange(err) => write!(f, "light tree readback get_mapped_range failed: {err}"),
            Self::SizeMismatch { expected_bytes, actual_bytes } => write!(
                f,
                "light tree readback size mismatch: expected {expected_bytes} B, got {actual_bytes} B"
            ),
        }
    }
}

impl std::error::Error for LightTreeGpuError {}

/// Alignment-safe, wgpu-30 Idle-safe staging buffer readback into `out`.
///
/// Calls `staging.unmap()` strictly when `map_async` reported `Ok(())` and never blocks on
/// `rx.recv()` if `device.poll` returned an error.
pub(crate) fn map_readback_pod_into<T: Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    count: usize,
    out: &mut Vec<T>,
) -> Result<(), LightTreeGpuError> {
    let expected_bytes = count * std::mem::size_of::<T>();
    let actual_bytes = staging.size() as usize;
    if actual_bytes < expected_bytes {
        return Err(LightTreeGpuError::SizeMismatch { expected_bytes, actual_bytes });
    }
    let slice = staging.slice(0..expected_bytes as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    if let Err(poll_err) = device.poll(wgpu::PollType::wait_indefinitely()) {
        if matches!(rx.try_recv(), Ok(Ok(()))) {
            staging.unmap();
        }
        return Err(LightTreeGpuError::PollFailed(poll_err));
    }
    match rx.recv() {
        Ok(Ok(())) => {
            let res = match slice.get_mapped_range() {
                Ok(mapped) => {
                    out.resize(count, T::zeroed());
                    bytemuck::cast_slice_mut::<T, u8>(out).copy_from_slice(&mapped);
                    drop(mapped);
                    Ok(())
                }
                Err(err) => Err(LightTreeGpuError::MapRange(err)),
            };
            staging.unmap();
            res
        }
        Ok(Err(err)) => Err(LightTreeGpuError::BufferAsync(err)),
        Err(_) => Err(LightTreeGpuError::MapCancelled),
    }
}

/// Binary-heap spatial `LightTree` + global power-weighted CDF baseline.
#[derive(Clone, Debug, Default)]
pub struct LightTree {
    pub leaf_capacity: usize,
    pub active_light_count: usize,
    /// 1-based complete binary heap of length `2 * leaf_capacity` (`nodes[1]` is root).
    pub nodes: Vec<LightTreeNode>,
    /// Mapping `morton_slot -> original_light_slot`.
    pub morton_to_orig: Vec<u32>,
    /// Mapping `original_light_slot -> heap_idx` (`leaf_capacity + morton_slot`).
    pub orig_to_heap_idx: Vec<u32>,
    /// 30-bit Morton codes aligned with `morton_to_orig`.
    pub morton_codes: Vec<u32>,
    /// Power-weighted inclusive CDF across original light slots `[0..active_light_count)`.
    pub power_cdf: Vec<f32>,
    /// Normalized probability `p_power(orig_slot)` for each original light slot.
    pub power_pdfs: Vec<f32>,
    /// Total scene light power.
    pub total_power: f32,
}

#[inline]
fn bounded_2d_wg(items: u32, wg_size: u32) -> (u32, u32) {
    let total_wg = items.div_ceil(wg_size).max(1);
    let x = total_wg.min(65_535);
    let y = total_wg.div_ceil(65_535);
    (x, y)
}

impl LightTree {
    /// Build `LightTree` on CPU (exact reference matching [`Self::build_gpu`]).
    #[must_use]
    pub fn build_cpu(lights: &[RaysHouseLight]) -> Self {
        let mut tree = Self::prepare_morton_and_cdf(lights);
        let leaf_cap = tree.leaf_capacity;
        tree.nodes = vec![LightTreeNode::default(); leaf_cap * 2];

        for i in 0..leaf_cap {
            let heap_idx = leaf_cap + i;
            if i >= tree.active_light_count {
                tree.nodes[heap_idx].meta[3] = heap_idx as u32;
                continue;
            }
            let orig_slot = tree.morton_to_orig[i];
            let light = &lights[orig_slot as usize];
            let p = Vec3::new(
                light.pos_radius[0],
                light.pos_radius[1],
                light.pos_radius[2],
            );
            if !p.is_finite() {
                tree.nodes[heap_idx].meta[3] = heap_idx as u32;
                continue;
            }
            let power = compute_light_power(light, None);
            let r_raw = if light.pos_radius[3].is_finite() {
                light.pos_radius[3].max(0.01)
            } else {
                0.01
            };
            let r = r_raw.min(1e15);
            let bmin = p - Vec3::splat(r);
            let bmax = p + Vec3::splat(r);
            if !bmin.is_finite() || !bmax.is_finite() {
                tree.nodes[heap_idx].meta[3] = heap_idx as u32;
                continue;
            }
            let kind = if light.dir_kind[3].is_finite() && light.dir_kind[3] >= 0.0 {
                light.dir_kind[3].round() as u32
            } else {
                0
            };
            let raw_dir = Vec3::new(light.dir_kind[0], light.dir_kind[1], light.dir_kind[2]);
            let dir_len_sq = raw_dir.length_squared();
            let axis = if raw_dir.is_finite() && dir_len_sq.is_finite() && dir_len_sq > 1e-10 {
                raw_dir / dir_len_sq.sqrt()
            } else {
                Vec3::NEG_Y
            };
            let cos_theta_o = if kind == 2 || kind == 3 { 1.0 } else { -1.0 };
            let cos_theta_e = if kind == 3 { 0.0 } else { -1.0 };

            tree.nodes[heap_idx] = LightTreeNode {
                bounds_min_power: [bmin.x, bmin.y, bmin.z, power],
                bounds_max_theta_o: [bmax.x, bmax.y, bmax.z, cos_theta_o],
                cone_axis_theta_e: [axis.x, axis.y, axis.z, cos_theta_e],
                meta: [orig_slot, tree.morton_codes[i], 1, heap_idx as u32],
            };
        }

        for heap_idx in (1..leaf_cap).rev() {
            let left = tree.nodes[heap_idx * 2];
            let right = tree.nodes[heap_idx * 2 + 1];
            tree.nodes[heap_idx] = merge_light_tree_nodes(left, right, heap_idx as u32);
        }

        tree
    }

    /// Build `LightTree` on an explicit `(wgpu::Device, wgpu::Queue)` using
    /// [`WGSL_LIGHT_TREE_LEAVES_COMPUTE`] (`4/8` storage buffers) and
    /// [`WGSL_LIGHT_TREE_LEVELS_COMPUTE`] (`1/8` storage buffer) with alignment-safe,
    /// wgpu-30 Idle-safe staging readback.
    pub fn build_gpu_on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &[RaysHouseLight],
    ) -> Result<Self, LightTreeGpuError> {
        let mut tree = Self::prepare_morton_and_cdf(lights);
        if lights.is_empty() {
            return Ok(Self::build_cpu(lights));
        }

        let leaf_cap = tree.leaf_capacity;
        let total_nodes = leaf_cap * 2;
        let node_bytes = (total_nodes * std::mem::size_of::<LightTreeNode>()) as u64;

        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_tree_lights"),
            contents: bytemuck::cast_slice(lights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let morton_map_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_tree_morton_map"),
            contents: bytemuck::cast_slice(&tree.morton_to_orig),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let morton_code_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_tree_morton_codes"),
            contents: bytemuck::cast_slice(&tree.morton_codes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let node_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light_tree_nodes"),
            size: node_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light_tree_readback"),
            size: node_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let leaves_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_tree_leaves_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_LIGHT_TREE_LEAVES_COMPUTE.into()),
        });
        let leaves_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light_tree_leaves_pipe"),
            layout: None,
            module: &leaves_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let levels_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_tree_levels_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_LIGHT_TREE_LEVELS_COMPUTE.into()),
        });
        let levels_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light_tree_levels_pipe"),
            layout: None,
            module: &levels_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let leaves_u = LightTreeBuildUniforms {
            params: [lights.len() as u32, leaf_cap as u32, 0, 0],
        };
        let leaves_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_tree_leaves_uniform"),
            contents: bytemuck::bytes_of(&leaves_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_leaves = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_light_tree_leaves"),
            layout: &leaves_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: leaves_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: morton_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: morton_code_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: node_buf.as_entire_binding(),
                },
            ],
        });

        let levels_count = leaf_cap.trailing_zeros();
        let mut level_uniforms = Vec::with_capacity(levels_count as usize);
        let mut level_bgs = Vec::with_capacity(levels_count as usize);
        for d in (0..levels_count).rev() {
            let level_start = 1u32 << d;
            let level_len = 1u32 << d;
            let u = LightTreeBuildUniforms {
                params: [lights.len() as u32, leaf_cap as u32, level_start, level_len],
            };
            let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light_tree_level_u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_light_tree_level"),
                layout: &levels_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: node_buf.as_entire_binding(),
                    },
                ],
            });
            level_uniforms.push((ubuf, level_len));
            level_bgs.push(bg);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("light_tree_build_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("light_tree_leaves_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&leaves_pipe);
            pass.set_bind_group(0, &bg_leaves, &[]);
            let (wx, wy) = bounded_2d_wg(leaf_cap as u32, 64);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        for (i, bg) in level_bgs.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("light_tree_levels_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&levels_pipe);
            pass.set_bind_group(0, bg, &[]);
            let (wx, wy) = bounded_2d_wg(level_uniforms[i].1, 64);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        encoder.copy_buffer_to_buffer(&node_buf, 0, &readback_buf, 0, node_bytes);
        queue.submit(Some(encoder.finish()));

        map_readback_pod_into(device, &readback_buf, total_nodes, &mut tree.nodes)?;
        Ok(tree)
    }

    /// Build `LightTree` on GPU via `WGSL_LIGHT_TREE_LEAVES_COMPUTE` + `WGSL_LIGHT_TREE_LEVELS_COMPUTE`,
    /// reading back the built binary heap nodes (falls back cleanly to CPU if driverless).
    pub fn build_gpu(render_device: &WgpuRenderDevice, lights: &[RaysHouseLight]) -> (Self, bool) {
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return (Self::build_cpu(lights), false);
        };
        match Self::build_gpu_on_device(device, queue, lights) {
            Ok(tree) => (tree, true),
            Err(_) => (Self::build_cpu(lights), false),
        }
    }

    fn prepare_morton_and_cdf(lights: &[RaysHouseLight]) -> Self {
        let active_light_count = lights.len();
        let leaf_capacity = active_light_count.next_power_of_two().max(1);
        if lights.is_empty() {
            return Self {
                leaf_capacity: 1,
                active_light_count: 0,
                nodes: vec![LightTreeNode::default(); 2],
                morton_to_orig: Vec::new(),
                orig_to_heap_idx: Vec::new(),
                morton_codes: Vec::new(),
                power_cdf: Vec::new(),
                power_pdfs: Vec::new(),
                total_power: 0.0,
            };
        }

        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut has_finite_pos = false;
        let mut powers = Vec::with_capacity(active_light_count);
        let mut total_power = 0.0f64;
        for l in lights {
            let p = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            let pw = if p.is_finite() {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
                has_finite_pos = true;
                compute_light_power(l, None)
            } else {
                0.0
            };
            powers.push(pw);
            total_power += f64::from(pw);
        }
        if !has_finite_pos {
            bmin = Vec3::ZERO;
            bmax = Vec3::ONE;
        }
        let total_power_f32 = finite_power_cap(total_power as f32);

        let mut tagged: Vec<(u32, u32)> = lights
            .iter()
            .enumerate()
            .map(|(slot, l)| {
                let p = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
                (encode_morton_3d(p, bmin, bmax), slot as u32)
            })
            .collect();
        tagged.sort_by_key(|&(code, slot)| (code, slot));

        let mut morton_to_orig = Vec::with_capacity(active_light_count);
        let mut morton_codes = Vec::with_capacity(active_light_count);
        let mut orig_to_heap_idx = vec![0u32; active_light_count];
        for (m_slot, &(code, orig_slot)) in tagged.iter().enumerate() {
            morton_to_orig.push(orig_slot);
            morton_codes.push(code);
            orig_to_heap_idx[orig_slot as usize] = (leaf_capacity + m_slot) as u32;
        }

        let mut power_cdf = Vec::with_capacity(active_light_count);
        let mut power_pdfs = Vec::with_capacity(active_light_count);
        let mut accum = 0.0f64;
        let denom = if total_power > 0.0 && total_power.is_finite() {
            total_power
        } else {
            active_light_count as f64
        };
        for &pw in &powers {
            let w = if total_power > 0.0 && total_power.is_finite() {
                f64::from(pw)
            } else {
                1.0
            };
            let pdf = (w / denom).clamp(0.0, 1.0);
            accum = (accum + pdf).clamp(0.0, 1.0);
            power_pdfs.push(pdf as f32);
            power_cdf.push(accum as f32);
        }
        if let Some(last) = power_cdf.last_mut() {
            *last = 1.0;
        }

        Self {
            leaf_capacity,
            active_light_count,
            nodes: Vec::new(),
            morton_to_orig,
            orig_to_heap_idx,
            morton_codes,
            power_cdf,
            power_pdfs,
            total_power: total_power_f32,
        }
    }

    /// Evaluate importance weight for a heap node relative to `(shading_pos, shading_normal)`.
    #[inline]
    #[must_use]
    pub fn node_importance(node: &LightTreeNode, shading_pos: Vec3, shading_normal: Vec3) -> f32 {
        let p = node.bounds_min_power[3];
        if !p.is_finite()
            || p <= 0.0
            || node.meta[2] == 0
            || !shading_pos.is_finite()
            || !shading_normal.is_finite()
        {
            return 0.0;
        }
        let bmin = Vec3::new(
            node.bounds_min_power[0],
            node.bounds_min_power[1],
            node.bounds_min_power[2],
        );
        let bmax = Vec3::new(
            node.bounds_max_theta_o[0],
            node.bounds_max_theta_o[1],
            node.bounds_max_theta_o[2],
        );
        if !bmin.is_finite() || !bmax.is_finite() {
            return 0.0;
        }
        let center = 0.5 * (bmin + bmax);
        let half_ext = 0.5 * (bmax - bmin).max(Vec3::ZERO);
        let r2 = half_ext.length_squared();
        let diff = center - shading_pos;
        let d2 = diff.length_squared().max(0.25 * r2).max(1e-3);
        if !r2.is_finite() || !d2.is_finite() || d2 <= 0.0 {
            return 0.0;
        }
        let d = d2.sqrt();
        let dir = diff / d;
        let sin_bound = (r2.max(0.0).sqrt() / d).clamp(0.0, 1.0);
        let cos_i = (shading_normal.dot(dir) + sin_bound).max(0.05);
        let imp = (p * cos_i) / d2;
        if imp.is_finite() && imp > 0.0 {
            imp
        } else {
            0.0
        }
    }

    /// Sample a light using the power-weighted CDF baseline (`u in [0, 1)`).
    #[must_use]
    pub fn sample_power_cdf(&self, u: f32) -> Option<LightTreeSample> {
        if self.active_light_count == 0 {
            return None;
        }
        let u_clamped = if u.is_finite() {
            u.clamp(0.0, 0.999_999_9)
        } else {
            0.0
        };
        let slot = match self.power_cdf.binary_search_by(|v| v.total_cmp(&u_clamped)) {
            Ok(i) | Err(i) => i.min(self.active_light_count - 1),
        };
        let pdf = self.power_pdfs[slot];
        Some(LightTreeSample {
            light_slot: slot as u32,
            pdf,
            tree_pdf: pdf,
            power_pdf: pdf,
        })
    }

    /// Traverse the binary heap purely by spatial importance (`u in [0, 1)`).
    #[must_use]
    pub fn sample_tree_only(
        &self,
        shading_pos: Vec3,
        shading_normal: Vec3,
        mut u: f32,
    ) -> Option<(u32, f32)> {
        if self.active_light_count == 0
            || self.nodes.len() < 2
            || !shading_pos.is_finite()
            || !shading_normal.is_finite()
        {
            return None;
        }
        if !u.is_finite() {
            u = 0.0;
        } else {
            u = u.clamp(0.0, 0.999_999_9);
        }
        let mut node_idx = 1usize;
        let mut tree_pdf = 1.0f32;
        while node_idx < self.leaf_capacity {
            let left_idx = node_idx * 2;
            let right_idx = left_idx + 1;
            let imp_l = Self::node_importance(&self.nodes[left_idx], shading_pos, shading_normal);
            let imp_r = Self::node_importance(&self.nodes[right_idx], shading_pos, shading_normal);
            let sum = imp_l + imp_r;
            if sum <= 0.0 {
                // Fallback to left active child if power is zero everywhere
                if self.nodes[left_idx].meta[2] > 0 {
                    node_idx = left_idx;
                } else if self.nodes[right_idx].meta[2] > 0 {
                    node_idx = right_idx;
                } else {
                    return None;
                }
                continue;
            }
            let p_left = (imp_l / sum).clamp(0.0, 1.0);
            if u < p_left && imp_l > 0.0 {
                tree_pdf *= p_left;
                u = (u / p_left.max(1e-7)).clamp(0.0, 0.999_999_9);
                node_idx = left_idx;
            } else {
                let p_right = (1.0 - p_left).max(1e-7);
                tree_pdf *= p_right;
                u = ((u - p_left) / p_right).clamp(0.0, 0.999_999_9);
                node_idx = right_idx;
            }
        }
        let orig_slot = self.nodes[node_idx].meta[0];
        if orig_slot == u32::MAX {
            None
        } else {
            Some((orig_slot, tree_pdf))
        }
    }

    /// Exact spatial tree PDF `p_tree(orig_slot)` computed by walking the deterministic
    /// heap bit-path from root `1` to the leaf for `orig_slot`.
    #[must_use]
    pub fn pdf_tree_only(&self, orig_slot: u32, shading_pos: Vec3, shading_normal: Vec3) -> f32 {
        let Some(&heap_idx_u32) = self.orig_to_heap_idx.get(orig_slot as usize) else {
            return 0.0;
        };
        let heap_idx = heap_idx_u32 as usize;
        if heap_idx < self.leaf_capacity || heap_idx >= self.nodes.len() {
            return 0.0;
        }
        let depth = self.leaf_capacity.trailing_zeros();
        let mut node_idx = 1usize;
        let mut pdf = 1.0f32;
        for level in (0..depth).rev() {
            let bit = (heap_idx >> level) & 1;
            let left_idx = node_idx * 2;
            let right_idx = left_idx + 1;
            let imp_l = Self::node_importance(&self.nodes[left_idx], shading_pos, shading_normal);
            let imp_r = Self::node_importance(&self.nodes[right_idx], shading_pos, shading_normal);
            let sum = imp_l + imp_r;
            if sum <= 0.0 {
                return 0.0;
            }
            let p_left = (imp_l / sum).clamp(0.0, 1.0);
            if bit == 0 {
                pdf *= p_left;
                node_idx = left_idx;
            } else {
                pdf *= (1.0 - p_left).clamp(0.0, 1.0);
                node_idx = right_idx;
            }
        }
        pdf
    }

    /// Sample a light using the **0.125 defensive mixture** (`LIGHT_TREE_POWER_SHARE` power CDF
    /// + `1 - LIGHT_TREE_POWER_SHARE` spatial LightTree) and return the exact unbiased mixture PDF.
    #[must_use]
    pub fn sample_light_defensive(
        &self,
        shading_pos: Vec3,
        shading_normal: Vec3,
        u: f32,
    ) -> Option<LightTreeSample> {
        if self.active_light_count == 0 || !shading_pos.is_finite() || !shading_normal.is_finite() {
            return None;
        }
        let u_clamped = if u.is_finite() {
            u.clamp(0.0, 0.999_999_9)
        } else {
            0.0
        };
        let light_slot = if u_clamped < LIGHT_TREE_POWER_SHARE {
            let u_cdf = (u_clamped / LIGHT_TREE_POWER_SHARE).clamp(0.0, 0.999_999_9);
            self.sample_power_cdf(u_cdf)?.light_slot
        } else {
            let u_tree = ((u_clamped - LIGHT_TREE_POWER_SHARE) / (1.0 - LIGHT_TREE_POWER_SHARE))
                .clamp(0.0, 0.999_999_9);
            self.sample_tree_only(shading_pos, shading_normal, u_tree)?
                .0
        };
        let power_pdf = self.power_pdfs[light_slot as usize];
        let tree_pdf = self.pdf_tree_only(light_slot, shading_pos, shading_normal);
        let pdf = LIGHT_TREE_POWER_SHARE * power_pdf + (1.0 - LIGHT_TREE_POWER_SHARE) * tree_pdf;
        Some(LightTreeSample {
            light_slot,
            pdf: pdf.max(1e-12),
            tree_pdf,
            power_pdf,
        })
    }

    /// Exact defensive mixture PDF `0.125 * p_power(slot) + 0.875 * p_tree(slot)`.
    #[must_use]
    pub fn pdf_light_defensive(
        &self,
        light_slot: u32,
        shading_pos: Vec3,
        shading_normal: Vec3,
    ) -> f32 {
        let Some(&power_pdf) = self.power_pdfs.get(light_slot as usize) else {
            return 0.0;
        };
        let tree_pdf = self.pdf_tree_only(light_slot, shading_pos, shading_normal);
        LIGHT_TREE_POWER_SHARE * power_pdf + (1.0 - LIGHT_TREE_POWER_SHARE) * tree_pdf
    }

    /// Run an A/B Monte Carlo variance benchmark comparing `LightTree (0.125 defensive)`
    /// against `PowerCdfBaseline` on unoccluded direct irradiance across `shading_points`.
    #[must_use]
    pub fn benchmark_ab_variance(
        &self,
        lights: &[RaysHouseLight],
        shading_points: &[(Vec3, Vec3)],
        samples_per_point: u32,
        seed: u64,
    ) -> LightTreeVarianceReport {
        if lights.is_empty() || shading_points.is_empty() || samples_per_point == 0 {
            return LightTreeVarianceReport {
                light_count: lights.len(),
                shading_points: shading_points.len(),
                samples_per_point,
                tree_mean_variance: 0.0,
                cdf_mean_variance: 0.0,
                tree_mse_vs_exact: 0.0,
                cdf_mse_vs_exact: 0.0,
                variance_reduction_factor: 1.0,
            };
        }

        let eval_light_luma = |pos: Vec3, n: Vec3, l: &RaysHouseLight| -> f64 {
            let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            let d = lp - pos;
            let dist2 = d.length_squared().max(0.05);
            let dir = d / dist2.sqrt();
            let cos_i = n.dot(dir).max(0.0) as f64;
            let luma = (0.2126 * l.color_power[0]
                + 0.7152 * l.color_power[1]
                + 0.0722 * l.color_power[2]) as f64;
            (luma * cos_i) / (dist2 as f64)
        };

        let mut tree_var_sum = 0.0f64;
        let mut cdf_var_sum = 0.0f64;
        let mut tree_mse_sum = 0.0f64;
        let mut cdf_mse_sum = 0.0f64;

        let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u = || -> f32 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let x = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((x >> 40) as f32) / 16_777_216.0
        };

        for &(pos, normal) in shading_points {
            let exact: f64 = lights.iter().map(|l| eval_light_luma(pos, normal, l)).sum();
            let mut tree_vals = Vec::with_capacity(samples_per_point as usize);
            let mut cdf_vals = Vec::with_capacity(samples_per_point as usize);

            for _ in 0..samples_per_point {
                let u = next_u();
                if let Some(s) = self.sample_light_defensive(pos, normal, u) {
                    let contrib = eval_light_luma(pos, normal, &lights[s.light_slot as usize])
                        / (s.pdf as f64).max(1e-12);
                    tree_vals.push(contrib);
                }
                if let Some(s) = self.sample_power_cdf(u) {
                    let contrib = eval_light_luma(pos, normal, &lights[s.light_slot as usize])
                        / (s.pdf as f64).max(1e-12);
                    cdf_vals.push(contrib);
                }
            }

            let n_s = samples_per_point as f64;
            let tree_mean = tree_vals.iter().sum::<f64>() / n_s;
            let cdf_mean = cdf_vals.iter().sum::<f64>() / n_s;
            let tree_var = tree_vals
                .iter()
                .map(|v| (v - tree_mean) * (v - tree_mean))
                .sum::<f64>()
                / n_s;
            let cdf_var = cdf_vals
                .iter()
                .map(|v| (v - cdf_mean) * (v - cdf_mean))
                .sum::<f64>()
                / n_s;

            tree_var_sum += tree_var;
            cdf_var_sum += cdf_var;
            tree_mse_sum += (tree_mean - exact) * (tree_mean - exact);
            cdf_mse_sum += (cdf_mean - exact) * (cdf_mean - exact);
        }

        let np = shading_points.len() as f64;
        let tree_mean_variance = tree_var_sum / np;
        let cdf_mean_variance = cdf_var_sum / np;
        let variance_reduction_factor = if tree_mean_variance > 1e-12 {
            cdf_mean_variance / tree_mean_variance
        } else {
            1.0
        };

        LightTreeVarianceReport {
            light_count: lights.len(),
            shading_points: shading_points.len(),
            samples_per_point,
            tree_mean_variance,
            cdf_mean_variance,
            tree_mse_vs_exact: tree_mse_sum / np,
            cdf_mse_vs_exact: cdf_mse_sum / np,
            variance_reduction_factor,
        }
    }
}

fn merge_light_tree_nodes(
    left: LightTreeNode,
    right: LightTreeNode,
    heap_idx: u32,
) -> LightTreeNode {
    let active_cnt = left.meta[2] + right.meta[2];
    if active_cnt == 0 {
        return LightTreeNode {
            meta: [u32::MAX, 0, 0, heap_idx],
            ..Default::default()
        };
    }
    let p_l = finite_non_neg(left.bounds_min_power[3]);
    let p_r = finite_non_neg(right.bounds_min_power[3]);
    if left.meta[2] == 0 {
        let mut out = right;
        out.bounds_min_power[3] = p_r;
        out.meta[0] = u32::MAX;
        out.meta[3] = heap_idx;
        return out;
    }
    if right.meta[2] == 0 {
        let mut out = left;
        out.bounds_min_power[3] = p_l;
        out.meta[0] = u32::MAX;
        out.meta[3] = heap_idx;
        return out;
    }
    let total_p = finite_power_cap(p_l + p_r);
    let bmin = [
        left.bounds_min_power[0].min(right.bounds_min_power[0]),
        left.bounds_min_power[1].min(right.bounds_min_power[1]),
        left.bounds_min_power[2].min(right.bounds_min_power[2]),
    ];
    let bmax = [
        left.bounds_max_theta_o[0].max(right.bounds_max_theta_o[0]),
        left.bounds_max_theta_o[1].max(right.bounds_max_theta_o[1]),
        left.bounds_max_theta_o[2].max(right.bounds_max_theta_o[2]),
    ];
    let axis_l = Vec3::new(
        left.cone_axis_theta_e[0],
        left.cone_axis_theta_e[1],
        left.cone_axis_theta_e[2],
    );
    let axis_r = Vec3::new(
        right.cone_axis_theta_e[0],
        right.cone_axis_theta_e[1],
        right.cone_axis_theta_e[2],
    );
    let axis_sum = axis_l * p_l + axis_r * p_r;
    let axis_len_sq = axis_sum.length_squared();
    let axis = if axis_sum.is_finite() && axis_len_sq.is_finite() && axis_len_sq > 1e-12 {
        axis_sum / axis_len_sq.sqrt()
    } else {
        Vec3::NEG_Y
    };
    LightTreeNode {
        bounds_min_power: [bmin[0], bmin[1], bmin[2], total_p],
        bounds_max_theta_o: [
            bmax[0],
            bmax[1],
            bmax[2],
            left.bounds_max_theta_o[3].min(right.bounds_max_theta_o[3]),
        ],
        cone_axis_theta_e: [
            axis.x,
            axis.y,
            axis.z,
            left.cone_axis_theta_e[3].min(right.cone_axis_theta_e[3]),
        ],
        meta: [u32::MAX, left.meta[1], active_cnt, heap_idx],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_clustered_lights() -> Vec<RaysHouseLight> {
        let mut lights = Vec::new();
        // Distant bright cluster around (40, 2, 0)
        for i in 0..24 {
            lights.push(RaysHouseLight {
                pos_radius: [40.0 + (i as f32) * 0.4, 2.0, ((i % 4) as f32) * 0.4, 0.1],
                color_power: [20.0, 20.0, 20.0, 20.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }
        // Local dim-but-close cluster around (0, 1.0, 0)
        for i in 0..8 {
            lights.push(RaysHouseLight {
                pos_radius: [(i as f32) * 0.25 - 0.8, 1.0, 0.0, 0.1],
                color_power: [2.0, 2.5, 3.0, 2.5],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }
        lights
    }

    #[test]
    fn defensive_mixture_pdfs_sum_to_one_and_gpu_matches_cpu_nodes() {
        let lights = make_clustered_lights();
        let cpu_tree = LightTree::build_cpu(&lights);

        let pos = Vec3::new(0.0, 0.0, 0.0);
        let nrm = Vec3::Y;
        let pdf_sum: f32 = (0..lights.len() as u32)
            .map(|slot| cpu_tree.pdf_light_defensive(slot, pos, nrm))
            .sum();
        assert!(
            (pdf_sum - 1.0).abs() < 1e-4,
            "defensive mixture PDFs must sum to 1.0, got {pdf_sum}"
        );

        // Verify defensive floor: even distant/dim lights keep >= 0.125 * p_power
        for slot in 0..lights.len() as u32 {
            let pdf = cpu_tree.pdf_light_defensive(slot, pos, nrm);
            let floor = LIGHT_TREE_POWER_SHARE * cpu_tree.power_pdfs[slot as usize];
            assert!(pdf + 1e-7 >= floor);
        }

        // Hardware GPU Leaves + Levels parity test on Metal / wgpu
        let rd = WgpuRenderDevice::new_or_fallback();
        let (gpu_tree, used_gpu) = LightTree::build_gpu(&rd, &lights);
        assert!(used_gpu, "expected hardware GPU LightTree build on Metal");
        assert_eq!(gpu_tree.nodes.len(), cpu_tree.nodes.len());
        for (idx, (g, c)) in gpu_tree.nodes.iter().zip(cpu_tree.nodes.iter()).enumerate() {
            assert_eq!(g.meta, c.meta, "node {idx} meta mismatch");
            assert!(
                (g.bounds_min_power[3] - c.bounds_min_power[3]).abs() < 1e-3,
                "node {idx} power mismatch: gpu={} cpu={}",
                g.bounds_min_power[3],
                c.bounds_min_power[3]
            );
            for k in 0..3 {
                assert!(
                    (g.bounds_min_power[k] - c.bounds_min_power[k]).abs() < 1e-3,
                    "node {idx} bmin[{k}] mismatch"
                );
                assert!(
                    (g.bounds_max_theta_o[k] - c.bounds_max_theta_o[k]).abs() < 1e-3,
                    "node {idx} bmax[{k}] mismatch"
                );
            }
        }
    }

    #[test]
    fn light_tree_reduces_variance_vs_power_cdf_baseline() {
        let lights = make_clustered_lights();
        let tree = LightTree::build_cpu(&lights);
        let pts = vec![
            (Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
            (Vec3::new(-0.4, 0.0, 0.2), Vec3::Y),
            (Vec3::new(0.5, 0.0, -0.3), Vec3::Y),
        ];
        let report = tree.benchmark_ab_variance(&lights, &pts, 512, 42);
        assert!(
            report.variance_reduction_factor > 1.5,
            "expected LightTree (0.125) to outperform power CDF baseline: {:?}",
            report
        );
    }

    fn request_strict_default_device() -> Option<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        let limits = wgpu::Limits::default();
        assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("light_tree_strict_default"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, info))
    }

    fn count_non_finite_node_floats(nodes: &[LightTreeNode]) -> usize {
        nodes
            .iter()
            .flat_map(|n| {
                n.bounds_min_power
                    .iter()
                    .chain(&n.bounds_max_theta_o)
                    .chain(&n.cone_axis_theta_e)
            })
            .filter(|v| !v.is_finite())
            .count()
    }

    #[test]
    fn light_tree_wgsl_validates_in_naga_under_webgpu_core() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        assert_eq!(LIGHT_TREE_LEAVES_STORAGE_BUFFERS, 4);
        assert_eq!(LIGHT_TREE_LEVELS_STORAGE_BUFFERS, 1);
        assert!(LIGHT_TREE_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

        let sample_harness = format!(
            r#"
struct LightTreeNode {{
    bounds_min_power: vec4<f32>,
    bounds_max_theta_o: vec4<f32>,
    cone_axis_theta_e: vec4<f32>,
    node_meta: vec4<u32>,
}};
{WGSL_LIGHT_TREE_SAMPLE_LIB}
@group(0) @binding(0) var<storage, read> nodes: array<LightTreeNode>;
@group(0) @binding(1) var<storage, read_write> out_imp: array<f32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i < arrayLength(&nodes)) {{
        out_imp[i] = eval_light_node_importance(nodes[i], vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0));
    }}
}}
"#
        );

        for (name, src, max_storage) in [
            ("WGSL_LIGHT_TREE_LEAVES_COMPUTE", WGSL_LIGHT_TREE_LEAVES_COMPUTE, 4usize),
            ("WGSL_LIGHT_TREE_LEVELS_COMPUTE", WGSL_LIGHT_TREE_LEVELS_COMPUTE, 1usize),
            ("WGSL_LIGHT_TREE_SAMPLE_LIB", sample_harness.as_str(), 2usize),
        ] {
            let storage_count = src.matches("var<storage").count();
            assert!(
                storage_count <= max_storage && storage_count <= 8,
                "{name}: storage buffer count {storage_count} exceeds {max_storage} / 8"
            );
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|err| panic!("{name} Naga parse failed:\n{}", err.emit_to_string(src)));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|err| panic!("{name} Naga validation failed: {err}"));
        }
    }

    #[test]
    fn light_tree_strict_default_limits_and_poisoned_light_guards() {
        let mut lights = make_clustered_lights();
        // Poisoned lights covering NaN, +Inf, -Inf, negative intensity, zero intensity, bad normal/radius.
        lights.push(RaysHouseLight {
            pos_radius: [f32::NAN, 1.0, 0.0, 0.2],
            color_power: [10.0, 10.0, 10.0, 10.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        });
        lights.push(RaysHouseLight {
            pos_radius: [f32::INFINITY, 1.0, 0.0, 0.2],
            color_power: [5.0, 5.0, 5.0, 5.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        });
        lights.push(RaysHouseLight {
            pos_radius: [1.0, 1.0, 0.0, f32::NAN],
            color_power: [f32::NAN, 2.0, 2.0, f32::NAN],
            dir_kind: [f32::NAN, 0.0, 0.0, f32::NAN],
        });
        lights.push(RaysHouseLight {
            pos_radius: [2.0, 1.0, 0.0, -3.0],
            color_power: [f32::INFINITY, 0.0, 0.0, f32::INFINITY],
            dir_kind: [0.0, 0.0, 0.0, -2.0],
        });
        lights.push(RaysHouseLight {
            pos_radius: [3.0, 1.0, 0.0, 0.1],
            color_power: [-10.0, -5.0, -1.0, -20.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        });
        lights.push(RaysHouseLight {
            pos_radius: [4.0, 1.0, 0.0, 0.1],
            color_power: [0.0, 0.0, 0.0, 0.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        });

        let cpu_tree = LightTree::build_cpu(&lights);
        assert_eq!(count_non_finite_node_floats(&cpu_tree.nodes), 0);
        assert!(cpu_tree.total_power.is_finite() && cpu_tree.total_power > 0.0);
        assert!(cpu_tree.power_cdf.iter().all(|v| v.is_finite()));
        assert!(cpu_tree.power_pdfs.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Poisoned shading queries must never panic or return non-finite PDFs.
        assert!(cpu_tree.sample_light_defensive(Vec3::NAN, Vec3::Y, 0.5).is_none());
        assert!(cpu_tree.sample_light_defensive(Vec3::ZERO, Vec3::splat(f32::INFINITY), 0.5).is_none());
        let s_nan_u = cpu_tree
            .sample_light_defensive(Vec3::ZERO, Vec3::Y, f32::NAN)
            .expect("NaN u must sanitize to 0.0");
        assert!(s_nan_u.pdf.is_finite() && s_nan_u.pdf > 0.0);
        assert_eq!(
            LightTree::node_importance(&cpu_tree.nodes[1], Vec3::NAN, Vec3::Y),
            0.0
        );

        let Some((device, queue, _info)) = request_strict_default_device() else {
            return;
        };
        let gpu_tree = LightTree::build_gpu_on_device(&device, &queue, &lights)
            .expect("LightTree GPU build must succeed under strict wgpu::Limits::default()");
        assert_eq!(count_non_finite_node_floats(&gpu_tree.nodes), 0);
        assert_eq!(gpu_tree.nodes.len(), cpu_tree.nodes.len());
        for (idx, (g, c)) in gpu_tree.nodes.iter().zip(&cpu_tree.nodes).enumerate() {
            assert_eq!(g.meta, c.meta, "poisoned-scene node {idx} meta mismatch");
            assert!(
                (g.bounds_min_power[3] - c.bounds_min_power[3]).abs() <= 1e-3,
                "poisoned-scene node {idx} power mismatch: gpu={} cpu={}",
                g.bounds_min_power[3],
                c.bounds_min_power[3]
            );
        }

        // Verify Idle-safe readback size mismatch guard without panicking.
        let tiny_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light_tree_tiny_readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut scratch: Vec<LightTreeNode> = Vec::new();
        assert!(matches!(
            map_readback_pod_into(&device, &tiny_buf, 1, &mut scratch),
            Err(LightTreeGpuError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn light_tree_live_metal_build_importance_parity_and_timing() {
        let Some((device, queue, info)) = request_strict_default_device() else {
            return;
        };
        if info.device_type == wgpu::DeviceType::Cpu {
            return;
        }

        // 1,024 clustered lights (64 local dim lights near origin + 960 distant bright lights
        // across 8 clusters in the far field at x in [36, 64]).
        let mut lights = Vec::with_capacity(1024);
        for i in 0..960u32 {
            let cluster = i % 8;
            let cx = 36.0 + (cluster % 4) as f32 * 8.0;
            let cz = ((cluster / 4) as f32 - 0.5) * 10.0;
            let ox = ((i / 8) % 12) as f32 * 0.35;
            let oz = ((i / 96) % 10) as f32 * 0.35;
            lights.push(RaysHouseLight {
                pos_radius: [cx + ox, 2.5, cz + oz, 0.15],
                color_power: [20.0, 20.0, 20.0, 20.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }
        for i in 0..64u32 {
            let ox = ((i % 8) as f32 - 3.5) * 0.25;
            let oz = ((i / 8) as f32 - 3.5) * 0.25;
            lights.push(RaysHouseLight {
                pos_radius: [ox, 1.1, oz, 0.08],
                color_power: [2.2, 2.4, 2.8, 2.4],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }

        let t_cpu0 = std::time::Instant::now();
        let cpu_tree = LightTree::build_cpu(&lights);
        let cpu_ms = t_cpu0.elapsed().as_secs_f64() * 1e3;

        // Warmup + 11 timed GPU builds (strict Limits::default() device).
        for _ in 0..2 {
            let _ = LightTree::build_gpu_on_device(&device, &queue, &lights).expect("warmup build");
        }
        const RUNS: usize = 11;
        let mut gpu_samples = Vec::with_capacity(RUNS);
        let mut gpu_tree = LightTree::default();
        for _ in 0..RUNS {
            let t0 = std::time::Instant::now();
            gpu_tree = LightTree::build_gpu_on_device(&device, &queue, &lights).expect("gpu build");
            gpu_samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        gpu_samples.sort_by(|a, b| a.total_cmp(b));
        let gpu_p50_ms = gpu_samples[RUNS / 2];

        assert_eq!(count_non_finite_node_floats(&gpu_tree.nodes), 0);
        assert_eq!(gpu_tree.nodes.len(), cpu_tree.nodes.len());
        let mut max_node_err = 0.0f32;
        for (idx, (g, c)) in gpu_tree.nodes.iter().zip(&cpu_tree.nodes).enumerate() {
            assert_eq!(g.meta, c.meta, "1024-light node {idx} meta mismatch");
            for k in 0..4 {
                max_node_err = max_node_err
                    .max((g.bounds_min_power[k] - c.bounds_min_power[k]).abs())
                    .max((g.bounds_max_theta_o[k] - c.bounds_max_theta_o[k]).abs())
                    .max((g.cone_axis_theta_e[k] - c.cone_axis_theta_e[k]).abs());
            }
        }
        assert!(max_node_err <= 2e-3, "GPU vs CPU node max_err={max_node_err}");

        // Live GPU eval_light_node_importance parity check against CPU node_importance.
        let total_nodes = gpu_tree.nodes.len();
        let eval_wgsl = format!(
            r#"
struct LightTreeNode {{
    bounds_min_power: vec4<f32>,
    bounds_max_theta_o: vec4<f32>,
    cone_axis_theta_e: vec4<f32>,
    node_meta: vec4<u32>,
}};
{WGSL_LIGHT_TREE_SAMPLE_LIB}
@group(0) @binding(0) var<storage, read> nodes: array<LightTreeNode>;
@group(0) @binding(1) var<storage, read_write> out_imp: array<f32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i < arrayLength(&nodes)) {{
        out_imp[i] = eval_light_node_importance(nodes[i], vec3<f32>(0.2, 0.0, -0.1), vec3<f32>(0.0, 1.0, 0.0));
    }}
}}
"#
        );
        let eval_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_tree_eval_imp_test"),
            source: wgpu::ShaderSource::Wgsl(eval_wgsl.into()),
        });
        let eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light_tree_eval_imp_pipe"),
            layout: None,
            module: &eval_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lt_eval_nodes"),
            contents: bytemuck::cast_slice(&gpu_tree.nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let imp_bytes = (total_nodes * std::mem::size_of::<f32>()) as u64;
        let out_imp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lt_eval_out_imp"),
            size: imp_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_imp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lt_eval_staging_imp"),
            size: imp_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_eval = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_lt_eval"),
            layout: &eval_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out_imp_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&eval_pipe);
            pass.set_bind_group(0, &bg_eval, &[]);
            pass.dispatch_workgroups((total_nodes as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_imp_buf, 0, &staging_imp, 0, imp_bytes);
        queue.submit(Some(enc.finish()));
        let mut gpu_imps: Vec<f32> = Vec::new();
        map_readback_pod_into(&device, &staging_imp, total_nodes, &mut gpu_imps)
            .expect("readback gpu importances");

        let query_pos = Vec3::new(0.2, 0.0, -0.1);
        let query_nrm = Vec3::Y;
        let mut max_imp_rel_err = 0.0f32;
        for (i, &gi) in gpu_imps.iter().enumerate() {
            assert!(gi.is_finite() && gi >= 0.0, "non-finite gpu importance at node {i}: {gi}");
            let ci = LightTree::node_importance(&cpu_tree.nodes[i], query_pos, query_nrm);
            let denom = ci.abs().max(1e-5);
            max_imp_rel_err = max_imp_rel_err.max((gi - ci).abs() / denom);
        }
        assert!(
            max_imp_rel_err <= 1e-4,
            "WGSL eval_light_node_importance vs CPU max_rel_err={max_imp_rel_err}"
        );

        // Defensive PDF parity & A/B variance reduction on GPU-built tree.
        let mut max_pdf_err = 0.0f32;
        let mut pdf_sum = 0.0f32;
        for slot in 0..lights.len() as u32 {
            let gp = gpu_tree.pdf_light_defensive(slot, query_pos, query_nrm);
            let cp = cpu_tree.pdf_light_defensive(slot, query_pos, query_nrm);
            pdf_sum += gp;
            max_pdf_err = max_pdf_err.max((gp - cp).abs());
        }
        assert!((pdf_sum - 1.0).abs() <= 1e-4, "GPU tree PDFs sum={pdf_sum}");
        assert!(max_pdf_err <= 1e-5, "GPU vs CPU defensive PDF max_err={max_pdf_err}");

        let pts = vec![
            (Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
            (Vec3::new(0.4, 0.0, -0.3), Vec3::Y),
            (Vec3::new(-0.5, 0.0, 0.4), Vec3::Y),
        ];
        let report = gpu_tree.benchmark_ab_variance(&lights, &pts, 512, 1337);
        assert!(
            report.variance_reduction_factor > 1.5,
            "GPU-built LightTree variance reduction too low: {:?}",
            report
        );
        eprintln!(
            "[LightTree-Metal] adapter={} ({:?}) 1024 lights ({total_nodes} nodes) | gpu_build_p50={gpu_p50_ms:.3} ms (incl. readback) vs cpu_build={cpu_ms:.3} ms | max_node_err={max_node_err:.6} | max_imp_rel_err={max_imp_rel_err:.6} | max_pdf_err={max_pdf_err:.6} | var_reduction={:.2}x | non_finite=0",
            info.name, info.backend, report.variance_reduction_factor,
        );
    }
}
