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
use super::soma_xnor_cull::{XnorDesc32, xnor_prefilter_top_k_32};

/// Defensive mixture weight allocated to the global power-weighted CDF (`12.5%`),
/// matching `rayengine`'s `LightTree.h` + Hesterberg (1995) defensive importance sampling.
pub const LIGHT_TREE_POWER_SHARE: f32 = 0.125;

/// Pre-filter a large pool of [`RaysHouseLight`] emitters down to the Top-`k` candidates using
/// 1-bit `XNOR-POPCNT` Hamming similarity (`soma_xnor_cull::xnor_prefilter_top_k_32`) over a
/// compact 32-D position/direction/radiance descriptor before exact BRDF/shadow evaluation.
#[must_use]
pub fn prefilter_lights_xnor_top_k(
    query_pos: Vec3,
    query_normal: Vec3,
    lights: &[RaysHouseLight],
    top_k: usize,
) -> Vec<u32> {
    if lights.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let encode_desc = |pos: Vec3, dir: Vec3, rad_luma: f32| -> [f32; 32] {
        let mut d = [0.0_f32; 32];
        let p_n = pos.normalize_or_zero();
        let dir_n = dir.normalize_or_zero();
        // Multi-scale signed projections across 32 channels (position + direction + energy).
        for i in 0..8 {
            let phase = (i as f32) * 0.785_398_2;
            let (s, c) = phase.sin_cos();
            d[i] = p_n.x * c + p_n.z * s;
            d[8 + i] = p_n.y * c + p_n.x * s;
            d[16 + i] = dir_n.x * c + dir_n.z * s;
            d[24 + i] = dir_n.y * c + (rad_luma.max(0.0) * 0.1).min(1.0) * s;
        }
        d
    };
    let q_vec = encode_desc(query_pos, query_normal, 1.0);
    let q_desc = XnorDesc32::from_signed(&q_vec);
    let candidates: Vec<XnorDesc32> = lights
        .iter()
        .map(|l| {
            let l_pos = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            let to_l = (l_pos - query_pos).normalize_or_zero();
            let luma = (0.2126 * l.color_power[0]
                + 0.7152 * l.color_power[1]
                + 0.0722 * l.color_power[2])
                .max(0.0);
            XnorDesc32::from_signed(&encode_desc(l_pos, to_l, luma))
        })
        .collect();
    xnor_prefilter_top_k_32(q_desc, &candidates, top_k)
}

/// Compute scalar radiant power of a [`RaysHouseLight`].
///
/// - `kind == 0` (point): `4 * PI * luminance * radius^2` or stored `color_power[3]` if positive.
/// - `kind == 1` (directional): `luminance` or stored `color_power[3]`.
/// - `kind == 2` (spot): `2 * PI * (1 - cos_half_angle) * luminance` (uses `pos_radius[3]` as `cos_half_angle` if in `(0, 1)`).
/// - `kind == 3` (emissive triangle): `PI * luminance * area` when `tri_verts` is provided, else `color_power[3]`.
#[inline]
#[must_use]
pub fn compute_light_power(light: &RaysHouseLight, tri_verts: Option<[Vec3; 3]>) -> f32 {
    let luma = (0.2126 * light.color_power[0]
        + 0.7152 * light.color_power[1]
        + 0.0722 * light.color_power[2])
        .max(0.0);
    let kind = light.dir_kind[3].round() as u32;
    if kind == 3
        && let Some([p0, p1, p2]) = tri_verts
    {
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        return (PI * luma * area).max(0.0);
    }
    if light.color_power[3] > 0.0 {
        return light.color_power[3];
    }
    match kind {
        0 => 4.0 * PI * luma,
        1 => luma,
        2 => {
            let cos_half = light.pos_radius[3].clamp(0.0, 0.999);
            2.0 * PI * (1.0 - cos_half) * luma
        }
        _ => PI * luma * light.pos_radius[3].max(1e-3),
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
    let extent = (bounds_max - bounds_min).max(Vec3::splat(1e-4));
    let norm = ((pos - bounds_min) / extent).clamp(Vec3::ZERO, Vec3::splat(1.0));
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

/// Minimum clamped EMA visibility factor (`ReSTIR PG+`) so occluded clusters never zero out
/// completely and dynamically re-opening doors/lights recover quickly.
pub const LIGHT_CLUSTER_MIN_VISIBILITY: f32 = 0.05;

/// Neutral optimistic prior written on event-driven visibility invalidation (e.g. door open,
/// light toggle) so importance sampling recovers in a single frame instead of lingering at `0.05`.
pub const LIGHT_CLUSTER_EVENT_RESET_VISIBILITY: f32 = 0.5;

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

/// Compact 16-byte GPU-ready dual-timescale visibility record exported from
/// [`LightClusterVisibilityTracker`] directly into a `wgpu` storage buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuClusterVisibilityEntry {
    /// Spatial shading cluster identifier from [`LightClusterVisibilityTracker::cluster_id_for_pos`].
    pub cluster_id: u32,
    /// Binary-heap node index in [`LightTree::nodes`].
    pub node_idx: u32,
    /// Fast-timescale EMA visibility factor in `[LIGHT_CLUSTER_MIN_VISIBILITY, 1.0]`.
    pub vis_fast: f32,
    /// Slow-timescale EMA visibility factor in `[LIGHT_CLUSTER_MIN_VISIBILITY, 1.0]`.
    pub vis_slow: f32,
}

const _: () = assert!(std::mem::size_of::<GpuClusterVisibilityEntry>() == 16);

/// Dual-timescale EMA visibility state stored per spatial shading cluster.
#[derive(Clone, Debug)]
struct ClusterVisibilityState {
    vis_fast: Vec<f32>,
    vis_slow: Vec<f32>,
}

impl ClusterVisibilityState {
    fn new(node_count: usize, prior: f32) -> Self {
        Self {
            vis_fast: vec![prior; node_count],
            vis_slow: vec![prior; node_count],
        }
    }

    fn reset_to(&mut self, value: f32) {
        self.vis_fast.fill(value);
        self.vis_slow.fill(value);
    }

    #[inline]
    fn combined(&self, heap_idx: usize) -> f32 {
        let f = self.vis_fast.get(heap_idx).copied().unwrap_or(1.0);
        let s = self.vis_slow.get(heap_idx).copied().unwrap_or(1.0);
        // Trust the fast tracker immediately on sharp upward recovery (e.g. sudden unocclusion);
        // otherwise blend fast + slow to suppress single-ray stochastic flicker.
        let blended = if f > s + 0.15 { f } else { 0.65 * f + 0.35 * s };
        blended.clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0)
    }
}

/// Online per-cluster hierarchical dual-timescale EMA visibility predictor (`ReSTIR PG+`)
/// for a [`LightTree`].
///
/// Tracks both a fast (`vis_fast`) and slow (`vis_slow`) visibility factor in `[0.05, 1.0]`
/// for every binary-heap node per spatial shading cluster, updated directly from shadow-ray
/// hit outcomes and propagated bottom-up via power-weighted child averages.
#[derive(Clone, Debug)]
pub struct LightClusterVisibilityTracker {
    node_count: usize,
    ema_alpha: f32,
    ema_alpha_slow: f32,
    clusters: std::collections::HashMap<u32, ClusterVisibilityState>,
    pub shadow_rays_cast: u64,
    pub shadow_rays_visible: u64,
    pub shadow_rays_occluded: u64,
}

impl LightClusterVisibilityTracker {
    /// Create a new dual-timescale visibility tracker matching `tree.nodes.len()`.
    #[must_use]
    pub fn new(tree: &LightTree, ema_alpha: f32) -> Self {
        let fast = ema_alpha.clamp(0.01, 0.95);
        let slow = (fast * 0.5).clamp(0.01, 0.5);
        Self {
            node_count: tree.nodes.len(),
            ema_alpha: fast,
            ema_alpha_slow: slow,
            clusters: std::collections::HashMap::new(),
            shadow_rays_cast: 0,
            shadow_rays_visible: 0,
            shadow_rays_occluded: 0,
        }
    }

    /// Quantize a world-space shading position into a deterministic spatial cluster ID.
    #[inline]
    #[must_use]
    pub fn cluster_id_for_pos(pos: Vec3, cell_size: f32) -> u32 {
        let cs = cell_size.max(0.05);
        let ix = (pos.x / cs).floor() as i32;
        let iy = (pos.y / cs).floor() as i32;
        let iz = (pos.z / cs).floor() as i32;
        let mut h = (ix as u32).wrapping_mul(73_856_093);
        h ^= (iy as u32).wrapping_mul(19_349_663);
        h ^= (iz as u32).wrapping_mul(83_492_791);
        h
    }

    /// Reset telemetry counters without erasing learned per-cluster visibility factors.
    pub fn reset_stats(&mut self) {
        self.shadow_rays_cast = 0;
        self.shadow_rays_visible = 0;
        self.shadow_rays_occluded = 0;
    }

    /// Invalidate learned visibility for a scene event (e.g. door opened, wall broken, light
    /// toggled). Resets both `vis_fast` and `vis_slow` of the affected cluster (or all clusters
    /// when `cluster_id` is `None`) to the neutral optimistic prior
    /// [`LIGHT_CLUSTER_EVENT_RESET_VISIBILITY`] (`0.5`) so importance sampling recovers in 1 frame.
    pub fn invalidate_for_event(&mut self, cluster_id: Option<u32>) {
        match cluster_id {
            Some(id) => {
                if let Some(state) = self.clusters.get_mut(&id) {
                    state.reset_to(LIGHT_CLUSTER_EVENT_RESET_VISIBILITY);
                }
            }
            None => {
                for state in self.clusters.values_mut() {
                    state.reset_to(LIGHT_CLUSTER_EVENT_RESET_VISIBILITY);
                }
            }
        }
    }

    /// Number of spatial shading clusters currently tracked.
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    /// Export all tracked `(cluster_id, node_idx)` dual-timescale visibility records in
    /// deterministic `(cluster_id, node_idx)` order for direct GPU storage-buffer upload.
    #[must_use]
    pub fn export_gpu_entries(&self) -> Vec<GpuClusterVisibilityEntry> {
        let mut cluster_ids: Vec<u32> = self.clusters.keys().copied().collect();
        cluster_ids.sort_unstable();
        let mut entries = Vec::with_capacity(cluster_ids.len() * self.node_count);
        for cluster_id in cluster_ids {
            if let Some(state) = self.clusters.get(&cluster_id) {
                let len = state.vis_fast.len().min(state.vis_slow.len());
                for node_idx in 0..len {
                    entries.push(GpuClusterVisibilityEntry {
                        cluster_id,
                        node_idx: node_idx as u32,
                        vis_fast: state.vis_fast[node_idx].clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0),
                        vis_slow: state.vis_slow[node_idx].clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0),
                    });
                }
            }
        }
        entries
    }

    /// Fraction of recorded shadow rays that were occluded (`wasted`).
    #[must_use]
    pub fn wasted_ray_fraction(&self) -> f64 {
        if self.shadow_rays_cast == 0 {
            0.0
        } else {
            self.shadow_rays_occluded as f64 / self.shadow_rays_cast as f64
        }
    }

    /// Query fast-timescale visibility EMA `[0.05, 1.0]` for `(cluster_id, heap_idx)`.
    #[inline]
    #[must_use]
    pub fn node_visibility_fast(&self, cluster_id: u32, heap_idx: usize) -> f32 {
        self.clusters
            .get(&cluster_id)
            .and_then(|s| s.vis_fast.get(heap_idx))
            .copied()
            .unwrap_or(1.0)
            .clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0)
    }

    /// Query slow-timescale visibility EMA `[0.05, 1.0]` for `(cluster_id, heap_idx)`.
    #[inline]
    #[must_use]
    pub fn node_visibility_slow(&self, cluster_id: u32, heap_idx: usize) -> f32 {
        self.clusters
            .get(&cluster_id)
            .and_then(|s| s.vis_slow.get(heap_idx))
            .copied()
            .unwrap_or(1.0)
            .clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0)
    }

    /// Query learned dual-timescale visibility factor `[0.05, 1.0]` for `(cluster_id, heap_idx)`.
    /// Unseen clusters return `1.0` (optimistic prior).
    #[inline]
    #[must_use]
    pub fn node_visibility(&self, cluster_id: u32, heap_idx: usize) -> f32 {
        self.clusters
            .get(&cluster_id)
            .map(|s| s.combined(heap_idx))
            .unwrap_or(1.0)
            .clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0)
    }

    /// Update leaf dual-timescale visibility EMAs from a real shadow-ray outcome and propagate
    /// bottom-up to root via power-weighted child averages.
    pub fn record_shadow_ray(
        &mut self,
        cluster_id: u32,
        tree: &LightTree,
        light_slot: u32,
        visible: bool,
    ) {
        self.shadow_rays_cast += 1;
        if visible {
            self.shadow_rays_visible += 1;
        } else {
            self.shadow_rays_occluded += 1;
        }
        let Some(&heap_idx_u32) = tree.orig_to_heap_idx.get(light_slot as usize) else {
            return;
        };
        let mut heap_idx = heap_idx_u32 as usize;
        let expected_nodes = tree.nodes.len();
        if heap_idx == 0 || heap_idx >= expected_nodes {
            return;
        }
        if self.node_count != expected_nodes {
            self.node_count = expected_nodes;
            self.clusters.clear();
        }
        let state = self
            .clusters
            .entry(cluster_id)
            .or_insert_with(|| ClusterVisibilityState::new(expected_nodes, 1.0_f32));
        let target = if visible { 1.0_f32 } else { 0.0_f32 };
        let prev_fast = state.vis_fast[heap_idx];
        let prev_slow = state.vis_slow[heap_idx];
        state.vis_fast[heap_idx] = (prev_fast * (1.0 - self.ema_alpha) + target * self.ema_alpha)
            .clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0);
        state.vis_slow[heap_idx] = (prev_slow * (1.0 - self.ema_alpha_slow)
            + target * self.ema_alpha_slow)
            .clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0);

        // Propagate power-weighted visibility factors bottom-up to the root (heap_idx = 1).
        while heap_idx > 1 {
            heap_idx >>= 1;
            let left = heap_idx * 2;
            let right = left + 1;
            let p_l = tree.nodes[left].bounds_min_power[3].max(0.0);
            let p_r = tree.nodes[right].bounds_min_power[3].max(0.0);
            let p_sum = p_l + p_r;
            let (merged_fast, merged_slow) = if p_sum > 1e-12 {
                (
                    (p_l * state.vis_fast[left] + p_r * state.vis_fast[right]) / p_sum,
                    (p_l * state.vis_slow[left] + p_r * state.vis_slow[right]) / p_sum,
                )
            } else {
                (
                    0.5 * (state.vis_fast[left] + state.vis_fast[right]),
                    0.5 * (state.vis_slow[left] + state.vis_slow[right]),
                )
            };
            state.vis_fast[heap_idx] = merged_fast.clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0);
            state.vis_slow[heap_idx] = merged_slow.clamp(LIGHT_CLUSTER_MIN_VISIBILITY, 1.0);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct LightTreeBuildUniforms {
    /// `x` = active light count, `y` = padded leaf capacity (power of 2),
    /// `z` = current level start index (for `Levels` pass), `w` = current level count.
    params: [u32; 4],
}

/// WGSL compute shader initializing the padded binary-heap `Leaves` in Morton-sorted order.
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

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>) {
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    if (idx == 0u) {
        nodes[0] = LightTreeNode(
            vec4<f32>(1e30, 1e30, 1e30, 0.0),
            vec4<f32>(-1e30, -1e30, -1e30, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, -1.0),
            vec4<u32>(0xFFFFFFFFu, 0u, 0u, 0u),
        );
    }
    let active_count = u.params.x;
    let leaf_cap = u.params.y;
    if (idx >= leaf_cap) {
        return;
    }
    let heap_idx = leaf_cap + idx;
    if (idx >= active_count) {
        nodes[heap_idx] = LightTreeNode(
            vec4<f32>(1e30, 1e30, 1e30, 0.0),
            vec4<f32>(-1e30, -1e30, -1e30, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, -1.0),
            vec4<u32>(0xFFFFFFFFu, 0u, 0u, heap_idx),
        );
        return;
    }
    let orig_slot = morton_to_orig[idx];
    let light = lights[orig_slot];
    let luma = max(
        0.2126 * light.color_power.x + 0.7152 * light.color_power.y + 0.0722 * light.color_power.z,
        0.0
    );
    let power = select(luma, light.color_power.w, light.color_power.w > 0.0);
    let r = max(light.pos_radius.w, 0.01);
    let p = light.pos_radius.xyz;
    let kind = u32(round(light.dir_kind.w));
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), normalize(light.dir_kind.xyz), length(light.dir_kind.xyz) > 1e-5);
    let cos_theta_o = select(-1.0, 1.0, kind == 2u || kind == 3u);
    let cos_theta_e = select(-1.0, 0.0, kind == 3u);
    nodes[heap_idx] = LightTreeNode(
        vec4<f32>(p - vec3<f32>(r), power),
        vec4<f32>(p + vec3<f32>(r), cos_theta_o),
        vec4<f32>(axis, cos_theta_e),
        vec4<u32>(orig_slot, morton_codes[idx], 1u, heap_idx),
    );
}
"#;

/// WGSL compute shader reducing internal binary-heap `Levels` bottom-up (`i = level_start + idx`).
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

    let p_l = left.bounds_min_power.w;
    let p_r = right.bounds_min_power.w;
    let total_p = p_l + p_r;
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
        out_n.node_meta.x = 0xFFFFFFFFu;
        out_n.node_meta.w = heap_idx;
        nodes[heap_idx] = out_n;
        return;
    }
    if (right.node_meta.z == 0u) {
        var out_n = left;
        out_n.node_meta.x = 0xFFFFFFFFu;
        out_n.node_meta.w = heap_idx;
        nodes[heap_idx] = out_n;
        return;
    }

    let bmin = min(left.bounds_min_power.xyz, right.bounds_min_power.xyz);
    let bmax = max(left.bounds_max_theta_o.xyz, right.bounds_max_theta_o.xyz);
    let axis_sum = left.cone_axis_theta_e.xyz * p_l + right.cone_axis_theta_e.xyz * p_r;
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), normalize(axis_sum), length(axis_sum) > 1e-6);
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

fn eval_light_node_importance(node: LightTreeNode, shading_pos: vec3<f32>, shading_normal: vec3<f32>) -> f32 {
    let p = node.bounds_min_power.w;
    if (p <= 0.0 || node.node_meta.z == 0u) {
        return 0.0;
    }
    let bmin = node.bounds_min_power.xyz;
    let bmax = node.bounds_max_theta_o.xyz;
    let center = 0.5 * (bmin + bmax);
    let half_ext = 0.5 * max(bmax - bmin, vec3<f32>(0.0));
    let r2 = dot(half_ext, half_ext);
    let diff = center - shading_pos;
    let d2 = max(dot(diff, diff), max(0.25 * r2, 1e-3));
    let dir = diff / sqrt(d2);
    let radius = sqrt(r2);
    let sin_bound = clamp(radius / sqrt(d2), 0.0, 1.0);
    let cos_i = max(dot(shading_normal, dir) + sin_bound, 0.05);
    return (p * cos_i) / d2;
}
"#;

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
            let power = compute_light_power(light, None);
            let r = light.pos_radius[3].max(0.01);
            let p = Vec3::new(
                light.pos_radius[0],
                light.pos_radius[1],
                light.pos_radius[2],
            );
            let kind = light.dir_kind[3].round() as u32;
            let raw_dir = Vec3::new(light.dir_kind[0], light.dir_kind[1], light.dir_kind[2]);
            let axis = if raw_dir.length() > 1e-5 {
                raw_dir.normalize()
            } else {
                Vec3::NEG_Y
            };
            let cos_theta_o = if kind == 2 || kind == 3 { 1.0 } else { -1.0 };
            let cos_theta_e = if kind == 3 { 0.0 } else { -1.0 };

            tree.nodes[heap_idx] = LightTreeNode {
                bounds_min_power: [p.x - r, p.y - r, p.z - r, power],
                bounds_max_theta_o: [p.x + r, p.y + r, p.z + r, cos_theta_o],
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

    /// Build `LightTree` on GPU via `WGSL_LIGHT_TREE_LEAVES_COMPUTE` + `WGSL_LIGHT_TREE_LEVELS_COMPUTE`,
    /// reading back the built binary heap nodes (falls back cleanly to CPU if driverless).
    pub fn build_gpu(render_device: &WgpuRenderDevice, lights: &[RaysHouseLight]) -> (Self, bool) {
        let mut tree = Self::prepare_morton_and_cdf(lights);
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return (Self::build_cpu(lights), false);
        };
        if lights.is_empty() {
            return (Self::build_cpu(lights), true);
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

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv().ok().and_then(|r| r.ok()).is_some()
            && let Ok(mapped) = slice.get_mapped_range()
        {
            let gpu_nodes: &[LightTreeNode] = bytemuck::cast_slice(&mapped);
            tree.nodes = gpu_nodes.to_vec();
            drop(mapped);
            readback_buf.unmap();
            (tree, true)
        } else {
            (Self::build_cpu(lights), false)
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
        let mut powers = Vec::with_capacity(active_light_count);
        let mut total_power = 0.0f32;
        for l in lights {
            let p = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            bmin = bmin.min(p);
            bmax = bmax.max(p);
            let pw = compute_light_power(l, None);
            powers.push(pw);
            total_power += pw;
        }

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
        let mut accum = 0.0f32;
        let denom = if total_power > 0.0 {
            total_power
        } else {
            active_light_count as f32
        };
        for &pw in &powers {
            let w = if total_power > 0.0 { pw } else { 1.0 };
            let pdf = w / denom;
            accum += pdf;
            power_pdfs.push(pdf);
            power_cdf.push(accum);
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
            total_power,
        }
    }

    /// Evaluate importance weight for a heap node relative to `(shading_pos, shading_normal)`.
    #[inline]
    #[must_use]
    pub fn node_importance(node: &LightTreeNode, shading_pos: Vec3, shading_normal: Vec3) -> f32 {
        let p = node.bounds_min_power[3];
        if p <= 0.0 || node.meta[2] == 0 {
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
        let center = 0.5 * (bmin + bmax);
        let half_ext = 0.5 * (bmax - bmin).max(Vec3::ZERO);
        let r2 = half_ext.length_squared();
        let diff = center - shading_pos;
        let d2 = diff.length_squared().max(0.25 * r2).max(1e-3);
        let d = d2.sqrt();
        let dir = diff / d;
        let sin_bound = (r2.sqrt() / d).clamp(0.0, 1.0);
        let cos_i = (shading_normal.dot(dir) + sin_bound).max(0.05);
        (p * cos_i) / d2
    }

    /// Evaluate cone- and BRDF-aware importance weight for a heap node relative to
    /// `(shading_pos, shading_normal, view_dir, roughness)`.
    ///
    /// Incorporates:
    /// - Emitter orientation cone attenuation (`cone_axis_theta_e` / `bounds_max_theta_o[3]`),
    ///   suppressing back-facing spotlight/area nodes down to a safe `0.02` floor rather than zero.
    /// - Roughness-scaled GGX specular bias blended with the cosine diffuse bound so glossy
    ///   surfaces prioritize lights aligned with the reflection/half-vector.
    #[inline]
    #[must_use]
    pub fn node_importance_brdf_cone(
        node: &LightTreeNode,
        shading_pos: Vec3,
        shading_normal: Vec3,
        view_dir: Vec3,
        roughness: f32,
    ) -> f32 {
        let p = node.bounds_min_power[3];
        if p <= 0.0 || node.meta[2] == 0 {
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
        let center = 0.5 * (bmin + bmax);
        let half_ext = 0.5 * (bmax - bmin).max(Vec3::ZERO);
        let r2 = half_ext.length_squared();
        let diff = center - shading_pos;
        let d2 = diff.length_squared().max(0.25 * r2).max(1e-3);
        let d = d2.sqrt();
        let dir = diff / d;
        let sin_bound = (r2.sqrt() / d).clamp(0.0, 1.0);
        let cos_i = (shading_normal.dot(dir) + sin_bound).max(0.05);

        // Emission-cone attenuation with bounding-sphere angular slack and safe floor.
        let cos_to = node.bounds_max_theta_o[3].clamp(-1.0, 1.0);
        let cos_te = node.cone_axis_theta_e[3].clamp(-1.0, 1.0);
        let cone_weight = if cos_to <= -0.99 && cos_te <= -0.99 {
            1.0
        } else {
            let axis = Vec3::new(
                node.cone_axis_theta_e[0],
                node.cone_axis_theta_e[1],
                node.cone_axis_theta_e[2],
            )
            .normalize_or(Vec3::NEG_Y);
            let l_to_p = -dir;
            let theta_o = cos_to.acos();
            let theta_e = cos_te.acos();
            let theta_emit = axis.dot(l_to_p).clamp(-1.0, 1.0).acos();
            let theta_u = sin_bound.asin();
            let eff_angle = (theta_emit - theta_o - theta_u).max(0.0);
            if eff_angle >= theta_e {
                0.02
            } else {
                eff_angle.cos().max(0.02)
            }
        };

        // Roughness-scaled GGX specular bias blended with the cosine diffuse term.
        let r = roughness.clamp(0.04, 1.0);
        let glossy_weight = (1.0 - r).clamp(0.0, 1.0);
        let alpha = r * r;
        let a2 = alpha * alpha;
        let v = view_dir.normalize_or(shading_normal);
        let h = (v + dir).normalize_or(shading_normal);
        let ndh = shading_normal.dot(h).clamp(0.0, 1.0);
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let ggx_term = (a2 / (PI * denom * denom).max(1e-5)).min(8.0);
        let brdf_weight = (cos_i + glossy_weight * 0.35 * ggx_term).max(0.05);

        (p * brdf_weight * cone_weight) / d2
    }

    /// Sample a light using the power-weighted CDF baseline (`u in [0, 1)`).
    #[must_use]
    pub fn sample_power_cdf(&self, u: f32) -> Option<LightTreeSample> {
        if self.active_light_count == 0 {
            return None;
        }
        let u_clamped = u.clamp(0.0, 0.999_999_9);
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
        if self.active_light_count == 0 || self.nodes.len() < 2 {
            return None;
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
        if self.active_light_count == 0 {
            return None;
        }
        let u_clamped = u.clamp(0.0, 0.999_999_9);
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

    /// Traverse the binary heap weighted by spatial importance × per-cluster EMA visibility factor.
    #[must_use]
    pub fn sample_tree_occlusion_guided(
        &self,
        tracker: &LightClusterVisibilityTracker,
        cluster_id: u32,
        shading_pos: Vec3,
        shading_normal: Vec3,
        mut u: f32,
    ) -> Option<(u32, f32)> {
        if self.active_light_count == 0 || self.nodes.len() < 2 {
            return None;
        }
        let mut node_idx = 1usize;
        let mut tree_pdf = 1.0f32;
        while node_idx < self.leaf_capacity {
            let left_idx = node_idx * 2;
            let right_idx = left_idx + 1;
            let imp_l = Self::node_importance(&self.nodes[left_idx], shading_pos, shading_normal)
                * tracker.node_visibility(cluster_id, left_idx);
            let imp_r = Self::node_importance(&self.nodes[right_idx], shading_pos, shading_normal)
                * tracker.node_visibility(cluster_id, right_idx);
            let sum = imp_l + imp_r;
            if sum <= 0.0 {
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

    /// Exact occlusion-guided spatial tree PDF `p_tree_vis(orig_slot)` for `(cluster_id)`.
    #[must_use]
    pub fn pdf_tree_occlusion_guided(
        &self,
        tracker: &LightClusterVisibilityTracker,
        cluster_id: u32,
        orig_slot: u32,
        shading_pos: Vec3,
        shading_normal: Vec3,
    ) -> f32 {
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
            let imp_l = Self::node_importance(&self.nodes[left_idx], shading_pos, shading_normal)
                * tracker.node_visibility(cluster_id, left_idx);
            let imp_r = Self::node_importance(&self.nodes[right_idx], shading_pos, shading_normal)
                * tracker.node_visibility(cluster_id, right_idx);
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

    /// Sample a light using **occlusion-guided `ReSTIR PG+` traversal** while keeping the exact
    /// `LIGHT_TREE_POWER_SHARE = 0.125` defensive floor so the Monte Carlo estimator stays unbiased.
    #[must_use]
    pub fn sample_light_occlusion_guided(
        &self,
        tracker: &LightClusterVisibilityTracker,
        cluster_id: u32,
        shading_pos: Vec3,
        shading_normal: Vec3,
        u: f32,
    ) -> Option<LightTreeSample> {
        if self.active_light_count == 0 {
            return None;
        }
        let u_clamped = u.clamp(0.0, 0.999_999_9);
        let light_slot = if u_clamped < LIGHT_TREE_POWER_SHARE {
            let u_cdf = (u_clamped / LIGHT_TREE_POWER_SHARE).clamp(0.0, 0.999_999_9);
            self.sample_power_cdf(u_cdf)?.light_slot
        } else {
            let u_tree = ((u_clamped - LIGHT_TREE_POWER_SHARE) / (1.0 - LIGHT_TREE_POWER_SHARE))
                .clamp(0.0, 0.999_999_9);
            self.sample_tree_occlusion_guided(
                tracker,
                cluster_id,
                shading_pos,
                shading_normal,
                u_tree,
            )?
            .0
        };
        let power_pdf = self.power_pdfs[light_slot as usize];
        let tree_pdf = self.pdf_tree_occlusion_guided(
            tracker,
            cluster_id,
            light_slot,
            shading_pos,
            shading_normal,
        );
        let pdf = LIGHT_TREE_POWER_SHARE * power_pdf + (1.0 - LIGHT_TREE_POWER_SHARE) * tree_pdf;
        Some(LightTreeSample {
            light_slot,
            pdf: pdf.max(1e-12),
            tree_pdf,
            power_pdf,
        })
    }

    /// Exact occlusion-guided defensive mixture PDF `0.125 * p_power(slot) + 0.875 * p_tree_vis(slot)`.
    #[must_use]
    pub fn pdf_light_occlusion_guided(
        &self,
        tracker: &LightClusterVisibilityTracker,
        cluster_id: u32,
        light_slot: u32,
        shading_pos: Vec3,
        shading_normal: Vec3,
    ) -> f32 {
        let Some(&power_pdf) = self.power_pdfs.get(light_slot as usize) else {
            return 0.0;
        };
        let tree_pdf = self.pdf_tree_occlusion_guided(
            tracker,
            cluster_id,
            light_slot,
            shading_pos,
            shading_normal,
        );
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
    if left.meta[2] == 0 {
        let mut out = right;
        out.meta[0] = u32::MAX;
        out.meta[3] = heap_idx;
        return out;
    }
    if right.meta[2] == 0 {
        let mut out = left;
        out.meta[0] = u32::MAX;
        out.meta[3] = heap_idx;
        return out;
    }
    let p_l = left.bounds_min_power[3];
    let p_r = right.bounds_min_power[3];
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
    let axis = if axis_sum.length() > 1e-6 {
        axis_sum.normalize()
    } else {
        Vec3::NEG_Y
    };
    LightTreeNode {
        bounds_min_power: [bmin[0], bmin[1], bmin[2], p_l + p_r],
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

    #[test]
    fn occlusion_guided_light_tree_cuts_wasted_rays_and_stays_unbiased() {
        // Interior room at origin with 8 visible local ceiling lamps AND 24 bright exterior
        // lamps hidden behind a solid wall (x > 2.0).
        let mut lights = Vec::new();
        for i in 0..24 {
            lights.push(RaysHouseLight {
                pos_radius: [
                    3.2 + (i % 6) as f32 * 0.3,
                    2.0,
                    (i / 6) as f32 * 0.4 - 0.6,
                    0.1,
                ],
                color_power: [30.0, 28.0, 24.0, 30.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }
        for i in 0..8 {
            lights.push(RaysHouseLight {
                pos_radius: [
                    -0.8 + (i % 4) as f32 * 0.5,
                    2.2,
                    (i / 4) as f32 * 0.5 - 0.25,
                    0.1,
                ],
                color_power: [6.0, 5.5, 4.5, 6.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            });
        }
        let is_visible = |slot: u32| -> bool { lights[slot as usize].pos_radius[0] < 2.0 };

        let tree = LightTree::build_cpu(&lights);
        let pos = Vec3::new(0.0, 0.0, 0.0);
        let nrm = Vec3::Y;
        let cluster = LightClusterVisibilityTracker::cluster_id_for_pos(pos, 1.0);
        let mut tracker = LightClusterVisibilityTracker::new(&tree, 0.25);

        // Warm up tracker with real shadow-ray hit outcomes.
        for _ in 0..24 {
            for slot in 0..lights.len() as u32 {
                tracker.record_shadow_ray(cluster, &tree, slot, is_visible(slot));
            }
        }
        // Verify occluded leaf clamped to floor [0.05, 1.0] and visible leaf stayed ~1.0.
        let occ_vis = tracker.node_visibility(cluster, tree.orig_to_heap_idx[0] as usize);
        let vis_vis = tracker.node_visibility(cluster, tree.orig_to_heap_idx[24] as usize);
        assert!(
            (LIGHT_CLUSTER_MIN_VISIBILITY..=0.06).contains(&occ_vis),
            "occluded leaf visibility should converge to floor 0.05, got {occ_vis}"
        );
        assert!(
            vis_vis > 0.98,
            "visible leaf should stay near 1.0, got {vis_vis}"
        );

        // Verify occlusion-guided defensive PDFs sum to 1.0 and respect >= 0.125 * p_power floor.
        let pdf_sum: f32 = (0..lights.len() as u32)
            .map(|slot| tree.pdf_light_occlusion_guided(&tracker, cluster, slot, pos, nrm))
            .sum();
        assert!(
            (pdf_sum - 1.0).abs() < 1e-4,
            "occlusion-guided defensive PDFs must sum to 1.0, got {pdf_sum}"
        );
        for slot in 0..lights.len() as u32 {
            let pdf = tree.pdf_light_occlusion_guided(&tracker, cluster, slot, pos, nrm);
            let floor = LIGHT_TREE_POWER_SHARE * tree.power_pdfs[slot as usize];
            assert!(
                pdf + 1e-7 >= floor,
                "slot {slot} pdf {pdf} fell below 0.125 defensive floor {floor}"
            );
        }

        // Exact visible direct irradiance for unbiasedness check.
        let eval_light = |slot: u32| -> f64 {
            let l = &lights[slot as usize];
            let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            let d = lp - pos;
            let d2 = d.length_squared().max(0.05);
            let cos_i = nrm.dot(d / d2.sqrt()).max(0.0) as f64;
            let luma = (0.2126 * l.color_power[0]
                + 0.7152 * l.color_power[1]
                + 0.0722 * l.color_power[2]) as f64;
            (luma * cos_i) / d2 as f64
        };
        let exact_visible: f64 = (0..lights.len() as u32)
            .filter(|&s| is_visible(s))
            .map(eval_light)
            .sum();

        let mut rng = 0xD1B5_4A32_D192_ED03_u64;
        let mut next_u = || -> f32 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let x = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((x >> 40) as f32) / 16_777_216.0
        };

        const N: usize = 4096;
        let mut wasted_base = 0usize;
        let mut wasted_guided = 0usize;
        let mut est_guided_sum = 0.0_f64;

        for _ in 0..N {
            let u = next_u();
            let sb = tree.sample_light_defensive(pos, nrm, u).unwrap();
            if !is_visible(sb.light_slot) {
                wasted_base += 1;
            }
            let sg = tree
                .sample_light_occlusion_guided(&tracker, cluster, pos, nrm, u)
                .unwrap();
            if is_visible(sg.light_slot) {
                est_guided_sum += eval_light(sg.light_slot) / sg.pdf as f64;
            } else {
                wasted_guided += 1;
            }
        }

        let wasted_reduction = wasted_base as f64 / wasted_guided.max(1) as f64;
        let est_guided_mean = est_guided_sum / N as f64;
        let rel_bias = ((est_guided_mean - exact_visible) / exact_visible).abs();
        println!(
            "[ReSTIR PG+ LightTree] wasted occluded rays: base={wasted_base}/{N} ({:.1}%) -> guided={wasted_guided}/{N} ({:.1}%) ({wasted_reduction:.2}x reduction), rel_err={:.3}%",
            100.0 * wasted_base as f64 / N as f64,
            100.0 * wasted_guided as f64 / N as f64,
            100.0 * rel_bias
        );
        assert!(
            wasted_reduction >= 2.0,
            "expected >= 2x reduction in wasted occluded shadow rays, got {wasted_reduction:.2}x (base={wasted_base}, guided={wasted_guided})"
        );
        assert!(
            rel_bias < 0.05,
            "occlusion-guided estimator must remain unbiased: est={est_guided_mean:.4} vs exact={exact_visible:.4} (rel_err={rel_bias:.4})"
        );
    }

    #[test]
    fn dual_timescale_tracker_invalidates_to_neutral_prior_in_one_frame() {
        let lights = make_clustered_lights();
        let tree = LightTree::build_cpu(&lights);
        let cluster_a = 101u32;
        let cluster_b = 202u32;
        let leaf_idx = tree.orig_to_heap_idx[0] as usize;
        let mut tracker = LightClusterVisibilityTracker::new(&tree, 0.25);

        // Drive both clusters down to the occluded floor [0.05, 1.0].
        for _ in 0..24 {
            tracker.record_shadow_ray(cluster_a, &tree, 0, false);
            tracker.record_shadow_ray(cluster_b, &tree, 0, false);
        }
        assert!(tracker.node_visibility(cluster_a, leaf_idx) <= 0.06);
        assert!(tracker.node_visibility(cluster_b, leaf_idx) <= 0.06);

        // Targeted event invalidation resets only cluster_a to neutral 0.5 in 1 frame.
        tracker.invalidate_for_event(Some(cluster_a));
        assert!(
            (tracker.node_visibility(cluster_a, leaf_idx) - LIGHT_CLUSTER_EVENT_RESET_VISIBILITY)
                .abs()
                < 1e-6,
            "cluster_a must reset to 0.5 immediately on event"
        );
        assert!(
            (tracker.node_visibility_fast(cluster_a, leaf_idx)
                - LIGHT_CLUSTER_EVENT_RESET_VISIBILITY)
                .abs()
                < 1e-6
        );
        assert!(
            (tracker.node_visibility_slow(cluster_a, leaf_idx)
                - LIGHT_CLUSTER_EVENT_RESET_VISIBILITY)
                .abs()
                < 1e-6
        );
        assert!(
            tracker.node_visibility(cluster_b, leaf_idx) <= 0.06,
            "untouched cluster_b must keep its learned occluded visibility"
        );

        // Global invalidation resets all remaining clusters to neutral 0.5.
        tracker.invalidate_for_event(None);
        assert!(
            (tracker.node_visibility(cluster_b, leaf_idx) - LIGHT_CLUSTER_EVENT_RESET_VISIBILITY)
                .abs()
                < 1e-6,
            "global invalidation must reset cluster_b to 0.5 immediately"
        );

        // Verify fast timescale leads slow timescale on a sudden unocclusion step.
        tracker.record_shadow_ray(cluster_a, &tree, 0, true);
        let fast = tracker.node_visibility_fast(cluster_a, leaf_idx);
        let slow = tracker.node_visibility_slow(cluster_a, leaf_idx);
        assert!(
            fast > slow,
            "fast EMA ({fast}) must respond faster than slow EMA ({slow}) on visibility change"
        );
    }

    #[test]
    fn brdf_cone_importance_suppresses_backfacing_spotlight_and_keeps_floor() {
        let spot_node = LightTreeNode {
            bounds_min_power: [-0.1, 1.9, -0.1, 100.0],
            bounds_max_theta_o: [0.1, 2.1, 0.1, 1.0],
            cone_axis_theta_e: [0.0, -1.0, 0.0, -1.0], // pointing straight down (-Y)
            meta: [0, 0, 1, 1],
        };

        // Shading point directly in front of the spotlight (below it).
        let front_imp = LightTree::node_importance_brdf_cone(
            &spot_node,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::new(0.0, 1.0, 0.0),
            0.5,
        );
        // Shading point directly behind the spotlight (above it).
        let back_imp = LightTree::node_importance_brdf_cone(
            &spot_node,
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::NEG_Y,
            Vec3::new(0.0, -1.0, 0.0),
            0.5,
        );
        assert!(
            back_imp > 0.0 && back_imp.is_finite(),
            "back-facing spotlight importance must keep positive safe floor, got {back_imp}"
        );
        assert!(
            front_imp > back_imp * 20.0,
            "expected strong cone suppression behind spotlight: front={front_imp} back={back_imp}"
        );

        // On a glossy surface, grazing reflection-aligned light outweighs off-axis light.
        let glossy_aligned = LightTree::node_importance_brdf_cone(
            &spot_node,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::new(0.0, 1.0, 0.0),
            0.12,
        );
        let glossy_off_axis = LightTree::node_importance_brdf_cone(
            &spot_node,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::new(0.95, 0.31, 0.0).normalize(),
            0.12,
        );
        assert!(
            glossy_aligned > glossy_off_axis,
            "glossy BRDF bias should favor half-vector-aligned lights: aligned={glossy_aligned} off={glossy_off_axis}"
        );
    }

    #[test]
    fn gpu_cluster_visibility_export_preserves_dual_timescale_state() {
        assert_eq!(std::mem::size_of::<GpuClusterVisibilityEntry>(), 16);

        let lights = make_clustered_lights();
        let tree = LightTree::build_cpu(&lights);
        let mut tracker = LightClusterVisibilityTracker::new(&tree, 0.30);

        // Empty tracker exports no entries.
        assert!(tracker.export_gpu_entries().is_empty());

        let cluster_a = 42u32;
        let cluster_b = 7u32;
        let leaf_idx = tree.orig_to_heap_idx[0] as usize;

        // Drive cluster_a occluded, then step visible once so vis_fast > vis_slow.
        for _ in 0..16 {
            tracker.record_shadow_ray(cluster_a, &tree, 0, false);
        }
        tracker.record_shadow_ray(cluster_a, &tree, 0, true);
        // Keep cluster_b visible.
        tracker.record_shadow_ray(cluster_b, &tree, 0, true);

        let entries = tracker.export_gpu_entries();
        assert_eq!(entries.len(), 2 * tree.nodes.len());

        // Verify deterministic ascending (cluster_id, node_idx) ordering.
        for w in entries.windows(2) {
            assert!(
                (w[0].cluster_id, w[0].node_idx) < (w[1].cluster_id, w[1].node_idx),
                "exported entries must be strictly sorted by (cluster_id, node_idx)"
            );
        }

        // Verify exact preservation of dual-timescale fast & slow visibility state.
        let mut saw_a_leaf = false;
        let mut saw_b_leaf = false;
        for entry in &entries {
            let expected_fast =
                tracker.node_visibility_fast(entry.cluster_id, entry.node_idx as usize);
            let expected_slow =
                tracker.node_visibility_slow(entry.cluster_id, entry.node_idx as usize);
            assert!(
                (entry.vis_fast - expected_fast).abs() < 1e-6,
                "vis_fast mismatch for cluster {} node {}",
                entry.cluster_id,
                entry.node_idx
            );
            assert!(
                (entry.vis_slow - expected_slow).abs() < 1e-6,
                "vis_slow mismatch for cluster {} node {}",
                entry.cluster_id,
                entry.node_idx
            );
            if entry.cluster_id == cluster_a && entry.node_idx as usize == leaf_idx {
                assert!(
                    entry.vis_fast > entry.vis_slow,
                    "expected fast EMA ({}) > slow EMA ({}) after unocclusion step",
                    entry.vis_fast,
                    entry.vis_slow
                );
                saw_a_leaf = true;
            }
            if entry.cluster_id == cluster_b && entry.node_idx as usize == leaf_idx {
                assert!(entry.vis_fast > 0.99 && entry.vis_slow > 0.99);
                saw_b_leaf = true;
            }
        }
        assert!(saw_a_leaf && saw_b_leaf);

        // Verify zero-copy GPU storage buffer byte cast roundtrip.
        let raw_bytes: &[u8] = bytemuck::cast_slice(&entries);
        assert_eq!(raw_bytes.len(), entries.len() * 16);
        let roundtrip: &[GpuClusterVisibilityEntry] = bytemuck::cast_slice(raw_bytes);
        assert_eq!(roundtrip, entries.as_slice());
    }

    #[test]
    fn gate2_bench_dual_timescale_visibility_and_brdf_cone() {
        use core::hint::black_box;
        use std::time::Instant;

        const TOTAL_EVALS: usize = 50_000;
        const BATCHES: usize = 50;
        const EVALS_PER_BATCH: usize = TOTAL_EVALS / BATCHES;
        const EXPORT_ITERS: usize = 40;

        let lights = make_clustered_lights();
        let tree = LightTree::build_cpu(&lights);
        let mut tracker = LightClusterVisibilityTracker::new(&tree, 0.25);

        // Populate multiple clusters to exercise dual-timescale tracking + GPU export.
        for c in 0..8u32 {
            for slot in 0..lights.len() as u32 {
                tracker.record_shadow_ray(c, &tree, slot, (slot + c) % 3 != 0);
            }
        }

        let pos = Vec3::new(0.25, 0.0, -0.15);
        let normal = Vec3::Y;
        let view_dir = Vec3::new(0.3, 0.9, 0.3).normalize();
        let node_count = tree.nodes.len();

        let mut cone_batch_us = Vec::with_capacity(BATCHES);
        let mut acc = 0.0_f32;
        let t_cone_all = Instant::now();
        for b in 0..BATCHES {
            let t0 = Instant::now();
            let base = b * EVALS_PER_BATCH;
            for i in 0..EVALS_PER_BATCH {
                let idx = (base + i) % node_count;
                let node = black_box(&tree.nodes[idx]);
                let roughness = black_box(0.08 + ((idx % 10) as f32) * 0.09);
                acc += LightTree::node_importance_brdf_cone(
                    node,
                    black_box(pos),
                    black_box(normal),
                    black_box(view_dir),
                    roughness,
                );
            }
            cone_batch_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
        }
        let cone_total_s = t_cone_all.elapsed().as_secs_f64();
        let _ = black_box(acc);

        let mut export_us = Vec::with_capacity(EXPORT_ITERS);
        let mut exported_entries = 0usize;
        for _ in 0..EXPORT_ITERS {
            let t0 = Instant::now();
            let entries = black_box(tracker.export_gpu_entries());
            export_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
            exported_entries = entries.len();
        }

        cone_batch_us.sort_by(f64::total_cmp);
        export_us.sort_by(f64::total_cmp);
        let cone_p99 = ((BATCHES * 99) / 100).min(BATCHES - 1);
        let exp_p99 = ((EXPORT_ITERS * 99) / 100).min(EXPORT_ITERS - 1);
        let mnodes_s = (TOTAL_EVALS as f64 / cone_total_s.max(1e-9)) / 1e6;

        println!(
            "[Gate2 light_tree] brdf_cone({TOTAL_EVALS}): {mnodes_s:.2} Mnodes/s batch(min/p50/p99)={:.2}/{:.2}/{:.2} us | export_gpu_entries({exported_entries} entries): min/p50/p99={:.2}/{:.2}/{:.2} us",
            cone_batch_us[0],
            cone_batch_us[BATCHES / 2],
            cone_batch_us[cone_p99],
            export_us[0],
            export_us[EXPORT_ITERS / 2],
            export_us[exp_p99],
        );

        assert!(acc.is_finite() && acc > 0.0);
        assert_eq!(exported_entries, 8 * tree.nodes.len());
    }
}
