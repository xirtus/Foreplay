// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! S-Rivers, macro hydraulic geometry (Génevaux / Cordonnier), Howard & Knutson (1984) /
//! `meanderpy` planform migration with oxbow neck cutoffs, alluvial migration band masks,
//! asymmetric cut-bank / point-bar cross-section carving, and WGSL compute shaders.

use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};
use foreplay_core::pcg_biome_assemblies::{RiverSegmentKind, RiverTerrainCarveSample};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField};

/// Standard Howard & Knutson (1984) local curvature weight (`\Omega = -1.0`).
const HK_OMEGA: f32 = -1.0;
/// Standard Howard & Knutson (1984) upstream curvature memory weight (`\Gamma = 2.5`).
const HK_GAMMA: f32 = 2.5;
/// Reference drainage area (`10,000 m^2` = 1 ha) anchoring `base_discharge` in `Q \propto A^{0.5}`.
const REFERENCE_DRAINAGE_AREA_M2: f32 = 10_000.0;
/// Leopold & Maddock downstream width coefficient `w = k_w * Q^{0.5}`.
const HYDRAULIC_WIDTH_COEFF: f32 = 2.6;
/// Leopold & Maddock downstream depth coefficient `D = k_d * depth_scale * Q^{0.4}`.
const HYDRAULIC_DEPTH_COEFF: f32 = 0.45;

/// Configuration for Howard & Knutson S-River meander evolution and asymmetric bed carving.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SRiverConfig {
    /// World-space XZ guide polyline / control spline from upstream headwater to outlet.
    pub guide_spline: Vec<Vec2>,
    /// Reference upstream discharge (`m^3/s`) at `REFERENCE_DRAINAGE_AREA_M2`.
    pub base_discharge: f32,
    /// Number of Howard & Knutson planform migration steps.
    pub meander_steps: u32,
    /// Lateral migration rate scale (`>= 0.0`).
    pub migration_rate: f32,
    /// Exponential upstream curvature decay constant `\alpha` (`1 / meters`).
    pub curvature_decay_alpha: f32,
    /// Neck cutoff distance threshold as a multiple of local channel width (typically `1.5`).
    pub cutoff_distance_mult: f32,
    /// Multiplier applied to hydraulic-geometry channel depth `D \propto Q^{0.4}`.
    pub channel_depth_scale: f32,
    /// Nominal bank slope ratio (`rise / run`, e.g. `0.45`) modulated by bend asymmetry.
    pub bank_slope: f32,
}

impl Default for SRiverConfig {
    fn default() -> Self {
        Self {
            guide_spline: vec![
                Vec2::new(32.0, 256.0),
                Vec2::new(160.0, 272.0),
                Vec2::new(352.0, 240.0),
                Vec2::new(480.0, 256.0),
            ],
            base_discharge: 25.0,
            meander_steps: 40,
            migration_rate: 1.25,
            curvature_decay_alpha: 0.025,
            cutoff_distance_mult: 1.5,
            channel_depth_scale: 1.4,
            bank_slope: 0.45,
        }
    }
}

/// Génevaux / Cordonnier macro hydraulic geometry at a river station.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HydraulicGeometry {
    /// Upstream contributing drainage area `A` in `m^2`.
    pub drainage_area_m2: f32,
    /// Discharge `Q \propto A^{0.5}` in `m^3/s`.
    pub discharge_m3ps: f32,
    /// Bankfull wetted channel width `w \propto Q^{0.5}` in meters.
    pub width_m: f32,
    /// Bankfull thalweg depth `D \propto Q^{0.4}` in meters.
    pub depth_m: f32,
}

/// Sampled centerline station produced by [`simulate_meander_planform`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeanderStation {
    /// World-space XZ centerline position.
    pub pos: Vec2,
    /// Unit downstream tangent vector.
    pub tangent: Vec2,
    /// Unit left lateral normal `(-tangent.y, tangent.x)`.
    pub normal: Vec2,
    /// Cumulative downstream arc length `s` in meters.
    pub arc_length_s: f32,
    /// Local signed Menger curvature `R_0(s)` in `1 / meters`.
    pub curvature_r0: f32,
    /// Howard & Knutson weighted migration curvature `R_1(s)` in `1 / meters`.
    pub weighted_migration_r1: f32,
    /// Hydraulic geometry `(A, Q, w, D)` at this station.
    pub hydraulic: HydraulicGeometry,
    /// Smoothed monotonic water surface elevation in meters.
    pub water_surface_y: f32,
    /// Downward longitudinal water surface slope `-dY/ds` (`>= 0`).
    pub longitudinal_slope: f32,
}

/// Output of the Howard & Knutson / `meanderpy` planform migration stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeanderSimulationResult {
    /// Final active centerline after migration and any neck cutoffs.
    pub active_centerline: Vec<Vec2>,
    /// Resampled stations along `active_centerline` with curvature and hydraulic geometry.
    pub stations: Vec<MeanderStation>,
    /// Severed paleochannel oxbow loops recorded at every neck cutoff event.
    pub oxbow_loops: Vec<Vec<Vec2>>,
    /// Every historical centerline snapshot across `[0..=meander_steps]` for alluvial band masking.
    pub alluvial_history: Vec<Vec<Vec2>>,
}

/// Complete fluvial carving and hydrological field synthesis output from [`carve_s_river`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SRiverOutput {
    /// Terrain heightfield after asymmetric cut-bank/point-bar carving and oxbow depression.
    pub height: HeightField,
    /// Per-cell 2D water velocity `(vx, vz)` combining tangential channel flow and bank runoff.
    pub flow_velocity: Vec<Vec2>,
    /// Normalized `[0, 1]` active wetted channel mask (`"river_mask"`).
    pub river_mask: MaskField,
    /// Normalized `[0, 1]` severed oxbow lake / paleochannel mask (`"oxbow_mask"`).
    pub oxbow_mask: MaskField,
    /// Normalized `[0, 1]` Channel Migration Band / alluvial floodplain mask (`"alluvial_band_mask"`).
    pub alluvial_band_mask: MaskField,
    /// Normalized `[0, 1]` saturated bank & riparian moisture mask (`"wet_bank_mask"`).
    pub wet_bank_mask: MaskField,
    /// Severed oxbow horseshoe polylines recorded during neck cutoffs.
    pub oxbow_loops: Vec<Vec<Vec2>>,
    /// Historical river centerlines across migration steps.
    pub alluvial_history: Vec<Vec<Vec2>>,
    /// Final active meander centerline polyline.
    pub centerline: Vec<Vec2>,
    /// Sampled station metadata along the final centerline.
    pub stations: Vec<MeanderStation>,
    /// Per-cell terrain carve metadata aligned row-major with `height` for `foreplay-core` interop.
    pub carve_samples: Vec<RiverTerrainCarveSample>,
}

/// Uniform payload for [`RIVER_FLOW_CARVE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRiverUniforms {
    /// `[width, height, station_count, 0]`
    pub dims: [u32; 4],
    /// `[bounds_min.x, bounds_min.y, cell_size, bank_slope]`
    pub bounds_params: [f32; 4],
    /// `[flow_speed_scale, depth_scale, 0.0, 0.0]`
    pub flow_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuRiverUniforms>() == 48);

/// 48-byte packed GPU station matching `RiverStationGpu` in [`RIVER_FLOW_CARVE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRiverStation {
    /// `[pos.x, pos.y, water_surface_y, arc_length_s]`
    pub pos_water_s: [f32; 4],
    /// `[tangent.x, tangent.y, curvature_r0, width_m]`
    pub tan_curv_width: [f32; 4],
    /// `[depth_m, flow_speed, bank_shoulder_m, segment_kind_u32_as_f32]`
    pub depth_flow_bank: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuRiverStation>() == 48);

/// WGSL compute shader (`cs_river_flow_carve`) performing Möbius-warped asymmetric
/// cut-bank / point-bar river carving, flow velocity synthesis, and riparian masking.
pub const RIVER_FLOW_CARVE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain S-River Asymmetric Carving & Flow Shader
struct RiverUniforms {
    dims: vec4<u32>,
    bounds_params: vec4<f32>,
    flow_params: vec4<f32>,
};

struct RiverStationGpu {
    pos_water_s: vec4<f32>,
    tan_curv_width: vec4<f32>,
    depth_flow_bank: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_river: RiverUniforms;
@group(0) @binding(1) var<storage, read> stations: array<RiverStationGpu>;
@group(0) @binding(2) var<storage, read> src_heights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_heights: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_flow: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> out_masks: array<vec4<f32>>;

fn quintic_smooth(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_river_flow_carve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_river.dims.x;
    let h = u_river.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let h0 = src_heights[idx];
    let station_count = u_river.dims.z;
    if (station_count < 2u) {
        out_heights[idx] = h0;
        out_flow[idx] = vec2<f32>(0.0, 0.0);
        out_masks[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let cell_size = max(u_river.bounds_params.z, 1e-4);
    let bank_slope = max(u_river.bounds_params.w, 0.05);
    let p = u_river.bounds_params.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell_size;

    var best_d2: f32 = 1e30;
    var best_seg: u32 = 0u;
    var best_t: f32 = 0.0;
    for (var i: u32 = 0u; i + 1u < station_count; i = i + 1u) {
        let a = stations[i].pos_water_s.xy;
        let b = stations[i + 1u].pos_water_s.xy;
        let ab = b - a;
        let l2 = dot(ab, ab);
        var t = 0.0;
        if (l2 > 1e-8) {
            t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
        }
        let d = p - (a + ab * t);
        let d2 = dot(d, d);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_seg = i;
            best_t = t;
        }
    }

    let s0 = stations[best_seg];
    let s1 = stations[best_seg + 1u];
    let c_pos = mix(s0.pos_water_s.xy, s1.pos_water_s.xy, best_t);
    let water_y = mix(s0.pos_water_s.z, s1.pos_water_s.z, best_t);
    let tangent_raw = mix(s0.tan_curv_width.xy, s1.tan_curv_width.xy, best_t);
    let t_len = length(tangent_raw);
    let tangent = select(vec2<f32>(1.0, 0.0), tangent_raw / max(t_len, 1e-6), t_len > 1e-6);
    let normal = vec2<f32>(-tangent.y, tangent.x);

    let curv = mix(s0.tan_curv_width.z, s1.tan_curv_width.z, best_t);
    let width = max(mix(s0.tan_curv_width.w, s1.tan_curv_width.w, best_t), 0.5);
    let depth = max(mix(s0.depth_flow_bank.x, s1.depth_flow_bank.x, best_t), 0.05);
    let speed = mix(s0.depth_flow_bank.y, s1.depth_flow_bank.y, best_t);
    let shoulder = max(mix(s0.depth_flow_bank.z, s1.depth_flow_bank.z, best_t), 0.5);

    let signed_d = dot(p - c_pos, normal);
    let half_w = 0.5 * width;
    let abs_d = abs(signed_d);
    let bend = clamp(curv * width, -1.5, 1.5) / 1.5;
    let outward_pol = select(1.0, -1.0, signed_d < 0.0) * (-bend);

    var out_h = h0;
    var vel = vec2<f32>(0.0, 0.0);
    var river_m = 0.0;
    var wet_m = 0.0;

    if (abs_d <= half_w) {
        let u = clamp(signed_d / half_w, -1.0, 1.0);
        let u0 = clamp(-0.45 * bend, -0.65, 0.65);
        let v = clamp((u - u0) / max(1.0 - u0 * u, 1e-4), -1.0, 1.0);
        let prof = clamp(1.0 - v * v, 0.0, 1.0);
        let local_depth = depth * prof;
        out_h = min(water_y - local_depth, h0);
        river_m = clamp(0.25 + 0.75 * prof, 0.0, 1.0);
        wet_m = 1.0;
        vel = tangent * (speed * (0.45 + 0.75 * prof));
    } else {
        let eff_slope = select(
            bank_slope / (1.0 + 0.85 * abs(bend)),
            bank_slope * (1.0 + 0.85 * abs(bend)),
            outward_pol >= 0.0
        );
        let bank_w = max(shoulder, abs(h0 - water_y) / max(eff_slope, 0.08));
        let d_edge = abs_d - half_w;
        if (d_edge < bank_w) {
            let t_b = quintic_smooth(d_edge / max(bank_w, 1e-4));
            let base_bank = mix(water_y, h0, t_b);
            out_h = min(base_bank, h0);
            let wet_decay = 1.0 - quintic_smooth(d_edge / max(shoulder, 1e-4));
            wet_m = clamp(wet_decay * (1.0 + 0.25 * max(-outward_pol, 0.0)), 0.0, 1.0);
            let inward = -sign(signed_d) * normal;
            vel = (inward * 0.6 + tangent * 0.25) * (speed * 0.35 * wet_m);
        }
    }

    out_heights[idx] = out_h;
    out_flow[idx] = vel;
    out_masks[idx] = vec4<f32>(river_m, 0.0, clamp(max(river_m, wet_m), 0.0, 1.0), wet_m);
}
"#;

/// Compute Génevaux / Cordonnier hydraulic geometry from drainage area `A`,
/// `base_discharge`, and `channel_depth_scale`:
/// - `Q \propto A^{0.5}`
/// - `w \propto Q^{0.5}`
/// - `D \propto Q^{0.4}`
#[inline]
#[must_use]
pub fn compute_hydraulic_geometry(
    drainage_area_m2: f32,
    base_discharge: f32,
    channel_depth_scale: f32,
) -> HydraulicGeometry {
    let area = drainage_area_m2.max(1.0);
    let q_base = base_discharge.max(0.01);
    let d_scale = channel_depth_scale.max(0.01);

    let area_ratio = area / REFERENCE_DRAINAGE_AREA_M2;
    let discharge_m3ps = q_base * libm::powf(area_ratio, 0.5);
    let width_m = HYDRAULIC_WIDTH_COEFF * libm::powf(discharge_m3ps, 0.5);
    let depth_m = HYDRAULIC_DEPTH_COEFF * d_scale * libm::powf(discharge_m3ps, 0.4);

    HydraulicGeometry {
        drainage_area_m2: area,
        discharge_m3ps,
        width_m,
        depth_m,
    }
}

/// Compute D8 steepest-descent contributing drainage area (`m^2`) across a [`HeightField`].
#[must_use]
pub fn compute_flow_accumulation(field: &HeightField) -> Vec<f32> {
    let w = field.width as usize;
    let h = field.height as usize;
    let len = w * h;
    if len == 0 {
        return Vec::new();
    }
    let cell_area = field.cell_size * field.cell_size;
    let mut area = vec![cell_area; len];

    let mut order: Vec<usize> = (0..len).collect();
    order.sort_unstable_by(|&a, &b| {
        let ha = field.data[a];
        let hb = field.data[b];
        hb.total_cmp(&ha).then_with(|| a.cmp(&b))
    });

    for idx in order {
        if let Some(receiver) = d8_receiver(field, idx) {
            area[receiver] += area[idx];
        }
    }
    area
}

pub(crate) const D8_OFFSETS: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

/// Select the steepest strictly downhill neighbor. Ties retain the fixed D8 traversal order.
pub(crate) fn d8_receiver(field: &HeightField, index: usize) -> Option<usize> {
    let width = field.width as usize;
    let height = field.height as usize;
    let (x, z) = (index % width, index / width);
    let elevation = field.data[index];
    if !elevation.is_finite() {
        return None;
    }
    let inv_cell = 1.0 / field.cell_size.max(1e-5);
    let inv_diag = inv_cell * std::f32::consts::FRAC_1_SQRT_2;
    let mut best_slope = 0.0_f32;
    let mut receiver = None;
    for (direction, (dx, dz)) in D8_OFFSETS.into_iter().enumerate() {
        let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz)) else {
            continue;
        };
        if nx >= width || nz >= height {
            continue;
        }
        let neighbor = nz * width + nx;
        let neighbor_elevation = field.data[neighbor];
        if !neighbor_elevation.is_finite() || neighbor_elevation >= elevation {
            continue;
        }
        let slope =
            (elevation - neighbor_elevation) * if direction < 4 { inv_cell } else { inv_diag };
        if slope > best_slope {
            best_slope = slope;
            receiver = Some(neighbor);
        }
    }
    receiver
}

/// Resample a 2D polyline uniformly at approximate arc-length `spacing` (preserving endpoints).
#[must_use]
pub fn resample_polyline_uniform(points: &[Vec2], spacing: f32) -> Vec<Vec2> {
    let mut clean: Vec<Vec2> = Vec::with_capacity(points.len());
    for &p in points {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        if clean
            .last()
            .is_none_or(|&prev| (p - prev).length_squared() > 1e-10)
        {
            clean.push(p);
        }
    }
    if clean.len() < 2 {
        return clean;
    }

    let mut cum = Vec::with_capacity(clean.len());
    cum.push(0.0_f32);
    for pair in clean.windows(2) {
        let seg = (pair[1] - pair[0]).length();
        cum.push(cum.last().copied().unwrap_or(0.0) + seg);
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-5 {
        return vec![clean[0], *clean.last().unwrap()];
    }

    let step = spacing.max(1e-3);
    let segments = ((total_len / step).round() as usize).clamp(4, 2048);
    let ds = total_len / segments as f32;

    let mut out = Vec::with_capacity(segments + 1);
    out.push(clean[0]);
    let mut src_idx = 0_usize;
    for k in 1..segments {
        let target_s = k as f32 * ds;
        while src_idx + 1 < clean.len() && cum[src_idx + 1] < target_s {
            src_idx += 1;
        }
        let s0 = cum[src_idx];
        let s1 = cum[(src_idx + 1).min(clean.len() - 1)];
        let span = s1 - s0;
        let t = if span > 1e-7 {
            ((target_s - s0) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p0 = clean[src_idx];
        let p1 = clean[(src_idx + 1).min(clean.len() - 1)];
        out.push(p0.lerp(p1, t));
    }
    out.push(*clean.last().unwrap());
    out
}

/// Evaluate smooth Catmull-Rom guide polyline so coarse user splines gain $C^1$ curvature
/// while an exact straight line remains collinear with zero curvature.
fn evaluate_initial_catmull_rom(guide: &[Vec2], samples_per_span: usize) -> Vec<Vec2> {
    let mut clean: Vec<Vec2> = Vec::with_capacity(guide.len());
    for &p in guide {
        if p.is_finite()
            && clean
                .last()
                .is_none_or(|&prev| (p - prev).length_squared() > 1e-10)
        {
            clean.push(p);
        }
    }
    if clean.len() <= 2 {
        return clean;
    }

    let n = clean.len();
    let mut out = Vec::with_capacity((n - 1) * samples_per_span + 1);
    for i in 0..(n - 1) {
        let p0 = if i == 0 {
            clean[0] * 2.0 - clean[1]
        } else {
            clean[i - 1]
        };
        let p1 = clean[i];
        let p2 = clean[i + 1];
        let p3 = if i + 2 >= n {
            clean[n - 1] * 2.0 - clean[n - 2]
        } else {
            clean[i + 2]
        };
        for s in 0..samples_per_span {
            let t = s as f32 / samples_per_span as f32;
            out.push(catmull_rom_vec2(p0, p1, p2, p3, t));
        }
    }
    out.push(clean[n - 1]);
    out
}

#[inline]
fn catmull_rom_vec2(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((p1 * 2.0)
        + (-p0 + p2) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3)
}

struct PlanformKinematics {
    s: Vec<f32>,
    tangents: Vec<Vec2>,
    normals: Vec<Vec2>,
    r0: Vec<f32>,
    r1: Vec<f32>,
}

/// Compute arc lengths, tangents, normals, local Menger curvature `R_0(s)`, and the
/// Howard & Knutson (1984) downstream-weighted integral `R_1(s)`.
fn compute_planform_kinematics(pts: &[Vec2], alpha: f32) -> PlanformKinematics {
    let n = pts.len();
    let mut s = vec![0.0_f32; n];
    let mut tangents = vec![Vec2::X; n];
    let mut normals = vec![Vec2::Y; n];
    let mut r0 = vec![0.0_f32; n];
    let mut r1 = vec![0.0_f32; n];
    if n < 2 {
        return PlanformKinematics {
            s,
            tangents,
            normals,
            r0,
            r1,
        };
    }

    for i in 1..n {
        s[i] = s[i - 1] + (pts[i] - pts[i - 1]).length();
    }

    for i in 0..n {
        let dir = if i == 0 {
            pts[1] - pts[0]
        } else if i + 1 == n {
            pts[n - 1] - pts[n - 2]
        } else {
            pts[i + 1] - pts[i - 1]
        };
        let t = dir.normalize_or(Vec2::X);
        tangents[i] = t;
        normals[i] = Vec2::new(-t.y, t.x);
    }

    // Signed Menger curvature R_0(s): > 0 when turning toward +normal (left).
    for i in 1..(n - 1) {
        let u = pts[i] - pts[i - 1];
        let v = pts[i + 1] - pts[i];
        let w = pts[i + 1] - pts[i - 1];
        let denom = u.length() * v.length() * w.length();
        if denom > 1e-8 {
            r0[i] = 2.0 * u.perp_dot(v) / denom;
        }
    }
    if n >= 3 {
        r0[0] = 0.5 * r0[1];
        r0[n - 1] = 0.5 * r0[n - 2];
    }

    // Exact O(N) discrete evaluation of:
    // R_1(s) = \Omega * R_0(s) + \Gamma * (\int_0^s R_0(s - \xi) e^{-\alpha \xi} d\xi) / (\int_0^s e^{-\alpha \xi} d\xi)
    let a = alpha.max(1e-5);
    let mut num = r0[0];
    let mut den = 1.0_f32;
    r1[0] = (HK_OMEGA + HK_GAMMA) * r0[0];
    for i in 1..n {
        let ds = (s[i] - s[i - 1]).max(0.0);
        let decay = libm::expf(-a * ds);
        num = r0[i] + decay * num;
        den = 1.0 + decay * den;
        r1[i] = HK_OMEGA * r0[i] + HK_GAMMA * (num / den.max(1e-6));
    }

    PlanformKinematics {
        s,
        tangents,
        normals,
        r0,
        r1,
    }
}

/// Detect and sever non-adjacent stations within `cutoff_dist`, recording each severed loop
/// in `oxbow_loops`.
fn apply_neck_cutoffs(pts: &mut Vec<Vec2>, cutoff_dist: f32, oxbow_loops: &mut Vec<Vec<Vec2>>) {
    let min_arc_len = (2.6 * cutoff_dist).max(1e-3);
    let mut safety = 0_usize;
    while pts.len() >= 8 && safety < 32 {
        safety += 1;
        let n = pts.len();
        let mut s = Vec::with_capacity(n);
        s.push(0.0_f32);
        for i in 1..n {
            s.push(s[i - 1] + (pts[i] - pts[i - 1]).length());
        }
        let cutoff_sq = cutoff_dist * cutoff_dist;
        let mut best: Option<(usize, usize, f32)> = None;

        for i in 1..(n.saturating_sub(6)) {
            for j in (i + 5)..(n - 1) {
                if s[j] - s[i] < min_arc_len {
                    continue;
                }
                let d_sq = (pts[i] - pts[j]).length_squared();
                if d_sq <= cutoff_sq && best.is_none_or(|(_, _, bd)| d_sq < bd) {
                    best = Some((i, j, d_sq));
                }
            }
        }

        let Some((i, j, _)) = best else {
            break;
        };

        // Ensure remaining active centerline retains at least 4 points.
        if i + 1 + (n - j) < 4 {
            break;
        }
        let severed = pts[i..=j].to_vec();
        oxbow_loops.push(severed);
        pts.drain((i + 1)..j);
    }
}

/// Simulate Howard & Knutson (1984) / `meanderpy` planform migration, neck cutoffs,
/// and Génevaux / Cordonnier macro hydraulic geometry along `config.guide_spline`.
#[must_use]
pub fn simulate_meander_planform(
    config: &SRiverConfig,
    upstream: Option<&HeightField>,
) -> MeanderSimulationResult {
    let smooth_guide = evaluate_initial_catmull_rom(&config.guide_spline, 6);
    if smooth_guide.len() < 2 {
        return MeanderSimulationResult::default();
    }

    let ref_geom = compute_hydraulic_geometry(
        REFERENCE_DRAINAGE_AREA_M2,
        config.base_discharge,
        config.channel_depth_scale,
    );
    let nominal_w = ref_geom.width_m.max(1.0);
    let ds_target = (nominal_w * 0.45).clamp(2.0, 12.0);
    let cutoff_dist = (config.cutoff_distance_mult.max(0.5) * nominal_w).max(2.0);

    let mut centerline = resample_polyline_uniform(&smooth_guide, ds_target);
    if centerline.len() < 2 {
        return MeanderSimulationResult::default();
    }

    let mut alluvial_history = Vec::with_capacity(config.meander_steps as usize + 1);
    let mut oxbow_loops = Vec::new();
    alluvial_history.push(centerline.clone());

    let mig_rate = config.migration_rate.max(0.0);
    let substeps = ((mig_rate * 4.0).ceil() as u32).clamp(2, 16);
    let step_mig = mig_rate / substeps as f32;
    let smooth_alpha = (0.04 / substeps as f32).clamp(0.002, 0.04);

    for _step in 0..config.meander_steps {
        for _sub in 0..substeps {
            let PlanformKinematics { s, normals, r1, .. } =
                compute_planform_kinematics(&centerline, config.curvature_decay_alpha);
            let n = centerline.len();
            if n < 3 {
                break;
            }
            let total_s = (*s.last().unwrap_or(&1.0)).max(1.0);
            let max_disp = (0.35 * ds_target).min(0.40 * nominal_w);

            let mut next = centerline.clone();
            for i in 1..(n - 1) {
                // Smoothly taper boundary pinning over the first/last 6% of arc length.
                let end_t = (s[i] / total_s).min(1.0 - s[i] / total_s);
                let pin_taper = (end_t / 0.06).clamp(0.0, 1.0);
                // Outward bend migration is along -sign(R1) * normal because +normal points inward.
                let raw_disp = -step_mig * (6.0 * nominal_w) * r1[i] * pin_taper;
                let disp = raw_disp.clamp(-max_disp, max_disp);
                next[i] = centerline[i] + normals[i] * disp;
            }

            // Light 3-tap Savitzky-Golay/Laplacian stabilizer invariant to substep count.
            let mut stabilized = next.clone();
            for i in 1..(n - 1) {
                let avg = (next[i - 1] + next[i + 1]) * 0.5;
                stabilized[i] = next[i].lerp(avg, smooth_alpha);
            }
            centerline = stabilized;

            apply_neck_cutoffs(&mut centerline, cutoff_dist, &mut oxbow_loops);
            centerline = resample_polyline_uniform(&centerline, ds_target);
        }
        alluvial_history.push(centerline.clone());
    }

    let PlanformKinematics {
        s,
        tangents,
        normals,
        r0,
        r1,
    } = compute_planform_kinematics(&centerline, config.curvature_decay_alpha);
    let n = centerline.len();
    let total_s = (*s.last().unwrap_or(&1.0)).max(1.0);

    // Optional terrain flow accumulation & elevation sampling
    let flow_acc = upstream.map(compute_flow_accumulation);
    let mut raw_heights = vec![0.0_f32; n];
    let mut accum_areas = vec![REFERENCE_DRAINAGE_AREA_M2; n];
    let mut running_tributary = 0.0_f32;

    for i in 0..n {
        let p = centerline[i];
        let hack_area = REFERENCE_DRAINAGE_AREA_M2 * (1.0 + 1.5 * (s[i] / total_s)).powi(2);
        let terrain_area = if let (Some(hf), Some(acc)) = (upstream, flow_acc.as_ref()) {
            raw_heights[i] = hf.sample_bilinear(p);
            let g = hf.world_to_grid(p);
            let gx = (g.x.round() as u32).min(hf.width - 1);
            let gz = (g.y.round() as u32).min(hf.height - 1);
            let local_a = acc[gz as usize * hf.width as usize + gx as usize];
            running_tributary = running_tributary.max(local_a);
            running_tributary
        } else {
            0.0
        };
        accum_areas[i] = hack_area + terrain_area;
    }

    // Smooth elevation slightly then enforce non-increasing downstream water surface envelope.
    let mut water_y = vec![0.0_f32; n];
    if upstream.is_some() && n >= 2 {
        let mut smoothed = raw_heights.clone();
        for _ in 0..3 {
            let prev = smoothed.clone();
            for i in 1..(n - 1) {
                smoothed[i] = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
            }
        }
        water_y[0] = smoothed[0];
        for i in 1..n {
            let ds = (s[i] - s[i - 1]).max(0.0);
            let min_drop = 0.0015 * ds;
            water_y[i] = smoothed[i].min(water_y[i - 1] - min_drop);
        }
    }

    let mut stations = Vec::with_capacity(n);
    for i in 0..n {
        let hydraulic = compute_hydraulic_geometry(
            accum_areas[i],
            config.base_discharge,
            config.channel_depth_scale,
        );
        let long_slope = if i + 1 < n {
            let ds = (s[i + 1] - s[i]).max(1e-4);
            ((water_y[i] - water_y[i + 1]) / ds).max(0.0)
        } else if i > 0 {
            let ds = (s[i] - s[i - 1]).max(1e-4);
            ((water_y[i - 1] - water_y[i]) / ds).max(0.0)
        } else {
            0.0
        };
        stations.push(MeanderStation {
            pos: centerline[i],
            tangent: tangents[i],
            normal: normals[i],
            arc_length_s: s[i],
            curvature_r0: r0[i],
            weighted_migration_r1: r1[i],
            hydraulic,
            water_surface_y: water_y[i],
            longitudinal_slope: long_slope,
        });
    }

    MeanderSimulationResult {
        active_centerline: centerline,
        stations,
        oxbow_loops,
        alluvial_history,
    }
}

/// Carve an S-River with Howard & Knutson meanders, oxbow lakes, alluvial migration band,
/// asymmetric cut-bank / point-bar cross-section, and tangential + bank-runoff velocity field.
#[must_use]
pub fn carve_s_river(upstream: &HeightField, config: &SRiverConfig) -> SRiverOutput {
    let w = upstream.width;
    let h = upstream.height;
    let len = w as usize * h as usize;
    let sim = simulate_meander_planform(config, Some(upstream));

    let mut out_height = upstream.clone();
    let mut flow_velocity = vec![Vec2::ZERO; len];
    let mut river_vals = vec![0.0_f32; len];
    let mut oxbow_vals = vec![0.0_f32; len];
    let mut alluvial_vals = vec![0.0_f32; len];
    let mut wet_bank_vals = vec![0.0_f32; len];
    let mut carve_samples = Vec::with_capacity(len);

    if sim.stations.len() < 2 {
        for &bh in &upstream.data {
            carve_samples.push(RiverTerrainCarveSample {
                carved_height: bh,
                delta_height: 0.0,
                water_surface_y: bh,
                channel_depth: 0.0,
                lateral_distance_m: 1.0e6,
                spline_distance_m: 0.0,
                bank_blend_weight: 0.0,
                is_submerged: false,
                is_levee_bank: false,
                segment_kind: RiverSegmentKind::CalmFlow,
            });
        }
        return SRiverOutput {
            height: out_height,
            flow_velocity,
            river_mask: MaskField::from_f32("river_mask", w, h, river_vals)
                .expect("matching dimensions"),
            oxbow_mask: MaskField::from_f32("oxbow_mask", w, h, oxbow_vals)
                .expect("matching dimensions"),
            alluvial_band_mask: MaskField::from_f32("alluvial_band_mask", w, h, alluvial_vals)
                .expect("matching dimensions"),
            wet_bank_mask: MaskField::from_f32("wet_bank_mask", w, h, wet_bank_vals)
                .expect("matching dimensions"),
            oxbow_loops: sim.oxbow_loops,
            alluvial_history: sim.alluvial_history,
            centerline: sim.active_centerline,
            stations: sim.stations,
            carve_samples,
        };
    }

    let bank_slope = config.bank_slope.clamp(0.05, 4.0);
    let max_w = sim
        .stations
        .iter()
        .map(|st| st.hydraulic.width_m)
        .fold(1.0_f32, f32::max);
    let max_d = sim
        .stations
        .iter()
        .map(|st| st.hydraulic.depth_m)
        .fold(0.5_f32, f32::max);
    let max_shoulder = (max_d / bank_slope).max(max_w * 0.75) + upstream.cell_size * 2.0;

    // 1. Stamp Channel Migration Band (Alluvial Floodplain) across historical centerlines.
    let alluvial_inner = 0.55 * max_w;
    let alluvial_outer = alluvial_inner + max_w * 1.15 + max_shoulder * 0.6;
    let mut alluvial_dist_sq = vec![f32::INFINITY; len];
    let history_stride = (sim.alluvial_history.len() / 64).max(1);
    for (idx_hist, hist_poly) in sim.alluvial_history.iter().enumerate() {
        if idx_hist % history_stride != 0 && idx_hist + 1 != sim.alluvial_history.len() {
            continue;
        }
        stamp_polyline_dist_sq(upstream, hist_poly, alluvial_outer, &mut alluvial_dist_sq);
    }
    for (i, &d2) in alluvial_dist_sq.iter().enumerate() {
        if d2.is_finite() {
            let d = libm::sqrtf(d2);
            alluvial_vals[i] = if d <= alluvial_inner {
                1.0
            } else {
                1.0 - quintic_smooth(
                    (d - alluvial_inner) / (alluvial_outer - alluvial_inner).max(1e-4),
                )
            };
        }
    }

    // 2. Stamp Oxbow Loops (paleochannels severed by neck cutoffs).
    let oxbow_half_w = 0.5 * max_w;
    let oxbow_outer = oxbow_half_w + max_shoulder * 0.5;
    let mut oxbow_dist_sq = vec![f32::INFINITY; len];
    for ox in &sim.oxbow_loops {
        stamp_polyline_dist_sq(upstream, ox, oxbow_outer, &mut oxbow_dist_sq);
    }
    for (i, &d2) in oxbow_dist_sq.iter().enumerate() {
        if d2.is_finite() {
            let d = libm::sqrtf(d2);
            if d <= oxbow_half_w {
                let u = d / oxbow_half_w.max(1e-4);
                let prof = 1.0 - u * u;
                oxbow_vals[i] = (0.35 + 0.65 * prof).clamp(0.0, 1.0);
                // Gently depress abandoned oxbow paleochannel.
                out_height.data[i] -= 0.40 * max_d * prof;
                wet_bank_vals[i] = wet_bank_vals[i].max(0.75 * oxbow_vals[i]);
            } else {
                let t = (d - oxbow_half_w) / (oxbow_outer - oxbow_half_w).max(1e-4);
                let w_edge = 1.0 - quintic_smooth(t);
                wet_bank_vals[i] = wet_bank_vals[i].max(0.55 * w_edge);
            }
            alluvial_vals[i] = alluvial_vals[i].max(oxbow_vals[i]);
        }
    }

    // 3. Nearest active centerline station tracking via segment-AABB rasterization.
    let active_search_r = (0.5 * max_w + max_shoulder * 2.5 + 8.0).max(24.0);
    let mut best_seg = vec![u32::MAX; len];
    let mut best_t = vec![0.0_f32; len];
    let mut best_d2 = vec![f32::INFINITY; len];
    let active_pts: Vec<Vec2> = sim.stations.iter().map(|st| st.pos).collect();
    stamp_closest_segments(
        upstream,
        &active_pts,
        active_search_r,
        &mut best_seg,
        &mut best_t,
        &mut best_d2,
    );

    // 4. Evaluate asymmetric cross-section carving, flow velocity, and RiverTerrainCarveSample.
    for z in 0..h {
        for x in 0..w {
            let idx = z as usize * w as usize + x as usize;
            let base_h = upstream.data[idx];
            let seg = best_seg[idx];
            if seg == u32::MAX {
                let ox_h = out_height.data[idx];
                carve_samples.push(RiverTerrainCarveSample {
                    carved_height: ox_h,
                    delta_height: ox_h - base_h,
                    water_surface_y: ox_h,
                    channel_depth: 0.0,
                    lateral_distance_m: 1.0e6,
                    spline_distance_m: 0.0,
                    bank_blend_weight: 0.0,
                    is_submerged: false,
                    is_levee_bank: false,
                    segment_kind: RiverSegmentKind::CalmFlow,
                });
                continue;
            }

            let s0 = sim.stations[seg as usize];
            let s1 = sim.stations[seg as usize + 1];
            let t = best_t[idx];

            let c_pos = s0.pos.lerp(s1.pos, t);
            let tangent = s0.tangent.lerp(s1.tangent, t).normalize_or(Vec2::X);
            let normal = Vec2::new(-tangent.y, tangent.x);
            let curv = s0.curvature_r0 + (s1.curvature_r0 - s0.curvature_r0) * t;
            let width =
                (s0.hydraulic.width_m + (s1.hydraulic.width_m - s0.hydraulic.width_m) * t).max(0.5);
            let depth = (s0.hydraulic.depth_m + (s1.hydraulic.depth_m - s0.hydraulic.depth_m) * t)
                .max(0.05);
            let discharge = s0.hydraulic.discharge_m3ps
                + (s1.hydraulic.discharge_m3ps - s0.hydraulic.discharge_m3ps) * t;
            let water_y = s0.water_surface_y + (s1.water_surface_y - s0.water_surface_y) * t;
            let spline_s = s0.arc_length_s + (s1.arc_length_s - s0.arc_length_s) * t;
            let long_slope =
                s0.longitudinal_slope + (s1.longitudinal_slope - s0.longitudinal_slope) * t;
            let seg_kind = classify_segment_kind(long_slope);

            let p = upstream.cell_world_pos(x, z);
            let diff = p - c_pos;
            let signed_d = diff.dot(normal);
            let abs_d = signed_d.abs();
            let half_w = 0.5 * width;

            // Dimensionless curvature polarity:
            // +normal points toward center of curvature when curv > 0.
            // Thus outside of bend (cut-bank) is where -signed_d * curv > 0!
            let bend_norm = (curv * width).clamp(-1.5, 1.5) / 1.5;
            let side_sign = if signed_d < 0.0 { -1.0 } else { 1.0 };
            let outward_polarity = -side_sign * bend_norm; // > 0 on outside cut-bank, < 0 on inside point-bar

            // Mean velocity v ~ Q / (w * D) modulated gently by slope
            let mean_speed =
                (discharge / (width * depth).max(0.25)).clamp(0.4, 12.0) * (1.0 + 1.5 * long_slope);

            let nominal_shoulder = (depth / bank_slope).max(half_w * 0.8);

            if abs_d <= half_w {
                // Möbius thalweg warp keeps endpoints u = +/-1 fixed while shifting deepest thalweg
                // toward the outside cut-bank (u0 = -0.45 * bend_norm).
                let u = (signed_d / half_w).clamp(-1.0, 1.0);
                let u0 = (-0.45 * bend_norm).clamp(-0.65, 0.65);
                let v = ((u - u0) / (1.0 - u0 * u).max(1e-4)).clamp(-1.0, 1.0);
                let prof = (1.0 - v * v).clamp(0.0, 1.0);
                let local_depth = depth * prof;
                let carved_h = (water_y - local_depth).min(base_h - local_depth * 0.15);

                out_height.data[idx] = carved_h;
                river_vals[idx] = (0.25 + 0.75 * prof).clamp(0.0, 1.0);
                // Active river reclaims any overlapping old oxbow mask.
                oxbow_vals[idx] = 0.0;
                alluvial_vals[idx] = 1.0;
                wet_bank_vals[idx] = 1.0;

                // Tangential flow speed is strongest in the deep outer thalweg, calmer over shallow point-bars.
                let flow_mag = mean_speed * (0.45 + 0.80 * prof);
                flow_velocity[idx] = tangent * flow_mag;

                carve_samples.push(RiverTerrainCarveSample {
                    carved_height: carved_h,
                    delta_height: carved_h - base_h,
                    water_surface_y: water_y,
                    channel_depth: local_depth,
                    lateral_distance_m: abs_d,
                    spline_distance_m: spline_s,
                    bank_blend_weight: 1.0,
                    is_submerged: true,
                    is_levee_bank: false,
                    segment_kind: seg_kind,
                });
            } else {
                // Cut-bank side is steeper (narrower bank collar), point-bar side is gentler (wider beach).
                let asym_scale = 1.0 + 0.85 * bend_norm.abs();
                let eff_slope = if outward_polarity >= 0.0 {
                    bank_slope * asym_scale
                } else {
                    bank_slope / asym_scale
                };
                let bank_w = (nominal_shoulder
                    / if outward_polarity >= 0.0 {
                        asym_scale
                    } else {
                        1.0 / asym_scale
                    })
                .max((base_h - water_y).abs() / eff_slope.max(0.08));
                let d_edge = abs_d - half_w;

                if d_edge < bank_w {
                    let t_bank = quintic_smooth(d_edge / bank_w.max(1e-4));
                    let pre_h = out_height.data[idx];
                    let bank_h = water_y + (pre_h - water_y) * t_bank;
                    let carved_h = bank_h.min(pre_h);
                    out_height.data[idx] = carved_h;

                    let wet_range = (nominal_shoulder * 1.35).max(half_w * 0.9);
                    let wet_decay = 1.0 - quintic_smooth(d_edge / wet_range);
                    let bar_bonus = if outward_polarity < 0.0 { 0.25 } else { 0.0 };
                    let wet = (wet_decay * (1.0 + bar_bonus)).clamp(0.0, 1.0);
                    wet_bank_vals[idx] = wet_bank_vals[idx].max(wet);
                    alluvial_vals[idx] = alluvial_vals[idx].max(1.0 - t_bank);

                    // Bank runoff flows inward toward river centerline + subtle downstream component.
                    let inward = -side_sign * normal;
                    let runoff_dir = (inward * 0.85 + tangent * 0.25).normalize_or(inward);
                    flow_velocity[idx] = runoff_dir * (mean_speed * 0.35 * wet);

                    carve_samples.push(RiverTerrainCarveSample {
                        carved_height: carved_h,
                        delta_height: carved_h - base_h,
                        water_surface_y: water_y,
                        channel_depth: 0.0,
                        lateral_distance_m: abs_d,
                        spline_distance_m: spline_s,
                        bank_blend_weight: (1.0 - t_bank).clamp(0.0, 1.0),
                        is_submerged: false,
                        is_levee_bank: true,
                        segment_kind: seg_kind,
                    });
                } else {
                    let cur_h = out_height.data[idx];
                    carve_samples.push(RiverTerrainCarveSample {
                        carved_height: cur_h,
                        delta_height: cur_h - base_h,
                        water_surface_y: water_y,
                        channel_depth: 0.0,
                        lateral_distance_m: abs_d,
                        spline_distance_m: spline_s,
                        bank_blend_weight: 0.0,
                        is_submerged: false,
                        is_levee_bank: false,
                        segment_kind: seg_kind,
                    });
                }
            }
        }
    }

    SRiverOutput {
        height: out_height,
        flow_velocity,
        river_mask: MaskField::from_f32("river_mask", w, h, river_vals)
            .expect("matching dimensions"),
        oxbow_mask: MaskField::from_f32("oxbow_mask", w, h, oxbow_vals)
            .expect("matching dimensions"),
        alluvial_band_mask: MaskField::from_f32("alluvial_band_mask", w, h, alluvial_vals)
            .expect("matching dimensions"),
        wet_bank_mask: MaskField::from_f32("wet_bank_mask", w, h, wet_bank_vals)
            .expect("matching dimensions"),
        oxbow_loops: sim.oxbow_loops,
        alluvial_history: sim.alluvial_history,
        centerline: sim.active_centerline,
        stations: sim.stations,
        carve_samples,
    }
}

/// Convert an [`SRiverOutput`] into [`foreplay_core::pcg_biome_assemblies::RiverTerrainCarveSample`]
/// entries aligned with the grid cells of `output.height`.
#[must_use]
pub fn to_river_carve_samples(output: &SRiverOutput) -> Vec<RiverTerrainCarveSample> {
    if !output.carve_samples.is_empty() {
        return output.carve_samples.clone();
    }
    let w = output.height.width;
    let h = output.height.height;
    let mut out = Vec::with_capacity(w as usize * h as usize);
    for z in 0..h {
        for x in 0..w {
            let idx = z as usize * w as usize + x as usize;
            let ch = output.height.data[idx];
            let rm = output.river_mask.get_f32(x, z);
            let wm = output.wet_bank_mask.get_f32(x, z);
            out.push(RiverTerrainCarveSample {
                carved_height: ch,
                delta_height: 0.0,
                water_surface_y: ch,
                channel_depth: rm,
                lateral_distance_m: if rm > 0.0 { 0.0 } else { 1.0e6 },
                spline_distance_m: 0.0,
                bank_blend_weight: wm,
                is_submerged: rm > 0.0,
                is_levee_bank: rm <= 0.0 && wm > 0.0,
                segment_kind: RiverSegmentKind::CalmFlow,
            });
        }
    }
    out
}

#[inline]
fn quintic_smooth(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
}

#[inline]
fn classify_segment_kind(longitudinal_slope: f32) -> RiverSegmentKind {
    if longitudinal_slope > 0.35 {
        RiverSegmentKind::WaterfallDrop
    } else if longitudinal_slope >= 0.08 {
        RiverSegmentKind::WhitewaterRapids
    } else {
        RiverSegmentKind::CalmFlow
    }
}

fn stamp_polyline_dist_sq(grid: &HeightField, poly: &[Vec2], radius: f32, dist_sq_buf: &mut [f32]) {
    if poly.len() < 2 {
        return;
    }
    let w = grid.width as i32;
    let h = grid.height as i32;
    let inv_cell = 1.0 / grid.cell_size;
    let r2 = radius * radius;

    for pair in poly.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let ab = b - a;
        let ab_len_sq = ab.length_squared();

        let min_x = a.x.min(b.x) - radius;
        let max_x = a.x.max(b.x) + radius;
        let min_z = a.y.min(b.y) - radius;
        let max_z = a.y.max(b.y) + radius;

        let px0 = libm::floorf((min_x - grid.bounds_min.x) * inv_cell) as i32;
        let px1 = libm::ceilf((max_x - grid.bounds_min.x) * inv_cell) as i32;
        let pz0 = libm::floorf((min_z - grid.bounds_min.y) * inv_cell) as i32;
        let pz1 = libm::ceilf((max_z - grid.bounds_min.y) * inv_cell) as i32;

        let cx0 = px0.clamp(0, w - 1);
        let cx1 = px1.clamp(0, w - 1);
        let cz0 = pz0.clamp(0, h - 1);
        let cz1 = pz1.clamp(0, h - 1);
        if cx0 > cx1 || cz0 > cz1 {
            continue;
        }

        for pz in cz0..=cz1 {
            let wz = grid.bounds_min.y + pz as f32 * grid.cell_size;
            let row_off = pz as usize * grid.width as usize;
            for px in cx0..=cx1 {
                let wx = grid.bounds_min.x + px as f32 * grid.cell_size;
                let p = Vec2::new(wx, wz);
                let t = if ab_len_sq > 1e-8 {
                    ((p - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d2 = (p - (a + ab * t)).length_squared();
                if d2 <= r2 {
                    let idx = row_off + px as usize;
                    if d2 < dist_sq_buf[idx] {
                        dist_sq_buf[idx] = d2;
                    }
                }
            }
        }
    }
}

fn stamp_closest_segments(
    grid: &HeightField,
    poly: &[Vec2],
    radius: f32,
    best_seg: &mut [u32],
    best_t: &mut [f32],
    best_d2: &mut [f32],
) {
    if poly.len() < 2 {
        return;
    }
    let w = grid.width as i32;
    let h = grid.height as i32;
    let inv_cell = 1.0 / grid.cell_size;
    let r2 = radius * radius;

    for (seg_idx, pair) in poly.windows(2).enumerate() {
        let a = pair[0];
        let b = pair[1];
        let ab = b - a;
        let ab_len_sq = ab.length_squared();

        let min_x = a.x.min(b.x) - radius;
        let max_x = a.x.max(b.x) + radius;
        let min_z = a.y.min(b.y) - radius;
        let max_z = a.y.max(b.y) + radius;

        let px0 = (libm::floorf((min_x - grid.bounds_min.x) * inv_cell) as i32).clamp(0, w - 1);
        let px1 = (libm::ceilf((max_x - grid.bounds_min.x) * inv_cell) as i32).clamp(0, w - 1);
        let pz0 = (libm::floorf((min_z - grid.bounds_min.y) * inv_cell) as i32).clamp(0, h - 1);
        let pz1 = (libm::ceilf((max_z - grid.bounds_min.y) * inv_cell) as i32).clamp(0, h - 1);
        if px0 > px1 || pz0 > pz1 {
            continue;
        }

        for pz in pz0..=pz1 {
            let wz = grid.bounds_min.y + pz as f32 * grid.cell_size;
            let row_off = pz as usize * grid.width as usize;
            for px in px0..=px1 {
                let wx = grid.bounds_min.x + px as f32 * grid.cell_size;
                let p = Vec2::new(wx, wz);
                let t = if ab_len_sq > 1e-8 {
                    ((p - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d2 = (p - (a + ab * t)).length_squared();
                if d2 <= r2 {
                    let idx = row_off + px as usize;
                    if d2 < best_d2[idx] {
                        best_d2[idx] = d2;
                        best_seg[idx] = seg_idx as u32;
                        best_t[idx] = t;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;

    fn flat_field(res: u32, world_m: f32, height_m: f32) -> HeightField {
        let cell = HeightField::cell_size_for_world_extent(res, world_m).unwrap();
        let mut hf = HeightField::new(res, res, Vec2::ZERO, cell).unwrap();
        hf.data.fill(height_m);
        hf
    }

    #[test]
    fn hydraulic_geometry_scaling_laws_exact() {
        let g1 = compute_hydraulic_geometry(10_000.0, 16.0, 1.0);
        let g4 = compute_hydraulic_geometry(40_000.0, 16.0, 1.0);
        let g16 = compute_hydraulic_geometry(160_000.0, 16.0, 1.0);

        // Q \propto A^{0.5}: 4x area -> 2x Q; 16x area -> 4x Q
        assert!((g4.discharge_m3ps / g1.discharge_m3ps - 2.0).abs() < 1e-5);
        assert!((g16.discharge_m3ps / g1.discharge_m3ps - 4.0).abs() < 1e-5);

        // w \propto Q^{0.5}: 4x Q -> 2x width
        assert!((g16.width_m / g1.width_m - 2.0).abs() < 1e-5);

        // D \propto Q^{0.4}: 4x Q -> 4^{0.4} depth
        let expected_d_ratio = libm::powf(4.0, 0.4);
        assert!((g16.depth_m / g1.depth_m - expected_d_ratio).abs() < 1e-5);
    }

    #[test]
    fn meander_growth_from_perturbed_straight_line() {
        let mut guide = Vec::new();
        for i in 0..=32 {
            let x = 24.0 + i as f32 * 14.5;
            let t = i as f32 / 32.0;
            // Small 4m perturbation on a straight baseline at z = 256m
            let z = 256.0 + 4.0 * libm::sinf(t * std::f32::consts::TAU * 2.0);
            guide.push(Vec2::new(x, z));
        }

        let cfg = SRiverConfig {
            guide_spline: guide.clone(),
            base_discharge: 25.0,
            meander_steps: 25,
            migration_rate: 1.4,
            curvature_decay_alpha: 0.02,
            cutoff_distance_mult: 1.5,
            channel_depth_scale: 1.5,
            bank_slope: 0.45,
        };

        let sim = simulate_meander_planform(&cfg, None);
        let init_max_dev = guide
            .iter()
            .map(|p| (p.y - 256.0).abs())
            .fold(0.0_f32, f32::max);
        let final_max_dev = sim
            .active_centerline
            .iter()
            .map(|p| (p.y - 256.0).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            final_max_dev > init_max_dev * 2.0,
            "expected meander amplitude to grow >2x from perturbed line: init={init_max_dev}, final={final_max_dev}"
        );
        assert_eq!(sim.alluvial_history.len(), 26);

        // Straight unperturbed line must remain collinear (zero curvature fixed point)
        let straight_cfg = SRiverConfig {
            guide_spline: vec![Vec2::new(32.0, 256.0), Vec2::new(480.0, 256.0)],
            meander_steps: 15,
            ..cfg
        };
        let straight_sim = simulate_meander_planform(&straight_cfg, None);
        let straight_dev = straight_sim
            .active_centerline
            .iter()
            .map(|p| (p.y - 256.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            straight_dev < 1e-4,
            "straight line drifted by {straight_dev}"
        );
    }

    #[test]
    fn neck_cutoff_creates_oxbow_loops_and_masks() {
        // S-loop approaching neck pinch-off so migration drives natural neck cutoff & oxbow creation
        let guide = vec![
            Vec2::new(32.0, 256.0),
            Vec2::new(160.0, 256.0),
            Vec2::new(220.0, 256.0),
            Vec2::new(205.0, 345.0),
            Vec2::new(256.0, 385.0),
            Vec2::new(307.0, 345.0),
            Vec2::new(292.0, 256.0),
            Vec2::new(352.0, 256.0),
            Vec2::new(480.0, 256.0),
        ];

        let cfg = SRiverConfig {
            guide_spline: guide,
            base_discharge: 30.0,
            meander_steps: 75,
            migration_rate: 1.5,
            curvature_decay_alpha: 0.025,
            cutoff_distance_mult: 1.8,
            channel_depth_scale: 1.5,
            bank_slope: 0.45,
        };

        let hf = flat_field(128, 512.0, 40.0);
        let out = carve_s_river(&hf, &cfg);

        assert!(
            !out.oxbow_loops.is_empty(),
            "expected at least one neck cutoff oxbow loop"
        );
        assert_eq!(out.alluvial_history.len(), 76);

        let max_oxbow = out.oxbow_mask.data_max_f32_for_test();
        let max_alluvial = out.alluvial_band_mask.data_max_f32_for_test();
        let max_river = out.river_mask.data_max_f32_for_test();
        let max_wet = out.wet_bank_mask.data_max_f32_for_test();

        assert!(
            max_oxbow > 0.5,
            "oxbow_mask should mark severed loop, got {max_oxbow}"
        );
        assert!(max_alluvial > 0.9, "alluvial_band_mask should cover valley");
        assert!(max_river > 0.9, "river_mask should mark active channel");
        assert!(max_wet > 0.9, "wet_bank_mask should mark wet banks");
        assert_eq!(out.flow_velocity.len(), 128 * 128);

        // Verify severed oxbow paleochannel is distinct from active river channel
        let mut distinct_oxbow_cells = 0_usize;
        for z in 0..128_u32 {
            for x in 0..128_u32 {
                if out.oxbow_mask.get_f32(x, z) > 0.3 && out.river_mask.get_f32(x, z) == 0.0 {
                    distinct_oxbow_cells += 1;
                }
            }
        }
        assert!(
            distinct_oxbow_cells > 5,
            "expected distinct abandoned oxbow cells outside active channel"
        );

        // Interop conversion preserves every cell and marks submerged river cells
        let samples = to_river_carve_samples(&out);
        assert_eq!(samples.len(), 128 * 128);
        assert!(
            samples
                .iter()
                .any(|s| s.is_submerged && s.channel_depth > 0.1)
        );
    }

    #[test]
    fn asymmetric_cut_bank_deeper_and_steeper_than_point_bar() {
        // Strong single circular arc bending upward (+Z) so apex at (256, 330) has clear
        // outside (+Z) cut-bank and inside (-Z) point-bar.
        let mut guide = Vec::new();
        for i in 0..=24 {
            let x = 64.0 + i as f32 * 16.0;
            let u = (x - 256.0) / 140.0;
            let z = 240.0 + 90.0 * libm::expf(-u * u);
            guide.push(Vec2::new(x, z));
        }
        let cfg = SRiverConfig {
            guide_spline: guide,
            base_discharge: 36.0,
            meander_steps: 0,
            migration_rate: 0.0,
            curvature_decay_alpha: 0.02,
            cutoff_distance_mult: 1.5,
            channel_depth_scale: 2.0,
            bank_slope: 0.45,
        };

        let hf = flat_field(256, 512.0, 50.0);
        let out = carve_s_river(&hf, &cfg);

        // Locate station with maximum curvature near apex (x ~ 256)
        let apex = out
            .stations
            .iter()
            .max_by(|a, b| a.curvature_r0.abs().total_cmp(&b.curvature_r0.abs()))
            .unwrap();
        assert!(apex.curvature_r0.abs() > 1e-3);

        // Outward normal points away from center of curvature: -sign(kappa) * normal
        let out_sign = if apex.curvature_r0 > 0.0 { -1.0 } else { 1.0 };
        let n_out = apex.normal * out_sign;
        let n_in = -n_out;

        let offset = apex.hydraulic.width_m * 0.34;
        let p_cut = apex.pos + n_out * offset;
        let p_bar = apex.pos + n_in * offset;

        let h_cut = out.height.sample_bilinear(p_cut);
        let h_bar = out.height.sample_bilinear(p_bar);

        assert!(
            h_cut < h_bar - 0.15,
            "expected cut-bank ({h_cut}) to be measurably deeper than point-bar ({h_bar}) at offset {offset}"
        );

        // Check bank slope outside the wetted edge is steeper on cut-bank side than point-bar side
        let edge_in = apex.pos + n_out * (apex.hydraulic.width_m * 0.52);
        let edge_out = apex.pos + n_out * (apex.hydraulic.width_m * 0.52 + 4.0);
        let bar_in = apex.pos + n_in * (apex.hydraulic.width_m * 0.52);
        let bar_out = apex.pos + n_in * (apex.hydraulic.width_m * 0.52 + 4.0);
        let cut_rise =
            (out.height.sample_bilinear(edge_out) - out.height.sample_bilinear(edge_in)).abs();
        let bar_rise =
            (out.height.sample_bilinear(bar_out) - out.height.sample_bilinear(bar_in)).abs();
        assert!(
            cut_rise >= bar_rise,
            "expected cut-bank rise ({cut_rise}) >= point-bar rise ({bar_rise})"
        );

        // Verify tangential river flow inside channel and bank runoff outside channel
        let apex_g = out.height.world_to_grid(apex.pos);
        let idx_apex = apex_g.y.round() as usize * 256 + apex_g.x.round() as usize;
        assert!(out.flow_velocity[idx_apex].dot(apex.tangent) > 0.2);

        let bank_pt = apex.pos + n_out * (apex.hydraulic.width_m * 0.62);
        let bank_g = out.height.world_to_grid(bank_pt);
        let idx_bank = bank_g.y.round() as usize * 256 + bank_g.x.round() as usize;
        // Runoff flows inward toward centerline (opposite to n_out)
        assert!(out.flow_velocity[idx_bank].dot(n_out) < 0.0);
    }

    #[test]
    fn river_flow_carve_wgsl_validates_with_naga() {
        let summary = validate_wgsl_naga("river_flow_carve", RIVER_FLOW_CARVE_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_river_flow_carve"]);
    }

    #[test]
    fn determinism_and_degenerate_spline_safety() {
        let hf = flat_field(64, 256.0, 20.0);
        let empty_cfg = SRiverConfig {
            guide_spline: Vec::new(),
            ..Default::default()
        };
        let empty_out = carve_s_river(&hf, &empty_cfg);
        assert_eq!(empty_out.height.data, hf.data);
        assert!(empty_out.oxbow_loops.is_empty());

        let cfg = SRiverConfig::default();
        let a = carve_s_river(&hf, &cfg);
        let b = carve_s_river(&hf, &cfg);
        assert_eq!(a.height.data, b.height.data);
        assert_eq!(a.oxbow_loops, b.oxbow_loops);
        assert_eq!(a.flow_velocity, b.flow_velocity);
    }

    #[test]
    fn howard_knutson_upstream_integral_phase_lag_and_flow_accumulation() {
        // Construct a single symmetric Gaussian bump along +X; R1 peak must lag downstream of R0 peak.
        let mut pts = Vec::new();
        for i in 0..=40 {
            let x = i as f32 * 10.0;
            let u = (x - 160.0) / 50.0;
            let z = 100.0 + 18.0 * libm::expf(-u * u);
            pts.push(Vec2::new(x, z));
        }
        let kin = compute_planform_kinematics(&pts, 0.025);
        let r0 = kin.r0;
        let r1 = kin.r1;
        let peak_r0 = r0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap();
        let peak_r1 = r1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            peak_r1 > peak_r0,
            "expected R1 peak ({peak_r1}) downstream of R0 peak ({peak_r0})"
        );

        // V-shaped valley sloping toward +X: valley floor accumulates more drainage area than ridges
        let cell = HeightField::cell_size_for_world_extent(32, 64.0).unwrap();
        let mut valley = HeightField::new(32, 32, Vec2::ZERO, cell).unwrap();
        for z in 0..32_u32 {
            for x in 0..32_u32 {
                let p = valley.cell_world_pos(x, z);
                let h = 50.0 - 0.3 * p.x + 0.8 * (p.y - 32.0).abs();
                valley.set(x, z, h);
            }
        }
        let acc = compute_flow_accumulation(&valley);
        let ridge_area = acc[2 * 32 + 28];
        let thalweg_area = acc[16 * 32 + 28];
        assert!(
            thalweg_area > ridge_area * 5.0,
            "expected valley thalweg area ({thalweg_area}) >> ridge area ({ridge_area})"
        );
    }

    trait MaskExt {
        fn data_max_f32_for_test(&self) -> f32;
    }

    impl MaskExt for MaskField {
        fn data_max_f32_for_test(&self) -> f32 {
            let mut m = 0.0_f32;
            for z in 0..self.height {
                for x in 0..self.width {
                    m = m.max(self.get_f32(x, z));
                }
            }
            m
        }
    }
}
