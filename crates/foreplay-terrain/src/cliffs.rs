// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! 2.7D cliffs, stratified rock-hardness stacks, triplanar vector displacement,
//! sparse Surface-Nets cliff skirts with zero-crack border snapping (Wild Bet 4),
//! and Auto-Civil-Engineer structure planning (Wild Bet 3).

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::sdf_caves::{SdfField, extract_surface_nets_chunk};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField};
pub use crate::graph::Cliff27DConfig;
use crate::noise::{NoiseBasis, fold_seed_u64, sample_basis_2d};
use crate::roads::{GradedRoadPolyline, RoadStructureTag};

const HARDNESS_MIN: f32 = 0.1;
const HARDNESS_MAX: f32 = 1.0;

/// Single sedimentary rock stratum definition inside a [`StrataStack`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrataLayerConfig {
    /// Vertical thickness of this stratum in meters (`> 0.1`).
    pub thickness_m: f32,
    /// Rock hardness normalized to `[0.1, 1.0]` (`1.0` = hard caprock, `0.1` = soft shale).
    pub hardness: f32,
    /// Lateral bench/overhang protrusion bias (`-1.0..=1.0`; positive = hard ledge).
    pub ledge_protrusion: f32,
}

impl Default for StrataLayerConfig {
    fn default() -> Self {
        Self {
            thickness_m: 4.0,
            hardness: 0.75,
            ledge_protrusion: 0.25,
        }
    }
}

/// Evaluation result of [`StrataStack::sample`] at a 3D world-space point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrataSample {
    /// Stratified hardness `S(x, y, z)` in `[0.1, 1.0]`.
    pub hardness: f32,
    /// Vertical derivative `dS / dy` across bedding planes.
    pub derivative_y: f32,
    /// World-space surface normal perturbed by sedimentary bedding tilt & steps.
    pub perturbed_normal: Vec3,
    /// Fold-warped bedding coordinate `y + fold_noise(x, z)` in meters.
    pub warped_y: f32,
}

/// Alternating hard caprock / soft shale stratified rock-hardness stack:
/// `S(x, y, z) = strata_lut(y + fold_noise(x, z))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrataStack {
    pub layers: Vec<StrataLayerConfig>,
    /// Cyclic 1D lookup table of hardness values strictly in `[0.1, 1.0]`.
    pub lut: Vec<f32>,
    /// Total vertical repeat period of `lut` in meters.
    pub lut_period_m: f32,
    /// Vertical amplitude of geological bedding folds `fold_noise(x, z)` in meters.
    pub fold_amplitude_m: f32,
    /// Spatial frequency of geological folding (`1 / meters`).
    pub fold_frequency: f32,
    /// Linear tectonic bedding plane tilt `(dy/dx, dy/dz)`.
    pub dip_tilt_xz: Vec2,
    /// Normal perturbation strength across hard/soft strata transitions.
    pub normal_perturbation: f32,
    /// Deterministic seed for folding noise.
    pub seed: u64,
}

impl Default for StrataStack {
    fn default() -> Self {
        let layers = vec![
            StrataLayerConfig {
                thickness_m: 3.5,
                hardness: 0.94,
                ledge_protrusion: 0.85,
            },
            StrataLayerConfig {
                thickness_m: 4.5,
                hardness: 0.16,
                ledge_protrusion: -0.75,
            },
            StrataLayerConfig {
                thickness_m: 3.0,
                hardness: 0.78,
                ledge_protrusion: 0.45,
            },
            StrataLayerConfig {
                thickness_m: 3.5,
                hardness: 0.22,
                ledge_protrusion: -0.55,
            },
            StrataLayerConfig {
                thickness_m: 4.0,
                hardness: 0.90,
                ledge_protrusion: 0.70,
            },
        ];
        Self::new(layers, 6.5, 0.012, Vec2::new(0.03, -0.02), 0.35, 515)
    }
}

impl StrataStack {
    /// Construct a [`StrataStack`] and precompute its cyclic 256-entry hardness LUT.
    #[must_use]
    pub fn new(
        layers: Vec<StrataLayerConfig>,
        fold_amplitude_m: f32,
        fold_frequency: f32,
        dip_tilt_xz: Vec2,
        normal_perturbation: f32,
        seed: u64,
    ) -> Self {
        let clean_layers = if layers.is_empty() {
            vec![
                StrataLayerConfig {
                    thickness_m: 4.0,
                    hardness: 0.92,
                    ledge_protrusion: 0.8,
                },
                StrataLayerConfig {
                    thickness_m: 4.0,
                    hardness: 0.18,
                    ledge_protrusion: -0.7,
                },
            ]
        } else {
            layers
                .into_iter()
                .map(|l| StrataLayerConfig {
                    thickness_m: l.thickness_m.max(0.25),
                    hardness: l.hardness.clamp(HARDNESS_MIN, HARDNESS_MAX),
                    ledge_protrusion: l.ledge_protrusion.clamp(-1.0, 1.0),
                })
                .collect()
        };

        let period: f32 = clean_layers.iter().map(|l| l.thickness_m).sum();
        let lut_len = 256_usize;
        let mut lut = Vec::with_capacity(lut_len);

        // Smooth transition collar across layer contacts so derivatives remain finite & smooth.
        for i in 0..lut_len {
            let y_m = (i as f32 / lut_len as f32) * period;
            lut.push(eval_layers_at_y(&clean_layers, period, y_m));
        }

        // One cyclic 3-tap blur pass softens ultra-sharp discontinuities while preserving caprock/shale contrast.
        let raw = lut.clone();
        for i in 0..lut_len {
            let prev = raw[(i + lut_len - 1) % lut_len];
            let curr = raw[i];
            let next = raw[(i + 1) % lut_len];
            lut[i] = (0.20 * prev + 0.60 * curr + 0.20 * next).clamp(HARDNESS_MIN, HARDNESS_MAX);
        }

        Self {
            layers: clean_layers,
            lut,
            lut_period_m: period.max(0.5),
            fold_amplitude_m: fold_amplitude_m.max(0.0),
            fold_frequency: fold_frequency.max(1e-5),
            dip_tilt_xz,
            normal_perturbation: normal_perturbation.clamp(0.0, 2.0),
            seed,
        }
    }

    /// Build a [`StrataStack`] derived from a [`Cliff27DConfig`] node configuration.
    #[must_use]
    pub fn from_cliff_config(cfg: &Cliff27DConfig) -> Self {
        let freq = cfg.strata_frequency.max(0.02);
        let cycle_m = (std::f32::consts::TAU / freq).clamp(4.0, 40.0);
        let contrast = cfg.strata_hardness_contrast.clamp(0.05, 1.0);
        let hard = (0.55 + 0.45 * contrast).clamp(HARDNESS_MIN, HARDNESS_MAX);
        let soft = (0.55 - 0.45 * contrast).clamp(HARDNESS_MIN, HARDNESS_MAX);
        let layers = vec![
            StrataLayerConfig {
                thickness_m: cycle_m * 0.42,
                hardness: hard,
                ledge_protrusion: 0.75 * contrast,
            },
            StrataLayerConfig {
                thickness_m: cycle_m * 0.58,
                hardness: soft,
                ledge_protrusion: -0.70 * contrast,
            },
        ];
        Self::new(
            layers,
            5.0 + cfg.overhang_depth_m.max(0.0),
            0.015,
            Vec2::new(0.025, -0.018),
            0.35,
            cfg.seed,
        )
    }

    /// Geological folding and bedding-plane tilt displacement `fold_noise(x, z)` (meters).
    #[must_use]
    pub fn fold_noise(&self, x: f32, z: f32) -> f32 {
        let s0 = fold_seed_u64(self.seed);
        let s1 = fold_seed_u64(self.seed ^ 0x9E37_79B9_7F4A_7C15);
        let n0 = sample_basis_2d(
            NoiseBasis::Gradient,
            x * self.fold_frequency,
            z * self.fold_frequency,
            s0,
        );
        let n1 = 0.45
            * sample_basis_2d(
                NoiseBasis::Simplex,
                x * self.fold_frequency * 2.1,
                z * self.fold_frequency * 2.1,
                s1,
            );
        let dip = x * self.dip_tilt_xz.x + z * self.dip_tilt_xz.y;
        (n0 + n1) * self.fold_amplitude_m + dip
    }

    /// Sample the cyclic 1D strata lookup table at warped elevation `warped_y` in `[0.1, 1.0]`.
    #[must_use]
    pub fn sample_lut(&self, warped_y: f32) -> f32 {
        if self.lut.is_empty() {
            return 0.55;
        }
        let n = self.lut.len();
        let period = self.lut_period_m.max(0.5);
        let phase = (warped_y / period).rem_euclid(1.0);
        let f_idx = phase * n as f32;
        let i0 = (libm::floorf(f_idx) as usize) % n;
        let i1 = (i0 + 1) % n;
        let t = f_idx - libm::floorf(f_idx);
        let v = self.lut[i0] + (self.lut[i1] - self.lut[i0]) * t;
        v.clamp(HARDNESS_MIN, HARDNESS_MAX)
    }

    /// Evaluate `S(x, y, z) = strata_lut(y + fold_noise(x, z))` in `[0.1, 1.0]`.
    #[inline]
    #[must_use]
    pub fn sample_hardness(&self, pos: Vec3) -> f32 {
        let warped_y = pos.y + self.fold_noise(pos.x, pos.z);
        self.sample_lut(warped_y)
    }

    /// Perturb `base_normal` along strata bedding gradients without inverting horizontal facing.
    #[must_use]
    pub fn perturb_normal(&self, pos: Vec3, base_normal: Vec3, strength: f32) -> Vec3 {
        let n = base_normal.normalize_or(Vec3::Y);
        let eps = 0.25_f32;
        let ds_dx = (self.sample_hardness(pos + Vec3::X * eps)
            - self.sample_hardness(pos - Vec3::X * eps))
            / (2.0 * eps);
        let ds_dy = (self.sample_hardness(pos + Vec3::Y * eps)
            - self.sample_hardness(pos - Vec3::Y * eps))
            / (2.0 * eps);
        let ds_dz = (self.sample_hardness(pos + Vec3::Z * eps)
            - self.sample_hardness(pos - Vec3::Z * eps))
            / (2.0 * eps);
        let grad = Vec3::new(ds_dx, ds_dy, ds_dz);
        // Project gradient onto the surface tangent plane to produce crisp bedding bevel normals.
        let tangent_grad = grad - n * grad.dot(n);
        let horiz_factor = (1.0 - n.y.abs()).clamp(0.15, 1.0);
        (n + tangent_grad * (strength * horiz_factor)).normalize_or(n)
    }

    /// Sample hardness, vertical gradient, and strata-perturbed normal at `pos`.
    #[must_use]
    pub fn sample(&self, pos: Vec3, base_normal: Vec3) -> StrataSample {
        let warped_y = pos.y + self.fold_noise(pos.x, pos.z);
        let hardness = self.sample_lut(warped_y);
        let eps_y = 0.20_f32;
        let derivative_y =
            (self.sample_lut(warped_y + eps_y) - self.sample_lut(warped_y - eps_y)) / (2.0 * eps_y);
        let perturbed_normal = self.perturb_normal(pos, base_normal, self.normal_perturbation);
        StrataSample {
            hardness,
            derivative_y,
            perturbed_normal,
            warped_y,
        }
    }
}

fn eval_layers_at_y(layers: &[StrataLayerConfig], period: f32, y_m: f32) -> f32 {
    let mut cursor = 0.0_f32;
    let wrapped = y_m.rem_euclid(period.max(1e-4));
    for (idx, layer) in layers.iter().enumerate() {
        let next = cursor + layer.thickness_m;
        if wrapped <= next || idx + 1 == layers.len() {
            let local_t = ((wrapped - cursor) / layer.thickness_m.max(1e-4)).clamp(0.0, 1.0);
            // Slight weathering bevel at upper/lower contact boundaries.
            let next_layer = &layers[(idx + 1) % layers.len()];
            let blend_edge = ((local_t - 0.85) / 0.15).clamp(0.0, 1.0);
            let smooth = blend_edge * blend_edge * (3.0 - 2.0 * blend_edge);
            return (layer.hardness + (next_layer.hardness - layer.hardness) * (0.5 * smooth))
                .clamp(HARDNESS_MIN, HARDNESS_MAX);
        }
        cursor = next;
    }
    0.55
}

/// Configuration for triplanar cliff vector displacement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriplanarCliffConfig {
    /// Maximum world-space displacement amplitude in meters.
    pub displacement_scale_m: f32,
    /// Triplanar normal power exponent (`1.0..=8.0`; higher = tighter projection transitions).
    pub triplanar_sharpness: f32,
    /// Spatial frequency of triplanar crag/fracture noise (`1 / meters`).
    pub detail_frequency: f32,
    /// Outward/inward ledge protrusion weight driven by `strata` hardness.
    pub strata_ledge_gain: f32,
    /// High-frequency rock fracture vector weight.
    pub fracture_gain: f32,
    /// Minimum slope angle (degrees) where cliff displacement ramps on (`0.0` = everywhere).
    pub slope_threshold_deg: f32,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for TriplanarCliffConfig {
    fn default() -> Self {
        Self {
            displacement_scale_m: 1.4,
            triplanar_sharpness: 4.0,
            detail_frequency: 0.16,
            strata_ledge_gain: 0.75,
            fracture_gain: 0.55,
            slope_threshold_deg: 42.0,
            seed: 2701,
        }
    }
}

/// Compute triplanar 3D rock fracture & strata-ledge vector displacement at `(pos, normal)`.
///
/// Combines:
/// 1. Power-weighted triplanar projection (`|N|^p`) over YZ, XZ, and XY rock fracture fields,
/// 2. Differential strata protrusion (`hard caprock` protrudes outward, `soft shale` recesses),
/// 3. Smooth slope ramp above `cfg.slope_threshold_deg` so flat valleys remain undistorted.
#[must_use]
pub fn compute_triplanar_displacement(
    pos: Vec3,
    normal: Vec3,
    strata: &StrataStack,
    cfg: &TriplanarCliffConfig,
) -> Vec3 {
    let n = normal.normalize_or(Vec3::Y);
    let slope_deg = libm::acosf(n.y.clamp(-1.0, 1.0)).to_degrees();
    let slope_mask = if cfg.slope_threshold_deg <= 0.0 {
        1.0
    } else {
        let lo = (cfg.slope_threshold_deg - 10.0).max(0.0);
        let hi = (cfg.slope_threshold_deg + 12.0).max(lo + 1.0);
        let t = ((slope_deg - lo) / (hi - lo)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    if slope_mask <= 1e-5 || cfg.displacement_scale_m.abs() <= 1e-6 {
        return Vec3::ZERO;
    }

    let p = cfg.triplanar_sharpness.clamp(1.0, 8.0);
    let raw_w = Vec3::new(
        libm::powf(n.x.abs(), p),
        libm::powf(n.y.abs(), p),
        libm::powf(n.z.abs(), p),
    );
    let w_sum = raw_w.x + raw_w.y + raw_w.z;
    let w = if w_sum > 1e-6 { raw_w / w_sum } else { Vec3::Y };

    let f = cfg.detail_frequency.max(1e-4);
    let s0 = fold_seed_u64(cfg.seed);
    let s1 = fold_seed_u64(cfg.seed ^ 0x517C_C1B7_2722_0A95);
    let s2 = fold_seed_u64(cfg.seed ^ 0xA24B_AED4_963E_E407);

    // Three orthogonal 2D vector projections (YZ, XZ, XY)
    let yz_a = sample_basis_2d(NoiseBasis::Voronoi, pos.y * f, pos.z * f, s0);
    let yz_b = sample_basis_2d(NoiseBasis::Gradient, pos.y * f * 2.1, pos.z * f * 2.1, s1);
    let disp_yz = Vec3::new(yz_a * 0.65 + yz_b * 0.35, yz_b * 0.25, yz_a * 0.20) * n.x.signum();

    let xz_a = sample_basis_2d(NoiseBasis::Simplex, pos.x * f, pos.z * f, s1);
    let xz_b = sample_basis_2d(NoiseBasis::Voronoi, pos.x * f * 1.9, pos.z * f * 1.9, s2);
    let disp_xz = Vec3::new(xz_a * 0.15, xz_a * 0.55 + xz_b * 0.35, xz_b * 0.15);

    let xy_a = sample_basis_2d(NoiseBasis::Voronoi, pos.x * f, pos.y * f, s2);
    let xy_b = sample_basis_2d(NoiseBasis::Gradient, pos.x * f * 2.1, pos.y * f * 2.1, s0);
    let disp_xy = Vec3::new(xy_a * 0.20, xy_b * 0.25, xy_a * 0.65 + xy_b * 0.35) * n.z.signum();

    let fracture_vec = (disp_yz * w.x + disp_xz * w.y + disp_xy * w.z) * cfg.fracture_gain;

    // Differential strata protrusion: hard caprock juts out along horizontal normal, soft shale undercuts.
    let hardness = strata.sample_hardness(pos);
    let strata_bias = (hardness - 0.55) * 2.0; // [-0.9, +0.9]
    let horiz_n = Vec3::new(n.x, 0.0, n.z).normalize_or(Vec3::ZERO);
    let strata_vec = horiz_n * (strata_bias * cfg.strata_ledge_gain);

    (fracture_vec + strata_vec) * (cfg.displacement_scale_m * slope_mask)
}

/// GPU uniform layout matching [`TRIPLANAR_CLIFF_DISPLACE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuTriplanarCliffUniforms {
    /// `[vertex_count, lut_len, folded_seed, 0]`
    pub counts: [u32; 4],
    /// `[displacement_scale_m, triplanar_sharpness, detail_frequency, strata_ledge_gain]`
    pub params0: [f32; 4],
    /// `[fracture_gain, slope_threshold_deg, lut_period_m, fold_amplitude_m]`
    pub params1: [f32; 4],
    /// `[fold_frequency, dip_tilt_x, dip_tilt_z, 0.0]`
    pub params2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuTriplanarCliffUniforms>() == 64);

/// WGSL compute shader (`cs_triplanar_cliff_displace`) applying stratified rock-hardness
/// evaluation and triplanar 3D vector displacement onto vertex position & normal streams.
pub const TRIPLANAR_CLIFF_DISPLACE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain 2.7D Triplanar Cliff Vector Displacement Shader
struct TriplanarCliffUniforms {
    counts: vec4<u32>,  // [vertex_count, lut_len, seed, 0]
    params0: vec4<f32>, // [disp_scale, sharpness, detail_freq, strata_ledge_gain]
    params1: vec4<f32>, // [fracture_gain, slope_thresh_deg, lut_period_m, fold_amp_m]
    params2: vec4<f32>, // [fold_freq, dip_x, dip_z, 0.0]
};

@group(0) @binding(0) var<uniform> u_cliff: TriplanarCliffUniforms;
@group(0) @binding(1) var<storage, read> strata_lut: array<f32>;
@group(0) @binding(2) var<storage, read> in_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> in_normals: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_normals: array<vec4<f32>>;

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

fn sample_strata_hardness(pos: vec3<f32>) -> f32 {
    let lut_len = max(u_cliff.counts.y, 1u);
    let period = max(u_cliff.params1.z, 0.5);
    let fold_freq = max(u_cliff.params2.x, 1e-5);
    let fold_amp = max(u_cliff.params1.w, 0.0);
    let seed = u_cliff.counts.z;
    let fold = gradient_2d(pos.x * fold_freq, pos.z * fold_freq, seed) * fold_amp
        + pos.x * u_cliff.params2.y + pos.z * u_cliff.params2.z;
    let warped_y = pos.y + fold;
    let phase = fract(warped_y / period);
    let f_idx = phase * f32(lut_len);
    let i0 = u32(floor(f_idx)) % lut_len;
    let i1 = (i0 + 1u) % lut_len;
    let t = fract(f_idx);
    return clamp(mix(strata_lut[i0], strata_lut[i1], t), 0.1, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn cs_triplanar_cliff_displace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_cliff.counts.x) {
        return;
    }

    let pos = in_positions[idx].xyz;
    let raw_n = in_normals[idx].xyz;
    let n_len = length(raw_n);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n / n_len, n_len > 1e-5);

    let slope_deg = degrees(acos(clamp(n.y, -1.0, 1.0)));
    let thresh = u_cliff.params1.y;
    var slope_mask = 1.0;
    if (thresh > 0.0) {
        let lo = max(thresh - 10.0, 0.0);
        let hi = max(thresh + 12.0, lo + 1.0);
        let t = clamp((slope_deg - lo) / (hi - lo), 0.0, 1.0);
        slope_mask = t * t * (3.0 - 2.0 * t);
    }

    let p = clamp(u_cliff.params0.y, 1.0, 8.0);
    let rw = vec3<f32>(pow(abs(n.x), p), pow(abs(n.y), p), pow(abs(n.z), p));
    let w_sum = rw.x + rw.y + rw.z;
    let w = select(vec3<f32>(0.0, 1.0, 0.0), rw / w_sum, w_sum > 1e-6);

    let f = max(u_cliff.params0.z, 1e-4);
    let s0 = u_cliff.counts.z;
    let s1 = s0 ^ 1367130517u;
    let s2 = s0 ^ 2722868948u;

    let yz_a = voronoi_f1_2d(pos.y * f, pos.z * f, s0);
    let yz_b = gradient_2d(pos.y * f * 2.1, pos.z * f * 2.1, s1);
    let sx = select(1.0, -1.0, n.x < 0.0);
    let disp_yz = vec3<f32>(yz_a * 0.65 + yz_b * 0.35, yz_b * 0.25, yz_a * 0.20) * sx;

    let xz_a = gradient_2d(pos.x * f, pos.z * f, s1);
    let xz_b = voronoi_f1_2d(pos.x * f * 1.9, pos.z * f * 1.9, s2);
    let disp_xz = vec3<f32>(xz_a * 0.15, xz_a * 0.55 + xz_b * 0.35, xz_b * 0.15);

    let xy_a = voronoi_f1_2d(pos.x * f, pos.y * f, s2);
    let xy_b = gradient_2d(pos.x * f * 2.1, pos.y * f * 2.1, s0);
    let sz = select(1.0, -1.0, n.z < 0.0);
    let disp_xy = vec3<f32>(xy_a * 0.20, xy_b * 0.25, xy_a * 0.65 + xy_b * 0.35) * sz;

    let fracture = (disp_yz * w.x + disp_xz * w.y + disp_xy * w.z) * u_cliff.params1.x;
    let hardness = sample_strata_hardness(pos);
    let strata_bias = (hardness - 0.55) * 2.0;
    let h_vec = vec2<f32>(n.x, n.z);
    let h_len = length(h_vec);
    let horiz_n = select(vec3<f32>(0.0), vec3<f32>(n.x / h_len, 0.0, n.z / h_len), h_len > 1e-5);
    let strata_disp = horiz_n * (strata_bias * u_cliff.params0.w);

    let disp = (fracture + strata_disp) * (u_cliff.params0.x * slope_mask);
    out_positions[idx] = vec4<f32>(pos + disp, 1.0);

    let eps = 0.25;
    let ds_dx = (sample_strata_hardness(pos + vec3<f32>(eps, 0.0, 0.0)) - sample_strata_hardness(pos - vec3<f32>(eps, 0.0, 0.0))) / (2.0 * eps);
    let ds_dy = (sample_strata_hardness(pos + vec3<f32>(0.0, eps, 0.0)) - sample_strata_hardness(pos - vec3<f32>(0.0, eps, 0.0))) / (2.0 * eps);
    let ds_dz = (sample_strata_hardness(pos + vec3<f32>(0.0, 0.0, eps)) - sample_strata_hardness(pos - vec3<f32>(0.0, 0.0, eps))) / (2.0 * eps);
    let grad_s = vec3<f32>(ds_dx, ds_dy, ds_dz);
    let tan_g = grad_s - n * dot(grad_s, n);
    let perturbed = normalize(n + tan_g * (0.35 * clamp(1.0 - abs(n.y), 0.15, 1.0)));
    out_normals[idx] = vec4<f32>(perturbed, 0.0);
}
"#;

// ---------------------------------------------------------------------------
// Sparse 2.7D Surface-Nets Cliff Skirts (Wild Bet 4)
// ---------------------------------------------------------------------------

/// Configuration controlling sparse 2.7D Surface-Nets cliff skirt detection and meshing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CliffSkirtConfig {
    /// Heightfield grid cells per tile side (`>= 4`).
    pub tile_cells: u32,
    /// Slope threshold in degrees triggering sparse 2.7D skirt extraction (default `65.0`).
    pub steep_slope_deg: f32,
    /// Surface-Nets 3D voxel size in world meters.
    pub voxel_size_m: f32,
    /// Maximum overhang undercut / caprock protrusion depth in meters.
    pub overhang_depth_m: f32,
    /// Differential strata ledge protrusion amplitude in meters.
    pub strata_ledge_m: f32,
    /// Optional arch/cavity carving radius inside steep soft-shale cliff faces (meters).
    pub arch_carve_radius_m: f32,
    /// Deterministic seed for rock cavity / overhang carving.
    pub seed: u64,
}

impl Default for CliffSkirtConfig {
    fn default() -> Self {
        Self {
            tile_cells: 16,
            steep_slope_deg: 65.0,
            voxel_size_m: 1.5,
            overhang_depth_m: 3.5,
            strata_ledge_m: 1.6,
            arch_carve_radius_m: 2.2,
            seed: 4404,
        }
    }
}

/// Extracted 3D Surface-Nets cliff overhang/arch skirt mesh aligned seamlessly to a heightfield tile.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CliffSkirtMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub tile_coord: [u32; 2],
}

impl CliffSkirtMesh {
    /// Number of triangles in the extracted skirt mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Return sorted topological boundary vertex indices (vertices incident to unshared half-edges).
    #[must_use]
    pub fn topological_border_vertices(&self) -> Vec<u32> {
        let mut dir_edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for tri in self.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]];
            *dir_edges.entry((a, b)).or_insert(0) += 1;
            *dir_edges.entry((b, c)).or_insert(0) += 1;
            *dir_edges.entry((c, a)).or_insert(0) += 1;
        }
        let mut border = std::collections::BTreeSet::new();
        for &(u, v) in dir_edges.keys() {
            if !dir_edges.contains_key(&(v, u)) {
                border.insert(u);
                border.insert(v);
            }
        }
        border.into_iter().collect()
    }
}

/// Detect `[tx, tz]` tile coordinates where `slope > cfg.steep_slope_deg` (default `65 deg`)
/// or `overhang_mask > 0.5`.
#[must_use]
pub fn detect_steep_tiles(
    height: &HeightField,
    overhang_mask: Option<&MaskField>,
    cfg: &CliffSkirtConfig,
) -> Vec<[u32; 2]> {
    if height.width < 2 || height.height < 2 {
        return Vec::new();
    }
    let tile_c = cfg.tile_cells.max(4);
    let tiles_x = (height.width - 1).div_ceil(tile_c);
    let tiles_z = (height.height - 1).div_ceil(tile_c);
    let mask_ok =
        overhang_mask.is_some_and(|m| m.width == height.width && m.height == height.height);

    let mut out = Vec::new();
    for tz in 0..tiles_z {
        let z0 = tz * tile_c;
        let z1 = ((tz + 1) * tile_c).min(height.height - 1);
        for tx in 0..tiles_x {
            let x0 = tx * tile_c;
            let x1 = ((tx + 1) * tile_c).min(height.width - 1);

            let mut is_steep = false;
            'scan: for gz in z0..=z1 {
                for gx in x0..=x1 {
                    if height.slope_degrees_at_cell(gx, gz) > cfg.steep_slope_deg {
                        is_steep = true;
                        break 'scan;
                    }
                    if mask_ok && overhang_mask.is_some_and(|m| m.get_f32(gx, gz) > 0.5) {
                        is_steep = true;
                        break 'scan;
                    }
                }
            }
            if is_steep {
                out.push([tx, tz]);
            }
        }
    }
    out
}

/// Extract sparse 2.7D Surface-Nets cliff skirt meshes for all steep/overhang tiles.
#[must_use]
pub fn extract_cliff_skirts(
    height: &HeightField,
    strata: &StrataStack,
    overhang_mask: Option<&MaskField>,
    cfg: &CliffSkirtConfig,
) -> Vec<CliffSkirtMesh> {
    extract_cliff_skirts_with_hardness(height, overhang_mask, cfg, &|p| strata.sample_hardness(p))
}

pub(crate) fn extract_cliff_skirts_with_hardness(
    height: &HeightField,
    overhang_mask: Option<&MaskField>,
    cfg: &CliffSkirtConfig,
    hardness: &impl Fn(Vec3) -> f32,
) -> Vec<CliffSkirtMesh> {
    let tiles = detect_steep_tiles(height, overhang_mask, cfg);
    tiles
        .into_iter()
        .filter_map(|coord| {
            extract_cliff_skirt_with_hardness(height, overhang_mask, coord, cfg, hardness)
        })
        .collect()
}

/// Extract one Surface-Nets cliff skirt for tile `tile_coord`, snapping boundary vertices
/// analytically to `height` to guarantee zero cracks against surrounding 2.5D terrain.
#[must_use]
pub fn extract_cliff_skirt_for_tile(
    height: &HeightField,
    strata: &StrataStack,
    overhang_mask: Option<&MaskField>,
    tile_coord: [u32; 2],
    cfg: &CliffSkirtConfig,
) -> Option<CliffSkirtMesh> {
    extract_cliff_skirt_with_hardness(height, overhang_mask, tile_coord, cfg, &|p| {
        strata.sample_hardness(p)
    })
}

fn extract_cliff_skirt_with_hardness(
    height: &HeightField,
    overhang_mask: Option<&MaskField>,
    tile_coord: [u32; 2],
    cfg: &CliffSkirtConfig,
    hardness: &impl Fn(Vec3) -> f32,
) -> Option<CliffSkirtMesh> {
    if height.width < 2 || height.height < 2 {
        return None;
    }
    let tile_c = cfg.tile_cells.max(4);
    let x0 = tile_coord[0].saturating_mul(tile_c);
    let z0 = tile_coord[1].saturating_mul(tile_c);
    if x0 >= height.width - 1 || z0 >= height.height - 1 {
        return None;
    }
    let x1 = (x0 + tile_c).min(height.width - 1);
    let z1 = (z0 + tile_c).min(height.height - 1);

    let min_xz = height.cell_world_pos(x0, z0);
    let max_xz = height.cell_world_pos(x1, z1);
    let vs = cfg.voxel_size_m.clamp(0.4, 6.0);

    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    let mut steepest_pos = (min_xz + max_xz) * 0.5;
    let mut steepest_deg = 0.0_f32;
    let mask_ok =
        overhang_mask.is_some_and(|m| m.width == height.width && m.height == height.height);

    for gz in z0..=z1 {
        for gx in x0..=x1 {
            let h = height.get_clamped(gx as i32, gz as i32);
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            let s = height.slope_degrees_at_cell(gx, gz);
            if s > steepest_deg {
                steepest_deg = s;
                steepest_pos = height.cell_world_pos(gx, gz);
            }
        }
    }

    if !min_h.is_finite() || !max_h.is_finite() {
        return None;
    }

    let y_pad = (cfg.overhang_depth_m.max(0.0) + vs * 4.0).max(6.0);
    let y_min = min_h - y_pad;
    let y_max = max_h + y_pad;

    let origin = Vec3::new(min_xz.x - vs, y_min, min_xz.y - vs);
    let nx = (((max_xz.x - min_xz.x) / vs).ceil() as usize + 2).clamp(4, 96);
    let ny = (((y_max - y_min) / vs).ceil() as usize + 1).clamp(4, 96);
    let nz = (((max_xz.y - min_xz.y) / vs).ceil() as usize + 2).clamp(4, 96);

    let arch_center_y = 0.45 * min_h + 0.55 * max_h;
    let arch_center = Vec3::new(steepest_pos.x, arch_center_y, steepest_pos.y);

    let sdf = CliffSkirtSdf {
        height,
        hardness,
        overhang_mask: if mask_ok { overhang_mask } else { None },
        tile_min_xz: min_xz,
        tile_max_xz: max_xz,
        border_margin: (vs * 1.35).max(height.cell_size * 0.75),
        steep_slope_deg: cfg.steep_slope_deg,
        overhang_depth_m: cfg.overhang_depth_m.max(0.0),
        strata_ledge_m: cfg.strata_ledge_m.max(0.0),
        arch_center,
        arch_radius_m: cfg.arch_carve_radius_m.max(0.0),
        seed32: fold_seed_u64(cfg.seed),
    };

    let mut chunk = extract_surface_nets_chunk(origin, [nx, ny, nz], vs, &sdf);
    if chunk.indices.is_empty() {
        return None;
    }

    // Snap topological border vertices and out-of-tile skirt perimeter vertices analytically
    // onto the base HeightField so the 3D skirt stitches with zero cracks.
    let mut border_flags = vec![false; chunk.positions.len()];
    {
        let mut dir_edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for tri in chunk.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]];
            *dir_edges.entry((a, b)).or_insert(0) += 1;
            *dir_edges.entry((b, c)).or_insert(0) += 1;
            *dir_edges.entry((c, a)).or_insert(0) += 1;
        }
        for &(u, v) in dir_edges.keys() {
            if !dir_edges.contains_key(&(v, u)) {
                border_flags[u as usize] = true;
                border_flags[v as usize] = true;
            }
        }
    }

    let snap_collar = (vs * 1.15).max(height.cell_size * 0.5);
    for (idx, pos) in chunk.positions.iter_mut().enumerate() {
        let clamped_x = pos.x.clamp(min_xz.x, max_xz.x);
        let cz = pos.z.clamp(min_xz.y, max_xz.y);
        let dist_edge = (clamped_x - min_xz.x)
            .min(max_xz.x - clamped_x)
            .min(cz - min_xz.y)
            .min(max_xz.y - cz);
        let outside_tile =
            pos.x < min_xz.x || pos.x > max_xz.x || pos.z < min_xz.y || pos.z > max_xz.y;

        if border_flags[idx] || outside_tile || dist_edge <= snap_collar {
            pos.x = clamped_x;
            pos.z = cz;
            let xz = Vec2::new(pos.x, pos.z);
            let base_h = height.sample_bilinear(xz);
            let base_n = height.normal_at(xz);
            if border_flags[idx] || outside_tile {
                pos.y = base_h;
                chunk.normals[idx] = base_n;
            } else {
                let t = 1.0 - (dist_edge / snap_collar).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                pos.y = pos.y + (base_h - pos.y) * s;
                chunk.normals[idx] = chunk.normals[idx].lerp(base_n, s).normalize_or(base_n);
            }
        }
    }

    // Remove any degenerate collapsed triangles produced by clamping edge corners.
    let mut clean_indices = Vec::with_capacity(chunk.indices.len());
    for tri in chunk.indices.chunks_exact(3) {
        let a = chunk.positions[tri[0] as usize];
        let b = chunk.positions[tri[1] as usize];
        let c = chunk.positions[tri[2] as usize];
        let area2 = (b - a).cross(c - a).length_squared();
        if area2 > 1e-10 {
            clean_indices.extend_from_slice(tri);
        }
    }
    if clean_indices.is_empty() {
        return None;
    }

    // Compact referenced vertices and re-verify topological boundary vertices are snapped crack-free.
    let mut remap = vec![u32::MAX; chunk.positions.len()];
    let mut compact_pos = Vec::new();
    let mut compact_norm = Vec::new();
    for idx in &mut clean_indices {
        let old = *idx as usize;
        if remap[old] == u32::MAX {
            remap[old] = compact_pos.len() as u32;
            compact_pos.push(chunk.positions[old]);
            compact_norm.push(chunk.normals[old]);
        }
        *idx = remap[old];
    }

    let mut mesh = CliffSkirtMesh {
        positions: compact_pos,
        normals: compact_norm,
        indices: clean_indices,
        tile_coord,
    };
    for v_idx in mesh.topological_border_vertices() {
        let p = &mut mesh.positions[v_idx as usize];
        p.x = p.x.clamp(min_xz.x, max_xz.x);
        p.z = p.z.clamp(min_xz.y, max_xz.y);
        let xz = Vec2::new(p.x, p.z);
        p.y = height.sample_bilinear(xz);
        mesh.normals[v_idx as usize] = height.normal_at(xz);
    }

    Some(mesh)
}

struct CliffSkirtSdf<'a, F> {
    height: &'a HeightField,
    hardness: &'a F,
    overhang_mask: Option<&'a MaskField>,
    tile_min_xz: Vec2,
    tile_max_xz: Vec2,
    border_margin: f32,
    steep_slope_deg: f32,
    overhang_depth_m: f32,
    strata_ledge_m: f32,
    arch_center: Vec3,
    arch_radius_m: f32,
    seed32: u32,
}

impl<F: Fn(Vec3) -> f32> SdfField for CliffSkirtSdf<'_, F> {
    fn sample(&self, pos: Vec3) -> f32 {
        let xz = Vec2::new(pos.x, pos.z);
        let h_base = self.height.sample_bilinear(xz);
        let grad = self.height.gradient_at(xz);
        let eikonal = libm::sqrtf(1.0 + grad.length_squared().min(16.0));
        let mut d = (pos.y - h_base) / eikonal;

        // Smooth fade to zero at and outside the tile perimeter so border matches base HeightField.
        let dx = (pos.x - self.tile_min_xz.x).min(self.tile_max_xz.x - pos.x);
        let dz = (pos.z - self.tile_min_xz.y).min(self.tile_max_xz.y - pos.z);
        let min_d = dx.min(dz);
        if min_d <= 0.0 {
            return d;
        }
        let u = (min_d / self.border_margin.max(1e-4)).clamp(0.0, 1.0);
        let border_fade = u * u * (3.0 - 2.0 * u);

        let slope_deg = libm::atan2f(grad.length(), 1.0).to_degrees();
        let mut steep_w = ((slope_deg - (self.steep_slope_deg - 15.0)) / 20.0).clamp(0.0, 1.0);
        if let Some(mask) = self.overhang_mask {
            let ext = self
                .height
                .world_extent()
                .max(Vec2::splat(self.height.cell_size));
            let mu = ((pos.x - self.height.bounds_min.x) / ext.x).clamp(0.0, 1.0);
            let mv = ((pos.z - self.height.bounds_min.y) / ext.y).clamp(0.0, 1.0);
            steep_w = steep_w.max(mask.sample_bilinear_uv(mu, mv).clamp(0.0, 1.0));
        }

        let active = steep_w * border_fade;
        if active <= 1e-4 {
            return d;
        }

        // 1. Differential strata ledges: hard caprock pushes outward (<0 solid), soft shale recesses (>0 air).
        let hardness = (self.hardness)(pos);
        let ledge_bias = (hardness - 0.55) * 2.0; // negative in shale, positive in caprock
        d -= ledge_bias * self.strata_ledge_m * active;

        // 2. Soft-shale undercut overhang pocket & cliff-face cavity/arch carving.
        if self.overhang_depth_m > 1e-4 && hardness < 0.55 {
            let shale_w = ((0.55 - hardness) / 0.45).clamp(0.0, 1.0);
            let pocket = 0.5
                + 0.5
                    * sample_basis_2d(
                        NoiseBasis::Gradient,
                        pos.x * 0.08,
                        pos.z * 0.08,
                        self.seed32,
                    );
            d += self.overhang_depth_m * 0.45 * shale_w * pocket * active;
        }

        if self.arch_radius_m > 0.25 {
            let arch_dist = (pos - self.arch_center).length();
            let cavity = self.arch_radius_m - arch_dist;
            if cavity > 0.0 {
                d = d.max(cavity * border_fade);
            }
        }

        d
    }
}

// ---------------------------------------------------------------------------
// Auto-Civil-Engineer (Wild Bet 3)
// ---------------------------------------------------------------------------

/// Civil-engineering macro structure placed automatically from road grade, cut/fill, and strata hardness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CivilStructureKind {
    Bridge,
    TunnelPortal,
    RetainingWall,
    Guardrail,
}

/// World-space civil structure placement instance generated by [`plan_civil_structures`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CivilStructureInstance {
    pub kind: CivilStructureKind,
    pub position: Vec3,
    pub forward: Vec3,
    pub normal: Vec3,
    pub span_length_m: f32,
    pub width_m: f32,
    pub height_m: f32,
    pub road_index: usize,
    pub arc_length_start: f32,
    pub arc_length_end: f32,
    pub foundation_hardness: f32,
}

/// Plan bridges, tunnel portals, retaining walls, and guardrails along graded roads
/// using terrain relief, cut/fill height, curvature, and [`StrataStack`] rock hardness.
#[must_use]
pub fn plan_civil_structures(
    height: &HeightField,
    roads: &[GradedRoadPolyline],
    strata: &StrataStack,
) -> Vec<CivilStructureInstance> {
    let mut out = Vec::new();
    for (road_index, road) in roads.iter().enumerate() {
        let stations = &road.stations;
        if stations.is_empty() {
            continue;
        }
        let w_r = road.profile.roadway_edge();
        let w_s = road.profile.shoulder_outer();
        let w_d = road.profile.ditch_outer();

        // 1. Bridges across tagged BridgeSpan or deep valley fill (> 4.0m above terrain).
        let is_bridge_st = |idx: usize| -> bool {
            let st = stations[idx];
            let g_h = height.sample_bilinear(st.position).min(st.ground_elevation);
            st.structure == RoadStructureTag::BridgeSpan || (st.elevation - g_h) > 4.0
        };
        let mut i = 0_usize;
        while i < stations.len() {
            if !is_bridge_st(i) {
                i += 1;
                continue;
            }
            let start = i;
            let mut end = i;
            while end + 1 < stations.len() && is_bridge_st(end + 1) {
                end += 1;
            }
            let mid = (start + end) / 2;
            let st_mid = stations[mid];
            let st_a = stations[start];
            let st_b = stations[end];
            let span_len = (st_b.arc_length - st_a.arc_length).max(w_r * 2.0);
            let mut max_clear = 1.0_f32;
            for st in &stations[start..=end] {
                let gh = height.sample_bilinear(st.position).min(st.ground_elevation);
                max_clear = max_clear.max(st.elevation - gh);
            }
            let h_a =
                strata.sample_hardness(Vec3::new(st_a.position.x, st_a.elevation, st_a.position.y));
            let h_b =
                strata.sample_hardness(Vec3::new(st_b.position.x, st_b.elevation, st_b.position.y));
            let fwd =
                Vec3::new(st_mid.tangent.x, st_mid.grade, st_mid.tangent.y).normalize_or(Vec3::X);
            out.push(CivilStructureInstance {
                kind: CivilStructureKind::Bridge,
                position: Vec3::new(st_mid.position.x, st_mid.elevation, st_mid.position.y),
                forward: fwd,
                normal: Vec3::Y,
                span_length_m: span_len,
                width_m: w_r * 2.0 + 1.5,
                height_m: max_clear.clamp(2.0, 80.0),
                road_index,
                arc_length_start: st_a.arc_length,
                arc_length_end: st_b.arc_length,
                foundation_hardness: 0.5 * (h_a + h_b),
            });
            i = end + 1;
        }

        // 2. Tunnel Portals at entry & exit of TunnelPortal or deep cut (> 10.0m overburden).
        let is_tunnel_st = |idx: usize| -> bool {
            let st = stations[idx];
            let g_h = height.sample_bilinear(st.position).max(st.ground_elevation);
            st.structure == RoadStructureTag::TunnelPortal || (g_h - st.elevation) > 10.0
        };
        let mut ti = 0_usize;
        while ti < stations.len() {
            if !is_tunnel_st(ti) {
                ti += 1;
                continue;
            }
            let start = ti;
            let mut end = ti;
            while end + 1 < stations.len() && is_tunnel_st(end + 1) {
                end += 1;
            }
            let st_in = stations[start];
            let st_out = stations[end];
            let fwd_in =
                Vec3::new(st_in.tangent.x, st_in.grade, st_in.tangent.y).normalize_or(Vec3::X);
            let hard_in = strata.sample_hardness(Vec3::new(
                st_in.position.x,
                st_in.elevation,
                st_in.position.y,
            ));
            out.push(CivilStructureInstance {
                kind: CivilStructureKind::TunnelPortal,
                position: Vec3::new(st_in.position.x, st_in.elevation, st_in.position.y),
                forward: fwd_in,
                normal: -fwd_in,
                span_length_m: 6.0,
                width_m: w_r * 2.0 + 2.0,
                height_m: 6.2,
                road_index,
                arc_length_start: st_in.arc_length,
                arc_length_end: st_in.arc_length + 4.0,
                foundation_hardness: hard_in,
            });
            if end > start {
                let fwd_out = Vec3::new(st_out.tangent.x, st_out.grade, st_out.tangent.y)
                    .normalize_or(Vec3::X);
                let hard_out = strata.sample_hardness(Vec3::new(
                    st_out.position.x,
                    st_out.elevation,
                    st_out.position.y,
                ));
                out.push(CivilStructureInstance {
                    kind: CivilStructureKind::TunnelPortal,
                    position: Vec3::new(st_out.position.x, st_out.elevation, st_out.position.y),
                    forward: fwd_out,
                    normal: fwd_out,
                    span_length_m: 6.0,
                    width_m: w_r * 2.0 + 2.0,
                    height_m: 6.2,
                    road_index,
                    arc_length_start: (st_out.arc_length - 4.0).max(0.0),
                    arc_length_end: st_out.arc_length,
                    foundation_hardness: hard_out,
                });
            }
            ti = end + 1;
        }

        // 3. Retaining Walls (modulated by strata hardness) & Guardrails on normal roadway stations.
        let mut last_wall_s = -100.0_f32;
        let mut last_rail_s = -100.0_f32;
        for (idx, st) in stations.iter().enumerate() {
            if is_bridge_st(idx) || is_tunnel_st(idx) {
                continue;
            }
            let n_side = Vec2::new(-st.tangent.y, st.tangent.x);
            let fwd = Vec3::new(st.tangent.x, st.grade, st.tangent.y).normalize_or(Vec3::X);

            if st.arc_length - last_wall_s >= 8.0 {
                for side in [-1.0_f32, 1.0_f32] {
                    let wall_xz = st.position + n_side * (side * (w_d + 0.5));
                    let probe_xz = st.position + n_side * (side * (w_d + 3.0));
                    let h_probe = height.sample_bilinear(probe_xz);
                    let cut_h = h_probe - st.elevation;
                    let strata_h =
                        strata.sample_hardness(Vec3::new(probe_xz.x, h_probe, probe_xz.y));
                    // Soft shale requires retaining walls at shallower cuts (~1.6m) than solid caprock (~2.6m).
                    let req_cut = 1.5 + 1.2 * strata_h;
                    if cut_h >= req_cut {
                        let wall_y = height.sample_bilinear(wall_xz).min(st.elevation + 0.25);
                        out.push(CivilStructureInstance {
                            kind: CivilStructureKind::RetainingWall,
                            position: Vec3::new(wall_xz.x, wall_y, wall_xz.y),
                            forward: fwd,
                            normal: Vec3::new(-n_side.x * side, 0.0, -n_side.y * side),
                            span_length_m: 8.0,
                            width_m: 0.85,
                            height_m: cut_h.clamp(1.5, 8.0),
                            road_index,
                            arc_length_start: st.arc_length,
                            arc_length_end: st.arc_length + 8.0,
                            foundation_hardness: strata_h,
                        });
                        last_wall_s = st.arc_length;
                        break;
                    }
                }
            }

            if st.arc_length - last_rail_s >= 6.0 {
                let candidate_side = if st.curvature.abs() >= 0.005 {
                    Some(-st.curvature.signum())
                } else {
                    [-1.0_f32, 1.0_f32].into_iter().find(|&side| {
                        let p = st.position + n_side * (side * (w_d + 2.5));
                        (st.elevation - height.sample_bilinear(p)) >= 1.25
                    })
                };
                if let Some(side) = candidate_side {
                    let probe_xz = st.position + n_side * (side * (w_d + 2.5));
                    let h_outer = height.sample_bilinear(probe_xz);
                    if (st.elevation - h_outer) >= 0.45 {
                        let rail_xz =
                            st.position + n_side * (side * (w_r + 0.5 * (w_s - w_r).max(0.5)));
                        let rail_y = height.sample_bilinear(rail_xz);
                        let hard = strata.sample_hardness(Vec3::new(rail_xz.x, rail_y, rail_xz.y));
                        out.push(CivilStructureInstance {
                            kind: CivilStructureKind::Guardrail,
                            position: Vec3::new(rail_xz.x, rail_y, rail_xz.y),
                            forward: fwd,
                            normal: Vec3::new(-n_side.x * side, 0.0, -n_side.y * side),
                            span_length_m: 6.0,
                            width_m: 0.25,
                            height_m: 0.80,
                            road_index,
                            arc_length_start: st.arc_length,
                            arc_length_end: st.arc_length + 6.0,
                            foundation_hardness: hard,
                        });
                        last_rail_s = st.arc_length;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;
    use crate::roads::{RoadSpline, RoadStation, RoadWidthProfile, refit_road_elevation};

    #[test]
    fn strata_stack_bounds_contrast_and_normal_perturbation() {
        let strata = StrataStack::default();
        let mut min_s = f32::INFINITY;
        let mut max_s = f32::NEG_INFINITY;
        for step in 0..80 {
            let y = step as f32 * 0.4;
            let s = strata.sample_hardness(Vec3::new(32.0, y, 48.0));
            assert!(
                (0.1..=1.0).contains(&s),
                "strata hardness {s} outside [0.1, 1.0]"
            );
            min_s = min_s.min(s);
            max_s = max_s.max(s);
        }
        assert!(
            max_s - min_s > 0.55,
            "expected alternating hard caprock and soft shale contrast ({min_s}..{max_s})"
        );

        let base_n = Vec3::new(1.0, 0.25, 0.0).normalize();
        let sample = strata.sample(Vec3::new(24.0, 7.2, 16.0), base_n);
        assert!(sample.perturbed_normal.is_normalized());
        assert!(sample.perturbed_normal.dot(base_n) > 0.7);
    }

    #[test]
    fn triplanar_displacement_is_deterministic_and_wgsl_validates() {
        let summary =
            validate_wgsl_naga("triplanar_cliff_displace", TRIPLANAR_CLIFF_DISPLACE_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_triplanar_cliff_displace"]);

        let strata = StrataStack::default();
        let cfg = TriplanarCliffConfig::default();

        // Flat ground (slope = 0 deg) produces zero displacement.
        let flat =
            compute_triplanar_displacement(Vec3::new(50.0, 10.0, 50.0), Vec3::Y, &strata, &cfg);
        assert_eq!(flat, Vec3::ZERO);

        // Steep cliff face produces deterministic non-zero 3D vector displacement.
        let pos = Vec3::new(42.0, 18.5, 71.0);
        let cliff_n = Vec3::new(0.95, 0.2, 0.24).normalize();
        let d1 = compute_triplanar_displacement(pos, cliff_n, &strata, &cfg);
        let d2 = compute_triplanar_displacement(pos, cliff_n, &strata, &cfg);
        assert_eq!(d1, d2);
        assert!(
            d1.length() > 0.02,
            "expected non-zero cliff displacement, got {d1:?}"
        );
        assert!(d1.is_finite());
    }

    #[test]
    fn sparse_cliff_skirts_extract_steep_tiles_and_snap_borders_crack_free() {
        // 32x32 heightfield: left tile flat (0 deg), right tile steep cliff (> 72 deg)!
        let w = 32_u32;
        let h = 32_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let x = gx as f32 * 2.0;
                // Flat up to x=36m, sharp vertical cliff step at x=36..42m (slope > 75 deg), plateau at 28m
                let t = ((x - 36.0) / 6.0).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                hf.set(gx, gz, 28.0 * s);
            }
        }

        let cfg = CliffSkirtConfig {
            tile_cells: 16,
            steep_slope_deg: 65.0,
            voxel_size_m: 1.5,
            overhang_depth_m: 3.0,
            strata_ledge_m: 1.5,
            arch_carve_radius_m: 2.0,
            seed: 77,
        };
        let strata = StrataStack::default();

        let steep_tiles = detect_steep_tiles(&hf, None, &cfg);
        assert!(
            !steep_tiles.contains(&[0, 0]),
            "flat tile [0, 0] must not trigger sparse cliff skirt"
        );
        assert!(
            steep_tiles.contains(&[1, 0]) || steep_tiles.contains(&[1, 1]),
            "steep cliff tiles must be detected: {steep_tiles:?}"
        );

        let skirts = extract_cliff_skirts(&hf, &strata, None, &cfg);
        assert!(!skirts.is_empty());

        for skirt in &skirts {
            assert!(!skirt.positions.is_empty());
            assert_eq!(skirt.positions.len(), skirt.normals.len());
            assert!(skirt.triangle_count() > 8);
            for &n in &skirt.normals {
                assert!(n.is_normalized());
            }

            // Every topological border vertex must snap analytically to HeightField with zero crack!
            let border = skirt.topological_border_vertices();
            assert!(!border.is_empty());
            for v_idx in border {
                let p = skirt.positions[v_idx as usize];
                let expected_y = hf.sample_bilinear(Vec2::new(p.x, p.z));
                assert!(
                    (p.y - expected_y).abs() < 1e-4,
                    "border vertex {v_idx} at ({}, {}) had y={} != heightfield {} (crack!)",
                    p.x,
                    p.z,
                    p.y,
                    expected_y
                );
            }
        }
    }

    #[test]
    fn auto_civil_engineer_plans_bridges_tunnels_walls_and_guardrails() {
        // Road runs X=8..120 at Z=64 across:
        // - Deep ravine (Bridge at X=28..44)
        // - High ridge overburden (TunnelPortal at X=60..76)
        // - Hillside bench with high uphill cut & downhill dropoff (RetainingWall + Guardrail at X=88..116)
        let w = 64_u32;
        let h = 64_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                let elev = if (26.0..=46.0).contains(&p.x) {
                    -10.0 // deep ravine -> Bridge
                } else if (58.0..=78.0).contains(&p.x) {
                    24.0 // tall ridge -> TunnelPortal
                } else if p.x >= 84.0 {
                    if p.y >= 64.0 { 16.0 } else { 2.0 } // cut north / dropoff south
                } else {
                    10.0
                };
                hf.set(gx, gz, elev);
            }
        }

        let spline = RoadSpline::new(
            vec![
                Vec2::new(8.0, 64.0),
                Vec2::new(40.0, 60.0),
                Vec2::new(80.0, 68.0),
                Vec2::new(120.0, 64.0),
            ],
            RoadWidthProfile::default(),
        );
        let mut road = refit_road_elevation(&spline, &hf, 0.12, 0.01);
        for st in &mut road.stations {
            st.elevation = 10.0;
            if (28.0..=44.0).contains(&st.position.x) {
                st.structure = RoadStructureTag::BridgeSpan;
            } else if (60.0..=76.0).contains(&st.position.x) {
                st.structure = RoadStructureTag::TunnelPortal;
            }
        }
        // Append explicit curved dropoff station if curvature wasn't steep enough on bench
        let extra = RoadStation {
            position: Vec2::new(104.0, 64.0),
            tangent: Vec2::X,
            arc_length: 96.0,
            elevation: 10.0,
            ground_elevation: 10.0,
            grade: 0.0,
            curvature: 0.012,
            superelevation_rad: 0.03,
            structure: RoadStructureTag::Normal,
        };
        road.stations.push(extra);

        let strata = StrataStack::default();
        let structures = plan_civil_structures(&hf, &[road], &strata);
        assert!(
            structures
                .iter()
                .any(|s| s.kind == CivilStructureKind::Bridge),
            "expected Bridge planned across ravine"
        );
        assert!(
            structures
                .iter()
                .any(|s| s.kind == CivilStructureKind::TunnelPortal),
            "expected TunnelPortal planned through tall ridge"
        );
        assert!(
            structures
                .iter()
                .any(|s| s.kind == CivilStructureKind::RetainingWall),
            "expected RetainingWall planned on steep cut bank"
        );
        assert!(
            structures
                .iter()
                .any(|s| s.kind == CivilStructureKind::Guardrail),
            "expected Guardrail planned along steep fill dropoff"
        );
        assert!(
            structures
                .iter()
                .all(|s| (0.1..=1.0).contains(&s.foundation_hardness) && s.forward.is_normalized())
        );
    }

    #[test]
    fn overhang_mask_trigger_from_cliff_config_and_degenerate_guards() {
        // Gentle terrain (slope = 0 deg) with an explicit overhang tag on tile [1, 1]
        let hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        let mut mask = MaskField::new_f32("overhang_tag", 32, 32, 0.0).unwrap();
        mask.set_f32(20, 20, 1.0);

        let cfg = CliffSkirtConfig {
            tile_cells: 16,
            steep_slope_deg: 65.0,
            voxel_size_m: 1.5,
            overhang_depth_m: 2.5,
            strata_ledge_m: 1.0,
            arch_carve_radius_m: 0.0,
            seed: 99,
        };
        let strata = StrataStack::from_cliff_config(&Cliff27DConfig::default());
        let empty_strata = StrataStack::new(Vec::new(), 2.0, 0.02, Vec2::ZERO, 0.2, 7);
        assert!((0.1..=1.0).contains(&empty_strata.sample_hardness(Vec3::new(1.0, 5.0, 2.0))));

        let tiles = detect_steep_tiles(&hf, Some(&mask), &cfg);
        assert_eq!(tiles, vec![[1, 1]]);
        let skirts = extract_cliff_skirts(&hf, &strata, Some(&mask), &cfg);
        assert_eq!(skirts.len(), 1);
        assert_eq!(skirts[0].tile_coord, [1, 1]);

        // 1x1 heightfield and empty road lists must return empty safely
        let tiny = HeightField::new(1, 1, Vec2::ZERO, 1.0).unwrap();
        assert!(detect_steep_tiles(&tiny, None, &cfg).is_empty());
        assert!(extract_cliff_skirt_for_tile(&tiny, &strata, None, [0, 0], &cfg).is_none());
        assert!(plan_civil_structures(&hf, &[], &strata).is_empty());
    }
}
