// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Procedural mountain synthesis, hydraulic/thermal erosion, SIGGRAPH 2026
//! stochastic geomorphological transport, and post-road living weathering.
//!
//! Includes:
//! - [`synthesize_mountain`]: [`MountainMode::Imposing`] (anisotropic warped ridged
//!   multifractal + Voronoi radial spine + windward/leeward cirques) and
//!   [`MountainMode::Expansive`] (Cordonnier et al. 2016 stream-power uplift-erosion
//!   equilibrium solver with Barnes priority-flood drainage & Braun-Willett implicit step).
//! - [`erode_hydraulic`]: Coupled Lagrangian droplet carving + mass-conserving
//!   shallow-water sediment transport.
//! - [`erode_thermal`]: Isotropic 8-neighbor angle-of-repose talus relaxation.
//! - [`erode_stochastic_transport`]: McDonald & Cordonnier (SIGGRAPH 2026)
//!   momentum-conserving stochastic point-based sediment transport for basins,
//!   braided channels, and alluvial fans.
//! - [`apply_living_weathering`]: Post-grading hydraulic/talus pass modulated by
//!   [`RoadsideField`] erodibility zones (preserving road crown while weathering cuts).
//! - [`STREAM_POWER_EROSION_WGSL`] and [`THERMAL_EROSION_WGSL`] validated via Naga.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use bevy_math::Vec2;

use crate::field::{HeightField, MaskField, RoadsideField};
pub use crate::graph::{
    HydraulicErosionConfig, LivingWeatheringConfig, MountainConfig, MountainMode,
    StochasticTransportConfig, ThermalErosionConfig,
};
use crate::noise::{
    NoiseBasis, NoiseConfig, NoiseMode, fbm_2d, fold_seed_u64, hash2_unit, ridged_2d, voronoi_2d,
};
use crate::{Result, TerrainError};

/// WGSL compute shader executing one Cordonnier et al. (2016) stream-power
/// uplift-erosion step (`dh/dt = U - K * A^m * |grad h|^n`).
pub const STREAM_POWER_EROSION_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Stream-Power Uplift-Erosion Shader
struct StreamPowerUniforms {
    dims: vec4<u32>,
    params0: vec4<f32>, // [cell_size, dt, erodibility_k, area_exp_m]
    params1: vec4<f32>, // [slope_exp_n, uplift_scale, min_slope, 0.0]
};

@group(0) @binding(0) var<uniform> u_sp: StreamPowerUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<f32>;
@group(0) @binding(2) var<storage, read> in_area: array<f32>;
@group(0) @binding(3) var<storage, read> in_uplift: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_height: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_erosion: array<f32>;

fn sample_h(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)];
}

@compute @workgroup_size(8, 8, 1)
fn cs_stream_power_erosion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_sp.dims.x);
    let h = i32(u_sp.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }

    let idx = gid.y * u_sp.dims.x + gid.x;
    let hc = in_height[idx];
    if (x == 0 || z == 0 || x == w - 1 || z == h - 1) {
        out_height[idx] = hc;
        out_erosion[idx] = 0.0;
        return;
    }

    let cell_size = max(u_sp.params0.x, 1e-4);
    let dt = max(u_sp.params0.y, 0.0);
    let k_erode = max(u_sp.params0.z, 0.0);
    let exp_m = u_sp.params0.w;
    let exp_n = u_sp.params1.x;
    let uplift_scale = u_sp.params1.y;

    var max_slope = 0.0;
    var lowest_h = hc;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dz == 0) {
                continue;
            }
            let hn = sample_h(x + dx, z + dz, w, h);
            let dist = select(cell_size * 1.41421356, cell_size, dx == 0 || dz == 0);
            let s = (hc - hn) / dist;
            if (s > max_slope) {
                max_slope = s;
                lowest_h = hn;
            }
        }
    }

    let area = max(in_area[idx], cell_size * cell_size);
    let uplift = in_uplift[idx] * uplift_scale * dt;
    let incise_coeff = k_erode * pow(area, exp_m) * pow(max(max_slope, 0.0), max(exp_n - 1.0, 0.0));
    let factor = incise_coeff * dt / cell_size;
    let h_uplifted = hc + uplift;
    let h_new = max(lowest_h, (h_uplifted + factor * lowest_h) / (1.0 + factor));

    out_height[idx] = h_new;
    out_erosion[idx] = max(h_uplifted - h_new, 0.0);
}
"#;

/// WGSL compute shader executing one 8-neighbor angle-of-repose thermal talus relaxation pass.
pub const THERMAL_EROSION_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Angle-of-Repose Thermal Erosion Shader
struct ThermalUniforms {
    dims: vec4<u32>,
    params: vec4<f32>, // [cell_size, tan_talus, transfer_rate, 0.0]
};

@group(0) @binding(0) var<uniform> u_th: ThermalUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_height: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_scree: array<f32>;

fn read_h(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)];
}

@compute @workgroup_size(8, 8, 1)
fn cs_thermal_erosion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_th.dims.x);
    let h = i32(u_th.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }

    let idx = gid.y * u_th.dims.x + gid.x;
    let hc = in_height[idx];
    let cell_size = max(u_th.params.x, 1e-4);
    let tan_talus = max(u_th.params.y, 0.01);
    let rate = clamp(u_th.params.z, 0.0, 0.5);

    var delta: f32 = 0.0;
    var scree_deposit: f32 = 0.0;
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
            let hn = read_h(nx, nz, w, h);
            let dist = select(cell_size * 1.41421356, cell_size, dx == 0 || dz == 0);
            let talus = tan_talus * dist;
            let diff = hc - hn;
            if (diff > talus) {
                delta = delta - 0.125 * rate * (diff - talus);
            } else if (-diff > talus) {
                let gain = 0.125 * rate * (-diff - talus);
                delta = delta + gain;
                scree_deposit = scree_deposit + gain;
            }
        }
    }

    out_height[idx] = hc + delta;
    out_scree[idx] = scree_deposit;
}
"#;

/// Output of [`synthesize_mountain`].
#[derive(Clone, Debug, PartialEq)]
pub struct MountainOutput {
    pub heightfield: HeightField,
    pub ridge_mask: MaskField,
    pub drainage_area: MaskField,
    pub cirque_mask: MaskField,
}

/// Output of [`erode_hydraulic`].
#[derive(Clone, Debug, PartialEq)]
pub struct HydraulicErosionOutput {
    pub eroded_height: HeightField,
    pub flow_mask: MaskField,
    pub sediment_mask: MaskField,
    pub erosion_mask: MaskField,
}

/// Output of [`erode_thermal`].
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalErosionOutput {
    pub height: HeightField,
    pub scree_mask: MaskField,
}

/// Output of [`erode_stochastic_transport`].
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticTransportOutput {
    pub height: HeightField,
    pub flow_mask: MaskField,
    pub sediment_mask: MaskField,
    pub fan_mask: MaskField,
}

/// Output of [`apply_living_weathering`].
#[derive(Clone, Debug, PartialEq)]
pub struct LivingWeatheringOutput {
    pub height: HeightField,
    pub runoff_mask: MaskField,
    pub sediment_mask: MaskField,
    pub talus_mask: MaskField,
}

/// Deterministic 64-bit SplitMix PRNG for particle & stochastic transport steps.
#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Synthesize a hero peak ([`MountainMode::Imposing`]) or tectonic dendritic
/// mountain range ([`MountainMode::Expansive`]).
pub fn synthesize_mountain(
    width: u32,
    height: u32,
    bounds_min: Vec2,
    cell_size: f32,
    config: &MountainConfig,
) -> Result<MountainOutput> {
    validate_mountain_config(config)?;
    match config.mode {
        MountainMode::Imposing => {
            synthesize_imposing_mountain(width, height, bounds_min, cell_size, config)
        }
        MountainMode::Expansive => {
            synthesize_expansive_mountain(width, height, bounds_min, cell_size, config)
        }
    }
}

/// Add a synthesized mountain uplift onto an existing base [`HeightField`].
pub fn apply_mountain(base: &HeightField, config: &MountainConfig) -> Result<MountainOutput> {
    let mut out = synthesize_mountain(
        base.width,
        base.height,
        base.bounds_min,
        base.cell_size,
        config,
    )?;
    for (dst, &src) in out.heightfield.data.iter_mut().zip(base.data.iter()) {
        *dst += src;
    }
    Ok(out)
}

fn validate_mountain_config(config: &MountainConfig) -> Result<()> {
    if !config.center.x.is_finite() || !config.center.y.is_finite() {
        return Err(TerrainError::InvalidParameter(
            "MountainConfig.center must be finite".into(),
        ));
    }
    if !config.radius_m.is_finite() || config.radius_m <= 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "MountainConfig.radius_m must be finite and > 0, got {}",
            config.radius_m
        )));
    }
    if !config.peak_height_m.is_finite() || config.peak_height_m < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "MountainConfig.peak_height_m must be finite and >= 0, got {}",
            config.peak_height_m
        )));
    }
    if !config.ridge_sharpness.is_finite() || config.ridge_sharpness <= 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "MountainConfig.ridge_sharpness must be finite and > 0, got {}",
            config.ridge_sharpness
        )));
    }
    Ok(())
}

/// Synthesize a single hero peak with anisotropic domain-warped ridged multifractal,
/// Voronoi radial spine arms, and asymmetric windward/leeward cirques.
fn synthesize_imposing_mountain(
    width: u32,
    height: u32,
    bounds_min: Vec2,
    cell_size: f32,
    config: &MountainConfig,
) -> Result<MountainOutput> {
    let mut hf = HeightField::new(width, height, bounds_min, cell_size)?;
    let w = width as usize;
    let h = height as usize;
    let len = w * h;

    let seed32 = fold_seed_u64(config.seed);
    let theta = hash2_unit(11, 29, seed32) * std::f32::consts::TAU;
    let wind_theta = theta + 0.65;
    let axis_u = Vec2::new(libm::cosf(theta), libm::sinf(theta));
    let axis_v = Vec2::new(-axis_u.y, axis_u.x);
    let wind_dir = Vec2::new(libm::cosf(wind_theta), libm::sinf(wind_theta));

    let radius = config.radius_m.max(1.0);
    let sharp = config.ridge_sharpness.clamp(0.25, 6.0);

    // Deterministic radial spine arm angles & weights (5-7 main buttress ridges)
    let spine_count = 6_usize;
    let mut spine_angles = [0.0_f32; 6];
    let mut spine_weights = [0.0_f32; 6];
    for i in 0..spine_count {
        let base_a = (i as f32 / spine_count as f32) * std::f32::consts::TAU;
        let jitter = (hash2_unit(i as i32 * 13 + 3, 7, seed32) - 0.5) * 0.48;
        spine_angles[i] = base_a + jitter;
        spine_weights[i] = 0.65 + 0.35 * hash2_unit(i as i32 * 17 + 5, 19, seed32);
    }

    let warp_cfg = NoiseConfig {
        seed: config.seed ^ 0xA115_0742_901B_3D21,
        basis: NoiseBasis::Simplex,
        mode: NoiseMode::Fbm,
        frequency: 1.6 / radius,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        amplitude: 1.0,
        ..Default::default()
    };
    let ridge_cfg = NoiseConfig {
        seed: config.seed,
        basis: NoiseBasis::Simplex,
        mode: NoiseMode::Ridged,
        frequency: 2.6 / radius,
        octaves: 6,
        lacunarity: 2.08,
        gain: 0.52,
        amplitude: 1.0,
        ..Default::default()
    };

    let mut packed = vec![(0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32); len];
    parallel_fill_rows(w, h, &mut packed, |z, row| {
        let wz = bounds_min.y + z as f32 * cell_size;
        for (x, slot) in row.iter_mut().enumerate() {
            let wx = bounds_min.x + x as f32 * cell_size;
            let p = Vec2::new(wx, wz);
            let rel = p - config.center;

            // Anisotropic local coordinates aligned to primary tectonic spine
            let u = rel.dot(axis_u) * 0.82;
            let v = rel.dot(axis_v) * 1.24;
            let aniso_pos = config.center + Vec2::new(u, v);

            // Domain warp for organic geological torsion
            let warp_x = fbm_2d(aniso_pos + Vec2::new(11.3, -4.7), &warp_cfg);
            let warp_y = fbm_2d(aniso_pos + Vec2::new(-7.9, 13.1), &warp_cfg);
            let warped = aniso_pos + Vec2::new(warp_x, warp_y) * (0.22 * radius);

            let r_aniso = (libm::hypotf(u, v) / radius).clamp(0.0, 2.0);
            let r_iso = (rel.length() / radius).clamp(0.0, 2.0);
            let envelope = (1.0 - r_aniso.clamp(0.0, 1.0)).powf(sharp);

            // Anisotropic ridged multifractal
            let ridged = ridged_2d(warped, &ridge_cfg);

            // Voronoi radial spine + cellular crest network
            let ang = libm::atan2f(v, u);
            let mut radial_spine = 0.0_f32;
            for k in 0..spine_count {
                let mut diff = (ang - spine_angles[k]).abs();
                if diff > std::f32::consts::PI {
                    diff = std::f32::consts::TAU - diff;
                }
                let arm = (1.0 - (diff / 0.58).clamp(0.0, 1.0)).powf(2.2) * spine_weights[k];
                radial_spine = radial_spine.max(arm);
            }
            let (f1, f2, _) = voronoi_2d(
                warped.x * (2.4 / radius),
                warped.y * (2.4 / radius),
                seed32 ^ 0x5619_238B,
            );
            let voro_ridge = (1.0 - ((f2 - f1) * 1.9).clamp(0.0, 1.0)).powf(1.7);
            let spine_term =
                (0.55 * radial_spine + 0.45 * voro_ridge) * (1.0 - 0.35 * r_aniso.min(1.0));

            // Asymmetric windward/leeward cirque excavation
            let wind_proj = if rel.length_squared() > 1e-6 {
                rel.normalize().dot(wind_dir)
            } else {
                0.0
            };
            // Leeward side (wind_proj > 0) forms deeper glacial/nival cirque hollows between radial buttresses
            let lee_factor = ((wind_proj + 0.15) / 1.15).clamp(0.0, 1.0);
            let windward_ramp = ((-wind_proj).max(0.0)) * 0.14 * (1.0 - r_iso.clamp(0.0, 1.0));
            let cirque_band = smoothstep(0.14, 0.28, r_iso) * (1.0 - smoothstep(0.55, 0.84, r_iso));
            let inter_spine_hollow = (1.0 - radial_spine).powf(1.5);
            let cirque_carve =
                lee_factor * cirque_band * inter_spine_hollow * (0.45 + 0.55 * (1.0 - voro_ridge));

            let combined = envelope * (0.42 + 0.34 * ridged + 0.38 * spine_term + windward_ramp)
                - envelope * 0.28 * cirque_carve;
            let h_val = (combined.max(0.0)) * config.peak_height_m;
            let ridge_val = (envelope * (0.5 * ridged + 0.5 * spine_term)).clamp(0.0, 1.0);
            let drain_val =
                (cirque_carve * envelope + 0.15 * r_iso * (1.0 - radial_spine)).clamp(0.0, 1.0);
            let cirque_val = (cirque_carve * (0.3 + 0.7 * envelope)).clamp(0.0, 1.0);

            *slot = (h_val, ridge_val, drain_val, cirque_val);
        }
    });

    let mut ridge_vals = Vec::with_capacity(len);
    let mut drain_vals = Vec::with_capacity(len);
    let mut cirque_vals = Vec::with_capacity(len);
    for (i, (hv, rv, dv, cv)) in packed.into_iter().enumerate() {
        hf.data[i] = hv;
        ridge_vals.push(rv);
        drain_vals.push(dv);
        cirque_vals.push(cv);
    }

    Ok(MountainOutput {
        heightfield: hf,
        ridge_mask: MaskField::from_f32("mountain_ridge_mask", width, height, ridge_vals)?,
        drainage_area: MaskField::from_f32("mountain_drainage_area", width, height, drain_vals)?,
        cirque_mask: MaskField::from_f32("mountain_cirque_mask", width, height, cirque_vals)?,
    })
}

/// Cordonnier et al. (2016) stream-power uplift-erosion solver:
/// `dh/dt = U - K * A^m * |grad h|^n`, solved unconditionally stably via
/// Barnes (2014) priority-flood drainage routing + Braun & Willett (2013)
/// implicit Fastscape ordering on the drainage tree.
fn synthesize_expansive_mountain(
    width: u32,
    height: u32,
    bounds_min: Vec2,
    cell_size: f32,
    config: &MountainConfig,
) -> Result<MountainOutput> {
    let mut hf = HeightField::new(width, height, bounds_min, cell_size)?;
    let w = width as usize;
    let h = height as usize;
    let len = w * h;

    if w < 3 || h < 3 {
        return Ok(MountainOutput {
            heightfield: hf,
            ridge_mask: MaskField::new_f32("mountain_ridge_mask", width, height, 0.0)?,
            drainage_area: MaskField::new_f32("mountain_drainage_area", width, height, 0.0)?,
            cirque_mask: MaskField::new_f32("mountain_cirque_mask", width, height, 0.0)?,
        });
    }

    let radius = config.radius_m.max(1.0);
    let seed32 = fold_seed_u64(config.seed);

    let uplift_cfg = NoiseConfig {
        seed: config.seed,
        basis: NoiseBasis::Simplex,
        mode: NoiseMode::Fbm,
        frequency: 1.9 / radius,
        octaves: 4,
        lacunarity: 2.0,
        gain: 0.5,
        amplitude: 1.0,
        ..Default::default()
    };
    let fault_cfg = NoiseConfig {
        seed: config.seed ^ 0x4F2A_8913_C7E5_1101,
        basis: NoiseBasis::Gradient,
        mode: NoiseMode::Ridged,
        frequency: 1.25 / radius,
        octaves: 3,
        lacunarity: 2.1,
        gain: 0.5,
        amplitude: 1.0,
        ..Default::default()
    };

    // Tectonic uplift U(x, z) over broad mountain belt + tiny symmetry-breaking initial elevation
    let mut uplift = vec![0.0_f32; len];
    let mut elev = vec![0.0_f32; len];
    let belt_radius = radius * 1.45;
    let sharp = config.ridge_sharpness.clamp(0.3, 4.0);

    for z in 0..h {
        let wz = bounds_min.y + z as f32 * cell_size;
        for x in 0..w {
            let wx = bounds_min.x + x as f32 * cell_size;
            let idx = z * w + x;
            if x == 0 || z == 0 || x == w - 1 || z == h - 1 {
                uplift[idx] = 0.0;
                elev[idx] = 0.0;
                continue;
            }
            let d = (Vec2::new(wx, wz) - config.center).length() / belt_radius;
            let mask = (1.0 - smoothstep(0.35, 1.05, d)).max(0.18 * (1.0 - d.min(1.0)));
            let fbm = 0.5 + 0.5 * fbm_2d(Vec2::new(wx, wz), &uplift_cfg);
            let fault = ridged_2d(Vec2::new(wx, wz), &fault_cfg);
            let u_val = (0.35 + 0.35 * fbm + 0.30 * fault) * mask.powf(0.65 * sharp.sqrt());
            uplift[idx] = u_val.max(0.0);
            // Small deterministic initial seed height so drainage divides form immediately
            let micro = hash2_unit(x as i32, z as i32, seed32) * 0.25;
            elev[idx] = u_val * 2.0 + micro;
        }
    }

    let steps = config.uplift_iterations.clamp(4, 96);
    let cell_area = cell_size * cell_size;
    let domain_area = (w as f32 * h as f32) * cell_area;
    let uplift_per_step = (config.peak_height_m / steps as f32) * 1.35;
    // Calibrate K_sp so stream-power equilibrium carves valleys across the chunk at any cell_size
    let exp_m = 0.45_f32;
    let k_stream = 0.28_f32 * (cell_size / libm::powf(domain_area.max(1.0), exp_m * 0.45));

    let mut receiver = vec![usize::MAX; len];
    let mut recv_dist = vec![cell_size; len];
    let mut area = vec![cell_area; len];
    let mut order_asc = Vec::with_capacity(len);
    let mut next_elev = vec![0.0_f32; len];

    for _step in 0..steps {
        // 1. Tectonic uplift on interior cells (border stays at sea/base level 0)
        for z in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = z * w + x;
                elev[idx] += uplift[idx] * uplift_per_step;
            }
        }

        // 2. Barnes priority-flood routing for zero-pit D8 drainage tree
        build_d8_drainage_tree(
            w,
            h,
            cell_size,
            &elev,
            &mut receiver,
            &mut recv_dist,
            &mut order_asc,
        );

        // 3. Top-down (highest -> lowest) drainage area accumulation
        area.fill(cell_area);
        for &idx in order_asc.iter().rev() {
            let rec = receiver[idx];
            if rec != usize::MAX {
                area[rec] += area[idx];
            }
        }

        // 4. Bottom-up (lowest -> highest) Braun & Willett implicit stream-power incision (n = 1)
        for &idx in &order_asc {
            let rec = receiver[idx];
            if rec == usize::MAX {
                continue;
            }
            let dist = recv_dist[idx].max(1e-4);
            let factor = (k_stream * libm::powf(area[idx], exp_m)) / dist;
            let h_rec = elev[rec];
            let h_new = (elev[idx] + factor * h_rec) / (1.0 + factor);
            elev[idx] = h_new.max(h_rec);
        }

        // 5. Mild hillslope creep/diffusion on interfluves for natural ridge profiles
        next_elev.copy_from_slice(&elev);
        let diff_alpha = 0.06_f32;
        for z in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = z * w + x;
                let avg = 0.25 * (elev[idx - 1] + elev[idx + 1] + elev[idx - w] + elev[idx + w]);
                next_elev[idx] = elev[idx] + diff_alpha * (avg - elev[idx]);
            }
        }
        std::mem::swap(&mut elev, &mut next_elev);
    }

    // Recompute final drainage area & calibrate peak height to requested peak_height_m
    build_d8_drainage_tree(
        w,
        h,
        cell_size,
        &elev,
        &mut receiver,
        &mut recv_dist,
        &mut order_asc,
    );
    area.fill(cell_area);
    for &idx in order_asc.iter().rev() {
        let rec = receiver[idx];
        if rec != usize::MAX {
            area[rec] += area[idx];
        }
    }

    let max_h = elev.iter().copied().fold(0.0_f32, f32::max);
    if max_h > 1e-5 && config.peak_height_m > 0.0 {
        let scale = config.peak_height_m / max_h;
        for v in &mut elev {
            *v *= scale;
        }
    }

    hf.data = elev;

    let max_log_area = area
        .iter()
        .map(|&a| libm::logf(1.0 + a / cell_area))
        .fold(1e-5_f32, f32::max);

    let mut drain_mask = Vec::with_capacity(len);
    let mut ridge_mask = Vec::with_capacity(len);
    let cirque_mask = vec![0.0_f32; len];
    let peak_ref = config.peak_height_m.max(1.0);

    for z in 0..h {
        for x in 0..w {
            let idx = z * w + x;
            let a_norm = (libm::logf(1.0 + area[idx] / cell_area) / max_log_area).clamp(0.0, 1.0);
            drain_mask.push(a_norm);
            let curv = hf.curvature_at_cell(x as u32, z as u32);
            let convex = (-curv * cell_size).clamp(0.0, 1.0);
            let elev_w = (hf.data[idx] / peak_ref).clamp(0.0, 1.0);
            let ridge =
                ((1.0 - a_norm).powf(1.5) * (0.45 * elev_w + 0.55 * convex)).clamp(0.0, 1.0);
            ridge_mask.push(ridge);
        }
    }

    Ok(MountainOutput {
        heightfield: hf,
        ridge_mask: MaskField::from_f32("mountain_ridge_mask", width, height, ridge_mask)?,
        drainage_area: MaskField::from_f32("mountain_drainage_area", width, height, drain_mask)?,
        cirque_mask: MaskField::from_f32("mountain_cirque_mask", width, height, cirque_mask)?,
    })
}

#[derive(Clone, Copy, Debug)]
struct FloodCell {
    elev: f32,
    idx: usize,
}

impl PartialEq for FloodCell {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.elev.to_bits() == other.elev.to_bits()
    }
}

impl Eq for FloodCell {}

impl PartialOrd for FloodCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FloodCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by elevation, deterministic tie-break by index
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Barnes et al. (2014) Priority-Flood constructing an acyclic D8 drainage tree
/// and bottom-to-top topological `order_asc`.
fn build_d8_drainage_tree(
    w: usize,
    h: usize,
    cell_size: f32,
    elev: &[f32],
    receiver: &mut [usize],
    recv_dist: &mut [f32],
    order_asc: &mut Vec<usize>,
) {
    let len = w * h;
    receiver.fill(usize::MAX);
    recv_dist.fill(cell_size);
    order_asc.clear();

    let mut visited = vec![false; len];
    let mut heap = BinaryHeap::with_capacity(w * 2 + h * 2);

    for z in 0..h {
        for x in 0..w {
            if x == 0 || z == 0 || x == w - 1 || z == h - 1 {
                let idx = z * w + x;
                visited[idx] = true;
                heap.push(FloodCell {
                    elev: elev[idx],
                    idx,
                });
            }
        }
    }

    const OFFSETS: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];

    while let Some(cell) = heap.pop() {
        let idx = cell.idx;
        order_asc.push(idx);
        let cx = (idx % w) as isize;
        let cz = (idx / w) as isize;

        for (dx, dz, d_mul) in OFFSETS {
            let nx = cx + dx;
            let nz = cz + dz;
            if nx < 0 || nz < 0 || nx >= w as isize || nz >= h as isize {
                continue;
            }
            let nidx = nz as usize * w + nx as usize;
            if !visited[nidx] {
                visited[nidx] = true;
                receiver[nidx] = idx;
                recv_dist[nidx] = cell_size * d_mul;
                let spill_elev = elev[nidx].max(cell.elev + 1e-5 * cell_size);
                heap.push(FloodCell {
                    elev: spill_elev,
                    idx: nidx,
                });
            }
        }
    }

    // Refine receivers to steepest actual downslope neighbor when strictly steeper than flood path
    // while strictly preserving acyclicity (`elev[rec] < elev[idx]` or keeping flood tree).
    for &idx in order_asc.iter() {
        let rec_flood = receiver[idx];
        if rec_flood == usize::MAX {
            continue;
        }
        let cx = (idx % w) as isize;
        let cz = (idx / w) as isize;
        let hc = elev[idx];
        let mut best_slope = (hc - elev[rec_flood]) / recv_dist[idx].max(1e-4);
        let mut best_rec = rec_flood;
        let mut best_dist = recv_dist[idx];

        for (dx, dz, d_mul) in OFFSETS {
            let nx = cx + dx;
            let nz = cz + dz;
            if nx < 0 || nz < 0 || nx >= w as isize || nz >= h as isize {
                continue;
            }
            let nidx = nz as usize * w + nx as usize;
            let hn = elev[nidx];
            if hn < hc {
                let d = cell_size * d_mul;
                let s = (hc - hn) / d;
                if s > best_slope {
                    best_slope = s;
                    best_rec = nidx;
                    best_dist = d;
                }
            }
        }
        receiver[idx] = best_rec;
        recv_dist[idx] = best_dist;
    }
}

/// Coupled hydraulic erosion combining Lagrangian particle droplet carving with
/// mass-conserving Eulerian shallow-water sediment transport.
///
/// Classic mode, kept as it was for saved graphs: its droplet count and life are
/// capped, so large maps erode less than small ones. For a result that does not
/// follow resolution use [`crate::layered_erosion::erode_layered`].
pub fn erode_hydraulic(
    height: &HeightField,
    config: &HydraulicErosionConfig,
    seed: u64,
) -> Result<HydraulicErosionOutput> {
    let w = height.width as usize;
    let h = height.height as usize;
    let len = w * h;
    let mut eroded = height.clone();

    if w < 2 || h < 2 || config.iterations == 0 {
        return Ok(HydraulicErosionOutput {
            eroded_height: eroded,
            flow_mask: MaskField::new_f32("flow_mask", height.width, height.height, 0.0)?,
            sediment_mask: MaskField::new_f32("sediment_mask", height.width, height.height, 0.0)?,
            erosion_mask: MaskField::new_f32("erosion_mask", height.width, height.height, 0.0)?,
        });
    }

    let orig = height.data.clone();
    let mut flow_acc = vec![0.0_f32; len];
    let mut sed_acc = vec![0.0_f32; len];

    let erode_rate = config.erode_rate.clamp(0.0, 1.0);
    let deposit_rate = config.deposit_rate.clamp(0.0, 1.0);
    let evap = config.evaporation.clamp(0.01, 0.95);
    let cap_k = config.sediment_capacity.max(0.0);
    let cell_size = height.cell_size.max(1e-4);

    // Phase 1: Lagrangian particle droplet carving (mass-conserving)
    let mut rng = SplitMix64::new(seed ^ 0xD209_1E77_34A1_5C89);
    let droplets_total =
        ((len / 3).max(64) * (config.iterations.clamp(1, 64) as usize) / 4).clamp(128, 32_768);
    let max_steps = ((w.max(h) * 2) / 3).clamp(16, 48);
    let inertia = 0.25_f32;
    let gravity = 4.0_f32;
    let min_slope = 0.01_f32;

    for _drop in 0..droplets_total {
        let mut px = rng.next_f32() * ((w - 2) as f32) + 0.5;
        let mut pz = rng.next_f32() * ((h - 2) as f32) + 0.5;
        let mut dx = 0.0_f32;
        let mut dz = 0.0_f32;
        let mut speed = 1.0_f32;
        let mut water = 1.0_f32 + config.rain_rate.max(0.0) * 4.0;
        let mut sed = 0.0_f32;

        for _step in 0..max_steps {
            let (h_old, gx, gz) = sample_height_and_grad(&eroded.data, w, h, px, pz, cell_size);
            dx = dx * inertia - gx * (1.0 - inertia);
            dz = dz * inertia - gz * (1.0 - inertia);
            let dir_len = libm::hypotf(dx, dz);
            if dir_len < 1e-6 {
                let ang = rng.next_f32() * std::f32::consts::TAU;
                dx = libm::cosf(ang);
                dz = libm::sinf(ang);
            } else {
                dx /= dir_len;
                dz /= dir_len;
            }

            let nx = px + dx;
            let nz = pz + dz;
            if nx < 0.0 || nz < 0.0 || nx >= (w - 1) as f32 || nz >= (h - 1) as f32 {
                // Conserve mass: settle carried sediment at exit perimeter before droplet leaves
                if sed > 0.0 {
                    deposit_bilinear(&mut eroded.data, &mut sed_acc, w, h, px, pz, sed);
                    sed = 0.0;
                }
                break;
            }

            let (h_new, _, _) = sample_height_and_grad(&eroded.data, w, h, nx, nz, cell_size);
            let dh = h_new - h_old;
            accumulate_bilinear(&mut flow_acc, w, h, px, pz, water * 0.25);

            let capacity = (-dh / cell_size).max(min_slope) * speed * water * cap_k;
            if sed > capacity || dh > 0.0 {
                let amount = if dh > 0.0 {
                    dh.min(sed)
                } else {
                    (sed - capacity) * deposit_rate
                }
                .max(0.0);
                if amount > 0.0 {
                    sed -= amount;
                    deposit_bilinear(&mut eroded.data, &mut sed_acc, w, h, px, pz, amount);
                }
            } else {
                let amount = ((capacity - sed) * erode_rate).min((-dh).max(0.0)).max(0.0);
                if amount > 0.0 {
                    erode_disk_conserving(&mut eroded.data, w, h, px, pz, amount);
                    sed += amount;
                }
            }

            speed = libm::sqrtf((speed * speed - dh * gravity).max(0.04)).min(16.0);
            water *= 1.0 - evap;
            px = nx;
            pz = nz;

            if water < 0.02 {
                break;
            }
        }

        if sed > 0.0 {
            deposit_bilinear(&mut eroded.data, &mut sed_acc, w, h, px, pz, sed);
        }
    }

    // Phase 2: Eulerian shallow-water capacity & conservative pipe transport pass
    let sw_steps = config.iterations.clamp(1, 24);
    let mut water_grid = vec![0.0_f32; len];
    let mut sed_grid = vec![0.0_f32; len];
    let mut sed_next = vec![0.0_f32; len];
    let mut fluxes = vec![[0.0_f32; 4]; len]; // L, R, T, B
    let rain = config.rain_rate.max(0.0);

    for _ in 0..sw_steps {
        for w_cell in &mut water_grid {
            *w_cell += rain;
        }

        // Virtual pipes outflow
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let total_h = eroded.data[idx] + water_grid[idx];
                let mut f = [0.0_f32; 4];
                if x > 0 {
                    f[0] = (total_h - (eroded.data[idx - 1] + water_grid[idx - 1])).max(0.0);
                }
                if x + 1 < w {
                    f[1] = (total_h - (eroded.data[idx + 1] + water_grid[idx + 1])).max(0.0);
                }
                if z > 0 {
                    f[2] = (total_h - (eroded.data[idx - w] + water_grid[idx - w])).max(0.0);
                }
                if z + 1 < h {
                    f[3] = (total_h - (eroded.data[idx + w] + water_grid[idx + w])).max(0.0);
                }
                let f_sum = f[0] + f[1] + f[2] + f[3];
                if f_sum > 1e-8 {
                    let scale = (water_grid[idx] / (f_sum * 0.5)).min(0.45);
                    for v in &mut f {
                        *v *= scale;
                    }
                }
                fluxes[idx] = f;
            }
        }

        // Update water height, flow speed, and conservative sediment advection
        sed_next.fill(0.0);
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let f_out = fluxes[idx];
                let out_sum = f_out[0] + f_out[1] + f_out[2] + f_out[3];
                let mut in_sum = 0.0_f32;
                if x > 0 {
                    in_sum += fluxes[idx - 1][1];
                }
                if x + 1 < w {
                    in_sum += fluxes[idx + 1][0];
                }
                if z > 0 {
                    in_sum += fluxes[idx - w][3];
                }
                if z + 1 < h {
                    in_sum += fluxes[idx + w][2];
                }

                let w_old = water_grid[idx];
                let w_new = (w_old - out_sum + in_sum).max(0.0);
                water_grid[idx] = w_new;

                let vx = if x > 0 { fluxes[idx - 1][1] } else { 0.0 } - f_out[0] + f_out[1]
                    - if x + 1 < w { fluxes[idx + 1][0] } else { 0.0 };
                let vz = if z > 0 { fluxes[idx - w][3] } else { 0.0 } - f_out[2] + f_out[3]
                    - if z + 1 < h { fluxes[idx + w][2] } else { 0.0 };
                let speed = libm::hypotf(vx, vz);
                flow_acc[idx] += speed + out_sum;

                // Shallow-water sediment capacity (guard against isolated 1-cell checkerboard pits)
                let grad = eroded.gradient_at_cell(x as u32, z as u32);
                let g_mag = grad.length();
                let sin_alpha = (g_mag / libm::sqrtf(1.0 + g_mag * g_mag)).max(0.015);
                let capacity = cap_k * sin_alpha * speed * 0.4;

                let mut min_nb = eroded.data[idx];
                let mut avg_nb = 0.0_f32;
                let mut nb_cnt = 0.0_f32;
                for (nx, nz) in neighbor4(x, z, w, h) {
                    let hn = eroded.data[nz * w + nx];
                    min_nb = min_nb.min(hn);
                    avg_nb += hn;
                    nb_cnt += 1.0;
                }
                avg_nb /= nb_cnt.max(1.0);

                let mut s = sed_grid[idx];
                if s < capacity && eroded.data[idx] > min_nb {
                    let max_carve = ((eroded.data[idx] - min_nb) * 0.35).min(0.2 * cell_size);
                    let delta = ((capacity - s) * erode_rate * 0.16).min(max_carve);
                    eroded.data[idx] -= delta;
                    s += delta;
                } else if s > capacity {
                    let delta = (s - capacity) * deposit_rate * 0.35;
                    eroded.data[idx] += delta;
                    s -= delta;
                    sed_acc[idx] += delta;
                }
                // Wet hillslope creep relaxes sub-grid spikes without breaking mass conservation
                if w_old > 1e-4 && eroded.data[idx] > avg_nb {
                    let creep = (eroded.data[idx] - avg_nb) * 0.08;
                    eroded.data[idx] -= creep;
                    s += creep;
                }

                // Conservative donor-cell split of remaining suspended sediment
                if w_old > 1e-8 && out_sum > 0.0 {
                    let frac = (out_sum / w_old).min(0.95);
                    let moved = s * frac;
                    let remain = s - moved;
                    sed_next[idx] += remain;
                    let inv_out = 1.0 / out_sum;
                    if x > 0 {
                        sed_next[idx - 1] += moved * (f_out[0] * inv_out);
                    }
                    if x + 1 < w {
                        sed_next[idx + 1] += moved * (f_out[1] * inv_out);
                    }
                    if z > 0 {
                        sed_next[idx - w] += moved * (f_out[2] * inv_out);
                    }
                    if z + 1 < h {
                        sed_next[idx + w] += moved * (f_out[3] * inv_out);
                    }
                } else {
                    sed_next[idx] += s;
                }
            }
        }
        std::mem::swap(&mut sed_grid, &mut sed_next);

        for w_cell in &mut water_grid {
            *w_cell *= 1.0 - evap;
        }
    }

    // Settle remaining suspended sediment back onto terrain so total mass is conserved
    for i in 0..len {
        let s = sed_grid[i];
        if s > 0.0 {
            eroded.data[i] += s;
            sed_acc[i] += s;
        }
    }

    let flow_mask = normalize_mask("flow_mask", height.width, height.height, flow_acc)?;
    let sediment_mask = normalize_mask("sediment_mask", height.width, height.height, sed_acc)?;
    let erosion_vals: Vec<f32> = orig
        .iter()
        .zip(eroded.data.iter())
        .map(|(before, after)| (before - after).max(0.0))
        .collect();
    let erosion_mask = normalize_mask("erosion_mask", height.width, height.height, erosion_vals)?;

    Ok(HydraulicErosionOutput {
        eroded_height: eroded,
        flow_mask,
        sediment_mask,
        erosion_mask,
    })
}

/// Isotropic 8-neighbor angle-of-repose thermal talus relaxation (mass-conserving).
pub fn erode_thermal(
    height: &HeightField,
    config: &ThermalErosionConfig,
) -> Result<ThermalErosionOutput> {
    if !config.talus_angle_deg.is_finite() || !(1.0..89.0).contains(&config.talus_angle_deg) {
        return Err(TerrainError::InvalidParameter(format!(
            "ThermalErosionConfig.talus_angle_deg must be in (1, 89), got {}",
            config.talus_angle_deg
        )));
    }
    let w = height.width as usize;
    let h = height.height as usize;
    let len = w * h;
    let mut out = height.clone();

    if w < 2 || h < 2 || config.iterations == 0 {
        return Ok(ThermalErosionOutput {
            height: out,
            scree_mask: MaskField::new_f32("scree_mask", height.width, height.height, 0.0)?,
        });
    }

    let tan_talus = libm::tanf(config.talus_angle_deg.to_radians());
    let rate = config.transfer_rate.clamp(0.0, 0.9);
    let cell_size = height.cell_size.max(1e-4);

    let mut prev = out.data.clone();
    let mut flux_acc = vec![0.0_f32; len];
    let mut scree_acc = vec![0.0_f32; len];

    const OFFSETS: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];

    for _ in 0..config.iterations {
        flux_acc.fill(0.0);
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let hc = prev[idx];
                let mut max_excess = 0.0_f32;
                let mut total_excess = 0.0_f32;
                let mut excess = [0.0_f32; 8];
                let mut nidx = [0_usize; 8];

                for (k, &(dx, dz, d_mul)) in OFFSETS.iter().enumerate() {
                    let nx = x as isize + dx;
                    let nz = z as isize + dz;
                    if nx < 0 || nz < 0 || nx >= w as isize || nz >= h as isize {
                        continue;
                    }
                    let j = nz as usize * w + nx as usize;
                    nidx[k] = j;
                    let talus = tan_talus * cell_size * d_mul;
                    let diff = hc - prev[j];
                    if diff > talus {
                        let ex = diff - talus;
                        excess[k] = ex;
                        total_excess += ex;
                        if ex > max_excess {
                            max_excess = ex;
                        }
                    }
                }

                if total_excess > 1e-8 && max_excess > 0.0 {
                    let transfer = rate * 0.5 * max_excess;
                    flux_acc[idx] -= transfer;
                    let inv_total = transfer / total_excess;
                    for k in 0..8 {
                        if excess[k] > 0.0 {
                            let give = excess[k] * inv_total;
                            flux_acc[nidx[k]] += give;
                            scree_acc[nidx[k]] += give;
                        }
                    }
                }
            }
        }
        for i in 0..len {
            prev[i] += flux_acc[i];
        }
    }

    out.data = prev;
    let scree_mask = normalize_mask("scree_mask", height.width, height.height, scree_acc)?;
    Ok(ThermalErosionOutput {
        height: out,
        scree_mask,
    })
}

/// SIGGRAPH 2026 Stochastic Geomorphological Transport (McDonald & Cordonnier 2026):
/// momentum-conserving stochastic point-based sediment transport producing coherent
/// basins, braided channels, and splayed alluvial fans.
pub fn erode_stochastic_transport(
    height: &HeightField,
    config: &StochasticTransportConfig,
    seed: u64,
) -> Result<StochasticTransportOutput> {
    let w = height.width as usize;
    let h = height.height as usize;
    let len = w * h;
    let mut out = height.clone();

    if w < 2 || h < 2 || config.iterations == 0 {
        return Ok(StochasticTransportOutput {
            height: out,
            flow_mask: MaskField::new_f32("flow_mask", height.width, height.height, 0.0)?,
            sediment_mask: MaskField::new_f32("sediment_mask", height.width, height.height, 0.0)?,
            fan_mask: MaskField::new_f32("fan_mask", height.width, height.height, 0.0)?,
        });
    }

    let combined_seed = (seed ^ 0x517C_C1B7_2722_0A95).wrapping_add(config.seed.rotate_left(17));
    let mut rng = SplitMix64::new(combined_seed);

    let mu = config.momentum_retention.clamp(0.05, 0.96);
    let entrainment = config.entrainment.clamp(0.0, 1.0);
    let deposition = config.deposition.clamp(0.0, 1.0);
    let cell_size = height.cell_size.max(1e-4);

    let mut flow_acc = vec![0.0_f32; len];
    let mut sed_acc = vec![0.0_f32; len];
    let mut fan_acc = vec![0.0_f32; len];

    let packets_per_iter = (len / 6).clamp(64, 4096);
    let max_steps = ((w.max(h) * 3) / 4).clamp(16, 64);

    for _it in 0..config.iterations {
        for _pkt in 0..packets_per_iter {
            let mut px = rng.next_f32() * ((w - 2) as f32) + 0.5;
            let mut pz = rng.next_f32() * ((h - 2) as f32) + 0.5;
            let mut vx = 0.0_f32;
            let mut vz = 0.0_f32;
            let mut load = 0.0_f32;
            let mut discharge = 1.0_f32;

            for _step in 0..max_steps {
                let (h0, gx, gz) = sample_height_and_grad(&out.data, w, h, px, pz, cell_size);
                // Stochastic lateral micro-deflection creates natural braided channel avulsion
                let jitter_ang = (rng.next_f32() - 0.5) * 0.42;
                let (sj, cj) = (libm::sinf(jitter_ang), libm::cosf(jitter_ang));
                let jgx = gx * cj - gz * sj;
                let jgz = gx * sj + gz * cj;

                // Momentum-conserving velocity integration
                vx = mu * vx - (1.0 - mu) * jgx * 2.2;
                vz = mu * vz - (1.0 - mu) * jgz * 2.2;
                let speed = libm::hypotf(vx, vz);
                if speed < 1e-4 && load <= 1e-5 {
                    break;
                }

                let step_scale = if speed > 1e-4 {
                    (speed.min(2.0) / speed).min(1.5 / speed.max(0.5))
                } else {
                    0.0
                };
                let nx = (px + vx * step_scale).clamp(0.0, (w - 1) as f32);
                let nz = (pz + vz * step_scale).clamp(0.0, (h - 1) as f32);

                let (h1, _, _) = sample_height_and_grad(&out.data, w, h, nx, nz, cell_size);
                let dh = h1 - h0;
                accumulate_bilinear(&mut flow_acc, w, h, px, pz, speed * discharge);

                // Kinetic stream-power transport capacity
                let capacity = (speed * speed * discharge * 1.4).max(0.0);

                if load < capacity && dh <= 0.05 * cell_size {
                    let delta = ((capacity - load) * entrainment * 0.15).min(0.35 * cell_size);
                    if delta > 0.0 {
                        erode_disk_conserving(&mut out.data, w, h, px, pz, delta);
                        load += delta;
                    }
                } else if load > capacity || dh > 0.0 {
                    let excess = (load - capacity).max(0.0);
                    let drop_amt = if dh > 0.0 {
                        (excess * deposition + load * 0.25).min(load)
                    } else {
                        (excess * deposition * 0.8).min(load)
                    };
                    if drop_amt > 0.0 {
                        deposit_bilinear(&mut out.data, &mut sed_acc, w, h, px, pz, drop_amt);
                        // Fans occur where momentum spreads & deposits on low gradients
                        let slope_mag = libm::hypotf(gx, gz);
                        if slope_mag < 0.35 {
                            accumulate_bilinear(&mut fan_acc, w, h, px, pz, drop_amt);
                        }
                        load -= drop_amt;
                    }
                }

                // Gentle momentum damping on flat alluvial aprons + hit boundary deposit
                if nx <= 0.05 || nz <= 0.05 || nx >= (w as f32 - 1.05) || nz >= (h as f32 - 1.05) {
                    if load > 0.0 {
                        deposit_bilinear(&mut out.data, &mut sed_acc, w, h, nx, nz, load);
                        accumulate_bilinear(&mut fan_acc, w, h, nx, nz, load);
                        load = 0.0;
                    }
                    break;
                }

                discharge *= 0.985;
                px = nx;
                pz = nz;
            }

            if load > 0.0 {
                deposit_bilinear(&mut out.data, &mut sed_acc, w, h, px, pz, load);
                accumulate_bilinear(&mut fan_acc, w, h, px, pz, load);
            }
        }
    }

    let flow_mask = normalize_mask("flow_mask", height.width, height.height, flow_acc)?;
    let sediment_mask = normalize_mask("sediment_mask", height.width, height.height, sed_acc)?;
    let fan_mask = normalize_mask("fan_mask", height.width, height.height, fan_acc)?;

    Ok(StochasticTransportOutput {
        height: out,
        flow_mask,
        sediment_mask,
        fan_mask,
    })
}

/// Post-road "Living Weathering" pass (Wild Bet 2):
/// Runs a short hydraulic + talus wash after road grading where:
/// - Roadway (`zone_blend < 0.2`) has near-zero erodibility (`K ~ 0.001`),
/// - Shoulder (`0.2 <= zone_blend < 0.45`) has medium erodibility (`K ~ 0.15`),
/// - Cut faces (`cut_fill_delta > 0` or `zone_blend >= 0.45`) have high erodibility (`K ~ 0.5`).
///
/// Washes mud/gravel fans onto shoulders/ditches and deposits talus at cut toes
/// while preserving the paved road crown.
pub fn apply_living_weathering(
    height: &HeightField,
    roadside: &RoadsideField,
    config: &LivingWeatheringConfig,
    seed: u64,
) -> Result<LivingWeatheringOutput> {
    if roadside.width != height.width || roadside.height != height.height {
        return Err(TerrainError::DimensionMismatch {
            expected_w: height.width,
            expected_h: height.height,
            got_w: roadside.width,
            got_h: roadside.height,
        });
    }

    let w = height.width as usize;
    let h = height.height as usize;
    let len = w * h;
    let mut out = height.clone();

    if w < 2 || h < 2 || config.iterations == 0 {
        return Ok(LivingWeatheringOutput {
            height: out,
            runoff_mask: MaskField::new_f32("runoff_mask", height.width, height.height, 0.0)?,
            sediment_mask: MaskField::new_f32("sediment_mask", height.width, height.height, 0.0)?,
            talus_mask: MaskField::new_f32("talus_mask", height.width, height.height, 0.0)?,
        });
    }

    let seed32 = fold_seed_u64(seed);
    let cell_size = height.cell_size.max(1e-4);
    let rain_base = config.rain_intensity.clamp(0.0, 2.0);
    let road_k = config.road_erodibility.clamp(0.0, 1.0);
    let shoulder_k = config.shoulder_erodibility.clamp(0.0, 1.0);
    let cut_k = config.cut_erodibility.clamp(0.0, 1.0);

    // Precompute per-cell erodibility from RoadsideField
    let mut erodibility = Vec::with_capacity(len);
    for (idx, cell) in roadside.cells.iter().enumerate() {
        let zb = cell.zone_blend;
        let k = if zb < 0.2 {
            road_k
        } else if zb < 0.45 {
            shoulder_k
        } else if cell.cut_fill_delta > 0.02 || zb < 0.95 {
            cut_k
        } else {
            cut_k * 0.35
        };
        let x = (idx % w) as i32;
        let z = (idx / w) as i32;
        let micro = 0.85 + 0.30 * hash2_unit(x, z, seed32);
        erodibility.push(k * micro);
    }

    let mut water = vec![0.0_f32; len];
    let mut sed = vec![0.0_f32; len];
    let mut sed_next = vec![0.0_f32; len];
    let mut runoff_acc = vec![0.0_f32; len];
    let mut sed_acc = vec![0.0_f32; len];
    let mut talus_acc = vec![0.0_f32; len];
    let mut fluxes = vec![[0.0_f32; 4]; len];

    // Cut-face stability threshold (~38 deg) so steep freshly excavated cuts shed talus
    let cut_talus_slope = libm::tanf(38.0_f32.to_radians()) * cell_size;

    for _it in 0..config.iterations {
        for (i, w_cell) in water.iter_mut().enumerate() {
            let m_boost = 1.0 + roadside.cells[i].moisture.clamp(0.0, 2.0) * 0.5;
            *w_cell += rain_base * 0.08 * m_boost;
        }

        // Compute 4-neighbor downslope pipe fluxes
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let h_tot = out.data[idx] + water[idx];
                let mut f = [0.0_f32; 4];
                if x > 0 {
                    f[0] = (h_tot - (out.data[idx - 1] + water[idx - 1])).max(0.0);
                }
                if x + 1 < w {
                    f[1] = (h_tot - (out.data[idx + 1] + water[idx + 1])).max(0.0);
                }
                if z > 0 {
                    f[2] = (h_tot - (out.data[idx - w] + water[idx - w])).max(0.0);
                }
                if z + 1 < h {
                    f[3] = (h_tot - (out.data[idx + w] + water[idx + w])).max(0.0);
                }
                let f_sum = f[0] + f[1] + f[2] + f[3];
                if f_sum > 1e-8 {
                    let scale = (water[idx] / (f_sum * 0.5)).min(0.45);
                    for v in &mut f {
                        *v *= scale;
                    }
                }
                fluxes[idx] = f;
            }
        }

        sed_next.fill(0.0);
        let mut talus_delta = vec![0.0_f32; len];

        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let f_out = fluxes[idx];
                let out_sum = f_out[0] + f_out[1] + f_out[2] + f_out[3];
                let mut in_sum = 0.0_f32;
                if x > 0 {
                    in_sum += fluxes[idx - 1][1];
                }
                if x + 1 < w {
                    in_sum += fluxes[idx + 1][0];
                }
                if z > 0 {
                    in_sum += fluxes[idx - w][3];
                }
                if z + 1 < h {
                    in_sum += fluxes[idx + w][2];
                }

                let w_old = water[idx];
                water[idx] = (w_old - out_sum + in_sum).max(0.0);
                runoff_acc[idx] += out_sum;

                let grad = out.gradient_at_cell(x as u32, z as u32);
                let slope = grad.length();
                let k_here = erodibility[idx];
                let zb = roadside.cells[idx].zone_blend;

                // Capacity rises sharply with erodibility & slope; paved road (K=0.001) resists pickup
                let capacity = k_here * slope * (0.4 + 2.5 * water[idx]) * cell_size;
                let mut s = sed[idx];

                if s < capacity {
                    let delta = ((capacity - s) * k_here * 0.65).min(0.2 * cell_size);
                    out.data[idx] -= delta;
                    s += delta;
                } else if zb >= 0.2 {
                    // Deposit mud/gravel fans onto shoulders, ditches, and cut toes (keep road crown clean)
                    let dep_rate = if zb < 0.45 { 0.45 } else { 0.30 };
                    let delta = (s - capacity) * dep_rate;
                    out.data[idx] += delta;
                    s -= delta;
                    sed_acc[idx] += delta;
                }

                // Conservative advection of suspended mud/gravel downslope
                if w_old > 1e-8 && out_sum > 0.0 {
                    let frac = (out_sum / w_old).min(0.95);
                    let moved = s * frac;
                    sed_next[idx] += s - moved;
                    let inv_out = 1.0 / out_sum;
                    if x > 0 {
                        sed_next[idx - 1] += moved * (f_out[0] * inv_out);
                    }
                    if x + 1 < w {
                        sed_next[idx + 1] += moved * (f_out[1] * inv_out);
                    }
                    if z > 0 {
                        sed_next[idx - w] += moved * (f_out[2] * inv_out);
                    }
                    if z + 1 < h {
                        sed_next[idx + w] += moved * (f_out[3] * inv_out);
                    }
                } else {
                    sed_next[idx] += s;
                }

                // Talus sloughing exclusively on erodible cut slopes (never erodes protected road crown!)
                if zb >= 0.35 && k_here > 0.05 {
                    let hc = out.data[idx];
                    let mut best_diff = 0.0_f32;
                    let mut best_n = idx;
                    for (nx, nz) in neighbor4(x, z, w, h) {
                        let nidx = nz * w + nx;
                        let diff = hc - out.data[nidx];
                        if diff > best_diff {
                            best_diff = diff;
                            best_n = nidx;
                        }
                    }
                    if best_diff > cut_talus_slope {
                        let slough = (best_diff - cut_talus_slope) * 0.25 * k_here.min(1.0);
                        talus_delta[idx] -= slough;
                        // Deposit talus at cut toe / ditch / shoulder (do not mound onto paved crown)
                        if roadside.cells[best_n].zone_blend >= 0.2 {
                            talus_delta[best_n] += slough;
                            talus_acc[best_n] += slough;
                        } else {
                            // Settle right at the toe cell itself if neighbor is pavement curb
                            talus_delta[idx] += slough;
                            talus_acc[idx] += slough;
                        }
                    }
                }
            }
        }

        for i in 0..len {
            out.data[i] += talus_delta[i];
            water[i] *= 0.85;
        }
        std::mem::swap(&mut sed, &mut sed_next);
    }

    // Settle remaining suspended mud on non-roadway surfaces (shoulders/ditches/toes)
    for i in 0..len {
        if sed[i] > 0.0 && roadside.cells[i].zone_blend >= 0.2 {
            out.data[i] += sed[i];
            sed_acc[i] += sed[i];
        }
    }

    Ok(LivingWeatheringOutput {
        height: out,
        runoff_mask: normalize_mask("runoff_mask", height.width, height.height, runoff_acc)?,
        sediment_mask: normalize_mask("sediment_mask", height.width, height.height, sed_acc)?,
        talus_mask: normalize_mask("talus_mask", height.width, height.height, talus_acc)?,
    })
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn neighbor4(x: usize, z: usize, w: usize, h: usize) -> [(usize, usize); 4] {
    [
        (x.saturating_sub(1), z),
        ((x + 1).min(w - 1), z),
        (x, z.saturating_sub(1)),
        (x, (z + 1).min(h - 1)),
    ]
}

fn sample_height_and_grad(
    data: &[f32],
    w: usize,
    h: usize,
    gx: f32,
    gz: f32,
    cell_size: f32,
) -> (f32, f32, f32) {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = (libm::floorf(cx) as usize).min(w - 1);
    let z0 = (libm::floorf(cz) as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;

    let h00 = data[z0 * w + x0];
    let h10 = data[z0 * w + x1];
    let h01 = data[z1 * w + x0];
    let h11 = data[z1 * w + x1];

    let val = (h00 * (1.0 - tx) + h10 * tx) * (1.0 - tz) + (h01 * (1.0 - tx) + h11 * tx) * tz;
    let dh_dx = ((h10 - h00) * (1.0 - tz) + (h11 - h01) * tz) / cell_size;
    let dh_dz = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / cell_size;
    (val, dh_dx, dh_dz)
}

fn accumulate_bilinear(dst: &mut [f32], w: usize, h: usize, gx: f32, gz: f32, val: f32) {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = (libm::floorf(cx) as usize).min(w - 1);
    let z0 = (libm::floorf(cz) as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;

    dst[z0 * w + x0] += val * (1.0 - tx) * (1.0 - tz);
    dst[z0 * w + x1] += val * tx * (1.0 - tz);
    dst[z1 * w + x0] += val * (1.0 - tx) * tz;
    dst[z1 * w + x1] += val * tx * tz;
}

fn deposit_bilinear(
    heights: &mut [f32],
    sed_acc: &mut [f32],
    w: usize,
    h: usize,
    gx: f32,
    gz: f32,
    amount: f32,
) {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = (libm::floorf(cx) as usize).min(w - 1);
    let z0 = (libm::floorf(cz) as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;

    let w00 = (1.0 - tx) * (1.0 - tz);
    let w10 = tx * (1.0 - tz);
    let w01 = (1.0 - tx) * tz;
    let w11 = tx * tz;

    heights[z0 * w + x0] += amount * w00;
    heights[z0 * w + x1] += amount * w10;
    heights[z1 * w + x0] += amount * w01;
    heights[z1 * w + x1] += amount * w11;

    sed_acc[z0 * w + x0] += amount * w00;
    sed_acc[z0 * w + x1] += amount * w10;
    sed_acc[z1 * w + x0] += amount * w01;
    sed_acc[z1 * w + x1] += amount * w11;
}

fn erode_disk_conserving(heights: &mut [f32], w: usize, h: usize, gx: f32, gz: f32, amount: f32) {
    let ix = libm::roundf(gx).clamp(0.0, (w - 1) as f32) as isize;
    let iz = libm::roundf(gz).clamp(0.0, (h - 1) as f32) as isize;
    let mut indices = [0_usize; 9];
    let mut weights = [0.0_f32; 9];
    let mut count = 0_usize;
    let mut w_sum = 0.0_f32;

    for dz in -1_isize..=1 {
        for dx in -1_isize..=1 {
            let nx = ix + dx;
            let nz = iz + dz;
            if nx < 0 || nz < 0 || nx >= w as isize || nz >= h as isize {
                continue;
            }
            let d = libm::hypotf((nx as f32) - gx, (nz as f32) - gz);
            let wt = (1.6 - d).max(0.05);
            indices[count] = nz as usize * w + nx as usize;
            weights[count] = wt;
            w_sum += wt;
            count += 1;
        }
    }

    if w_sum > 1e-8 {
        let inv_w = amount / w_sum;
        for k in 0..count {
            heights[indices[k]] -= weights[k] * inv_w;
        }
    }
}

fn normalize_mask(name: &str, width: u32, height: u32, mut vals: Vec<f32>) -> Result<MaskField> {
    let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
    if max_v > 1e-6 {
        let inv = 1.0 / max_v;
        for v in &mut vals {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    } else {
        vals.fill(0.0);
    }
    MaskField::from_f32(name, width, height, vals)
}

fn parallel_fill_rows<T: Send>(
    width: usize,
    height: usize,
    dst: &mut [T],
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, height.max(1));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::RoadsideCell;
    use crate::gpu_pool::validate_wgsl_naga;

    #[test]
    fn mountains_imposing_vs_expansive_morphology_and_determinism() {
        let cell_size = HeightField::cell_size_for_world_extent(64, 256.0).unwrap();
        let imp_cfg = MountainConfig {
            mode: MountainMode::Imposing,
            seed: 777,
            center: Vec2::splat(128.0),
            radius_m: 105.0,
            peak_height_m: 180.0,
            ridge_sharpness: 1.5,
            uplift_iterations: 12,
        };
        let imp_a = synthesize_mountain(64, 64, Vec2::ZERO, cell_size, &imp_cfg).unwrap();
        let imp_b = synthesize_mountain(64, 64, Vec2::ZERO, cell_size, &imp_cfg).unwrap();
        assert_eq!(imp_a.heightfield.data, imp_b.heightfield.data);

        let exp_cfg = MountainConfig {
            mode: MountainMode::Expansive,
            uplift_iterations: 16,
            ..imp_cfg
        };
        let exp = synthesize_mountain(64, 64, Vec2::ZERO, cell_size, &exp_cfg).unwrap();

        let (imp_min, imp_max) = imp_a.heightfield.min_max();
        let (exp_min, exp_max) = exp.heightfield.min_max();
        assert!(imp_max > 80.0 && imp_min >= 0.0);
        assert!((exp_max - 180.0).abs() < 1e-2 && exp_min >= 0.0);

        // Imposing concentrates around a single hero summit with leeward cirques;
        // Expansive builds an interconnected drainage network across the terrain.
        let imp_cirque_sum: f32 = (0..64)
            .flat_map(|z| (0..64).map(move |x| (x, z)))
            .map(|(x, z)| imp_a.cirque_mask.get_f32(x, z))
            .sum();
        assert!(imp_cirque_sum > 5.0, "Imposing must carve leeward cirques");

        let exp_drain_active = (0..64)
            .flat_map(|z| (0..64).map(move |x| (x, z)))
            .filter(|&(x, z)| exp.drainage_area.get_f32(x, z) > 0.2)
            .count();
        assert!(
            exp_drain_active > 50,
            "Expansive stream-power solver must produce dendritic drainage valleys"
        );

        let l1_diff: f32 = imp_a
            .heightfield
            .data
            .iter()
            .zip(exp.heightfield.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(l1_diff > 1000.0);
    }

    #[test]
    fn hydraulic_erosion_conserves_mass_smooths_spikes_and_emits_masks() {
        let mut hf = HeightField::new(48, 48, Vec2::ZERO, 2.0).unwrap();
        for z in 0..48 {
            for x in 0..48 {
                let p = hf.cell_world_pos(x, z);
                let d = (p - Vec2::splat(48.0)).length() / 42.0;
                let cone = (1.0 - d.min(1.0)).powf(1.4) * 55.0;
                // Add synthetic ridge/spike roughness to test smoothing & gully carving
                let spike = if (x + z) % 5 == 0 { 2.5 } else { 0.0 };
                hf.set(x, z, cone + spike);
            }
        }
        let mass_before: f32 = hf.data.iter().sum();

        let cfg = HydraulicErosionConfig {
            iterations: 12,
            rain_rate: 0.02,
            evaporation: 0.15,
            sediment_capacity: 1.8,
            erode_rate: 0.3,
            deposit_rate: 0.35,
        };
        let out = erode_hydraulic(&hf, &cfg, 1234).unwrap();
        let out2 = erode_hydraulic(&hf, &cfg, 1234).unwrap();
        assert_eq!(out.eroded_height.data, out2.eroded_height.data);

        let mass_after: f32 = out.eroded_height.data.iter().sum();
        let rel_err = (mass_after - mass_before).abs() / mass_before.max(1.0);
        assert!(
            rel_err < 1e-3,
            "hydraulic erosion must conserve terrain mass (rel_err={rel_err})"
        );

        // High-frequency spike roughness (RMS Laplacian) must decrease after hydraulic smoothing
        let hf_ref = &hf;
        let eh_ref = &out.eroded_height;
        let count_interior = (46 * 46) as f32;
        let rms_lap_before = ((1..47)
            .flat_map(|z| (1..47).map(move |x| hf_ref.curvature_at_cell(x, z).powi(2)))
            .sum::<f32>()
            / count_interior)
            .sqrt();
        let rms_lap_after = ((1..47)
            .flat_map(|z| (1..47).map(move |x| eh_ref.curvature_at_cell(x, z).powi(2)))
            .sum::<f32>()
            / count_interior)
            .sqrt();
        assert!(
            rms_lap_after < rms_lap_before,
            "expected hydraulic smoothing: before={rms_lap_before}, after={rms_lap_after}"
        );

        let flow_sum: f32 = (0..48)
            .flat_map(|z| (0..48).map(move |x| (x, z)))
            .map(|(x, z)| out.flow_mask.get_f32(x, z))
            .sum();
        let sed_sum: f32 = (0..48)
            .flat_map(|z| (0..48).map(move |x| (x, z)))
            .map(|(x, z)| out.sediment_mask.get_f32(x, z))
            .sum();
        assert!(flow_sum > 1.0 && sed_sum > 0.5);
    }

    #[test]
    fn thermal_erosion_relaxes_steep_cliffs_and_conserves_mass() {
        let mut hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        for z in 0..32 {
            for x in 0..32 {
                // Sharp vertical mesa step (slope > 80 deg)
                if (10..=21).contains(&x) && (10..=21).contains(&z) {
                    hf.set(x, z, 40.0);
                } else {
                    hf.set(x, z, 0.0);
                }
            }
        }
        let mass_before: f32 = hf.data.iter().sum();
        let hf_ref = &hf;
        let max_slope_before = (0..32)
            .flat_map(|z| (0..32).map(move |x| hf_ref.slope_degrees_at_cell(x, z)))
            .fold(0.0_f32, f32::max);

        let cfg = ThermalErosionConfig {
            iterations: 48,
            talus_angle_deg: 35.0,
            transfer_rate: 0.5,
        };
        let out = erode_thermal(&hf, &cfg).unwrap();
        let mass_after: f32 = out.height.data.iter().sum();
        assert!(
            (mass_after - mass_before).abs() < 1e-2,
            "thermal erosion must conserve mass: {mass_before} vs {mass_after}"
        );

        let th_ref = &out.height;
        let max_slope_after = (0..32)
            .flat_map(|z| (0..32).map(move |x| th_ref.slope_degrees_at_cell(x, z)))
            .fold(0.0_f32, f32::max);
        assert!(
            max_slope_after < max_slope_before - 10.0,
            "cliff slope should relax: before={max_slope_before}, after={max_slope_after}"
        );

        // Scree must accumulate around the cliff toe outside the mesa
        let toe_scree = out.scree_mask.get_f32(9, 16);
        assert!(
            toe_scree > 0.05,
            "expected scree apron at cliff toe, got {toe_scree}"
        );
    }

    #[test]
    fn stochastic_transport_forms_channels_and_alluvial_fans() {
        // Steep highland escarpment (z < 18) dropping onto gentle alluvial plain (z >= 18)
        let mut hf = HeightField::new(48, 48, Vec2::ZERO, 2.0).unwrap();
        for z in 0..48 {
            for x in 0..48 {
                let valley_notch = ((x as f32 - 24.0).abs() / 16.0).clamp(0.0, 1.0);
                let elev = if z < 16 {
                    38.0 + (16 - z) as f32 * 1.4 + valley_notch * 8.0
                } else {
                    ((22_i32 - z as i32).max(0) as f32) * 3.5 + (47 - z) as f32 * 0.05
                };
                hf.set(x, z, elev);
            }
        }
        let mass_before: f32 = hf.data.iter().sum();

        let cfg = StochasticTransportConfig {
            seed: 2026,
            iterations: 12,
            momentum_retention: 0.78,
            entrainment: 0.35,
            deposition: 0.35,
        };
        let out = erode_stochastic_transport(&hf, &cfg, 42).unwrap();
        let out2 = erode_stochastic_transport(&hf, &cfg, 42).unwrap();
        assert_eq!(out.height.data, out2.height.data);

        let mass_after: f32 = out.height.data.iter().sum();
        assert!(
            (mass_after - mass_before).abs() / mass_before.max(1.0) < 1e-3,
            "stochastic transport should conserve sediment mass"
        );

        let fan_plain: f32 = (22..44)
            .flat_map(|z| (8..40).map(move |x| (x, z)))
            .map(|(x, z)| out.fan_mask.get_f32(x, z))
            .sum();
        assert!(
            fan_plain > 1.0,
            "expected alluvial fan deposition on plain, got {fan_plain}"
        );
    }

    #[test]
    fn living_weathering_preserves_road_crown_while_eroding_cut_face() {
        let w = 48_u32;
        let h = 48_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 1.5).unwrap();
        let mut rf = RoadsideField::new(w, h).unwrap();

        // Road runs along x at z = 20..24 (crowned at z=22, height ~10.08),
        // shoulders at z = 18..20 and 24..26, ditch at z = 16..18, steep cut face at z < 16!
        for z in 0..h {
            for x in 0..w {
                let idx = (z * w + x) as usize;
                let (elev, zb, cut_delta, moist) = if (20..=24).contains(&z) {
                    let u = (z as f32 - 22.0) / 2.5;
                    (10.0 + 0.08 * (1.0 - u * u), 0.0, 0.0, 0.05)
                } else if (18..=19).contains(&z) || (25..=26).contains(&z) {
                    (9.95, 0.25, 0.0, 0.15)
                } else if (16..=17).contains(&z) {
                    (9.65, 0.50, 0.5, 0.65)
                } else if z < 16 {
                    let rise = (16 - z) as f32 * 1.65;
                    (10.0 + rise, 0.78, rise, 0.1)
                } else {
                    let drop = (z - 26) as f32 * 0.45;
                    (9.9 - drop, 0.85, -drop, 0.1)
                };
                hf.set(x, z, elev);
                rf.cells[idx] = RoadsideCell {
                    signed_dist: (z as f32 - 22.0) * 1.5,
                    cut_fill_delta: cut_delta,
                    moisture: moist,
                    zone_blend: zb,
                };
            }
        }

        let cfg = LivingWeatheringConfig {
            iterations: 12,
            road_erodibility: 0.001,
            shoulder_erodibility: 0.15,
            cut_erodibility: 0.5,
            rain_intensity: 0.4,
        };
        let out = apply_living_weathering(&hf, &rf, &cfg, 99).unwrap();

        let mut road_delta_sum = 0.0_f32;
        let mut road_count = 0_usize;
        let mut cut_delta_sum = 0.0_f32;
        let mut cut_count = 0_usize;

        for z in 0..h {
            for x in 0..w {
                let idx = (z * w + x) as usize;
                let zb = rf.cells[idx].zone_blend;
                let diff = (out.height.data[idx] - hf.data[idx]).abs();
                if zb < 0.2 {
                    road_delta_sum += diff;
                    road_count += 1;
                } else if z < 16 && rf.cells[idx].cut_fill_delta > 1.0 {
                    cut_delta_sum += diff;
                    cut_count += 1;
                }
            }
        }

        let mean_road_delta = road_delta_sum / road_count as f32;
        let mean_cut_delta = cut_delta_sum / cut_count as f32;
        assert!(
            mean_road_delta < 0.015,
            "road crown must remain preserved: mean_road_delta={mean_road_delta}"
        );
        assert!(
            mean_cut_delta > mean_road_delta * 10.0,
            "cut face must weather significantly more than roadway: cut={mean_cut_delta}, road={mean_road_delta}"
        );

        // Crown remains convex: center z=22 higher than edge z=20
        assert!(out.height.get(24, 22).unwrap() > out.height.get(24, 20).unwrap());

        // Cut toe / ditch / shoulder receives washed sediment / talus
        let sed_m = &out.sediment_mask;
        let talus_m = &out.talus_mask;
        let toe_sed: f32 = (16..=19)
            .flat_map(|z| (8..40).map(move |x| sed_m.get_f32(x, z) + talus_m.get_f32(x, z)))
            .sum();
        assert!(
            toe_sed > 0.5,
            "expected sediment/talus apron at cut toe & shoulder"
        );

        // Dimension mismatch guard
        let bad_rf = RoadsideField::new(8, 8).unwrap();
        assert!(matches!(
            apply_living_weathering(&hf, &bad_rf, &cfg, 1),
            Err(TerrainError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn erosion_wgsl_shaders_validate_with_naga() {
        let sp = validate_wgsl_naga("stream_power_erosion", STREAM_POWER_EROSION_WGSL).unwrap();
        assert_eq!(sp.entry_points, vec!["cs_stream_power_erosion"]);

        let th = validate_wgsl_naga("thermal_erosion", THERMAL_EROSION_WGSL).unwrap();
        assert_eq!(th.entry_points, vec!["cs_thermal_erosion"]);
    }

    fn assert_mask_unit_bounds(mask: &MaskField) {
        for z in 0..mask.height {
            for x in 0..mask.width {
                let v = mask.get_f32(x, z);
                assert!(
                    v.is_finite() && (0.0..=1.0).contains(&v),
                    "mask `{}` out of [0, 1] at ({x}, {z}): {v}",
                    mask.name
                );
            }
        }
    }

    #[test]
    fn erosion_edge_cases_flat_zero_iter_small_grids_and_bounds() {
        // 1. Flat terrain remains invariant under hydraulic, thermal, and stochastic passes
        let flat = HeightField::from_data(16, 16, Vec2::ZERO, 2.0, vec![25.0; 256]).unwrap();
        let h_flat = erode_hydraulic(&flat, &HydraulicErosionConfig::default(), 7).unwrap();
        let t_flat = erode_thermal(&flat, &ThermalErosionConfig::default()).unwrap();
        let s_flat =
            erode_stochastic_transport(&flat, &StochasticTransportConfig::default(), 7).unwrap();
        assert!(
            h_flat
                .eroded_height
                .data
                .iter()
                .all(|&v| (v - 25.0).abs() < 1e-4)
        );
        assert!(t_flat.height.data.iter().all(|&v| (v - 25.0).abs() < 1e-6));
        assert!(s_flat.height.data.iter().all(|&v| (v - 25.0).abs() < 1e-4));

        // 2. Zero iterations return exact input heightfields & zero masks
        let mut sloped = HeightField::new(16, 16, Vec2::ZERO, 2.0).unwrap();
        for z in 0..16 {
            for x in 0..16 {
                sloped.set(x, z, x as f32 * 2.0 + z as f32);
            }
        }
        let h0 = erode_hydraulic(
            &sloped,
            &HydraulicErosionConfig {
                iterations: 0,
                ..Default::default()
            },
            1,
        )
        .unwrap();
        assert_eq!(h0.eroded_height.data, sloped.data);
        let t0 = erode_thermal(
            &sloped,
            &ThermalErosionConfig {
                iterations: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(t0.height.data, sloped.data);
        let s0 = erode_stochastic_transport(
            &sloped,
            &StochasticTransportConfig {
                iterations: 0,
                ..Default::default()
            },
            1,
        )
        .unwrap();
        assert_eq!(s0.height.data, sloped.data);

        // 3. Tiny 1x1 and 2x2 grids execute safely with finite outputs
        for dim in [1_u32, 2] {
            let tiny = HeightField::new(dim, dim, Vec2::ZERO, 1.0).unwrap();
            let rf_tiny = RoadsideField::new(dim, dim).unwrap();
            let _ =
                synthesize_mountain(dim, dim, Vec2::ZERO, 1.0, &MountainConfig::default()).unwrap();
            let _ = erode_hydraulic(&tiny, &HydraulicErosionConfig::default(), 5).unwrap();
            let _ = erode_thermal(&tiny, &ThermalErosionConfig::default()).unwrap();
            let _ = erode_stochastic_transport(&tiny, &StochasticTransportConfig::default(), 5)
                .unwrap();
            let _ = apply_living_weathering(&tiny, &rf_tiny, &LivingWeatheringConfig::default(), 5)
                .unwrap();
        }

        // 4. apply_mountain overlays uplift onto base heightfield & masks are unit-bounded
        let base = HeightField::from_data(32, 32, Vec2::ZERO, 4.0, vec![10.0; 1024]).unwrap();
        let m_cfg = MountainConfig {
            center: Vec2::splat(64.0),
            radius_m: 48.0,
            peak_height_m: 90.0,
            ..Default::default()
        };
        let m_out = apply_mountain(&base, &m_cfg).unwrap();
        assert!(m_out.heightfield.data.iter().all(|&v| v >= 10.0));
        assert_mask_unit_bounds(&m_out.ridge_mask);
        assert_mask_unit_bounds(&m_out.drainage_area);
        assert_mask_unit_bounds(&m_out.cirque_mask);

        let h_out =
            erode_hydraulic(&m_out.heightfield, &HydraulicErosionConfig::default(), 11).unwrap();
        let h_alt =
            erode_hydraulic(&m_out.heightfield, &HydraulicErosionConfig::default(), 12).unwrap();
        assert_ne!(h_out.eroded_height.data, h_alt.eroded_height.data);
        assert_mask_unit_bounds(&h_out.flow_mask);
        assert_mask_unit_bounds(&h_out.sediment_mask);
        assert_mask_unit_bounds(&h_out.erosion_mask);

        // 5. Invalid parameter error guards
        assert!(matches!(
            synthesize_mountain(
                16,
                16,
                Vec2::ZERO,
                1.0,
                &MountainConfig {
                    radius_m: -5.0,
                    ..Default::default()
                }
            ),
            Err(TerrainError::InvalidParameter(_))
        ));
        assert!(matches!(
            erode_thermal(
                &sloped,
                &ThermalErosionConfig {
                    talus_angle_deg: 95.0,
                    ..Default::default()
                }
            ),
            Err(TerrainError::InvalidParameter(_))
        ));
    }
}
