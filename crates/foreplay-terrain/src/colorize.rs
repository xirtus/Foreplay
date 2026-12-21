// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Single-pass analytical terrain masks (`slope_deg`, plan/profile curvature,
//! horizon AO, D8 flow accumulation, scree, moisture, solar insolation) and
//! one-click biome colorize LUT synthesis (`CPU` + `COLORIZE_LUT_WGSL`).

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField, RoadsideField};
pub use crate::graph::{ColorizeConfig, ColorizePreset};

impl ColorizePreset {
    /// Alias matching Wave 4A naming while preserving exact type identity with `graph::ColorizePreset`.
    #[allow(non_upper_case_globals)]
    pub const MediterraneanAthenaion: Self = Self::AthenaionMediterranean;
}

/// Material class IDs emitted in [`ColorizeOutput::material_id`].
pub const MAT_VEGETATION: u8 = 0;
pub const MAT_SOIL: u8 = 1;
pub const MAT_ROCK_CLIFF: u8 = 2;
pub const MAT_SCREE_TALUS: u8 = 3;
pub const MAT_SNOW_OR_ASH: u8 = 4;
pub const MAT_WET_BED: u8 = 5;
pub const MAT_ROAD_ASPHALT: u8 = 6;
pub const MAT_ROAD_SHOULDER: u8 = 7;

/// Complete suite of 8 analytical terrain masks computed from a [`HeightField`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalMasks {
    pub slope_deg: MaskField,
    pub plan_curvature: MaskField,
    pub profile_curvature: MaskField,
    pub horizon_ao: MaskField,
    pub flow_accum: MaskField,
    pub scree: MaskField,
    pub moisture: MaskField,
    pub solar_insolation: MaskField,
}

/// GPU uniform layout matching [`crate::gpu_pool::TERRAIN_ANALYTICAL_MASKS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuAnalyticalMasksUniforms {
    /// `[width, height, 0, 0]`
    pub dims: [u32; 4],
    /// `[cell_size, sun_x, sun_y, sun_z]`
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuAnalyticalMasksUniforms>() == 32);

/// Build uniform payload compatible with [`crate::gpu_pool::TERRAIN_ANALYTICAL_MASKS_WGSL`].
#[must_use]
pub fn analytical_masks_wgsl_uniforms(
    height: &HeightField,
    sun_dir: Vec3,
) -> GpuAnalyticalMasksUniforms {
    let sun = sun_dir.normalize_or(Vec3::new(0.45, 0.80, 0.40));
    GpuAnalyticalMasksUniforms {
        dims: [height.width, height.height, 0, 0],
        params: [height.cell_size, sun.x, sun.y, sun.z],
    }
}

/// Compute all 8 analytical terrain masks (`slope_deg`, `plan_curvature`,
/// `profile_curvature`, `horizon_ao`, `flow_accum`, `scree`, `moisture`,
/// `solar_insolation`) in one coordinated deterministic pass.
#[must_use]
pub fn compute_analytical_masks(height: &HeightField, sun_dir: Vec3) -> AnalyticalMasks {
    let w = height.width.max(1) as usize;
    let h = height.height.max(1) as usize;
    let n = w * h;
    let sun = sun_dir.normalize_or(Vec3::new(0.45, 0.80, 0.38));

    // Pass 1 (parallel rows): local differential geometry, horizon AO, and directional solar insolation.
    #[derive(Clone, Copy, Default)]
    struct LocalMetrics {
        slope_deg: f32,
        plan: f32,
        profile: f32,
        ao: f32,
        solar: f32,
    }

    let mut local = vec![LocalMetrics::default(); n];
    let cell_m = height.cell_size.max(1e-4);

    let ray_dirs: [(f32, f32); 8] = [
        (1.0, 0.0),
        (
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ),
        (0.0, 1.0),
        (
            -std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ),
        (-1.0, 0.0),
        (
            -std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ),
        (0.0, -1.0),
        (
            std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ),
    ];

    let sun_horiz = Vec2::new(sun.x, sun.z);
    let sun_horiz_len = sun_horiz.length();
    let sun_ray = if sun_horiz_len > 1e-4 {
        sun_horiz / sun_horiz_len
    } else {
        Vec2::ZERO
    };
    let sun_elev_tan = if sun.y > 0.01 {
        sun.y / sun_horiz_len.max(1e-4)
    } else {
        0.0
    };

    parallel_rows(w, h, &mut local, |z, row| {
        for (x, slot) in row.iter_mut().enumerate() {
            let gx = x as u32;
            let gz = z as u32;
            let hc = height.get_clamped(x as i32, z as i32);
            let slope_deg = height.slope_degrees_at_cell(gx, gz);
            let curv = height.curvature_info_at_cell(gx, gz);
            let normal = height.normal_at_cell(gx, gz);

            // 8-direction horizon AO over 10-cell radius.
            let mut sky_vis_sum = 0.0_f32;
            let max_steps = 10_i32;
            for &(dx, dz) in &ray_dirs {
                let mut max_tan = 0.0_f32;
                for step in 1..=max_steps {
                    let sx = (x as f32 + dx * step as f32).round() as i32;
                    let sz = (z as f32 + dz * step as f32).round() as i32;
                    let hs = height.get_clamped(sx, sz);
                    let dist_m = step as f32 * cell_m;
                    let t = (hs - hc) / dist_m;
                    if t > max_tan {
                        max_tan = t;
                    }
                }
                let sin_h = max_tan / libm::sqrtf(1.0 + max_tan * max_tan);
                sky_vis_sum += (1.0 - sin_h).clamp(0.0, 1.0);
            }
            let ao = (sky_vis_sum / 8.0).clamp(0.0, 1.0);

            // Directional solar insolation with self-shadow raymarch toward sun.
            let cos_inc = normal.dot(sun).clamp(0.0, 1.0);
            let mut sun_vis: f32 = if sun.y <= 0.0 { 0.0 } else { 1.0 };
            if sun.y > 0.01 && sun_horiz_len > 1e-4 && cos_inc > 1e-4 {
                let shadow_steps = 14_i32;
                for step in 1..=shadow_steps {
                    let sx = (x as f32 + sun_ray.x * step as f32).round() as i32;
                    let sz = (z as f32 + sun_ray.y * step as f32).round() as i32;
                    if sx < 0 || sz < 0 || sx >= w as i32 || sz >= h as i32 {
                        break;
                    }
                    let hs = height.get_clamped(sx, sz);
                    let ray_y = hc + step as f32 * cell_m * sun_elev_tan;
                    if hs > ray_y + 0.05 {
                        let occl = ((hs - ray_y) / (cell_m * 0.5 + 0.5)).clamp(0.0, 1.0);
                        sun_vis = sun_vis.min(1.0 - 0.85 * occl);
                        if sun_vis <= 0.16 {
                            break;
                        }
                    }
                }
            }
            let solar = (cos_inc * sun_vis).clamp(0.0, 1.0);

            *slot = LocalMetrics {
                slope_deg,
                plan: curv.plan,
                profile: curv.profile,
                ao,
                solar,
            };
        }
    });

    // Pass 2: Topological D8 drainage flow accumulation (descending elevation sort).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let ha = height.data.get(a).copied().unwrap_or(0.0);
        let hb = height.data.get(b).copied().unwrap_or(0.0);
        hb.total_cmp(&ha).then_with(|| a.cmp(&b))
    });

    let mut raw_accum = vec![1.0_f32; n];
    for &idx in &order {
        let cx = idx % w;
        let cz = idx / w;
        let hc = height.data.get(idx).copied().unwrap_or(0.0);
        let mut best_slope = 0.0_f32;
        let mut best_target: Option<usize> = None;

        for dz in -1_i32..=1 {
            for dx in -1_i32..=1 {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let nx = cx as i32 + dx;
                let nz = cz as i32 + dz;
                if nx < 0 || nz < 0 || nx >= w as i32 || nz >= h as i32 {
                    continue;
                }
                let n_idx = nz as usize * w + nx as usize;
                let hn = height.data.get(n_idx).copied().unwrap_or(hc);
                let dist = if dx == 0 || dz == 0 {
                    cell_m
                } else {
                    cell_m * std::f32::consts::SQRT_2
                };
                let drop_slope = (hc - hn) / dist;
                if drop_slope > best_slope {
                    best_slope = drop_slope;
                    best_target = Some(n_idx);
                }
            }
        }
        if let Some(target) = best_target {
            raw_accum[target] += raw_accum[idx];
        }
    }

    let max_excess = raw_accum
        .iter()
        .map(|&a| (a - 1.0).max(0.0))
        .fold(0.0_f32, f32::max);
    let log_denom = libm::logf(1.0 + max_excess.max(1.0));

    // Pass 3 (parallel rows): assemble normalized masks + scree + Topographic Wetness Index moisture.
    let mut slope_buf = vec![0.0_f32; n];
    let mut plan_buf = vec![0.0_f32; n];
    let mut profile_buf = vec![0.0_f32; n];
    let mut ao_buf = vec![0.0_f32; n];
    let mut flow_buf = vec![0.0_f32; n];
    let mut scree_buf = vec![0.0_f32; n];
    let mut moisture_buf = vec![0.0_f32; n];
    let mut solar_buf = vec![0.0_f32; n];

    let mut packed = vec![[0.0_f32; 8]; n];
    parallel_rows(w, h, &mut packed, |z, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let idx = z * w + x;
            let m = local[idx];
            let accum_cells = raw_accum[idx];
            let flow_norm = if max_excess <= 1e-4 {
                0.0
            } else {
                (libm::logf(1.0 + (accum_cells - 1.0).max(0.0)) / log_denom).clamp(0.0, 1.0)
            };

            // Scree/talus: accumulates at cliff aprons (20..48 deg slope) downhill from steep cliffs (>42 deg).
            let mut max_uphill_cliff = 0.0_f32;
            let hc = height.get_clamped(x as i32, z as i32);
            for dz in -3_i32..=3 {
                for dx in -3_i32..=3 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let nz = (z as i32 + dz).clamp(0, h as i32 - 1) as usize;
                    let n_idx = nz * w + nx;
                    if height.get_clamped(nx as i32, nz as i32) > hc + 0.5 {
                        let s_up = local[n_idx].slope_deg;
                        let cliff_w = ((s_up - 36.0) / 22.0).clamp(0.0, 1.0);
                        max_uphill_cliff = max_uphill_cliff.max(cliff_w);
                    }
                }
            }
            let repose_band = if m.slope_deg < 14.0 {
                0.0
            } else if m.slope_deg <= 34.0 {
                ((m.slope_deg - 14.0) / 20.0).clamp(0.0, 1.0)
            } else {
                (1.0 - (m.slope_deg - 34.0) / 22.0).clamp(0.0, 1.0)
            };
            let foot_concavity = (m.profile * 12.0).clamp(0.0, 0.35);
            let scree_val = (repose_band * (0.35 + 0.65 * max_uphill_cliff)
                + foot_concavity * repose_band)
                .clamp(0.0, 1.0);

            // Moisture: Topographic Wetness Index + valley convergence + shade retention.
            let tan_s = libm::tanf(m.slope_deg.to_radians()).max(0.035);
            let twi_raw = libm::logf((accum_cells * cell_m) / tan_s);
            let twi_norm = ((twi_raw + 0.5) / 8.5).clamp(0.0, 1.0);
            let valley_conv = (m.plan * 16.0).clamp(0.0, 0.25);
            let shade_ret = (1.0 - m.ao) * 0.15 + (1.0 - m.solar) * 0.12;
            let moisture_val =
                (0.68 * twi_norm + 0.22 * flow_norm + valley_conv + shade_ret).clamp(0.0, 1.0);

            *out = [
                m.slope_deg,
                m.plan,
                m.profile,
                m.ao,
                flow_norm,
                scree_val,
                moisture_val,
                m.solar,
            ];
        }
    });

    for (i, v) in packed.into_iter().enumerate() {
        slope_buf[i] = v[0];
        plan_buf[i] = v[1];
        profile_buf[i] = v[2];
        ao_buf[i] = v[3];
        flow_buf[i] = v[4];
        scree_buf[i] = v[5];
        moisture_buf[i] = v[6];
        solar_buf[i] = v[7];
    }

    let wu = w as u32;
    let hu = h as u32;
    AnalyticalMasks {
        slope_deg: MaskField::from_f32("slope_deg", wu, hu, slope_buf).expect("valid dims"),
        plan_curvature: MaskField::from_f32("plan_curvature", wu, hu, plan_buf)
            .expect("valid dims"),
        profile_curvature: MaskField::from_f32("profile_curvature", wu, hu, profile_buf)
            .expect("valid dims"),
        horizon_ao: MaskField::from_f32("horizon_ao", wu, hu, ao_buf).expect("valid dims"),
        flow_accum: MaskField::from_f32("flow_accum", wu, hu, flow_buf).expect("valid dims"),
        scree: MaskField::from_f32("scree", wu, hu, scree_buf).expect("valid dims"),
        moisture: MaskField::from_f32("moisture", wu, hu, moisture_buf).expect("valid dims"),
        solar_insolation: MaskField::from_f32("solar_insolation", wu, hu, solar_buf)
            .expect("valid dims"),
    }
}

// ---------------------------------------------------------------------------
// One-Click Colorize LUT Node
// ---------------------------------------------------------------------------

/// Material & PBR texture outputs emitted by [`apply_colorize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorizeOutput {
    pub albedo_rgba8: Vec<[u8; 4]>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub material_id: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Biome palette parameters for one-click terrain colorization.
#[derive(Clone, Copy, Debug)]
struct BiomeLutPalette {
    veg_color: [f32; 3],
    soil_color: [f32; 3],
    rock_color: [f32; 3],
    scree_color: [f32; 3],
    snow_or_ash_color: [f32; 3],
    wet_color: [f32; 3],
    veg_roughness: f32,
    rock_roughness: f32,
    snow_or_ash_roughness: f32,
    rock_metallic: f32,
    snow_threshold_norm: f32,
    rock_slope_deg: f32,
    veg_moisture_bias: f32,
}

const fn palette_for_preset(preset: ColorizePreset) -> BiomeLutPalette {
    match preset {
        ColorizePreset::RealisticAlpine => BiomeLutPalette {
            veg_color: [0.16, 0.34, 0.14],
            soil_color: [0.33, 0.25, 0.17],
            rock_color: [0.43, 0.44, 0.46],
            scree_color: [0.54, 0.53, 0.50],
            snow_or_ash_color: [0.92, 0.95, 0.98],
            wet_color: [0.13, 0.24, 0.16],
            veg_roughness: 0.78,
            rock_roughness: 0.84,
            snow_or_ash_roughness: 0.38,
            rock_metallic: 0.02,
            snow_threshold_norm: 0.68,
            rock_slope_deg: 36.0,
            veg_moisture_bias: 0.35,
        },
        ColorizePreset::AthenaionMediterranean => BiomeLutPalette {
            veg_color: [0.36, 0.42, 0.20],
            soil_color: [0.64, 0.46, 0.28],
            rock_color: [0.76, 0.71, 0.62],
            scree_color: [0.68, 0.57, 0.44],
            snow_or_ash_color: [0.88, 0.85, 0.79],
            wet_color: [0.24, 0.32, 0.22],
            veg_roughness: 0.82,
            rock_roughness: 0.74,
            snow_or_ash_roughness: 0.65,
            rock_metallic: 0.01,
            snow_threshold_norm: 0.92,
            rock_slope_deg: 32.0,
            veg_moisture_bias: 0.25,
        },
        ColorizePreset::FernbankTemperate => BiomeLutPalette {
            veg_color: [0.14, 0.38, 0.13],
            soil_color: [0.28, 0.21, 0.14],
            rock_color: [0.38, 0.40, 0.39],
            scree_color: [0.46, 0.44, 0.38],
            snow_or_ash_color: [0.85, 0.89, 0.93],
            wet_color: [0.11, 0.22, 0.12],
            veg_roughness: 0.74,
            rock_roughness: 0.82,
            snow_or_ash_roughness: 0.44,
            rock_metallic: 0.02,
            snow_threshold_norm: 0.82,
            rock_slope_deg: 38.0,
            veg_moisture_bias: 0.48,
        },
        ColorizePreset::AridDesert => BiomeLutPalette {
            veg_color: [0.45, 0.43, 0.24],
            soil_color: [0.78, 0.58, 0.34],
            rock_color: [0.58, 0.33, 0.21],
            scree_color: [0.69, 0.47, 0.31],
            snow_or_ash_color: [0.84, 0.74, 0.58],
            wet_color: [0.32, 0.36, 0.20],
            veg_roughness: 0.86,
            rock_roughness: 0.88,
            snow_or_ash_roughness: 0.79,
            rock_metallic: 0.03,
            snow_threshold_norm: 0.96,
            rock_slope_deg: 30.0,
            veg_moisture_bias: 0.12,
        },
        ColorizePreset::Volcanic => BiomeLutPalette {
            veg_color: [0.19, 0.25, 0.14],
            soil_color: [0.22, 0.18, 0.16],
            rock_color: [0.13, 0.13, 0.15],
            scree_color: [0.26, 0.21, 0.19],
            snow_or_ash_color: [0.42, 0.41, 0.42],
            wet_color: [0.10, 0.11, 0.12],
            veg_roughness: 0.80,
            rock_roughness: 0.62,
            snow_or_ash_roughness: 0.90,
            rock_metallic: 0.10,
            snow_threshold_norm: 0.74,
            rock_slope_deg: 28.0,
            veg_moisture_bias: 0.20,
        },
    }
}

/// Apply one-click analytical biome LUT colorization using [`HeightField`],
/// [`AnalyticalMasks`], optional [`RoadsideField`], and [`ColorizePreset`].
#[must_use]
pub fn apply_colorize(
    height: &HeightField,
    masks: &AnalyticalMasks,
    roadside: Option<&RoadsideField>,
    preset: ColorizePreset,
) -> ColorizeOutput {
    let w = height.width.max(1) as usize;
    let h = height.height.max(1) as usize;
    let n = w * h;
    let pal = palette_for_preset(preset);
    let (min_h, max_h) = height.min_max();
    let inv_span = 1.0 / (max_h - min_h).max(1.0);

    let use_masks =
        masks.slope_deg.width == height.width && masks.slope_deg.height == height.height;
    let use_roadside =
        roadside.is_some_and(|rf| rf.width == height.width && rf.height == height.height);

    let mut packed = vec![([0_u8; 4], 0.8_f32, 0.0_f32, MAT_SOIL); n];
    parallel_rows(w, h, &mut packed, |z, row| {
        for (x, slot) in row.iter_mut().enumerate() {
            let gx = x as u32;
            let gz = z as u32;
            let elev = height.get_clamped(x as i32, z as i32);
            let h_norm = ((elev - min_h) * inv_span).clamp(0.0, 1.0);

            let (slope, ao, flow, scree_w, moist, solar) = if use_masks {
                (
                    masks.slope_deg.get_f32(gx, gz),
                    masks.horizon_ao.get_f32(gx, gz).clamp(0.0, 1.0),
                    masks.flow_accum.get_f32(gx, gz).clamp(0.0, 1.0),
                    masks.scree.get_f32(gx, gz).clamp(0.0, 1.0),
                    masks.moisture.get_f32(gx, gz).clamp(0.0, 1.0),
                    masks.solar_insolation.get_f32(gx, gz).clamp(0.0, 1.0),
                )
            } else {
                (
                    height.slope_degrees_at_cell(gx, gz),
                    1.0,
                    0.0,
                    0.0,
                    0.25,
                    0.8,
                )
            };

            let rock_w = ((slope - pal.rock_slope_deg) / 18.0).clamp(0.0, 1.0);
            let snow_w = ((h_norm - pal.snow_threshold_norm) / 0.14).clamp(0.0, 1.0)
                * (1.0 - ((slope - 48.0) / 26.0).clamp(0.0, 1.0));
            let wet_w = (flow * 0.65 + (moist - 0.55).max(0.0) * 1.1).clamp(0.0, 1.0)
                * (1.0 - rock_w * 0.7);
            let veg_w = ((1.0 - rock_w)
                * (1.0 - snow_w)
                * (1.0 - scree_w * 0.85)
                * (0.30 + pal.veg_moisture_bias + 0.55 * moist))
                .clamp(0.0, 1.0);
            let soil_w = ((1.0 - rock_w) * (1.0 - snow_w) * (1.0 - veg_w * 0.65)).clamp(0.05, 1.0);

            // Normalized material weight blend
            let sum_w = (veg_w + soil_w + rock_w + scree_w + snow_w + wet_w).max(1e-5);
            let mut rgb: [f32; 3] = std::array::from_fn(|c| {
                (pal.veg_color[c] * veg_w
                    + pal.soil_color[c] * soil_w
                    + pal.rock_color[c] * rock_w
                    + pal.scree_color[c] * scree_w
                    + pal.snow_or_ash_color[c] * snow_w
                    + pal.wet_color[c] * wet_w)
                    / sum_w
            });

            let mut rough = (pal.veg_roughness * veg_w
                + 0.88 * soil_w
                + pal.rock_roughness * rock_w
                + 0.90 * scree_w
                + pal.snow_or_ash_roughness * snow_w
                + 0.22 * wet_w)
                / sum_w;
            let mut metal = (pal.rock_metallic * rock_w) / sum_w;

            let mut mat_id = MAT_SOIL;
            let mut best_w = soil_w;
            for &(cand_id, cand_w) in &[
                (MAT_VEGETATION, veg_w),
                (MAT_ROCK_CLIFF, rock_w),
                (MAT_SCREE_TALUS, scree_w),
                (MAT_SNOW_OR_ASH, snow_w),
                (MAT_WET_BED, wet_w),
            ] {
                if cand_w > best_w {
                    best_w = cand_w;
                    mat_id = cand_id;
                }
            }

            // Optional roadside corridor material & roughness override
            if use_roadside && let Some(rf) = roadside {
                let rc = rf.cells[z * w + x];
                if rc.zone_blend < 0.22 {
                    // Travelled asphalt/packed roadway
                    let t = 1.0 - (rc.zone_blend / 0.22).clamp(0.0, 1.0);
                    let road_rgb = [0.18, 0.18, 0.20];
                    for (dst, src) in rgb.iter_mut().zip(road_rgb) {
                        *dst += (src - *dst) * t;
                    }
                    rough = (rough + (0.68 - rough) * t - rc.moisture.clamp(0.0, 1.0) * 0.35)
                        .clamp(0.08, 1.0);
                    metal *= 1.0 - t;
                    if t > 0.5 {
                        mat_id = MAT_ROAD_ASPHALT;
                    }
                } else if rc.zone_blend < 0.58 {
                    // Shoulder / drainage ditch gravel
                    let t = (1.0 - (rc.zone_blend - 0.22) / 0.36).clamp(0.0, 1.0);
                    let verge_rgb = [0.44, 0.41, 0.36];
                    for (dst, src) in rgb.iter_mut().zip(verge_rgb) {
                        *dst += (src - *dst) * (0.75 * t);
                    }
                    rough = (rough * (1.0 - 0.5 * t) + 0.82 * (0.5 * t) - rc.moisture * 0.20)
                        .clamp(0.08, 1.0);
                    if t > 0.45 {
                        mat_id = MAT_ROAD_SHOULDER;
                    }
                }
            }

            // Subtle micro-AO & solar tinting
            let shade = (0.76 + 0.16 * ao + 0.08 * solar).clamp(0.55, 1.08);
            let r8 = (rgb[0] * shade * 255.0).round().clamp(0.0, 255.0) as u8;
            let g8 = (rgb[1] * shade * 255.0).round().clamp(0.0, 255.0) as u8;
            let b8 = (rgb[2] * shade * 255.0).round().clamp(0.0, 255.0) as u8;

            *slot = (
                [r8, g8, b8, 255],
                rough.clamp(0.05, 1.0),
                metal.clamp(0.0, 1.0),
                mat_id,
            );
        }
    });

    let mut albedo_rgba8 = Vec::with_capacity(n);
    let mut roughness = Vec::with_capacity(n);
    let mut metallic = Vec::with_capacity(n);
    let mut material_id = Vec::with_capacity(n);
    for (rgba, r, m, id) in packed {
        albedo_rgba8.push(rgba);
        roughness.push(r);
        metallic.push(m);
        material_id.push(id);
    }

    ColorizeOutput {
        albedo_rgba8,
        roughness,
        metallic,
        material_id,
        width: w as u32,
        height: h as u32,
    }
}

/// GPU uniform layout matching [`COLORIZE_LUT_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuColorizeUniforms {
    /// `[width, height, preset_id, has_roadside]`
    pub dims: [u32; 4],
    /// `[min_height, inv_height_span, snow_threshold_norm, rock_slope_deg]`
    pub range_params: [f32; 4],
    /// `[veg_rgb.r, veg_rgb.g, veg_rgb.b, veg_moisture_bias]`
    pub veg_rgba: [f32; 4],
    /// `[soil_rgb.r, soil_rgb.g, soil_rgb.b, veg_roughness]`
    pub soil_rgba: [f32; 4],
    /// `[rock_rgb.r, rock_rgb.g, rock_rgb.b, rock_roughness]`
    pub rock_rgba: [f32; 4],
    /// `[scree_rgb.r, scree_rgb.g, scree_rgb.b, rock_metallic]`
    pub scree_rgba: [f32; 4],
    /// `[snow_rgb.r, snow_rgb.g, snow_rgb.b, snow_roughness]`
    pub snow_rgba: [f32; 4],
    /// `[wet_rgb.r, wet_rgb.g, wet_rgb.b, 0.0]`
    pub wet_rgba: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuColorizeUniforms>() == 128);

impl GpuColorizeUniforms {
    /// Construct GPU colorize LUT uniforms for a heightfield and [`ColorizePreset`].
    #[must_use]
    pub fn new(height: &HeightField, preset: ColorizePreset, has_roadside: bool) -> Self {
        let pal = palette_for_preset(preset);
        let (min_h, max_h) = height.min_max();
        let inv_span = 1.0 / (max_h - min_h).max(1.0);
        let preset_id = match preset {
            ColorizePreset::FernbankTemperate => 0,
            ColorizePreset::RealisticAlpine => 1,
            ColorizePreset::AthenaionMediterranean => 2,
            ColorizePreset::AridDesert => 3,
            ColorizePreset::Volcanic => 4,
        };
        Self {
            dims: [
                height.width,
                height.height,
                preset_id,
                u32::from(has_roadside),
            ],
            range_params: [min_h, inv_span, pal.snow_threshold_norm, pal.rock_slope_deg],
            veg_rgba: [
                pal.veg_color[0],
                pal.veg_color[1],
                pal.veg_color[2],
                pal.veg_moisture_bias,
            ],
            soil_rgba: [
                pal.soil_color[0],
                pal.soil_color[1],
                pal.soil_color[2],
                pal.veg_roughness,
            ],
            rock_rgba: [
                pal.rock_color[0],
                pal.rock_color[1],
                pal.rock_color[2],
                pal.rock_roughness,
            ],
            scree_rgba: [
                pal.scree_color[0],
                pal.scree_color[1],
                pal.scree_color[2],
                pal.rock_metallic,
            ],
            snow_rgba: [
                pal.snow_or_ash_color[0],
                pal.snow_or_ash_color[1],
                pal.snow_or_ash_color[2],
                pal.snow_or_ash_roughness,
            ],
            wet_rgba: [pal.wet_color[0], pal.wet_color[1], pal.wet_color[2], 0.0],
        }
    }
}

/// WGSL compute shader (`cs_colorize_lut`) evaluating biome material blending, roadside
/// corridor asphalt/verge overrides, PBR roughness/metallic, and packed RGBA8 albedo.
pub const COLORIZE_LUT_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain One-Click Colorize LUT Compute Shader
struct ColorizeUniforms {
    dims: vec4<u32>,         // [width, height, preset_id, has_roadside]
    range_params: vec4<f32>, // [min_h, inv_span, snow_thresh_norm, rock_slope_deg]
    veg_rgba: vec4<f32>,
    soil_rgba: vec4<f32>,
    rock_rgba: vec4<f32>,
    scree_rgba: vec4<f32>,
    snow_rgba: vec4<f32>,
    wet_rgba: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_col: ColorizeUniforms;
@group(0) @binding(1) var<storage, read> in_heights: array<f32>;
@group(0) @binding(2) var<storage, read> in_masks_0: array<vec4<f32>>; // [slope_deg, ao, flow, scree]
@group(0) @binding(3) var<storage, read> in_masks_1: array<vec4<f32>>; // [moisture, solar, plan, profile]
@group(0) @binding(4) var<storage, read> in_roadside: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_albedo_u32: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_pbr_mat: array<vec4<f32>>; // [roughness, metallic, mat_id, 1.0]

@compute @workgroup_size(8, 8, 1)
fn cs_colorize_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_col.dims.x;
    let h = u_col.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let elev = in_heights[idx];
    let h_norm = clamp((elev - u_col.range_params.x) * u_col.range_params.y, 0.0, 1.0);

    let m0 = in_masks_0[idx];
    let m1 = in_masks_1[idx];
    let slope = m0.x;
    let ao = clamp(m0.y, 0.0, 1.0);
    let flow = clamp(m0.z, 0.0, 1.0);
    let scree_w = clamp(m0.w, 0.0, 1.0);
    let moist = clamp(m1.x, 0.0, 1.0);
    let solar = clamp(m1.y, 0.0, 1.0);

    let rock_w = clamp((slope - u_col.range_params.w) / 18.0, 0.0, 1.0);
    let snow_w = clamp((h_norm - u_col.range_params.z) / 0.14, 0.0, 1.0)
        * (1.0 - clamp((slope - 48.0) / 26.0, 0.0, 1.0));
    let wet_w = clamp(flow * 0.65 + max(moist - 0.55, 0.0) * 1.1, 0.0, 1.0) * (1.0 - rock_w * 0.7);
    let veg_w = clamp(
        (1.0 - rock_w) * (1.0 - snow_w) * (1.0 - scree_w * 0.85)
        * (0.30 + u_col.veg_rgba.w + 0.55 * moist),
        0.0,
        1.0
    );
    let soil_w = clamp((1.0 - rock_w) * (1.0 - snow_w) * (1.0 - veg_w * 0.65), 0.05, 1.0);
    let sum_w = max(veg_w + soil_w + rock_w + scree_w + snow_w + wet_w, 1e-5);

    var rgb = (
        u_col.veg_rgba.xyz * veg_w
        + u_col.soil_rgba.xyz * soil_w
        + u_col.rock_rgba.xyz * rock_w
        + u_col.scree_rgba.xyz * scree_w
        + u_col.snow_rgba.xyz * snow_w
        + u_col.wet_rgba.xyz * wet_w
    ) / sum_w;

    var rough = (
        u_col.soil_rgba.w * veg_w
        + 0.88 * soil_w
        + u_col.rock_rgba.w * rock_w
        + 0.90 * scree_w
        + u_col.snow_rgba.w * snow_w
        + 0.22 * wet_w
    ) / sum_w;
    var metal = (u_col.scree_rgba.w * rock_w) / sum_w;

    var mat_id: f32 = 1.0;
    var best_w = soil_w;
    if (veg_w > best_w) { best_w = veg_w; mat_id = 0.0; }
    if (rock_w > best_w) { best_w = rock_w; mat_id = 2.0; }
    if (scree_w > best_w) { best_w = scree_w; mat_id = 3.0; }
    if (snow_w > best_w) { best_w = snow_w; mat_id = 4.0; }
    if (wet_w > best_w) { mat_id = 5.0; }

    if (u_col.dims.w != 0u) {
        let rc = in_roadside[idx];
        if (rc.w < 0.22) {
            let t = 1.0 - clamp(rc.w / 0.22, 0.0, 1.0);
            rgb = mix(rgb, vec3<f32>(0.18, 0.18, 0.20), t);
            rough = clamp(mix(rough, 0.68, t) - clamp(rc.z, 0.0, 1.0) * 0.35, 0.08, 1.0);
            metal = metal * (1.0 - t);
            if (t > 0.5) {
                mat_id = 6.0;
            }
        } else if (rc.w < 0.58) {
            let t = clamp(1.0 - (rc.w - 0.22) / 0.36, 0.0, 1.0);
            rgb = mix(rgb, vec3<f32>(0.44, 0.41, 0.36), 0.75 * t);
            rough = clamp(mix(rough, 0.82, 0.5 * t) - rc.z * 0.20, 0.08, 1.0);
            if (t > 0.45) {
                mat_id = 7.0;
            }
        }
    }

    let shade = clamp(0.76 + 0.16 * ao + 0.08 * solar, 0.55, 1.08);
    let r8 = u32(clamp(round(rgb.x * shade * 255.0), 0.0, 255.0));
    let g8 = u32(clamp(round(rgb.y * shade * 255.0), 0.0, 255.0));
    let b8 = u32(clamp(round(rgb.z * shade * 255.0), 0.0, 255.0));
    out_albedo_u32[idx] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    out_pbr_mat[idx] = vec4<f32>(clamp(rough, 0.05, 1.0), clamp(metal, 0.0, 1.0), mat_id, 1.0);
}
"#;

fn parallel_rows<T: Send>(
    width: usize,
    height: usize,
    dst: &mut [T],
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, height.max(1));
    if workers <= 1 || width * height < 512 {
        for (z, row) in dst.chunks_exact_mut(width).enumerate() {
            f(z, row);
        }
        return;
    }
    let rows_per = height.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut remaining = dst;
        let mut row_cursor = 0_usize;
        while !remaining.is_empty() {
            let take = rows_per.min(height - row_cursor);
            let (chunk, rest) = remaining.split_at_mut(take * width);
            let start = row_cursor;
            let f_ref = &f;
            scope.spawn(move || {
                for (lz, row) in chunk.chunks_exact_mut(width).enumerate() {
                    f_ref(start + lz, row);
                }
            });
            remaining = rest;
            row_cursor += take;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::RoadsideCell;
    use crate::gpu_pool::{TERRAIN_ANALYTICAL_MASKS_WGSL, validate_wgsl_naga};

    fn make_alpine_valley_heightfield() -> HeightField {
        let w = 64_u32;
        let h = 64_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                let dx = p.x - 64.0;
                let dz = p.y - 64.0;
                // Tall mountain ridge on west/north with V-shaped canyon draining east at z=64.
                let ridge = 75.0 * libm::expf(-(dx + 24.0) * (dx + 24.0) / 500.0);
                let canyon_wall = 0.75 * dz.abs();
                let stream_dip = -6.0 * libm::expf(-(dz * dz) / 36.0);
                let slope_e = -0.15 * p.x;
                hf.set(gx, gz, 25.0 + ridge + canyon_wall + stream_dip + slope_e);
            }
        }
        hf
    }

    #[test]
    fn analytical_masks_invariants_and_wgsl_compatibility() {
        let ana_summary =
            validate_wgsl_naga("terrain_analytical_masks", TERRAIN_ANALYTICAL_MASKS_WGSL).unwrap();
        assert_eq!(ana_summary.entry_points, vec!["cs_analytical_masks"]);

        let hf = make_alpine_valley_heightfield();
        let _u = analytical_masks_wgsl_uniforms(&hf, Vec3::new(0.6, 0.7, 0.2));

        let masks_east = compute_analytical_masks(&hf, Vec3::new(0.85, 0.45, 0.2));
        let masks_west = compute_analytical_masks(&hf, Vec3::new(-0.85, 0.45, 0.2));

        // Deterministic parity
        assert_eq!(
            masks_east,
            compute_analytical_masks(&hf, Vec3::new(0.85, 0.45, 0.2))
        );

        // Verify all 8 masks have matching dimensions and bounded finite values.
        for gz in 0..hf.height {
            for gx in 0..hf.width {
                let s = masks_east.slope_deg.get_f32(gx, gz);
                let plan = masks_east.plan_curvature.get_f32(gx, gz);
                let prof = masks_east.profile_curvature.get_f32(gx, gz);
                let ao = masks_east.horizon_ao.get_f32(gx, gz);
                let flow = masks_east.flow_accum.get_f32(gx, gz);
                let scree = masks_east.scree.get_f32(gx, gz);
                let moist = masks_east.moisture.get_f32(gx, gz);
                let solar = masks_east.solar_insolation.get_f32(gx, gz);

                assert!((0.0..90.0).contains(&s));
                assert!(plan.is_finite() && prof.is_finite());
                assert!((0.0..=1.0).contains(&ao));
                assert!((0.0..=1.0).contains(&flow));
                assert!((0.0..=1.0).contains(&scree));
                assert!((0.0..=1.0).contains(&moist));
                assert!((0.0..=1.0).contains(&solar));
            }
        }

        // Canyon floor (z=32) must have higher flow_accum & moisture, and lower horizon_ao than ridge peak.
        let flow_canyon = masks_east.flow_accum.get_f32(48, 32);
        let flow_wall = masks_east.flow_accum.get_f32(20, 4);
        assert!(
            flow_canyon > flow_wall,
            "valley floor flow {flow_canyon} should exceed upper slope {flow_wall}"
        );
        let ao_canyon = masks_east.horizon_ao.get_f32(30, 32);
        let ao_rim = masks_east.horizon_ao.get_f32(20, 2);
        assert!(
            ao_canyon < ao_rim,
            "canyon floor AO {ao_canyon} should be more occluded than upper rim {ao_rim}"
        );

        // Opposite sun directions must flip directional solar insolation across east vs west slopes.
        assert_ne!(masks_east.solar_insolation, masks_west.solar_insolation);
    }

    #[test]
    fn colorize_presets_roadside_override_and_wgsl_validation() {
        let col_summary = validate_wgsl_naga("colorize_lut", COLORIZE_LUT_WGSL).unwrap();
        assert_eq!(col_summary.entry_points, vec!["cs_colorize_lut"]);

        let hf = make_alpine_valley_heightfield();
        let masks = compute_analytical_masks(&hf, Vec3::new(0.5, 0.8, 0.3));
        let mut rf = RoadsideField::new(hf.width, hf.height).unwrap();
        for x in 0..hf.width as usize {
            rf.cells[32 * hf.width as usize + x] = RoadsideCell {
                signed_dist: 0.5,
                cut_fill_delta: 0.0,
                moisture: 0.25,
                zone_blend: 0.02,
            };
        }

        let presets = [
            ColorizePreset::RealisticAlpine,
            ColorizePreset::MediterraneanAthenaion,
            ColorizePreset::FernbankTemperate,
            ColorizePreset::AridDesert,
            ColorizePreset::Volcanic,
        ];
        let mut outputs = Vec::new();
        for preset in presets {
            let out = apply_colorize(&hf, &masks, Some(&rf), preset);
            assert_eq!(out.width, hf.width);
            assert_eq!(out.height, hf.height);
            assert_eq!(out.albedo_rgba8.len(), (hf.width * hf.height) as usize);
            assert_eq!(out.roughness.len(), out.albedo_rgba8.len());
            assert_eq!(out.metallic.len(), out.albedo_rgba8.len());
            assert_eq!(out.material_id.len(), out.albedo_rgba8.len());
            assert!(out.albedo_rgba8.iter().all(|c| c[3] == 255));
            assert!(out.roughness.iter().all(|&r| (0.05..=1.0).contains(&r)));
            assert!(out.metallic.iter().all(|&m| (0.0..=1.0).contains(&m)));
            // Road centerline row 32 should be tagged MAT_ROAD_ASPHALT
            assert_eq!(
                out.material_id[32 * hf.width as usize + 16],
                MAT_ROAD_ASPHALT
            );
            outputs.push(out);
        }

        // All 5 presets produce distinct biome color outputs.
        for i in 0..outputs.len() {
            for j in (i + 1)..outputs.len() {
                assert_ne!(outputs[i].albedo_rgba8, outputs[j].albedo_rgba8);
            }
        }
    }

    #[test]
    fn analytical_masks_and_colorize_edge_cases() {
        // Completely flat grid + downward sun + mismatched roadside/mask sizes must stay safe.
        let flat = HeightField::new(16, 16, Vec2::new(-8.0, -8.0), 1.0).unwrap();
        let masks_dark = compute_analytical_masks(&flat, Vec3::NEG_Y);
        for gz in 0..16 {
            for gx in 0..16 {
                assert!(masks_dark.slope_deg.get_f32(gx, gz).abs() < 1e-4);
                assert!((masks_dark.horizon_ao.get_f32(gx, gz) - 1.0).abs() < 1e-4);
                assert_eq!(masks_dark.flow_accum.get_f32(gx, gz), 0.0);
                assert_eq!(masks_dark.solar_insolation.get_f32(gx, gz), 0.0);
            }
        }

        let wrong_rf = RoadsideField::new(4, 4).unwrap();
        let wrong_masks =
            compute_analytical_masks(&HeightField::new(4, 4, Vec2::ZERO, 1.0).unwrap(), Vec3::Y);
        let col = apply_colorize(
            &flat,
            &wrong_masks,
            Some(&wrong_rf),
            ColorizePreset::AridDesert,
        );
        assert_eq!(col.width, 16);
        assert_eq!(col.height, 16);
        assert_eq!(col.albedo_rgba8.len(), 256);

        let gpu_u = GpuColorizeUniforms::new(&flat, ColorizePreset::MediterraneanAthenaion, false);
        assert_eq!(gpu_u.dims, [16, 16, 2, 0]);
    }
}
