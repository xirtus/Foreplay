// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shallow Ice Approximation (SIA) glaciation & U-shaped valley carving
//! (Argudo et al. 2020 & Cordonnier et al. SIGGRAPH 2023).
//!
//! Solves coupled ice thickness `h_ice` and bedrock `h_bed` evolution using:
//! - Mass balance (accumulation above Equilibrium Line Altitude `ELA`, ablation below,
//!   and steep-headwall snow avalanche redistribution into cirques),
//! - Staggered-grid Shallow Ice Approximation (SIA) flux
//!   `q = -Gamma * h_ice^5 * |grad(h_bed + h_ice)|^2 * grad(h_bed + h_ice)`
//!   with donor-cell positivity limiting,
//! - Subglacial bedrock abrasion proportional to `|q|` carving U-shaped glacial
//!   troughs & cirques above ELA while depositing lateral/terminal moraine scree,
//! - [`GLACIATION_SIA_WGSL`] compute shader validated with `validate_wgsl_naga`.

use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField};
pub use crate::graph::GlaciationConfig;
use crate::{Result, TerrainError};

/// WGSL compute shader implementing one Shallow Ice Approximation (SIA) glaciation step
/// (`q ~ -h_ice^5 * |grad S|^2 * grad S`) with bedrock abrasion proportional to `|q|`.
pub const GLACIATION_SIA_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Shallow Ice Approximation (SIA) Glaciation Shader
struct GlaciationUniforms {
    dims: vec4<u32>,
    climate: vec4<f32>, // [cell_size, ela_altitude, precipitation, dt]
    physics: vec4<f32>, // [ice_flow_rate, abrasion_rate, moraine_deposit, h_ref]
};

@group(0) @binding(0) var<uniform> u_glac: GlaciationUniforms;
@group(0) @binding(1) var<storage, read> in_bedrock: array<f32>;
@group(0) @binding(2) var<storage, read> in_ice: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_bedrock: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_ice: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_moraine: array<f32>;

fn read_bed(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_bedrock[u32(cz) * u32(w) + u32(cx)];
}

fn read_ice(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return max(in_ice[u32(cz) * u32(w) + u32(cx)], 0.0);
}

fn read_surf(x: i32, z: i32, w: i32, h: i32) -> f32 {
    return read_bed(x, z, w, h) + read_ice(x, z, w, h);
}

fn sia_face_flux(s_a: f32, s_b: f32, h_a: f32, h_b: f32, g_perp: f32, cell_size: f32, gamma: f32, h_ref: f32) -> f32 {
    let grad_par = (s_b - s_a) / cell_size;
    let grad_sq = grad_par * grad_par + g_perp * g_perp;
    let h_donor = select(h_b, h_a, s_a > s_b);
    if (h_donor <= 1e-6) {
        return 0.0;
    }
    let h_face = 0.7 * h_donor + 0.3 * 0.5 * (h_a + h_b);
    let hn = min(h_face / h_ref, 4.0);
    let h5 = hn * hn * hn * hn * hn;
    return -gamma * h5 * grad_sq * grad_par;
}

@compute @workgroup_size(8, 8, 1)
fn cs_glaciation_sia(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_glac.dims.x);
    let h = i32(u_glac.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }

    let idx = gid.y * u_glac.dims.x + gid.x;
    let cell_size = max(u_glac.climate.x, 1e-4);
    let ela = u_glac.climate.y;
    let precip = max(u_glac.climate.z, 0.0);
    let dt = max(u_glac.climate.w, 0.0);
    let flow_k = max(u_glac.physics.x, 0.0);
    let abr_k = max(u_glac.physics.y, 0.0);
    let moraine_k = max(u_glac.physics.z, 0.0);
    let h_ref = max(u_glac.physics.w, 1.0);

    let bc = read_bed(x, z, w, h);
    let ic = read_ice(x, z, w, h);
    let sc = bc + ic;

    let s_l = read_surf(x - 1, z, w, h);
    let s_r = read_surf(x + 1, z, w, h);
    let s_d = read_surf(x, z - 1, w, h);
    let s_u = read_surf(x, z + 1, w, h);

    let i_l = read_ice(x - 1, z, w, h);
    let i_r = read_ice(x + 1, z, w, h);
    let i_d = read_ice(x, z - 1, w, h);
    let i_u = read_ice(x, z + 1, w, h);

    let g_perp_x = (s_u - s_d) / (2.0 * cell_size);
    let g_perp_z = (s_r - s_l) / (2.0 * cell_size);

    let q_right = sia_face_flux(sc, s_r, ic, i_r, g_perp_x, cell_size, flow_k, h_ref);
    let q_left = sia_face_flux(s_l, sc, i_l, ic, g_perp_x, cell_size, flow_k, h_ref);
    let q_up = sia_face_flux(sc, s_u, ic, i_u, g_perp_z, cell_size, flow_k, h_ref);
    let q_down = sia_face_flux(s_d, sc, i_d, ic, g_perp_z, cell_size, flow_k, h_ref);

    let div_q = ((q_right - q_left) + (q_up - q_down)) / cell_size;
    let qx = 0.5 * (q_right + q_left);
    let qz = 0.5 * (q_up + q_down);
    let q_mag = sqrt(qx * qx + qz * qz);

    // Mass balance relative to ELA
    let rel_alt = sc - ela;
    var mass_bal: f32 = 0.0;
    if (rel_alt > 0.0) {
        mass_bal = precip * clamp(rel_alt / 60.0, 0.0, 1.5);
    } else {
        mass_bal = -precip * 1.4 * clamp(-rel_alt / 45.0, 0.0, 2.5);
    }

    let ice_next = max(ic + (mass_bal - div_q) * dt, 0.0);
    let abrasion = abr_k * q_mag * dt;
    let moraine = select(0.0, moraine_k * max(-mass_bal, 0.0) * dt, ic > 0.01 && rel_alt <= 0.0);

    out_ice[idx] = ice_next;
    out_bedrock[idx] = bc - abrasion + moraine;
    out_moraine[idx] = moraine;
}
"#;

/// Explicit physical parameter set for Shallow Ice Approximation glaciation
/// (maps cleanly from/to [`GlaciationConfig`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlaciationParams {
    pub ela_altitude: f32,
    pub precipitation: f32,
    pub ice_flow_rate: f32,
    pub abrasion_rate: f32,
    pub moraine_deposit: f32,
    pub steps: u32,
}

impl Default for GlaciationParams {
    fn default() -> Self {
        Self::from(&GlaciationConfig::default())
    }
}

impl From<&GlaciationConfig> for GlaciationParams {
    fn from(cfg: &GlaciationConfig) -> Self {
        Self {
            ela_altitude: cfg.snowline_m,
            precipitation: 0.45,
            ice_flow_rate: cfg.ice_flow_rate,
            abrasion_rate: cfg.abrasion_rate,
            moraine_deposit: cfg.moraine_deposit,
            steps: cfg.iterations,
        }
    }
}

impl From<GlaciationParams> for GlaciationConfig {
    fn from(p: GlaciationParams) -> Self {
        Self {
            iterations: p.steps,
            snowline_m: p.ela_altitude,
            ice_flow_rate: p.ice_flow_rate,
            abrasion_rate: p.abrasion_rate,
            moraine_deposit: p.moraine_deposit,
        }
    }
}

/// Output of [`simulate_glaciation`] and [`simulate_glaciation_with_params`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlaciationOutput {
    pub bedrock: HeightField,
    pub ice_thickness: HeightField,
    pub snow_mask: MaskField,
    pub glacier_mask: MaskField,
    pub moraine_scree_mask: MaskField,
}

/// Coupled SIA glaciation & U-shaped valley carving using [`GlaciationConfig`] from the terrain DAG.
pub fn simulate_glaciation(
    bedrock: &HeightField,
    config: &GlaciationConfig,
) -> Result<GlaciationOutput> {
    let params = GlaciationParams::from(config);
    simulate_glaciation_with_params(bedrock, &params)
}

/// Coupled SIA glaciation & U-shaped valley carving using explicit [`GlaciationParams`]
/// (`ela_altitude`, `precipitation`, `ice_flow_rate`, `abrasion_rate`, `moraine_deposit`, `steps`).
pub fn simulate_glaciation_with_params(
    bedrock: &HeightField,
    params: &GlaciationParams,
) -> Result<GlaciationOutput> {
    if !params.ela_altitude.is_finite() {
        return Err(TerrainError::InvalidParameter(
            "GlaciationParams.ela_altitude must be finite".into(),
        ));
    }
    if !params.precipitation.is_finite() || params.precipitation < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "GlaciationParams.precipitation must be finite and >= 0, got {}",
            params.precipitation
        )));
    }
    if !params.ice_flow_rate.is_finite() || params.ice_flow_rate < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "GlaciationParams.ice_flow_rate must be finite and >= 0, got {}",
            params.ice_flow_rate
        )));
    }
    if !params.abrasion_rate.is_finite() || params.abrasion_rate < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "GlaciationParams.abrasion_rate must be finite and >= 0, got {}",
            params.abrasion_rate
        )));
    }
    if !params.moraine_deposit.is_finite() || params.moraine_deposit < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "GlaciationParams.moraine_deposit must be finite and >= 0, got {}",
            params.moraine_deposit
        )));
    }

    let w = bedrock.width as usize;
    let h = bedrock.height as usize;
    let len = w * h;
    let mut bed = bedrock.data.clone();
    let mut ice = vec![0.0_f32; len];

    if w < 2 || h < 2 || params.steps == 0 {
        return Ok(GlaciationOutput {
            bedrock: HeightField::from_data(
                bedrock.width,
                bedrock.height,
                bedrock.bounds_min,
                bedrock.cell_size,
                bed,
            )?,
            ice_thickness: HeightField::from_data(
                bedrock.width,
                bedrock.height,
                bedrock.bounds_min,
                bedrock.cell_size,
                ice,
            )?,
            snow_mask: MaskField::new_f32("snow_mask", bedrock.width, bedrock.height, 0.0)?,
            glacier_mask: MaskField::new_f32("glacier_mask", bedrock.width, bedrock.height, 0.0)?,
            moraine_scree_mask: MaskField::new_f32(
                "moraine_scree_mask",
                bedrock.width,
                bedrock.height,
                0.0,
            )?,
        });
    }

    let cell_size = bedrock.cell_size.max(1e-4);
    let ela = params.ela_altitude;
    let precip = params.precipitation.max(0.0);
    let flow_rate = params.ice_flow_rate.max(0.0);
    let abr_rate = params.abrasion_rate.max(0.0);
    let moraine_rate = params.moraine_deposit.max(0.0);

    // Characteristic ice thickness scale for dimensionless SIA flux normalization
    let h_ref = 16.0_f32;
    let substeps_per_step = 4_u32;
    let dt = 0.65_f32;

    let mut surf = vec![0.0_f32; len];
    let mut qx_face = vec![0.0_f32; len]; // flux across right face (x + 0.5, z)
    let mut qz_face = vec![0.0_f32; len]; // flux across top face (x, z + 0.5)
    let mut ice_next = vec![0.0_f32; len];
    let mut bed_next = vec![0.0_f32; len];
    let mut moraine_acc = vec![0.0_f32; len];
    let mut debris_load = vec![0.0_f32; len];
    let mut debris_next = vec![0.0_f32; len];

    // Pre-warm thin initial snowpack above ELA so SIA flux starts immediately even for low step counts
    for i in 0..len {
        let rel = bed[i] - ela;
        if rel > 0.0 {
            ice[i] = precip * 8.0 * (rel / 60.0).clamp(0.05, 1.5);
        }
    }

    for _step in 0..params.steps {
        for _sub in 0..substeps_per_step {
            // 1. Mass balance (accumulation above ELA, ablation below, plus steep-wall snow avalanche)
            for z in 0..h {
                for x in 0..w {
                    let idx = z * w + x;
                    let s = bed[idx] + ice[idx];
                    let rel = s - ela;
                    if rel > 0.0 {
                        // Gentle/concave cirques hold more snow; ultra-steep cliffs (>55 deg) shed downslope
                        let grad = cell_grad(&bed, w, h, x, z, cell_size);
                        let slope_deg = libm::atan2f(grad.length(), 1.0).to_degrees();
                        let hold = 1.0 - 0.75 * smoothstep(38.0, 68.0, slope_deg);
                        let acc = precip * 2.2 * (rel / 55.0).clamp(0.0, 1.6) * hold * dt;
                        ice[idx] += acc;

                        // Steep cliff snow avalanches downslope into cirque basin
                        let shed = precip * 1.4 * (rel / 55.0).clamp(0.0, 1.5) * (1.0 - hold) * dt;
                        if shed > 0.0 {
                            let low_idx = steepest_downslope_cell(&bed, w, h, x, z);
                            ice[low_idx] += shed;
                        }
                    } else {
                        let melt = precip * 2.4 * ((-rel) / 40.0).clamp(0.0, 2.5) * dt;
                        let melted = melt.min(ice[idx]);
                        ice[idx] -= melted;
                        if melted > 0.0 && debris_load[idx] > 0.0 {
                            let frac = (melted / (ice[idx] + melted + 1e-5)).clamp(0.0, 1.0);
                            let drop_m = debris_load[idx] * frac * moraine_rate;
                            bed[idx] += drop_m;
                            debris_load[idx] -= drop_m;
                            moraine_acc[idx] += drop_m + melted * moraine_rate * 0.25;
                        }
                    }
                }
            }

            // 2. Compute current ice surface S = h_bed + h_ice
            for i in 0..len {
                surf[i] = bed[i] + ice[i];
            }

            // 3. Staggered-face Shallow Ice Approximation (SIA) flux:
            //    q = -Gamma * (h_ice)^5 * |grad S|^2 * grad S
            qx_face.fill(0.0);
            qz_face.fill(0.0);

            let gamma = flow_rate * 14.0 * cell_size;
            for z in 0..h {
                let z_lo = z.saturating_sub(1);
                let z_hi = (z + 1).min(h - 1);
                let dz_span = ((z_hi - z_lo).max(1) as f32) * cell_size;
                for x in 0..(w - 1) {
                    let i_l = z * w + x;
                    let i_r = i_l + 1;
                    let s_l = surf[i_l];
                    let s_r = surf[i_r];
                    let grad_x = (s_r - s_l) / cell_size;
                    let grad_z_mid = 0.5
                        * ((surf[z_hi * w + x] - surf[z_lo * w + x])
                            + (surf[z_hi * w + x + 1] - surf[z_lo * w + x + 1]))
                        / dz_span;
                    let grad_sq = grad_x * grad_x + grad_z_mid * grad_z_mid;

                    let h_donor = if s_l > s_r { ice[i_l] } else { ice[i_r] };
                    if h_donor > 1e-6 {
                        let h_face = 0.72 * h_donor + 0.28 * 0.5 * (ice[i_l] + ice[i_r]);
                        let hn = (h_face / h_ref).min(3.5);
                        let h5 = hn * hn * hn * hn * hn;
                        qx_face[i_l] = -gamma * h5 * grad_sq * grad_x;
                    }
                }
            }

            for z in 0..(h - 1) {
                for x in 0..w {
                    let x_lo = x.saturating_sub(1);
                    let x_hi = (x + 1).min(w - 1);
                    let dx_span = ((x_hi - x_lo).max(1) as f32) * cell_size;
                    let i_d = z * w + x;
                    let i_u = i_d + w;
                    let s_d = surf[i_d];
                    let s_u = surf[i_u];
                    let grad_z = (s_u - s_d) / cell_size;
                    let grad_x_mid = 0.5
                        * ((surf[z * w + x_hi] - surf[z * w + x_lo])
                            + (surf[(z + 1) * w + x_hi] - surf[(z + 1) * w + x_lo]))
                        / dx_span;
                    let grad_sq = grad_x_mid * grad_x_mid + grad_z * grad_z;

                    let h_donor = if s_d > s_u { ice[i_d] } else { ice[i_u] };
                    if h_donor > 1e-6 {
                        let h_face = 0.72 * h_donor + 0.28 * 0.5 * (ice[i_d] + ice[i_u]);
                        let hn = (h_face / h_ref).min(3.5);
                        let h5 = hn * hn * hn * hn * hn;
                        qz_face[i_d] = -gamma * h5 * grad_sq * grad_z;
                    }
                }
            }

            // 4. Positivity-preserving flux limiter (donor cell cannot export > 85% of ice[i])
            let mut out_scale = vec![1.0_f32; len];
            for z in 0..h {
                for x in 0..w {
                    let idx = z * w + x;
                    let mut out_flux = 0.0_f32;
                    if x + 1 < w && qx_face[idx] > 0.0 {
                        out_flux += qx_face[idx];
                    }
                    if x > 0 && qx_face[idx - 1] < 0.0 {
                        out_flux += -qx_face[idx - 1];
                    }
                    if z + 1 < h && qz_face[idx] > 0.0 {
                        out_flux += qz_face[idx];
                    }
                    if z > 0 && qz_face[idx - w] < 0.0 {
                        out_flux += -qz_face[idx - w];
                    }
                    let max_out = 0.85 * ice[idx] * cell_size / dt;
                    if out_flux > max_out && out_flux > 1e-8 {
                        out_scale[idx] = max_out / out_flux;
                    }
                }
            }

            // Scale each face flux by its upwind donor's limiter
            for z in 0..h {
                for x in 0..(w - 1) {
                    let idx = z * w + x;
                    let q = qx_face[idx];
                    if q > 0.0 {
                        qx_face[idx] = q * out_scale[idx];
                    } else if q < 0.0 {
                        qx_face[idx] = q * out_scale[idx + 1];
                    }
                }
            }
            for z in 0..(h - 1) {
                for x in 0..w {
                    let idx = z * w + x;
                    let q = qz_face[idx];
                    if q > 0.0 {
                        qz_face[idx] = q * out_scale[idx];
                    } else if q < 0.0 {
                        qz_face[idx] = q * out_scale[idx + w];
                    }
                }
            }

            // 5. Conservative update of ice thickness, debris advection, and bedrock abrasion ~ |q|
            ice_next.copy_from_slice(&ice);
            bed_next.copy_from_slice(&bed);
            debris_next.copy_from_slice(&debris_load);

            for z in 0..h {
                for x in 0..w {
                    let idx = z * w + x;
                    let q_r = if x + 1 < w { qx_face[idx] } else { 0.0 };
                    let q_l = if x > 0 { qx_face[idx - 1] } else { 0.0 };
                    let q_u = if z + 1 < h { qz_face[idx] } else { 0.0 };
                    let q_d = if z > 0 { qz_face[idx - w] } else { 0.0 };

                    let div_q = ((q_r - q_l) + (q_u - q_d)) / cell_size;
                    ice_next[idx] = (ice[idx] - div_q * dt).max(0.0);

                    // Advect supraglacial/englacial moraine debris along ice flux
                    let mut deb_delta = 0.0_f32;
                    if x + 1 < w {
                        if q_r > 0.0 && ice[idx] > 1e-5 {
                            deb_delta -=
                                debris_load[idx] * (q_r * dt / (ice[idx] * cell_size)).min(0.8);
                        } else if q_r < 0.0 && ice[idx + 1] > 1e-5 {
                            deb_delta += debris_load[idx + 1]
                                * (-q_r * dt / (ice[idx + 1] * cell_size)).min(0.8);
                        }
                    }
                    if x > 0 {
                        if q_l < 0.0 && ice[idx] > 1e-5 {
                            deb_delta -=
                                debris_load[idx] * (-q_l * dt / (ice[idx] * cell_size)).min(0.8);
                        } else if q_l > 0.0 && ice[idx - 1] > 1e-5 {
                            deb_delta += debris_load[idx - 1]
                                * (q_l * dt / (ice[idx - 1] * cell_size)).min(0.8);
                        }
                    }
                    if z + 1 < h {
                        if q_u > 0.0 && ice[idx] > 1e-5 {
                            deb_delta -=
                                debris_load[idx] * (q_u * dt / (ice[idx] * cell_size)).min(0.8);
                        } else if q_u < 0.0 && ice[idx + w] > 1e-5 {
                            deb_delta += debris_load[idx + w]
                                * (-q_u * dt / (ice[idx + w] * cell_size)).min(0.8);
                        }
                    }
                    if z > 0 {
                        if q_d < 0.0 && ice[idx] > 1e-5 {
                            deb_delta -=
                                debris_load[idx] * (-q_d * dt / (ice[idx] * cell_size)).min(0.8);
                        } else if q_d > 0.0 && ice[idx - w] > 1e-5 {
                            deb_delta += debris_load[idx - w]
                                * (q_d * dt / (ice[idx - w] * cell_size)).min(0.8);
                        }
                    }
                    debris_next[idx] = (debris_load[idx] + deb_delta).max(0.0);

                    // Bedrock abrasion proportional to |q| (carving U-valleys & cirques)
                    let qx_c = 0.5 * (q_r + q_l);
                    let qz_c = 0.5 * (q_u + q_d);
                    let q_mag = libm::hypotf(qx_c, qz_c);
                    if q_mag > 1e-6 && ice[idx] > 0.05 {
                        // Subglacial abrasion + U-trough floor/wall rounding beneath moving glacier
                        let raw_abr = abr_rate * q_mag * 0.08 * dt;
                        let capped_abr = raw_abr.min(0.45 * cell_size);
                        bed_next[idx] -= capped_abr;
                        debris_next[idx] += capped_abr * 0.35;

                        // Gentle subglacial smoothing beneath thick sliding ice turns V-keels into parabolic U-troughs
                        let lap = cell_laplacian(&bed, w, h, x, z);
                        let ice_w = (ice[idx] / h_ref).clamp(0.0, 1.0);
                        bed_next[idx] += lap * (0.04 * abr_rate.min(1.0) * ice_w);
                    }
                }
            }

            std::mem::swap(&mut ice, &mut ice_next);
            std::mem::swap(&mut bed, &mut bed_next);
            std::mem::swap(&mut debris_load, &mut debris_next);
        }
    }

    // Build final masks: snow_mask, glacier_mask, moraine_scree_mask
    let mut snow_vals = vec![0.0_f32; len];
    let mut glacier_vals = vec![0.0_f32; len];
    let mut moraine_vals = vec![0.0_f32; len];

    let bed_field = HeightField::from_data(
        bedrock.width,
        bedrock.height,
        bedrock.bounds_min,
        bedrock.cell_size,
        bed,
    )?;
    let ice_field = HeightField::from_data(
        bedrock.width,
        bedrock.height,
        bedrock.bounds_min,
        bedrock.cell_size,
        ice,
    )?;

    let max_moraine = moraine_acc.iter().copied().fold(0.0_f32, f32::max);
    for z in 0..h {
        for x in 0..w {
            let idx = z * w + x;
            let b = bed_field.data[idx];
            let ic = ice_field.data[idx];
            let s = b + ic;
            let bed_slope_deg = bed_field.slope_degrees_at_cell(x as u32, z as u32);

            let alt_snow = smoothstep(ela - 8.0, ela + 28.0, s);
            let slope_hold = 1.0 - smoothstep(42.0, 68.0, bed_slope_deg);
            // Active glaciers carry their own firn/snow blanket even over steep subglacial beds
            let ice_snow = (ic / 1.5).clamp(0.0, 1.0);
            snow_vals[idx] = (alt_snow * slope_hold).max(ice_snow).clamp(0.0, 1.0);

            glacier_vals[idx] = smoothstep(0.35, 8.0, ic);

            // Moraine & scree accumulate at glacier margins, terminal tongues, and steep cirque scree aprons
            let margin_factor = if ic > 0.05 && ic < 4.5 {
                1.0 - (ic / 4.5)
            } else {
                0.0
            };
            let scree_factor = if b > ela - 15.0 && bed_slope_deg > 32.0 && ic < 2.0 {
                smoothstep(32.0, 52.0, bed_slope_deg) * 0.65
            } else {
                0.0
            };
            let dep_norm = if max_moraine > 1e-5 {
                (moraine_acc[idx] / max_moraine).clamp(0.0, 1.0)
            } else {
                0.0
            };
            moraine_vals[idx] = dep_norm
                .max(margin_factor * 0.6)
                .max(scree_factor)
                .clamp(0.0, 1.0);
        }
    }

    Ok(GlaciationOutput {
        bedrock: bed_field,
        ice_thickness: ice_field,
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

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn cell_grad(
    grid: &[f32],
    w: usize,
    h: usize,
    x: usize,
    z: usize,
    cell_size: f32,
) -> bevy_math::Vec2 {
    let x_lo = x.saturating_sub(1);
    let x_hi = (x + 1).min(w - 1);
    let z_lo = z.saturating_sub(1);
    let z_hi = (z + 1).min(h - 1);
    let dx = ((x_hi - x_lo).max(1) as f32) * cell_size;
    let dz = ((z_hi - z_lo).max(1) as f32) * cell_size;
    bevy_math::Vec2::new(
        (grid[z * w + x_hi] - grid[z * w + x_lo]) / dx,
        (grid[z_hi * w + x] - grid[z_lo * w + x]) / dz,
    )
}

#[inline]
fn cell_laplacian(grid: &[f32], w: usize, h: usize, x: usize, z: usize) -> f32 {
    let x_lo = x.saturating_sub(1);
    let x_hi = (x + 1).min(w - 1);
    let z_lo = z.saturating_sub(1);
    let z_hi = (z + 1).min(h - 1);
    let hc = grid[z * w + x];
    0.25 * (grid[z * w + x_lo] + grid[z * w + x_hi] + grid[z_lo * w + x] + grid[z_hi * w + x]) - hc
}

#[inline]
fn steepest_downslope_cell(grid: &[f32], w: usize, h: usize, x: usize, z: usize) -> usize {
    let mut best_idx = z * w + x;
    let mut best_h = grid[best_idx];
    for dz in -1_isize..=1 {
        for dx in -1_isize..=1 {
            if dx == 0 && dz == 0 {
                continue;
            }
            let nx = x as isize + dx;
            let nz = z as isize + dz;
            if nx < 0 || nz < 0 || nx >= w as isize || nz >= h as isize {
                continue;
            }
            let j = nz as usize * w + nx as usize;
            if grid[j] < best_h {
                best_h = grid[j];
                best_idx = j;
            }
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;
    use bevy_math::Vec2;

    #[test]
    fn glacier_carves_u_shaped_valley_above_ela_and_spares_below_ela() {
        // Construct a tilted alpine V-shaped valley descending along +Z:
        // Upper section (z = 4..26): floor ~ 160..230 m (well above ELA = 120 m)
        // Lower section (z = 36..58): floor ~ 20..80 m (well below ELA = 120 m)
        let w = 48_u32;
        let h = 64_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 4.0).unwrap();
        let center_x = 24.0_f32;

        for z in 0..h {
            // Slopes down from z=0 (235m) to z=63 (10m)
            let valley_floor = 235.0 - (z as f32 / (h - 1) as f32) * 225.0;
            for x in 0..w {
                let dx = (x as f32 - center_x).abs();
                // Sharp V-shaped cross section: linear rise from centerline
                let wall = dx * 5.2;
                hf.set(x, z, valley_floor + wall);
            }
        }

        let cfg = GlaciationConfig {
            iterations: 16,
            snowline_m: 125.0,
            ice_flow_rate: 0.45,
            abrasion_rate: 0.55,
            moraine_deposit: 0.25,
        };

        let out = simulate_glaciation(&hf, &cfg).unwrap();

        // 1. Ice & snow form above ELA (z=12) while remaining ice-free well below ELA (z=54)
        let upper_ice = out.ice_thickness.get(24, 12).unwrap();
        let lower_ice = out.ice_thickness.get(24, 54).unwrap();
        assert!(
            upper_ice > 2.0 && lower_ice < 0.05,
            "expected glacier above ELA and ice-free below ELA: upper={upper_ice}, lower={lower_ice}"
        );
        assert!(out.glacier_mask.get_f32(24, 12) > 0.2);
        assert!(out.snow_mask.get_f32(24, 12) > 0.5);

        // 2. Bedrock carving is strictly significant above ELA (z=14) and ~0 far below ELA (z=56)
        let upper_carve = hf.get(24, 14).unwrap() - out.bedrock.get(24, 14).unwrap();
        let lower_carve = (hf.get(24, 56).unwrap() - out.bedrock.get(24, 56).unwrap()).abs();
        assert!(
            upper_carve > 0.5,
            "glacier must carve bedrock above ELA: upper_carve={upper_carve}"
        );
        assert!(
            lower_carve < 0.05,
            "ice-free lowland below ELA must remain uncarved: lower_carve={lower_carve}"
        );

        // 3. Sharp V-valley keel transforms toward a broader U-shaped trough:
        //    Measure inner trough floor flatness vs flank widening at z = 14:
        //    In the initial V, h(25) - h(24) == 5.2 m (sharp V). After glacial widening/rounding,
        //    the inner floor drop (h(25) - h(24)) decreases while outer walls remain steep!
        let v_inner_step_before = hf.get(25, 14).unwrap() - hf.get(24, 14).unwrap();
        let u_inner_step_after =
            out.bedrock.get(25, 14).unwrap() - out.bedrock.get(24, 14).unwrap();
        assert!(
            u_inner_step_after < v_inner_step_before - 0.15,
            "glacial abrasion must round/widen V-keel into U-floor: before={v_inner_step_before}, after={u_inner_step_after}"
        );

        // Also check moraine scree mask is emitted along terminus / lateral margins
        let moraine_mask = &out.moraine_scree_mask;
        let moraine_sum: f32 = (0..h)
            .flat_map(|z| (0..w).map(move |x| moraine_mask.get_f32(x, z)))
            .sum();
        assert!(moraine_sum > 1.0);
    }

    #[test]
    fn glaciation_determinism_positivity_and_params_equivalence() {
        let mut hf = HeightField::new(32, 32, Vec2::ZERO, 4.0).unwrap();
        for z in 0..32 {
            for x in 0..32 {
                let d = Vec2::new(x as f32 - 16.0, z as f32 - 16.0).length() / 16.0;
                hf.set(x, z, (1.0 - d.min(1.0)) * 240.0);
            }
        }
        let cfg = GlaciationConfig::default();
        let params = GlaciationParams::from(&cfg);
        let a = simulate_glaciation(&hf, &cfg).unwrap();
        let b = simulate_glaciation_with_params(&hf, &params).unwrap();
        assert_eq!(a.bedrock.data, b.bedrock.data);
        assert_eq!(a.ice_thickness.data, b.ice_thickness.data);
        assert!(
            a.ice_thickness
                .data
                .iter()
                .all(|&v| v.is_finite() && v >= 0.0)
        );
        assert!(a.bedrock.data.iter().all(|&v| v.is_finite()));

        // Invalid parameter guard
        let bad = GlaciationConfig {
            ice_flow_rate: -1.0,
            ..cfg
        };
        assert!(matches!(
            simulate_glaciation(&hf, &bad),
            Err(TerrainError::InvalidParameter(_))
        ));
    }

    #[test]
    fn glaciation_wgsl_validates_with_naga() {
        let summary = validate_wgsl_naga("glaciation_sia", GLACIATION_SIA_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_glaciation_sia"]);
    }

    #[test]
    fn glaciation_edge_cases_below_ela_zero_steps_tiny_grids_and_bounds() {
        // 1. Terrain entirely below ELA produces zero ice and untouched bedrock
        let low = HeightField::from_data(24, 24, Vec2::ZERO, 3.0, vec![40.0; 576]).unwrap();
        let cfg = GlaciationConfig {
            iterations: 8,
            snowline_m: 120.0,
            ..Default::default()
        };
        let low_out = simulate_glaciation(&low, &cfg).unwrap();
        assert!(low_out.ice_thickness.data.iter().all(|&v| v == 0.0));
        assert_eq!(low_out.bedrock.data, low.data);

        // 2. Raising ELA shrinks glacier coverage and snow mask
        let mut cone = HeightField::new(32, 32, Vec2::ZERO, 4.0).unwrap();
        for z in 0..32 {
            for x in 0..32 {
                let d = Vec2::new(x as f32 - 16.0, z as f32 - 16.0).length() / 16.0;
                cone.set(x, z, (1.0 - d.min(1.0)) * 220.0);
            }
        }
        let low_ela = simulate_glaciation(
            &cone,
            &GlaciationConfig {
                snowline_m: 90.0,
                iterations: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let high_ela = simulate_glaciation(
            &cone,
            &GlaciationConfig {
                snowline_m: 170.0,
                iterations: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let low_vol: f32 = low_ela.ice_thickness.data.iter().sum();
        let high_vol: f32 = high_ela.ice_thickness.data.iter().sum();
        assert!(low_vol > high_vol);

        for mask in [
            &low_ela.snow_mask,
            &low_ela.glacier_mask,
            &low_ela.moraine_scree_mask,
        ] {
            for z in 0..mask.height {
                for x in 0..mask.width {
                    let v = mask.get_f32(x, z);
                    assert!(v.is_finite() && (0.0..=1.0).contains(&v));
                }
            }
        }

        // 3. Zero steps & 1x1 / 2x2 tiny grids execute cleanly
        let zero_out = simulate_glaciation(
            &cone,
            &GlaciationConfig {
                iterations: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(zero_out.bedrock.data, cone.data);
        assert!(zero_out.ice_thickness.data.iter().all(|&v| v == 0.0));

        for dim in [1_u32, 2] {
            let tiny = HeightField::new(dim, dim, Vec2::ZERO, 1.0).unwrap();
            let out = simulate_glaciation(&tiny, &GlaciationConfig::default()).unwrap();
            assert!(out.bedrock.data.iter().all(|v| v.is_finite()));
        }
    }
}
