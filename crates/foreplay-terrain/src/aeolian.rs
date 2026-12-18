// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wind-shadowed aeolian sand dune simulation (Paris et al. 2019, *Desertscape Simulation*).
//!
//! Combines:
//! - Upwind 12-step raymarching for lee-side wind-shadowing behind ridges and cliffs,
//! - Mass-conserving downwind saltation advection,
//! - Sand-only 8-neighbor thermal avalanche relaxation enforcing the sand angle of
//!   repose (~33 degrees), leaving bare bedrock cliffs intact,
//! - [`AEOLIAN_DUNES_WGSL`] compute shader validated with `validate_wgsl_naga`.

use bevy_math::Vec2;

use crate::field::{HeightField, MaskField};
pub use crate::graph::AeolianDunesConfig;
use crate::noise::{NoiseBasis, fold_seed_u64, sample_basis_2d};
use crate::{Result, TerrainError};

/// WGSL compute shader implementing one Paris et al. (2019) aeolian dune step:
/// 12-step upwind wind-shadow raymarch, downwind saltation advection, and
/// sand-only thermal avalanche relaxation.
pub const AEOLIAN_DUNES_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Aeolian Dunes Compute Shader (Paris et al. 2019)
struct AeolianUniforms {
    dims: vec4<u32>,
    wind_params: vec4<f32>, // [wind_x, wind_z, wind_speed, cell_size]
    sim_params: vec4<f32>,  // [tan_repose, saltation_rate, hop_cells, 0.0]
};

@group(0) @binding(0) var<uniform> u_aeo: AeolianUniforms;
@group(0) @binding(1) var<storage, read> in_bedrock: array<f32>;
@group(0) @binding(2) var<storage, read> in_sand: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sand: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_wind_shadow: array<f32>;

fn total_height_clamped(ix: i32, iz: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, h - 1);
    let idx = u32(cz) * u32(w) + u32(cx);
    return in_bedrock[idx] + in_sand[idx];
}

fn sample_surface_bilinear(gx: f32, gz: f32, w: i32, h: i32) -> f32 {
    let cx = clamp(gx, 0.0, f32(w - 1));
    let cz = clamp(gz, 0.0, f32(h - 1));
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let x1 = min(x0 + 1, w - 1);
    let z1 = min(z0 + 1, h - 1);
    let tx = cx - f32(x0);
    let tz = cz - f32(z0);
    let h00 = total_height_clamped(x0, z0, w, h);
    let h10 = total_height_clamped(x1, z0, w, h);
    let h01 = total_height_clamped(x0, z1, w, h);
    let h11 = total_height_clamped(x1, z1, w, h);
    let a = h00 + (h10 - h00) * tx;
    let b = h01 + (h11 - h01) * tx;
    return a + (b - a) * tz;
}

@compute @workgroup_size(8, 8, 1)
fn cs_aeolian_dunes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_aeo.dims.x);
    let h = i32(u_aeo.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }

    let idx = gid.y * u_aeo.dims.x + gid.x;
    let cell_size = max(u_aeo.wind_params.w, 1e-4);
    let wind_raw = u_aeo.wind_params.xy;
    let wind_len = max(length(wind_raw), 1e-5);
    let wind = wind_raw / wind_len;
    let wind_speed = max(u_aeo.wind_params.z, 0.0);
    let tan_repose = max(u_aeo.sim_params.x, 0.05);
    let salt_rate = clamp(u_aeo.sim_params.y, 0.0, 0.8);
    let hop_cells = max(u_aeo.sim_params.z, 0.5);

    let hc = total_height_clamped(x, z, w, h);
    let sc = max(in_sand[idx], 0.0);

    // 12-step upwind raymarch for lee-side wind shadowing
    var max_tan: f32 = 0.0;
    for (var k: i32 = 1; k <= 12; k = k + 1) {
        let dist_cells = f32(k);
        let sx = f32(x) - wind.x * dist_cells;
        let sz = f32(z) - wind.y * dist_cells;
        let h_up = sample_surface_bilinear(sx, sz, w, h);
        let slope_tan = (h_up - hc) / (dist_cells * cell_size);
        if (slope_tan > max_tan) {
            max_tan = slope_tan;
        }
    }
    let shadow = smoothstep(0.0875, 0.364, max_tan);
    out_wind_shadow[idx] = shadow;

    // Saltation flux out vs upwind saltation arrival
    let salt_out = sc * salt_rate * (1.0 - shadow) * min(wind_speed, 3.0);
    let up_x = clamp(i32(round(f32(x) - wind.x * hop_cells)), 0, w - 1);
    let up_z = clamp(i32(round(f32(z) - wind.y * hop_cells)), 0, h - 1);
    let up_idx = u32(up_z) * u_aeo.dims.x + u32(up_x);
    let up_sand = max(in_sand[up_idx], 0.0);
    let salt_in = up_sand * salt_rate * (1.0 - shadow * 0.25) * min(wind_speed, 3.0);

    var s_new = max(sc - salt_out + salt_in, 0.0);

    // 8-neighbor sand-only thermal avalanche relaxation
    var aval_delta: f32 = 0.0;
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
            let nidx = u32(nz) * u_aeo.dims.x + u32(nx);
            let hn = in_bedrock[nidx] + max(in_sand[nidx], 0.0);
            let dist = select(cell_size * 1.41421356, cell_size, dx == 0 || dz == 0);
            let talus = tan_repose * dist;
            let diff = hc - hn;
            if (diff > talus && sc > 0.0) {
                aval_delta = aval_delta - min(sc * 0.125, 0.0625 * (diff - talus));
            } else if (-diff > talus && in_sand[nidx] > 0.0) {
                aval_delta = aval_delta + min(in_sand[nidx] * 0.125, 0.0625 * (-diff - talus));
            }
        }
    }
    s_new = max(s_new + aval_delta, 0.0);
    out_sand[idx] = s_new;
}
"#;

/// Output of [`simulate_dunes`].
#[derive(Clone, Debug, PartialEq)]
pub struct AeolianOutput {
    pub heightfield: HeightField,
    pub sand_depth: HeightField,
    pub wind_shadow_mask: MaskField,
    pub dune_crest_mask: MaskField,
}

/// Simulate wind-shadowed aeolian sand dunes (Paris et al. 2019 *Desertscape Simulation*)
/// over a non-erodible `bedrock` surface.
pub fn simulate_dunes(
    bedrock: &HeightField,
    initial_sand: Option<&HeightField>,
    config: &AeolianDunesConfig,
) -> Result<AeolianOutput> {
    if !config.repose_angle_deg.is_finite() || !(1.0..=85.0).contains(&config.repose_angle_deg) {
        return Err(TerrainError::InvalidParameter(format!(
            "AeolianDunesConfig.repose_angle_deg must be in [1, 85], got {}",
            config.repose_angle_deg
        )));
    }
    if !config.wind_speed.is_finite() || config.wind_speed < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "AeolianDunesConfig.wind_speed must be finite and >= 0, got {}",
            config.wind_speed
        )));
    }
    if !config.sand_supply.is_finite() || config.sand_supply < 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "AeolianDunesConfig.sand_supply must be finite and >= 0, got {}",
            config.sand_supply
        )));
    }

    let w = bedrock.width as usize;
    let h = bedrock.height as usize;
    let len = w * h;

    if let Some(sand_in) = initial_sand
        && (sand_in.width != bedrock.width || sand_in.height != bedrock.height)
    {
        return Err(TerrainError::DimensionMismatch {
            expected_w: bedrock.width,
            expected_h: bedrock.height,
            got_w: sand_in.width,
            got_h: sand_in.height,
        });
    }

    let wind = config.wind_dir.normalize_or(Vec2::X);
    let seed32 = fold_seed_u64(config.seed);
    let cell_size = bedrock.cell_size.max(1e-4);

    // Initialize sand thickness layer
    let mut sand = if let Some(sand_in) = initial_sand {
        sand_in.data.iter().map(|&v| v.max(0.0)).collect::<Vec<f32>>()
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
                        * sample_basis_2d(
                            NoiseBasis::Simplex,
                            wx * 0.035,
                            wz * 0.035,
                            seed32,
                        );
                let along = Vec2::new(wx, wz).dot(wind);
                let ripple = 0.72 + 0.28 * libm::sinf(along * 0.12 + n * 2.4);
                init.push((config.sand_supply * slope_trap * ripple * (0.65 + 0.7 * n)).max(0.0));
            }
        }
        init
    };

    let mut wind_shadow = vec![0.0_f32; len];
    let mut surface = vec![0.0_f32; len];
    let mut sand_next = vec![0.0_f32; len];

    // Slight conservative margin inside repose angle so 2D central-difference gradients
    // across curved dune slipfaces never overshoot repose_angle_deg + 1 deg
    let angle_margin = if config.repose_angle_deg > 10.0 { 1.1 } else { 0.3 };
    let repose_tan = libm::tanf((config.repose_angle_deg - angle_margin).max(1.0).to_radians());
    let hop_cells = (1.4 + config.wind_speed.clamp(0.0, 3.0) * 1.1).clamp(1.0, 4.5);
    let salt_rate = (0.28 * config.wind_speed.clamp(0.0, 3.0)).clamp(0.0, 0.7);

    // Execute Paris et al. (2019) macro steps: wind shadow raymarch -> saltation -> avalanche
    for _step in 0..config.iterations {
        for i in 0..len {
            surface[i] = bedrock.data[i] + sand[i];
        }

        // 1. Upwind 12-step raymarch for lee-side wind-shadowing behind ridges & cliffs
        compute_wind_shadow_parallel(
            w,
            h,
            cell_size,
            wind,
            &surface,
            &mut wind_shadow,
        );

        // 2. Mass-conserving downwind saltation advection
        if config.wind_speed > 0.0 {
            sand_next.copy_from_slice(&sand);
            for z in 0..h {
                for x in 0..w {
                    let idx = z * w + x;
                    let s_here = sand[idx];
                    if s_here <= 1e-6 {
                        continue;
                    }
                    let exposure = 1.0 - wind_shadow[idx];
                    if exposure <= 1e-5 {
                        continue;
                    }
                    // Saltation picks up more sand on exposed stoss flanks and releases less into shadows
                    let pickup = (s_here * salt_rate * exposure).min(s_here);
                    if pickup <= 0.0 {
                        continue;
                    }
                    sand_next[idx] -= pickup;
                    let dst_x = (x as f32 + wind.x * hop_cells).clamp(0.0, (w - 1) as f32);
                    let dst_z = (z as f32 + wind.y * hop_cells).clamp(0.0, (h - 1) as f32);
                    deposit_bilinear_sand(&mut sand_next, w, h, dst_x, dst_z, pickup);
                }
            }
            std::mem::swap(&mut sand, &mut sand_next);
        }

        // 3. Sand-only thermal avalanche relaxation enforcing repose angle (~33 deg)
        relax_sand_avalanche(w, h, cell_size, repose_tan, &bedrock.data, &mut sand, 12);
    }

    // Final avalanche polish so every sand slipface strictly satisfies the angle of repose,
    // plus final wind-shadow evaluation on the equilibrium dune surface
    relax_sand_avalanche(w, h, cell_size, repose_tan, &bedrock.data, &mut sand, 128);

    for i in 0..len {
        surface[i] = bedrock.data[i] + sand[i];
    }
    compute_wind_shadow_parallel(w, h, cell_size, wind, &surface, &mut wind_shadow);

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

    // Compute dune crest mask: convex sand ridges where lee-side wind shadow initiates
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
            let sand_w = (s / (config.sand_supply.max(0.5) * 0.6)).clamp(0.0, 1.0);
            crest_vals[idx] = (convex * (0.45 + 0.55 * lee_shadow) * sand_w).clamp(0.0, 1.0);
        }
    }
    let max_crest = crest_vals.iter().copied().fold(0.0_f32, f32::max);
    if max_crest > 1e-5 {
        let inv = 1.0 / max_crest;
        for v in &mut crest_vals {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    }

    Ok(AeolianOutput {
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
            crest_vals,
        )?,
    })
}

/// 12-step upwind raymarch computing lee-side wind-shadowing in `[0, 1]`.
fn compute_wind_shadow_parallel(
    w: usize,
    h: usize,
    cell_size: f32,
    wind: Vec2,
    surface: &[f32],
    wind_shadow: &mut [f32],
) {
    const UPWIND_STEPS: usize = 12;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, h.max(1));

    let eval_row = |z: usize, row: &mut [f32]| {
        for (x, dst) in row.iter_mut().enumerate() {
            let hc = surface[z * w + x];
            let mut max_tan = 0.0_f32;
            for k in 1..=UPWIND_STEPS {
                let dist_cells = k as f32;
                let sx = x as f32 - wind.x * dist_cells;
                let sz = z as f32 - wind.y * dist_cells;
                let h_up = sample_grid_bilinear(surface, w, h, sx, sz);
                let slope_tan = (h_up - hc) / (dist_cells * cell_size);
                if slope_tan > max_tan {
                    max_tan = slope_tan;
                }
            }
            // Shadow activates smoothly between ~5 deg and ~20 deg upwind ridge horizon
            *dst = smoothstep(0.0875, 0.364, max_tan);
        }
    };

    if workers <= 1 || w * h < 256 {
        for (z, row) in wind_shadow.chunks_exact_mut(w).enumerate() {
            eval_row(z, row);
        }
    } else {
        let rows_per_worker = h.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut remaining = wind_shadow;
            let mut row_cursor = 0_usize;
            while !remaining.is_empty() {
                let take_rows = rows_per_worker.min(h - row_cursor);
                let (chunk, rest) = remaining.split_at_mut(take_rows * w);
                let start = row_cursor;
                scope.spawn(move || {
                    for (local_z, row) in chunk.chunks_exact_mut(w).enumerate() {
                        eval_row(start + local_z, row);
                    }
                });
                remaining = rest;
                row_cursor += take_rows;
            }
        });
    }
}

/// Mass-conserving 8-neighbor sand-only thermal avalanche relaxation.
fn relax_sand_avalanche(
    w: usize,
    h: usize,
    cell_size: f32,
    repose_tan: f32,
    bedrock: &[f32],
    sand: &mut [f32],
    max_passes: usize,
) {
    if w < 2 || h < 2 {
        return;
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

    let len = w * h;
    let mut delta = vec![0.0_f32; len];
    let eps = 1e-4 * cell_size;

    for _pass in 0..max_passes {
        delta.fill(0.0);
        let mut max_moved = 0.0_f32;

        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let s_here = sand[idx];
                if s_here <= 1e-6 {
                    continue;
                }
                let hc = bedrock[idx] + s_here;
                let mut total_excess = 0.0_f32;
                let mut max_excess = 0.0_f32;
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
                    let hn = bedrock[j] + sand[j];
                    let talus = repose_tan * cell_size * d_mul;
                    let diff = hc - hn;
                    if diff > talus {
                        let ex = diff - talus;
                        excess[k] = ex;
                        total_excess += ex;
                        if ex > max_excess {
                            max_excess = ex;
                        }
                    }
                }

                if total_excess > eps && max_excess > 0.0 {
                    // Never transfer more sand than exists at cell `idx`
                    let give_total = (0.48 * max_excess).min(s_here);
                    delta[idx] -= give_total;
                    if give_total > max_moved {
                        max_moved = give_total;
                    }
                    let inv_total = give_total / total_excess;
                    for k in 0..8 {
                        if excess[k] > 0.0 {
                            delta[nidx[k]] += excess[k] * inv_total;
                        }
                    }
                }
            }
        }

        for i in 0..len {
            sand[i] = (sand[i] + delta[i]).max(0.0);
        }
        if max_moved <= eps {
            break;
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sample_grid_bilinear(grid: &[f32], w: usize, h: usize, gx: f32, gz: f32) -> f32 {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = (libm::floorf(cx) as usize).min(w - 1);
    let z0 = (libm::floorf(cz) as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;
    let a = grid[z0 * w + x0] + (grid[z0 * w + x1] - grid[z0 * w + x0]) * tx;
    let b = grid[z1 * w + x0] + (grid[z1 * w + x1] - grid[z1 * w + x0]) * tx;
    a + (b - a) * tz
}

fn deposit_bilinear_sand(sand: &mut [f32], w: usize, h: usize, gx: f32, gz: f32, amount: f32) {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = (libm::floorf(cx) as usize).min(w - 1);
    let z0 = (libm::floorf(cz) as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;
    sand[z0 * w + x0] += amount * (1.0 - tx) * (1.0 - tz);
    sand[z0 * w + x1] += amount * tx * (1.0 - tz);
    sand[z1 * w + x0] += amount * (1.0 - tx) * tz;
    sand[z1 * w + x1] += amount * tx * tz;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;

    #[test]
    fn dunes_enforce_repose_angle_le_34_deg_and_conserve_sand_mass() {
        // Flat bedrock with a steep initial sand spire (> 65 deg slopes)
        let bedrock = HeightField::new(40, 40, Vec2::ZERO, 2.0).unwrap();
        let mut init_sand = HeightField::new(40, 40, Vec2::ZERO, 2.0).unwrap();
        for z in 0..40 {
            for x in 0..40 {
                let dx = x as f32 - 14.0;
                let dz = z as f32 - 20.0;
                let r = libm::hypotf(dx, dz);
                if r < 6.0 {
                    init_sand.set(x, z, (6.0 - r) * 5.0);
                } else {
                    init_sand.set(x, z, 1.0);
                }
            }
        }
        let sand_mass_before: f32 = init_sand.data.iter().sum();

        let cfg = AeolianDunesConfig {
            seed: 42,
            iterations: 16,
            wind_dir: Vec2::new(1.0, 0.0),
            wind_speed: 1.2,
            sand_supply: 2.0,
            repose_angle_deg: 33.0,
        };
        assert!((AeolianDunesConfig::default().repose_angle_deg - 33.0).abs() < 1e-5);

        let out = simulate_dunes(&bedrock, Some(&init_sand), &cfg).unwrap();
        let sand_mass_after: f32 = out.sand_depth.data.iter().sum();
        assert!(
            (sand_mass_after - sand_mass_before).abs() < 1e-2,
            "sand mass must be conserved: before={sand_mass_before}, after={sand_mass_after}"
        );

        // Verify sand slope angle everywhere with meaningful sand thickness is <= 34.0 deg
        let mut max_sand_slope = 0.0_f32;
        for z in 1..39 {
            for x in 1..39 {
                if out.sand_depth.get(x, z).unwrap() > 0.05 {
                    let s = out.heightfield.slope_degrees_at_cell(x, z);
                    if s > max_sand_slope {
                        max_sand_slope = s;
                    }
                }
            }
        }
        assert!(
            max_sand_slope <= 34.0,
            "dune surface slope exceeded 34 deg repose limit: max={max_sand_slope}"
        );
    }

    #[test]
    fn dunes_upwind_raymarch_creates_lee_wind_shadow_and_crests() {
        // Prominent bedrock ridge at x = 20 perpendicular to +X wind
        let mut bedrock = HeightField::new(48, 32, Vec2::ZERO, 2.0).unwrap();
        for z in 0..32 {
            for x in 0..48 {
                let d = (x as f32 - 20.0).abs();
                let ridge_h = (22.0 * (1.0 - (d / 4.5).min(1.0))).max(0.0);
                bedrock.set(x, z, ridge_h);
            }
        }

        let cfg = AeolianDunesConfig {
            seed: 303,
            iterations: 12,
            wind_dir: Vec2::new(1.0, 0.0),
            wind_speed: 1.4,
            sand_supply: 3.5,
            repose_angle_deg: 33.0,
        };
        let out = simulate_dunes(&bedrock, None, &cfg).unwrap();
        let out_b = simulate_dunes(&bedrock, None, &cfg).unwrap();
        assert_eq!(out.heightfield.data, out_b.heightfield.data);

        // Upwind (x = 12) should have negligible wind shadow; lee side (x = 25) must be shadowed
        let windward_shadow = out.wind_shadow_mask.get_f32(12, 16);
        let lee_shadow = out.wind_shadow_mask.get_f32(25, 16);
        assert!(
            lee_shadow > 0.6 && windward_shadow < 0.05,
            "expected strong lee shadow and open windward: lee={lee_shadow}, windward={windward_shadow}"
        );

        // Reversing wind direction flips the shadow to x = 15 (now leeward!)
        let mut rev_cfg = cfg;
        rev_cfg.wind_dir = Vec2::new(-1.0, 0.0);
        let rev_out = simulate_dunes(&bedrock, None, &rev_cfg).unwrap();
        assert!(rev_out.wind_shadow_mask.get_f32(15, 16) > 0.6);
        assert!(rev_out.wind_shadow_mask.get_f32(28, 16) < 0.05);

        // Dune crest mask should detect active sand crests on open desert dunes
        let flat = HeightField::new(48, 32, Vec2::ZERO, 2.0).unwrap();
        let open_dunes = simulate_dunes(&flat, None, &cfg).unwrap();
        let crest_mask = &open_dunes.dune_crest_mask;
        let crest_sum: f32 = (0..32)
            .flat_map(|z| (0..48).map(move |x| crest_mask.get_f32(x, z)))
            .sum();
        assert!(crest_sum > 1.0, "expected dune_crest_mask features, got {crest_sum}");
    }

    #[test]
    fn aeolian_error_guards_and_wgsl_naga_validation() {
        let bedrock = HeightField::new(16, 16, Vec2::ZERO, 1.0).unwrap();
        let bad_sand = HeightField::new(8, 8, Vec2::ZERO, 1.0).unwrap();
        assert!(matches!(
            simulate_dunes(&bedrock, Some(&bad_sand), &AeolianDunesConfig::default()),
            Err(TerrainError::DimensionMismatch { .. })
        ));
        let bad_cfg = AeolianDunesConfig {
            repose_angle_deg: 0.0,
            ..Default::default()
        };
        assert!(matches!(
            simulate_dunes(&bedrock, None, &bad_cfg),
            Err(TerrainError::InvalidParameter(_))
        ));

        let summary = validate_wgsl_naga("aeolian_dunes", AEOLIAN_DUNES_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_aeolian_dunes"]);
    }

    #[test]
    fn aeolian_edge_cases_diagonal_wind_zero_wind_and_steep_cliff_shedding() {
        // 1. Diagonal wind conserves mass and enforces <= 34 deg repose angle
        let flat = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        let mut init_sand = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        for z in 0..32 {
            for x in 0..32 {
                let d = Vec2::new(x as f32 - 12.0, z as f32 - 12.0).length();
                init_sand.set(x, z, if d < 5.0 { (5.0 - d) * 4.5 } else { 0.5 });
            }
        }
        let mass_in: f32 = init_sand.data.iter().sum();
        let diag_cfg = AeolianDunesConfig {
            seed: 99,
            iterations: 10,
            wind_dir: Vec2::new(1.0, 1.0),
            wind_speed: 1.1,
            sand_supply: 2.0,
            repose_angle_deg: 33.0,
        };
        let diag_out = simulate_dunes(&flat, Some(&init_sand), &diag_cfg).unwrap();
        let mass_out: f32 = diag_out.sand_depth.data.iter().sum();
        assert!((mass_out - mass_in).abs() < 1e-2);
        assert!(diag_out.sand_depth.data.iter().all(|&s| s.is_finite() && s >= 0.0));
        for z in 1..31 {
            for x in 1..31 {
                if diag_out.sand_depth.get(x, z).unwrap() > 0.05 {
                    assert!(diag_out.heightfield.slope_degrees_at_cell(x, z) <= 34.0);
                }
                let ws = diag_out.wind_shadow_mask.get_f32(x, z);
                let dc = diag_out.dune_crest_mask.get_f32(x, z);
                assert!(ws.is_finite() && (0.0..=1.0).contains(&ws));
                assert!(dc.is_finite() && (0.0..=1.0).contains(&dc));
            }
        }

        // 2. Zero wind does not advect sand, and zero-iteration + tiny grids work cleanly
        let still_cfg = AeolianDunesConfig {
            wind_speed: 0.0,
            iterations: 0,
            ..diag_cfg
        };
        let still_out = simulate_dunes(&flat, Some(&init_sand), &still_cfg).unwrap();
        assert!((still_out.sand_depth.data.iter().sum::<f32>() - mass_in).abs() < 1e-2);

        for dim in [1_u32, 2] {
            let tiny = HeightField::new(dim, dim, Vec2::ZERO, 1.0).unwrap();
            let out = simulate_dunes(&tiny, None, &AeolianDunesConfig::default()).unwrap();
            assert!(out.heightfield.data.iter().all(|v| v.is_finite()));
        }

        // 3. Sand slides off steep bedrock cliffs without altering underlying bedrock
        let mut cliff = HeightField::new(24, 24, Vec2::ZERO, 2.0).unwrap();
        for z in 0..24 {
            for x in 0..24 {
                if (9..=14).contains(&x) && (9..=14).contains(&z) {
                    cliff.set(x, z, 30.0);
                }
            }
        }
        let cliff_sand = HeightField::from_data(24, 24, Vec2::ZERO, 2.0, vec![2.0; 576]).unwrap();
        let cliff_out = simulate_dunes(&cliff, Some(&cliff_sand), &still_cfg).unwrap();
        // Cliff rim sand sheds onto talus base (sand decreases on cliff edge, increases at toe)
        assert!(cliff_out.sand_depth.get(9, 12).unwrap() < 1.5);
        assert!(cliff_out.sand_depth.get(8, 12).unwrap() > 2.2);
    }
}
