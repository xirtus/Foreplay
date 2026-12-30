// SPDX-License-Identifier: MPL-2.0
//! GPU/CPU seasonal flora particle advection: autumn leaves, spring pollen, and wildfire embers.
//!
//! [`step_particles_cpu`] mirrors `src/shaders/particles.wgsl` (`cs_step_flora_particles`)
//! verbatim so headless verification and GPU compute stay bit-behavior aligned.

use crate::rng::Rng;
use bytemuck::{Pod, Zeroable};
use std::f32::consts::TAU;

/// Particle kind tag for falling leaves (`vel_kind.w == 0.0`).
pub const PARTICLE_KIND_LEAF: u32 = 0;
/// Particle kind tag for drifting spring pollen (`vel_kind.w == 1.0`).
pub const PARTICLE_KIND_POLLEN: u32 = 1;
/// Particle kind tag for rising wildfire embers (`vel_kind.w == 2.0`).
pub const PARTICLE_KIND_EMBER: u32 = 2;

/// `48`-byte POD GPU flora particle (`#[repr(C, align(16))]`).
///
/// Layout matches `FloraParticle48` in `src/shaders/particles.wgsl`:
/// - `pos_age`: world position (`xyz`, metres) and age (`w`, seconds).
/// - `vel_kind`: velocity (`xyz`, m/s) and integer-valued kind (`w`: `0.0` leaf, `1.0` pollen, `2.0` ember).
/// - `rot_color`: spin angle (`x`, radians) and linear RGB tint (`yzw`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct FloraParticle48 {
    /// World position (`xyz`) and elapsed age in seconds (`w`).
    pub pos_age: [f32; 4],
    /// Linear velocity (`xyz`, m/s) and particle kind (`w`: `0.0`, `1.0`, or `2.0`).
    pub vel_kind: [f32; 4],
    /// Spin angle in radians (`x`) and linear RGB color (`yzw`).
    pub rot_color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FloraParticle48>() == 48);
const _: () = assert!(std::mem::align_of::<FloraParticle48>() == 16);

/// `64`-byte POD uniform parameters for flora particle simulation (`#[repr(C, align(16))]`).
///
/// Layout matches `FloraParticleParams` in `src/shaders/particles.wgsl`:
/// - `grid_origin_cell`: wind-wake origin XZ (`xy`), cell spacing in metres (`z`), grid dimension `N` as `f32` (`w`).
/// - `wind_dt_time`: ambient wind XZ (`xy`, m/s), frame `dt` (`z`, s), simulation time (`w`, s).
/// - `season_burn`: `season_phase` (`x`), `wind_mps` (`y`), `burn_severity` (`z`), `ground_y` (`w`).
/// - `counts`: `[particle_count, seed, pad0, pad1]`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct FloraParticleParams {
    /// Wind-wake origin XZ (`xy`), cell size in metres (`z`), and grid dimension `N` as `f32` (`w`).
    pub grid_origin_cell: [f32; 4],
    /// Ambient wind XZ (`xy`, m/s), delta time (`z`, s), and simulation clock (`w`, s).
    pub wind_dt_time: [f32; 4],
    /// Season phase (`x`), wind speed in m/s (`y`), burn severity (`z`), and ground Y (`w`).
    pub season_burn: [f32; 4],
    /// `[particle_count, seed, pad0, pad1]`.
    pub counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<FloraParticleParams>() == 64);
const _: () = assert!(std::mem::align_of::<FloraParticleParams>() == 16);

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Compute seasonal emission rates `(leaf_rate, pollen_rate, ember_rate)` in `[0.0, 1.0+]`.
///
/// - `pollen_rate` peaks sharply in spring (`season_phase` ~ `0.06..0.18`).
/// - `leaf_rate` peaks in autumn (`season_phase` ~ `0.48..0.72`), amplified by wind gusts (`1.0 + wind_mps * 0.12`).
/// - `ember_rate` is `0.0` at or below `burn_severity = 0.05` and rises above it.
#[must_use]
pub fn seasonal_emission_rates(
    season_phase: f32,
    wind_mps: f32,
    burn_severity: f32,
) -> (f32, f32, f32) {
    let ph = season_phase.rem_euclid(1.0);
    let w = wind_mps.max(0.0);
    let burn = burn_severity.clamp(0.0, 1.0);
    let wind_gust = 1.0 + w * 0.12;

    // Autumn leaf abscission peaks across ~0.48..0.72 and scales with wind gusts.
    let leaf_envelope = smoothstep(0.38, 0.50, ph) * (1.0 - smoothstep(0.70, 0.84, ph));
    let leafy_bg = 0.04 * smoothstep(0.05, 0.15, ph) * (1.0 - smoothstep(0.74, 0.86, ph));
    let leaf_rate = (leaf_envelope * 0.96 + leafy_bg) * wind_gust;

    // Spring pollen burst peaks sharply around season_phase ~ 0.12 (0.06..0.18).
    let pollen_dist = (ph - 0.12) / 0.055;
    let pollen_envelope = (-0.5 * pollen_dist * pollen_dist).exp();
    let pollen_rate = pollen_envelope * (1.0 + w * 0.08);

    // Fire embers emit only when burn severity exceeds 0.05.
    let ember_rate = if burn > 0.05 {
        ((burn - 0.05) / 0.95) * (1.0 + w * 0.10)
    } else {
        0.0
    };

    (leaf_rate, pollen_rate, ember_rate)
}

#[inline]
fn sample_wind_wake(
    pos: [f32; 3],
    wind_wake: &[[f32; 4]],
    params: &FloraParticleParams,
) -> [f32; 3] {
    let ambient = [params.wind_dt_time[0], 0.0, params.wind_dt_time[1]];
    let origin_x = params.grid_origin_cell[0];
    let origin_z = params.grid_origin_cell[1];
    let cell_m = params.grid_origin_cell[2];
    let n_f = params.grid_origin_cell[3];
    if !(n_f >= 2.0 && n_f <= 4096.0 && cell_m > 1e-5) {
        return ambient;
    }
    let n = n_f as u32;
    let total = (n * n) as usize;
    if wind_wake.len() < total {
        return ambient;
    }
    let gx = (pos[0] - origin_x) / cell_m - 0.5;
    let gz = (pos[2] - origin_z) / cell_m - 0.5;
    let max_coord = n_f - 1.0;
    if !(gx >= 0.0 && gz >= 0.0 && gx <= max_coord && gz <= max_coord) {
        return ambient;
    }
    let x0 = (gx.floor() as u32).min(n - 2);
    let z0 = (gz.floor() as u32).min(n - 2);
    let fx = (gx - x0 as f32).clamp(0.0, 1.0);
    let fz = (gz - z0 as f32).clamp(0.0, 1.0);
    let i00 = (z0 * n + x0) as usize;
    let i10 = i00 + 1;
    let i01 = i00 + n as usize;
    let i11 = i01 + 1;
    let c00 = wind_wake[i00];
    let c10 = wind_wake[i10];
    let c01 = wind_wake[i01];
    let c11 = wind_wake[i11];
    // Matches `wind_lbm.rs` / `wind_lbm.wgsl` packing: [ux, uz, speed, drag].
    [
        lerp(lerp(c00[0], c10[0], fx), lerp(c01[0], c11[0], fx), fz),
        0.0,
        lerp(lerp(c00[1], c10[1], fx), lerp(c01[1], c11[1], fx), fz),
    ]
}

/// Deterministically advance flora particles on the CPU, matching `shaders/particles.wgsl` verbatim.
///
/// Steps at most `params.counts[0]` particles using bilinear wind-wake sampling with ambient
/// fallback, helical leaf flutter, buoyant pollen drift, rising ember buoyancy, and ground
/// clamping at `params.season_burn[3]`. Returns the number of newly settled leaves on this step.
pub fn step_particles_cpu(
    particles: &mut [FloraParticle48],
    wind_wake: &[[f32; 4]],
    params: &FloraParticleParams,
) -> u32 {
    let dt = params.wind_dt_time[2].clamp(0.0, 1.0);
    if !(dt > 0.0) {
        return 0;
    }
    let time = params.wind_dt_time[3];
    let burn = params.season_burn[2].clamp(0.0, 1.0);
    let ground_y = params.season_burn[3];
    let count = (params.counts[0] as usize).min(particles.len());
    let seed_term = (params.counts[1] & 0x0FFF) as f32 * 0.017_32;

    let mut settled = 0u32;

    for (idx, p) in particles.iter_mut().enumerate().take(count) {
        let mut pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let mut age = p.pos_age[3];
        let mut vel = [p.vel_kind[0], p.vel_kind[1], p.vel_kind[2]];
        let kind = p.vel_kind[3];
        let mut spin = p.rot_color[0];
        let phase = (idx as f32) * 1.618_034 + seed_term;

        if kind < 0.5 {
            // Leaf: already settled leaves stay resting on the ground without double-counting.
            if pos[1] <= ground_y + 1e-4 && vel[1] <= 0.0 {
                pos[1] = ground_y;
                vel = [0.0, 0.0, 0.0];
                age += dt;
            } else {
                let wind = sample_wind_wake(pos, wind_wake, params);
                let flutter_phase = (time + age) * 3.1 + phase;
                let accel = [
                    flutter_phase.sin() * 1.15,
                    -1.65 + (flutter_phase * 2.0).sin() * 0.35,
                    flutter_phase.cos() * 1.15,
                ];
                let drag = 1.8_f32;
                let drag_k = (-drag * dt).exp();
                let inv_drag = (1.0 - drag_k) / drag;
                vel[0] = (vel[0] - wind[0]) * drag_k + wind[0] + accel[0] * inv_drag;
                vel[1] = (vel[1] - wind[1]) * drag_k + wind[1] + accel[1] * inv_drag;
                vel[2] = (vel[2] - wind[2]) * drag_k + wind[2] + accel[2] * inv_drag;
                spin += (2.4 + 1.8 * flutter_phase.cos()) * dt;
                pos[0] += vel[0] * dt;
                pos[1] += vel[1] * dt;
                pos[2] += vel[2] * dt;
                if pos[1] <= ground_y {
                    pos[1] = ground_y;
                    vel = [0.0, 0.0, 0.0];
                    settled = settled.saturating_add(1);
                }
                age += dt;
            }
        } else if kind < 1.5 {
            // Pollen: buoyant low-settling drift strongly coupled to wind.
            let wind = sample_wind_wake(pos, wind_wake, params);
            let drift_phase = (time + age) * 1.7 + phase;
            let accel = [
                drift_phase.sin() * 0.45,
                -0.14 + (drift_phase * 1.37).sin() * 0.28,
                (drift_phase * 0.91).cos() * 0.45,
            ];
            let drag = 3.2_f32;
            let drag_k = (-drag * dt).exp();
            let inv_drag = (1.0 - drag_k) / drag;
            vel[0] = (vel[0] - wind[0]) * drag_k + wind[0] + accel[0] * inv_drag;
            vel[1] = (vel[1] - wind[1]) * drag_k + wind[1] + accel[1] * inv_drag;
            vel[2] = (vel[2] - wind[2]) * drag_k + wind[2] + accel[2] * inv_drag;
            spin += 0.9 * dt;
            pos[0] += vel[0] * dt;
            pos[1] += vel[1] * dt;
            pos[2] += vel[2] * dt;
            if pos[1] < ground_y {
                pos[1] = ground_y;
                if vel[1] < 0.0 {
                    vel[1] = 0.0;
                }
            }
            age += dt;
        } else {
            // Ember: rising buoyancy scaled by burn severity with turbulent swirl.
            let wind = sample_wind_wake(pos, wind_wake, params);
            let swirl_phase = (time + age) * 4.8 + phase;
            let buoyancy = 2.2 + 2.8 * burn;
            let accel = [
                swirl_phase.sin() * 1.9,
                buoyancy - 0.65,
                (swirl_phase * 1.13).cos() * 1.9,
            ];
            let drag = 2.1_f32;
            let drag_k = (-drag * dt).exp();
            let inv_drag = (1.0 - drag_k) / drag;
            vel[0] = (vel[0] - wind[0]) * drag_k + wind[0] + accel[0] * inv_drag;
            vel[1] = (vel[1] - wind[1]) * drag_k + wind[1] + accel[1] * inv_drag;
            vel[2] = (vel[2] - wind[2]) * drag_k + wind[2] + accel[2] * inv_drag;
            spin += 6.5 * dt;
            pos[0] += vel[0] * dt;
            pos[1] += vel[1] * dt;
            pos[2] += vel[2] * dt;
            if pos[1] < ground_y {
                pos[1] = ground_y;
                vel[1] = vel[1].abs() * 0.25;
            }
            age += dt;
        }

        p.pos_age = [pos[0], pos[1], pos[2], age];
        p.vel_kind = [vel[0], vel[1], vel[2], kind];
        p.rot_color[0] = spin;
    }

    settled
}

/// Spawn an initial deterministic population of seasonal flora particles using SplitMix64.
#[must_use]
pub fn spawn_initial_particles(
    count: usize,
    center_xz: [f32; 2],
    spread_m: f32,
    height_m: f32,
    seed: u64,
    season_phase: f32,
) -> Vec<FloraParticle48> {
    let mut rng = Rng::new(seed ^ 0xF104_A9A1);
    let ph = season_phase.rem_euclid(1.0);
    let (leaf_rate, pollen_rate, _) = seasonal_emission_rates(ph, 1.5, 0.0);
    let total = leaf_rate + pollen_rate;
    let pollen_share = if total > 1e-5 {
        (pollen_rate / total).clamp(0.0, 0.92)
    } else {
        0.15
    };
    let is_autumn = (0.42..=0.76).contains(&ph);
    let spread = spread_m.max(0.0);
    let height = height_m.max(0.0);

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let is_pollen = rng.f() < pollen_share;
        let kind = if is_pollen {
            PARTICLE_KIND_POLLEN as f32
        } else {
            PARTICLE_KIND_LEAF as f32
        };

        let x = center_xz[0] + rng.range(-spread, spread);
        let z = center_xz[1] + rng.range(-spread, spread);
        let y = height * (0.1 + 0.9 * rng.f());
        let age = rng.range(0.0, 2.0);

        let vx = rng.range(-0.3, 0.3);
        let vy = if is_pollen {
            rng.range(-0.2, 0.1)
        } else {
            rng.range(-0.75, -0.25)
        };
        let vz = rng.range(-0.3, 0.3);
        let spin = rng.range(0.0, TAU);

        let rgb = if is_pollen {
            let t = rng.f();
            [lerp(0.88, 0.96, t), lerp(0.80, 0.90, t), lerp(0.36, 0.54, t)]
        } else if is_autumn {
            let t = rng.f();
            if t < 0.5 {
                let u = t * 2.0;
                [lerp(0.55, 0.78, u), lerp(0.14, 0.36, u), lerp(0.03, 0.05, u)]
            } else {
                let u = (t - 0.5) * 2.0;
                [lerp(0.78, 0.85, u), lerp(0.36, 0.62, u), lerp(0.05, 0.09, u)]
            }
        } else {
            let t = rng.f();
            [lerp(0.16, 0.30, t), lerp(0.38, 0.46, t), lerp(0.08, 0.11, t)]
        };

        out.push(FloraParticle48 {
            pos_age: [x, y, z, age],
            vel_kind: [vx, vy, vz, kind],
            rot_color: [spin, rgb[0], rgb[1], rgb[2]],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_match_48b_and_64b() {
        assert_eq!(std::mem::size_of::<FloraParticle48>(), 48);
        assert_eq!(std::mem::align_of::<FloraParticle48>(), 16);
        assert_eq!(std::mem::size_of::<FloraParticleParams>(), 64);
        assert_eq!(std::mem::align_of::<FloraParticleParams>(), 16);

        let p = FloraParticle48::default();
        assert_eq!(bytemuck::bytes_of(&p).len(), 48);
        let u = FloraParticleParams::default();
        assert_eq!(bytemuck::bytes_of(&u).len(), 64);
    }

    #[test]
    fn seasonal_emission_peaks_spring_pollen_autumn_leaves_and_fire_embers() {
        let (spring_leaf, spring_pollen, spring_ember) = seasonal_emission_rates(0.12, 2.0, 0.0);
        let (summer_leaf, summer_pollen, summer_ember) = seasonal_emission_rates(0.30, 2.0, 0.0);
        let (autumn_leaf, autumn_pollen, autumn_ember) = seasonal_emission_rates(0.60, 2.0, 0.0);
        let (autumn_gust_leaf, _, _) = seasonal_emission_rates(0.60, 10.0, 0.0);
        let (winter_leaf, winter_pollen, winter_ember) = seasonal_emission_rates(0.90, 2.0, 0.0);

        // Pollen peaks sharply in spring (~0.06..0.18).
        assert!(spring_pollen > 0.9);
        assert!(spring_pollen > summer_pollen * 5.0);
        assert!(spring_pollen > autumn_pollen * 5.0);
        assert!(spring_pollen > winter_pollen * 5.0);
        assert!(spring_pollen > spring_leaf * 5.0);

        // Leaf abscission peaks in autumn (~0.48..0.72) and amplifies with wind gusts.
        assert!(autumn_leaf > 0.9);
        assert!(autumn_leaf > spring_leaf * 5.0);
        assert!(autumn_leaf > summer_leaf * 5.0);
        assert!(autumn_leaf > winter_leaf * 5.0);
        assert!(autumn_gust_leaf > autumn_leaf);

        // Embers stay silent below/at 0.05 burn severity and emit above 0.05.
        assert_eq!(spring_ember, 0.0);
        assert_eq!(summer_ember, 0.0);
        assert_eq!(autumn_ember, 0.0);
        assert_eq!(winter_ember, 0.0);
        let (_, _, low_burn_ember) = seasonal_emission_rates(0.60, 2.0, 0.04);
        assert_eq!(low_burn_ember, 0.0);
        let (_, _, active_ember) = seasonal_emission_rates(0.60, 4.0, 0.80);
        assert!(active_ember > 0.5);

        // Phase wraps cleanly modulo 1.0 (within f32 precision).
        let (wl, wp, we) = seasonal_emission_rates(1.12, 2.0, 0.0);
        assert!((wl - spring_leaf).abs() < 1e-5);
        assert!((wp - spring_pollen).abs() < 1e-5);
        assert!((we - spring_ember).abs() < 1e-5);
    }

    #[test]
    fn cpu_advection_is_deterministic_respects_wake_and_settles_on_ground() {
        let spawn_a = spawn_initial_particles(32, [0.0, 0.0], 10.0, 8.0, 42, 0.60);
        let spawn_b = spawn_initial_particles(32, [0.0, 0.0], 10.0, 8.0, 42, 0.60);
        for (a, b) in spawn_a.iter().zip(spawn_b.iter()) {
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b));
        }

        // 2x2 wake grid matching `wind_lbm` packing [ux, uz, speed, drag] pushing +X and +Z.
        let wake = vec![
            [8.0, 2.5, 8.38, 0.5],
            [8.0, 2.5, 8.38, 0.5],
            [8.0, 2.5, 8.38, 0.5],
            [8.0, 2.5, 8.38, 0.5],
        ];
        let params = FloraParticleParams {
            grid_origin_cell: [0.0, 0.0, 10.0, 2.0],
            wind_dt_time: [-1.0, 0.0, 0.2, 1.0],
            season_burn: [0.60, 4.0, 0.75, 0.0],
            counts: [4, 7, 0, 0],
        };

        let initial = [
            // Leaf inside wake grid (cell-center coords cover [5..15, 5..15]; moves +X/+Z).
            FloraParticle48 {
                pos_age: [10.0, 4.0, 10.0, 0.0],
                vel_kind: [0.0, 0.0, 0.0, PARTICLE_KIND_LEAF as f32],
                rot_color: [0.0, 0.8, 0.3, 0.1],
            },
            // Leaf outside wake grid near ground (falls back to ambient -X wind and settles).
            FloraParticle48 {
                pos_age: [-20.0, 0.05, -20.0, 0.0],
                vel_kind: [0.0, -1.0, 0.0, PARTICLE_KIND_LEAF as f32],
                rot_color: [0.0, 0.8, 0.3, 0.1],
            },
            // Pollen inside wake grid.
            FloraParticle48 {
                pos_age: [10.0, 3.0, 10.0, 0.0],
                vel_kind: [0.0, 0.0, 0.0, PARTICLE_KIND_POLLEN as f32],
                rot_color: [0.0, 0.9, 0.85, 0.4],
            },
            // Ember inside wake grid (must rise strongly under burn buoyancy).
            FloraParticle48 {
                pos_age: [10.0, 2.0, 10.0, 0.0],
                vel_kind: [0.0, 0.0, 0.0, PARTICLE_KIND_EMBER as f32],
                rot_color: [0.0, 1.0, 0.4, 0.05],
            },
        ];

        let mut run1 = initial;
        let mut run2 = initial;
        let settled1 = step_particles_cpu(&mut run1, &wake, &params);
        let settled2 = step_particles_cpu(&mut run2, &wake, &params);
        assert_eq!(settled1, settled2);
        for (a, b) in run1.iter().zip(run2.iter()) {
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b));
        }

        // Leaf inside wake accelerates along +X and +Z (matches wind_lbm [ux, uz, speed, drag]).
        assert!(run1[0].pos_age[0] > 10.0);
        assert!(run1[0].pos_age[2] > 10.0);
        assert!(run1[1].pos_age[0] < -20.0);
        assert_eq!(run1[1].pos_age[1], 0.0);
        assert_eq!(settled1, 1);

        // Ember rises above its initial altitude.
        assert!(run1[3].pos_age[1] > 2.0);
        // Pollen drifts downwind in the wake.
        assert!(run1[2].pos_age[0] > 10.0);
        assert!(run1[2].pos_age[2] > 10.0);

        // Stepping again does not double-count the already settled leaf.
        let settled_next = step_particles_cpu(&mut run1, &wake, &params);
        assert_eq!(settled_next, 0);
        assert_eq!(run1[1].pos_age[1], 0.0);
    }

    #[test]
    fn particles_wgsl_validates_with_naga() {
        let src = include_str!("shaders/particles.wgsl");
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
            panic!(
                "particles.wgsl parse failed: {}",
                e.emit_to_string(src)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!(
                "particles.wgsl validation failed: {}",
                e.emit_to_string(src)
            )
        });
        assert!(
            module
                .entry_points
                .iter()
                .any(|ep| ep.name == "cs_step_flora_particles"
                    && ep.stage == naga::ShaderStage::Compute),
            "missing compute entry point cs_step_flora_particles"
        );
    }
}
