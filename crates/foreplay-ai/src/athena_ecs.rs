//! Convergence Phase 6 — Athena AI Overhaul (`athena_ecs`).
//!
//! Data-oriented, deterministic ECS AI substrate combining:
//! - [`InfluenceMap2D`]: Multi-channel dense `Vec<f32>` spatial influence grid
//!   (`Threat`, `Cover`, `Shelter`, `FootTraffic`, `SoundStimulus`) with radial
//!   Gaussian deposition, 4-neighbor diffusion, exponential decay, O(1) nearest/bilinear
//!   queries, and finite-difference gradient sampling.
//! - [`AthenaWeatherContext`]: Dynamic atmosphere & weather perception bridge
//!   aligned with Phase 3 `AtmosphereState` parameters (`fog_density`,
//!   `precipitation_intensity`, `wind_speed_mps`, `ambient_lux`, `surface_wetness`).
//! - [`AthenaBatchPlanner`]: Contiguous-pass deterministic batch utility/goal evaluator
//!   using Dave Mark compensation, hysteresis/commit-tick anti-thrash, and canonical
//!   FNV-1a decision batch digests.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::serde_math;

/// FNV-1a 64-bit offset basis.
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Multi-layer channel index for [`InfluenceMap2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum InfluenceChannel {
    Threat = 0,
    Cover = 1,
    Shelter = 2,
    FootTraffic = 3,
    SoundStimulus = 4,
}

impl InfluenceChannel {
    /// Total number of influence channels stored in [`InfluenceMap2D`].
    pub const COUNT: usize = 5;

    /// All channels in canonical index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Threat,
        Self::Cover,
        Self::Shelter,
        Self::FootTraffic,
        Self::SoundStimulus,
    ];

    /// Zero-based layer index.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Per-channel diffusion and exponential decay rates for [`InfluenceMap2D::step_all`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InfluenceChannelDynamics {
    /// 4-neighbor diffusion factor per tick in `[0.0, 1.0]`.
    pub diffusion_rate: f32,
    /// Exponential decay rate per second (`value *= exp(-decay_rate_per_sec * dt_sec)`).
    pub decay_rate_per_sec: f32,
}

/// Tick dynamics configuration across all 5 [`InfluenceChannel`] layers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InfluenceTickConfig {
    pub threat: InfluenceChannelDynamics,
    pub cover: InfluenceChannelDynamics,
    pub shelter: InfluenceChannelDynamics,
    pub foot_traffic: InfluenceChannelDynamics,
    pub sound_stimulus: InfluenceChannelDynamics,
}

impl Default for InfluenceTickConfig {
    fn default() -> Self {
        Self {
            threat: InfluenceChannelDynamics {
                diffusion_rate: 0.18,
                decay_rate_per_sec: 0.35,
            },
            cover: InfluenceChannelDynamics {
                diffusion_rate: 0.0,
                decay_rate_per_sec: 0.0,
            },
            shelter: InfluenceChannelDynamics {
                diffusion_rate: 0.0,
                decay_rate_per_sec: 0.0,
            },
            foot_traffic: InfluenceChannelDynamics {
                diffusion_rate: 0.08,
                decay_rate_per_sec: 0.10,
            },
            sound_stimulus: InfluenceChannelDynamics {
                diffusion_rate: 0.35,
                decay_rate_per_sec: 1.50,
            },
        }
    }
}

impl InfluenceTickConfig {
    /// Returns the dynamics configuration for a specific [`InfluenceChannel`].
    #[inline]
    pub const fn for_channel(&self, channel: InfluenceChannel) -> InfluenceChannelDynamics {
        match channel {
            InfluenceChannel::Threat => self.threat,
            InfluenceChannel::Cover => self.cover,
            InfluenceChannel::Shelter => self.shelter,
            InfluenceChannel::FootTraffic => self.foot_traffic,
            InfluenceChannel::SoundStimulus => self.sound_stimulus,
        }
    }
}

/// Dense multi-channel 2D spatial influence map backed by a single contiguous `Vec<f32>`.
///
/// Layout: `data[channel.index() * (width * height) + gy * width + gx]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InfluenceMap2D {
    width: usize,
    height: usize,
    cell_size: f32,
    #[serde(with = "serde_math::vec2")]
    origin: Vec2,
    data: Vec<f32>,
    #[serde(skip)]
    scratch: Vec<f32>,
}

impl PartialEq for InfluenceMap2D {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.cell_size == other.cell_size
            && self.origin == other.origin
            && self.data == other.data
    }
}

impl InfluenceMap2D {
    /// Creates a zero-initialized multi-channel influence grid.
    ///
    /// `width` and `height` are clamped to at least `1`, and `cell_size` to at least `1e-3`.
    pub fn new(width: usize, height: usize, cell_size: f32, origin: Vec2) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let cs = if cell_size.is_finite() && cell_size > 1e-3 {
            cell_size
        } else {
            1.0
        };
        let total = InfluenceChannel::COUNT.saturating_mul(w).saturating_mul(h);
        Self {
            width: w,
            height: h,
            cell_size: cs,
            origin,
            data: vec![0.0; total],
            scratch: Vec::new(),
        }
    }

    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    pub const fn origin(&self) -> Vec2 {
        self.origin
    }

    #[inline]
    const fn cell_count(&self) -> usize {
        self.width * self.height
    }

    #[inline]
    const fn channel_offset(&self, channel: InfluenceChannel) -> usize {
        channel.index() * self.cell_count()
    }

    #[inline]
    const fn flat_index(&self, channel: InfluenceChannel, gx: usize, gy: usize) -> usize {
        self.channel_offset(channel) + gy * self.width + gx
    }

    /// Zeroes all channels.
    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }

    /// Zeroes a single channel.
    pub fn clear_channel(&mut self, channel: InfluenceChannel) {
        let start = self.channel_offset(channel);
        let end = start + self.cell_count();
        self.data[start..end].fill(0.0);
    }

    /// Returns a read-only slice of the contiguous storage for a single channel.
    pub fn channel_slice(&self, channel: InfluenceChannel) -> &[f32] {
        let start = self.channel_offset(channel);
        let end = start + self.cell_count();
        &self.data[start..end]
    }

    /// Converts a world-space XZ position into continuous grid-space coordinates
    /// where `(0.5, 0.5)` is the center of cell `(0, 0)`.
    #[inline]
    pub fn world_to_grid(&self, world_pos: Vec2) -> Vec2 {
        (world_pos - self.origin) / self.cell_size
    }

    /// Returns the world-space center of cell `(gx, gy)`.
    #[inline]
    pub fn cell_center_world(&self, gx: usize, gy: usize) -> Vec2 {
        self.origin
            + Vec2::new(
                (gx as f32 + 0.5) * self.cell_size,
                (gy as f32 + 0.5) * self.cell_size,
            )
    }

    /// Reads cell `(gx, gy)` in `channel`, returning `0.0` if out of bounds.
    #[inline]
    pub fn get_cell(&self, channel: InfluenceChannel, gx: usize, gy: usize) -> f32 {
        if gx >= self.width || gy >= self.height {
            return 0.0;
        }
        self.data[self.flat_index(channel, gx, gy)]
    }

    /// Sets cell `(gx, gy)` in `channel` (clamped non-negative, ignoring NaN/out-of-bounds).
    #[inline]
    pub fn set_cell(&mut self, channel: InfluenceChannel, gx: usize, gy: usize, value: f32) {
        if gx >= self.width || gy >= self.height || !value.is_finite() {
            return;
        }
        let idx = self.flat_index(channel, gx, gy);
        self.data[idx] = value.max(0.0);
    }

    /// Deposits a radial Gaussian stamp into `channel` centered at `world_pos`.
    ///
    /// Cells within `radius_m` receive `peak_strength * exp(-d^2 / (2 * sigma^2))`
    /// with `sigma = radius_m * 0.5`.
    pub fn stamp_gaussian(
        &mut self,
        channel: InfluenceChannel,
        world_pos: Vec2,
        radius_m: f32,
        peak_strength: f32,
    ) {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !peak_strength.is_finite()
            || peak_strength == 0.0
        {
            return;
        }

        let grid_pos = self.world_to_grid(world_pos);
        let radius_cells = (radius_m / self.cell_size).ceil() as isize;
        let cx = grid_pos.x.floor() as isize;
        let cy = grid_pos.y.floor() as isize;

        let min_x = (cx - radius_cells).max(0) as usize;
        let max_x = (cx + radius_cells).min((self.width - 1) as isize);
        let min_y = (cy - radius_cells).max(0) as usize;
        let max_y = (cy + radius_cells).min((self.height - 1) as isize);

        if max_x < min_x as isize || max_y < min_y as isize {
            return;
        }

        let sigma = (radius_m * 0.5).max(1e-4);
        let inv_two_sigma_sq = 0.5 / (sigma * sigma);
        let radius_sq = radius_m * radius_m;
        let base = self.channel_offset(channel);

        for gy in min_y..=(max_y as usize) {
            let row_offset = base + gy * self.width;
            for gx in min_x..=(max_x as usize) {
                let center = self.cell_center_world(gx, gy);
                let dist_sq = center.distance_squared(world_pos);
                if dist_sq <= radius_sq {
                    let delta = peak_strength * (-dist_sq * inv_two_sigma_sq).exp();
                    let idx = row_offset + gx;
                    self.data[idx] = (self.data[idx] + delta).max(0.0);
                }
            }
        }
    }

    /// Applies 4-neighbor diffusion followed by exponential decay to a single channel.
    pub fn diffuse_and_decay(
        &mut self,
        channel: InfluenceChannel,
        diffusion_rate: f32,
        decay_rate_per_sec: f32,
        dt_sec: f32,
    ) {
        let rate = if diffusion_rate.is_finite() {
            diffusion_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let decay_factor = if decay_rate_per_sec.is_finite() && dt_sec.is_finite() {
            (-(decay_rate_per_sec.max(0.0) * dt_sec.max(0.0))).exp()
        } else {
            1.0
        };

        if rate == 0.0 && (decay_factor - 1.0).abs() <= f32::EPSILON {
            return;
        }

        let count = self.cell_count();
        let base = self.channel_offset(channel);

        if rate == 0.0 {
            for v in &mut self.data[base..(base + count)] {
                let decayed = *v * decay_factor;
                *v = if decayed > 1e-7 { decayed } else { 0.0 };
            }
            return;
        }

        if self.scratch.len() != count {
            self.scratch.resize(count, 0.0);
        }

        let w = self.width;
        let h = self.height;
        let src = &self.data[base..(base + count)];
        let dst = &mut self.scratch[..count];

        let diffuse_border_cell = |gx: usize, gy: usize| -> f32 {
            let local_idx = gy * w + gx;
            let center = src[local_idx];
            let mut sum = 0.0_f32;
            let mut neighbors = 0_u32;
            if gx > 0 {
                sum += src[local_idx - 1];
                neighbors += 1;
            }
            if gx + 1 < w {
                sum += src[local_idx + 1];
                neighbors += 1;
            }
            if gy > 0 {
                sum += src[local_idx - w];
                neighbors += 1;
            }
            if gy + 1 < h {
                sum += src[local_idx + w];
                neighbors += 1;
            }
            let diffused = if neighbors > 0 {
                let avg = sum / (neighbors as f32);
                center + rate * (avg - center)
            } else {
                center
            };
            let decayed = diffused * decay_factor;
            if decayed > 1e-7 { decayed } else { 0.0 }
        };

        if w <= 2 || h <= 2 {
            for gy in 0..h {
                let row = gy * w;
                for gx in 0..w {
                    dst[row + gx] = diffuse_border_cell(gx, gy);
                }
            }
        } else {
            // Top border row (gy = 0).
            for (gx, cell) in dst.iter_mut().enumerate().take(w) {
                *cell = diffuse_border_cell(gx, 0);
            }

            // Interior rows (gy = 1..h-1): left border, branchless 4-neighbor interior, right border.
            for gy in 1..(h - 1) {
                let row = gy * w;
                dst[row] = diffuse_border_cell(0, gy);

                let prev_mid = &src[(row - w + 1)..(row - 1)];
                let curr_left = &src[row..(row + w - 2)];
                let curr_mid = &src[(row + 1)..(row + w - 1)];
                let curr_right = &src[(row + 2)..(row + w)];
                let next_mid = &src[(row + w + 1)..(row + 2 * w - 1)];
                let out_mid = &mut dst[(row + 1)..(row + w - 1)];

                for i in 0..out_mid.len() {
                    let center = curr_mid[i];
                    let sum = ((curr_left[i] + curr_right[i]) + prev_mid[i]) + next_mid[i];
                    let avg = sum * 0.25;
                    let diffused = center + rate * (avg - center);
                    let decayed = diffused * decay_factor;
                    out_mid[i] = if decayed > 1e-7 { decayed } else { 0.0 };
                }

                dst[row + w - 1] = diffuse_border_cell(w - 1, gy);
            }

            // Bottom border row (gy = h - 1).
            let last_row = (h - 1) * w;
            for gx in 0..w {
                dst[last_row + gx] = diffuse_border_cell(gx, h - 1);
            }
        }

        self.data[base..(base + count)].copy_from_slice(dst);
    }

    /// Steps diffusion and exponential decay across all channels using `config`.
    pub fn step_all(&mut self, config: &InfluenceTickConfig, dt_sec: f32) {
        for channel in InfluenceChannel::ALL {
            let dyn_cfg = config.for_channel(channel);
            self.diffuse_and_decay(
                channel,
                dyn_cfg.diffusion_rate,
                dyn_cfg.decay_rate_per_sec,
                dt_sec,
            );
        }
    }

    /// O(1) nearest-cell sample at `world_pos` (clamped to grid bounds).
    #[inline]
    pub fn sample_nearest(&self, channel: InfluenceChannel, world_pos: Vec2) -> f32 {
        let g = self.world_to_grid(world_pos);
        let gx = (g.x.floor() as isize).clamp(0, (self.width - 1) as isize) as usize;
        let gy = (g.y.floor() as isize).clamp(0, (self.height - 1) as isize) as usize;
        self.data[self.flat_index(channel, gx, gy)]
    }

    /// O(1) bilinear-interpolated sample over cell centers at `world_pos`.
    pub fn sample_bilinear(&self, channel: InfluenceChannel, world_pos: Vec2) -> f32 {
        let g = self.world_to_grid(world_pos) - Vec2::splat(0.5);
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let clamped_x = g.x.clamp(0.0, max_x);
        let clamped_y = g.y.clamp(0.0, max_y);

        let x0 = clamped_x.floor() as usize;
        let y0 = clamped_y.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let tx = clamped_x - (x0 as f32);
        let ty = clamped_y - (y0 as f32);

        let v00 = self.data[self.flat_index(channel, x0, y0)];
        let v10 = self.data[self.flat_index(channel, x1, y0)];
        let v01 = self.data[self.flat_index(channel, x0, y1)];
        let v11 = self.data[self.flat_index(channel, x1, y1)];

        let vx0 = v00 + (v10 - v00) * tx;
        let vx1 = v01 + (v11 - v01) * tx;
        vx0 + (vx1 - vx0) * ty
    }

    /// Estimates the 2D spatial ascent gradient `(dV/dx, dV/dy)` at `world_pos`
    /// using central finite differences over [`Self::sample_bilinear`].
    ///
    /// Pointing along `+gradient` moves toward higher influence (ascent);
    /// pointing along `-gradient` moves away from influence (descent).
    pub fn sample_gradient(&self, channel: InfluenceChannel, world_pos: Vec2) -> Vec2 {
        let h = self.cell_size * 0.5;
        let inv_2h = 1.0 / (2.0 * h);
        let dx = self.sample_bilinear(channel, world_pos + Vec2::new(h, 0.0))
            - self.sample_bilinear(channel, world_pos - Vec2::new(h, 0.0));
        let dy = self.sample_bilinear(channel, world_pos + Vec2::new(0.0, h))
            - self.sample_bilinear(channel, world_pos - Vec2::new(0.0, h));
        Vec2::new(dx * inv_2h, dy * inv_2h)
    }

    /// Normalized ascent direction toward higher influence, or [`Vec2::ZERO`] if flat.
    #[inline]
    pub fn sample_ascent_dir(&self, channel: InfluenceChannel, world_pos: Vec2) -> Vec2 {
        let grad = self.sample_gradient(channel, world_pos);
        if grad.length_squared() > 1e-10 {
            grad.normalize()
        } else {
            Vec2::ZERO
        }
    }

    /// Normalized descent direction away from influence, or [`Vec2::ZERO`] if flat.
    #[inline]
    pub fn sample_descent_dir(&self, channel: InfluenceChannel, world_pos: Vec2) -> Vec2 {
        -self.sample_ascent_dir(channel, world_pos)
    }

    /// Computes a canonical FNV-1a 64-bit digest over dimensions and all cell values.
    pub fn digest_fnv1a(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_update(h, &(self.width as u64).to_le_bytes());
        h = fnv1a_update(h, &(self.height as u64).to_le_bytes());
        h = fnv1a_update(h, &canonical_f32_bits(self.cell_size).to_le_bytes());
        h = fnv1a_update(h, &canonical_f32_bits(self.origin.x).to_le_bytes());
        h = fnv1a_update(h, &canonical_f32_bits(self.origin.y).to_le_bytes());
        for &v in &self.data {
            h = fnv1a_update(h, &canonical_f32_bits(v).to_le_bytes());
        }
        h
    }
}

/// Dynamic atmosphere & weather perception bridge matching Phase 3 `AtmosphereState` parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AthenaWeatherContext {
    /// Exponential fog density (`0.0` = crystal clear, `>= 1.0` = dense pea-soup fog).
    pub fog_density: f32,
    /// Precipitation intensity in `[0.0, 1.0]` (`0.0` = dry, `1.0` = torrential downpour).
    pub precipitation_intensity: f32,
    /// Wind speed in meters per second (`0.0` = calm, `20.0+` = gale/squall).
    pub wind_speed_mps: f32,
    /// Ambient illuminance in lux (`~0.05` = moonless night, `~100` = overcast, `~50_000+` = sunny noon).
    pub ambient_lux: f32,
    /// Surface wetness in `[0.0, 1.0]` (`0.0` = dry, `1.0` = saturated).
    pub surface_wetness: f32,
}

impl Default for AthenaWeatherContext {
    fn default() -> Self {
        Self {
            fog_density: 0.0,
            precipitation_intensity: 0.0,
            wind_speed_mps: 2.0,
            ambient_lux: 50_000.0,
            surface_wetness: 0.0,
        }
    }
}

impl AthenaWeatherContext {
    /// Multiplicative sight-range attenuation factor in `[0.08, 1.0]`.
    pub fn visibility_multiplier(&self) -> f32 {
        let fog = if self.fog_density.is_finite() {
            self.fog_density.max(0.0)
        } else {
            0.0
        };
        let precip = if self.precipitation_intensity.is_finite() {
            self.precipitation_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lux = if self.ambient_lux.is_finite() {
            self.ambient_lux.max(0.0)
        } else {
            0.0
        };

        // Beer-Lambert-style exponential fog falloff.
        let fog_factor = (-fog * 3.0).exp().clamp(0.12, 1.0);
        // Heavy precipitation blurs and occludes distant silhouettes.
        let precip_factor = (1.0 - 0.55 * precip).clamp(0.45, 1.0);
        // Logarithmic human/NPC scotopic-to-photopic luminance response.
        let lux_norm = ((lux + 1.0).log10() / 4.0).clamp(0.0, 1.0);
        let light_factor = 0.25 + 0.75 * lux_norm;

        (fog_factor * precip_factor * light_factor).clamp(0.08, 1.0)
    }

    /// Computes effective sight range in meters after fog, precipitation, and day/night attenuation.
    #[inline]
    pub fn effective_sight_range_m(&self, base_range_m: f32) -> f32 {
        if !base_range_m.is_finite() || base_range_m <= 0.0 {
            return 0.0;
        }
        base_range_m * self.visibility_multiplier()
    }

    /// Multiplicative hearing-range attenuation factor in `[0.25, 1.0]`.
    pub fn hearing_multiplier(&self) -> f32 {
        let wind = if self.wind_speed_mps.is_finite() {
            (self.wind_speed_mps.max(0.0) / 30.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let precip = if self.precipitation_intensity.is_finite() {
            self.precipitation_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let ambient_noise_mask = (0.55 * wind + 0.45 * precip).clamp(0.0, 1.0);
        (1.0 - 0.70 * ambient_noise_mask).clamp(0.25, 1.0)
    }

    /// Computes effective hearing range in meters after wind and rain acoustic masking.
    #[inline]
    pub fn effective_hearing_range_m(&self, base_range_m: f32) -> f32 {
        if !base_range_m.is_finite() || base_range_m <= 0.0 {
            return 0.0;
        }
        base_range_m * self.hearing_multiplier()
    }

    /// Computes normalized shelter-seeking urgency in `[0.0, 1.0]`, rising smoothly during storms/squalls.
    pub fn shelter_urgency(&self) -> f32 {
        let precip = if self.precipitation_intensity.is_finite() {
            self.precipitation_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wind_gust = if self.wind_speed_mps.is_finite() {
            ((self.wind_speed_mps.max(0.0) - 8.0) / 22.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wetness = if self.surface_wetness.is_finite() {
            self.surface_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fog = if self.fog_density.is_finite() {
            self.fog_density.clamp(0.0, 1.0)
        } else {
            0.0
        };

        (0.50 * precip + 0.25 * wind_gust + 0.15 * wetness + 0.10 * fog).clamp(0.0, 1.0)
    }
}

/// High-level tactical/environmental goal selected by [`AthenaBatchPlanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AthenaGoal {
    Patrol = 0,
    Investigate = 1,
    SeekCover = 2,
    SeekShelter = 3,
    Engage = 4,
    Flee = 5,
}

impl AthenaGoal {
    /// All goal variants in deterministic evaluation order.
    pub const ALL: [Self; 6] = [
        Self::Patrol,
        Self::Investigate,
        Self::SeekCover,
        Self::SeekShelter,
        Self::Engage,
        Self::Flee,
    ];

    /// Deterministic tie-breaking priority (higher wins on exact score ties).
    #[inline]
    pub const fn priority(self) -> u8 {
        match self {
            Self::Flee => 6,
            Self::SeekCover => 5,
            Self::Engage => 4,
            Self::SeekShelter => 3,
            Self::Investigate => 2,
            Self::Patrol => 1,
        }
    }
}

/// Contiguous per-agent ECS state consumed and updated by [`AthenaBatchPlanner`].
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AthenaAgentState {
    pub entity_id: EntityId,
    #[serde(with = "serde_math::vec2")]
    pub position: Vec2,
    /// Normalized remaining health in `[0.0, 1.0]`.
    pub health_ratio: f32,
    /// Agent bravery/aggression trait in `[0.0, 1.0]`.
    pub courage: f32,
    pub base_sight_range_m: f32,
    pub base_hearing_range_m: f32,
    pub current_goal: AthenaGoal,
    /// Consecutive ticks spent committed to `current_goal`.
    pub goal_commit_ticks: u32,
    /// Whether the agent is already sheltered from weather.
    pub is_under_shelter: bool,
}

impl AthenaAgentState {
    /// Creates an agent starting in [`AthenaGoal::Patrol`] with standard perception ranges.
    pub fn new(entity_id: EntityId, position: Vec2) -> Self {
        Self {
            entity_id,
            position,
            health_ratio: 1.0,
            courage: 0.5,
            base_sight_range_m: 30.0,
            base_hearing_range_m: 20.0,
            current_goal: AthenaGoal::Patrol,
            goal_commit_ticks: 0,
            is_under_shelter: false,
        }
    }
}

/// Configuration knobs for [`AthenaBatchPlanner`] hysteresis and sensitivity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AthenaPlannerConfig {
    /// Inertia bonus added to the currently active goal (when non-zero).
    pub hysteresis_bonus: f32,
    /// Additional score margin a challenger must beat the active goal by to switch.
    pub switch_threshold: f32,
    /// Minimum ticks an agent stays committed to a goal before normal switching.
    pub min_commit_ticks: u32,
    /// Utility threshold above which [`AthenaGoal::Flee`] bypasses `min_commit_ticks`.
    pub emergency_flee_threshold: f32,
    /// Multiplier applied to sampled threat influence.
    pub threat_sensitivity: f32,
    /// Multiplier applied to weather shelter urgency.
    pub shelter_sensitivity: f32,
}

impl Default for AthenaPlannerConfig {
    fn default() -> Self {
        Self {
            hysteresis_bonus: 0.12,
            switch_threshold: 0.05,
            min_commit_ticks: 3,
            emergency_flee_threshold: 0.70,
            threat_sensitivity: 1.0,
            shelter_sensitivity: 1.0,
        }
    }
}

/// Per-agent decision emitted by [`AthenaBatchPlanner::evaluate_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AthenaAgentDecision {
    pub entity_id: EntityId,
    pub selected_goal: AthenaGoal,
    pub previous_goal: AthenaGoal,
    pub switched: bool,
    pub score: f32,
    pub effective_sight_range_m: f32,
    pub effective_hearing_range_m: f32,
    #[serde(with = "serde_math::vec2")]
    pub desired_move_dir: Vec2,
}

/// Deterministic batch output with canonical FNV-1a digest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AthenaDecisionBatch {
    pub tick: u64,
    pub decisions: Vec<AthenaAgentDecision>,
    pub digest_fnv1a: u64,
}

/// Computes Dave Mark's compensated utility product over normalized considerations in `[0.0, 1.0]`.
///
/// Any zero (or NaN) consideration vetoes the score to `0.0`.
pub fn dave_mark_compensated_score(considerations: &[f32]) -> f32 {
    if considerations.is_empty() {
        return 0.0;
    }
    let mut product = 1.0_f32;
    for &raw in considerations {
        let v = if raw.is_nan() {
            0.0
        } else {
            raw.clamp(0.0, 1.0)
        };
        if v <= 0.0 {
            return 0.0;
        }
        product *= v;
    }
    let n = considerations.len() as f32;
    let mod_factor = 1.0 - (1.0 / n);
    let make_up = (1.0 - product) * mod_factor;
    (product + make_up * product).clamp(0.0, 1.0)
}

/// Single-pass deterministic batch utility/goal evaluator over [`AthenaAgentState`] slices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AthenaBatchPlanner {
    pub config: AthenaPlannerConfig,
}

impl AthenaBatchPlanner {
    pub const fn new(config: AthenaPlannerConfig) -> Self {
        Self { config }
    }

    /// Evaluates all `agents` in one contiguous pass against `influence` and `weather`,
    /// updating each agent's `current_goal` and `goal_commit_ticks` in place and returning
    /// a deterministic [`AthenaDecisionBatch`] with a canonical FNV-1a digest.
    pub fn evaluate_batch(
        &self,
        tick: u64,
        agents: &mut [AthenaAgentState],
        influence: &InfluenceMap2D,
        weather: &AthenaWeatherContext,
    ) -> AthenaDecisionBatch {
        let mut decisions = Vec::with_capacity(agents.len());
        let mut hash = FNV1A_OFFSET_BASIS;
        hash = fnv1a_update(hash, &tick.to_le_bytes());
        hash = fnv1a_update(hash, &(agents.len() as u64).to_le_bytes());

        let vis_mult = weather.visibility_multiplier();
        let hear_mult = weather.hearing_multiplier();
        let base_shelter_urgency = weather.shelter_urgency();

        for agent in agents.iter_mut() {
            let decision =
                self.evaluate_single(agent, influence, vis_mult, hear_mult, base_shelter_urgency);

            hash = fnv1a_update(hash, &decision.entity_id.0.to_le_bytes());
            hash = fnv1a_update(
                hash,
                &[
                    decision.selected_goal as u8,
                    decision.previous_goal as u8,
                    u8::from(decision.switched),
                ],
            );
            hash = fnv1a_update(hash, &canonical_f32_bits(decision.score).to_le_bytes());
            hash = fnv1a_update(
                hash,
                &canonical_f32_bits(decision.effective_sight_range_m).to_le_bytes(),
            );
            hash = fnv1a_update(
                hash,
                &canonical_f32_bits(decision.effective_hearing_range_m).to_le_bytes(),
            );
            hash = fnv1a_update(
                hash,
                &canonical_f32_bits(decision.desired_move_dir.x).to_le_bytes(),
            );
            hash = fnv1a_update(
                hash,
                &canonical_f32_bits(decision.desired_move_dir.y).to_le_bytes(),
            );

            decisions.push(decision);
        }

        AthenaDecisionBatch {
            tick,
            decisions,
            digest_fnv1a: hash,
        }
    }

    fn evaluate_single(
        &self,
        agent: &mut AthenaAgentState,
        influence: &InfluenceMap2D,
        vis_mult: f32,
        hear_mult: f32,
        base_shelter_urgency: f32,
    ) -> AthenaAgentDecision {
        let pos = agent.position;
        let local_threat = influence
            .sample_bilinear(InfluenceChannel::Threat, pos)
            .clamp(0.0, 1.0);
        let local_cover = influence
            .sample_bilinear(InfluenceChannel::Cover, pos)
            .clamp(0.0, 1.0);
        let local_shelter = influence
            .sample_bilinear(InfluenceChannel::Shelter, pos)
            .clamp(0.0, 1.0);
        let local_traffic = influence
            .sample_bilinear(InfluenceChannel::FootTraffic, pos)
            .clamp(0.0, 1.0);
        let local_sound = influence
            .sample_bilinear(InfluenceChannel::SoundStimulus, pos)
            .clamp(0.0, 1.0);

        let eff_sight = agent.base_sight_range_m.max(0.0) * vis_mult;
        let eff_hearing = agent.base_hearing_range_m.max(0.0) * hear_mult;

        let threat = (local_threat * self.config.threat_sensitivity.max(0.0)).clamp(0.0, 1.0);
        let shelter_urgency =
            (base_shelter_urgency * self.config.shelter_sensitivity.max(0.0)).clamp(0.0, 1.0);
        let perceived_sound = (local_sound * hear_mult).clamp(0.0, 1.0);
        let health = agent.health_ratio.clamp(0.0, 1.0);
        let courage = agent.courage.clamp(0.0, 1.0);

        let scores = [
            // Patrol
            dave_mark_compensated_score(&[
                1.0 - threat,
                1.0 - shelter_urgency,
                0.45 + 0.35 * (1.0 - local_traffic),
            ]) * 0.55,
            // Investigate
            dave_mark_compensated_score(&[
                perceived_sound,
                (1.0 - threat * 0.70).clamp(0.05, 1.0),
                0.35 + 0.65 * vis_mult,
            ]) * 0.85,
            // SeekCover
            dave_mark_compensated_score(&[
                threat,
                (1.0 - local_cover * 0.70).clamp(0.10, 1.0),
                (1.0 - (health - 0.5).abs() * 0.8).clamp(0.25, 1.0),
                (1.0 - courage * 0.35).clamp(0.25, 1.0),
            ]) * 0.92,
            // SeekShelter
            if agent.is_under_shelter {
                0.0
            } else {
                dave_mark_compensated_score(&[
                    shelter_urgency,
                    (1.0 - threat * 0.65).clamp(0.15, 1.0),
                    (1.0 - local_shelter * 0.50).clamp(0.25, 1.0),
                ]) * 0.95
            },
            // Engage
            dave_mark_compensated_score(&[threat, health, courage, 0.25 + 0.75 * vis_mult]) * 0.98,
            // Flee
            dave_mark_compensated_score(&[
                threat,
                (1.0 - health * 0.90).clamp(0.05, 1.0),
                (1.0 - courage * 0.85).clamp(0.05, 1.0),
            ]),
        ];

        let prev_goal = agent.current_goal;
        let current_raw = scores[prev_goal as usize];
        let current_effective = if current_raw > 0.0 {
            current_raw + self.config.hysteresis_bonus.max(0.0)
        } else {
            0.0
        };

        let mut best_challenger = prev_goal;
        let mut best_challenger_score = current_raw;
        for goal in AthenaGoal::ALL {
            if goal == prev_goal {
                continue;
            }
            let s = scores[goal as usize];
            let better = s > best_challenger_score + 1e-6
                || ((s - best_challenger_score).abs() <= 1e-6
                    && goal.priority() > best_challenger.priority());
            if better {
                best_challenger = goal;
                best_challenger_score = s;
            }
        }

        let emergency_flee = best_challenger == AthenaGoal::Flee
            && best_challenger_score >= self.config.emergency_flee_threshold;
        let commit_satisfied = agent.goal_commit_ticks >= self.config.min_commit_ticks;
        let clears_hysteresis =
            best_challenger_score > current_effective + self.config.switch_threshold.max(0.0);

        let (selected_goal, selected_score, switched) = if best_challenger != prev_goal
            && clears_hysteresis
            && (commit_satisfied || emergency_flee)
        {
            agent.current_goal = best_challenger;
            agent.goal_commit_ticks = 0;
            (best_challenger, best_challenger_score, true)
        } else {
            agent.goal_commit_ticks = agent.goal_commit_ticks.saturating_add(1);
            (prev_goal, current_effective, false)
        };

        let desired_move_dir = match selected_goal {
            AthenaGoal::Patrol => influence.sample_descent_dir(InfluenceChannel::FootTraffic, pos),
            AthenaGoal::Investigate => {
                influence.sample_ascent_dir(InfluenceChannel::SoundStimulus, pos)
            }
            AthenaGoal::SeekCover => {
                let toward_cover = influence.sample_ascent_dir(InfluenceChannel::Cover, pos);
                let away_threat = influence.sample_descent_dir(InfluenceChannel::Threat, pos);
                let blended = toward_cover * 0.7 + away_threat * 0.3;
                if blended.length_squared() > 1e-10 {
                    blended.normalize()
                } else {
                    Vec2::ZERO
                }
            }
            AthenaGoal::SeekShelter => influence.sample_ascent_dir(InfluenceChannel::Shelter, pos),
            AthenaGoal::Engage => influence.sample_ascent_dir(InfluenceChannel::Threat, pos),
            AthenaGoal::Flee => influence.sample_descent_dir(InfluenceChannel::Threat, pos),
        };

        AthenaAgentDecision {
            entity_id: agent.entity_id,
            selected_goal,
            previous_goal: prev_goal,
            switched,
            score: selected_score,
            effective_sight_range_m: eff_sight,
            effective_hearing_range_m: eff_hearing,
            desired_move_dir,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn influence_map_stamp_decay_diffusion_and_gradient_direction() {
        let mut map = InfluenceMap2D::new(32, 32, 1.0, Vec2::ZERO);
        let peak_pos = Vec2::new(16.5, 16.5);
        map.stamp_gaussian(InfluenceChannel::Threat, peak_pos, 4.0, 1.0);

        let center_val = map.sample_nearest(InfluenceChannel::Threat, peak_pos);
        let edge_val = map.sample_bilinear(InfluenceChannel::Threat, Vec2::new(19.5, 16.5));
        assert!(
            (center_val - 1.0).abs() < 1e-4,
            "expected peak near 1.0, got {center_val}"
        );
        assert!(
            edge_val > 0.0 && edge_val < center_val,
            "expected radial falloff: center={center_val}, edge={edge_val}"
        );

        // From west of the peak, ascent gradient should point +X toward peak_pos.
        let sample_pt = Vec2::new(14.5, 16.5);
        let ascent = map.sample_ascent_dir(InfluenceChannel::Threat, sample_pt);
        assert!(
            ascent.x > 0.95 && ascent.y.abs() < 0.05,
            "expected ascent toward +X, got {ascent:?}"
        );
        let descent = map.sample_descent_dir(InfluenceChannel::Threat, sample_pt);
        assert!(
            descent.x < -0.95,
            "expected descent toward -X, got {descent:?}"
        );

        // 4-neighbor diffusion spreads value outward and reduces center peak; exponential decay reduces total sum.
        let sum_before: f32 = map.channel_slice(InfluenceChannel::Threat).iter().sum();
        map.diffuse_and_decay(InfluenceChannel::Threat, 0.5, 0.5, 1.0);
        let center_after = map.sample_nearest(InfluenceChannel::Threat, peak_pos);
        let sum_after: f32 = map.channel_slice(InfluenceChannel::Threat).iter().sum();
        assert!(center_after < center_val);
        // Expected exponential decay multiplier is exp(-0.5) ~= 0.6065.
        let expected_sum = sum_before * (-0.5_f32).exp();
        assert!(
            (sum_after - expected_sum).abs() < 0.15,
            "expected decayed mass near {expected_sum}, got {sum_after}"
        );
    }

    #[test]
    fn weather_fog_storm_night_sight_and_hearing_attenuation() {
        let clear_day = AthenaWeatherContext::default();
        let dense_fog = AthenaWeatherContext {
            fog_density: 0.6,
            ..clear_day
        };
        let night = AthenaWeatherContext {
            ambient_lux: 0.1,
            ..clear_day
        };
        let heavy_storm = AthenaWeatherContext {
            fog_density: 0.5,
            precipitation_intensity: 0.95,
            wind_speed_mps: 25.0,
            ambient_lux: 40.0,
            surface_wetness: 0.9,
        };

        let base_sight = 40.0;
        let base_hearing = 25.0;

        let s_clear = clear_day.effective_sight_range_m(base_sight);
        let s_fog = dense_fog.effective_sight_range_m(base_sight);
        let s_night = night.effective_sight_range_m(base_sight);
        let s_storm = heavy_storm.effective_sight_range_m(base_sight);

        assert!(s_clear > 39.0);
        assert!(
            s_fog < s_clear * 0.5,
            "fog should sharply reduce sight: {s_fog}"
        );
        assert!(
            s_night < s_clear * 0.5,
            "night should sharply reduce sight: {s_night}"
        );
        assert!(
            s_storm < s_fog,
            "combined storm should reduce sight further: {s_storm}"
        );

        let h_clear = clear_day.effective_hearing_range_m(base_hearing);
        let h_storm = heavy_storm.effective_hearing_range_m(base_hearing);
        assert!(h_clear > 23.0);
        assert!(
            h_storm < h_clear * 0.55,
            "storm wind/rain should mask hearing: clear={h_clear}, storm={h_storm}"
        );

        assert!(clear_day.shelter_urgency() < 0.05);
        assert!(
            heavy_storm.shelter_urgency() > 0.75,
            "storm shelter urgency should be high, got {}",
            heavy_storm.shelter_urgency()
        );
    }

    #[test]
    fn storm_shelter_seeking_goal_transition() {
        let mut map = InfluenceMap2D::new(32, 32, 1.0, Vec2::ZERO);
        // Place a shelter beacon east of the agent.
        map.stamp_gaussian(InfluenceChannel::Shelter, Vec2::new(15.5, 10.5), 6.0, 1.0);

        let planner = AthenaBatchPlanner::default();
        let mut agents = [AthenaAgentState::new(EntityId(1), Vec2::new(12.5, 10.5))];
        agents[0].goal_commit_ticks = 5;

        // Clear weather -> stays Patrol.
        let calm = AthenaWeatherContext::default();
        let batch_calm = planner.evaluate_batch(1, &mut agents, &map, &calm);
        assert_eq!(batch_calm.decisions[0].selected_goal, AthenaGoal::Patrol);

        // Severe storm rolls in -> transitions to SeekShelter and steers east (+X) toward shelter.
        let storm = AthenaWeatherContext {
            fog_density: 0.4,
            precipitation_intensity: 0.95,
            wind_speed_mps: 24.0,
            ambient_lux: 80.0,
            surface_wetness: 0.9,
        };
        let batch_storm = planner.evaluate_batch(2, &mut agents, &map, &storm);
        let d = batch_storm.decisions[0];
        assert_eq!(d.selected_goal, AthenaGoal::SeekShelter);
        assert!(d.switched);
        assert!(
            d.desired_move_dir.x > 0.9,
            "expected agent to steer toward shelter (+X), got {:?}",
            d.desired_move_dir
        );

        // Once under shelter, SeekShelter score drops to zero and agent returns to Patrol after commit ticks.
        agents[0].is_under_shelter = true;
        agents[0].goal_commit_ticks = 5;
        let batch_sheltered = planner.evaluate_batch(3, &mut agents, &map, &storm);
        assert_ne!(
            batch_sheltered.decisions[0].selected_goal,
            AthenaGoal::SeekShelter
        );
    }

    #[test]
    fn threat_driven_cover_engage_and_flee_response() {
        let mut map = InfluenceMap2D::new(32, 32, 1.0, Vec2::ZERO);
        // Threat source at (18.5, 16.5), cover source at (12.5, 16.5).
        map.stamp_gaussian(InfluenceChannel::Threat, Vec2::new(18.5, 16.5), 8.0, 1.0);
        map.stamp_gaussian(InfluenceChannel::Cover, Vec2::new(12.5, 16.5), 6.0, 0.9);

        let planner = AthenaBatchPlanner::default();
        let weather = AthenaWeatherContext::default();

        // Agent 1: healthy & brave -> Engage (steers +X toward threat).
        let mut brave = AthenaAgentState::new(EntityId(10), Vec2::new(16.5, 16.5));
        brave.health_ratio = 0.95;
        brave.courage = 0.95;
        brave.goal_commit_ticks = 5;

        // Agent 2: moderate health & low-moderate courage -> SeekCover (steers -X toward cover).
        let mut cautious = AthenaAgentState::new(EntityId(11), Vec2::new(15.5, 16.5));
        cautious.health_ratio = 0.55;
        cautious.courage = 0.35;
        cautious.goal_commit_ticks = 5;

        // Agent 3: critically wounded & low courage -> emergency Flee even with 0 commit ticks!
        let mut wounded = AthenaAgentState::new(EntityId(12), Vec2::new(16.5, 16.5));
        wounded.health_ratio = 0.12;
        wounded.courage = 0.10;
        wounded.goal_commit_ticks = 0;

        let mut agents = [brave, cautious, wounded];
        let batch = planner.evaluate_batch(10, &mut agents, &map, &weather);

        assert_eq!(batch.decisions[0].selected_goal, AthenaGoal::Engage);
        assert!(batch.decisions[0].desired_move_dir.x > 0.8);

        assert_eq!(batch.decisions[1].selected_goal, AthenaGoal::SeekCover);
        assert!(batch.decisions[1].desired_move_dir.x < -0.8);

        assert_eq!(batch.decisions[2].selected_goal, AthenaGoal::Flee);
        assert!(batch.decisions[2].desired_move_dir.x < -0.8);
    }

    #[test]
    fn batch_determinism_across_256_agents() {
        let mut map = InfluenceMap2D::new(64, 64, 1.0, Vec2::ZERO);
        map.stamp_gaussian(InfluenceChannel::Threat, Vec2::new(20.5, 20.5), 10.0, 1.0);
        map.stamp_gaussian(InfluenceChannel::Cover, Vec2::new(14.5, 22.5), 8.0, 0.9);
        map.stamp_gaussian(InfluenceChannel::Shelter, Vec2::new(48.5, 48.5), 12.0, 1.0);
        map.stamp_gaussian(
            InfluenceChannel::SoundStimulus,
            Vec2::new(36.5, 18.5),
            9.0,
            0.85,
        );

        let make_agents = || -> Vec<AthenaAgentState> {
            (0..256_u64)
                .map(|i| {
                    let x = ((i * 17) % 60) as f32 + 1.5;
                    let y = ((i * 29) % 60) as f32 + 1.5;
                    let mut a = AthenaAgentState::new(EntityId(i + 1), Vec2::new(x, y));
                    a.health_ratio = 0.15 + ((i % 10) as f32) * 0.085;
                    a.courage = 0.10 + (((i / 10) % 10) as f32) * 0.09;
                    a.goal_commit_ticks = (i % 6) as u32;
                    a
                })
                .collect()
        };

        let planner = AthenaBatchPlanner::default();
        let weather = AthenaWeatherContext {
            fog_density: 0.25,
            precipitation_intensity: 0.60,
            wind_speed_mps: 14.0,
            ambient_lux: 1_200.0,
            surface_wetness: 0.5,
        };

        let mut run_a = make_agents();
        let mut run_b = make_agents();

        let mut last_a = None;
        let mut last_b = None;
        for tick in 1..=8 {
            last_a = Some(planner.evaluate_batch(tick, &mut run_a, &map, &weather));
            last_b = Some(planner.evaluate_batch(tick, &mut run_b, &map, &weather));
        }

        let batch_a = last_a.unwrap();
        let batch_b = last_b.unwrap();
        assert_eq!(batch_a.decisions.len(), 256);
        assert_eq!(batch_a.digest_fnv1a, batch_b.digest_fnv1a);
        assert_eq!(batch_a.decisions, batch_b.decisions);

        // Perturbing one agent must produce a different canonical digest.
        let mut run_c = make_agents();
        run_c[128].health_ratio = 0.01;
        run_c[128].courage = 0.01;
        run_c[128].position = Vec2::new(20.5, 20.5);
        let mut last_c = None;
        for tick in 1..=8 {
            last_c = Some(planner.evaluate_batch(tick, &mut run_c, &map, &weather));
        }
        assert_ne!(batch_a.digest_fnv1a, last_c.unwrap().digest_fnv1a);
    }

    #[test]
    fn zero_thrash_hysteresis_under_oscillating_stimuli() {
        let planner = AthenaBatchPlanner::default();
        let weather = AthenaWeatherContext::default();
        let mut agents = [AthenaAgentState::new(EntityId(77), Vec2::new(16.5, 16.5))];
        agents[0].goal_commit_ticks = 5;

        // First establish a clear Investigate goal via sound stimulus.
        let mut map = InfluenceMap2D::new(32, 32, 1.0, Vec2::ZERO);
        map.stamp_gaussian(
            InfluenceChannel::SoundStimulus,
            Vec2::new(16.5, 16.5),
            4.0,
            0.9,
        );
        let init = planner.evaluate_batch(1, &mut agents, &map, &weather);
        assert_eq!(init.decisions[0].selected_goal, AthenaGoal::Investigate);

        // Oscillate sound strength mildly around the Patrol/Investigate boundary for 40 ticks.
        let mut switches = 0_u32;
        for tick in 2..=41 {
            map.clear_channel(InfluenceChannel::SoundStimulus);
            let strength = if tick % 2 == 0 { 0.42 } else { 0.56 };
            map.stamp_gaussian(
                InfluenceChannel::SoundStimulus,
                Vec2::new(16.5, 16.5),
                4.0,
                strength,
            );
            let batch = planner.evaluate_batch(tick, &mut agents, &map, &weather);
            if batch.decisions[0].switched {
                switches += 1;
            }
        }
        assert_eq!(
            switches, 0,
            "hysteresis should prevent goal thrashing under oscillating stimuli"
        );
    }

    #[test]
    fn sound_investigation_masked_by_storm_noise() {
        let mut map = InfluenceMap2D::new(32, 32, 1.0, Vec2::ZERO);
        map.stamp_gaussian(
            InfluenceChannel::SoundStimulus,
            Vec2::new(18.5, 16.5),
            6.0,
            0.95,
        );

        let planner = AthenaBatchPlanner::default();

        // Calm weather: agent hears sound and investigates toward +X.
        let mut calm_agent = [AthenaAgentState::new(EntityId(90), Vec2::new(16.5, 16.5))];
        calm_agent[0].goal_commit_ticks = 5;
        let calm = AthenaWeatherContext::default();
        let b_calm = planner.evaluate_batch(1, &mut calm_agent, &map, &calm);
        assert_eq!(b_calm.decisions[0].selected_goal, AthenaGoal::Investigate);
        assert!(b_calm.decisions[0].desired_move_dir.x > 0.8);

        // Heavy storm (while already under shelter so SeekShelter doesn't win): storm masks sound.
        let mut storm_agent = [AthenaAgentState::new(EntityId(91), Vec2::new(16.5, 16.5))];
        storm_agent[0].goal_commit_ticks = 5;
        storm_agent[0].is_under_shelter = true;
        let storm = AthenaWeatherContext {
            fog_density: 0.3,
            precipitation_intensity: 0.95,
            wind_speed_mps: 28.0,
            ambient_lux: 100.0,
            surface_wetness: 0.9,
        };
        let b_storm = planner.evaluate_batch(1, &mut storm_agent, &map, &storm);
        assert_ne!(
            b_storm.decisions[0].selected_goal,
            AthenaGoal::Investigate,
            "storm wind/rain should mask moderate sound stimulus"
        );
    }

    #[test]
    #[ignore]
    fn bench_influence_diffuse_baseline_b0() {
        use std::hint::black_box;
        use std::time::Instant;

        let cfg = InfluenceTickConfig::default();
        for &dim in &[64_usize, 128, 256] {
            let mut map = InfluenceMap2D::new(dim, dim, 1.0, Vec2::ZERO);
            for k in 0..8 {
                let cx = ((k * 37 + 11) % dim) as f32 + 0.5;
                let cy = ((k * 53 + 17) % dim) as f32 + 0.5;
                map.stamp_gaussian(InfluenceChannel::Threat, Vec2::new(cx, cy), 8.0, 1.0);
                map.stamp_gaussian(InfluenceChannel::FootTraffic, Vec2::new(cy, cx), 6.0, 0.8);
                map.stamp_gaussian(InfluenceChannel::SoundStimulus, Vec2::new(cx, cx), 10.0, 0.9);
            }
            let init_map = map.clone();
            let iters = match dim {
                64 => 200,
                128 => 80,
                _ => 25,
            };

            let mut single_times = Vec::with_capacity(iters);
            let mut all_times = Vec::with_capacity(iters);
            let mut m = init_map.clone();
            for _ in 0..iters {
                let t0 = Instant::now();
                m.diffuse_and_decay(
                    black_box(InfluenceChannel::Threat),
                    black_box(0.18),
                    black_box(0.35),
                    black_box(1.0 / 60.0),
                );
                single_times.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let digest_single = m.digest_fnv1a();

            let mut m2 = init_map.clone();
            for _ in 0..iters {
                let t0 = Instant::now();
                m2.step_all(black_box(&cfg), black_box(1.0 / 60.0));
                all_times.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let digest_all = m2.digest_fnv1a();

            single_times.sort_by(|a, b| a.total_cmp(b));
            all_times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "AFTER InfluenceMap {dim:3}x{dim:<3} | diffuse_1ch p50={:8.2} us (min={:8.2}) | step_all p50={:8.2} us (min={:8.2}) | dig={digest_single:#018x}/{digest_all:#018x}",
                single_times[iters / 2],
                single_times[0],
                all_times[iters / 2],
                all_times[0],
            );
        }
    }

    #[test]
    fn influence_diffuse_exact_parity_across_dimensions_and_decay_only() {
        let b0_diffuse =
            |src: &[f32], w: usize, h: usize, rate: f32, decay_factor: f32| -> Vec<f32> {
                let mut next = vec![0.0_f32; w * h];
                for gy in 0..h {
                    let row = gy * w;
                    for gx in 0..w {
                        let idx = row + gx;
                        let center = src[idx];
                        let diffused = if rate > 0.0 {
                            let mut sum = 0.0_f32;
                            let mut neighbors = 0_u32;
                            if gx > 0 {
                                sum += src[idx - 1];
                                neighbors += 1;
                            }
                            if gx + 1 < w {
                                sum += src[idx + 1];
                                neighbors += 1;
                            }
                            if gy > 0 {
                                sum += src[idx - w];
                                neighbors += 1;
                            }
                            if gy + 1 < h {
                                sum += src[idx + w];
                                neighbors += 1;
                            }
                            if neighbors > 0 {
                                let avg = sum / (neighbors as f32);
                                center + rate * (avg - center)
                            } else {
                                center
                            }
                        } else {
                            center
                        };
                        let decayed = diffused * decay_factor;
                        next[idx] = if decayed > 1e-7 { decayed } else { 0.0 };
                    }
                }
                next
            };

        for &(w, h) in &[(1, 1), (1, 5), (5, 1), (2, 2), (3, 3), (17, 23), (64, 64)] {
            let mut map = InfluenceMap2D::new(w, h, 1.0, Vec2::ZERO);
            for gy in 0..h {
                for gx in 0..w {
                    let v = (((gx * 13 + gy * 29 + 7) % 100) as f32) * 0.01;
                    map.set_cell(InfluenceChannel::Threat, gx, gy, v);
                    map.set_cell(InfluenceChannel::FootTraffic, gx, gy, v * 0.7);
                }
            }

            // Diffuse + decay
            let expected_threat = b0_diffuse(
                map.channel_slice(InfluenceChannel::Threat),
                w,
                h,
                0.24,
                (-0.45_f32 * (1.0 / 30.0)).exp(),
            );
            map.diffuse_and_decay(InfluenceChannel::Threat, 0.24, 0.45, 1.0 / 30.0);
            assert_eq!(
                map.channel_slice(InfluenceChannel::Threat),
                expected_threat.as_slice(),
                "diffuse_and_decay parity mismatch on {w}x{h}"
            );

            // Decay-only (rate = 0.0)
            let expected_foot = b0_diffuse(
                map.channel_slice(InfluenceChannel::FootTraffic),
                w,
                h,
                0.0,
                (-0.80_f32 * 0.25).exp(),
            );
            map.diffuse_and_decay(InfluenceChannel::FootTraffic, 0.0, 0.80, 0.25);
            assert_eq!(
                map.channel_slice(InfluenceChannel::FootTraffic),
                expected_foot.as_slice(),
                "decay-only parity mismatch on {w}x{h}"
            );
        }
    }
}
