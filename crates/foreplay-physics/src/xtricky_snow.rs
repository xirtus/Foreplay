//! X-Tricky Dynamic Snow Deformation, Weather & Powder Carving (`foreplay-physics::xtricky_snow`).
//!
//! Clean-room `MPL-2.0` 120 Hz deterministic snowpack & SSX/X-Tricky alpine snowboarding module:
//! - [`SnowpackField`]: 2D heightfield (`width x height`) tracking per-cell `base_elevation_m`,
//!   `snow_depth_m`, `compaction` (`0.0` = fresh powder -> `1.0` = packed ice), and `drift_bias`.
//!   - [`SnowpackField::step_weather`]: accumulates fresh powder, mass-conservingly redistributes
//!     wind-drifted snow into ridges/banks, and models melt/freeze compaction transitions across `0°C`.
//!   - [`SnowpackField::carve_trench`]: physically depresses snow depth along the carve path,
//!     pushes displaced snow into raised side berms (mass-conserving), increases trough compaction,
//!     and emits [`SnowSprayPlume`] rooster-tail bursts proportional to `speed * edge_bite * fresh_powder_depth`.
//! - [`XTrickyBoardController`]: 120 Hz arcade-authentic snowboard physics with edge carving,
//!   powder float vs. icy slip, carving speed conservation, crouch-charge pop for big air,
//!   air tricks (`Spin`, `Flip`, `IndyGrab`, `MethodGrab`, `TailPress`, `UberTricky`),
//!   boost-meter & **TRICKY / UBER** multiplier tiers, clean-landing vs. wipeout-tumble detection,
//!   and deterministic FNV-1a state digest.
//!
//! Coordinate convention (matching `foreplay-physics` & Godot 4 / Bevy):
//! `-Z` forward (downhill), `+X` right, `+Y` up.

pub mod aggregate;
pub mod ice_support;
pub mod seasonal;

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_HYDRO, DIRTY_MECH, DIRTY_SEMANTIC, FieldCellCoord, ResponseCardGpu128,
    ResponseCardId, ResponseEnv, ResponseEvaluation, WorldField, WorldFieldCell32,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Fixed simulation step rate reference (`120 Hz`).
pub const XTRICKY_FIXED_DT: f32 = 1.0 / 120.0;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_u32(hash: &mut u64, value: u32) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_f32(hash: &mut u64, value: f32) {
    let canonical = if value == 0.0 { 0.0_f32 } else { value };
    fnv1a_u32(hash, canonical.to_bits());
}

#[inline]
fn fnv1a_vec3(hash: &mut u64, v: Vec3) {
    fnv1a_f32(hash, v.x);
    fnv1a_f32(hash, v.y);
    fnv1a_f32(hash, v.z);
}

#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + PI).rem_euclid(TAU) - PI
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn clamped_axis_window(
    center: f32,
    search_cells: f64,
    len: usize,
) -> Option<std::ops::RangeInclusive<usize>> {
    if len == 0 || !center.is_finite() || !search_cells.is_finite() || search_cells < 0.0 {
        return None;
    }
    let max_idx = (len - 1) as f64;
    let lo = f64::from(center).floor() - search_cells;
    let hi = f64::from(center).ceil() + search_cells;
    if !lo.is_finite() || !hi.is_finite() || hi < 0.0 || lo > max_idx {
        return None;
    }
    let min_i = lo.clamp(0.0, max_idx) as usize;
    let max_i = hi.clamp(0.0, max_idx) as usize;
    (min_i <= max_i).then_some(min_i..=max_i)
}

// ============================================================================
// 1. Dynamic Deformable Snowpack (`SnowpackField`)
// ============================================================================

/// Per-cell state in a [`SnowpackField`] 2D heightfield.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SnowCell {
    /// Underlying bedrock / mountain terrain elevation (`m`).
    pub base_elevation_m: f32,
    /// Dynamic deformable snow layer thickness above bedrock (`m`, `>= 0.0`).
    pub snow_depth_m: f32,
    /// Snow compaction (`0.0` = fresh powder -> `1.0` = packed ice).
    pub compaction: f32,
    /// Local terrain shelter/exposure bias (`-1.0` = wind-scoured crest, `+1.0` = drift-trapping bank).
    pub drift_bias: f32,
}

impl Default for SnowCell {
    fn default() -> Self {
        Self {
            base_elevation_m: 0.0,
            snow_depth_m: 0.5,
            compaction: 0.1,
            drift_bias: 0.0,
        }
    }
}

/// Interpolated surface and snowpack sample at a world `(x, z)` coordinate.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SnowSample {
    /// Combined `base_elevation_m + snow_depth_m` surface height (`m`).
    pub surface_y: f32,
    /// Surface normal in world space.
    pub normal: Vec3,
    /// Local snow depth (`m`).
    pub snow_depth_m: f32,
    /// Local compaction (`0.0` = fresh powder -> `1.0` = packed ice).
    pub compaction: f32,
    /// Local drift bias (`-1.0..=1.0`).
    pub drift_bias: f32,
}

/// Rooster-tail snow spray burst emitted when carving through snow.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SnowSprayPlume {
    /// World-space emission origin at the carving board edge.
    pub origin: Vec3,
    /// Initial plume ejection velocity (`m/s`).
    pub velocity: Vec3,
    /// Normalized-or-higher intensity (`speed * edge_bite * fresh_powder_depth`).
    pub intensity: f32,
    /// Suggested particle burst count for VFX consumers.
    pub particle_count: u32,
    /// Fresh powder fraction (`1.0 - compaction`), `0.0` = ice chips, `1.0` = fine powder cloud.
    pub powder_ratio: f32,
    /// Estimated peak rooster-tail plume height (`m`).
    pub plume_height_m: f32,
}

/// 2D deformable snowpack heightfield supporting weather evolution and mass-conserving carving.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SnowpackField {
    /// Grid columns along `+X`.
    pub width: usize,
    /// Grid rows along `+Z`.
    pub height: usize,
    /// Horizontal spacing between adjacent grid cells (`m`).
    pub cell_size_m: f32,
    /// World X coordinate of cell `(0, 0)`.
    pub origin_x: f32,
    /// World Z coordinate of cell `(0, 0)`.
    pub origin_z: f32,
    /// Row-major (`z * width + x`) cell storage.
    pub cells: Vec<SnowCell>,
    /// Previous weather step ambient temperature (`°C`) for `0°C` melt/freeze crossing detection.
    pub last_temp_c: f32,
    /// Accumulated meltwater refreeze index for telemetry/testing.
    pub freeze_thaw_cycles: u32,
}

impl SnowpackField {
    /// Construct a flat snowpack centered around world `(0, 0)` with uniform depth and fresh powder.
    #[must_use]
    pub fn new(width: usize, height: usize, cell_size_m: f32, initial_depth_m: f32) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let cs = cell_size_m.max(0.05);
        let depth = initial_depth_m.max(0.0);
        let origin_x = -0.5 * (w as f32 - 1.0) * cs;
        let origin_z = -0.5 * (h as f32 - 1.0) * cs;
        let cells = vec![
            SnowCell {
                base_elevation_m: 0.0,
                snow_depth_m: depth,
                compaction: 0.08,
                drift_bias: 0.0,
            };
            w * h
        ];
        Self {
            width: w,
            height: h,
            cell_size_m: cs,
            origin_x,
            origin_z,
            cells,
            last_temp_c: -4.0,
            freeze_thaw_cycles: 0,
        }
    }

    /// Construct an alpine mountain slope descending along `-Z` (forward) with subtle lateral banks
    /// and varied `drift_bias` ridges.
    #[must_use]
    pub fn alpine_slope(
        width: usize,
        height: usize,
        cell_size_m: f32,
        slope_rad: f32,
        initial_depth_m: f32,
    ) -> Self {
        let mut field = Self::new(width, height, cell_size_m, initial_depth_m);
        // Position the grid so Z=0 is near the top of the run and -Z descends downhill.
        field.origin_z = -((field.height as f32 - 4.0) * field.cell_size_m);
        let tan_slope = slope_rad.clamp(0.0, 0.85).tan();

        for gz in 0..field.height {
            let wz = field.origin_z + gz as f32 * field.cell_size_m;
            for gx in 0..field.width {
                let wx = field.origin_x + gx as f32 * field.cell_size_m;
                // Higher elevation at larger +Z, descending toward -Z.
                let base_y = (wz - field.origin_z) * tan_slope;
                // Gentle deterministic drift bias bands for natural wind ridges.
                let drift = ((wx * 0.18).sin() * (wz * 0.11).cos()).clamp(-1.0, 1.0);
                let idx = gz * field.width + gx;
                field.cells[idx].base_elevation_m = base_y;
                field.cells[idx].drift_bias = drift;
            }
        }
        field
    }

    /// Row-major index for valid `(gx, gz)` cell coordinates.
    #[inline]
    #[must_use]
    pub fn cell_index(&self, gx: usize, gz: usize) -> Option<usize> {
        if gx < self.width && gz < self.height {
            Some(gz * self.width + gx)
        } else {
            None
        }
    }

    /// Read a cell at `(gx, gz)`.
    #[inline]
    #[must_use]
    pub fn cell(&self, gx: usize, gz: usize) -> Option<&SnowCell> {
        self.cell_index(gx, gz).map(|i| &self.cells[i])
    }

    /// Mutable access to a cell at `(gx, gz)`.
    #[inline]
    pub fn cell_mut(&mut self, gx: usize, gz: usize) -> Option<&mut SnowCell> {
        self.cell_index(gx, gz).map(|i| &mut self.cells[i])
    }

    /// Convert world `(x, z)` into continuous grid coordinates `(fx, fz)`.
    #[inline]
    #[must_use]
    pub fn world_to_grid(&self, world_x: f32, world_z: f32) -> (f32, f32) {
        (
            (world_x - self.origin_x) / self.cell_size_m,
            (world_z - self.origin_z) / self.cell_size_m,
        )
    }

    /// Convert grid `(gx, gz)` to world `(x, z)`.
    #[inline]
    #[must_use]
    pub fn grid_to_world(&self, gx: usize, gz: usize) -> (f32, f32) {
        (
            self.origin_x + gx as f32 * self.cell_size_m,
            self.origin_z + gz as f32 * self.cell_size_m,
        )
    }

    /// Total snow volume (`m^3`) across the entire heightfield.
    #[must_use]
    pub fn total_snow_volume(&self) -> f32 {
        let cell_area = self.cell_size_m * self.cell_size_m;
        let sum_depth: f64 = self.cells.iter().map(|c| f64::from(c.snow_depth_m)).sum();
        (sum_depth * f64::from(cell_area)) as f32
    }

    /// Mean snow compaction across all cells (`0.0..=1.0`).
    #[must_use]
    pub fn average_compaction(&self) -> f32 {
        if self.cells.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.cells.iter().map(|c| f64::from(c.compaction)).sum();
        (sum / self.cells.len() as f64) as f32
    }

    #[inline]
    fn has_valid_grid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.cell_size_m.is_finite()
            && self.cell_size_m > 0.0
            && self.origin_x.is_finite()
            && self.origin_z.is_finite()
            && self
                .width
                .checked_mul(self.height)
                .is_some_and(|n| self.cells.len() >= n)
    }

    #[inline]
    fn bilinear_coords(
        &self,
        world_x: f32,
        world_z: f32,
    ) -> Option<(usize, usize, usize, usize, f32, f32)> {
        if !self.has_valid_grid() || !world_x.is_finite() || !world_z.is_finite() {
            return None;
        }
        let (fx, fz) = self.world_to_grid(world_x, world_z);
        if !fx.is_finite() || !fz.is_finite() {
            return None;
        }
        let max_x = (self.width - 1) as f32;
        let max_z = (self.height - 1) as f32;
        let cx = fx.clamp(0.0, max_x);
        let cz = fz.clamp(0.0, max_z);

        let x0 = (cx.floor() as usize).min(self.width - 1);
        let z0 = (cz.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = cx - x0 as f32;
        let tz = cz - z0 as f32;
        Some((x0, z0, x1, z1, tx, tz))
    }

    /// Compute a bounds-safe inclusive `(gx_range, gz_range)` cell window centered at continuous
    /// grid coordinates `(center_fx, center_fz)` with world-space search radius `radius_m`.
    /// Returns `None` for invalid grids, non-finite inputs, or disjoint windows.
    #[inline]
    fn clamped_grid_window(
        &self,
        center_fx: f32,
        center_fz: f32,
        radius_m: f32,
    ) -> Option<(
        std::ops::RangeInclusive<usize>,
        std::ops::RangeInclusive<usize>,
    )> {
        if !self.has_valid_grid()
            || !center_fx.is_finite()
            || !center_fz.is_finite()
            || !radius_m.is_finite()
            || radius_m < 0.0
        {
            return None;
        }
        // Compute window bounds in f64 before casting to usize so negative/huge coordinates and
        // extreme radius/cell_size ratios can never overflow isize or wrap to usize::MAX.
        let search_cells = (f64::from(radius_m) / f64::from(self.cell_size_m)).ceil() + 1.0;
        let gx_range = clamped_axis_window(center_fx, search_cells, self.width)?;
        let gz_range = clamped_axis_window(center_fz, search_cells, self.height)?;
        Some((gx_range, gz_range))
    }

    /// Bilinearly sample total surface elevation (`base_elevation_m + snow_depth_m`) at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_height(&self, world_x: f32, world_z: f32) -> f32 {
        let Some((x0, z0, x1, z1, tx, tz)) = self.bilinear_coords(world_x, world_z) else {
            return 0.0;
        };

        let h00 = self.cell_surface_y(x0, z0);
        let h10 = self.cell_surface_y(x1, z0);
        let h01 = self.cell_surface_y(x0, z1);
        let h11 = self.cell_surface_y(x1, z1);

        let hx0 = lerp(h00, h10, tx);
        let hx1 = lerp(h01, h11, tx);
        lerp(hx0, hx1, tz)
    }

    #[inline]
    fn cell_surface_y(&self, gx: usize, gz: usize) -> f32 {
        let c = &self.cells[gz * self.width + gx];
        c.base_elevation_m + c.snow_depth_m
    }

    /// Sample world-space surface normal via central finite differences.
    #[must_use]
    pub fn sample_normal(&self, world_x: f32, world_z: f32) -> Vec3 {
        if !self.has_valid_grid() || !world_x.is_finite() || !world_z.is_finite() {
            return Vec3::Y;
        }
        let eps = self.cell_size_m * 0.5;
        let hl = self.sample_height(world_x - eps, world_z);
        let hr = self.sample_height(world_x + eps, world_z);
        let hd = self.sample_height(world_x, world_z - eps);
        let hu = self.sample_height(world_x, world_z + eps);
        let dx = (hr - hl) / (2.0 * eps);
        let dz = (hu - hd) / (2.0 * eps);
        Vec3::new(-dx, 1.0, -dz).normalize_or_zero()
    }

    /// Sample full interpolated snowpack state at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_snow(&self, world_x: f32, world_z: f32) -> SnowSample {
        let Some((x0, z0, x1, z1, tx, tz)) = self.bilinear_coords(world_x, world_z) else {
            return SnowSample {
                surface_y: 0.0,
                normal: Vec3::Y,
                snow_depth_m: 0.0,
                compaction: 0.0,
                drift_bias: 0.0,
            };
        };

        let c00 = self.cells[z0 * self.width + x0];
        let c10 = self.cells[z0 * self.width + x1];
        let c01 = self.cells[z1 * self.width + x0];
        let c11 = self.cells[z1 * self.width + x1];

        let bilerp = |v00: f32, v10: f32, v01: f32, v11: f32| -> f32 {
            lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), tz)
        };

        let base_y = bilerp(
            c00.base_elevation_m,
            c10.base_elevation_m,
            c01.base_elevation_m,
            c11.base_elevation_m,
        );
        let snow_depth_m = bilerp(
            c00.snow_depth_m,
            c10.snow_depth_m,
            c01.snow_depth_m,
            c11.snow_depth_m,
        );
        let compaction = bilerp(
            c00.compaction,
            c10.compaction,
            c01.compaction,
            c11.compaction,
        )
        .clamp(0.0, 1.0);
        let drift_bias = bilerp(
            c00.drift_bias,
            c10.drift_bias,
            c01.drift_bias,
            c11.drift_bias,
        )
        .clamp(-1.0, 1.0);

        SnowSample {
            surface_y: base_y + snow_depth_m,
            normal: self.sample_normal(world_x, world_z),
            snow_depth_m,
            compaction,
            drift_bias,
        }
    }

    /// Advance dynamic snowpack weather by `dt` seconds:
    /// 1. Accumulates fresh powder when `snowfall_rate_mps > 0.0` and `temp_c <= 1.0`.
    /// 2. Redistributes loose snow along `wind_vec` into sheltered ridges/banks (`drift_bias`),
    ///    strictly conserving snow mass across interior transfers.
    /// 3. Models melt above `0°C` and refreeze/crust hardening when temperature crosses below `0°C`.
    pub fn step_weather(&mut self, dt: f32, snowfall_rate_mps: f32, wind_vec: Vec2, temp_c: f32) {
        if dt <= 0.0 || !dt.is_finite() || !temp_c.is_finite() || !snowfall_rate_mps.is_finite() {
            return;
        }
        let wind_x = if wind_vec.x.is_finite() {
            wind_vec.x
        } else {
            0.0
        };
        let wind_z = if wind_vec.y.is_finite() {
            wind_vec.y
        } else {
            0.0
        };
        let wind = Vec2::new(wind_x, wind_z);

        // 1. Fresh powder accumulation
        if snowfall_rate_mps > 0.0 && temp_c <= 1.0 {
            let cold_factor = if temp_c <= 0.0 {
                1.0
            } else {
                (1.0 - temp_c).clamp(0.0, 1.0)
            };
            let fresh_compaction = if temp_c < -5.0 { 0.04 } else { 0.10 };
            for cell in &mut self.cells {
                let shelter_mult = (1.0 + 0.25 * cell.drift_bias).clamp(0.5, 1.5);
                let added = snowfall_rate_mps * dt * cold_factor * shelter_mult;
                if added > 0.0 {
                    let old_d = cell.snow_depth_m;
                    let new_d = old_d + added;
                    cell.compaction = ((old_d * cell.compaction + added * fresh_compaction)
                        / new_d.max(1e-6))
                    .clamp(0.0, 1.0);
                    cell.snow_depth_m = new_d;
                }
            }
        }

        // 2. Mass-conserving wind-drift redistribution into ridges/banks
        let wind_speed = wind.length();
        if wind_speed > 0.25 && self.has_valid_grid() {
            let wind_dir = wind / wind_speed;
            let step_x = wind_dir.x.round() as isize;
            let step_z = wind_dir.y.round() as isize;
            if step_x != 0 || step_z != 0 {
                let n = self.width * self.height;
                let mut delta_depth = vec![0.0_f32; n];
                let mut incoming_compaction_weighted = vec![0.0_f32; n];

                // Transport rate scales with wind speed and cell_size.
                let base_transport = (wind_speed * 0.04 * dt / self.cell_size_m).clamp(0.0, 0.35);

                for gz in 0..self.height {
                    for gx in 0..self.width {
                        let Some(nx) = gx.checked_add_signed(step_x).filter(|&x| x < self.width)
                        else {
                            continue;
                        };
                        let Some(nz) = gz.checked_add_signed(step_z).filter(|&z| z < self.height)
                        else {
                            continue;
                        };
                        let src_idx = gz * self.width + gx;
                        let dst_idx = nz * self.width + nx;

                        let src = self.cells[src_idx];
                        let dst = self.cells[dst_idx];
                        if src.snow_depth_m <= 1e-4 {
                            continue;
                        }

                        // Loose powder drifts easily; packed ice barely drifts.
                        let mobility = (1.0 - src.compaction).powi(2);
                        // Exposed cells (negative drift_bias) erode more; sheltered banks
                        // (positive drift_bias at destination) trap more snow.
                        let exposure = (1.0 - 0.45 * src.drift_bias).clamp(0.25, 1.6);
                        let trap = (1.0 + 0.55 * dst.drift_bias).clamp(0.35, 1.8);
                        // Also respect height gradient slightly so ridges don't grow unboundedly.
                        let height_diff = (src.base_elevation_m + src.snow_depth_m)
                            - (dst.base_elevation_m + dst.snow_depth_m);
                        let slope_assist = (1.0 + 0.15 * height_diff).clamp(0.4, 1.6);

                        let frac = (base_transport * mobility * exposure * trap * slope_assist)
                            .clamp(0.0, 0.45);
                        let moved = src.snow_depth_m * frac;
                        if moved > 0.0 {
                            delta_depth[src_idx] -= moved;
                            delta_depth[dst_idx] += moved;
                            incoming_compaction_weighted[dst_idx] +=
                                moved * (src.compaction * 0.85);
                        }
                    }
                }

                for i in 0..n {
                    let cell = &mut self.cells[i];
                    let old_d = cell.snow_depth_m;
                    let new_d = (old_d + delta_depth[i]).max(0.0);
                    if delta_depth[i] > 0.0 && new_d > 1e-6 {
                        let kept_d = old_d.max(0.0);
                        cell.compaction =
                            ((kept_d * cell.compaction + incoming_compaction_weighted[i]) / new_d)
                                .clamp(0.0, 1.0);
                    }
                    cell.snow_depth_m = new_d;
                }
            }
        }

        // 3. Melt / freeze compaction transitions across 0°C
        let crossed_freezing_down = self.last_temp_c > 0.0 && temp_c <= 0.0;
        if crossed_freezing_down {
            self.freeze_thaw_cycles = self.freeze_thaw_cycles.saturating_add(1);
        }

        if temp_c > 0.0 {
            // Melting: depth decreases, remaining snow becomes wetter/slushier (~0.58 ceiling).
            let melt_rate_mps = 0.0025 * temp_c;
            let wet_compact_rate = (0.08 * temp_c * dt).clamp(0.0, 0.5);
            for cell in &mut self.cells {
                if cell.snow_depth_m > 0.0 {
                    cell.snow_depth_m = (cell.snow_depth_m - melt_rate_mps * dt).max(0.0);
                    cell.compaction = (cell.compaction
                        + wet_compact_rate * (0.58 - cell.compaction).max(0.0))
                    .clamp(0.0, 1.0);
                }
            }
        } else {
            // Below freezing: refreezing wet/compacted snow forms hard ice crust.
            let freeze_intensity = (-temp_c).clamp(0.5, 25.0);
            for cell in &mut self.cells {
                if cell.snow_depth_m <= 1e-4 {
                    continue;
                }
                if crossed_freezing_down && cell.compaction > 0.25 {
                    // Rapid meltwater crust refreeze across 0°C.
                    cell.compaction =
                        (cell.compaction + 0.55 * (1.0 - cell.compaction)).clamp(0.0, 1.0);
                } else if cell.compaction > 0.45 {
                    // Cold sintering hardens already-packed snow toward ice.
                    let sinter = (0.015 * freeze_intensity * dt).clamp(0.0, 0.25);
                    cell.compaction =
                        (cell.compaction + sinter * (1.0 - cell.compaction)).clamp(0.0, 1.0);
                }
            }
        }

        self.last_temp_c = temp_c;
    }

    /// Physically depress snow depth along a carve footprint centered at `(world_x, world_z)`,
    /// push displaced snow mass-conservingly into raised side berms, increase compaction in the
    /// trough, and emit a [`SnowSprayPlume`] rooster-tail burst proportional to
    /// `speed * edge_bite * fresh_powder_depth`.
    pub fn carve_trench(
        &mut self,
        world_x: f32,
        world_z: f32,
        width_m: f32,
        pressure: f32,
        vel: Vec3,
    ) -> Option<SnowSprayPlume> {
        if !self.has_valid_grid()
            || !world_x.is_finite()
            || !world_z.is_finite()
            || !width_m.is_finite()
            || !pressure.is_finite()
            || !vel.is_finite()
        {
            return None;
        }
        let pressure_clamped = pressure.clamp(0.0, 2.0);
        if pressure_clamped <= 1e-4 || width_m <= 1e-4 {
            return None;
        }

        let half_width = (width_m * 0.5).max(self.cell_size_m * 0.55);
        let berm_outer = half_width + self.cell_size_m.max(width_m * 0.65);
        let along_radius = (width_m * 0.75).max(self.cell_size_m * 0.75);

        let vel_xz = Vec2::new(vel.x, vel.z);
        let horiz_speed = vel_xz.length();
        let dir_xz = if horiz_speed > 1e-4 {
            vel_xz / horiz_speed
        } else {
            Vec2::new(0.0, -1.0)
        };
        let side_xz = Vec2::new(-dir_xz.y, dir_xz.x);

        let (center_fx, center_fz) = self.world_to_grid(world_x, world_z);
        let (gx_range, gz_range) =
            self.clamped_grid_window(center_fx, center_fz, berm_outer.max(along_radius))?;

        // Collect trough candidates and berm candidates separately so we can guarantee exact mass conservation.
        let mut trough_cells: Vec<(usize, f32)> = Vec::new();
        let mut berm_cells: Vec<(usize, f32)> = Vec::new();

        for gz in gz_range {
            for gx in gx_range.clone() {
                let (wx, wz) = self.grid_to_world(gx, gz);
                let rel = Vec2::new(wx - world_x, wz - world_z);
                let along = rel.dot(dir_xz).abs();
                if along > along_radius {
                    continue;
                }
                let perp = rel.dot(side_xz).abs();
                let along_w = (1.0 - along / along_radius).clamp(0.0, 1.0);
                let idx = gz * self.width + gx;

                if perp <= half_width {
                    let perp_w = (1.0 - perp / half_width).clamp(0.0, 1.0);
                    let weight = (0.25 + 0.75 * perp_w) * (0.35 + 0.65 * along_w);
                    trough_cells.push((idx, weight));
                } else if perp <= berm_outer {
                    let t = (perp - half_width) / (berm_outer - half_width).max(1e-5);
                    // Bell-shaped berm ridge peaking just outside the trough wall.
                    let ridge_w = (1.0 - (2.0 * t - 1.0).abs()).clamp(0.15, 1.0);
                    let weight = ridge_w * (0.35 + 0.65 * along_w);
                    berm_cells.push((idx, weight));
                }
            }
        }

        // If no valid berm cells exist in bounds (e.g. carving outside grid), skip to preserve mass.
        let berm_weight_sum: f32 = berm_cells.iter().map(|&(_, w)| w).sum();
        if trough_cells.is_empty() || berm_weight_sum <= 1e-6 {
            return None;
        }

        let mut total_displaced_depth = 0.0_f64;
        let mut powder_depth_accum = 0.0_f32;
        let mut compaction_accum = 0.0_f32;
        let mut trough_count = 0_u32;

        for &(idx, weight) in &trough_cells {
            let cell = &mut self.cells[idx];
            if cell.snow_depth_m <= 1e-5 {
                continue;
            }
            let softness = 1.0 - 0.80 * cell.compaction;
            let fresh_powder_depth = cell.snow_depth_m * (1.0 - cell.compaction);
            powder_depth_accum += fresh_powder_depth;
            compaction_accum += cell.compaction;
            trough_count += 1;

            // Maximum depth carved per call scales with pressure, softness, and footprint weight.
            let carve_frac = (0.38 * pressure_clamped * softness * weight).clamp(0.0, 0.75);
            let removed = (cell.snow_depth_m * carve_frac).min(cell.snow_depth_m);
            cell.snow_depth_m -= removed;
            total_displaced_depth += f64::from(removed);

            // Trough floor gets compressed under the board edge.
            let compact_gain = (0.28 * pressure_clamped * weight).clamp(0.0, 0.65);
            cell.compaction =
                (cell.compaction + compact_gain * (1.0 - cell.compaction)).clamp(0.0, 1.0);
        }

        // Distribute displaced snow mass-conservingly into the flanking side berms.
        if total_displaced_depth > 0.0 {
            let inv_sum = 1.0 / f64::from(berm_weight_sum);
            for &(idx, weight) in &berm_cells {
                let added = (total_displaced_depth * f64::from(weight) * inv_sum) as f32;
                let cell = &mut self.cells[idx];
                let old_d = cell.snow_depth_m;
                let new_d = old_d + added;
                // Displaced berm snow is churned/fluffed relative to packed trough floor.
                let churned_compaction = (cell.compaction * 0.75).clamp(0.05, 0.65);
                if new_d > 1e-6 {
                    cell.compaction = ((old_d * cell.compaction + added * churned_compaction)
                        / new_d)
                        .clamp(0.0, 1.0);
                }
                cell.snow_depth_m = new_d;
            }
        }

        if trough_count == 0 {
            return None;
        }

        let avg_fresh_powder = powder_depth_accum / trough_count as f32;
        let avg_compaction = compaction_accum / trough_count as f32;
        let speed = vel.length();
        // Rooster-tail spray intensity proportional to speed * edge_bite(pressure) * fresh_powder_depth.
        let intensity = speed * pressure_clamped * avg_fresh_powder;
        if intensity <= 0.01 {
            return None;
        }

        let surface_y = self.sample_height(world_x, world_z);
        let spray_back = -Vec3::new(dir_xz.x, 0.0, dir_xz.y) * (speed * 0.35);
        let spray_side = Vec3::new(side_xz.x, 0.0, side_xz.y) * (speed * 0.25 * pressure_clamped);
        let spray_up = Vec3::Y * (1.5 + intensity * 1.1).clamp(1.5, 14.0);
        let plume_vel = spray_back + spray_side + spray_up;
        let plume_height_m = (plume_vel.y * plume_vel.y / (2.0 * 9.81)).clamp(0.1, 10.0);
        let particle_count = ((intensity * 28.0).round() as u32).clamp(4, 240);

        Some(SnowSprayPlume {
            origin: Vec3::new(world_x, surface_y + 0.05, world_z),
            velocity: plume_vel,
            intensity,
            particle_count,
            powder_ratio: (1.0 - avg_compaction).clamp(0.0, 1.0),
            plume_height_m,
        })
    }

    /// Deterministic FNV-1a 64-bit digest of the entire snowpack state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv1a_u64(&mut h, self.width as u64);
        fnv1a_u64(&mut h, self.height as u64);
        fnv1a_f32(&mut h, self.cell_size_m);
        fnv1a_f32(&mut h, self.origin_x);
        fnv1a_f32(&mut h, self.origin_z);
        fnv1a_f32(&mut h, self.last_temp_c);
        fnv1a_u32(&mut h, self.freeze_thaw_cycles);
        for cell in &self.cells {
            fnv1a_f32(&mut h, cell.base_elevation_m);
            fnv1a_f32(&mut h, cell.snow_depth_m);
            fnv1a_f32(&mut h, cell.compaction);
            fnv1a_f32(&mut h, cell.drift_bias);
        }
        h
    }

    /// Projects a [`SnowCell`] into a quantized `32 B` [`WorldFieldCell32`] encoding
    /// compaction, moisture, melt liquid_fraction, carved rut_depth, and `PowderSnow`/`WetSlush`
    /// palette selection.
    #[must_use]
    pub fn cell_to_world_field_cell(
        &self,
        cell: &SnowCell,
        reference_depth_m: f32,
    ) -> WorldFieldCell32 {
        let liquid_fraction = if self.last_temp_c > 0.0 {
            ((self.last_temp_c * 0.12).min(0.65) + cell.compaction * 0.25).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let moisture = (0.58 + 0.40 * liquid_fraction + 0.12 * cell.compaction).clamp(0.0, 1.0);
        let rut_depth_m = (reference_depth_m - cell.snow_depth_m).max(0.0);
        let card = if liquid_fraction >= 0.30 || self.last_temp_c > 0.5 {
            ResponseCardId::WetSlush
        } else {
            ResponseCardId::PowderSnow
        };
        let mut wf = WorldFieldCell32::with_card(card, self.last_temp_c);
        wf.set_compaction(cell.compaction);
        wf.set_looseness((1.0 - cell.compaction).clamp(0.0, 1.0));
        wf.set_moisture(moisture);
        wf.set_liquid_fraction(liquid_fraction);
        wf.set_rut_depth_m(rut_depth_m);
        wf.set_active_tier(if liquid_fraction > 0.05 || rut_depth_m > 1.0e-3 {
            ActiveTier::Hz30
        } else {
            ActiveTier::Hz15
        });
        wf.set_dirty_bits(DIRTY_HYDRO | DIRTY_MECH | DIRTY_SEMANTIC);
        wf
    }

    /// Synchronizes all snowpack cells within `[min_world_xz, max_world_xz]` into [`WorldField`]
    /// (`compaction`, `moisture`, `liquid_fraction`, `rut_depth_m`).
    pub fn update_world_field_region(
        &self,
        field: &mut WorldField,
        min_world_xz: Vec2,
        max_world_xz: Vec2,
        reference_depth_m: f32,
    ) -> usize {
        if !self.has_valid_grid() || !min_world_xz.is_finite() || !max_world_xz.is_finite() {
            return 0;
        }
        let lo = min_world_xz.min(max_world_xz);
        let hi = min_world_xz.max(max_world_xz);
        let mut updated = 0_usize;
        for gz in 0..self.height {
            for gx in 0..self.width {
                let (wx, wz) = self.grid_to_world(gx, gz);
                if wx < lo.x || wx > hi.x || wz < lo.y || wz > hi.y {
                    continue;
                }
                let cell = &self.cells[gz * self.width + gx];
                let coord: FieldCellCoord =
                    field.world_to_cell(Vec3::new(wx, cell.base_elevation_m, wz));
                let wf_cell = self.cell_to_world_field_cell(cell, reference_depth_m);
                field.set_cell(coord, wf_cell);
                updated += 1;
            }
        }
        updated
    }

    /// Synchronizes the entire [`SnowpackField`] into [`WorldField`].
    pub fn sync_to_world_field(&self, field: &mut WorldField, reference_depth_m: f32) -> usize {
        if !self.has_valid_grid() {
            return 0;
        }
        let (x0, z0) = self.grid_to_world(0, 0);
        let (x1, z1) = self.grid_to_world(self.width - 1, self.height - 1);
        self.update_world_field_region(
            field,
            Vec2::new(x0, z0),
            Vec2::new(x1, z1),
            reference_depth_m,
        )
    }

    /// Carves a trench at `(world_x, world_z)` and immediately propagates updated compaction,
    /// moisture, liquid_fraction, and rut_depth into [`WorldField`].
    #[allow(clippy::too_many_arguments)]
    pub fn carve_trench_into_world_field(
        &mut self,
        world_x: f32,
        world_z: f32,
        width_m: f32,
        pressure: f32,
        vel: Vec3,
        field: &mut WorldField,
        reference_depth_m: f32,
    ) -> Option<SnowSprayPlume> {
        let plume = self.carve_trench(world_x, world_z, width_m, pressure, vel);
        let pad = width_m.max(self.cell_size_m) * 1.5;
        self.update_world_field_region(
            field,
            Vec2::new(world_x - pad, world_z - pad),
            Vec2::new(world_x + pad, world_z + pad),
            reference_depth_m,
        );
        plume
    }

    /// Evaluates a CausalField [`ResponseCardGpu128`] at `(world_x, world_z)` using local snow
    /// compaction/moisture/melt state.
    #[must_use]
    pub fn evaluate_response_at(
        &self,
        world_x: f32,
        world_z: f32,
        card: &ResponseCardGpu128,
        env: &ResponseEnv,
    ) -> ResponseEvaluation {
        let sample = self.sample_snow(world_x, world_z);
        let synth = SnowCell {
            base_elevation_m: sample.surface_y - sample.snow_depth_m,
            snow_depth_m: sample.snow_depth_m,
            compaction: sample.compaction,
            drift_bias: sample.drift_bias,
        };
        let wf = self.cell_to_world_field_cell(&synth, sample.snow_depth_m);
        card.evaluate(&wf, env)
    }

    /// Pulls CausalField thermal/compaction evolution (e.g. `PhysTalkCommand::InjectHeat` or
    /// `WorldField::step` melt/crust sweeps) back into [`SnowpackField`].
    pub fn pull_from_world_field(&mut self, field: &WorldField) -> usize {
        if !self.has_valid_grid() {
            return 0;
        }
        let mut pulled = 0_usize;
        for gz in 0..self.height {
            for gx in 0..self.width {
                let (wx, wz) = self.grid_to_world(gx, gz);
                let idx = gz * self.width + gx;
                let base_y = self.cells[idx].base_elevation_m;
                let coord = field.world_to_cell(Vec3::new(wx, base_y, wz));
                if let Some(wf) = field.get_cell(coord) {
                    self.cells[idx].compaction = wf.compaction().clamp(0.0, 1.0);
                    let liq = wf.liquid_fraction();
                    if liq > 0.25 && self.cells[idx].snow_depth_m > 0.0 {
                        self.cells[idx].snow_depth_m =
                            (self.cells[idx].snow_depth_m * (1.0 - liq * 0.15)).max(0.0);
                    }
                    pulled += 1;
                }
            }
        }
        pulled
    }
}

// ============================================================================
// 2. X-Tricky Snowboard Physics & Uber-Trick System (`XTrickyBoardController`)
// ============================================================================

/// Tricks available in the X-Tricky trick/combo system.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum TrickKind {
    /// Horizontal 180°+ air spin.
    Spin,
    /// Forward or back 360° air flip.
    Flip,
    /// Classic Indy toe-edge grab.
    IndyGrab,
    /// Tweaked Method heel-edge grab.
    MethodGrab,
    /// Grounded tail-press butter/manual.
    TailPress,
    /// Signature high-tier Uber trick unlocked at TRICKY / UBER boost.
    UberTricky,
}

impl TrickKind {
    /// Base trick score before TRICKY/UBER multiplier.
    #[must_use]
    pub const fn base_points(self) -> u32 {
        match self {
            Self::Spin => 500,
            Self::Flip => 850,
            Self::IndyGrab => 600,
            Self::MethodGrab => 750,
            Self::TailPress => 250,
            Self::UberTricky => 2500,
        }
    }

    /// Boost meter fill awarded for performing this trick.
    #[must_use]
    pub const fn boost_fill(self) -> f32 {
        match self {
            Self::Spin => 0.16,
            Self::Flip => 0.24,
            Self::IndyGrab => 0.18,
            Self::MethodGrab => 0.22,
            Self::TailPress => 0.08,
            Self::UberTricky => 0.35,
        }
    }

    #[inline]
    const fn discriminant(self) -> u32 {
        match self {
            Self::Spin => 1,
            Self::Flip => 2,
            Self::IndyGrab => 3,
            Self::MethodGrab => 4,
            Self::TailPress => 5,
            Self::UberTricky => 6,
        }
    }
}

/// Active rider state phase.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum RiderPhase {
    /// Carving smoothly across the snowpack.
    Carving,
    /// Grounded and charging pop energy for big air.
    Crouching,
    /// Airborne and able to spin, flip, and perform grabs / Uber tricks.
    Airborne,
    /// Tumble recovery state following a misaligned wipeout landing.
    WipeoutTumble { recovery_timer_s: f32 },
}

impl RiderPhase {
    #[inline]
    const fn discriminant(self) -> u32 {
        match self {
            Self::Carving => 1,
            Self::Crouching => 2,
            Self::Airborne => 3,
            Self::WipeoutTumble { .. } => 4,
        }
    }
}

/// Boost & score multiplier tier driven by the boost meter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum TrickyTier {
    /// Standard speed and `1.0x` combo multiplier.
    #[default]
    Normal,
    /// **TRICKY** state (`1.75x` combo score, `1.35x` boost thrust).
    Tricky,
    /// **UBER** state (`3.0x` combo score, `1.75x` boost thrust, unlocks `UberTricky`).
    Uber,
}

impl TrickyTier {
    /// Score multiplier applied when banking combos.
    #[must_use]
    pub const fn score_multiplier(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Tricky => 1.75,
            Self::Uber => 3.0,
        }
    }

    /// Boost acceleration multiplier.
    #[must_use]
    pub const fn boost_multiplier(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Tricky => 1.35,
            Self::Uber => 1.75,
        }
    }

    #[inline]
    const fn discriminant(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Tricky => 1,
            Self::Uber => 2,
        }
    }
}

/// Landing evaluation emitted on the tick an airborne rider touches down.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum LandingOutcome {
    /// Rider did not land on this tick.
    #[default]
    None,
    /// Cleanly aligned landing: full combo banked + boost rewarded.
    Clean {
        combo_score: u32,
        boost_awarded: f32,
        alignment_error_rad: f32,
    },
    /// Borderline landing: half combo banked + minor speed scrub.
    Sloppy {
        combo_score: u32,
        speed_penalty: f32,
        alignment_error_rad: f32,
    },
    /// Caught an edge or landed inverted: combo lost + wipeout tumble triggered.
    Wipeout {
        lost_points: u32,
        alignment_error_rad: f32,
    },
}

/// Per-frame player control inputs for [`XTrickyBoardController`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BoardInput {
    /// Left/right carve steering on ground, or yaw spin in air (`-1.0..=1.0`, `+1.0` right).
    pub steer: f32,
    /// Forward/back tuck on ground, or flip torque in air (`-1.0..=1.0`, `+1.0` forward tuck/flip).
    pub pitch: f32,
    /// Hold on ground to charge crouch-pop; release to launch into big air.
    pub crouch_charge: bool,
    /// Burn boost meter for TRICKY/UBER speed surge.
    pub boost: bool,
    /// Optional trick button (`IndyGrab`, `MethodGrab`, `TailPress`, `UberTricky`, etc.).
    pub requested_trick: Option<TrickKind>,
}

/// Tunable arcade snowboard physics & trick feel parameters.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XTrickyFeelSpec {
    /// Gravity magnitude (`m/s^2`).
    pub gravity: f32,
    /// Maximum carving edge tilt angle (`rad`).
    pub max_edge_angle_rad: f32,
    /// Board edge steering turn rate (`rad/s`) at full carve.
    pub carve_turn_rate_rad_s: f32,
    /// Fraction of speed conserved through a clean edge carve (`0.0..=1.0`).
    pub carve_speed_conservation: f32,
    /// Powder float drag coefficient in deep fresh snow.
    pub powder_float_drag: f32,
    /// Icy surface lateral slip factor (`0.0` = rail grip, `1.0` = pure slip).
    pub ice_slip_factor: f32,
    /// Minimum pop impulse on quick tap (`m/s`).
    pub base_pop_impulse_mps: f32,
    /// Maximum pop impulse at full crouch charge (`m/s`).
    pub max_charged_pop_impulse_mps: f32,
    /// Crouch charge build rate (`1/s`).
    pub crouch_charge_rate: f32,
    /// Base air spin angular rate (`rad/s`).
    pub air_spin_rate_rad_s: f32,
    /// Base air flip angular rate (`rad/s`).
    pub air_flip_rate_rad_s: f32,
    /// Base boost acceleration (`m/s^2`).
    pub boost_accel_mps2: f32,
    /// Boost meter drain rate while boosting (`1/s`).
    pub boost_drain_rate: f32,
    /// Board width used when carving trenches in [`SnowpackField`] (`m`).
    pub board_width_m: f32,
    /// Max yaw alignment error (regular or switch) for a clean landing (`rad`).
    pub clean_landing_yaw_tol_rad: f32,
    /// Max pitch alignment error for a clean landing (`rad`).
    pub clean_landing_pitch_tol_rad: f32,
    /// Max yaw alignment error before triggering a wipeout (`rad`).
    pub wipeout_yaw_tol_rad: f32,
    /// Max pitch alignment error before triggering a wipeout (`rad`).
    pub wipeout_pitch_tol_rad: f32,
    /// Duration of wipeout tumble recovery (`s`).
    pub wipeout_recovery_s: f32,
}

impl Default for XTrickyFeelSpec {
    fn default() -> Self {
        Self {
            gravity: 11.5,
            max_edge_angle_rad: 1.10,
            carve_turn_rate_rad_s: 2.35,
            carve_speed_conservation: 0.96,
            powder_float_drag: 0.14,
            ice_slip_factor: 0.72,
            base_pop_impulse_mps: 7.5,
            max_charged_pop_impulse_mps: 14.5,
            crouch_charge_rate: 1.8,
            air_spin_rate_rad_s: 6.4,
            air_flip_rate_rad_s: 5.8,
            boost_accel_mps2: 14.0,
            boost_drain_rate: 0.28,
            board_width_m: 1.2,
            clean_landing_yaw_tol_rad: 0.52,
            clean_landing_pitch_tol_rad: 0.48,
            wipeout_yaw_tol_rad: 0.98,
            wipeout_pitch_tol_rad: 0.90,
            wipeout_recovery_s: 1.2,
        }
    }
}

/// Telemetry & output emitted each fixed-rate step by [`XTrickyBoardController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BoardStepOutput {
    pub phase: RiderPhase,
    pub tricky_tier: TrickyTier,
    pub speed_mps: f32,
    pub edge_angle_rad: f32,
    pub crouch_charge: f32,
    pub boost_meter: f32,
    pub score: u64,
    pub active_combo_points: u32,
    pub landing: LandingOutcome,
    pub spray_plume: Option<SnowSprayPlume>,
    pub state_digest: u64,
}

/// Deterministic 120 Hz SSX/X-Tricky snowboard physics & trick controller.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XTrickyBoardController {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Board heading yaw in radians (`0.0` faces `-Z` downhill; `+yaw` turns right toward `+X`).
    pub heading_yaw_rad: f32,
    /// Board pitch angle in radians (`0.0` flat on slope; full `TAU` = flip).
    pub pitch_rad: f32,
    /// Visual/carving board roll angle in radians.
    pub roll_rad: f32,
    /// Active carving edge angle in `[-max_edge_angle_rad, max_edge_angle_rad]`.
    pub edge_angle_rad: f32,
    pub phase: RiderPhase,
    /// Crouch-charge progress (`0.0..=1.0`).
    pub crouch_charge: f32,
    was_crouching: bool,
    /// Boost / TRICKY gauge (`0.0..=1.0`).
    pub boost_meter: f32,
    pub tricky_tier: TrickyTier,
    /// Remaining high-tier TRICKY/UBER momentum grace window (`s`).
    pub tricky_timer_s: f32,
    /// Total banked run score.
    pub score: u64,
    /// Tricks chained in the current active combo.
    pub combo_tricks: Vec<TrickKind>,
    /// Unbanked points in the current combo.
    pub combo_points: u32,
    /// Accumulated air spin angle (`rad`) for 180° step detection.
    pub air_spin_accum_rad: f32,
    /// Accumulated air flip angle (`rad`) for 360° step detection.
    pub air_flip_accum_rad: f32,
    /// Number of 180° spin increments awarded during the current jump.
    spin_steps_awarded: u32,
    /// Number of 360° flip increments awarded during the current jump.
    flip_steps_awarded: u32,
    /// Last grab/press trick held to prevent per-frame duplicate registration while still awarding hold points.
    active_hold_trick: Option<TrickKind>,
    /// Elapsed air time of current jump (`s`).
    pub air_time_s: f32,
    pub clean_landings: u32,
    pub wipeouts: u32,
    pub spec: XTrickyFeelSpec,
    pub tick_count: u64,
}

impl XTrickyBoardController {
    /// Construct a board controller placed on the snowpack at `(world_x, world_z)` facing `-Z`.
    #[must_use]
    pub fn new(world_x: f32, world_z: f32, snowpack: &SnowpackField) -> Self {
        let surface_y = snowpack.sample_height(world_x, world_z);
        Self {
            position: Vec3::new(world_x, surface_y, world_z),
            velocity: Vec3::new(0.0, 0.0, -6.0),
            heading_yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            edge_angle_rad: 0.0,
            phase: RiderPhase::Carving,
            crouch_charge: 0.0,
            was_crouching: false,
            boost_meter: 0.0,
            tricky_tier: TrickyTier::Normal,
            tricky_timer_s: 0.0,
            score: 0,
            combo_tricks: Vec::new(),
            combo_points: 0,
            air_spin_accum_rad: 0.0,
            air_flip_accum_rad: 0.0,
            spin_steps_awarded: 0,
            flip_steps_awarded: 0,
            active_hold_trick: None,
            air_time_s: 0.0,
            clean_landings: 0,
            wipeouts: 0,
            spec: XTrickyFeelSpec::default(),
            tick_count: 0,
        }
    }

    /// Horizontal forward unit vector derived from `heading_yaw_rad` (`0.0` -> `-Z`).
    #[inline]
    #[must_use]
    pub fn forward_xz(&self) -> Vec3 {
        Vec3::new(self.heading_yaw_rad.sin(), 0.0, -self.heading_yaw_rad.cos())
    }

    /// Horizontal right unit vector derived from `heading_yaw_rad` (`0.0` -> `+X`).
    #[inline]
    #[must_use]
    pub fn right_xz(&self) -> Vec3 {
        Vec3::new(self.heading_yaw_rad.cos(), 0.0, self.heading_yaw_rad.sin())
    }

    /// Advance the snowboard simulation by `dt` seconds against a live deformable [`SnowpackField`].
    pub fn step(
        &mut self,
        dt: f32,
        input: BoardInput,
        snowpack: &mut SnowpackField,
    ) -> BoardStepOutput {
        if dt <= 0.0 || !dt.is_finite() {
            return self.build_output(LandingOutcome::None, None);
        }

        self.tick_count = self.tick_count.saturating_add(1);
        let steer = if input.steer.is_finite() {
            input.steer.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pitch_in = if input.pitch.is_finite() {
            input.pitch.clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // Tick down TRICKY/UBER grace timer when meter drops below threshold.
        if self.tricky_timer_s > 0.0 {
            self.tricky_timer_s = (self.tricky_timer_s - dt).max(0.0);
        }
        self.refresh_tricky_tier();

        let mut landing = LandingOutcome::None;
        let mut spray_plume = None;

        match self.phase {
            RiderPhase::WipeoutTumble {
                mut recovery_timer_s,
            } => {
                let sample = snowpack.sample_snow(self.position.x, self.position.z);
                // Tumble decelerates rapidly along the slope.
                let drag = (-3.8 * dt).exp();
                self.velocity *= drag;
                self.position += self.velocity * dt;
                self.position.y = snowpack.sample_height(self.position.x, self.position.z);
                self.edge_angle_rad *= (-6.0 * dt).exp();
                self.pitch_rad = wrap_angle_pi(self.pitch_rad * (-4.0 * dt).exp());
                self.roll_rad = wrap_angle_pi(self.roll_rad * (-4.0 * dt).exp());

                // Small snow disturbance while tumbling.
                if self.velocity.length() > 1.0 {
                    let _ = snowpack.carve_trench(
                        self.position.x,
                        self.position.z,
                        self.spec.board_width_m * 1.1,
                        0.45,
                        self.velocity,
                    );
                }
                let _ = sample;

                recovery_timer_s -= dt;
                if recovery_timer_s <= 0.0 {
                    self.phase = RiderPhase::Carving;
                    self.pitch_rad = 0.0;
                    self.roll_rad = 0.0;
                    self.crouch_charge = 0.0;
                    self.was_crouching = false;
                } else {
                    self.phase = RiderPhase::WipeoutTumble { recovery_timer_s };
                }
            }
            RiderPhase::Carving | RiderPhase::Crouching => {
                let sample = snowpack.sample_snow(self.position.x, self.position.z);
                let normal = if sample.normal.length_squared() > 1e-6 {
                    sample.normal
                } else {
                    Vec3::Y
                };

                // Edge tilt smoothly tracks steering input.
                let target_edge = steer * self.spec.max_edge_angle_rad;
                let edge_blend = (10.0 * dt).clamp(0.0, 1.0);
                self.edge_angle_rad = lerp(self.edge_angle_rad, target_edge, edge_blend);
                self.roll_rad = self.edge_angle_rad * 0.75;
                self.pitch_rad *= (-8.0 * dt).exp();

                // Powder float vs. icy slip physics.
                let powder_factor =
                    (1.0 - sample.compaction) * (sample.snow_depth_m / 0.55).clamp(0.0, 1.0);
                let ice_factor = sample.compaction;

                // Edge grip drops sharply on packed ice, causing lateral washout/slip.
                let edge_grip = lerp(0.95, 1.0 - self.spec.ice_slip_factor, ice_factor);
                let edge_ratio =
                    (self.edge_angle_rad / self.spec.max_edge_angle_rad.max(1e-4)).clamp(-1.0, 1.0);

                // Steer board heading proportional to edge bite and grip.
                let speed_horiz = Vec2::new(self.velocity.x, self.velocity.z).length();
                let turn_authority =
                    (0.35 + 0.65 * (speed_horiz / 12.0).clamp(0.0, 1.0)) * edge_grip;
                self.heading_yaw_rad = wrap_angle_pi(
                    self.heading_yaw_rad
                        + edge_ratio * self.spec.carve_turn_rate_rad_s * turn_authority * dt,
                );

                // Gravity projected onto slope tangent accelerates rider downhill.
                let g_vec = Vec3::new(0.0, -self.spec.gravity, 0.0);
                let g_tangent = g_vec - normal * g_vec.dot(normal);
                self.velocity += g_tangent * dt;

                // Forward tuck / boost thrust.
                let forward = self.forward_xz();
                let forward_tangent = (forward - normal * forward.dot(normal)).normalize_or_zero();
                if pitch_in > 0.1 {
                    self.velocity += forward_tangent * (pitch_in * 2.2 * dt);
                }

                if input.boost && self.boost_meter > 0.01 {
                    let boost_accel =
                        self.spec.boost_accel_mps2 * self.tricky_tier.boost_multiplier();
                    self.velocity += forward_tangent * (boost_accel * dt);
                    self.boost_meter =
                        (self.boost_meter - self.spec.boost_drain_rate * dt).max(0.0);
                    self.refresh_tricky_tier();
                }

                // Carving speed conservation: align velocity along board heading according to edge grip.
                let speed_before = self.velocity.length();
                if speed_before > 0.1 {
                    let right = self.right_xz();
                    let v_fwd = self.velocity.dot(forward_tangent);
                    let v_lat = self.velocity.dot(right);

                    // Lateral velocity is redirected into forward carve speed on grippy snow,
                    // or slips sideways on ice.
                    let redirect_frac = (edge_grip * (6.5 * dt).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let new_v_lat = v_lat * (1.0 - redirect_frac);
                    let conserved_lat_energy =
                        (v_lat.abs() - new_v_lat.abs()) * self.spec.carve_speed_conservation;
                    let new_v_fwd = v_fwd + conserved_lat_energy * v_fwd.signum().max(0.0);
                    self.velocity = forward_tangent * new_v_fwd + right * new_v_lat;
                }

                // Aerodynamic + powder float drag (fresh powder adds cushion drag; ice has very low drag).
                let aero_drag = 0.008 * self.velocity.length();
                let snow_drag =
                    self.spec.powder_float_drag * powder_factor * (0.4 + 0.6 * edge_ratio.abs());
                let drag_factor = (-(aero_drag + snow_drag) * dt).exp();
                self.velocity *= drag_factor;

                // Grounded TailPress trick awards steady combo points & boost.
                if input.requested_trick == Some(TrickKind::TailPress) && speed_before > 3.0 {
                    if self.active_hold_trick != Some(TrickKind::TailPress) {
                        self.register_trick(TrickKind::TailPress);
                        self.active_hold_trick = Some(TrickKind::TailPress);
                    }
                    self.combo_points = self
                        .combo_points
                        .saturating_add((180.0 * dt).round() as u32);
                    self.add_boost(0.06 * dt);
                    self.pitch_rad = -0.35;
                } else {
                    if self.active_hold_trick == Some(TrickKind::TailPress) {
                        self.bank_active_combo();
                    }
                    self.active_hold_trick = None;
                }

                // Integrate position & project onto snow surface.
                self.position += self.velocity * dt;
                let new_surface_y = snowpack.sample_height(self.position.x, self.position.z);
                self.position.y = new_surface_y;

                // Carve trench into the dynamic snowpack and emit rooster-tail spray.
                let edge_bite = 0.30 + 0.70 * edge_ratio.abs() + 0.25 * self.crouch_charge;
                if self.velocity.length() > 0.5 {
                    spray_plume = snowpack.carve_trench(
                        self.position.x,
                        self.position.z,
                        self.spec.board_width_m,
                        edge_bite,
                        self.velocity,
                    );
                }

                // Crouch-charge pop state machine for big air.
                if input.crouch_charge {
                    self.phase = RiderPhase::Crouching;
                    self.crouch_charge =
                        (self.crouch_charge + self.spec.crouch_charge_rate * dt).min(1.0);
                    self.was_crouching = true;
                } else if self.was_crouching {
                    // Release crouch -> pop into big air!
                    let pop_mps = lerp(
                        self.spec.base_pop_impulse_mps,
                        self.spec.max_charged_pop_impulse_mps,
                        self.crouch_charge,
                    );
                    let launch_dir = (normal * 0.75 + Vec3::Y * 0.25).normalize_or_zero();
                    self.velocity += launch_dir * pop_mps;
                    self.position.y += 0.12;
                    self.phase = RiderPhase::Airborne;
                    self.crouch_charge = 0.0;
                    self.was_crouching = false;
                    self.air_time_s = 0.0;
                    self.air_spin_accum_rad = 0.0;
                    self.air_flip_accum_rad = 0.0;
                    self.spin_steps_awarded = 0;
                    self.flip_steps_awarded = 0;
                    self.active_hold_trick = None;
                } else {
                    self.phase = RiderPhase::Carving;
                    self.crouch_charge = (self.crouch_charge - 2.0 * dt).max(0.0);
                }
            }
            RiderPhase::Airborne => {
                self.air_time_s += dt;

                // Gravity & ballistic flight integration.
                self.velocity.y -= self.spec.gravity * dt;
                self.position += self.velocity * dt;

                // Air spin & flip angular integration.
                let spin_delta = steer * self.spec.air_spin_rate_rad_s * dt;
                let flip_delta = pitch_in * self.spec.air_flip_rate_rad_s * dt;
                self.heading_yaw_rad = wrap_angle_pi(self.heading_yaw_rad + spin_delta);
                self.pitch_rad = wrap_angle_pi(self.pitch_rad + flip_delta);
                self.edge_angle_rad *= (-5.0 * dt).exp();
                self.roll_rad *= (-5.0 * dt).exp();

                self.air_spin_accum_rad += spin_delta.abs();
                self.air_flip_accum_rad += flip_delta.abs();

                // Award Spin every 180° (PI rad).
                let total_spin_steps = (self.air_spin_accum_rad / PI).floor() as u32;
                while self.spin_steps_awarded < total_spin_steps {
                    self.spin_steps_awarded += 1;
                    self.register_trick(TrickKind::Spin);
                }

                // Award Flip every 360° (TAU rad).
                let total_flip_steps = (self.air_flip_accum_rad / TAU).floor() as u32;
                while self.flip_steps_awarded < total_flip_steps {
                    self.flip_steps_awarded += 1;
                    self.register_trick(TrickKind::Flip);
                }

                // Air grabs and UberTricky execution.
                match input.requested_trick {
                    Some(trick @ (TrickKind::IndyGrab | TrickKind::MethodGrab)) => {
                        if self.active_hold_trick != Some(trick) {
                            self.register_trick(trick);
                            self.active_hold_trick = Some(trick);
                        }
                        self.combo_points = self
                            .combo_points
                            .saturating_add((320.0 * dt).round() as u32);
                        self.add_boost(0.10 * dt);
                    }
                    Some(TrickKind::UberTricky) => {
                        // UberTricky requires TRICKY or UBER tier (or high boost meter).
                        if matches!(self.tricky_tier, TrickyTier::Tricky | TrickyTier::Uber)
                            || self.boost_meter >= 0.65
                        {
                            if self.active_hold_trick != Some(TrickKind::UberTricky) {
                                self.register_trick(TrickKind::UberTricky);
                                self.active_hold_trick = Some(TrickKind::UberTricky);
                                self.tricky_timer_s = self.tricky_timer_s.max(5.0);
                            }
                            self.combo_points = self
                                .combo_points
                                .saturating_add((750.0 * dt).round() as u32);
                            self.add_boost(0.18 * dt);
                        }
                    }
                    _ => {
                        self.active_hold_trick = None;
                    }
                }

                // Touchdown detection against live snowpack heightfield.
                let sample = snowpack.sample_snow(self.position.x, self.position.z);
                if self.position.y <= sample.surface_y && self.velocity.y <= 0.0 {
                    self.position.y = sample.surface_y;
                    landing = self.resolve_landing(&sample, snowpack);
                }
            }
        }

        // Guard against any non-finite drift.
        if !self.position.is_finite() {
            self.position = Vec3::ZERO;
        }
        if !self.velocity.is_finite() {
            self.velocity = Vec3::ZERO;
        }

        self.build_output(landing, spray_plume)
    }

    fn register_trick(&mut self, trick: TrickKind) {
        self.combo_tricks.push(trick);
        self.combo_points = self.combo_points.saturating_add(trick.base_points());
        self.add_boost(trick.boost_fill());
    }

    fn add_boost(&mut self, amount: f32) {
        if amount <= 0.0 || !amount.is_finite() {
            return;
        }
        self.boost_meter = (self.boost_meter + amount).clamp(0.0, 1.0);
        if self.boost_meter >= 0.95 {
            self.tricky_timer_s = self.tricky_timer_s.max(6.0);
        } else if self.boost_meter >= 0.65 {
            self.tricky_timer_s = self.tricky_timer_s.max(4.0);
        }
        self.refresh_tricky_tier();
    }

    fn refresh_tricky_tier(&mut self) {
        self.tricky_tier = if self.boost_meter >= 0.95
            || (self.tricky_tier == TrickyTier::Uber && self.tricky_timer_s > 0.0)
        {
            TrickyTier::Uber
        } else if self.boost_meter >= 0.65
            || (self.tricky_tier == TrickyTier::Tricky && self.tricky_timer_s > 0.0)
        {
            TrickyTier::Tricky
        } else {
            TrickyTier::Normal
        };
    }

    fn bank_active_combo(&mut self) -> u32 {
        if self.combo_points == 0 {
            self.combo_tricks.clear();
            return 0;
        }
        let diversity_bonus =
            1.0 + 0.15 * (self.combo_tricks.len().saturating_sub(1) as f32).min(6.0);
        let mult = self.tricky_tier.score_multiplier() * diversity_bonus;
        let banked = ((self.combo_points as f32) * mult).round() as u32;
        self.score = self.score.saturating_add(u64::from(banked));
        self.combo_points = 0;
        self.combo_tricks.clear();
        banked
    }

    fn resolve_landing(
        &mut self,
        sample: &SnowSample,
        snowpack: &mut SnowpackField,
    ) -> LandingOutcome {
        let horiz = Vec2::new(self.velocity.x, self.velocity.z);
        let yaw_err = if horiz.length_squared() > 0.25 {
            let vel_yaw = horiz.x.atan2(-horiz.y);
            let diff = wrap_angle_pi(self.heading_yaw_rad - vel_yaw).abs();
            // Both regular (0 rad) and switch/fakie (PI rad) alignments are clean!
            diff.min((PI - diff).abs())
        } else {
            0.0
        };
        let pitch_err = wrap_angle_pi(self.pitch_rad).abs();
        let alignment_error_rad = yaw_err.max(pitch_err);

        // Landing impact carves a compression pocket in the snow.
        let impact_pressure = (self.velocity.y.abs() / 10.0).clamp(0.4, 1.8);
        let _ = snowpack.carve_trench(
            self.position.x,
            self.position.z,
            self.spec.board_width_m * 1.15,
            impact_pressure,
            self.velocity,
        );

        let normal = if sample.normal.length_squared() > 1e-6 {
            sample.normal
        } else {
            Vec3::Y
        };

        // Project velocity onto landing slope.
        let v_dot_n = self.velocity.dot(normal);
        if v_dot_n < 0.0 {
            self.velocity -= normal * v_dot_n;
        }

        self.active_hold_trick = None;
        self.air_time_s = 0.0;

        if yaw_err <= self.spec.clean_landing_yaw_tol_rad
            && pitch_err <= self.spec.clean_landing_pitch_tol_rad
        {
            let boost_awarded = if self.combo_points > 0 { 0.22 } else { 0.06 };
            self.add_boost(boost_awarded);
            let combo_score = self.bank_active_combo();
            self.clean_landings = self.clean_landings.saturating_add(1);
            self.phase = RiderPhase::Carving;
            self.pitch_rad = 0.0;
            self.roll_rad = 0.0;
            // Clean landing grants a slight stomp speed burst.
            self.velocity *= 1.04;
            LandingOutcome::Clean {
                combo_score,
                boost_awarded,
                alignment_error_rad,
            }
        } else if yaw_err <= self.spec.wipeout_yaw_tol_rad
            && pitch_err <= self.spec.wipeout_pitch_tol_rad
        {
            let full_score = self.bank_active_combo();
            let half_score = full_score / 2;
            // Adjust score down by the lost sloppy half.
            self.score = self
                .score
                .saturating_sub(u64::from(full_score - half_score));
            let speed_penalty = 0.22;
            self.velocity *= 1.0 - speed_penalty;
            self.phase = RiderPhase::Carving;
            self.pitch_rad = 0.0;
            self.roll_rad = 0.0;
            LandingOutcome::Sloppy {
                combo_score: half_score,
                speed_penalty,
                alignment_error_rad,
            }
        } else {
            let lost_points = self.combo_points;
            self.combo_points = 0;
            self.combo_tricks.clear();
            self.boost_meter = (self.boost_meter * 0.45).clamp(0.0, 1.0);
            self.tricky_timer_s = 0.0;
            self.refresh_tricky_tier();
            self.velocity *= 0.35;
            self.wipeouts = self.wipeouts.saturating_add(1);
            self.phase = RiderPhase::WipeoutTumble {
                recovery_timer_s: self.spec.wipeout_recovery_s,
            };
            LandingOutcome::Wipeout {
                lost_points,
                alignment_error_rad,
            }
        }
    }

    /// Deterministic FNV-1a 64-bit state digest of the snowboard controller.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv1a_u64(&mut h, self.tick_count);
        fnv1a_vec3(&mut h, self.position);
        fnv1a_vec3(&mut h, self.velocity);
        fnv1a_f32(&mut h, self.heading_yaw_rad);
        fnv1a_f32(&mut h, self.pitch_rad);
        fnv1a_f32(&mut h, self.roll_rad);
        fnv1a_f32(&mut h, self.edge_angle_rad);
        fnv1a_u32(&mut h, self.phase.discriminant());
        if let RiderPhase::WipeoutTumble { recovery_timer_s } = self.phase {
            fnv1a_f32(&mut h, recovery_timer_s);
        }
        fnv1a_f32(&mut h, self.crouch_charge);
        fnv1a_f32(&mut h, self.boost_meter);
        fnv1a_u32(&mut h, self.tricky_tier.discriminant());
        fnv1a_f32(&mut h, self.tricky_timer_s);
        fnv1a_u64(&mut h, self.score);
        fnv1a_u32(&mut h, self.combo_points);
        fnv1a_u64(&mut h, self.combo_tricks.len() as u64);
        for &t in &self.combo_tricks {
            fnv1a_u32(&mut h, t.discriminant());
        }
        fnv1a_u32(&mut h, self.clean_landings);
        fnv1a_u32(&mut h, self.wipeouts);
        h
    }

    fn build_output(
        &self,
        landing: LandingOutcome,
        spray_plume: Option<SnowSprayPlume>,
    ) -> BoardStepOutput {
        BoardStepOutput {
            phase: self.phase,
            tricky_tier: self.tricky_tier,
            speed_mps: self.velocity.length(),
            edge_angle_rad: self.edge_angle_rad,
            crouch_charge: self.crouch_charge,
            boost_meter: self.boost_meter,
            score: self.score,
            active_combo_points: self.combo_points,
            landing,
            spray_plume,
            state_digest: self.state_digest(),
        }
    }
}

// ============================================================================
// 3. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_snowfall_wind_drift_and_melt_freeze_transitions() {
        let mut field = SnowpackField::new(16, 16, 1.0, 0.40);
        // Set up an exposed crest on the west side (x < 8) and a sheltered drift bank on the east side (x >= 8).
        for gz in 0..field.height {
            for gx in 0..field.width {
                let bias = if gx < 8 { -0.8 } else { 0.9 };
                field.cell_mut(gx, gz).unwrap().drift_bias = bias;
            }
        }

        // 1. Snowfall accumulation at -6°C increases total snow volume and softens compaction.
        let vol_before_snow = field.total_snow_volume();
        for _ in 0..20 {
            field.step_weather(0.5, 0.04, Vec2::ZERO, -6.0);
        }
        let vol_after_snow = field.total_snow_volume();
        assert!(
            vol_after_snow > vol_before_snow + 50.0,
            "expected snowfall to accumulate snow volume: before={vol_before_snow}, after={vol_after_snow}"
        );

        // 2. Wind drift redistributes loose snow from exposed west cells to sheltered east banks
        // while strictly conserving total snow mass.
        let east_before: f32 = (0..16)
            .flat_map(|z| (8..16).map(move |x| (x, z)))
            .map(|(x, z)| field.cell(x, z).unwrap().snow_depth_m)
            .sum();
        let vol_before_wind = field.total_snow_volume();
        for _ in 0..30 {
            field.step_weather(0.25, 0.0, Vec2::new(12.0, 0.0), -6.0);
        }
        let vol_after_wind = field.total_snow_volume();
        let east_after: f32 = (0..16)
            .flat_map(|z| (8..16).map(move |x| (x, z)))
            .map(|(x, z)| field.cell(x, z).unwrap().snow_depth_m)
            .sum();

        assert!(
            (vol_after_wind - vol_before_wind).abs() < 1e-3,
            "wind drift must conserve snow mass: before={vol_before_wind}, after={vol_after_wind}"
        );
        assert!(
            east_after > east_before + 1.0,
            "wind should drift snow into sheltered east bank: before={east_before}, after={east_after}"
        );

        // 3. Melt above 0°C reduces volume & wets snow, then crossing below 0°C freezes crust (high compaction).
        let comp_before_melt = field.average_compaction();
        for _ in 0..25 {
            field.step_weather(0.5, 0.0, Vec2::ZERO, 5.0);
        }
        let vol_after_melt = field.total_snow_volume();
        let comp_after_melt = field.average_compaction();
        assert!(
            vol_after_melt < vol_after_wind,
            "positive temperature should melt snowpack"
        );
        assert!(
            comp_after_melt > comp_before_melt,
            "melting should wet/densify snow compaction"
        );

        // Cross below 0°C -> refreeze crust!
        field.step_weather(0.5, 0.0, Vec2::ZERO, -8.0);
        let comp_after_refreeze = field.average_compaction();
        assert_eq!(field.freeze_thaw_cycles, 1);
        assert!(
            comp_after_refreeze > comp_after_melt + 0.10,
            "crossing below 0°C should refreeze wet snow into icy crust: melt={comp_after_melt}, refreeze={comp_after_refreeze}"
        );
    }

    #[test]
    fn carve_trench_is_mass_conserving_raises_berms_and_emits_spray() {
        let mut field = SnowpackField::new(24, 24, 0.5, 0.60);
        let vol_before = field.total_snow_volume();
        let center_depth_before = field.sample_snow(0.0, 0.0).snow_depth_m;
        let center_comp_before = field.sample_snow(0.0, 0.0).compaction;
        let berm_depth_before = field.sample_snow(1.1, 0.0).snow_depth_m;

        let vel = Vec3::new(0.0, 0.0, -18.0);
        let plume = field
            .carve_trench(0.0, 0.0, 1.4, 1.2, vel)
            .expect("high-speed fresh powder carve should emit rooster-tail spray");

        let vol_after = field.total_snow_volume();
        let center_sample_after = field.sample_snow(0.0, 0.0);
        let berm_sample_after = field.sample_snow(1.1, 0.0);

        assert!(
            (vol_after - vol_before).abs() < 1e-3,
            "carve_trench must conserve snow mass: before={vol_before}, after={vol_after}"
        );
        assert!(
            center_sample_after.snow_depth_m < center_depth_before - 0.05,
            "trough center should depress: before={center_depth_before}, after={}",
            center_sample_after.snow_depth_m
        );
        assert!(
            center_sample_after.compaction > center_comp_before + 0.05,
            "trough compaction should increase under board pressure"
        );
        assert!(
            berm_sample_after.snow_depth_m > berm_depth_before + 0.01,
            "side berm should rise from displaced snow: before={berm_depth_before}, after={}",
            berm_sample_after.snow_depth_m
        );
        assert!(plume.intensity > 3.0);
        assert!(plume.particle_count >= 20);
        assert!(plume.powder_ratio > 0.8);
        assert!(plume.velocity.y > 1.5);
    }

    #[test]
    fn wipeout_tumble_triggers_on_misaligned_landing() {
        let mut snow = SnowpackField::alpine_slope(40, 120, 1.5, 0.28, 0.70);
        let mut board = XTrickyBoardController::new(0.0, 0.0, &snow);
        // Put rider airborne with sideways 90° yaw misalignment and descending.
        board.phase = RiderPhase::Airborne;
        board.position.y += 0.25;
        board.velocity = Vec3::new(0.0, -6.0, -14.0);
        board.heading_yaw_rad = PI * 0.5; // Sideways catch-edge!
        board.combo_points = 1200;

        let mut saw_wipeout = false;
        for _ in 0..30 {
            let out = board.step(XTRICKY_FIXED_DT, BoardInput::default(), &mut snow);
            if let LandingOutcome::Wipeout { lost_points, .. } = out.landing {
                assert_eq!(lost_points, 1200);
                saw_wipeout = true;
                break;
            }
        }
        assert!(saw_wipeout, "sideways landing must trigger Wipeout");
        assert!(matches!(board.phase, RiderPhase::WipeoutTumble { .. }));
        assert_eq!(board.wipeouts, 1);
        assert_eq!(board.combo_points, 0);
    }

    #[test]
    fn powder_carve_has_stronger_grip_and_spray_than_packed_ice() {
        let mut powder_snow = SnowpackField::alpine_slope(32, 80, 1.5, 0.25, 0.80);
        let mut ice_snow = SnowpackField::alpine_slope(32, 80, 1.5, 0.25, 0.80);
        for cell in &mut ice_snow.cells {
            cell.compaction = 0.96;
        }

        let mut powder_board = XTrickyBoardController::new(0.0, 0.0, &powder_snow);
        let mut ice_board = XTrickyBoardController::new(0.0, 0.0, &ice_snow);
        powder_board.velocity = Vec3::new(0.0, 0.0, -16.0);
        ice_board.velocity = Vec3::new(0.0, 0.0, -16.0);

        let carve_input = BoardInput {
            steer: 0.85,
            pitch: 0.0,
            crouch_charge: false,
            boost: false,
            requested_trick: None,
        };

        let mut powder_spray_total = 0.0_f32;
        let mut ice_spray_total = 0.0_f32;
        for _ in 0..60 {
            let out_p = powder_board.step(XTRICKY_FIXED_DT, carve_input, &mut powder_snow);
            let out_i = ice_board.step(XTRICKY_FIXED_DT, carve_input, &mut ice_snow);
            if let Some(p) = out_p.spray_plume {
                powder_spray_total += p.intensity;
            }
            if let Some(p) = out_i.spray_plume {
                ice_spray_total += p.intensity;
            }
        }

        assert!(
            powder_board.heading_yaw_rad.abs() > ice_board.heading_yaw_rad.abs() + 0.2,
            "fresh snow should bite and turn sharper than packed ice: powder_yaw={}, ice_yaw={}",
            powder_board.heading_yaw_rad,
            ice_board.heading_yaw_rad
        );
        assert!(
            powder_spray_total > ice_spray_total * 4.0,
            "fresh powder should emit much stronger rooster-tail spray than packed ice: powder={powder_spray_total}, ice={ice_spray_total}"
        );
    }

    #[test]
    fn alpine_600_frame_carve_jump_trick_tricky_boost_clean_landing_deterministic() {
        fn run_scenario() -> (XTrickyBoardController, SnowpackField, u32, bool, bool) {
            let mut snow = SnowpackField::alpine_slope(48, 180, 1.5, 0.30, 0.80);
            let mut board = XTrickyBoardController::new(0.0, 0.0, &snow);
            board.velocity = Vec3::new(0.0, 0.0, -14.0);

            let mut spray_events = 0_u32;
            let mut reached_tricky_or_uber = false;
            let mut saw_clean_landing = false;

            for frame in 0..600_u32 {
                // Periodically step light snowfall weather.
                if frame % 60 == 0 {
                    snow.step_weather(0.5, 0.005, Vec2::new(2.0, -1.0), -5.0);
                }

                let input = if frame < 110 {
                    // S-carve downhill through fresh powder.
                    let steer = if frame < 55 { 0.65 } else { -0.65 };
                    BoardInput {
                        steer,
                        pitch: 0.4,
                        crouch_charge: false,
                        boost: false,
                        requested_trick: None,
                    }
                } else if frame < 170 {
                    // Align downhill and charge crouch-pop for big air.
                    let align_steer = (-board.heading_yaw_rad * 2.0).clamp(-1.0, 1.0);
                    BoardInput {
                        steer: align_steer,
                        pitch: 0.5,
                        crouch_charge: true,
                        boost: false,
                        requested_trick: None,
                    }
                } else if frame == 170 {
                    // Release crouch -> launch into big air!
                    BoardInput {
                        steer: 0.0,
                        pitch: 0.0,
                        crouch_charge: false,
                        boost: false,
                        requested_trick: None,
                    }
                } else if matches!(board.phase, RiderPhase::Airborne) {
                    // Perform 360° spin + IndyGrab & MethodGrab, then align cleanly before touchdown.
                    if board.air_spin_accum_rad < TAU - 0.15 {
                        BoardInput {
                            steer: 1.0,
                            pitch: 0.0,
                            crouch_charge: false,
                            boost: false,
                            requested_trick: Some(TrickKind::IndyGrab),
                        }
                    } else {
                        // Align board yaw to velocity direction for a stomped clean landing.
                        let horiz = Vec2::new(board.velocity.x, board.velocity.z);
                        let vel_yaw = horiz.x.atan2(-horiz.y);
                        let err = wrap_angle_pi(vel_yaw - board.heading_yaw_rad);
                        BoardInput {
                            steer: (err * 4.0).clamp(-1.0, 1.0),
                            pitch: 0.0,
                            crouch_charge: false,
                            boost: false,
                            requested_trick: Some(if board.tricky_tier != TrickyTier::Normal {
                                TrickKind::UberTricky
                            } else {
                                TrickKind::MethodGrab
                            }),
                        }
                    }
                } else {
                    // After landing: fire TRICKY/UBER boost and carve to finish!
                    BoardInput {
                        steer: 0.25 * ((frame as f32) * 0.05).sin(),
                        pitch: 0.6,
                        crouch_charge: false,
                        boost: true,
                        requested_trick: None,
                    }
                };

                let out = board.step(XTRICKY_FIXED_DT, input, &mut snow);
                assert!(board.position.is_finite(), "NaN position at frame {frame}");
                assert!(board.velocity.is_finite(), "NaN velocity at frame {frame}");
                assert!(out.speed_mps.is_finite(), "NaN speed at frame {frame}");
                assert!(out.boost_meter.is_finite(), "NaN boost at frame {frame}");

                if out.spray_plume.is_some() {
                    spray_events += 1;
                }
                if matches!(out.tricky_tier, TrickyTier::Tricky | TrickyTier::Uber) {
                    reached_tricky_or_uber = true;
                }
                if matches!(out.landing, LandingOutcome::Clean { .. }) {
                    saw_clean_landing = true;
                }
            }

            (
                board,
                snow,
                spray_events,
                reached_tricky_or_uber,
                saw_clean_landing,
            )
        }

        let (board_a, snow_a, spray_a, tricky_a, clean_a) = run_scenario();
        let (board_b, snow_b, spray_b, tricky_b, clean_b) = run_scenario();

        assert_eq!(board_a.tick_count, 600);
        assert!(
            spray_a > 100,
            "expected continuous carving rooster-tail spray, got {spray_a}"
        );
        assert!(
            tricky_a,
            "expected rider to reach TRICKY or UBER tier during jump combo"
        );
        assert!(
            clean_a,
            "expected clean stomped landing after spin/grab combo"
        );
        assert_eq!(board_a.wipeouts, 0, "expected zero wipeouts on clean run");
        assert!(
            board_a.score >= 2500,
            "expected substantial combo score, got {}",
            board_a.score
        );

        // Bit-exact determinism verification across two independent 600-frame runs.
        assert_eq!(board_a.state_digest(), board_b.state_digest());
        assert_eq!(snow_a.digest(), snow_b.digest());
        assert_eq!(spray_a, spray_b);
        assert_eq!(tricky_a, tricky_b);
        assert_eq!(clean_a, clean_b);
    }

    #[test]
    fn snowpack_causal_field_sync_updates_compaction_moisture_liquid_and_rut_depth() {
        use foreplay_core::causal_field::ResponsePalette;

        let mut snow = SnowpackField::new(10, 10, 1.0, 0.8);
        let mut field = WorldField::new(1.0);
        let synced = snow.sync_to_world_field(&mut field, 0.8);
        assert_eq!(synced, 100);

        // Carve a trench at origin and warm weather slightly above freezing
        snow.step_weather(1.0, 0.0, Vec2::ZERO, 2.0);
        let plume = snow.carve_trench_into_world_field(
            0.0,
            0.0,
            1.4,
            1.2,
            Vec3::new(0.0, 0.0, -14.0),
            &mut field,
            0.8,
        );
        assert!(plume.is_some());

        let center_coord = field.world_to_cell(Vec3::ZERO);
        let center_cell = field.get_cell(center_coord).expect("center causal cell");
        assert!(
            center_cell.compaction() > 0.12,
            "carve should raise compaction"
        );
        assert!(center_cell.moisture() > 0.55);
        assert!(center_cell.liquid_fraction() > 0.05);
        assert!(
            center_cell.rut_depth_m() > 0.01,
            "carve should produce positive rut_depth_m"
        );

        let palette = ResponsePalette::curated_default();
        let card = &palette.get(ResponseCardId::PowderSnow.as_u16()).gpu;
        let eval = snow.evaluate_response_at(0.0, 0.0, card, &ResponseEnv::default());
        assert!(eval.friction_mu.is_finite() && eval.sinkage_m > 0.0);
    }

    #[test]
    fn carve_trench_oob_negative_and_positive_and_extreme_coords() {
        let mut field = SnowpackField::new(16, 16, 0.5, 0.60);
        let initial_digest = field.digest();
        let vel = Vec3::new(0.0, 0.0, -14.0);

        for (wx, wz) in [
            (-1000.0, 0.0),
            (-50.0, 0.0),
            (10_000.0, 0.0),
            (0.0, -1000.0),
            (0.0, -50.0),
            (0.0, 10_000.0),
            (-1000.0, -1000.0),
            (10_000.0, 10_000.0),
            (-1.0e30, 0.0),
            (1.0e30, 0.0),
            (0.0, -1.0e30),
            (0.0, 1.0e30),
        ] {
            assert!(
                field.carve_trench(wx, wz, 1.2, 1.0, vel).is_none(),
                "out-of-bounds carve at ({wx}, {wz}) must return None without hanging"
            );
        }

        assert_eq!(
            field.digest(),
            initial_digest,
            "out-of-bounds carves must not mutate the snowpack"
        );
    }

    #[test]
    fn carve_trench_and_grid_helpers_guard_non_finite_and_invalid_dimensions() {
        let vel = Vec3::new(0.0, 0.0, -14.0);
        let mut field = SnowpackField::new(16, 16, 0.5, 0.60);
        let initial_digest = field.digest();

        // Non-finite world coordinates, carve parameters, and velocity.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(field.carve_trench(bad, 0.0, 1.2, 1.0, vel).is_none());
            assert!(field.carve_trench(0.0, bad, 1.2, 1.0, vel).is_none());
            assert!(field.carve_trench(0.0, 0.0, bad, 1.0, vel).is_none());
            assert!(field.carve_trench(0.0, 0.0, 1.2, bad, vel).is_none());
            assert!(field
                .carve_trench(0.0, 0.0, 1.2, 1.0, Vec3::new(bad, 0.0, -10.0))
                .is_none());
            assert!(field.sample_height(bad, 0.0).is_finite());
            assert!(field.sample_snow(bad, 0.0).surface_y.is_finite());
        }
        assert_eq!(field.digest(), initial_digest);

        // NaN bounds passed to update_world_field_region must not update the whole grid.
        let mut wf = WorldField::new(1.0);
        assert_eq!(
            field.update_world_field_region(
                &mut wf,
                Vec2::new(f32::NAN, -1.0),
                Vec2::new(1.0, 1.0),
                0.6
            ),
            0
        );

        // Overflowing world_x - origin_x.
        let mut huge_origin = SnowpackField::new(8, 8, 1.0, 0.5);
        huge_origin.origin_x = -1.0e38;
        assert!(huge_origin.carve_trench(1.0e38, 0.0, 1.0, 1.0, vel).is_none());
        assert!(huge_origin.sample_height(1.0e38, 0.0).is_finite());

        // Zero-dimension, short-buffer, and invalid cell_size_m/origin grids.
        let zero_w = SnowpackField {
            width: 0,
            height: 4,
            cell_size_m: 1.0,
            origin_x: 0.0,
            origin_z: 0.0,
            cells: Vec::new(),
            last_temp_c: -4.0,
            freeze_thaw_cycles: 0,
        };
        let zero_h = SnowpackField {
            width: 4,
            height: 0,
            ..zero_w.clone()
        };
        let short_buf = SnowpackField {
            width: 4,
            height: 4,
            cells: vec![SnowCell::default(); 3],
            ..zero_w.clone()
        };
        for mut bad_grid in [zero_w, zero_h, short_buf] {
            assert!(bad_grid.carve_trench(0.0, 0.0, 1.0, 1.0, vel).is_none());
            assert_eq!(bad_grid.sample_height(0.0, 0.0), 0.0);
            assert_eq!(bad_grid.sample_snow(0.0, 0.0).surface_y, 0.0);
            assert_eq!(bad_grid.sample_normal(0.0, 0.0), Vec3::Y);
            assert_eq!(bad_grid.sync_to_world_field(&mut wf, 0.5), 0);
            assert_eq!(bad_grid.pull_from_world_field(&wf), 0);
            bad_grid.step_weather(0.25, 0.0, Vec2::new(5.0, 0.0), -5.0);
        }

        for bad_cs in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            let mut bad_grid = SnowpackField::new(8, 8, 1.0, 0.5);
            bad_grid.cell_size_m = bad_cs;
            let cells_before = bad_grid.cells.clone();
            assert!(bad_grid.carve_trench(0.0, 0.0, 1.0, 1.0, vel).is_none());
            assert_eq!(bad_grid.sample_height(0.0, 0.0), 0.0);
            assert_eq!(bad_grid.sample_snow(0.0, 0.0).surface_y, 0.0);
            assert_eq!(bad_grid.sample_normal(0.0, 0.0), Vec3::Y);
            bad_grid.step_weather(0.25, 0.0, Vec2::new(8.0, 0.0), -5.0);
            assert_eq!(bad_grid.cells, cells_before);
        }

        let mut bad_origin = SnowpackField::new(8, 8, 1.0, 0.5);
        bad_origin.origin_x = f32::NAN;
        assert!(bad_origin.carve_trench(0.0, 0.0, 1.0, 1.0, vel).is_none());
        assert_eq!(bad_origin.sample_height(0.0, 0.0), 0.0);
    }

    #[test]
    fn carve_trench_clips_safely_at_grid_boundaries() {
        let mut field = SnowpackField::new(16, 16, 0.5, 0.60);
        let vol_before = field.total_snow_volume();
        let (min_x, min_z) = field.grid_to_world(0, 0);
        let (max_x, max_z) = field.grid_to_world(field.width - 1, field.height - 1);
        let vel = Vec3::new(0.0, 0.0, -16.0);

        for (wx, wz) in [
            (min_x - 0.25, 0.0),
            (min_x, min_z),
            (max_x + 0.25, 0.0),
            (max_x, max_z),
            (0.0, min_z - 0.25),
            (0.0, max_z + 0.25),
        ] {
            let _ = field.carve_trench(wx, wz, 1.2, 1.0, vel);
        }

        let vol_after = field.total_snow_volume();
        assert!(
            (vol_after - vol_before).abs() < 1e-3,
            "boundary-clipped carves must conserve snow mass: before={vol_before}, after={vol_after}"
        );
    }

    #[test]
    fn wrap_angle_pi_is_o1_and_finite_guarded() {
        assert_eq!(wrap_angle_pi(0.0), 0.0);
        for x in [PI, -PI, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi(x);
            assert!(w.is_finite() && (-PI..=PI).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NAN), 0.0);
    }
}
