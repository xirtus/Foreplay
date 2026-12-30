// SPDX-License-Identifier: MPL-2.0
//! D2Q9 Lattice Boltzmann porous-canopy wind solver (`PorousWindGrid`).
//!
//! Couples a lightweight toroidal 2D D2Q9 BGK grid with Darcy-Forchheimer
//! canopy drag (`-drag * |u| * u`) into [`KoopmanWind64`] modal sway so dense
//! treelines shelter leeward foliage and generate realistic edge shear/wake
//! deflection. The CPU reference step mirrors `shaders/wind_lbm.wgsl` exactly.

use crate::dynamics::KoopmanWind64;
use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};

/// Default LBM grid resolution per side (`128 × 128` cells = `256 m × 256 m`).
pub const LBM_GRID: usize = 128;
/// Default cell edge length in meters (`2.0 m`).
pub const LBM_CELL_M: f32 = 2.0;
/// Default BGK relaxation time (`tau > 0.5` required for stability).
pub const LBM_DEFAULT_TAU: f32 = 0.72;
/// Lattice velocity cap ensuring `Ma = |u| / c_s <= 0.433 < 0.45`.
pub const LBM_MAX_U: f32 = 0.25;
/// Physical wind speed mapped to [`LBM_MAX_U`] (`25 m/s -> 0.25 lattice units`).
pub const LBM_MAX_WIND_MPS: f32 = 25.0;
/// Conversion factor from physical m/s to D2Q9 lattice velocity.
pub const MPS_TO_LBM: f32 = LBM_MAX_U / LBM_MAX_WIND_MPS;
/// Conversion factor from D2Q9 lattice velocity to physical m/s.
pub const LBM_TO_MPS: f32 = LBM_MAX_WIND_MPS / LBM_MAX_U;
/// Maximum Beer-Lambert porous drag coefficient stored per cell.
pub const MAX_CANOPY_DRAG: f32 = 0.92;
/// Relaxation coefficient applied along the 2-cell upwind open-inflow collar.
const INFLOW_SPONGE_ALPHA: f32 = 0.30;

/// D2Q9 discrete lattice velocity X components.
const CX: [i32; 9] = [0, 1, -1, 0, 0, 1, -1, 1, -1];
/// D2Q9 discrete lattice velocity Z components.
const CZ: [i32; 9] = [0, 0, 0, 1, -1, 1, 1, -1, -1];
/// D2Q9 equilibrium weights (sum = `1.0`).
const W: [f32; 9] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Porous tree crown obstacle rasterized into the wind drag field.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanopyObstacle {
    /// World-space crown center `(x, z)` in meters.
    pub xz: Vec2,
    /// Horizontal crown radius in meters.
    pub radius_m: f32,
    /// Leaf area index (dimensionless optical density).
    pub lai: f32,
}

/// GPU uniform parameters (`32` bytes POD) matching `shaders/wind_lbm.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WindLbmParams {
    /// Grid side length (`grid_n × grid_n` cells).
    pub grid_n: u32,
    /// Physical width of one cell in meters.
    pub cell_m: f32,
    /// BGK relaxation time (`tau >= 0.55`).
    pub tau: f32,
    /// Ambient wind X velocity (m/s).
    pub ambient_vx: f32,
    /// Ambient wind Z velocity (m/s).
    pub ambient_vz: f32,
    /// Dimensionless substep multiplier (default `1.0`).
    pub dt: f32,
    /// Global multiplier on rasterized canopy drag (default `1.0`).
    pub drag_scale: f32,
    /// Reserved alignment padding.
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<WindLbmParams>() == 32);

/// Toroidal 2D D2Q9 Lattice Boltzmann canopy wind grid.
#[derive(Clone, Debug)]
pub struct PorousWindGrid {
    n: usize,
    cell_m: f32,
    origin_xz: Vec2,
    f_curr: Vec<[f32; 9]>,
    f_next: Vec<[f32; 9]>,
    drag: Vec<f32>,
    vel: Vec<Vec2>,
    tau: f32,
}

impl Default for PorousWindGrid {
    fn default() -> Self {
        Self::new(LBM_GRID, LBM_CELL_M)
    }
}

impl PorousWindGrid {
    /// Allocate a new `n × n` grid initialized to uniform equilibrium at rest
    /// (`rho = 1.0`, `u = (0.0, 0.0)`).
    #[must_use]
    pub fn new(n: usize, cell_m: f32) -> Self {
        let count = n.saturating_mul(n);
        Self {
            n,
            cell_m: cell_m.max(1e-3),
            origin_xz: Vec2::ZERO,
            f_curr: vec![W; count],
            f_next: vec![W; count],
            drag: vec![0.0; count],
            vel: vec![Vec2::ZERO; count],
            tau: LBM_DEFAULT_TAU,
        }
    }

    /// Grid side length in cells.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Cell edge length in meters.
    #[must_use]
    pub fn cell_m(&self) -> f32 {
        self.cell_m
    }

    /// World-space XZ origin (min corner of cell `(0, 0)`).
    #[must_use]
    pub fn origin_xz(&self) -> Vec2 {
        self.origin_xz
    }

    /// BGK relaxation time `tau`.
    #[must_use]
    pub fn tau(&self) -> f32 {
        self.tau
    }

    /// Override BGK relaxation time, safely clamped to `tau >= 0.55`.
    pub fn set_tau(&mut self, tau: f32) {
        self.tau = tau.max(0.55);
    }

    /// Build a matching GPU uniform block for `shaders/wind_lbm.wgsl`.
    #[must_use]
    pub fn params(&self, ambient_wind: Vec2, dt: f32, drag_scale: f32) -> WindLbmParams {
        WindLbmParams {
            grid_n: self.n as u32,
            cell_m: self.cell_m,
            tau: self.tau.max(0.55),
            ambient_vx: ambient_wind.x,
            ambient_vz: ambient_wind.y,
            dt,
            drag_scale,
            pad: 0,
        }
    }

    /// Rasterize overlapping canopy crowns into the Beer-Lambert porous drag
    /// field: `drag = clamp(1.0 - exp(-extinction_k * lai_accum), 0.0, 0.92)`.
    pub fn rasterize_canopy_drag(&mut self, obstacles: &[CanopyObstacle], extinction_k: f32) {
        self.drag.fill(0.0);
        if self.n == 0 || extinction_k <= 0.0 {
            return;
        }
        let n = self.n;
        let inv_cell = 1.0 / self.cell_m;
        let mut lai_accum = vec![0.0_f32; n * n];

        for obs in obstacles {
            if obs.radius_m <= 0.0 || obs.lai <= 0.0 {
                continue;
            }
            let r = obs.radius_m;
            let min_x = (((obs.xz.x - r - self.origin_xz.x) * inv_cell).floor() as isize)
                .clamp(0, n as isize - 1) as usize;
            let max_x = (((obs.xz.x + r - self.origin_xz.x) * inv_cell).ceil() as isize)
                .clamp(0, n as isize - 1) as usize;
            let min_z = (((obs.xz.y - r - self.origin_xz.y) * inv_cell).floor() as isize)
                .clamp(0, n as isize - 1) as usize;
            let max_z = (((obs.xz.y + r - self.origin_xz.y) * inv_cell).ceil() as isize)
                .clamp(0, n as isize - 1) as usize;

            for z in min_z..=max_z {
                let cz = self.origin_xz.y + (z as f32 + 0.5) * self.cell_m;
                let dz = cz - obs.xz.y;
                for x in min_x..=max_x {
                    let cx = self.origin_xz.x + (x as f32 + 0.5) * self.cell_m;
                    let dx = cx - obs.xz.x;
                    let dist_sq = dx * dx + dz * dz;
                    let r_sq = r * r;
                    if dist_sq <= r_sq {
                        // Parabolic crown optical path depth with gentle rim floor.
                        let path = (1.0 - dist_sq / r_sq).sqrt().max(0.25);
                        lai_accum[z * n + x] += obs.lai * path;
                    }
                }
            }
        }

        for (out, &lai) in self.drag.iter_mut().zip(lai_accum.iter()) {
            *out = (1.0 - (-extinction_k * lai).exp()).clamp(0.0, MAX_CANOPY_DRAG);
        }
    }

    /// Toroidally recenter the grid around `center_xz` in whole-cell steps
    /// without discarding live populations, velocities, or drag wake state.
    pub fn recenter(&mut self, center_xz: Vec2) {
        if self.n == 0 {
            return;
        }
        let span = self.n as f32 * self.cell_m;
        let desired_origin = center_xz - Vec2::splat(0.5 * span);
        let shift_x = ((desired_origin.x - self.origin_xz.x) / self.cell_m).round() as isize;
        let shift_z = ((desired_origin.y - self.origin_xz.y) / self.cell_m).round() as isize;
        if shift_x == 0 && shift_z == 0 {
            return;
        }
        self.origin_xz += Vec2::new(shift_x as f32 * self.cell_m, shift_z as f32 * self.cell_m);

        let n = self.n;
        let n_i = n as isize;
        let mut new_vel = vec![Vec2::ZERO; n * n];
        let mut new_drag = vec![0.0_f32; n * n];

        for nz in 0..n {
            let oz = (nz as isize + shift_z).rem_euclid(n_i) as usize;
            for nx in 0..n {
                let ox = (nx as isize + shift_x).rem_euclid(n_i) as usize;
                let dst = nz * n + nx;
                let src = oz * n + ox;
                self.f_next[dst] = self.f_curr[src];
                new_vel[dst] = self.vel[src];
                new_drag[dst] = self.drag[src];
            }
        }
        std::mem::swap(&mut self.f_curr, &mut self.f_next);
        self.vel = new_vel;
        self.drag = new_drag;
    }

    /// Advance one D2Q9 BGK step with Darcy-Forchheimer canopy drag
    /// (`-drag * |u| * u`), mass-conserving upwind open-inflow sponge collar,
    /// periodic streaming, and unconditional Mach capping (`|u| <= 0.25`).
    pub fn step(&mut self, ambient_wind: Vec2) {
        if self.n == 0 {
            return;
        }
        let n = self.n;
        let n_i = n as i32;
        let tau = self.tau.max(0.55);
        let inv_tau = 1.0 / tau;
        let u_amb = clamp_lattice_vel(ambient_wind * MPS_TO_LBM);
        let amb_mag = u_amb.length();
        let dir = if amb_mag > 1e-6 {
            u_amb / amb_mag
        } else {
            Vec2::ZERO
        };

        for z in 0..n {
            for x in 0..n {
                let idx = z * n + x;
                let fi = self.f_curr[idx];

                let mut rho = 0.0_f32;
                let mut mx = 0.0_f32;
                let mut mz = 0.0_f32;
                for i in 0..9 {
                    rho += fi[i];
                    mx += fi[i] * CX[i] as f32;
                    mz += fi[i] * CZ[i] as f32;
                }
                let inv_rho = if rho > 1e-6 { 1.0 / rho } else { 0.0 };
                let mut u = clamp_lattice_vel(Vec2::new(mx * inv_rho, mz * inv_rho));

                // Semi-implicit Darcy-Forchheimer porous canopy drag sink: -drag * |u| * u.
                let spd = u.length();
                let d = self.drag[idx];
                if d > 0.0 && spd > 1e-7 {
                    u /= 1.0 + d * spd;
                }

                // Mass-conserving open-inflow sponge collar on the 2-cell upwind border.
                let is_upwind_edge = amb_mag > 1e-6
                    && ((x < 2 && dir.x > 0.25)
                        || (x + 2 >= n && dir.x < -0.25)
                        || (z < 2 && dir.y > 0.25)
                        || (z + 2 >= n && dir.y < -0.25));
                if is_upwind_edge {
                    u += (u_amb - u) * INFLOW_SPONGE_ALPHA;
                }

                u = clamp_lattice_vel(u);
                self.vel[idx] = u * LBM_TO_MPS;

                let u2 = u.length_squared();
                for i in 0..9 {
                    let cu = CX[i] as f32 * u.x + CZ[i] as f32 * u.y;
                    let f_eq = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                    let f_post = fi[i] - (fi[i] - f_eq) * inv_tau;
                    let nx = (x as i32 + CX[i] + n_i) % n_i;
                    let nz = (z as i32 + CZ[i] + n_i) % n_i;
                    self.f_next[nz as usize * n + nx as usize][i] = f_post;
                }
            }
        }
        std::mem::swap(&mut self.f_curr, &mut self.f_next);
    }

    /// Total conserved lattice fluid mass across all cells and directions.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        let mut sum = 0.0_f64;
        for cell in &self.f_curr {
            for &f in cell {
                sum += f as f64;
            }
        }
        sum
    }

    /// Bilinearly sample local physical wind velocity `(vx, vz)` in m/s at `world_xz`.
    #[must_use]
    pub fn sample_wind(&self, world_xz: Vec2) -> Vec2 {
        if self.n == 0 || !world_xz.is_finite() {
            return Vec2::ZERO;
        }
        if self.n == 1 {
            return self.vel[0];
        }
        let n = self.n;
        let max_idx = (n - 1) as f32;
        let gx = ((world_xz.x - self.origin_xz.x) / self.cell_m - 0.5).clamp(0.0, max_idx);
        let gz = ((world_xz.y - self.origin_xz.y) / self.cell_m - 0.5).clamp(0.0, max_idx);

        let x0 = gx.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(n - 1);
        let z1 = (z0 + 1).min(n - 1);
        let fx = gx - x0 as f32;
        let fz = gz - z0 as f32;

        let v00 = self.vel[z0 * n + x0];
        let v10 = self.vel[z0 * n + x1];
        let v01 = self.vel[z1 * n + x0];
        let v11 = self.vel[z1 * n + x1];

        let top = v00.lerp(v10, fx);
        let bot = v01.lerp(v11, fx);
        top.lerp(bot, fz)
    }

    /// Modulate a baseline [`KoopmanWind64`] descriptor with the local wake
    /// velocity at `world_xz`, scaling `mode_gain` by `local_speed / ambient_speed`
    /// and aligning `wind_dir_xz` to the deflected wake direction.
    #[must_use]
    pub fn couple_to_koopman(
        &self,
        base: &KoopmanWind64,
        world_xz: Vec2,
        ambient_wind: Vec2,
    ) -> KoopmanWind64 {
        let ambient_speed = ambient_wind.length();
        if ambient_speed <= 1e-5 {
            return *base;
        }
        let local = self.sample_wind(world_xz);
        let local_speed = local.length();
        let ratio = (local_speed / ambient_speed).clamp(0.05, 1.8);

        let mut out = *base;
        for gain in &mut out.mode_gain {
            *gain *= ratio;
        }
        if local_speed > 1e-4 {
            out.wind_dir_xz = (local / local_speed).to_array();
        }
        out
    }

    /// Read-only view of the rasterized Beer-Lambert canopy drag field for GPU upload.
    #[must_use]
    pub fn gpu_drag_field(&self) -> &[f32] {
        &self.drag
    }

    /// Packed velocity/wake field for GPU upload: `[ux, uz, speed, drag]` per cell.
    #[must_use]
    pub fn gpu_velocity_field(&self) -> Vec<[f32; 4]> {
        self.vel
            .iter()
            .zip(self.drag.iter())
            .map(|(v, &d)| [v.x, v.y, v.length(), d])
            .collect()
    }
}

#[inline]
fn clamp_lattice_vel(u: Vec2) -> Vec2 {
    let spd_sq = u.length_squared();
    if spd_sq > LBM_MAX_U * LBM_MAX_U {
        u * (LBM_MAX_U / spd_sq.sqrt())
    } else {
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_treeline(grid_n: usize, cell_m: f32) -> Vec<CanopyObstacle> {
        let cx = grid_n as f32 * cell_m * 0.42;
        let cz_start = grid_n as f32 * cell_m * 0.34;
        let cz_end = grid_n as f32 * cell_m * 0.66;
        let mut obs = Vec::new();
        let mut z = cz_start;
        while z <= cz_end {
            obs.push(CanopyObstacle {
                xz: Vec2::new(cx, z),
                radius_m: 4.0,
                lai: 6.0,
            });
            z += 3.0;
        }
        obs
    }

    #[test]
    fn d2q9_mass_conservation_under_open_and_canopy_flow() {
        let ambient = Vec2::new(12.0, 0.0);

        // Open field (zero canopy drag).
        let mut open = PorousWindGrid::new(32, 2.0);
        let mass_open_0 = open.total_mass();
        for _ in 0..40 {
            open.step(ambient);
        }
        let drift_open = (open.total_mass() - mass_open_0).abs() / mass_open_0;
        assert!(
            drift_open < 1e-3,
            "open-field D2Q9 mass drift {drift_open:.3e} exceeded 1e-3"
        );

        // Dense canopy barrier.
        let mut canopy = PorousWindGrid::new(32, 2.0);
        canopy.rasterize_canopy_drag(&make_treeline(32, 2.0), 0.6);
        let mass_canopy_0 = canopy.total_mass();
        for _ in 0..40 {
            canopy.step(ambient);
        }
        let drift_canopy = (canopy.total_mass() - mass_canopy_0).abs() / mass_canopy_0;
        assert!(
            drift_canopy < 1e-3,
            "canopy D2Q9 mass drift {drift_canopy:.3e} exceeded 1e-3"
        );
    }

    #[test]
    fn dense_treeline_shelters_leeward_wind_and_creates_edge_shear() {
        let n = 48;
        let cell_m = 2.0;
        let mut grid = PorousWindGrid::new(n, cell_m);
        grid.rasterize_canopy_drag(&make_treeline(n, cell_m), 0.6);

        let ambient = Vec2::new(12.0, 0.0);
        for _ in 0..160 {
            grid.step(ambient);
        }

        let windward = grid.sample_wind(Vec2::new(24.0, 48.0));
        let leeward = grid.sample_wind(Vec2::new(50.0, 48.0));
        assert!(
            windward.length() > 1.0,
            "windward flow did not develop: {windward:?}"
        );
        assert!(
            leeward.length() < 0.70 * windward.length(),
            "expected leeward speed < 0.70 * windward (got leeward={}, windward={})",
            leeward.length(),
            windward.length()
        );

        let top_edge = grid.sample_wind(Vec2::new(42.0, 28.0));
        let bot_edge = grid.sample_wind(Vec2::new(42.0, 68.0));
        assert!(
            top_edge.y.abs() > 0.1 && bot_edge.y.abs() > 0.1,
            "expected non-zero edge cross-velocity shear: top={top_edge:?}, bot={bot_edge:?}"
        );
        assert!(
            top_edge.y * bot_edge.y < 0.0,
            "expected opposite deflection signs across treeline edges: top={top_edge:?}, bot={bot_edge:?}"
        );

        // Unconditional Mach cap check across GPU upload buffer.
        for v in grid.gpu_velocity_field() {
            assert!(
                v[2] <= LBM_MAX_WIND_MPS + 1e-3,
                "velocity magnitude {} exceeded Mach stability cap {}",
                v[2],
                LBM_MAX_WIND_MPS
            );
        }
    }

    #[test]
    fn toroidal_recenter_preserves_wake_pattern() {
        let mut grid = PorousWindGrid::new(32, 2.0);
        grid.rasterize_canopy_drag(
            &[CanopyObstacle {
                xz: Vec2::new(32.0, 32.0),
                radius_m: 5.0,
                lai: 6.0,
            }],
            0.6,
        );
        let ambient = Vec2::new(10.0, 0.0);
        for _ in 0..60 {
            grid.step(ambient);
        }

        let probes = [
            Vec2::new(22.0, 32.0),
            Vec2::new(38.0, 32.0),
            Vec2::new(32.0, 24.0),
            Vec2::new(32.0, 40.0),
        ];
        let before: Vec<Vec2> = probes.iter().map(|&p| grid.sample_wind(p)).collect();

        // Shift grid center by (+6 m, -4 m) = (+3, -2) whole cells.
        grid.recenter(Vec2::new(38.0, 28.0));
        assert_eq!(grid.origin_xz(), Vec2::new(6.0, -4.0));

        for (p, &v_before) in probes.iter().zip(before.iter()) {
            let v_after = grid.sample_wind(*p);
            assert!(
                (v_after - v_before).length() < 1e-5,
                "recenter shifted wake at {p:?}: before={v_before:?}, after={v_after:?}"
            );
        }
    }

    #[test]
    fn couple_to_koopman_attenuates_leeward_sway() {
        let n = 48;
        let cell_m = 2.0;
        let mut grid = PorousWindGrid::new(n, cell_m);
        grid.rasterize_canopy_drag(&make_treeline(n, cell_m), 0.6);

        let ambient = Vec2::new(12.0, 0.0);
        for _ in 0..160 {
            grid.step(ambient);
        }

        let base = KoopmanWind64 {
            mode_omega: [1.5, 3.2, 6.5, 11.7],
            mode_phase: [0.2, 1.1, 2.3, 3.7],
            mode_gain: [0.55, 0.28, 0.12, 0.05],
            wind_dir_xz: [1.0, 0.0],
            seasonal_hue_shift_deg: 0.0,
            snow_droop: 0.1,
        };

        let windward = grid.couple_to_koopman(&base, Vec2::new(24.0, 48.0), ambient);
        let leeward = grid.couple_to_koopman(&base, Vec2::new(50.0, 48.0), ambient);
        let edge = grid.couple_to_koopman(&base, Vec2::new(42.0, 28.0), ambient);

        assert!(
            leeward.mode_gain[0] < 0.70 * windward.mode_gain[0],
            "expected leeward Koopman gain < 0.70 * windward (got {} vs {})",
            leeward.mode_gain[0],
            windward.mode_gain[0]
        );
        let edge_dir = Vec2::from_array(edge.wind_dir_xz);
        assert!(
            (edge_dir.length() - 1.0).abs() < 1e-4,
            "coupled wind_dir_xz must remain normalized: {edge_dir:?}"
        );
        assert!(
            edge_dir.y.abs() > 0.01,
            "expected deflected wake wind_dir_xz at treeline edge: {edge_dir:?}"
        );
    }

    #[test]
    fn wind_lbm_wgsl_validates_with_naga() {
        let src = include_str!("shaders/wind_lbm.wgsl");
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("wind_lbm.wgsl parse failed: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("wind_lbm.wgsl validation failed: {}", e.emit_to_string(src)));
        assert!(
            module
                .entry_points
                .iter()
                .any(|ep| ep.name == "cs_lbm_collide_stream"
                    && ep.stage == naga::ShaderStage::Compute
                    && ep.workgroup_size == [8, 8, 1]),
            "wind_lbm.wgsl missing compute entry point cs_lbm_collide_stream [8, 8, 1]"
        );
    }
}
