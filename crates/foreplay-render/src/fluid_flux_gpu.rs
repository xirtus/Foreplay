// SPDX-License-Identifier: MPL-2.0
//! FluidFlux 2D Shallow-Water Saint-Venant GPU Compute Solver (`MPL-2.0`).
//!
//! Hardware `wgpu 30` ping-pong compute implementation of a conservative 2D virtual-pipe
//! shallow-water solver inspired by **FluidFlux** (`BP_FluxSimulationDomain`) and Mei, Decaudin
//! & Hu's virtual pipe model:
//!
//! - **Virtual Pipe Flux Integration (`cs_flux_pipes`):** updates 4-way volumetric outflows
//!   `(left, right, top, bottom)` from hydrostatic surface head gradients `(terrain + depth)`
//!   with viscous damping, obstacle-mask blocking, steep-drop velocity clamping, and strict
//!   CFL volume-conservation scaling
//!   `K = min(1.0, water_depth * cell_area / (outflow_sum * dt))` so depths never go negative,
//!   never explode, and conserve total water mass across closed boundaries.
//! - **Height, Velocity, Wet-Sand & Foam Pass (`cs_flux_height_velocity`):** integrates
//!   net pipe flux divergence into `water_depth`, recovers horizontal velocity `(vel_x, vel_z)`,
//!   updates `wetness_mask` (instant saturation when `water_depth > 0.005`, smooth exponential
//!   drying when dry so wet darkened sand persists after swash recedes), detects breaking-wave
//!   crests & shoreline turbulence from `div(v)` and surface steepness, and semi-Lagrangian
//!   advects `foam_density` with exponential decay.
//! - **Impulse Injection (`cs_flux_inject_impulse`):** injects radial footsteps/splashes,
//!   continuous waterfall/river sources, and coastal wave-maker boundary surges directly into
//!   the active GPU cell buffer.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;

/// Default simulation grid width in cells.
pub const DEFAULT_FLUID_FLUX_WIDTH: u32 = 128;

/// Default simulation grid height in cells.
pub const DEFAULT_FLUID_FLUX_HEIGHT: u32 = 128;

/// Default wet-sand saturation depth threshold in meters (`5 mm`).
pub const DEFAULT_WET_DEPTH_THRESHOLD_M: f32 = 0.005;

/// Compute workgroup X/Y dimension (`8×8 = 64` threads per workgroup).
const WORKGROUP_DIM: u32 = 8;

// ============================================================================
// 1. Configuration & GPU-Shared Data Structures
// ============================================================================

/// Configuration for the GPU 2D shallow-water solver ([`FluidFluxGpu`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidFluxGpuConfig {
    /// Grid resolution along X (default `128`, minimum `2`).
    pub width: u32,
    /// Grid resolution along Z (default `128`, minimum `2`).
    pub height: u32,
    /// Horizontal cell spacing in meters (default `0.5`, minimum `0.05`).
    pub cell_size: f32,
    /// Gravitational acceleration in `m/s²` (default `9.81`).
    pub gravity: f32,
    /// Pipe flux viscous damping rate in `1/s` (default `0.15`).
    pub flux_damping: f32,
    /// Maximum horizontal fluid velocity clamp in `m/s` (default `12.0`).
    pub max_velocity: f32,
    /// Water depth threshold above which terrain/sand saturates to `wetness_mask = 1.0` (default `0.005` m).
    pub wet_depth_threshold: f32,
    /// Exponential drying rate of `wetness_mask` in `1/s` when dry (default `0.08`).
    pub wetness_dry_rate: f32,
    /// Surface slope threshold above which waves are classified as breaking crests (default `0.25`).
    pub breaking_steepness_threshold: f32,
    /// Shallow depth threshold in meters below which moving water generates shoreline foam (default `0.35`).
    pub shoreline_foam_depth: f32,
    /// Foam production gain from breaking-wave crests & convergence in `1/s` (default `2.2`).
    pub foam_wave_generate: f32,
    /// Foam production gain from shallow shoreline swash in `1/m` (default `1.6`).
    pub foam_shallow_generate: f32,
    /// Exponential foam decay rate in `1/s` (default `0.45`).
    pub foam_decay: f32,
}

impl Default for FluidFluxGpuConfig {
    fn default() -> Self {
        Self {
            width: DEFAULT_FLUID_FLUX_WIDTH,
            height: DEFAULT_FLUID_FLUX_HEIGHT,
            cell_size: 0.5,
            gravity: 9.81,
            flux_damping: 0.15,
            max_velocity: 12.0,
            wet_depth_threshold: DEFAULT_WET_DEPTH_THRESHOLD_M,
            wetness_dry_rate: 0.08,
            breaking_steepness_threshold: 0.25,
            shoreline_foam_depth: 0.35,
            foam_wave_generate: 2.2,
            foam_shallow_generate: 1.6,
            foam_decay: 0.45,
        }
    }
}

impl FluidFluxGpuConfig {
    /// Returns sanitized grid dimensions `(width, height)` clamped to `>= 2`.
    #[inline]
    #[must_use]
    pub const fn sanitized_dims(&self) -> (u32, u32) {
        let w = if self.width < 2 { 2 } else { self.width };
        let h = if self.height < 2 { 2 } else { self.height };
        (w, h)
    }

    /// Total number of cells (`width * height`).
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        let (w, h) = self.sanitized_dims();
        (w as usize) * (h as usize)
    }

    /// Horizontal cell area `cell_size²` in `m²`.
    #[inline]
    #[must_use]
    pub fn cell_area(&self) -> f32 {
        let dx = self.cell_size.max(0.05);
        dx * dx
    }

    /// Pack solver constants and timestep `dt` into GPU uniform layout.
    #[must_use]
    pub fn to_gpu_uniforms(&self, dt: f32) -> GpuFluxUniforms {
        let (w, h) = self.sanitized_dims();
        let dx = self.cell_size.max(0.05);
        GpuFluxUniforms {
            dims: [w, h, 0, 0],
            sim_params: [
                dx,
                dt.max(1e-5),
                self.gravity.max(0.01),
                self.flux_damping.max(0.0),
            ],
            wet_params: [
                self.max_velocity.max(0.1),
                self.wet_depth_threshold.max(1e-5),
                self.wetness_dry_rate.max(0.0),
                self.breaking_steepness_threshold.max(0.01),
            ],
            foam_params: [
                self.shoreline_foam_depth.max(0.01),
                self.foam_wave_generate.max(0.0),
                self.foam_shallow_generate.max(0.0),
                self.foam_decay.max(0.0),
            ],
        }
    }
}

/// Per-cell shallow-water state stored in ping-pong GPU storage buffers (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxCell {
    /// Terrain bed elevation in meters.
    pub terrain_height: f32,
    /// Water column depth `h >= 0` in meters.
    pub water_depth: f32,
    /// Horizontal flow velocity along `+X` in `m/s`.
    pub vel_x: f32,
    /// Horizontal flow velocity along `+Z` in `m/s`.
    pub vel_z: f32,
    /// Advected breaking-wave and shoreline foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Persistent wet-sand absorption mask in `[0.0, 1.0]`.
    pub wetness_mask: f32,
    /// Obstacle wall mask (`0.0` = open fluid cell, `>= 0.5` = solid no-flow obstacle).
    pub obstacle_mask: f32,
    /// Instantaneous breaking-wave crest / convergence intensity in `[0.0, 1.0]`.
    pub breaking_crest: f32,
}

/// Per-cell 4-way virtual pipe outflow fluxes in `m³/s` (`16` bytes, all `>= 0.0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxPipes {
    /// Outflow flux toward `(x - 1, z)` in `m³/s`.
    pub flux_left: f32,
    /// Outflow flux toward `(x + 1, z)` in `m³/s`.
    pub flux_right: f32,
    /// Outflow flux toward `(x, z - 1)` in `m³/s`.
    pub flux_top: f32,
    /// Outflow flux toward `(x, z + 1)` in `m³/s`.
    pub flux_bottom: f32,
}

/// GPU uniform block for shallow-water integration (`64` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxUniforms {
    /// `[width, height, _pad0, _pad1]`
    pub dims: [u32; 4],
    /// `[cell_size, dt, gravity, flux_damping]`
    pub sim_params: [f32; 4],
    /// `[max_velocity, wet_depth_threshold, wetness_dry_rate, breaking_steepness_threshold]`
    pub wet_params: [f32; 4],
    /// `[shoreline_foam_depth, foam_wave_generate, foam_shallow_generate, foam_decay]`
    pub foam_params: [f32; 4],
}

/// Impulse injection mode executed by `cs_flux_inject_impulse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FluxImpulseKind {
    /// Radial footstep, swimming splash, or stone drop with quadratic radial falloff.
    RadialSplash = 0,
    /// Continuous waterfall or river source adding depth, directional velocity, and foam.
    Waterfall = 1,
    /// Coastal wave-maker injecting a shoreline surge strip along a domain boundary.
    CoastalWaveMaker = 2,
}

/// Boundary edge targeted by [`FluxImpulseKind::CoastalWaveMaker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FluxWaveEdge {
    /// Left boundary (`x = 0`, pushes `+X`).
    Left = 0,
    /// Right boundary (`x = width - 1`, pushes `-X`).
    Right = 1,
    /// Top boundary (`z = 0`, pushes `+Z`).
    Top = 2,
    /// Bottom boundary (`z = height - 1`, pushes `-Z`).
    Bottom = 3,
}

/// GPU uniform payload for `cs_flux_inject_impulse` (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxImpulse {
    /// `[center_x, center_z, radius_cells, depth_delta]`
    pub shape: [f32; 4],
    /// `[vel_x, vel_z, foam_boost, strength]`
    pub motion: [f32; 4],
    /// `[kind, edge, _pad0, _pad1]`
    pub flags: [u32; 4],
}

impl GpuFluxImpulse {
    /// Create a radial footstep/splash impulse at `(center_x, center_z)` in cell coordinates.
    #[must_use]
    pub fn radial_splash(
        center_x: f32,
        center_z: f32,
        radius_cells: f32,
        depth_delta: f32,
        radial_velocity: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [center_x, center_z, radius_cells.max(0.5), depth_delta],
            motion: [radial_velocity, 0.0, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::RadialSplash as u32, 0, 0, 0],
        }
    }

    /// Create a waterfall / river inflow impulse adding depth and directional velocity.
    #[must_use]
    pub fn waterfall(
        center_x: f32,
        center_z: f32,
        radius_cells: f32,
        depth_delta: f32,
        vel_x: f32,
        vel_z: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [center_x, center_z, radius_cells.max(0.5), depth_delta],
            motion: [vel_x, vel_z, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::Waterfall as u32, 0, 0, 0],
        }
    }

    /// Create a coastal wave-maker surge along a domain boundary edge.
    #[must_use]
    pub fn coastal_wave_maker(
        edge: FluxWaveEdge,
        band_cells: f32,
        depth_delta: f32,
        inward_velocity: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [0.0, 0.0, band_cells.max(1.0), depth_delta],
            motion: [inward_velocity, 0.0, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::CoastalWaveMaker as u32, edge as u32, 0, 0],
        }
    }
}

/// CPU readback snapshot of [`FluidFluxGpu`] cell state.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidFluxReadback {
    /// Grid width in cells.
    pub width: u32,
    /// Grid height in cells.
    pub height: u32,
    /// Cell spacing in meters.
    pub cell_size: f32,
    /// Row-major cell state (`width * height`).
    pub cells: Vec<GpuFluxCell>,
}

impl FluidFluxReadback {
    /// Access cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn cell(&self, x: u32, z: u32) -> &GpuFluxCell {
        let idx = (z as usize) * (self.width as usize) + (x as usize);
        &self.cells[idx]
    }

    /// Total water volume across the grid in `m³` (accumulated in `f64`).
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        let cell_area = f64::from(self.cell_size) * f64::from(self.cell_size);
        let depth_sum: f64 = self.cells.iter().map(|c| f64::from(c.water_depth)).sum();
        depth_sum * cell_area
    }

    /// Minimum water depth across all cells.
    #[must_use]
    pub fn min_depth(&self) -> f32 {
        self.cells
            .iter()
            .map(|c| c.water_depth)
            .fold(f32::INFINITY, f32::min)
    }

    /// Maximum water depth across all cells.
    #[must_use]
    pub fn max_depth(&self) -> f32 {
        self.cells
            .iter()
            .map(|c| c.water_depth)
            .fold(0.0_f32, f32::max)
    }
}

// ============================================================================
// 2. WGSL Compute Shaders (Pipe Flux, Height/Velocity/Wet/Foam, Impulse)
// ============================================================================

/// Complete WGSL source containing all three FluidFlux shallow-water compute entry points:
/// - `cs_flux_pipes`
/// - `cs_flux_height_velocity`
/// - `cs_flux_inject_impulse`
pub const FLUID_FLUX_GPU_WGSL: &str = r#"
struct FluxUniforms {
    dims: vec4<u32>,        // [width, height, _, _]
    sim_params: vec4<f32>,  // [cell_size, dt, gravity, flux_damping]
    wet_params: vec4<f32>,  // [max_velocity, wet_depth_threshold, wetness_dry_rate, breaking_steepness_threshold]
    foam_params: vec4<f32>, // [shoreline_foam_depth, foam_wave_generate, foam_shallow_generate, foam_decay]
};

struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

struct FluxPipes {
    flux_left: f32,
    flux_right: f32,
    flux_top: f32,
    flux_bottom: f32,
};

struct FluxImpulse {
    shape: vec4<f32>,  // [center_x, center_z, radius_cells, depth_delta]
    motion: vec4<f32>, // [vel_x_or_radial, vel_z, foam_boost, strength]
    flags: vec4<u32>,  // [kind, edge, _, _]
};

@group(0) @binding(0) var<uniform> u_flux: FluxUniforms;

// Pass 1 (cs_flux_pipes) bindings
@group(0) @binding(1) var<storage, read> cells_in: array<FluxCell>;
@group(0) @binding(2) var<storage, read> pipes_in: array<FluxPipes>;
@group(0) @binding(3) var<storage, read_write> pipes_out: array<FluxPipes>;

// Pass 2 (cs_flux_height_velocity) bindings
@group(0) @binding(4) var<storage, read_write> cells_out: array<FluxCell>;

// Pass 3 (cs_flux_inject_impulse) bindings
@group(0) @binding(5) var<uniform> u_impulse: FluxImpulse;

fn cell_index(x: u32, z: u32, w: u32) -> u32 {
    return z * w + x;
}

fn is_solid(c: FluxCell) -> bool {
    return c.obstacle_mask >= 0.5;
}

fn sample_foam_bilinear(px: f32, pz: f32, w: u32, h: u32) -> f32 {
    let max_x = f32(w - 1u);
    let max_z = f32(h - 1u);
    let cx = clamp(px, 0.0, max_x);
    let cz = clamp(pz, 0.0, max_z);

    let x0 = u32(floor(cx));
    let z0 = u32(floor(cz));
    let x1 = min(x0 + 1u, w - 1u);
    let z1 = min(z0 + 1u, h - 1u);

    let fx = cx - f32(x0);
    let fz = cz - f32(z0);

    let f00 = cells_in[cell_index(x0, z0, w)].foam_density;
    let f10 = cells_in[cell_index(x1, z0, w)].foam_density;
    let f01 = cells_in[cell_index(x0, z1, w)].foam_density;
    let f11 = cells_in[cell_index(x1, z1, w)].foam_density;

    let top = mix(f00, f10, fx);
    let bot = mix(f01, f11, fx);
    return mix(top, bot, fz);
}

// ----------------------------------------------------------------------------
// Pass 1: 4-way virtual pipe outflow integration with strict CFL conservation
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_flux_pipes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);
    let c = cells_in[idx];

    if (is_solid(c) || c.water_depth <= 0.0) {
        pipes_out[idx] = FluxPipes(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let dx = u_flux.sim_params.x;
    let dt = u_flux.sim_params.y;
    let gravity = u_flux.sim_params.z;
    let damping = exp(-u_flux.sim_params.w * dt);
    let max_vel = u_flux.wet_params.x;
    let cell_area = dx * dx;

    let prev = pipes_in[idx];
    let head_c = c.terrain_height + c.water_depth;
    // Maximum per-pipe volumetric flux from velocity clamp (before K conservation scaling)
    let max_pipe_flux = max_vel * dx * max(c.water_depth, 0.05);

    var f_left = 0.0;
    if (x > 0u) {
        let n = cells_in[cell_index(x - 1u, z, w)];
        if (!is_solid(n)) {
            let head_n = n.terrain_height + n.water_depth;
            let dh = head_c - head_n;
            let h_face = max(0.5 * (c.water_depth + n.water_depth), 0.02);
            // Cross-sectional area A = dx * h_face, pipe length l = dx => A / l = h_face (units: m^3/s)
            let raw = prev.flux_left * damping + dt * gravity * h_face * dh;
            f_left = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_right = 0.0;
    if (x + 1u < w) {
        let n = cells_in[cell_index(x + 1u, z, w)];
        if (!is_solid(n)) {
            let head_n = n.terrain_height + n.water_depth;
            let dh = head_c - head_n;
            let h_face = max(0.5 * (c.water_depth + n.water_depth), 0.02);
            let raw = prev.flux_right * damping + dt * gravity * h_face * dh;
            f_right = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_top = 0.0;
    if (z > 0u) {
        let n = cells_in[cell_index(x, z - 1u, w)];
        if (!is_solid(n)) {
            let head_n = n.terrain_height + n.water_depth;
            let dh = head_c - head_n;
            let h_face = max(0.5 * (c.water_depth + n.water_depth), 0.02);
            let raw = prev.flux_top * damping + dt * gravity * h_face * dh;
            f_top = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_bottom = 0.0;
    if (z + 1u < h) {
        let n = cells_in[cell_index(x, z + 1u, w)];
        if (!is_solid(n)) {
            let head_n = n.terrain_height + n.water_depth;
            let dh = head_c - head_n;
            let h_face = max(0.5 * (c.water_depth + n.water_depth), 0.02);
            let raw = prev.flux_bottom * damping + dt * gravity * h_face * dh;
            f_bottom = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    // Strict CFL volume-conservation scaling factor:
    // K = min(1.0, depth * cell_area / (outflow_sum * dt))
    let outflow_sum = f_left + f_right + f_top + f_bottom;
    var k_scale = 0.0;
    if (outflow_sum > 1e-8) {
        k_scale = min(1.0, (c.water_depth * cell_area) / (outflow_sum * dt));
    }

    pipes_out[idx] = FluxPipes(
        f_left * k_scale,
        f_right * k_scale,
        f_top * k_scale,
        f_bottom * k_scale
    );
}

// ----------------------------------------------------------------------------
// Pass 2: Depth & velocity integration, wet-sand mask, breaking crest & foam
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_flux_height_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);
    let c = cells_in[idx];

    let dx = u_flux.sim_params.x;
    let dt = u_flux.sim_params.y;
    let max_vel = u_flux.wet_params.x;
    let wet_thresh = u_flux.wet_params.y;
    let wet_dry_rate = u_flux.wet_params.z;
    let break_steep_thresh = u_flux.wet_params.w;

    let shore_depth = u_flux.foam_params.x;
    let foam_wave_gen = u_flux.foam_params.y;
    let foam_shallow_gen = u_flux.foam_params.z;
    let foam_decay = u_flux.foam_params.w;

    if (is_solid(c)) {
        var out_solid = c;
        out_solid.water_depth = 0.0;
        out_solid.vel_x = 0.0;
        out_solid.vel_z = 0.0;
        out_solid.foam_density = max(0.0, c.foam_density * exp(-foam_decay * 2.0 * dt));
        out_solid.wetness_mask = max(0.0, c.wetness_mask * exp(-wet_dry_rate * dt));
        out_solid.breaking_crest = 0.0;
        cells_out[idx] = out_solid;
        return;
    }

    let p = pipes_in[idx];

    var in_left = 0.0;
    if (x > 0u) {
        in_left = pipes_in[cell_index(x - 1u, z, w)].flux_right;
    }
    var in_right = 0.0;
    if (x + 1u < w) {
        in_right = pipes_in[cell_index(x + 1u, z, w)].flux_left;
    }
    var in_top = 0.0;
    if (z > 0u) {
        in_top = pipes_in[cell_index(x, z - 1u, w)].flux_bottom;
    }
    var in_bottom = 0.0;
    if (z + 1u < h) {
        in_bottom = pipes_in[cell_index(x, z + 1u, w)].flux_top;
    }

    let in_sum = in_left + in_right + in_top + in_bottom;
    let out_sum = p.flux_left + p.flux_right + p.flux_top + p.flux_bottom;
    let cell_area = dx * dx;

    let new_depth = max(0.0, c.water_depth + dt * (in_sum - out_sum) / cell_area);

    // Recover horizontal velocity from average net pipe flux across the cell
    let qx = 0.5 * ((in_left - p.flux_left) + (p.flux_right - in_right));
    let qz = 0.5 * ((in_top - p.flux_top) + (p.flux_bottom - in_bottom));
    let h_avg = 0.5 * (c.water_depth + new_depth);

    var vx = 0.0;
    var vz = 0.0;
    if (h_avg > 1e-4) {
        let denom = dx * h_avg;
        vx = clamp(qx / denom, -max_vel, max_vel);
        vz = clamp(qz / denom, -max_vel, max_vel);
    }

    // Wet-sand absorption mask: instant saturate when depth > wet_thresh, smooth evaporation when dry
    var wetness = c.wetness_mask;
    if (new_depth > wet_thresh) {
        wetness = 1.0;
    } else {
        wetness = max(0.0, wetness * exp(-wet_dry_rate * dt));
    }

    // Breaking-wave crest & shoreline turbulence detection via div(v) and surface steepness
    let xl = select(0u, x - 1u, x > 0u);
    let xr = min(x + 1u, w - 1u);
    let zt = select(0u, z - 1u, z > 0u);
    let zb = min(z + 1u, h - 1u);

    let cl = cells_in[cell_index(xl, z, w)];
    let cr = cells_in[cell_index(xr, z, w)];
    let ct = cells_in[cell_index(x, zt, w)];
    let cb = cells_in[cell_index(x, zb, w)];

    let div_v = ((cr.vel_x - cl.vel_x) + (cb.vel_z - ct.vel_z)) / (2.0 * dx);
    let convergence = max(0.0, -div_v);

    let eta_l = cl.terrain_height + cl.water_depth;
    let eta_r = cr.terrain_height + cr.water_depth;
    let eta_t = ct.terrain_height + ct.water_depth;
    let eta_b = cb.terrain_height + cb.water_depth;
    let grad_x = (eta_r - eta_l) / (2.0 * dx);
    let grad_z = (eta_b - eta_t) / (2.0 * dx);
    let steepness = sqrt(grad_x * grad_x + grad_z * grad_z);

    let steep_excess = max(0.0, steepness - break_steep_thresh);
    var breaking = 0.0;
    if (new_depth > 0.002) {
        breaking = clamp(steep_excess * 2.5 + convergence * 0.55, 0.0, 1.0);
    }

    let speed = sqrt(vx * vx + vz * vz);
    var shore_factor = 0.0;
    if (new_depth > 0.001 && new_depth < shore_depth) {
        shore_factor = 1.0 - (new_depth / shore_depth);
    }

    let foam_spawn = (breaking * foam_wave_gen + shore_factor * speed * foam_shallow_gen) * dt;

    // Semi-Lagrangian foam advection along horizontal velocity
    let back_x = f32(x) - (vx * dt) / dx;
    let back_z = f32(z) - (vz * dt) / dx;
    let advected_foam = sample_foam_bilinear(back_x, back_z, w, h);

    let decay_mult = select(1.8, 1.0, new_depth > 0.001);
    let new_foam = clamp(
        advected_foam * exp(-foam_decay * decay_mult * dt) + foam_spawn,
        0.0,
        1.0
    );

    cells_out[idx] = FluxCell(
        c.terrain_height,
        new_depth,
        vx,
        vz,
        new_foam,
        wetness,
        c.obstacle_mask,
        breaking
    );
}

// ----------------------------------------------------------------------------
// Pass 3: Footstep/splash, waterfall, and coastal wave-maker impulse injection
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_flux_inject_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);
    var c = cells_out[idx];

    if (is_solid(c)) {
        return;
    }

    let kind = u_impulse.flags.x;
    let edge = u_impulse.flags.y;
    let cx = u_impulse.shape.x;
    let cz = u_impulse.shape.y;
    let radius = max(u_impulse.shape.z, 0.5);
    let depth_delta = u_impulse.shape.w;
    let v_param_x = u_impulse.motion.x;
    let v_param_z = u_impulse.motion.y;
    let foam_boost = u_impulse.motion.z;
    let max_vel = u_flux.wet_params.x;
    let wet_thresh = u_flux.wet_params.y;

    var weight = 0.0;
    var add_vx = 0.0;
    var add_vz = 0.0;

    if (kind == 0u) {
        // RadialSplash: footsteps, swimming splashes, stone drops
        let dx_c = f32(x) - cx;
        let dz_c = f32(z) - cz;
        let dist = sqrt(dx_c * dx_c + dz_c * dz_c);
        if (dist <= radius) {
            let t = 1.0 - dist / radius;
            weight = t * t;
            if (dist > 1e-4) {
                add_vx = (dx_c / dist) * v_param_x * weight;
                add_vz = (dz_c / dist) * v_param_x * weight;
            }
        }
    } else if (kind == 1u) {
        // Waterfall / directional source
        let dx_c = f32(x) - cx;
        let dz_c = f32(z) - cz;
        let dist = sqrt(dx_c * dx_c + dz_c * dz_c);
        if (dist <= radius) {
            let t = 1.0 - dist / radius;
            weight = t * t;
            add_vx = v_param_x * weight;
            add_vz = v_param_z * weight;
        }
    } else {
        // CoastalWaveMaker: smooth surge strip along domain edge
        var edge_dist = f32(x);
        var dir_x = 1.0;
        var dir_z = 0.0;
        if (edge == 1u) {
            edge_dist = f32(w - 1u - x);
            dir_x = -1.0;
            dir_z = 0.0;
        } else if (edge == 2u) {
            edge_dist = f32(z);
            dir_x = 0.0;
            dir_z = 1.0;
        } else if (edge == 3u) {
            edge_dist = f32(h - 1u - z);
            dir_x = 0.0;
            dir_z = -1.0;
        }
        if (edge_dist <= radius) {
            let t = 1.0 - edge_dist / radius;
            weight = t * t;
            add_vx = dir_x * v_param_x * weight;
            add_vz = dir_z * v_param_x * weight;
        }
    }

    if (weight > 0.0) {
        c.water_depth = max(0.0, c.water_depth + depth_delta * weight);
        c.vel_x = clamp(c.vel_x + add_vx, -max_vel, max_vel);
        c.vel_z = clamp(c.vel_z + add_vz, -max_vel, max_vel);
        c.foam_density = clamp(c.foam_density + foam_boost * weight, 0.0, 1.0);
        if (c.water_depth > wet_thresh) {
            c.wetness_mask = 1.0;
        }
        cells_out[idx] = c;
    }
}
"#;

// ============================================================================
// 3. Hardware wgpu 30 Ping-Pong Compute Pipeline
// ============================================================================

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Persistent `wgpu 30` ping-pong 2D shallow-water GPU compute solver.
///
/// Allocates ping-pong cell/pipe storage buffers and bind groups once at initialization and
/// executes [`Self::step_gpu`] / [`Self::step_substeps`] with zero steady-state allocations.
#[derive(Debug)]
pub struct FluidFluxGpu {
    config: FluidFluxGpuConfig,
    active_index: usize,
    uniform_buf: wgpu::Buffer,
    impulse_buf: wgpu::Buffer,
    cell_buffers: [wgpu::Buffer; 2],
    pipe_buffers: [wgpu::Buffer; 2],
    pipe_flux_pipes: wgpu::ComputePipeline,
    pipe_height_velocity: wgpu::ComputePipeline,
    pipe_inject_impulse: wgpu::ComputePipeline,
    bg_pipes: [wgpu::BindGroup; 2],
    bg_height_velocity: [wgpu::BindGroup; 2],
    bg_impulse: [wgpu::BindGroup; 2],
}

impl FluidFluxGpu {
    /// Allocate GPU ping-pong buffers and compile all three FluidFlux compute pipelines.
    ///
    /// If `initial_cells` is `Some`, its length must equal `config.cell_count()`; otherwise the
    /// grid starts with flat zero-height dry cells.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        config: FluidFluxGpuConfig,
        initial_cells: Option<&[GpuFluxCell]>,
    ) -> Self {
        let count = config.cell_count();
        let default_cells;
        let init_slice: &[GpuFluxCell] = match initial_cells {
            Some(cells) => {
                assert_eq!(
                    cells.len(),
                    count,
                    "initial_cells length ({}) must equal width * height ({count})",
                    cells.len()
                );
                cells
            }
            None => {
                default_cells = vec![GpuFluxCell::default(); count];
                &default_cells
            }
        };

        let zero_pipes = vec![GpuFluxPipes::default(); count];
        let uniforms = config.to_gpu_uniforms(1.0 / 60.0);
        let default_impulse = GpuFluxImpulse::default();

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let impulse_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_impulse"),
            contents: bytemuck::bytes_of(&default_impulse),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cell_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let cell_buf_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_cells_0"),
            contents: bytemuck::cast_slice(init_slice),
            usage: cell_usage,
        });
        let cell_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_cells_1"),
            contents: bytemuck::cast_slice(init_slice),
            usage: cell_usage,
        });

        let pipe_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let pipe_buf_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_pipes_0"),
            contents: bytemuck::cast_slice(&zero_pipes),
            usage: pipe_usage,
        });
        let pipe_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_pipes_1"),
            contents: bytemuck::cast_slice(&zero_pipes),
            usage: pipe_usage,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_flux_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLUX_GPU_WGSL.into()),
        });

        // Pipeline 1: cs_flux_pipes (bindings 0, 1, 2, 3)
        let bgl_pipes = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_pipes"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        });
        let pl_pipes = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_pipes"),
            bind_group_layouts: &[Some(&bgl_pipes)],
            immediate_size: 0,
        });
        let pipe_flux_pipes = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_flux_pipes"),
            layout: Some(&pl_pipes),
            module: &shader,
            entry_point: Some("cs_flux_pipes"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pipeline 2: cs_flux_height_velocity (bindings 0, 1, 2, 4)
        let bgl_hv = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_height_velocity"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(4, false),
            ],
        });
        let pl_hv = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_height_velocity"),
            bind_group_layouts: &[Some(&bgl_hv)],
            immediate_size: 0,
        });
        let pipe_height_velocity =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_flux_height_velocity"),
                layout: Some(&pl_hv),
                module: &shader,
                entry_point: Some("cs_flux_height_velocity"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Pipeline 3: cs_flux_inject_impulse (bindings 0, 4, 5)
        let bgl_imp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_impulse"),
            entries: &[bgl_uniform(0), bgl_storage(4, false), bgl_uniform(5)],
        });
        let pl_imp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_impulse"),
            bind_group_layouts: &[Some(&bgl_imp)],
            immediate_size: 0,
        });
        let pipe_inject_impulse =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_flux_inject_impulse"),
                layout: Some(&pl_imp),
                module: &shader,
                entry_point: Some("cs_flux_inject_impulse"),
                compilation_options: Default::default(),
                cache: None,
            });

        let cell_buffers = [cell_buf_0, cell_buf_1];
        let pipe_buffers = [pipe_buf_0, pipe_buf_1];

        // Pre-build both ping-pong phases (phase 0: 0 -> 1, phase 1: 1 -> 0)
        let bg_pipes = [0usize, 1usize].map(|p| {
            let next = 1 - p;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_pipes"),
                layout: &bgl_pipes,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pipe_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pipe_buffers[next].as_entire_binding(),
                    },
                ],
            })
        });

        let bg_height_velocity = [0usize, 1usize].map(|p| {
            let next = 1 - p;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_height_velocity"),
                layout: &bgl_hv,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pipe_buffers[next].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_buffers[next].as_entire_binding(),
                    },
                ],
            })
        });

        let bg_impulse = [0usize, 1usize].map(|p| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_impulse"),
                layout: &bgl_imp,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: impulse_buf.as_entire_binding(),
                    },
                ],
            })
        });

        Self {
            config,
            active_index: 0,
            uniform_buf,
            impulse_buf,
            cell_buffers,
            pipe_buffers,
            pipe_flux_pipes,
            pipe_height_velocity,
            pipe_inject_impulse,
            bg_pipes,
            bg_height_velocity,
            bg_impulse,
        }
    }

    /// Current solver configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidFluxGpuConfig {
        &self.config
    }

    /// Active ping-pong cell storage buffer (`GpuFluxCell` array of length `width * height`).
    #[inline]
    #[must_use]
    pub fn active_cell_buffer(&self) -> &wgpu::Buffer {
        &self.cell_buffers[self.active_index]
    }

    /// Active ping-pong virtual pipe storage buffer (`GpuFluxPipes` array of length `width * height`).
    #[inline]
    #[must_use]
    pub fn active_pipe_buffer(&self) -> &wgpu::Buffer {
        &self.pipe_buffers[self.active_index]
    }

    /// Dispatch workgroup counts `(wg_x, wg_y)` covering the grid.
    #[inline]
    #[must_use]
    const fn workgroup_dims(&self) -> (u32, u32) {
        let (w, h) = self.config.sanitized_dims();
        (w.div_ceil(WORKGROUP_DIM), h.div_ceil(WORKGROUP_DIM))
    }

    /// Upload a new initial cell state to both ping-pong buffers and zero all pipe fluxes.
    pub fn upload_cells(&mut self, queue: &wgpu::Queue, cells: &[GpuFluxCell]) {
        let count = self.config.cell_count();
        assert_eq!(
            cells.len(),
            count,
            "cells length ({}) must equal width * height ({count})",
            cells.len()
        );
        let bytes = bytemuck::cast_slice(cells);
        queue.write_buffer(&self.cell_buffers[0], 0, bytes);
        queue.write_buffer(&self.cell_buffers[1], 0, bytes);
        let zero_pipes = vec![GpuFluxPipes::default(); count];
        let pipe_bytes = bytemuck::cast_slice(&zero_pipes);
        queue.write_buffer(&self.pipe_buffers[0], 0, pipe_bytes);
        queue.write_buffer(&self.pipe_buffers[1], 0, pipe_bytes);
        self.active_index = 0;
    }

    /// Encode one shallow-water ping-pong step (`cs_flux_pipes` -> `cs_flux_height_velocity`)
    /// into an existing command encoder (assumes `uniform_buf` has already been updated).
    pub fn encode_substep(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let (wg_x, wg_y) = self.workgroup_dims();
        let p = self.active_index;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_pipes_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_flux_pipes);
            pass.set_bind_group(0, &self.bg_pipes[p], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_height_velocity_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_height_velocity);
            pass.set_bind_group(0, &self.bg_height_velocity[p], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        self.active_index = 1 - p;
    }

    /// Execute `substeps` consecutive shallow-water steps of duration `sub_dt` in a single GPU
    /// command submission with zero steady-state buffer allocations.
    pub fn step_substeps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sub_dt: f32,
        substeps: u32,
    ) {
        if substeps == 0 || sub_dt <= 0.0 {
            return;
        }
        let uniforms = self.config.to_gpu_uniforms(sub_dt);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_step_encoder"),
        });
        for _ in 0..substeps {
            self.encode_substep(&mut encoder);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Execute a single shallow-water step of duration `dt` on the GPU.
    pub fn step_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.step_substeps(device, queue, dt, 1);
    }

    /// Inject a splash, waterfall, or coastal wave-maker impulse into the active cell buffer.
    pub fn inject_impulse(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        impulse: GpuFluxImpulse,
    ) {
        queue.write_buffer(&self.impulse_buf, 0, bytemuck::bytes_of(&impulse));
        let (wg_x, wg_y) = self.workgroup_dims();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_impulse_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_impulse_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_inject_impulse);
            pass.set_bind_group(0, &self.bg_impulse[self.active_index], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Synchronously read back the active GPU cell buffer to the CPU for verification or buoyancy.
    pub fn readback_cells(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FluidFluxReadback, RenderHardwareError> {
        let active_buf = self.active_cell_buffer();
        let byte_len = active_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flux_staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(active_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        let cells: Vec<GpuFluxCell> = bytemuck::cast_slice(&raw).to_vec();
        let (width, height) = self.config.sanitized_dims();

        Ok(FluidFluxReadback {
            width,
            height,
            cell_size: self.config.cell_size.max(0.05),
            cells,
        })
    }
}

// ============================================================================
// 4. Live Metal wgpu 30 Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::WgpuRenderDevice;

    #[test]
    fn fluid_flux_wgsl_validates_all_three_compute_pipelines_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available for FluidFlux WGSL validation"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_flux_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLUX_GPU_WGSL.into()),
        });

        for entry in [
            "cs_flux_pipes",
            "cs_flux_height_velocity",
            "cs_flux_inject_impulse",
        ] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "FLUID_FLUX_GPU_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_fluid_flux_conserves_water_mass_and_propagates_wave() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute FluidFlux GPU mass conservation test"
            );
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            ..FluidFluxGpuConfig::default()
        };

        let mut init_cells = vec![
            GpuFluxCell {
                terrain_height: 0.0,
                water_depth: 1.0,
                wetness_mask: 1.0,
                ..GpuFluxCell::default()
            };
            config.cell_count()
        ];
        // Place a solid obstacle pillar off-center to verify obstacle blocking does not leak mass
        for z in 58..64 {
            for x in 80..86 {
                let idx = z * (config.width as usize) + x;
                init_cells[idx].obstacle_mask = 1.0;
                init_cells[idx].water_depth = 0.0;
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));

        // Inject radial wave impulse at the grid center (64, 64)
        solver.inject_impulse(
            device,
            queue,
            GpuFluxImpulse::radial_splash(64.0, 64.0, 6.0, 0.85, 1.5, 0.3),
        );
        let before = solver
            .readback_cells(device, queue)
            .expect("initial readback must succeed");
        let initial_volume = before.total_volume();
        let initial_center_depth = before.cell(64, 64).water_depth;
        let initial_ring_depth = before.cell(74, 64).water_depth;
        assert!(
            initial_center_depth > 1.7,
            "impulse must raise center depth, got {initial_center_depth}"
        );
        assert!(
            (initial_ring_depth - 1.0).abs() < 1e-5,
            "ring cell at x=74 must start flat before propagation, got {initial_ring_depth}"
        );

        // Run 20 shallow-water steps on Metal GPU and time them
        let steps = 20_u32;
        let dt = 0.02_f32;
        let t_start = Instant::now();
        for _ in 0..steps {
            solver.step_gpu(device, queue, dt);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let ms_per_step = elapsed_ms / f64::from(steps);

        let after = solver
            .readback_cells(device, queue)
            .expect("post-step readback must succeed");
        let final_volume = after.total_volume();
        let abs_err = (final_volume - initial_volume).abs();
        let rel_err = abs_err / initial_volume.max(1e-9);

        println!(
            "FluidFlux GPU 128x128 ({steps} steps): {ms_per_step:.3} ms/step | vol_init={initial_volume:.6} m3, vol_final={final_volume:.6} m3, abs_err={abs_err:.2e}, rel_err={rel_err:.2e}"
        );

        assert!(
            rel_err < 1e-3 && abs_err < 1e-2,
            "Water mass must be conserved within 1e-3 relative: init={initial_volume}, final={final_volume}, rel_err={rel_err}"
        );

        // Verify all depths are finite and strictly non-negative, and obstacle stays dry
        for (i, c) in after.cells.iter().enumerate() {
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "cell {i} has invalid water_depth={}",
                c.water_depth
            );
            assert!(
                c.vel_x.is_finite() && c.vel_z.is_finite(),
                "cell {i} has non-finite velocity ({}, {})",
                c.vel_x,
                c.vel_z
            );
            if c.obstacle_mask >= 0.5 {
                assert_eq!(
                    c.water_depth, 0.0,
                    "solid obstacle cell {i} must remain dry"
                );
            }
        }

        // Verify wave propagated outward from (64, 64) toward the ring at x = 70..78
        let final_center_depth = after.cell(64, 64).water_depth;
        let max_ring_delta = (68..=78)
            .map(|x| (after.cell(x, 64).water_depth - 1.0).abs())
            .fold(0.0_f32, f32::max);
        let max_ring_vel = (68..=78)
            .map(|x| after.cell(x, 64).vel_x.abs())
            .fold(0.0_f32, f32::max);

        assert!(
            final_center_depth < initial_center_depth - 0.1,
            "Center wave peak must subside as energy radiates outward: before={initial_center_depth}, after={final_center_depth}"
        );
        assert!(
            max_ring_delta > 0.02 && max_ring_vel > 0.05,
            "Wave must propagate to ring x=68..78 (max_ring_delta={max_ring_delta}, max_ring_vel={max_ring_vel})"
        );
    }

    #[test]
    fn live_metal_fluid_flux_wet_sand_persists_after_swash_recedes_and_generates_foam() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute FluidFlux wet-sand & foam test"
            );
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            wet_depth_threshold: 0.005,
            wetness_dry_rate: 0.05,
            flux_damping: 0.08,
            ..FluidFluxGpuConfig::default()
        };

        // Build a nearshore basin + gentle 3% sandy beach:
        // x < 32: deeper nearshore basin (bed = -1.6 m, fast wave speed c ~ 4.0 m/s)
        // 32 <= x < 42: shoaling ramp rising from -1.6 m to 0.0 m
        // x >= 42: dry sandy beach rising gently at 0.015 m per cell (initially dry, wetness = 0.0)
        let mut init_cells = vec![GpuFluxCell::default(); config.cell_count()];
        let shore_x = 42_u32;
        for z in 0..config.height {
            for x in 0..config.width {
                let idx = (z as usize) * (config.width as usize) + (x as usize);
                let bed = if x < 32 {
                    -1.6
                } else if x < shore_x {
                    -1.6 + (x - 32) as f32 * (1.6 / (shore_x - 32) as f32)
                } else {
                    (x - shore_x) as f32 * 0.015
                };
                let depth = (-bed).max(0.0);
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: if depth > config.wet_depth_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));

        // Coastal wave-maker: inject a wave crest followed by its wave trough (zero-mean surf wave)
        // so the swash rushes up onto the dry sandy beach and then cleanly recedes back to sea.
        for _ in 0..3 {
            solver.inject_impulse(
                device,
                queue,
                GpuFluxImpulse::coastal_wave_maker(FluxWaveEdge::Left, 24.0, 0.55, 3.0, 0.0),
            );
            solver.step_substeps(device, queue, 0.015, 6);
        }
        // Trailing wave trough draws the swash back down the beach after run-up
        for _ in 0..3 {
            solver.inject_impulse(
                device,
                queue,
                GpuFluxImpulse::coastal_wave_maker(FluxWaveEdge::Left, 24.0, -0.50, -1.5, 0.0),
            );
            solver.step_substeps(device, queue, 0.015, 6);
        }

        // Track swash run-up and shoreline foam generation over ~6.0 s
        let mut peak_swash_x = shore_x;
        let mut peak_foam_on_shore = 0.0_f32;
        for _ in 0..30 {
            solver.step_substeps(device, queue, 0.015, 14);
            let snap = solver
                .readback_cells(device, queue)
                .expect("mid-swash readback must succeed");
            for x in shore_x..config.width {
                let c = snap.cell(x, 64);
                if c.water_depth > config.wet_depth_threshold && x > peak_swash_x {
                    peak_swash_x = x;
                }
                if c.foam_density > peak_foam_on_shore {
                    peak_foam_on_shore = c.foam_density;
                }
            }
        }

        // Allow swash to recede down the slope back toward sea level (~6.0 s)
        solver.step_substeps(device, queue, 0.015, 400);
        let final_snap = solver
            .readback_cells(device, queue)
            .expect("post-recession readback must succeed");

        let mut receded_wet_sand_cells = 0_u32;
        let mut max_receded_wetness = 0.0_f32;
        let mut shoreline_foam_max = 0.0_f32;

        for x in shore_x..config.width {
            let c = final_snap.cell(x, 64);
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "beach cell x={x} has invalid depth {}",
                c.water_depth
            );
            if c.water_depth <= config.wet_depth_threshold && c.wetness_mask > 0.05 {
                receded_wet_sand_cells += 1;
                max_receded_wetness = max_receded_wetness.max(c.wetness_mask);
            }
            shoreline_foam_max = shoreline_foam_max.max(c.foam_density);
        }

        println!(
            "FluidFlux beach swash: peak_swash_x={peak_swash_x} (shore={shore_x}), receded_wet_sand_cells={receded_wet_sand_cells}, max_receded_wetness={max_receded_wetness:.3}, peak_shore_foam={peak_foam_on_shore:.3}, final_shore_foam={shoreline_foam_max:.3}"
        );

        assert!(
            peak_swash_x > shore_x + 2,
            "Coastal wave must run up onto initially dry sandy beach (peak_swash_x={peak_swash_x}, shore={shore_x})"
        );
        assert!(
            receded_wet_sand_cells > 0 && max_receded_wetness > 0.1,
            "Wet-sand mask must persist > 0 after swash recedes back to dry (cells={receded_wet_sand_cells}, max_wetness={max_receded_wetness})"
        );
        assert!(
            peak_foam_on_shore > 0.05,
            "Breaking wave / shoreline swash must generate foam (peak_foam_on_shore={peak_foam_on_shore})"
        );
    }
}
