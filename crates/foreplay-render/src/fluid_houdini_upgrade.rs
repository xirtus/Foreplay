// SPDX-License-Identifier: MPL-2.0
//! Houdini-Class GPU FLIP Fluid Physics Upgrades (`MPL-2.0`, zero `unsafe`, zero `todo!()`).
//!
//! Clean-room Rust + `wgpu 30` WGSL compute upgrades designed to pair with
//! [`crate::fluid_flip_gpu::FluidFlipGpu`] and [`crate::fluid_flux_exact_gpu::FluidFluxExactGpu`]:
//!
//! 1. **Houdini Narrow-Band Adaptive Particle Reseeding (`cs_houdini_classify_cells`,
//!    `cs_houdini_cull_and_prune`, `cs_houdini_reseed_narrow_band`):**
//!    - Classifies 3D grid voxels by liquid signed distance `phi` into `AIR`, `SURFACE_BAND`
//!      (`|phi| <= narrow_band_width_cells * dx`), and `INTERIOR_GRID_ONLY` (`phi < -band`).
//!    - Reclaims deep interior particles into an atomic GPU free-list pool (cutting active
//!      particle count 3–5× while keeping interior cells active for Eulerian pressure projection).
//!    - Prunes over-dense surface cells (`count > max_particles_per_cell`) and reseeds sparse
//!      surface cells (`count < min_particles_per_cell`) using trilinear MAC velocity interpolation,
//!      reporting atomic [`GpuReseedStats`].
//! 2. **Houdini Variable Viscosity (Carreau-Yasuda Shear-Thinning & Thermal) + CSF Surface Tension
//!    (`cs_houdini_viscosity_tension`):**
//!    - Evaluates discrete SDF interface curvature `κ = -∇·(∇φ / |∇φ|)` and Continuum Surface
//!      Force `f_st = σ κ ∇φ` for coherent droplets, liquid sheets, and meniscus beads.
//!    - Evaluates per-cell non-Newtonian Carreau-Yasuda + Arrhenius thermal viscosity
//!      `μ(T, γ̇) = μ_∞ + (μ_0 - μ_∞)(1 + (λ γ̇)^a)^((n-1)/a) * exp(-β (T - T_0))`
//!      (with `Water`, `Honey`, `MoltenLava`, and `WetMud` presets) and applies unconditionally
//!      stable implicit backward-Euler viscous diffusion.
//! 3. **Houdini Dual-Rest-Field UV Advection & Divergence-Free Curl-Noise Micro-Detail
//!    (`cs_houdini_dual_rest_advect`):**
//!    - Advects staggered dual rest coordinates `(rest_a, rest_b)` with 180°-offset triangular
//!      weights (`weight_a + weight_b == 1.0`), seamlessly resetting each field to current world
//!      position when its weight crosses `0.0` for stretch-free, pop-free foam/caustic UVs.
//!    - Adds analytic divergence-free 3D curl-noise micro-turbulence (`∇ × ψ`) scaled by liquid
//!      surface proximity.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;

/// Cell classification: outside the liquid narrow band (air).
pub const HOUDINI_CELL_AIR: u32 = 0;

/// Cell classification: inside the active particle narrow band (`|phi| <= band_width`).
pub const HOUDINI_CELL_SURFACE_BAND: u32 = 1;

/// Cell classification: deep liquid interior (`phi < -band_width`), simulated on Eulerian MAC grid only.
pub const HOUDINI_CELL_INTERIOR_GRID_ONLY: u32 = 2;

/// Particle flag bit: slot currently holds an active simulated particle.
pub const HOUDINI_PARTICLE_ACTIVE: u32 = 1 << 0;

/// Particle flag bit: particle was spawned by narrow-band sparse-cell reseeding.
pub const HOUDINI_PARTICLE_RESEEDED: u32 = 1 << 1;

/// Maximum storage buffers bound by any Houdini FLIP upgrade shader module or pass.
/// Strictly within WebGPU `wgpu::Limits::default().max_storage_buffers_per_shader_stage` (`8`).
pub const HOUDINI_FLUID_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 7;

const _: () = assert!(HOUDINI_FLUID_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

/// 3D compute workgroup dimensions (`4×4×4 = 64` threads).
const GRID_WG_DIM: u32 = 4;

/// 1D particle compute workgroup size (`64` threads).
const PARTICLE_WG_SIZE: u32 = 64;

// ============================================================================
// 1. GPU-Aligned Data Structures & Rheology Presets
// ============================================================================

/// 48-byte GPU-aligned narrow-band FLIP particle record (`bytemuck::Pod`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuHoudiniParticle {
    /// `xyz` = world position (m), `w` = sampled liquid SDF `phi` (m).
    pub pos_phi: [f32; 4],
    /// `xyz` = particle velocity (m/s), `w` = temperature `T` (K).
    pub vel_temp: [f32; 4],
    /// `[flags, rng_seed, cell_idx, age_steps]`.
    pub flags_seed: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuHoudiniParticle>() == 48);

impl GpuHoudiniParticle {
    /// Construct an active particle at `pos` with `vel`, temperature `temp_k`, and `seed`.
    #[must_use]
    pub const fn new_active(pos: [f32; 3], vel: [f32; 3], temp_k: f32, seed: u32) -> Self {
        Self {
            pos_phi: [pos[0], pos[1], pos[2], 0.0],
            vel_temp: [vel[0], vel[1], vel[2], temp_k],
            flags_seed: [HOUDINI_PARTICLE_ACTIVE, seed, 0, 0],
        }
    }

    /// Construct an inactive free-list particle slot.
    #[must_use]
    pub const fn inactive(seed: u32) -> Self {
        Self {
            pos_phi: [0.0; 4],
            vel_temp: [0.0; 4],
            flags_seed: [0, seed, 0, 0],
        }
    }

    /// True if this particle slot is active.
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        (self.flags_seed[0] & HOUDINI_PARTICLE_ACTIVE) != 0
    }

    /// True if this particle was spawned by narrow-band reseeding.
    #[inline]
    #[must_use]
    pub const fn is_reseeded(&self) -> bool {
        (self.flags_seed[0] & HOUDINI_PARTICLE_RESEEDED) != 0
    }
}

/// Configuration for narrow-band adaptive particle reseeding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NarrowBandReseedConfig {
    /// 3D grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World-space minimum corner `(x0, y0, z0)` in meters.
    pub grid_origin: [f32; 3],
    /// Isotropic voxel spacing `dx` in meters.
    pub voxel_size: f32,
    /// Half-width of the active particle narrow band in voxels (`|phi| <= width_cells * dx`).
    pub narrow_band_width_cells: f32,
    /// Minimum desired active particles per surface-band cell before reseeding triggers.
    pub min_particles_per_cell: u32,
    /// Maximum allowed active particles per surface-band cell before pruning triggers.
    pub max_particles_per_cell: u32,
    /// Deterministic per-frame seed for jittered particle reseeding.
    pub frame_seed: u32,
    /// Default temperature (K) assigned to newly reseeded particles.
    pub default_temp_k: f32,
}

impl Default for NarrowBandReseedConfig {
    fn default() -> Self {
        Self {
            dims: [16, 16, 16],
            grid_origin: [0.0, 0.0, 0.0],
            voxel_size: 0.25,
            narrow_band_width_cells: 2.0,
            min_particles_per_cell: 2,
            max_particles_per_cell: 6,
            frame_seed: 1,
            default_temp_k: 293.15,
        }
    }
}

impl NarrowBandReseedConfig {
    /// Narrow-band half-width in meters (`narrow_band_width_cells * voxel_size`).
    #[inline]
    #[must_use]
    pub fn narrow_band_width_m(&self) -> f32 {
        self.narrow_band_width_cells.max(0.5) * self.voxel_size.max(1.0e-4)
    }

    /// Total number of 3D grid voxels.
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    /// Pack into 64-byte GPU uniform struct.
    #[must_use]
    pub fn to_uniform(&self, max_particles: u32) -> GpuReseedParams {
        GpuReseedParams {
            dims_max: [self.dims[0], self.dims[1], self.dims[2], max_particles],
            origin_dx: [
                self.grid_origin[0],
                self.grid_origin[1],
                self.grid_origin[2],
                self.voxel_size.max(1.0e-4),
            ],
            band_limits: [
                self.min_particles_per_cell,
                self.max_particles_per_cell.max(self.min_particles_per_cell),
                self.frame_seed,
                self.default_temp_k.to_bits(),
            ],
            narrow_band_pad: [self.narrow_band_width_m(), 0.0, 0.0, 0.0],
        }
    }
}

/// 64-byte uniform parameter block for narrow-band reseeding kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuReseedParams {
    /// `[nx, ny, nz, max_particles]`.
    pub dims_max: [u32; 4],
    /// `[origin_x, origin_y, origin_z, dx]`.
    pub origin_dx: [f32; 4],
    /// `[min_particles_per_cell, max_particles_per_cell, frame_seed, default_temp_bits]`.
    pub band_limits: [u32; 4],
    /// `[narrow_band_width_m, 0.0, 0.0, 0.0]`.
    pub narrow_band_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuReseedParams>() == 64);

/// 32-byte atomic statistics struct populated by narrow-band reseeding passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuReseedStats {
    /// Total active particles surviving or spawned inside the surface narrow band.
    pub active_surface_particles: u32,
    /// Particles reclaimed from deep liquid interior (`phi < -band`) into the free list.
    pub culled_deep_interior: u32,
    /// New particles spawned in sparse surface-band cells (`count < min_particles_per_cell`).
    pub reseeded_particles: u32,
    /// Excess particles pruned from over-dense surface cells (`count > max_particles_per_cell`).
    pub pruned_overdense: u32,
    /// Number of voxels classified as `HOUDINI_CELL_SURFACE_BAND`.
    pub surface_band_cells: u32,
    /// Number of voxels classified as `HOUDINI_CELL_INTERIOR_GRID_ONLY`.
    pub interior_grid_only_cells: u32,
    /// Remaining available slots in the GPU particle free-list pool.
    pub free_list_count: i32,
    /// Explicit padding to 32-byte alignment.
    pub pad0: u32,
}

const _: () = assert!(std::mem::size_of::<GpuReseedStats>() == 32);

/// Physical rheology & surface-tension presets for Carreau-Yasuda variable viscosity + CSF tension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViscosityPreset {
    /// Standard Newtonian liquid water at 20 °C (`μ = 0.001 Pa·s`, `σ = 0.0728 N/m`).
    Water,
    /// Thick mildly shear-thinning honey (`μ_0 = 10 Pa·s`, strong thermal thinning).
    Honey,
    /// Non-Newtonian molten basalt lava (`μ_0 = 120 Pa·s`, strong cooling crust stiffening).
    MoltenLava,
    /// Shear-thinning mud/slurry (`μ_0 = 35 Pa·s -> μ_∞ = 0.8 Pa·s`, `n = 0.40`).
    WetMud,
}

/// Configuration for Carreau-Yasuda variable viscosity and CSF surface tension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViscosityTensionConfig {
    /// 3D grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Isotropic voxel spacing `dx` (m).
    pub voxel_size: f32,
    /// Simulation timestep `dt` (s).
    pub dt: f32,
    /// Surface tension coefficient `σ` (N/m).
    pub surface_tension_sigma: f32,
    /// Liquid mass density `ρ` (kg/m³).
    pub density_rho: f32,
    /// Zero-shear dynamic viscosity `μ_0` (Pa·s).
    pub mu_0: f32,
    /// Infinite-shear dynamic viscosity `μ_∞` (Pa·s).
    pub mu_inf: f32,
    /// Carreau-Yasuda relaxation time constant `λ` (s).
    pub lambda_cy: f32,
    /// Carreau-Yasuda transition exponent `a` (`> 0`).
    pub a_cy: f32,
    /// Carreau-Yasuda power-law index `n` (`< 1` shear-thinning, `= 1` Newtonian).
    pub n_cy: f32,
    /// Thermal sensitivity coefficient `β` (1/K) in `exp(-β (T - T_0))`.
    pub beta_temp: f32,
    /// Reference temperature `T_0` (K).
    pub t_ref: f32,
    /// Narrow-band half-width in meters where CSF surface tension is active.
    pub narrow_band_width_m: f32,
}

impl ViscosityTensionConfig {
    /// Construct a physically calibrated preset for `dims`, `voxel_size`, and `dt`.
    #[must_use]
    pub fn from_preset(preset: ViscosityPreset, dims: [u32; 3], voxel_size: f32, dt: f32) -> Self {
        let narrow_band_width_m = 2.5 * voxel_size.max(1.0e-4);
        match preset {
            ViscosityPreset::Water => Self {
                dims,
                voxel_size,
                dt,
                surface_tension_sigma: 0.0728,
                density_rho: 1000.0,
                mu_0: 0.001,
                mu_inf: 0.001,
                lambda_cy: 0.0,
                a_cy: 2.0,
                n_cy: 1.0,
                beta_temp: 0.02,
                t_ref: 293.15,
                narrow_band_width_m,
            },
            ViscosityPreset::Honey => Self {
                dims,
                voxel_size,
                dt,
                surface_tension_sigma: 0.060,
                density_rho: 1420.0,
                mu_0: 10.0,
                mu_inf: 2.0,
                lambda_cy: 0.5,
                a_cy: 2.0,
                n_cy: 0.85,
                beta_temp: 0.06,
                t_ref: 293.15,
                narrow_band_width_m,
            },
            ViscosityPreset::MoltenLava => Self {
                dims,
                voxel_size,
                dt,
                surface_tension_sigma: 0.35,
                density_rho: 2600.0,
                mu_0: 120.0,
                mu_inf: 12.0,
                lambda_cy: 1.2,
                a_cy: 1.5,
                n_cy: 0.55,
                beta_temp: 0.015,
                t_ref: 1350.0,
                narrow_band_width_m,
            },
            ViscosityPreset::WetMud => Self {
                dims,
                voxel_size,
                dt,
                surface_tension_sigma: 0.055,
                density_rho: 1750.0,
                mu_0: 35.0,
                mu_inf: 0.8,
                lambda_cy: 2.0,
                a_cy: 1.8,
                n_cy: 0.40,
                beta_temp: 0.01,
                t_ref: 293.15,
                narrow_band_width_m,
            },
        }
    }

    /// Pack into 64-byte GPU uniform struct.
    #[must_use]
    pub fn to_uniform(&self) -> GpuViscosityTensionParams {
        GpuViscosityTensionParams {
            dims_pad: [self.dims[0], self.dims[1], self.dims[2], 0],
            grid_dt_sigma: [
                self.voxel_size.max(1.0e-4),
                self.dt.max(0.0),
                self.surface_tension_sigma.max(0.0),
                self.density_rho.max(1.0),
            ],
            cy_params: [
                self.mu_0.max(0.0),
                self.mu_inf.max(0.0),
                self.lambda_cy.max(0.0),
                self.a_cy.max(0.1),
            ],
            thermal_band: [
                self.n_cy,
                self.beta_temp,
                self.t_ref,
                self.narrow_band_width_m.max(1.0e-4),
            ],
        }
    }
}

/// 64-byte uniform parameter block for `cs_houdini_viscosity_tension`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuViscosityTensionParams {
    /// `[nx, ny, nz, 0]`.
    pub dims_pad: [u32; 4],
    /// `[dx, dt, surface_tension_sigma, density_rho]`.
    pub grid_dt_sigma: [f32; 4],
    /// `[mu_0, mu_inf, lambda_cy, a_cy]`.
    pub cy_params: [f32; 4],
    /// `[n_cy, beta_temp, t_ref, narrow_band_width_m]`.
    pub thermal_band: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuViscosityTensionParams>() == 64);

/// 32-byte dual-rest-field UV anchor record per grid cell (`bytemuck::Pod`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuDualRestField {
    /// `xyz` = advected rest coordinate A, `w` = triangular blend weight A in `[0, 1]`.
    pub rest_a_weight: [f32; 4],
    /// `xyz` = advected rest coordinate B, `w` = triangular blend weight B in `[0, 1]`.
    pub rest_b_weight: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuDualRestField>() == 32);

/// Configuration for dual-rest-field UV advection & analytic curl-noise micro-turbulence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualRestAdvectConfig {
    /// 3D grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World-space minimum corner `(x0, y0, z0)` in meters.
    pub grid_origin: [f32; 3],
    /// Isotropic voxel spacing `dx` (m).
    pub voxel_size: f32,
    /// Full cycle period `T` (s) between consecutive resets of the same rest field.
    pub cycle_period: f32,
    /// Amplitude of analytic divergence-free 3D curl-noise micro-turbulence (m/s).
    pub curl_strength: f32,
    /// Spatial angular frequency of curl-noise vector potential (rad/m).
    pub curl_frequency: f32,
    /// Surface-proximity decay width (m) for scaling curl noise near `phi = 0`.
    pub narrow_band_width_m: f32,
}

impl Default for DualRestAdvectConfig {
    fn default() -> Self {
        Self {
            dims: [12, 12, 12],
            grid_origin: [0.0, 0.0, 0.0],
            voxel_size: 0.25,
            cycle_period: 2.0,
            curl_strength: 0.35,
            curl_frequency: 2.5,
            narrow_band_width_m: 0.75,
        }
    }
}

impl DualRestAdvectConfig {
    /// Pack into 64-byte GPU uniform struct for a step from `prev_time` to `curr_time`.
    #[must_use]
    pub fn to_uniform(&self, dt: f32, prev_time: f32, curr_time: f32) -> GpuDualRestParams {
        GpuDualRestParams {
            dims_pad: [self.dims[0], self.dims[1], self.dims[2], 0],
            origin_dx: [
                self.grid_origin[0],
                self.grid_origin[1],
                self.grid_origin[2],
                self.voxel_size.max(1.0e-4),
            ],
            time_params: [
                dt.max(0.0),
                self.cycle_period.max(1.0e-3),
                prev_time,
                curr_time,
            ],
            curl_params: [
                self.curl_strength,
                self.curl_frequency,
                self.narrow_band_width_m.max(1.0e-4),
                0.0,
            ],
        }
    }
}

/// 64-byte uniform parameter block for `cs_houdini_dual_rest_advect`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuDualRestParams {
    /// `[nx, ny, nz, 0]`.
    pub dims_pad: [u32; 4],
    /// `[origin_x, origin_y, origin_z, dx]`.
    pub origin_dx: [f32; 4],
    /// `[dt, cycle_period, prev_time, curr_time]`.
    pub time_params: [f32; 4],
    /// `[curl_strength, curl_frequency, narrow_band_width_m, 0.0]`.
    pub curl_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuDualRestParams>() == 64);

// ============================================================================
// 2. Per-Subsystem WGSL Compute Shaders (<= 8 Storage Buffers / Stage, WebGPU Safe)
// ============================================================================

/// Subsystem 1 WGSL: Narrow-Band Adaptive Particle Reseeding (`7` storage buffers `<= 8`).
/// Entry points: `cs_houdini_classify_cells`, `cs_houdini_cull_and_prune`, `cs_houdini_reseed_narrow_band`.
pub const HOUDINI_RESEED_WGSL: &str = r#"
const CELL_AIR: u32 = 0u;
const CELL_SURFACE_BAND: u32 = 1u;
const CELL_INTERIOR_GRID_ONLY: u32 = 2u;

const PARTICLE_ACTIVE: u32 = 1u;
const PARTICLE_RESEEDED: u32 = 2u;

struct HoudiniParticle {
    pos_phi: vec4<f32>,
    vel_temp: vec4<f32>,
    flags_seed: vec4<u32>,
};

struct ReseedParams {
    dims_max: vec4<u32>,
    origin_dx: vec4<f32>,
    band_limits: vec4<u32>,
    narrow_band_pad: vec4<f32>,
};

struct ReseedStats {
    active_surface_particles: atomic<u32>,
    culled_deep_interior: atomic<u32>,
    reseeded_particles: atomic<u32>,
    pruned_overdense: atomic<u32>,
    surface_band_cells: atomic<u32>,
    interior_grid_only_cells: atomic<u32>,
    free_list_count: atomic<i32>,
    pad0: u32,
};

// Subsystem 1: Narrow-Band Adaptive Particle Reseeding (dense @binding 0..7 -> 7 storage bufs <= 8)
@group(0) @binding(0) var<uniform> reseed_cfg: ReseedParams;
@group(0) @binding(1) var<storage, read> reseed_phi: array<f32>;
@group(0) @binding(2) var<storage, read> reseed_mac_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> reseed_cell_type: array<u32>;
@group(0) @binding(4) var<storage, read_write> reseed_cell_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> reseed_particles: array<HoudiniParticle>;
@group(0) @binding(6) var<storage, read_write> reseed_free_list: array<u32>;
@group(0) @binding(7) var<storage, read_write> reseed_stats: ReseedStats;

fn grid_idx(x: u32, y: u32, z: u32, dims: vec3<u32>) -> u32 {
    return (z * dims.y + y) * dims.x + x;
}

fn wang_hash(seed_in: u32) -> u32 {
    var s = (seed_in ^ 61u) ^ (seed_in >> 16u);
    s = s * 9u;
    s = s ^ (s >> 4u);
    s = s * 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

fn hash_to_unit_f32(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) / 16777216.0;
}

fn sample_mac_vel_trilinear(world_pos: vec3<f32>, origin: vec3<f32>, dx: f32, dims: vec3<u32>) -> vec3<f32> {
    let gx = clamp((world_pos.x - origin.x) / dx - 0.5, 0.0, f32(dims.x - 1u));
    let gy = clamp((world_pos.y - origin.y) / dx - 0.5, 0.0, f32(dims.y - 1u));
    let gz = clamp((world_pos.z - origin.z) / dx - 0.5, 0.0, f32(dims.z - 1u));

    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let z0 = u32(floor(gz));
    let x1 = min(x0 + 1u, dims.x - 1u);
    let y1 = min(y0 + 1u, dims.y - 1u);
    let z1 = min(z0 + 1u, dims.z - 1u);

    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let fz = gz - f32(z0);

    let c000 = reseed_mac_vel[grid_idx(x0, y0, z0, dims)].xyz;
    let c100 = reseed_mac_vel[grid_idx(x1, y0, z0, dims)].xyz;
    let c010 = reseed_mac_vel[grid_idx(x0, y1, z0, dims)].xyz;
    let c110 = reseed_mac_vel[grid_idx(x1, y1, z0, dims)].xyz;
    let c001 = reseed_mac_vel[grid_idx(x0, y0, z1, dims)].xyz;
    let c101 = reseed_mac_vel[grid_idx(x1, y0, z1, dims)].xyz;
    let c011 = reseed_mac_vel[grid_idx(x0, y1, z1, dims)].xyz;
    let c111 = reseed_mac_vel[grid_idx(x1, y1, z1, dims)].xyz;

    let c00 = mix(c000, c100, fx);
    let c10 = mix(c010, c110, fx);
    let c01 = mix(c001, c101, fx);
    let c11 = mix(c011, c111, fx);
    let c0 = mix(c00, c10, fy);
    let c1 = mix(c01, c11, fy);
    return mix(c0, c1, fz);
}

// Pass 1a: Classify each 3D grid cell from liquid SDF phi and clear cell particle counters.
@compute @workgroup_size(4, 4, 4)
fn cs_houdini_classify_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = reseed_cfg.dims_max.xyz;
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
        return;
    }
    let idx = grid_idx(gid.x, gid.y, gid.z, dims);
    atomicStore(&reseed_cell_counts[idx], 0u);

    let phi = reseed_phi[idx];
    let band = reseed_cfg.narrow_band_pad.x;
    if (phi < -band) {
        reseed_cell_type[idx] = CELL_INTERIOR_GRID_ONLY;
        atomicAdd(&reseed_stats.interior_grid_only_cells, 1u);
    } else if (abs(phi) <= band) {
        reseed_cell_type[idx] = CELL_SURFACE_BAND;
        atomicAdd(&reseed_stats.surface_band_cells, 1u);
    } else {
        reseed_cell_type[idx] = CELL_AIR;
    }
}

// Pass 1b: Reclaim deep-interior particles, prune over-dense surface cells, and build free-list.
@compute @workgroup_size(64, 1, 1)
fn cs_houdini_cull_and_prune(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p_idx = gid.x;
    let max_particles = reseed_cfg.dims_max.w;
    if (p_idx >= max_particles) {
        return;
    }

    var p = reseed_particles[p_idx];
    if ((p.flags_seed.x & PARTICLE_ACTIVE) == 0u) {
        let slot = atomicAdd(&reseed_stats.free_list_count, 1);
        if (slot >= 0 && u32(slot) < max_particles) {
            reseed_free_list[u32(slot)] = p_idx;
        }
        return;
    }

    let dims = reseed_cfg.dims_max.xyz;
    let origin = reseed_cfg.origin_dx.xyz;
    let dx = reseed_cfg.origin_dx.w;
    let band = reseed_cfg.narrow_band_pad.x;
    let max_per_cell = reseed_cfg.band_limits.y;

    let rel = (p.pos_phi.xyz - origin) / dx;
    let cx = u32(clamp(floor(rel.x), 0.0, f32(dims.x - 1u)));
    let cy = u32(clamp(floor(rel.y), 0.0, f32(dims.y - 1u)));
    let cz = u32(clamp(floor(rel.z), 0.0, f32(dims.z - 1u)));
    let c_idx = grid_idx(cx, cy, cz, dims);

    let phi = reseed_phi[c_idx];
    if (phi < -band) {
        // Deep interior: reclaim into free list; Eulerian grid handles pressure projection.
        p.flags_seed.x = 0u;
        p.pos_phi.w = phi;
        reseed_particles[p_idx] = p;
        let slot = atomicAdd(&reseed_stats.free_list_count, 1);
        if (slot >= 0 && u32(slot) < max_particles) {
            reseed_free_list[u32(slot)] = p_idx;
        }
        atomicAdd(&reseed_stats.culled_deep_interior, 1u);
        return;
    }

    if (phi > band) {
        // Outside narrow surface band in air: reclaim slot without counting as over-dense.
        p.flags_seed.x = 0u;
        p.pos_phi.w = phi;
        reseed_particles[p_idx] = p;
        let slot = atomicAdd(&reseed_stats.free_list_count, 1);
        if (slot >= 0 && u32(slot) < max_particles) {
            reseed_free_list[u32(slot)] = p_idx;
        }
        return;
    }

    // Inside surface narrow band: enforce max_particles_per_cell cap.
    let prev_count = atomicAdd(&reseed_cell_counts[c_idx], 1u);
    if (prev_count >= max_per_cell) {
        p.flags_seed.x = 0u;
        p.pos_phi.w = phi;
        reseed_particles[p_idx] = p;
        let slot = atomicAdd(&reseed_stats.free_list_count, 1);
        if (slot >= 0 && u32(slot) < max_particles) {
            reseed_free_list[u32(slot)] = p_idx;
        }
        atomicAdd(&reseed_stats.pruned_overdense, 1u);
        return;
    }

    p.pos_phi.w = phi;
    p.flags_seed.z = c_idx;
    reseed_particles[p_idx] = p;
    atomicAdd(&reseed_stats.active_surface_particles, 1u);
}

// Pass 1c: Spawn/reseed particles in sparse surface-band cells from the GPU free-list pool.
@compute @workgroup_size(4, 4, 4)
fn cs_houdini_reseed_narrow_band(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = reseed_cfg.dims_max.xyz;
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
        return;
    }
    let c_idx = grid_idx(gid.x, gid.y, gid.z, dims);
    if (reseed_cell_type[c_idx] != CELL_SURFACE_BAND) {
        return;
    }

    let min_per_cell = reseed_cfg.band_limits.x;
    let max_per_cell = reseed_cfg.band_limits.y;
    let current_count = min(atomicLoad(&reseed_cell_counts[c_idx]), max_per_cell);
    if (current_count >= min_per_cell) {
        return;
    }

    let needed = min_per_cell - current_count;
    let origin = reseed_cfg.origin_dx.xyz;
    let dx = reseed_cfg.origin_dx.w;
    let frame_seed = reseed_cfg.band_limits.z;
    let default_temp = bitcast<f32>(reseed_cfg.band_limits.w);
    let phi = reseed_phi[c_idx];

    for (var s: u32 = 0u; s < needed; s = s + 1u) {
        let prev_free = atomicSub(&reseed_stats.free_list_count, 1);
        if (prev_free <= 0) {
            atomicAdd(&reseed_stats.free_list_count, 1);
            break;
        }
        let p_idx = reseed_free_list[u32(prev_free - 1)];

        let h0 = wang_hash((c_idx * 73856093u) ^ (s * 19349663u) ^ (frame_seed * 83492791u));
        let h1 = wang_hash(h0 ^ 0x9e3779b9u);
        let h2 = wang_hash(h1 ^ 0x85ebca6bu);
        let jitter = vec3<f32>(
            0.2 + 0.6 * hash_to_unit_f32(h0),
            0.2 + 0.6 * hash_to_unit_f32(h1),
            0.2 + 0.6 * hash_to_unit_f32(h2),
        );
        let world_pos = origin + (vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + jitter) * dx;
        let interp_vel = sample_mac_vel_trilinear(world_pos, origin, dx, dims);

        var spawned: HoudiniParticle;
        spawned.pos_phi = vec4<f32>(world_pos, phi);
        spawned.vel_temp = vec4<f32>(interp_vel, default_temp);
        spawned.flags_seed = vec4<u32>(PARTICLE_ACTIVE | PARTICLE_RESEEDED, h0, c_idx, 0u);
        reseed_particles[p_idx] = spawned;

        atomicAdd(&reseed_cell_counts[c_idx], 1u);
        atomicAdd(&reseed_stats.reseeded_particles, 1u);
        atomicAdd(&reseed_stats.active_surface_particles, 1u);
    }
}
"#;

/// Backward-compatible alias pointing to [`HOUDINI_RESEED_WGSL`] (`7` storage buffers `<= 8`).
/// Use [`houdini_fluid_pass_wgsl_modules`] to inspect all 3 per-subsystem WGSL modules.
pub const HOUDINI_FLUID_UPGRADE_WGSL: &str = HOUDINI_RESEED_WGSL;

/// Subsystem 2 WGSL: Carreau-Yasuda Variable Viscosity + CSF Surface Tension (`4` storage buffers `<= 8`).
/// Entry point: `cs_houdini_viscosity_tension`.
pub const HOUDINI_VISCOSITY_TENSION_WGSL: &str = r#"
struct ViscosityTensionParams {
    dims_pad: vec4<u32>,
    grid_dt_sigma: vec4<f32>,
    cy_params: vec4<f32>,
    thermal_band: vec4<f32>,
};

// Subsystem 2: Variable Viscosity & CSF Surface Tension (dense @binding 0..4 -> 4 storage bufs <= 8)
@group(0) @binding(0) var<uniform> visc_cfg: ViscosityTensionParams;
@group(0) @binding(1) var<storage, read> visc_phi: array<f32>;
@group(0) @binding(2) var<storage, read> visc_vel_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> visc_vel_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> visc_diag_out: array<vec4<f32>>;

fn grid_idx(x: u32, y: u32, z: u32, dims: vec3<u32>) -> u32 {
    return (z * dims.y + y) * dims.x + x;
}

fn clamp_i32_to_u32(v: i32, max_dim: u32) -> u32 {
    return u32(clamp(v, 0, i32(max_dim) - 1));
}

fn load_visc_phi(x: i32, y: i32, z: i32, dims: vec3<u32>) -> f32 {
    let cx = clamp_i32_to_u32(x, dims.x);
    let cy = clamp_i32_to_u32(y, dims.y);
    let cz = clamp_i32_to_u32(z, dims.z);
    return visc_phi[grid_idx(cx, cy, cz, dims)];
}

fn load_visc_vel(x: i32, y: i32, z: i32, dims: vec3<u32>) -> vec3<f32> {
    let cx = clamp_i32_to_u32(x, dims.x);
    let cy = clamp_i32_to_u32(y, dims.y);
    let cz = clamp_i32_to_u32(z, dims.z);
    return visc_vel_in[grid_idx(cx, cy, cz, dims)].xyz;
}

fn grad_phi_at(x: i32, y: i32, z: i32, dims: vec3<u32>, inv_2dx: f32) -> vec3<f32> {
    let gx = (load_visc_phi(x + 1, y, z, dims) - load_visc_phi(x - 1, y, z, dims)) * inv_2dx;
    let gy = (load_visc_phi(x, y + 1, z, dims) - load_visc_phi(x, y - 1, z, dims)) * inv_2dx;
    let gz = (load_visc_phi(x, y, z + 1, dims) - load_visc_phi(x, y, z - 1, dims)) * inv_2dx;
    return vec3<f32>(gx, gy, gz);
}

fn unit_normal_at(x: i32, y: i32, z: i32, dims: vec3<u32>, inv_2dx: f32) -> vec3<f32> {
    let g = grad_phi_at(x, y, z, dims, inv_2dx);
    let mag = length(g);
    if (mag < 1.0e-5) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return g / mag;
}

@compute @workgroup_size(4, 4, 4)
fn cs_houdini_viscosity_tension(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = visc_cfg.dims_pad.xyz;
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let iz = i32(gid.z);
    let c_idx = grid_idx(gid.x, gid.y, gid.z, dims);

    let dx = visc_cfg.grid_dt_sigma.x;
    let dt = visc_cfg.grid_dt_sigma.y;
    let sigma = visc_cfg.grid_dt_sigma.z;
    let rho = visc_cfg.grid_dt_sigma.w;
    let band = visc_cfg.thermal_band.w;

    let phi_c = visc_phi[c_idx];
    let vel_temp = visc_vel_in[c_idx];
    let v_c = vel_temp.xyz;
    let temp_k = vel_temp.w;

    // Pure air cells far outside the narrow band pass velocity through untouched.
    if (phi_c > band) {
        visc_vel_out[c_idx] = vec4<f32>(v_c, 0.0);
        visc_diag_out[c_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let inv_2dx = 0.5 / dx;

    // 1. Continuum Surface Force (CSF): kappa = -div(grad(phi)/|grad(phi)|), f_st = sigma * kappa * grad(phi)
    var a_st = vec3<f32>(0.0, 0.0, 0.0);
    var kappa = 0.0;
    if (abs(phi_c) <= band) {
        let g_c = grad_phi_at(ix, iy, iz, dims, inv_2dx);
        let nx_p = unit_normal_at(ix + 1, iy, iz, dims, inv_2dx).x;
        let nx_m = unit_normal_at(ix - 1, iy, iz, dims, inv_2dx).x;
        let ny_p = unit_normal_at(ix, iy + 1, iz, dims, inv_2dx).y;
        let ny_m = unit_normal_at(ix, iy - 1, iz, dims, inv_2dx).y;
        let nz_p = unit_normal_at(ix, iy, iz + 1, dims, inv_2dx).z;
        let nz_m = unit_normal_at(ix, iy, iz - 1, dims, inv_2dx).z;

        let div_n = ((nx_p - nx_m) + (ny_p - ny_m) + (nz_p - nz_m)) * inv_2dx;
        let k_limit = 2.0 / dx;
        kappa = clamp(-div_n, -k_limit, k_limit);

        let delta_weight = clamp(1.0 - abs(phi_c) / band, 0.0, 1.0);
        let f_st = sigma * kappa * g_c * delta_weight;
        a_st = f_st / rho;
    }

    // 2. Strain-rate tensor D = 0.5 * (grad(v) + grad(v)^T) and shear rate gamma_dot = sqrt(2 D:D)
    let vx_p = load_visc_vel(ix + 1, iy, iz, dims);
    let vx_m = load_visc_vel(ix - 1, iy, iz, dims);
    let vy_p = load_visc_vel(ix, iy + 1, iz, dims);
    let vy_m = load_visc_vel(ix, iy - 1, iz, dims);
    let vz_p = load_visc_vel(ix, iy, iz + 1, dims);
    let vz_m = load_visc_vel(ix, iy, iz - 1, dims);

    let dvdx = (vx_p - vx_m) * inv_2dx;
    let dvdy = (vy_p - vy_m) * inv_2dx;
    let dvdz = (vz_p - vz_m) * inv_2dx;

    let d_xx = dvdx.x;
    let d_yy = dvdy.y;
    let d_zz = dvdz.z;
    let d_xy = 0.5 * (dvdy.x + dvdx.y);
    let d_xz = 0.5 * (dvdz.x + dvdx.z);
    let d_yz = 0.5 * (dvdz.y + dvdy.z);

    let d_double_dot = (d_xx * d_xx + d_yy * d_yy + d_zz * d_zz)
        + 2.0 * (d_xy * d_xy + d_xz * d_xz + d_yz * d_yz);
    let shear_rate = sqrt(max(2.0 * d_double_dot, 0.0));

    // 3. Carreau-Yasuda + Arrhenius thermal dynamic viscosity:
    //    mu(T, gamma_dot) = mu_inf + (mu_0 - mu_inf) * (1 + (lambda * gamma_dot)^a)^((n - 1)/a) * exp(-beta * (T - T_0))
    let mu_0 = visc_cfg.cy_params.x;
    let mu_inf = visc_cfg.cy_params.y;
    let lambda_cy = visc_cfg.cy_params.z;
    let a_cy = visc_cfg.cy_params.w;
    let n_cy = visc_cfg.thermal_band.x;
    let beta_temp = visc_cfg.thermal_band.y;
    let t_ref = visc_cfg.thermal_band.z;

    let lg = max(lambda_cy * shear_rate, 0.0);
    let cy_base = 1.0 + pow(lg, a_cy);
    let cy_factor = pow(cy_base, (n_cy - 1.0) / a_cy);
    let thermal_exp = clamp(-beta_temp * (temp_k - t_ref), -20.0, 20.0);
    let mu = max(mu_inf + (mu_0 - mu_inf) * cy_factor * exp(thermal_exp), 0.0);

    // 4. Implicit-stable backward-Euler viscous diffusion:
    //    v_new = (v_star + alpha * v_avg) / (1 + alpha), alpha = 6 * nu * dt / dx^2
    let nu = mu / rho;
    let alpha = (6.0 * nu * dt) / (dx * dx);
    let v_avg = (vx_p + vx_m + vy_p + vy_m + vz_p + vz_m) * (1.0 / 6.0);
    let v_star = v_c + a_st * dt;
    let v_new = (v_star + alpha * v_avg) / (1.0 + alpha);

    visc_vel_out[c_idx] = vec4<f32>(v_new, mu);
    visc_diag_out[c_idx] = vec4<f32>(a_st, kappa);
}
"#;

/// Subsystem 3 WGSL: Dual-Rest-Field UV Advection & Analytic Divergence-Free Curl Noise (`5` storage buffers `<= 8`).
/// Entry point: `cs_houdini_dual_rest_advect`.
pub const HOUDINI_DUAL_REST_WGSL: &str = r#"
struct DualRestField {
    rest_a_weight: vec4<f32>,
    rest_b_weight: vec4<f32>,
};

struct DualRestParams {
    dims_pad: vec4<u32>,
    origin_dx: vec4<f32>,
    time_params: vec4<f32>,
    curl_params: vec4<f32>,
};

// Subsystem 3: Dual-Rest-Field UV Advection & Curl Noise (dense @binding 0..5 -> 5 storage bufs <= 8)
@group(0) @binding(0) var<uniform> rest_cfg: DualRestParams;
@group(0) @binding(1) var<storage, read> rest_in: array<DualRestField>;
@group(0) @binding(2) var<storage, read> rest_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rest_phi: array<f32>;
@group(0) @binding(4) var<storage, read_write> rest_out: array<DualRestField>;
@group(0) @binding(5) var<storage, read_write> rest_curl_out: array<vec4<f32>>;

fn grid_idx(x: u32, y: u32, z: u32, dims: vec3<u32>) -> u32 {
    return (z * dims.y + y) * dims.x + x;
}

fn triangular_weight(phase: f32) -> f32 {
    return 1.0 - abs(2.0 * phase - 1.0);
}

// Analytic curl of smooth 3D trigonometric vector potential psi(p) = (psi_x, psi_y, psi_z):
//   psi_x = sin(k*y) * cos(k*z)
//   psi_y = sin(k*z) * cos(k*x)
//   psi_z = sin(k*x) * cos(k*y)
// Exact curl (nabla x psi) is identically divergence-free: div(curl(psi)) == 0.
fn analytic_curl_noise(p: vec3<f32>, k: f32) -> vec3<f32> {
    let sx = sin(k * p.x);
    let cx = cos(k * p.x);
    let sy = sin(k * p.y);
    let cy = cos(k * p.y);
    let sz = sin(k * p.z);
    let cz = cos(k * p.z);

    let dpsi_z_dy = -k * sx * sy;
    let dpsi_y_dz = k * cz * cx;
    let dpsi_x_dz = -k * sy * sz;
    let dpsi_z_dx = k * cx * cy;
    let dpsi_y_dx = -k * sz * sx;
    let dpsi_x_dy = k * cy * cz;

    return vec3<f32>(
        dpsi_z_dy - dpsi_y_dz,
        dpsi_x_dz - dpsi_z_dx,
        dpsi_y_dx - dpsi_x_dy,
    );
}

fn sample_rest_a_trilinear(world_pos: vec3<f32>, origin: vec3<f32>, dx: f32, dims: vec3<u32>) -> vec3<f32> {
    let gx = clamp((world_pos.x - origin.x) / dx - 0.5, 0.0, f32(dims.x - 1u));
    let gy = clamp((world_pos.y - origin.y) / dx - 0.5, 0.0, f32(dims.y - 1u));
    let gz = clamp((world_pos.z - origin.z) / dx - 0.5, 0.0, f32(dims.z - 1u));

    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let z0 = u32(floor(gz));
    let x1 = min(x0 + 1u, dims.x - 1u);
    let y1 = min(y0 + 1u, dims.y - 1u);
    let z1 = min(z0 + 1u, dims.z - 1u);

    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let fz = gz - f32(z0);

    let c000 = rest_in[grid_idx(x0, y0, z0, dims)].rest_a_weight.xyz;
    let c100 = rest_in[grid_idx(x1, y0, z0, dims)].rest_a_weight.xyz;
    let c010 = rest_in[grid_idx(x0, y1, z0, dims)].rest_a_weight.xyz;
    let c110 = rest_in[grid_idx(x1, y1, z0, dims)].rest_a_weight.xyz;
    let c001 = rest_in[grid_idx(x0, y0, z1, dims)].rest_a_weight.xyz;
    let c101 = rest_in[grid_idx(x1, y0, z1, dims)].rest_a_weight.xyz;
    let c011 = rest_in[grid_idx(x0, y1, z1, dims)].rest_a_weight.xyz;
    let c111 = rest_in[grid_idx(x1, y1, z1, dims)].rest_a_weight.xyz;

    let c00 = mix(c000, c100, fx);
    let c10 = mix(c010, c110, fx);
    let c01 = mix(c001, c101, fx);
    let c11 = mix(c011, c111, fx);
    let c0 = mix(c00, c10, fy);
    let c1 = mix(c01, c11, fy);
    return mix(c0, c1, fz);
}

fn sample_rest_b_trilinear(world_pos: vec3<f32>, origin: vec3<f32>, dx: f32, dims: vec3<u32>) -> vec3<f32> {
    let gx = clamp((world_pos.x - origin.x) / dx - 0.5, 0.0, f32(dims.x - 1u));
    let gy = clamp((world_pos.y - origin.y) / dx - 0.5, 0.0, f32(dims.y - 1u));
    let gz = clamp((world_pos.z - origin.z) / dx - 0.5, 0.0, f32(dims.z - 1u));

    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let z0 = u32(floor(gz));
    let x1 = min(x0 + 1u, dims.x - 1u);
    let y1 = min(y0 + 1u, dims.y - 1u);
    let z1 = min(z0 + 1u, dims.z - 1u);

    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let fz = gz - f32(z0);

    let c000 = rest_in[grid_idx(x0, y0, z0, dims)].rest_b_weight.xyz;
    let c100 = rest_in[grid_idx(x1, y0, z0, dims)].rest_b_weight.xyz;
    let c010 = rest_in[grid_idx(x0, y1, z0, dims)].rest_b_weight.xyz;
    let c110 = rest_in[grid_idx(x1, y1, z0, dims)].rest_b_weight.xyz;
    let c001 = rest_in[grid_idx(x0, y0, z1, dims)].rest_b_weight.xyz;
    let c101 = rest_in[grid_idx(x1, y0, z1, dims)].rest_b_weight.xyz;
    let c011 = rest_in[grid_idx(x0, y1, z1, dims)].rest_b_weight.xyz;
    let c111 = rest_in[grid_idx(x1, y1, z1, dims)].rest_b_weight.xyz;

    let c00 = mix(c000, c100, fx);
    let c10 = mix(c010, c110, fx);
    let c01 = mix(c001, c101, fx);
    let c11 = mix(c011, c111, fx);
    let c0 = mix(c00, c10, fy);
    let c1 = mix(c01, c11, fy);
    return mix(c0, c1, fz);
}

@compute @workgroup_size(4, 4, 4)
fn cs_houdini_dual_rest_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = rest_cfg.dims_pad.xyz;
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
        return;
    }

    let c_idx = grid_idx(gid.x, gid.y, gid.z, dims);
    let origin = rest_cfg.origin_dx.xyz;
    let dx = rest_cfg.origin_dx.w;
    let dt = rest_cfg.time_params.x;
    let period = rest_cfg.time_params.y;
    let prev_t = rest_cfg.time_params.z;
    let curr_t = rest_cfg.time_params.w;

    let curl_strength = rest_cfg.curl_params.x;
    let curl_freq = rest_cfg.curl_params.y;
    let band = rest_cfg.curl_params.z;

    let world_pos = origin + (vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3<f32>(0.5)) * dx;
    let phi = rest_phi[c_idx];

    // Surface proximity Gaussian scaling for curl-noise micro-turbulence
    let norm_phi = phi / band;
    let surface_prox = exp(-(norm_phi * norm_phi));
    let curl_vel = analytic_curl_noise(world_pos, curl_freq) * (curl_strength * surface_prox);
    let total_vel = rest_vel[c_idx].xyz + curl_vel;
    let back_pos = world_pos - total_vel * dt;

    // 180-degree staggered triangular phase weights (exact partition of unity: w_a + w_b == 1.0)
    let cyc_a_prev = floor(prev_t / period);
    let cyc_a_curr = floor(curr_t / period);
    let phase_a = (curr_t / period) - cyc_a_curr;
    let weight_a = triangular_weight(phase_a);

    let cyc_b_prev = floor(prev_t / period + 0.5);
    let cyc_b_curr = floor(curr_t / period + 0.5);
    let phase_b = (curr_t / period + 0.5) - cyc_b_curr;
    let weight_b = triangular_weight(phase_b);

    let reset_a = (cyc_a_curr > cyc_a_prev) || (weight_a <= 1.0e-5);
    let reset_b = (cyc_b_curr > cyc_b_prev) || (weight_b <= 1.0e-5);

    var next_rest_a = world_pos;
    if (!reset_a) {
        next_rest_a = sample_rest_a_trilinear(back_pos, origin, dx, dims);
    }

    var next_rest_b = world_pos;
    if (!reset_b) {
        next_rest_b = sample_rest_b_trilinear(back_pos, origin, dx, dims);
    }

    rest_out[c_idx] = DualRestField(
        vec4<f32>(next_rest_a, weight_a),
        vec4<f32>(next_rest_b, weight_b),
    );
    rest_curl_out[c_idx] = vec4<f32>(curl_vel, surface_prox);
}
"#;

/// All three per-subsystem Houdini FLIP WGSL modules `(label, source, entry_points)`, each
/// strictly obeying WebGPU `wgpu::Limits::default()` (`<= 8` storage buffers per shader stage).
#[must_use]
pub const fn houdini_fluid_pass_wgsl_modules() -> [(&'static str, &'static str, &'static [&'static str]); 3] {
    [
        (
            "houdini_reseed_wgsl",
            HOUDINI_RESEED_WGSL,
            &[
                "cs_houdini_classify_cells",
                "cs_houdini_cull_and_prune",
                "cs_houdini_reseed_narrow_band",
            ],
        ),
        (
            "houdini_viscosity_tension_wgsl",
            HOUDINI_VISCOSITY_TENSION_WGSL,
            &["cs_houdini_viscosity_tension"],
        ),
        (
            "houdini_dual_rest_wgsl",
            HOUDINI_DUAL_REST_WGSL,
            &["cs_houdini_dual_rest_advect"],
        ),
    ]
}

// ============================================================================
// 3. Deterministic CPU Reference Solvers (Exact Parity Baseline)
// ============================================================================

#[inline]
fn cpu_grid_idx(x: u32, y: u32, z: u32, dims: [u32; 3]) -> usize {
    ((z * dims[1] + y) * dims[0] + x) as usize
}

#[inline]
fn cpu_wang_hash(seed_in: u32) -> u32 {
    let mut s = (seed_in ^ 61) ^ (seed_in >> 16);
    s = s.wrapping_mul(9);
    s ^= s >> 4;
    s = s.wrapping_mul(0x27d4_eb2d);
    s ^= s >> 15;
    s
}

#[inline]
fn cpu_hash_to_unit_f32(h: u32) -> f32 {
    ((h & 0x00ff_ffff) as f32) / 16_777_216.0
}

#[inline]
fn cpu_lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn cpu_sample_vec3_trilinear(
    field: &[[f32; 3]],
    world_pos: [f32; 3],
    origin: [f32; 3],
    dx: f32,
    dims: [u32; 3],
) -> [f32; 3] {
    let gx = ((world_pos[0] - origin[0]) / dx - 0.5).clamp(0.0, (dims[0] - 1) as f32);
    let gy = ((world_pos[1] - origin[1]) / dx - 0.5).clamp(0.0, (dims[1] - 1) as f32);
    let gz = ((world_pos[2] - origin[2]) / dx - 0.5).clamp(0.0, (dims[2] - 1) as f32);

    let x0 = gx.floor() as u32;
    let y0 = gy.floor() as u32;
    let z0 = gz.floor() as u32;
    let x1 = (x0 + 1).min(dims[0] - 1);
    let y1 = (y0 + 1).min(dims[1] - 1);
    let z1 = (z0 + 1).min(dims[2] - 1);

    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;
    let fz = gz - z0 as f32;

    let c000 = field[cpu_grid_idx(x0, y0, z0, dims)];
    let c100 = field[cpu_grid_idx(x1, y0, z0, dims)];
    let c010 = field[cpu_grid_idx(x0, y1, z0, dims)];
    let c110 = field[cpu_grid_idx(x1, y1, z0, dims)];
    let c001 = field[cpu_grid_idx(x0, y0, z1, dims)];
    let c101 = field[cpu_grid_idx(x1, y0, z1, dims)];
    let c011 = field[cpu_grid_idx(x0, y1, z1, dims)];
    let c111 = field[cpu_grid_idx(x1, y1, z1, dims)];

    let c00 = cpu_lerp3(c000, c100, fx);
    let c10 = cpu_lerp3(c010, c110, fx);
    let c01 = cpu_lerp3(c001, c101, fx);
    let c11 = cpu_lerp3(c011, c111, fx);
    let c0 = cpu_lerp3(c00, c10, fy);
    let c1 = cpu_lerp3(c01, c11, fy);
    cpu_lerp3(c0, c1, fz)
}

/// Deterministic CPU reference for narrow-band adaptive particle reseeding.
///
/// Produces bit-exact [`GpuReseedStats`] and cell classifications matching the GPU passes.
#[must_use]
pub fn cpu_reseed_narrow_band(
    config: &NarrowBandReseedConfig,
    phi_grid: &[f32],
    mac_vel_grid: &[[f32; 4]],
    particles: &mut [GpuHoudiniParticle],
) -> (GpuReseedStats, Vec<u32>) {
    let dims = config.dims;
    let n_cells = config.cell_count();
    let dx = config.voxel_size.max(1.0e-4);
    let band = config.narrow_band_width_m();
    let max_per_cell = config
        .max_particles_per_cell
        .max(config.min_particles_per_cell);

    let mut cell_types = vec![HOUDINI_CELL_AIR; n_cells];
    let mut cell_counts = vec![0u32; n_cells];
    let mut stats = GpuReseedStats::default();

    for c_idx in 0..n_cells {
        let phi = phi_grid[c_idx];
        if phi < -band {
            cell_types[c_idx] = HOUDINI_CELL_INTERIOR_GRID_ONLY;
            stats.interior_grid_only_cells += 1;
        } else if phi.abs() <= band {
            cell_types[c_idx] = HOUDINI_CELL_SURFACE_BAND;
            stats.surface_band_cells += 1;
        } else {
            cell_types[c_idx] = HOUDINI_CELL_AIR;
        }
    }

    let mut free_list: Vec<usize> = Vec::with_capacity(particles.len());

    for (p_idx, p) in particles.iter_mut().enumerate() {
        if !p.is_active() {
            free_list.push(p_idx);
            continue;
        }

        let rx = ((p.pos_phi[0] - config.grid_origin[0]) / dx)
            .floor()
            .clamp(0.0, (dims[0] - 1) as f32) as u32;
        let ry = ((p.pos_phi[1] - config.grid_origin[1]) / dx)
            .floor()
            .clamp(0.0, (dims[1] - 1) as f32) as u32;
        let rz = ((p.pos_phi[2] - config.grid_origin[2]) / dx)
            .floor()
            .clamp(0.0, (dims[2] - 1) as f32) as u32;
        let c_idx = cpu_grid_idx(rx, ry, rz, dims);
        let phi = phi_grid[c_idx];

        if phi < -band {
            p.flags_seed[0] = 0;
            p.pos_phi[3] = phi;
            free_list.push(p_idx);
            stats.culled_deep_interior += 1;
        } else if phi > band {
            p.flags_seed[0] = 0;
            p.pos_phi[3] = phi;
            free_list.push(p_idx);
        } else {
            let prev = cell_counts[c_idx];
            cell_counts[c_idx] += 1;
            if prev >= max_per_cell {
                p.flags_seed[0] = 0;
                p.pos_phi[3] = phi;
                free_list.push(p_idx);
                stats.pruned_overdense += 1;
            } else {
                p.pos_phi[3] = phi;
                p.flags_seed[2] = c_idx as u32;
                stats.active_surface_particles += 1;
            }
        }
    }

    let vel_xyz: Vec<[f32; 3]> = mac_vel_grid.iter().map(|v| [v[0], v[1], v[2]]).collect();

    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let c_idx = cpu_grid_idx(x, y, z, dims);
                if cell_types[c_idx] != HOUDINI_CELL_SURFACE_BAND {
                    continue;
                }
                let cur = cell_counts[c_idx].min(max_per_cell);
                if cur >= config.min_particles_per_cell {
                    continue;
                }
                let needed = config.min_particles_per_cell - cur;
                let phi = phi_grid[c_idx];
                for s in 0..needed {
                    let Some(p_idx) = free_list.pop() else {
                        break;
                    };
                    let h0 = cpu_wang_hash(
                        ((c_idx as u32).wrapping_mul(73_856_093))
                            ^ (s.wrapping_mul(19_349_663))
                            ^ (config.frame_seed.wrapping_mul(83_492_791)),
                    );
                    let h1 = cpu_wang_hash(h0 ^ 0x9e37_79b9);
                    let h2 = cpu_wang_hash(h1 ^ 0x85eb_ca6b);
                    let jitter = [
                        0.2 + 0.6 * cpu_hash_to_unit_f32(h0),
                        0.2 + 0.6 * cpu_hash_to_unit_f32(h1),
                        0.2 + 0.6 * cpu_hash_to_unit_f32(h2),
                    ];
                    let world_pos = [
                        config.grid_origin[0] + (x as f32 + jitter[0]) * dx,
                        config.grid_origin[1] + (y as f32 + jitter[1]) * dx,
                        config.grid_origin[2] + (z as f32 + jitter[2]) * dx,
                    ];
                    let interp_vel = cpu_sample_vec3_trilinear(
                        &vel_xyz,
                        world_pos,
                        config.grid_origin,
                        dx,
                        dims,
                    );

                    particles[p_idx] = GpuHoudiniParticle {
                        pos_phi: [world_pos[0], world_pos[1], world_pos[2], phi],
                        vel_temp: [
                            interp_vel[0],
                            interp_vel[1],
                            interp_vel[2],
                            config.default_temp_k,
                        ],
                        flags_seed: [
                            HOUDINI_PARTICLE_ACTIVE | HOUDINI_PARTICLE_RESEEDED,
                            h0,
                            c_idx as u32,
                            0,
                        ],
                    };
                    cell_counts[c_idx] += 1;
                    stats.reseeded_particles += 1;
                    stats.active_surface_particles += 1;
                }
            }
        }
    }

    stats.free_list_count = free_list.len() as i32;
    (stats, cell_types)
}

/// Deterministic CPU reference for Carreau-Yasuda variable viscosity and CSF surface tension.
///
/// Returns `(vel_out, diag_out)` matching `cs_houdini_viscosity_tension`:
/// - `vel_out[i]` = `[vx_new, vy_new, vz_new, mu]`
/// - `diag_out[i]` = `[a_st_x, a_st_y, a_st_z, kappa]`
#[must_use]
pub fn cpu_viscosity_tension(
    config: &ViscosityTensionConfig,
    phi_grid: &[f32],
    vel_in: &[[f32; 4]],
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let dims = config.dims;
    let n_cells = (dims[0] * dims[1] * dims[2]) as usize;
    let dx = config.voxel_size.max(1.0e-4);
    let dt = config.dt.max(0.0);
    let sigma = config.surface_tension_sigma.max(0.0);
    let rho = config.density_rho.max(1.0);
    let band = config.narrow_band_width_m.max(1.0e-4);
    let inv_2dx = 0.5 / dx;

    let load_phi = |x: i32, y: i32, z: i32| -> f32 {
        let cx = x.clamp(0, dims[0] as i32 - 1) as u32;
        let cy = y.clamp(0, dims[1] as i32 - 1) as u32;
        let cz = z.clamp(0, dims[2] as i32 - 1) as u32;
        phi_grid[cpu_grid_idx(cx, cy, cz, dims)]
    };

    let load_vel = |x: i32, y: i32, z: i32| -> [f32; 3] {
        let cx = x.clamp(0, dims[0] as i32 - 1) as u32;
        let cy = y.clamp(0, dims[1] as i32 - 1) as u32;
        let cz = z.clamp(0, dims[2] as i32 - 1) as u32;
        let v = vel_in[cpu_grid_idx(cx, cy, cz, dims)];
        [v[0], v[1], v[2]]
    };

    let grad_phi = |x: i32, y: i32, z: i32| -> [f32; 3] {
        [
            (load_phi(x + 1, y, z) - load_phi(x - 1, y, z)) * inv_2dx,
            (load_phi(x, y + 1, z) - load_phi(x, y - 1, z)) * inv_2dx,
            (load_phi(x, y, z + 1) - load_phi(x, y, z - 1)) * inv_2dx,
        ]
    };

    let unit_normal = |x: i32, y: i32, z: i32| -> [f32; 3] {
        let g = grad_phi(x, y, z);
        let mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if mag < 1.0e-5 {
            [0.0, 0.0, 0.0]
        } else {
            [g[0] / mag, g[1] / mag, g[2] / mag]
        }
    };

    let mut vel_out = vec![[0.0f32; 4]; n_cells];
    let mut diag_out = vec![[0.0f32; 4]; n_cells];

    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let ix = x as i32;
                let iy = y as i32;
                let iz = z as i32;
                let c_idx = cpu_grid_idx(x, y, z, dims);
                let phi_c = phi_grid[c_idx];
                let vt = vel_in[c_idx];
                let v_c = [vt[0], vt[1], vt[2]];
                let temp_k = vt[3];

                if phi_c > band {
                    vel_out[c_idx] = [v_c[0], v_c[1], v_c[2], 0.0];
                    diag_out[c_idx] = [0.0; 4];
                    continue;
                }

                let mut a_st = [0.0f32; 3];
                let mut kappa = 0.0f32;
                if phi_c.abs() <= band {
                    let g_c = grad_phi(ix, iy, iz);
                    let nx_p = unit_normal(ix + 1, iy, iz)[0];
                    let nx_m = unit_normal(ix - 1, iy, iz)[0];
                    let ny_p = unit_normal(ix, iy + 1, iz)[1];
                    let ny_m = unit_normal(ix, iy - 1, iz)[1];
                    let nz_p = unit_normal(ix, iy, iz + 1)[2];
                    let nz_m = unit_normal(ix, iy, iz - 1)[2];

                    let div_n = ((nx_p - nx_m) + (ny_p - ny_m) + (nz_p - nz_m)) * inv_2dx;
                    let k_limit = 2.0 / dx;
                    kappa = (-div_n).clamp(-k_limit, k_limit);

                    let delta_w = (1.0 - phi_c.abs() / band).clamp(0.0, 1.0);
                    let scale = (sigma * kappa * delta_w) / rho;
                    a_st = [g_c[0] * scale, g_c[1] * scale, g_c[2] * scale];
                }

                let vx_p = load_vel(ix + 1, iy, iz);
                let vx_m = load_vel(ix - 1, iy, iz);
                let vy_p = load_vel(ix, iy + 1, iz);
                let vy_m = load_vel(ix, iy - 1, iz);
                let vz_p = load_vel(ix, iy, iz + 1);
                let vz_m = load_vel(ix, iy, iz - 1);

                let dvdx = [
                    (vx_p[0] - vx_m[0]) * inv_2dx,
                    (vx_p[1] - vx_m[1]) * inv_2dx,
                    (vx_p[2] - vx_m[2]) * inv_2dx,
                ];
                let dvdy = [
                    (vy_p[0] - vy_m[0]) * inv_2dx,
                    (vy_p[1] - vy_m[1]) * inv_2dx,
                    (vy_p[2] - vy_m[2]) * inv_2dx,
                ];
                let dvdz = [
                    (vz_p[0] - vz_m[0]) * inv_2dx,
                    (vz_p[1] - vz_m[1]) * inv_2dx,
                    (vz_p[2] - vz_m[2]) * inv_2dx,
                ];

                let d_xx = dvdx[0];
                let d_yy = dvdy[1];
                let d_zz = dvdz[2];
                let d_xy = 0.5 * (dvdy[0] + dvdx[1]);
                let d_xz = 0.5 * (dvdz[0] + dvdx[2]);
                let d_yz = 0.5 * (dvdz[1] + dvdy[2]);

                let d_double_dot = (d_xx * d_xx + d_yy * d_yy + d_zz * d_zz)
                    + 2.0 * (d_xy * d_xy + d_xz * d_xz + d_yz * d_yz);
                let shear_rate = (2.0 * d_double_dot).max(0.0).sqrt();

                let a_cy = config.a_cy.max(0.1);
                let lg = (config.lambda_cy.max(0.0) * shear_rate).max(0.0);
                let cy_factor = (1.0 + lg.powf(a_cy)).powf((config.n_cy - 1.0) / a_cy);
                let thermal_exp = (-config.beta_temp * (temp_k - config.t_ref)).clamp(-20.0, 20.0);
                let mu = (config.mu_inf.max(0.0)
                    + (config.mu_0.max(0.0) - config.mu_inf.max(0.0))
                        * cy_factor
                        * thermal_exp.exp())
                .max(0.0);

                let nu = mu / rho;
                let alpha = (6.0 * nu * dt) / (dx * dx);
                let inv_denom = 1.0 / (1.0 + alpha);
                let mut v_new = [0.0f32; 3];
                for axis in 0..3 {
                    let v_avg = (vx_p[axis]
                        + vx_m[axis]
                        + vy_p[axis]
                        + vy_m[axis]
                        + vz_p[axis]
                        + vz_m[axis])
                        / 6.0;
                    let v_star = v_c[axis] + a_st[axis] * dt;
                    v_new[axis] = (v_star + alpha * v_avg) * inv_denom;
                }

                vel_out[c_idx] = [v_new[0], v_new[1], v_new[2], mu];
                diag_out[c_idx] = [a_st[0], a_st[1], a_st[2], kappa];
            }
        }
    }

    (vel_out, diag_out)
}

/// Analytic 3D curl-noise velocity matching `analytic_curl_noise` in WGSL.
#[inline]
#[must_use]
pub fn cpu_analytic_curl_noise(p: [f32; 3], k: f32) -> [f32; 3] {
    let sx = (k * p[0]).sin();
    let cx = (k * p[0]).cos();
    let sy = (k * p[1]).sin();
    let cy = (k * p[1]).cos();
    let sz = (k * p[2]).sin();
    let cz = (k * p[2]).cos();

    let dpsi_z_dy = -k * sx * sy;
    let dpsi_y_dz = k * cz * cx;
    let dpsi_x_dz = -k * sy * sz;
    let dpsi_z_dx = k * cx * cy;
    let dpsi_y_dx = -k * sz * sx;
    let dpsi_x_dy = k * cy * cz;

    [
        dpsi_z_dy - dpsi_y_dz,
        dpsi_x_dz - dpsi_z_dx,
        dpsi_y_dx - dpsi_x_dy,
    ]
}

/// Initialize dual-rest-field coordinates to each voxel's world-space center at `t = 0`.
#[must_use]
pub fn init_dual_rest_grid(config: &DualRestAdvectConfig) -> Vec<GpuDualRestField> {
    let dims = config.dims;
    let dx = config.voxel_size.max(1.0e-4);
    let mut out = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let wx = config.grid_origin[0] + (x as f32 + 0.5) * dx;
                let wy = config.grid_origin[1] + (y as f32 + 0.5) * dx;
                let wz = config.grid_origin[2] + (z as f32 + 0.5) * dx;
                out.push(GpuDualRestField {
                    rest_a_weight: [wx, wy, wz, 0.0],
                    rest_b_weight: [wx, wy, wz, 1.0],
                });
            }
        }
    }
    out
}

/// Deterministic CPU reference for `cs_houdini_dual_rest_advect`.
///
/// Returns `(rest_out, curl_out)`.
#[must_use]
pub fn cpu_dual_rest_advect(
    config: &DualRestAdvectConfig,
    rest_in: &[GpuDualRestField],
    vel_field: &[[f32; 4]],
    phi_field: &[f32],
    dt: f32,
    prev_time: f32,
    curr_time: f32,
) -> (Vec<GpuDualRestField>, Vec<[f32; 4]>) {
    let dims = config.dims;
    let n_cells = (dims[0] * dims[1] * dims[2]) as usize;
    let dx = config.voxel_size.max(1.0e-4);
    let period = config.cycle_period.max(1.0e-3);
    let band = config.narrow_band_width_m.max(1.0e-4);

    let rest_a_slice: Vec<[f32; 3]> = rest_in
        .iter()
        .map(|r| [r.rest_a_weight[0], r.rest_a_weight[1], r.rest_a_weight[2]])
        .collect();
    let rest_b_slice: Vec<[f32; 3]> = rest_in
        .iter()
        .map(|r| [r.rest_b_weight[0], r.rest_b_weight[1], r.rest_b_weight[2]])
        .collect();

    let cyc_a_prev = (prev_time / period).floor();
    let cyc_a_curr = (curr_time / period).floor();
    let phase_a = (curr_time / period) - cyc_a_curr;
    let weight_a = 1.0 - (2.0 * phase_a - 1.0).abs();

    let cyc_b_prev = (prev_time / period + 0.5).floor();
    let cyc_b_curr = (curr_time / period + 0.5).floor();
    let phase_b = (curr_time / period + 0.5) - cyc_b_curr;
    let weight_b = 1.0 - (2.0 * phase_b - 1.0).abs();

    let reset_a = (cyc_a_curr > cyc_a_prev) || (weight_a <= 1.0e-5);
    let reset_b = (cyc_b_curr > cyc_b_prev) || (weight_b <= 1.0e-5);

    let mut rest_out = vec![GpuDualRestField::default(); n_cells];
    let mut curl_out = vec![[0.0f32; 4]; n_cells];

    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let c_idx = cpu_grid_idx(x, y, z, dims);
                let world_pos = [
                    config.grid_origin[0] + (x as f32 + 0.5) * dx,
                    config.grid_origin[1] + (y as f32 + 0.5) * dx,
                    config.grid_origin[2] + (z as f32 + 0.5) * dx,
                ];
                let phi = phi_field[c_idx];
                let norm_phi = phi / band;
                let surface_prox = (-(norm_phi * norm_phi)).exp();
                let raw_curl = cpu_analytic_curl_noise(world_pos, config.curl_frequency);
                let curl_scale = config.curl_strength * surface_prox;
                let curl_vel = [
                    raw_curl[0] * curl_scale,
                    raw_curl[1] * curl_scale,
                    raw_curl[2] * curl_scale,
                ];
                let v = vel_field[c_idx];
                let back_pos = [
                    world_pos[0] - (v[0] + curl_vel[0]) * dt,
                    world_pos[1] - (v[1] + curl_vel[1]) * dt,
                    world_pos[2] - (v[2] + curl_vel[2]) * dt,
                ];

                let next_a = if reset_a {
                    world_pos
                } else {
                    cpu_sample_vec3_trilinear(&rest_a_slice, back_pos, config.grid_origin, dx, dims)
                };
                let next_b = if reset_b {
                    world_pos
                } else {
                    cpu_sample_vec3_trilinear(&rest_b_slice, back_pos, config.grid_origin, dx, dims)
                };

                rest_out[c_idx] = GpuDualRestField {
                    rest_a_weight: [next_a[0], next_a[1], next_a[2], weight_a],
                    rest_b_weight: [next_b[0], next_b[1], next_b[2], weight_b],
                };
                curl_out[c_idx] = [curl_vel[0], curl_vel[1], curl_vel[2], surface_prox];
            }
        }
    }

    (rest_out, curl_out)
}

// ============================================================================
// 4. Hardware wgpu 30 Compute Runners
// ============================================================================

/// Output pair `(vel_out_with_mu, csf_accel_with_kappa)` from `cs_houdini_viscosity_tension`.
pub type ViscosityTensionOutput = (Vec<[f32; 4]>, Vec<[f32; 4]>);

/// Compiled `wgpu 30` compute pipelines for all Houdini FLIP upgrade passes.
#[derive(Debug)]
pub struct HoudiniFluidUpgradePipelines {
    classify_cells_pipeline: wgpu::ComputePipeline,
    cull_and_prune_pipeline: wgpu::ComputePipeline,
    reseed_narrow_band_pipeline: wgpu::ComputePipeline,
    reseed_bgl: wgpu::BindGroupLayout,
    viscosity_tension_pipeline: wgpu::ComputePipeline,
    viscosity_bgl: wgpu::BindGroupLayout,
    dual_rest_pipeline: wgpu::ComputePipeline,
    dual_rest_bgl: wgpu::BindGroupLayout,
}

impl HoudiniFluidUpgradePipelines {
    /// Compile all three per-subsystem WGSL modules (`<= 8` storage buffers/stage) and create
    /// all five compute pipelines on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let reseed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("houdini_reseed_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HOUDINI_RESEED_WGSL.into()),
        });
        let viscosity_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("houdini_viscosity_tension_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HOUDINI_VISCOSITY_TENSION_WGSL.into()),
        });
        let dual_rest_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("houdini_dual_rest_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HOUDINI_DUAL_REST_WGSL.into()),
        });

        let reseed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("houdini_reseed_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });
        let reseed_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("houdini_reseed_layout"),
            bind_group_layouts: &[Some(&reseed_bgl)],
            immediate_size: 0,
        });

        let classify_cells_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_houdini_classify_cells"),
                layout: Some(&reseed_layout),
                module: &reseed_shader,
                entry_point: Some("cs_houdini_classify_cells"),
                compilation_options: Default::default(),
                cache: None,
            });
        let cull_and_prune_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_houdini_cull_and_prune"),
                layout: Some(&reseed_layout),
                module: &reseed_shader,
                entry_point: Some("cs_houdini_cull_and_prune"),
                compilation_options: Default::default(),
                cache: None,
            });
        let reseed_narrow_band_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_houdini_reseed_narrow_band"),
                layout: Some(&reseed_layout),
                module: &reseed_shader,
                entry_point: Some("cs_houdini_reseed_narrow_band"),
                compilation_options: Default::default(),
                cache: None,
            });

        let viscosity_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("houdini_viscosity_tension_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });
        let viscosity_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("houdini_viscosity_tension_layout"),
            bind_group_layouts: &[Some(&viscosity_bgl)],
            immediate_size: 0,
        });
        let viscosity_tension_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_houdini_viscosity_tension"),
                layout: Some(&viscosity_layout),
                module: &viscosity_shader,
                entry_point: Some("cs_houdini_viscosity_tension"),
                compilation_options: Default::default(),
                cache: None,
            });

        let dual_rest_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("houdini_dual_rest_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ],
        });
        let dual_rest_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("houdini_dual_rest_layout"),
            bind_group_layouts: &[Some(&dual_rest_bgl)],
            immediate_size: 0,
        });
        let dual_rest_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_houdini_dual_rest_advect"),
            layout: Some(&dual_rest_layout),
            module: &dual_rest_shader,
            entry_point: Some("cs_houdini_dual_rest_advect"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            classify_cells_pipeline,
            cull_and_prune_pipeline,
            reseed_narrow_band_pipeline,
            reseed_bgl,
            viscosity_tension_pipeline,
            viscosity_bgl,
            dual_rest_pipeline,
            dual_rest_bgl,
        }
    }

    /// Execute the 3-stage Narrow-Band Adaptive Particle Reseeding pipeline on GPU and read back
    /// `(GpuReseedStats, updated_particles, cell_types)`.
    pub fn run_reseed_narrow_band(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &NarrowBandReseedConfig,
        phi_grid: &[f32],
        mac_vel_grid: &[[f32; 4]],
        particles: &[GpuHoudiniParticle],
    ) -> Result<(GpuReseedStats, Vec<GpuHoudiniParticle>, Vec<u32>), RenderHardwareError> {
        let n_cells = config.cell_count();
        let max_particles = particles.len() as u32;
        let uniform = config.to_uniform(max_particles);

        let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reseed_cfg_buf"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let phi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reseed_phi_buf"),
            contents: bytemuck::cast_slice(phi_grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reseed_mac_vel_buf"),
            contents: bytemuck::cast_slice(mac_vel_grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_type_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reseed_cell_type_buf"),
            size: (n_cells * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cell_count_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reseed_cell_count_buf"),
            size: (n_cells * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reseed_particles_buf"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let free_list_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reseed_free_list_buf"),
            size: ((particles.len().max(1)) * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let zero_stats = GpuReseedStats::default();
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reseed_stats_buf"),
            contents: bytemuck::bytes_of(&zero_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("houdini_reseed_bg"),
            layout: &self.reseed_bgl,
            entries: &[
                bg_entry(0, &cfg_buf),
                bg_entry(1, &phi_buf),
                bg_entry(2, &vel_buf),
                bg_entry(3, &cell_type_buf),
                bg_entry(4, &cell_count_buf),
                bg_entry(5, &particle_buf),
                bg_entry(6, &free_list_buf),
                bg_entry(7, &stats_buf),
            ],
        });

        let wg_x = config.dims[0].div_ceil(GRID_WG_DIM);
        let wg_y = config.dims[1].div_ceil(GRID_WG_DIM);
        let wg_z = config.dims[2].div_ceil(GRID_WG_DIM);
        let wg_p = max_particles.div_ceil(PARTICLE_WG_SIZE);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("houdini_reseed_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_houdini_classify_cells"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.classify_cells_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_houdini_cull_and_prune"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_and_prune_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_p, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_houdini_reseed_narrow_band"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reseed_narrow_band_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        let stats_staging = create_readback_buffer(device, "reseed_stats_readback", 32);
        let particles_bytes = std::mem::size_of_val(particles) as u64;
        let particles_staging =
            create_readback_buffer(device, "reseed_particles_readback", particles_bytes);
        let cell_types_bytes = (n_cells * std::mem::size_of::<u32>()) as u64;
        let cell_types_staging =
            create_readback_buffer(device, "reseed_cell_types_readback", cell_types_bytes);

        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_staging, 0, 32);
        encoder.copy_buffer_to_buffer(&particle_buf, 0, &particles_staging, 0, particles_bytes);
        encoder.copy_buffer_to_buffer(&cell_type_buf, 0, &cell_types_staging, 0, cell_types_bytes);

        queue.submit(Some(encoder.finish()));

        let stats_vec: Vec<GpuReseedStats> = readback_pod_vec(device, &stats_staging)?;
        let out_particles: Vec<GpuHoudiniParticle> = readback_pod_vec(device, &particles_staging)?;
        let out_cell_types: Vec<u32> = readback_pod_vec(device, &cell_types_staging)?;

        Ok((stats_vec[0], out_particles, out_cell_types))
    }

    /// Execute `cs_houdini_viscosity_tension` on GPU and read back `(vel_out, diag_out)`.
    pub fn run_viscosity_tension(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ViscosityTensionConfig,
        phi_grid: &[f32],
        vel_in: &[[f32; 4]],
    ) -> Result<ViscosityTensionOutput, RenderHardwareError> {
        let n_cells = (config.dims[0] * config.dims[1] * config.dims[2]) as usize;
        let uniform = config.to_uniform();

        let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visc_cfg_buf"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let phi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visc_phi_buf"),
            contents: bytemuck::cast_slice(phi_grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vel_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visc_vel_in_buf"),
            contents: bytemuck::cast_slice(vel_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (n_cells * std::mem::size_of::<[f32; 4]>()) as u64;
        let vel_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visc_vel_out_buf"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let diag_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visc_diag_out_buf"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("houdini_visc_bg"),
            layout: &self.viscosity_bgl,
            entries: &[
                bg_entry(0, &cfg_buf),
                bg_entry(1, &phi_buf),
                bg_entry(2, &vel_in_buf),
                bg_entry(3, &vel_out_buf),
                bg_entry(4, &diag_out_buf),
            ],
        });

        let wg_x = config.dims[0].div_ceil(GRID_WG_DIM);
        let wg_y = config.dims[1].div_ceil(GRID_WG_DIM);
        let wg_z = config.dims[2].div_ceil(GRID_WG_DIM);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("houdini_visc_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_houdini_viscosity_tension"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.viscosity_tension_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        let vel_staging = create_readback_buffer(device, "visc_vel_readback", out_bytes);
        let diag_staging = create_readback_buffer(device, "visc_diag_readback", out_bytes);
        encoder.copy_buffer_to_buffer(&vel_out_buf, 0, &vel_staging, 0, out_bytes);
        encoder.copy_buffer_to_buffer(&diag_out_buf, 0, &diag_staging, 0, out_bytes);

        queue.submit(Some(encoder.finish()));

        let vel_out: Vec<[f32; 4]> = readback_pod_vec(device, &vel_staging)?;
        let diag_out: Vec<[f32; 4]> = readback_pod_vec(device, &diag_staging)?;
        Ok((vel_out, diag_out))
    }

    /// Execute `cs_houdini_dual_rest_advect` on GPU for a single step and read back
    /// `(rest_out, curl_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dual_rest_advect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &DualRestAdvectConfig,
        rest_in: &[GpuDualRestField],
        vel_field: &[[f32; 4]],
        phi_field: &[f32],
        dt: f32,
        prev_time: f32,
        curr_time: f32,
    ) -> Result<(Vec<GpuDualRestField>, Vec<[f32; 4]>), RenderHardwareError> {
        let n_cells = (config.dims[0] * config.dims[1] * config.dims[2]) as usize;
        let uniform = config.to_uniform(dt, prev_time, curr_time);

        let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rest_cfg_buf"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let rest_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rest_in_buf"),
            contents: bytemuck::cast_slice(rest_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rest_vel_buf"),
            contents: bytemuck::cast_slice(vel_field),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let phi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rest_phi_buf"),
            contents: bytemuck::cast_slice(phi_field),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let rest_bytes = (n_cells * std::mem::size_of::<GpuDualRestField>()) as u64;
        let curl_bytes = (n_cells * std::mem::size_of::<[f32; 4]>()) as u64;
        let rest_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rest_out_buf"),
            size: rest_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let curl_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rest_curl_out_buf"),
            size: curl_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("houdini_dual_rest_bg"),
            layout: &self.dual_rest_bgl,
            entries: &[
                bg_entry(0, &cfg_buf),
                bg_entry(1, &rest_in_buf),
                bg_entry(2, &vel_buf),
                bg_entry(3, &phi_buf),
                bg_entry(4, &rest_out_buf),
                bg_entry(5, &curl_out_buf),
            ],
        });

        let wg_x = config.dims[0].div_ceil(GRID_WG_DIM);
        let wg_y = config.dims[1].div_ceil(GRID_WG_DIM);
        let wg_z = config.dims[2].div_ceil(GRID_WG_DIM);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("houdini_dual_rest_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_houdini_dual_rest_advect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dual_rest_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        let rest_staging = create_readback_buffer(device, "rest_out_readback", rest_bytes);
        let curl_staging = create_readback_buffer(device, "rest_curl_readback", curl_bytes);
        encoder.copy_buffer_to_buffer(&rest_out_buf, 0, &rest_staging, 0, rest_bytes);
        encoder.copy_buffer_to_buffer(&curl_out_buf, 0, &curl_staging, 0, curl_bytes);

        queue.submit(Some(encoder.finish()));

        let rest_out: Vec<GpuDualRestField> = readback_pod_vec(device, &rest_staging)?;
        let curl_out: Vec<[f32; 4]> = readback_pod_vec(device, &curl_staging)?;
        Ok((rest_out, curl_out))
    }
}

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

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn create_readback_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn readback_pod_vec<T: Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<Vec<T>, RenderHardwareError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        rx.try_recv().map_err(|_| std::sync::mpsc::RecvError)
    };
    if let Err(poll_err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            staging.unmap();
        }
        return Err(RenderHardwareError::Poll(poll_err));
    }
    recv_res
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))?
        .map_err(RenderHardwareError::BufferMap)?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map range failed: {e}")))?;
    let elem_size = std::mem::size_of::<T>();
    let elem_count = if elem_size == 0 {
        0
    } else {
        mapped.len() / elem_size
    };
    let mut result = vec![T::zeroed(); elem_count];
    if elem_count > 0 {
        let byte_len = elem_count * elem_size;
        bytemuck::cast_slice_mut::<T, u8>(&mut result).copy_from_slice(&mapped[..byte_len]);
    }
    drop(mapped);
    staging.unmap();
    Ok(result)
}

// ============================================================================
// 5. Live Apple Metal Hardware Execution & Deterministic CPU Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    static METAL_HOUDINI_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn houdini_fluid_upgrade_wgsl_validates_on_metal() {
        let _guard = METAL_HOUDINI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for Houdini fluid WGSL validation");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for (label, source, entries) in houdini_fluid_pass_wgsl_modules() {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            for &entry in entries {
                let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &sm,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            }
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Houdini fluid WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_narrow_band_reseed_matches_cpu_reference() {
        let _guard = METAL_HOUDINI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute narrow-band reseeding test");
            }
            return;
        };

        let config = NarrowBandReseedConfig {
            dims: [8, 12, 8],
            grid_origin: [0.0, 0.0, 0.0],
            voxel_size: 0.25,
            narrow_band_width_cells: 1.5, // band = 0.375 m
            min_particles_per_cell: 2,
            max_particles_per_cell: 4,
            frame_seed: 42,
            default_temp_k: 295.0,
        };
        let n_cells = config.cell_count();
        let dx = config.voxel_size;
        // Horizontal free surface at y = 2.0 m (cell y = 8):
        // y < 1.625 m -> deep interior (grid-only), 1.625..=2.375 m -> surface narrow band, y > 2.375 m -> air.
        let water_level_y = 2.0_f32;
        let mut phi_grid = vec![0.0_f32; n_cells];
        let mut mac_vel_grid = vec![[0.0_f32; 4]; n_cells];
        for z in 0..config.dims[2] {
            for y in 0..config.dims[1] {
                for x in 0..config.dims[0] {
                    let idx = cpu_grid_idx(x, y, z, config.dims);
                    let wy = (y as f32 + 0.5) * dx;
                    phi_grid[idx] = wy - water_level_y;
                    mac_vel_grid[idx] = [1.5, -0.25, 0.75, 0.0];
                }
            }
        }

        // Populate particles:
        // 1. Deep interior particles (y = 0..5) -> MUST be culled into free list.
        // 2. Over-dense surface cells (x < 2, y = 7..9, z < 2): 7 particles/cell -> MUST prune 3/cell.
        // 3. Sparse surface cells (remaining surface-band cells have 0 particles) -> MUST reseed 2/cell.
        let mut init_particles = Vec::new();
        let mut seed = 1u32;
        for z in 0..config.dims[2] {
            for y in 0..5 {
                for x in 0..config.dims[0] {
                    let pos = [
                        (x as f32 + 0.5) * dx,
                        (y as f32 + 0.5) * dx,
                        (z as f32 + 0.5) * dx,
                    ];
                    init_particles.push(GpuHoudiniParticle::new_active(pos, [0.0; 3], 295.0, seed));
                    seed += 1;
                }
            }
        }
        for z in 0..2 {
            for y in 7..9 {
                for x in 0..2 {
                    for k in 0..7 {
                        let pos = [
                            (x as f32 + 0.2 + 0.1 * (k % 3) as f32) * dx,
                            (y as f32 + 0.5) * dx,
                            (z as f32 + 0.2 + 0.1 * (k / 3) as f32) * dx,
                        ];
                        init_particles.push(GpuHoudiniParticle::new_active(
                            pos,
                            [1.5, -0.25, 0.75],
                            295.0,
                            seed,
                        ));
                        seed += 1;
                    }
                }
            }
        }
        // Extra inactive reserve slots to ensure free list can satisfy all reseeds.
        for _ in 0..512 {
            init_particles.push(GpuHoudiniParticle::inactive(seed));
            seed += 1;
        }

        let mut cpu_particles = init_particles.clone();
        let (cpu_stats, cpu_cell_types) =
            cpu_reseed_narrow_band(&config, &phi_grid, &mac_vel_grid, &mut cpu_particles);

        let pipelines = HoudiniFluidUpgradePipelines::new(device);
        let (gpu_stats, gpu_particles, gpu_cell_types) = pipelines
            .run_reseed_narrow_band(
                device,
                queue,
                &config,
                &phi_grid,
                &mac_vel_grid,
                &init_particles,
            )
            .expect("Metal narrow-band reseed must succeed");

        assert!(
            gpu_stats.culled_deep_interior > 0,
            "Deep interior particles must be culled: {gpu_stats:?}"
        );
        assert!(
            gpu_stats.reseeded_particles > 0,
            "Sparse surface cells must be reseeded: {gpu_stats:?}"
        );
        assert!(
            gpu_stats.pruned_overdense > 0,
            "Over-dense surface cells must be pruned: {gpu_stats:?}"
        );
        assert!(
            gpu_stats.interior_grid_only_cells > 0 && gpu_stats.surface_band_cells > 0,
            "Both interior grid-only and surface-band cells must be classified: {gpu_stats:?}"
        );

        // Bit-exact GPU/CPU parity on every atomic stat counter and cell classification!
        assert_eq!(
            gpu_stats, cpu_stats,
            "GPU/CPU GpuReseedStats must match exactly"
        );
        assert_eq!(
            gpu_cell_types, cpu_cell_types,
            "GPU/CPU cell classifications must match exactly"
        );

        // Verify all newly reseeded particles on GPU interpolated the exact MAC velocity.
        let mut reseeded_checked = 0usize;
        for p in &gpu_particles {
            if p.is_active() {
                assert!(
                    p.pos_phi[3].abs() <= config.narrow_band_width_m() + 1.0e-5,
                    "Active particle must reside inside narrow band, got phi={}",
                    p.pos_phi[3]
                );
            }
            if p.is_reseeded() {
                assert!((p.vel_temp[0] - 1.5).abs() < 1.0e-4);
                assert!((p.vel_temp[1] + 0.25).abs() < 1.0e-4);
                assert!((p.vel_temp[2] - 0.75).abs() < 1.0e-4);
                reseeded_checked += 1;
            }
        }
        assert_eq!(reseeded_checked, gpu_stats.reseeded_particles as usize);
    }

    #[test]
    fn live_metal_csf_surface_tension_and_carreau_yasuda_viscosity_parity() {
        let _guard = METAL_HOUDINI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute viscosity & surface tension test");
            }
            return;
        };

        let dims = [12, 12, 12];
        let dx = 0.15_f32;
        let dt = 0.04_f32;
        let n_cells = (dims[0] * dims[1] * dims[2]) as usize;

        // Spherical liquid droplet centered at grid center (6.0, 6.0, 6.0) with radius 3.5 cells.
        let center = [6.0_f32 * dx, 6.0 * dx, 6.0 * dx];
        let radius = 3.5 * dx;
        let mut phi_grid = vec![0.0_f32; n_cells];
        // High-frequency shear velocity field along Y to test viscous shear damping.
        let mut vel_water_in = vec![[0.0_f32; 4]; n_cells];
        let mut vel_lava_in = vec![[0.0_f32; 4]; n_cells];

        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let idx = cpu_grid_idx(x, y, z, dims);
                    let wx = (x as f32 + 0.5) * dx;
                    let wy = (y as f32 + 0.5) * dx;
                    let wz = (z as f32 + 0.5) * dx;
                    let dist = ((wx - center[0]).powi(2)
                        + (wy - center[1]).powi(2)
                        + (wz - center[2]).powi(2))
                    .sqrt();
                    phi_grid[idx] = dist - radius;

                    let vx =
                        4.0 * (3.0 * std::f32::consts::TAU * (y as f32) / (dims[1] as f32)).sin();
                    vel_water_in[idx] = [vx, 0.0, 0.0, 293.15];
                    vel_lava_in[idx] = [vx, 0.0, 0.0, 1250.0]; // Slightly cooled lava -> very viscous
                }
            }
        }

        let water_cfg = ViscosityTensionConfig::from_preset(ViscosityPreset::Water, dims, dx, dt);
        let lava_cfg =
            ViscosityTensionConfig::from_preset(ViscosityPreset::MoltenLava, dims, dx, dt);
        let honey_cfg = ViscosityTensionConfig::from_preset(ViscosityPreset::Honey, dims, dx, dt);
        let mud_cfg = ViscosityTensionConfig::from_preset(ViscosityPreset::WetMud, dims, dx, dt);
        assert!(mud_cfg.mu_0 > mud_cfg.mu_inf && honey_cfg.mu_0 > water_cfg.mu_0);

        let pipelines = HoudiniFluidUpgradePipelines::new(device);

        // Run Water & Lava on live Metal GPU and CPU reference.
        let (gpu_water_v, gpu_water_d) = pipelines
            .run_viscosity_tension(device, queue, &water_cfg, &phi_grid, &vel_water_in)
            .expect("Metal water viscosity/tension pass must succeed");
        let (cpu_water_v, cpu_water_d) =
            cpu_viscosity_tension(&water_cfg, &phi_grid, &vel_water_in);

        let (gpu_lava_v, gpu_lava_d) = pipelines
            .run_viscosity_tension(device, queue, &lava_cfg, &phi_grid, &vel_lava_in)
            .expect("Metal lava viscosity/tension pass must succeed");
        let (cpu_lava_v, cpu_lava_d) = cpu_viscosity_tension(&lava_cfg, &phi_grid, &vel_lava_in);

        // 1. Exact GPU/CPU parity check across all cells.
        for i in 0..n_cells {
            for c in 0..4 {
                assert!(
                    (gpu_water_v[i][c] - cpu_water_v[i][c]).abs() < 1.0e-4,
                    "Water vel/mu mismatch at cell {i} ch {c}: gpu={} cpu={}",
                    gpu_water_v[i][c],
                    cpu_water_v[i][c]
                );
                assert!(
                    (gpu_water_d[i][c] - cpu_water_d[i][c]).abs() < 1.0e-4,
                    "Water CSF diag mismatch at cell {i} ch {c}: gpu={} cpu={}",
                    gpu_water_d[i][c],
                    cpu_water_d[i][c]
                );
                assert!(
                    (gpu_lava_v[i][c] - cpu_lava_v[i][c]).abs() < 2.0e-3,
                    "Lava vel/mu mismatch at cell {i} ch {c}: gpu={} cpu={}",
                    gpu_lava_v[i][c],
                    cpu_lava_v[i][c]
                );
                assert!(
                    (gpu_lava_d[i][c] - cpu_lava_d[i][c]).abs() < 1.0e-4,
                    "Lava CSF diag mismatch at cell {i} ch {c}: gpu={} cpu={}",
                    gpu_lava_d[i][c],
                    cpu_lava_d[i][c]
                );
            }
        }

        // 2. Verify curved droplet SDF generates inward CSF surface tension acceleration.
        let mut inward_surface_cells = 0usize;
        for z in 1..(dims[2] - 1) {
            for y in 1..(dims[1] - 1) {
                for x in 1..(dims[0] - 1) {
                    let idx = cpu_grid_idx(x, y, z, dims);
                    if phi_grid[idx].abs() < dx * 0.75 {
                        let wx = (x as f32 + 0.5) * dx;
                        let wy = (y as f32 + 0.5) * dx;
                        let wz = (z as f32 + 0.5) * dx;
                        let to_center = [center[0] - wx, center[1] - wy, center[2] - wz];
                        let a_st = gpu_lava_d[idx];
                        let inward_dot = a_st[0] * to_center[0]
                            + a_st[1] * to_center[1]
                            + a_st[2] * to_center[2];
                        assert!(
                            a_st[3] < -0.5,
                            "Spherical droplet curvature kappa must be negative, got {}",
                            a_st[3]
                        );
                        assert!(
                            inward_dot > 0.0,
                            "CSF surface tension must pull droplet surface inward, got dot={inward_dot}"
                        );
                        inward_surface_cells += 1;
                    }
                }
            }
        }
        assert!(
            inward_surface_cells > 20,
            "Expected curved droplet surface cells, got {inward_surface_cells}"
        );

        // 3. Verify high-viscosity Molten Lava damps velocity shear significantly more than Water.
        let mut water_ke = 0.0_f64;
        let mut lava_ke = 0.0_f64;
        let mut water_mu_sum = 0.0_f64;
        let mut lava_mu_sum = 0.0_f64;
        let mut interior_count = 0usize;
        for i in 0..n_cells {
            if phi_grid[i] < -0.5 * dx {
                water_ke += (gpu_water_v[i][0] as f64).powi(2);
                lava_ke += (gpu_lava_v[i][0] as f64).powi(2);
                water_mu_sum += gpu_water_v[i][3] as f64;
                lava_mu_sum += gpu_lava_v[i][3] as f64;
                interior_count += 1;
            }
        }
        assert!(interior_count > 10);
        assert!(
            lava_mu_sum > water_mu_sum * 1000.0,
            "Lava dynamic viscosity must far exceed water ({lava_mu_sum} vs {water_mu_sum})"
        );
        assert!(
            lava_ke < water_ke * 0.75,
            "High-viscosity Lava must damp velocity shear significantly more than Water (lava_ke={lava_ke:.4}, water_ke={water_ke:.4})"
        );
    }

    #[test]
    fn live_metal_dual_rest_field_full_cycle_reset_and_parity() {
        let _guard = METAL_HOUDINI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute dual-rest-field advection test");
            }
            return;
        };

        let config = DualRestAdvectConfig {
            dims: [8, 8, 8],
            grid_origin: [0.0, 0.0, 0.0],
            voxel_size: 0.25,
            cycle_period: 1.0, // Field A resets at t = 1.0, Field B resets at t = 0.5 & 1.5
            curl_strength: 0.4,
            curl_frequency: 2.0,
            narrow_band_width_m: 0.5,
        };
        let n_cells = (config.dims[0] * config.dims[1] * config.dims[2]) as usize;
        let dx = config.voxel_size;

        let mut phi_field = vec![0.0_f32; n_cells];
        let mut vel_field = vec![[0.6_f32, 0.1, -0.3, 0.0]; n_cells];
        for z in 0..config.dims[2] {
            for y in 0..config.dims[1] {
                for x in 0..config.dims[0] {
                    let idx = cpu_grid_idx(x, y, z, config.dims);
                    phi_field[idx] = (y as f32 + 0.5) * dx - 1.0;
                    vel_field[idx] = [0.6, 0.1, -0.3, 0.0];
                }
            }
        }

        let pipelines = HoudiniFluidUpgradePipelines::new(device);
        let mut gpu_rest = init_dual_rest_grid(&config);
        let mut cpu_rest = gpu_rest.clone();

        let dt = 0.125_f32; // Exact 8 steps per cycle -> hits t = 0.5 (B reset) and t = 1.0 (A reset)
        let mut saw_b_reset = false;
        let mut saw_a_reset = false;
        let probe_idx = cpu_grid_idx(4, 4, 4, config.dims);
        let probe_world = [4.5 * dx, 4.5 * dx, 4.5 * dx];

        for step in 0..10 {
            let prev_t = step as f32 * dt;
            let curr_t = (step + 1) as f32 * dt;

            let (next_gpu_rest, gpu_curl) = pipelines
                .run_dual_rest_advect(
                    device, queue, &config, &gpu_rest, &vel_field, &phi_field, dt, prev_t, curr_t,
                )
                .expect("Metal dual-rest advection pass must succeed");
            let (next_cpu_rest, cpu_curl) = cpu_dual_rest_advect(
                &config, &cpu_rest, &vel_field, &phi_field, dt, prev_t, curr_t,
            );

            // Verify partition of unity (weight_a + weight_b == 1.0) and exact GPU/CPU parity.
            for i in 0..n_cells {
                let wa = next_gpu_rest[i].rest_a_weight[3];
                let wb = next_gpu_rest[i].rest_b_weight[3];
                assert!(
                    (wa + wb - 1.0).abs() < 1.0e-5,
                    "Partition of unity violated at step {step} cell {i}: wa={wa}, wb={wb}"
                );
                for c in 0..4 {
                    assert!(
                        (next_gpu_rest[i].rest_a_weight[c] - next_cpu_rest[i].rest_a_weight[c])
                            .abs()
                            < 1.0e-4,
                        "rest_a mismatch at step {step} cell {i} ch {c}"
                    );
                    assert!(
                        (next_gpu_rest[i].rest_b_weight[c] - next_cpu_rest[i].rest_b_weight[c])
                            .abs()
                            < 1.0e-4,
                        "rest_b mismatch at step {step} cell {i} ch {c}"
                    );
                    assert!(
                        (gpu_curl[i][c] - cpu_curl[i][c]).abs() < 1.0e-4,
                        "curl_noise mismatch at step {step} cell {i} ch {c}"
                    );
                }
            }

            // Check seamless reset at weight == 0.0:
            let probe = next_gpu_rest[probe_idx];
            if probe.rest_b_weight[3] <= 1.0e-5 {
                // Field B must have reset to world_pos while weight_a == 1.0 (zero discontinuity!).
                assert!((probe.rest_a_weight[3] - 1.0).abs() < 1.0e-5);
                for axis in 0..3 {
                    assert!(
                        (probe.rest_b_weight[axis] - probe_world[axis]).abs() < 1.0e-5,
                        "Field B must reset to world_pos when weight_b == 0"
                    );
                }
                saw_b_reset = true;
            }
            if probe.rest_a_weight[3] <= 1.0e-5 {
                // Field A must have reset to world_pos while weight_b == 1.0 (zero discontinuity!).
                assert!((probe.rest_b_weight[3] - 1.0).abs() < 1.0e-5);
                for axis in 0..3 {
                    assert!(
                        (probe.rest_a_weight[axis] - probe_world[axis]).abs() < 1.0e-5,
                        "Field A must reset to world_pos when weight_a == 0"
                    );
                }
                saw_a_reset = true;
            }

            // Verify analytic curl-noise is divergence-free via central differences at probe point.
            if step == 0 {
                let eps = 1.0e-3_f32;
                let cx_p = cpu_analytic_curl_noise(
                    [probe_world[0] + eps, probe_world[1], probe_world[2]],
                    config.curl_frequency,
                )[0];
                let cx_m = cpu_analytic_curl_noise(
                    [probe_world[0] - eps, probe_world[1], probe_world[2]],
                    config.curl_frequency,
                )[0];
                let cy_p = cpu_analytic_curl_noise(
                    [probe_world[0], probe_world[1] + eps, probe_world[2]],
                    config.curl_frequency,
                )[1];
                let cy_m = cpu_analytic_curl_noise(
                    [probe_world[0], probe_world[1] - eps, probe_world[2]],
                    config.curl_frequency,
                )[1];
                let cz_p = cpu_analytic_curl_noise(
                    [probe_world[0], probe_world[1], probe_world[2] + eps],
                    config.curl_frequency,
                )[2];
                let cz_m = cpu_analytic_curl_noise(
                    [probe_world[0], probe_world[1], probe_world[2] - eps],
                    config.curl_frequency,
                )[2];
                let div_curl = ((cx_p - cx_m) + (cy_p - cy_m) + (cz_p - cz_m)) / (2.0 * eps);
                assert!(
                    div_curl.abs() < 1.0e-3,
                    "Analytic curl-noise must be divergence-free, got div={div_curl}"
                );
            }

            gpu_rest = next_gpu_rest;
            cpu_rest = next_cpu_rest;
        }

        assert!(
            saw_b_reset,
            "Must observe Field B seamless reset at weight_b == 0.0"
        );
        assert!(
            saw_a_reset,
            "Must observe Field A seamless reset at weight_a == 0.0"
        );
    }

    #[test]
    fn houdini_fluid_strict_webgpu_limits_default_validates_and_executes_all_subsystems() {
        let _guard = METAL_HOUDINI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // Static check: every per-subsystem WGSL module strictly declares <= 8 storage buffers
        for (label, src, _) in houdini_fluid_pass_wgsl_modules() {
            let count = src.matches("var<storage,").count();
            assert!(
                count <= HOUDINI_FLUID_MAX_STORAGE_BUFFERS_PER_STAGE as usize && count <= 8,
                "module {label} declares {count} storage buffers (> 8 WebGPU limit)"
            );
        }

        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available");
            }
            return;
        };

        let strict_limits = wgpu::Limits::default();
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("houdini_fluid_strict_webgpu_limits_device"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device must initialize");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipes = HoudiniFluidUpgradePipelines::new(&device);

        // 1. Narrow-band reseed on 4x4x4 grid
        let reseed_cfg = NarrowBandReseedConfig {
            dims: [4, 4, 4],
            voxel_size: 0.25,
            narrow_band_width_cells: 1.5,
            min_particles_per_cell: 1,
            max_particles_per_cell: 3,
            frame_seed: 7,
            ..NarrowBandReseedConfig::default()
        };
        let n_cells = reseed_cfg.cell_count();
        let phi: Vec<f32> = (0..n_cells)
            .map(|i| {
                let y = (i / 4) % 4;
                (y as f32 + 0.5) * 0.25 - 0.5
            })
            .collect();
        let vel = vec![[0.5_f32, 0.0, 0.25, 295.0]; n_cells];
        let mut init_p = vec![GpuHoudiniParticle::inactive(1); 128];
        init_p[0] = GpuHoudiniParticle::new_active([0.2, 0.1, 0.2], [0.5, 0.0, 0.25], 295.0, 11);
        let (stats, out_p, _) = pipes
            .run_reseed_narrow_band(&device, &queue, &reseed_cfg, &phi, &vel, &init_p)
            .expect("strict-limits narrow-band reseed must succeed");
        assert!(stats.active_surface_particles > 0);
        assert!(out_p.iter().all(|p| {
            p.pos_phi.iter().all(|v| v.is_finite()) && p.vel_temp.iter().all(|v| v.is_finite())
        }));

        // 2. Carreau-Yasuda variable viscosity + CSF surface tension
        let visc_cfg =
            ViscosityTensionConfig::from_preset(ViscosityPreset::Honey, [4, 4, 4], 0.25, 1.0 / 60.0);
        let (gpu_vel, gpu_diag) = pipes
            .run_viscosity_tension(&device, &queue, &visc_cfg, &phi, &vel)
            .expect("strict-limits viscosity/tension must succeed");
        let (cpu_vel, cpu_diag) = cpu_viscosity_tension(&visc_cfg, &phi, &vel);
        for i in 0..n_cells {
            assert!(gpu_vel[i].iter().all(|v| v.is_finite()));
            assert!(gpu_diag[i].iter().all(|v| v.is_finite()));
            for c in 0..4 {
                assert!((gpu_vel[i][c] - cpu_vel[i][c]).abs() < 1e-4);
                assert!((gpu_diag[i][c] - cpu_diag[i][c]).abs() < 1e-4);
            }
        }

        // 3. Dual-rest-field UV advection + divergence-free curl noise
        let rest_cfg = DualRestAdvectConfig {
            dims: [4, 4, 4],
            ..DualRestAdvectConfig::default()
        };
        let rest_init = init_dual_rest_grid(&rest_cfg);
        let (gpu_rest, gpu_curl) = pipes
            .run_dual_rest_advect(
                &device,
                &queue,
                &rest_cfg,
                &rest_init,
                &vel,
                &phi,
                0.05,
                0.0,
                0.05,
            )
            .expect("strict-limits dual-rest advect must succeed");
        for i in 0..n_cells {
            assert!(gpu_rest[i].rest_a_weight.iter().all(|v| v.is_finite()));
            assert!(gpu_rest[i].rest_b_weight.iter().all(|v| v.is_finite()));
            assert!(gpu_curl[i].iter().all(|v| v.is_finite()));
            assert!(
                ((gpu_rest[i].rest_a_weight[3] + gpu_rest[i].rest_b_weight[3]) - 1.0).abs() < 1e-5
            );
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "HoudiniFluidUpgradePipelines produced wgpu validation error under strict Limits::default(): {err:?}"
        );
    }
}
