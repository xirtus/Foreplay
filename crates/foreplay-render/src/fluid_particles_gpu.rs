// SPDX-License-Identifier: MPL-2.0
//! GPU Particle-Physics Fluid Solver (`FluidParticlesGpu`, `MPL-2.0`).
//!
//! Hardware `wgpu 30` Apple Silicon Metal / Vulkan / WebGPU compute simulation of up to
//! `8,192+` ballistic water droplets, billowing waterfall mist plumes, coastal surf spray,
//! and player wading splash particles:
//!
//! - **64-Byte GPU-Aligned [`FluidParticle`]**: `pos_age`, `vel_size`, `color_alpha`,
//!   `kind_seed` (`WaterfallMist`, `PlungeSpray`, `SurfFoam`, `WadeSplash`).
//! - **Pure-ALU 3D Divergence-Free Curl-Noise Turbulence (`∇ · (∇ × Ψ) ≡ 0`)**: two-octave
//!   analytic vector-potential curl makes waterfall mist plumes and surf spindrift billow
//!   organically with zero 3D texture lookups.
//! - **Ballistic Gravity + Analytic Exponential Aerodynamic Drag**: `-9.81 m/s²` gravity for
//!   droplets/spray, gentle buoyant updraft for billowing mist, wind advection, and
//!   unconditionally stable exponential drag.
//! - **Plunge-Pool / Sea-Level Bounce & Radial Mist Expansion**: particles impacting
//!   `water_level_y` rebound with configurable restitution, expand radially outward across the
//!   water surface, and billow in radius.
//! - **Deterministic Emitter Respawn**: expired particles recycle deterministically across
//!   configured emitters ([`FluidEmitterKind::WaterfallCrest`],
//!   [`FluidEmitterKind::LedgeImpact`], [`FluidEmitterKind::PlungePoolBoil`],
//!   [`FluidEmitterKind::SurfRoller`], [`FluidEmitterKind::WadeSplash`]) and compact alive
//!   indices into a 16-byte [`GpuFluidIndirectArgs`] buffer ready for instanced billboard draws.
//! - **Zero-Readback GPU Indirect Billboard Draw Pass** ([`FluidParticlesRenderPass`]):
//!   renders all living compacted GPU particles directly via `draw_indirect` (`6` quad
//!   vertices × `alive_count` instances) into `Rgba16Float` HDR + `Depth32Float` with
//!   volumetric forward-scattered `WaterfallMist`, sunlit specular-glint `PlungeSpray` /
//!   `WadeSplash` droplets, and frothy `SurfFoam`.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;

/// Default particle count simulated per dispatch (`8,192`).
pub const DEFAULT_FLUID_PARTICLE_COUNT: u32 = 8_192;

/// Exact byte stride of [`FluidParticle`] (`64` bytes = 1 GPU cache line).
pub const FLUID_PARTICLE_STRIDE_BYTES: usize = 64;

/// Maximum number of configured fluid particle emitters bound in the emitter storage buffer.
pub const MAX_FLUID_EMITTERS: usize = 64;

/// Compute workgroup size along X (`64` threads per workgroup).
pub const FLUID_PARTICLE_WORKGROUP_SIZE: u32 = 64;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating water-surface impact has occurred.
pub const FLUID_PARTICLE_FLAG_IMPACTED_WATER: u32 = 1 << 16;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating the particle is currently alive.
pub const FLUID_PARTICLE_FLAG_ALIVE: u32 = 1 << 17;

/// Bitmask for extracting the 16-bit lifetime (in milliseconds) from `kind_seed[3]`.
const LIFE_MS_MASK: u32 = 0xFFFF;

// ============================================================================
// 1. Enums, 64-Byte GPU Particle, Emitters & Configuration
// ============================================================================

/// Physical fluid particle behavior classification.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FluidParticleKind {
    /// Buoyant billowing waterfall mist cloud particle with strong curl turbulence and growth.
    #[default]
    WaterfallMist = 0,
    /// High-speed ballistic waterfall droplet / plunge spray rebounding off rock & water.
    PlungeSpray = 1,
    /// Wind-whipped breaking wave spindrift and coastal surf foam aerosol.
    SurfFoam = 2,
    /// Crisp ballistic wading/swimming splash droplets around the player.
    WadeSplash = 3,
}

impl FluidParticleKind {
    /// Decode a raw `u32` tag into [`FluidParticleKind`], defaulting unknown tags to `WaterfallMist`.
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::WaterfallMist,
            1 => Self::PlungeSpray,
            2 => Self::SurfFoam,
            3 => Self::WadeSplash,
            _ => Self::WaterfallMist,
        }
    }
}

/// Emitter geometry & emission profile kind for deterministic GPU respawn.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FluidEmitterKind {
    /// Waterfall crest line emitter spilling falling spray and crest mist over a cliff lip.
    #[default]
    WaterfallCrest = 0,
    /// Intermediate cliff rock ledge impact emitter shattering sheets into spray and mist.
    LedgeImpact = 1,
    /// Plunge-pool circular boil emitter churning radial mist plumes & upward spray.
    PlungePoolBoil = 2,
    /// Coastal breaking wave roller line emitter whipping surf spray & foam wisps.
    SurfRoller = 3,
    /// Localized character wading/swimming splash ring emitter.
    WadeSplash = 4,
    /// Steep mountain flood rapids / spillway bore emitter churning directional spray & mist.
    FloodRapids = 5,
}

/// 64-byte GPU-aligned fluid particle record (`bytemuck::Pod`, zero padding).
///
/// Layout matches `FluidParticle` in [`FLUID_PARTICLES_GPU_WGSL`]:
/// - `pos_age`: `xyz` = world position (m), `w` = age (s)
/// - `vel_size`: `xyz` = velocity (m/s), `w` = billboard radius/size (m)
/// - `color_alpha`: `rgb` = linear RGB tint, `a` = opacity in `[0.0, 1.0]`
/// - `kind_seed`: `[kind, emitter_index, rng_seed, flags_and_life_ms]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FluidParticle {
    /// `xyz` = world-space position (m), `w` = elapsed age (s).
    pub pos_age: [f32; 4],
    /// `xyz` = world-space linear velocity (m/s), `w` = radius/size (m).
    pub vel_size: [f32; 4],
    /// `rgb` = linear RGB albedo/tint, `a` = opacity / mist density alpha.
    pub color_alpha: [f32; 4],
    /// `[kind, emitter_index, rng_seed, flags_and_life_ms]`.
    pub kind_seed: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<FluidParticle>() == FLUID_PARTICLE_STRIDE_BYTES);

impl FluidParticle {
    /// Pack 16-bit millisecond lifetime and state flags into `kind_seed[3]`.
    #[inline]
    #[must_use]
    pub const fn pack_flags_life(life_ms: u32, impacted_water: bool, alive: bool) -> u32 {
        let clamped_ms = if life_ms > LIFE_MS_MASK {
            LIFE_MS_MASK
        } else if life_ms == 0 {
            1
        } else {
            life_ms
        };
        let mut word = clamped_ms;
        if impacted_water {
            word |= FLUID_PARTICLE_FLAG_IMPACTED_WATER;
        }
        if alive {
            word |= FLUID_PARTICLE_FLAG_ALIVE;
        }
        word
    }

    /// Construct a live [`FluidParticle`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        position: [f32; 3],
        velocity: [f32; 3],
        size_m: f32,
        color_alpha: [f32; 4],
        kind: FluidParticleKind,
        emitter_index: u32,
        seed: u32,
        lifetime_s: f32,
    ) -> Self {
        let life_ms = (lifetime_s.clamp(0.05, 65.0) * 1000.0).round() as u32;
        Self {
            pos_age: [position[0], position[1], position[2], 0.0],
            vel_size: [velocity[0], velocity[1], velocity[2], size_m.max(0.005)],
            color_alpha,
            kind_seed: [
                kind as u32,
                emitter_index,
                seed,
                Self::pack_flags_life(life_ms, false, true),
            ],
        }
    }

    /// Particle behavior classification.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> FluidParticleKind {
        FluidParticleKind::from_u32(self.kind_seed[0])
    }

    /// Index of the emitter that spawned this particle.
    #[inline]
    #[must_use]
    pub const fn emitter_index(&self) -> u32 {
        self.kind_seed[1]
    }

    /// Deterministic per-particle PRNG seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u32 {
        self.kind_seed[2]
    }

    /// World-space position `[x, y, z]` in meters.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        [self.pos_age[0], self.pos_age[1], self.pos_age[2]]
    }

    /// World-space velocity `[vx, vy, vz]` in `m/s`.
    #[inline]
    #[must_use]
    pub const fn velocity(&self) -> [f32; 3] {
        [self.vel_size[0], self.vel_size[1], self.vel_size[2]]
    }

    /// Elapsed age in seconds.
    #[inline]
    #[must_use]
    pub const fn age(&self) -> f32 {
        self.pos_age[3]
    }

    /// Particle radius/size in meters.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> f32 {
        self.vel_size[3]
    }

    /// Particle opacity alpha in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.color_alpha[3]
    }

    /// Configured maximum lifetime in seconds.
    #[inline]
    #[must_use]
    pub fn max_lifetime_s(&self) -> f32 {
        f32::from((self.kind_seed[3] & LIFE_MS_MASK) as u16) * 0.001
    }

    /// Returns `true` if the particle has collided with and expanded on the water surface.
    #[inline]
    #[must_use]
    pub const fn has_impacted_water(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_IMPACTED_WATER) != 0
    }

    /// Returns `true` if the particle is marked alive on the GPU.
    #[inline]
    #[must_use]
    pub const fn is_alive(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_ALIVE) != 0
    }

    /// Returns `true` if all floating-point position, velocity, size, and color components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.pos_age.iter().all(|v| v.is_finite())
            && self.vel_size.iter().all(|v| v.is_finite())
            && self.color_alpha.iter().all(|v| v.is_finite())
    }
}

/// 80-byte GPU emitter descriptor uploaded to the compute shader (`var<storage, read>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FluidParticleEmitter {
    /// `xyz` = world-space emitter center (m), `w` = radial scatter radius (m).
    pub origin_radius: [f32; 4],
    /// `xyz` = normalized primary emission direction, `w` = base ejection speed (m/s).
    pub dir_speed: [f32; 4],
    /// `xyz` = half-extent vector along cliff lip / surf line (m), `w` = speed spread (m/s).
    pub extent_spread: [f32; 4],
    /// `x` = base particle size (m), `y` = min lifetime (s), `z` = max lifetime (s),
    /// `w` = primary-vs-secondary particle kind blend probability in `[0.0, 1.0]`.
    pub size_life_bias: [f32; 4],
    /// `[emitter_kind, primary_particle_kind, secondary_particle_kind, enabled (0/1)]`.
    pub flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<FluidParticleEmitter>() == 80);

fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1e-8 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

impl FluidParticleEmitter {
    /// Create a waterfall crest emitter spilling falling plunge spray + crest mist over a cliff lip.
    #[must_use]
    pub fn waterfall_crest(
        origin: [f32; 3],
        lip_half_extent: [f32; 3],
        flow_dir: [f32; 3],
        speed_mps: f32,
        scatter_radius_m: f32,
        mist_fraction: f32,
    ) -> Self {
        let dir = normalize_or(flow_dir, [1.0, -0.35, 0.0]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.05)],
            dir_speed: [dir[0], dir[1], dir[2], speed_mps.max(0.1)],
            extent_spread: [
                lip_half_extent[0],
                lip_half_extent[1],
                lip_half_extent[2],
                (speed_mps * 0.35).max(0.4),
            ],
            size_life_bias: [0.14, 1.4, 2.8, 1.0 - mist_fraction.clamp(0.0, 1.0)],
            flags: [
                FluidEmitterKind::WaterfallCrest as u32,
                FluidParticleKind::PlungeSpray as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Create an intermediate cliff rock ledge impact emitter shattering sheets into spray and mist.
    #[must_use]
    pub fn ledge_impact(
        origin: [f32; 3],
        ledge_half_extent: [f32; 3],
        outward_normal: [f32; 3],
        rebound_speed_mps: f32,
        scatter_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(outward_normal, [0.75, 0.55, 0.1]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.05)],
            dir_speed: [dir[0], dir[1], dir[2], rebound_speed_mps.max(0.1)],
            extent_spread: [
                ledge_half_extent[0],
                ledge_half_extent[1],
                ledge_half_extent[2],
                (rebound_speed_mps * 0.45).max(0.5),
            ],
            size_life_bias: [0.22, 1.2, 2.6, 0.55],
            flags: [
                FluidEmitterKind::LedgeImpact as u32,
                FluidParticleKind::WaterfallMist as u32,
                FluidParticleKind::PlungeSpray as u32,
                1,
            ],
        }
    }

    /// Create a plunge-pool boil emitter churning radial mist plumes & upward rebound spray.
    #[must_use]
    pub fn plunge_pool_boil(
        origin: [f32; 3],
        boil_radius_m: f32,
        updraft_speed_mps: f32,
        mist_fraction: f32,
    ) -> Self {
        Self {
            origin_radius: [origin[0], origin[1], origin[2], boil_radius_m.max(0.25)],
            dir_speed: [0.0, 1.0, 0.0, updraft_speed_mps.max(0.2)],
            extent_spread: [0.0, 0.0, 0.0, (updraft_speed_mps * 0.5).max(0.8)],
            size_life_bias: [0.32, 1.6, 3.4, mist_fraction.clamp(0.0, 1.0)],
            flags: [
                FluidEmitterKind::PlungePoolBoil as u32,
                FluidParticleKind::WaterfallMist as u32,
                FluidParticleKind::PlungeSpray as u32,
                1,
            ],
        }
    }

    /// Create a coastal breaking-wave surf roller emitter whipping frothy crest spray & foam wisps.
    #[must_use]
    pub fn surf_roller(
        origin: [f32; 3],
        shore_half_extent: [f32; 3],
        shoreward_curl_dir: [f32; 3],
        spray_speed_mps: f32,
        band_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(shoreward_curl_dir, [-0.6, 0.72, 0.35]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], band_radius_m.max(0.1)],
            dir_speed: [dir[0], dir[1], dir[2], spray_speed_mps.max(0.1)],
            extent_spread: [
                shore_half_extent[0],
                shore_half_extent[1],
                shore_half_extent[2],
                (spray_speed_mps * 0.45).max(0.6),
            ],
            size_life_bias: [0.16, 0.9, 2.1, 0.80],
            flags: [
                FluidEmitterKind::SurfRoller as u32,
                FluidParticleKind::SurfFoam as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Create a localized wading/swimming splash emitter around the player's water contact point.
    #[must_use]
    pub fn wade_splash(
        origin: [f32; 3],
        hero_velocity_xz: [f32; 2],
        splash_speed_mps: f32,
        ring_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(
            [hero_velocity_xz[0] * 0.35, 1.0, hero_velocity_xz[1] * 0.35],
            [0.0, 1.0, 0.0],
        );
        Self {
            origin_radius: [origin[0], origin[1], origin[2], ring_radius_m.max(0.12)],
            dir_speed: [dir[0], dir[1], dir[2], splash_speed_mps.max(0.2)],
            extent_spread: [0.0, 0.0, 0.0, (splash_speed_mps * 0.4).max(0.5)],
            size_life_bias: [0.045, 0.45, 1.15, 0.85],
            flags: [
                FluidEmitterKind::WadeSplash as u32,
                FluidParticleKind::WadeSplash as u32,
                FluidParticleKind::SurfFoam as u32,
                1,
            ],
        }
    }

    /// Create a churning mountain flood-rapids spray & mist emitter along a sloped channel axis.
    #[must_use]
    pub fn flood_rapids(
        origin: [f32; 3],
        channel_half_extent: [f32; 3],
        flow_dir: [f32; 3],
        surge_speed_mps: f32,
        scatter_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(flow_dir, [1.0, -0.15, 0.0]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.15)],
            dir_speed: [dir[0], dir[1], dir[2], surge_speed_mps.max(0.3)],
            extent_spread: [
                channel_half_extent[0],
                channel_half_extent[1],
                channel_half_extent[2],
                (surge_speed_mps * 0.48).max(0.6),
            ],
            size_life_bias: [0.18, 0.85, 2.0, 0.65],
            flags: [
                FluidEmitterKind::FloodRapids as u32,
                FluidParticleKind::PlungeSpray as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Return `true` if this emitter is enabled.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.flags[3] != 0
    }
}

/// Physical simulation parameters for [`FluidParticlesGpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParticlesConfig {
    /// Total number of simulated GPU particles (default `8_192`).
    pub particle_count: u32,
    /// Vertical gravitational acceleration in `m/s²` (default `-9.81`).
    pub gravity: f32,
    /// World-space plunge-pool / sea surface elevation `Y` in meters (default `0.0`).
    pub water_level_y: f32,
    /// Ambient wind velocity `[vx, vy, vz]` in `m/s` carrying mist & surf spindrift.
    pub wind_velocity: [f32; 3],
    /// Spatial wavenumber frequency of the 3D curl-noise field in `rad/m` (default `0.38`).
    pub curl_frequency: f32,
    /// Turbulence acceleration amplitude in `m/s²` (default `4.6`).
    pub curl_amplitude: f32,
    /// Aerodynamic drag coefficient for buoyant `WaterfallMist` in `1/s` (default `2.1`).
    pub mist_drag: f32,
    /// Aerodynamic drag coefficient for heavy droplets (`PlungeSpray`/`WadeSplash`) in `1/s` (default `0.42`).
    pub droplet_drag: f32,
    /// Vertical restitution coefficient on water surface impact in `[0.0, 0.95]` (default `0.32`).
    pub water_restitution: f32,
    /// Radial outward expansion impulse in `m/s` applied when particles impact `water_level_y` (default `3.6`).
    pub impact_radial_expand: f32,
    /// Mist cloud radius growth rate in `m/s` as mist billows & impacts water (default `0.95`).
    pub mist_growth_rate: f32,
    /// Buoyant upward acceleration in `m/s²` lifting fresh plunge-pool mist plumes (default `2.2`).
    pub mist_updraft: f32,
    /// Whether expired particles deterministically respawn at configured emitters (default `true`).
    pub respawn_enabled: bool,
}

impl Default for FluidParticlesConfig {
    fn default() -> Self {
        Self {
            particle_count: DEFAULT_FLUID_PARTICLE_COUNT,
            gravity: -9.81,
            water_level_y: 0.0,
            wind_velocity: [1.6, 0.15, 0.45],
            curl_frequency: 0.38,
            curl_amplitude: 4.6,
            mist_drag: 2.1,
            droplet_drag: 0.42,
            water_restitution: 0.32,
            impact_radial_expand: 3.6,
            mist_growth_rate: 0.95,
            mist_updraft: 2.2,
            respawn_enabled: true,
        }
    }
}

/// Niagara mist/foam lifecycle & bounding parameters aligned with FluidFlux `NS_FluxDust` and
/// `NS_FluxFoam`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParticlesNiagaraParams {
    /// Maximum expanding waterfall mist billboard radius in meters (default `3.8`).
    pub mist_max_radius_m: f32,
}

impl Default for FluidParticlesNiagaraParams {
    fn default() -> Self {
        Self {
            mist_max_radius_m: 3.8,
        }
    }
}

impl FluidParticlesConfig {
    /// Pack config, Niagara mist parameters, and step delta into 80-byte
    /// [`GpuFluidParticlesUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms_with(
        &self,
        emitter_count: u32,
        step_counter: u32,
        dt: f32,
        elapsed_time_s: f32,
        niagara: &FluidParticlesNiagaraParams,
    ) -> GpuFluidParticlesUniforms {
        let count = self.particle_count.max(1);
        let flags = u32::from(self.respawn_enabled);
        GpuFluidParticlesUniforms {
            counts: [count, emitter_count.min(MAX_FLUID_EMITTERS as u32), step_counter, flags],
            sim_params: [
                dt.clamp(1e-5, 0.1),
                elapsed_time_s.max(0.0),
                self.gravity,
                self.water_level_y,
            ],
            wind_curl: [
                self.wind_velocity[0],
                self.wind_velocity[1],
                self.wind_velocity[2],
                self.curl_frequency.max(0.01),
            ],
            physics_params: [
                self.curl_amplitude.max(0.0),
                self.mist_drag.max(0.0),
                self.droplet_drag.max(0.0),
                self.water_restitution.clamp(0.0, 0.95),
            ],
            mist_params: [
                self.impact_radial_expand.max(0.0),
                self.mist_growth_rate.max(0.0),
                self.mist_updraft.max(0.0),
                niagara.mist_max_radius_m.max(0.5),
            ],
        }
    }

    /// Pack config and step delta into 80-byte [`GpuFluidParticlesUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        emitter_count: u32,
        step_counter: u32,
        dt: f32,
        elapsed_time_s: f32,
    ) -> GpuFluidParticlesUniforms {
        self.to_gpu_uniforms_with(
            emitter_count,
            step_counter,
            dt,
            elapsed_time_s,
            &FluidParticlesNiagaraParams::default(),
        )
    }
}

/// 80-byte GPU uniform block bound at `@group(0) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluidParticlesUniforms {
    /// `[particle_count, emitter_count, step_counter, flags_bitmask]`
    pub counts: [u32; 4],
    /// `[dt, elapsed_time_s, gravity, water_level_y]`
    pub sim_params: [f32; 4],
    /// `[wind_x, wind_y, wind_z, curl_frequency]`
    pub wind_curl: [f32; 4],
    /// `[curl_amplitude, mist_drag, droplet_drag, water_restitution]`
    pub physics_params: [f32; 4],
    /// `[impact_radial_expand, mist_growth_rate, mist_updraft, mist_max_radius_m]`
    pub mist_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFluidParticlesUniforms>() == 80);

/// 16-byte GPU `DrawIndirectArgs` ABI buffer populated atomically by `cs_step_fluid_particles`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct GpuFluidIndirectArgs {
    /// Vertices per particle billboard (`6` for two-triangle quad).
    pub vertex_count: u32,
    /// Atomically incremented alive particle count written by compute pass.
    pub instance_count: u32,
    /// First vertex (`0`).
    pub first_vertex: u32,
    /// First instance (`0`).
    pub first_instance: u32,
}

impl GpuFluidIndirectArgs {
    /// Zeroed indirect draw arguments ready to be copied before a compute step.
    #[must_use]
    pub const fn cleared(vertex_count: u32) -> Self {
        Self {
            vertex_count,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        }
    }
}

/// Readback diagnostics summary for verifying GPU fluid particle physics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidParticlesStats {
    /// Total buffer capacity.
    pub total_count: usize,
    /// Active living particle count.
    pub alive_count: usize,
    /// Count of `WaterfallMist` particles.
    pub waterfall_mist_count: usize,
    /// Count of `PlungeSpray` particles.
    pub plunge_spray_count: usize,
    /// Count of `SurfFoam` particles.
    pub surf_foam_count: usize,
    /// Count of `WadeSplash` particles.
    pub wade_splash_count: usize,
    /// Count of particles that have impacted the water surface during their current lifetime.
    pub impacted_water_count: usize,
    /// True iff every particle position, velocity, size, and color is finite.
    pub all_finite: bool,
    /// Mean particle size of `WaterfallMist` particles in meters.
    pub mean_mist_size_m: f32,
    /// Maximum particle size among `WaterfallMist` particles in meters.
    pub max_mist_size_m: f32,
    /// Root-mean-square horizontal radial spread of `WaterfallMist` particles around their XZ centroid (m).
    pub mist_radial_spread_m: f32,
    /// Mean speed across all living particles in `m/s`.
    pub mean_speed_mps: f32,
}

impl FluidParticlesStats {
    /// Compute aggregate statistics across a slice of read-back [`FluidParticle`]s.
    #[must_use]
    pub fn from_particles(particles: &[FluidParticle]) -> Self {
        let mut stats = Self {
            total_count: particles.len(),
            all_finite: true,
            ..Self::default()
        };

        let mut mist_size_sum = 0.0_f64;
        let mut speed_sum = 0.0_f64;
        let mut emitter_mist_sum_xz = [(0.0_f64, 0.0_f64, 0_usize); MAX_FLUID_EMITTERS];

        for p in particles {
            if !p.is_finite() {
                stats.all_finite = false;
            }
            if !p.is_alive() {
                continue;
            }
            stats.alive_count += 1;
            if p.has_impacted_water() {
                stats.impacted_water_count += 1;
            }
            let v = p.velocity();
            let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if spd.is_finite() {
                speed_sum += f64::from(spd);
            }

            match p.kind() {
                FluidParticleKind::WaterfallMist => {
                    stats.waterfall_mist_count += 1;
                    let sz = p.size();
                    mist_size_sum += f64::from(sz);
                    stats.max_mist_size_m = stats.max_mist_size_m.max(sz);
                    let e_slot = (p.emitter_index() as usize).min(MAX_FLUID_EMITTERS - 1);
                    emitter_mist_sum_xz[e_slot].0 += f64::from(p.pos_age[0]);
                    emitter_mist_sum_xz[e_slot].1 += f64::from(p.pos_age[2]);
                    emitter_mist_sum_xz[e_slot].2 += 1;
                }
                FluidParticleKind::PlungeSpray => stats.plunge_spray_count += 1,
                FluidParticleKind::SurfFoam => stats.surf_foam_count += 1,
                FluidParticleKind::WadeSplash => stats.wade_splash_count += 1,
            }
        }

        if stats.alive_count > 0 {
            stats.mean_speed_mps = (speed_sum / stats.alive_count as f64) as f32;
        }
        if stats.waterfall_mist_count > 0 {
            let n = stats.waterfall_mist_count as f64;
            stats.mean_mist_size_m = (mist_size_sum / n) as f32;
            let mut r2_sum = 0.0_f64;
            for p in particles {
                if p.is_alive() && p.kind() == FluidParticleKind::WaterfallMist {
                    let e_slot = (p.emitter_index() as usize).min(MAX_FLUID_EMITTERS - 1);
                    let (sx, sz, count) = emitter_mist_sum_xz[e_slot];
                    if count > 0 {
                        let cx = sx / (count as f64);
                        let cz = sz / (count as f64);
                        let dx = f64::from(p.pos_age[0]) - cx;
                        let dz = f64::from(p.pos_age[2]) - cz;
                        r2_sum += dx * dx + dz * dz;
                    }
                }
            }
            stats.mist_radial_spread_m = (r2_sum / n).sqrt() as f32;
        }
        stats
    }
}

// ============================================================================
// 2. Deterministic CPU Seeder & Preset Builders
// ============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_unit(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Default multi-domain waterfall + coastal surf + wading splash emitter preset.
///
/// Configures 5 complementary emitters matching FluidFlux waterfall & coastal surf dynamics:
/// 1. Waterfall crest spillway (`WaterfallCrest`)
/// 2. Intermediate basalt cliff ledge impact (`LedgeImpact`)
/// 3. Plunge pool boil & radial mist plume (`PlungePoolBoil`)
/// 4. Coastal shoaling surf roller spray (`SurfRoller`)
/// 5. Player wading/swimming splash ring (`WadeSplash`)
#[must_use]
pub fn default_waterfall_and_surf_emitters(water_level_y: f32) -> Vec<FluidParticleEmitter> {
    vec![
        FluidParticleEmitter::waterfall_crest(
            [-12.0, water_level_y + 14.0, -8.0],
            [0.0, 0.0, 3.2],
            [0.42, -0.90, 0.0],
            4.8,
            0.55,
            0.35,
        ),
        FluidParticleEmitter::ledge_impact(
            [-8.4, water_level_y + 6.2, -8.0],
            [0.0, 0.0, 2.8],
            [0.82, 0.45, 0.05],
            5.6,
            0.65,
        ),
        FluidParticleEmitter::plunge_pool_boil(
            [-5.2, water_level_y + 0.12, -8.0],
            2.6,
            3.8,
            0.72,
        ),
        FluidParticleEmitter::surf_roller(
            [18.0, water_level_y + 0.45, 6.0],
            [0.0, 0.0, 12.0],
            [-0.58, 0.76, 0.28],
            4.4,
            0.85,
        ),
        FluidParticleEmitter::wade_splash(
            [6.5, water_level_y + 0.08, 2.0],
            [1.8, -0.6],
            3.4,
            0.42,
        ),
    ]
}

fn spawn_particle_at_emitter_cpu(
    idx: u32,
    emitter_idx: u32,
    emitter: &FluidParticleEmitter,
    water_level_y: f32,
) -> FluidParticle {
    let s0 = hash_u32(idx.wrapping_mul(747_796_405).wrapping_add(2_891_336_453));
    let s1 = hash_u32(s0 ^ 0x9E37_79B9);
    let s2 = hash_u32(s1 ^ 0x85EB_CA6B);
    let s3 = hash_u32(s2 ^ 0xC2B2_AE35);
    let s4 = hash_u32(s3 ^ 0x27D4_EB2F);

    let u0 = hash_unit(s0);
    let u1 = hash_unit(s1);
    let u2 = hash_unit(s2);
    let u3 = hash_unit(s3);
    let u4 = hash_unit(s4);

    let use_primary = u0 <= emitter.size_life_bias[3].clamp(0.0, 1.0);
    let raw_kind = if use_primary {
        emitter.flags[1]
    } else {
        emitter.flags[2]
    };
    let kind = FluidParticleKind::from_u32(raw_kind);

    let angle = u1 * std::f32::consts::TAU;
    let (sin_a, cos_a) = angle.sin_cos();
    let rad = emitter.origin_radius[3] * u2.sqrt();
    let line_t = u3 * 2.0 - 1.0;

    let pos = [
        emitter.origin_radius[0] + emitter.extent_spread[0] * line_t + cos_a * rad,
        (emitter.origin_radius[1] + emitter.extent_spread[1] * line_t + (u4 - 0.5) * 0.25)
            .max(water_level_y + 0.02),
        emitter.origin_radius[2] + emitter.extent_spread[2] * line_t + sin_a * rad,
    ];

    let base_speed = emitter.dir_speed[3] + (u4 - 0.5) * 2.0 * emitter.extent_spread[3];
    let vel = match emitter.flags[0] {
        2 => {
            // PlungePoolBoil: outward radial surge + strong buoyant/splash upward boil
            [
                cos_a * base_speed * 0.65,
                base_speed.abs() * (0.55 + 0.65 * u2),
                sin_a * base_speed * 0.65,
            ]
        }
        4 => {
            // WadeSplash: cone spray around character contact ring
            [
                cos_a * base_speed * 0.52 + emitter.dir_speed[0] * 0.4,
                base_speed.abs() * (0.68 + 0.38 * u3),
                sin_a * base_speed * 0.52 + emitter.dir_speed[2] * 0.4,
            ]
        }
        5 => {
            // FloodRapids: directional channel bore surge with upward spray boil
            [
                emitter.dir_speed[0] * base_speed + cos_a * emitter.extent_spread[3] * 0.45,
                (emitter.dir_speed[1] * base_speed).max(0.35) + u2 * emitter.extent_spread[3] * 0.55,
                emitter.dir_speed[2] * base_speed + sin_a * emitter.extent_spread[3] * 0.45,
            ]
        }
        _ => [
            emitter.dir_speed[0] * base_speed + cos_a * emitter.extent_spread[3] * 0.38,
            emitter.dir_speed[1] * base_speed + (u2 - 0.3) * emitter.extent_spread[3] * 0.35,
            emitter.dir_speed[2] * base_speed + sin_a * emitter.extent_spread[3] * 0.38,
        ],
    };

    let min_life = emitter.size_life_bias[1].max(0.1);
    let max_life = emitter.size_life_bias[2].max(min_life + 0.05);
    let life = min_life + (max_life - min_life) * u3;

    let (base_size, color_alpha) = match kind {
        FluidParticleKind::WaterfallMist => (
            emitter.size_life_bias[0] * (0.8 + 0.5 * u2),
            [0.86, 0.94, 0.98, 0.44],
        ),
        FluidParticleKind::PlungeSpray => (
            (emitter.size_life_bias[0] * 0.38 * (0.7 + 0.6 * u2)).max(0.02),
            [0.92, 0.97, 1.0, 0.86],
        ),
        FluidParticleKind::SurfFoam => (
            emitter.size_life_bias[0] * (0.75 + 0.55 * u2),
            [0.88, 0.96, 0.97, 0.68],
        ),
        FluidParticleKind::WadeSplash => (
            (emitter.size_life_bias[0] * (0.75 + 0.5 * u2)).max(0.015),
            [0.82, 0.94, 0.99, 0.90],
        ),
    };

    FluidParticle::new(pos, vel, base_size, color_alpha, kind, emitter_idx, s4, life)
}

/// Build an initial deterministic particle pool distributed across enabled emitters.
#[must_use]
pub fn build_initial_fluid_particles(
    particle_count: u32,
    emitters: &[FluidParticleEmitter],
    water_level_y: f32,
) -> Vec<FluidParticle> {
    let count = particle_count.max(1);
    let enabled_indices: Vec<u32> = emitters
        .iter()
        .enumerate()
        .filter(|(_, e)| e.is_enabled())
        .map(|(i, _)| i as u32)
        .collect();

    let mut out = Vec::with_capacity(count as usize);
    if enabled_indices.is_empty() {
        let fallback = FluidParticleEmitter::plunge_pool_boil(
            [0.0, water_level_y + 0.1, 0.0],
            2.0,
            3.5,
            0.65,
        );
        for i in 0..count {
            out.push(spawn_particle_at_emitter_cpu(
                i,
                0,
                &fallback,
                water_level_y,
            ));
        }
        return out;
    }

    for i in 0..count {
        let e_idx = enabled_indices[(i as usize) % enabled_indices.len()];
        out.push(spawn_particle_at_emitter_cpu(
            i,
            e_idx,
            &emitters[e_idx as usize],
            water_level_y,
        ));
    }
    out
}

// ============================================================================
// 3. WGSL Compute Shader (`cs_step_fluid_particles`)
// ============================================================================

/// Complete Metal-safe WGSL compute shader for [`FluidParticlesGpu`].
///
/// Entry point: `cs_step_fluid_particles` (`@workgroup_size(64, 1, 1)`).
pub const FLUID_PARTICLES_GPU_WGSL: &str = r#"
struct FluidParticlesUniforms {
    counts: vec4<u32>,         // [particle_count, emitter_count, step_counter, flags]
    sim_params: vec4<f32>,     // [dt, elapsed_time_s, gravity, water_level_y]
    wind_curl: vec4<f32>,      // [wind_x, wind_y, wind_z, curl_frequency]
    physics_params: vec4<f32>, // [curl_amplitude, mist_drag, droplet_drag, water_restitution]
    mist_params: vec4<f32>,    // [impact_radial_expand, mist_growth_rate, mist_updraft, mist_max_radius_m]
};

struct FluidParticle {
    pos_age: vec4<f32>,     // xyz = position (m), w = age (s)
    vel_size: vec4<f32>,    // xyz = velocity (m/s), w = size/radius (m)
    color_alpha: vec4<f32>, // rgb = linear color, a = alpha
    kind_seed: vec4<u32>,   // [kind, emitter_index, rng_seed, flags_and_life_ms]
};

struct FluidEmitter {
    origin_radius: vec4<f32>,
    dir_speed: vec4<f32>,
    extent_spread: vec4<f32>,
    size_life_bias: vec4<f32>,
    flags: vec4<u32>, // [emitter_kind, primary_kind, secondary_kind, enabled]
};

struct FluidIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: FluidParticlesUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> emitters: array<FluidEmitter>;
@group(0) @binding(3) var<storage, read_write> indirect: FluidIndirectArgs;
@group(0) @binding(4) var<storage, read_write> alive_indices: array<u32>;

const KIND_MIST: u32 = 0u;
const KIND_PLUNGE_SPRAY: u32 = 1u;
const KIND_SURF_FOAM: u32 = 2u;
const KIND_WADE_SPLASH: u32 = 3u;

const EMIT_PLUNGE_BOIL: u32 = 2u;
const EMIT_WADE_SPLASH: u32 = 4u;
const EMIT_FLOOD_RAPIDS: u32 = 5u;

const FLAG_IMPACTED_WATER: u32 = 65536u;  // 1 << 16
const FLAG_ALIVE: u32 = 131072u;          // 1 << 17
const LIFE_MS_MASK: u32 = 65535u;         // 0xFFFF
const TAU: f32 = 6.2831853;

fn wang_hash(seed_in: u32) -> u32 {
    var x = seed_in * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rand01(seed: u32) -> f32 {
    return f32(seed & 16777215u) / 16777216.0;
}

// Two-octave pure-ALU divergence-free 3D curl noise: div(curl(Psi)) == 0 identically.
fn curl_noise_octave(pos: vec3<f32>, freq: f32, t: f32) -> vec3<f32> {
    let qx = pos.x * freq + 0.37 * t;
    let qy = pos.y * freq - 0.29 * t;
    let qz = pos.z * freq + 0.43 * t;

    let sx = sin(qx);
    let cx = cos(qx);
    let sy = sin(qy);
    let cy = cos(qy);
    let sz = sin(qz);
    let cz = cos(qz);

    let s_xy = sin(1.7 * qx - 0.8 * qy);
    let s_yz = sin(1.7 * qy - 0.8 * qz);
    let s_zx = sin(1.7 * qz - 0.8 * qx);

    let d_psi_z_dy = -sx * sy + 0.40 * s_xy;
    let d_psi_y_dz = cz * cx - 0.85 * s_zx;

    let d_psi_x_dz = -sy * sz + 0.40 * s_yz;
    let d_psi_z_dx = cx * cy - 0.85 * s_xy;

    let d_psi_y_dx = -sz * sx + 0.40 * s_zx;
    let d_psi_x_dy = cy * cz - 0.85 * s_yz;

    return vec3<f32>(
        d_psi_z_dy - d_psi_y_dz,
        d_psi_x_dz - d_psi_z_dx,
        d_psi_y_dx - d_psi_x_dy
    );
}

fn curl_noise_3d(pos: vec3<f32>, freq: f32, t: f32) -> vec3<f32> {
    let macro_curl = curl_noise_octave(pos, freq, t);
    let micro_curl = curl_noise_octave(pos + vec3<f32>(11.3, 5.7, 19.1), freq * 2.35, t * 1.45);
    return macro_curl + micro_curl * 0.42;
}

fn select_enabled_emitter(start_hint: u32, e_count: u32) -> u32 {
    if (e_count == 0u) {
        return 0u;
    }
    var idx = start_hint % e_count;
    for (var step = 0u; step < 64u; step = step + 1u) {
        if (step >= e_count) {
            break;
        }
        let candidate = (idx + step) % e_count;
        if (emitters[candidate].flags.w != 0u) {
            return candidate;
        }
    }
    return idx;
}

fn respawn_particle(idx: u32, old_seed: u32) -> FluidParticle {
    let e_count = u.counts.y;
    let water_y = u.sim_params.w;

    let s0 = wang_hash(old_seed ^ (idx * 1664525u + u.counts.z * 1013904223u));
    let s1 = wang_hash(s0 ^ 2654435761u);
    let s2 = wang_hash(s1 ^ 2246822519u);
    let s3 = wang_hash(s2 ^ 3266489917u);
    let s4 = wang_hash(s3 ^ 668265263u);

    let e_idx = select_enabled_emitter(s0, e_count);
    let em = emitters[e_idx];

    let u0 = rand01(s0);
    let u1 = rand01(s1);
    let u2 = rand01(s2);
    let u3 = rand01(s3);
    let u4 = rand01(s4);

    let use_primary = u0 <= clamp(em.size_life_bias.w, 0.0, 1.0);
    let kind = select(em.flags.z, em.flags.y, use_primary);

    let angle = u1 * TAU;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let rad = em.origin_radius.w * sqrt(u2);
    let line_t = u3 * 2.0 - 1.0;

    let spawn_pos = vec3<f32>(
        em.origin_radius.x + em.extent_spread.x * line_t + cos_a * rad,
        max(em.origin_radius.y + em.extent_spread.y * line_t + (u4 - 0.5) * 0.25, water_y + 0.02),
        em.origin_radius.z + em.extent_spread.z * line_t + sin_a * rad
    );

    let base_speed = em.dir_speed.w + (u4 - 0.5) * 2.0 * em.extent_spread.w;
    var spawn_vel = vec3<f32>(0.0);
    if (em.flags.x == EMIT_PLUNGE_BOIL) {
        spawn_vel = vec3<f32>(
            cos_a * base_speed * 0.65,
            abs(base_speed) * (0.55 + 0.65 * u2),
            sin_a * base_speed * 0.65
        );
    } else if (em.flags.x == EMIT_WADE_SPLASH) {
        spawn_vel = vec3<f32>(
            cos_a * base_speed * 0.52 + em.dir_speed.x * 0.4,
            abs(base_speed) * (0.68 + 0.38 * u3),
            sin_a * base_speed * 0.52 + em.dir_speed.z * 0.4
        );
    } else if (em.flags.x == EMIT_FLOOD_RAPIDS) {
        spawn_vel = vec3<f32>(
            em.dir_speed.x * base_speed + cos_a * em.extent_spread.w * 0.45,
            max(em.dir_speed.y * base_speed, 0.35) + u2 * em.extent_spread.w * 0.55,
            em.dir_speed.z * base_speed + sin_a * em.extent_spread.w * 0.45
        );
    } else {
        spawn_vel = vec3<f32>(
            em.dir_speed.x * base_speed + cos_a * em.extent_spread.w * 0.38,
            em.dir_speed.y * base_speed + (u2 - 0.3) * em.extent_spread.w * 0.35,
            em.dir_speed.z * base_speed + sin_a * em.extent_spread.w * 0.38
        );
    }

    let min_life = max(em.size_life_bias.y, 0.1);
    let max_life = max(em.size_life_bias.z, min_life + 0.05);
    let life_s = min_life + (max_life - min_life) * u3;
    let life_ms = clamp(u32(round(life_s * 1000.0)), 50u, 65000u);

    var size_m = max(em.size_life_bias.x, 0.015);
    var col = vec4<f32>(0.90, 0.96, 0.99, 0.65);
    if (kind == KIND_MIST) {
        size_m = em.size_life_bias.x * (0.8 + 0.5 * u2);
        col = vec4<f32>(0.86, 0.94, 0.98, 0.04);
    } else if (kind == KIND_PLUNGE_SPRAY) {
        size_m = max(em.size_life_bias.x * 0.38 * (0.7 + 0.6 * u2), 0.02);
        col = vec4<f32>(0.92, 0.97, 1.0, 0.86);
    } else if (kind == KIND_SURF_FOAM) {
        size_m = em.size_life_bias.x * (0.75 + 0.55 * u2);
        col = vec4<f32>(0.88, 0.96, 0.97, 0.06);
    } else {
        size_m = max(em.size_life_bias.x * (0.75 + 0.5 * u2), 0.015);
        col = vec4<f32>(0.82, 0.94, 0.99, 0.90);
    }

    return FluidParticle(
        vec4<f32>(spawn_pos, 0.0),
        vec4<f32>(spawn_vel, size_m),
        col,
        vec4<u32>(kind, e_idx, s4, life_ms | FLAG_ALIVE)
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_fluid_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = u.counts.x;
    if (idx >= total) {
        return;
    }

    var p = particles[idx];
    let dt = u.sim_params.x;
    let elapsed_t = u.sim_params.y;
    let gravity = u.sim_params.z;
    let water_y = u.sim_params.w;

    let wind = u.wind_curl.xyz;
    let curl_freq = u.wind_curl.w;
    let curl_amp = u.physics_params.x;
    let mist_drag = u.physics_params.y;
    let droplet_drag = u.physics_params.z;
    let restitution = u.physics_params.w;

    let impact_radial_expand = u.mist_params.x;
    let mist_growth_rate = u.mist_params.y;
    let mist_updraft = u.mist_params.z;
    let mist_max_radius = max(u.mist_params.w, 0.5);
    let respawn_enabled = (u.counts.w & 1u) != 0u;

    var flags_life = p.kind_seed.w;
    var is_alive = (flags_life & FLAG_ALIVE) != 0u;
    let max_life_s = max(f32(flags_life & LIFE_MS_MASK) * 0.001, 0.05);
    var new_age = p.pos_age.w + dt;

    if (!is_alive || new_age >= max_life_s) {
        if (respawn_enabled && u.counts.y > 0u) {
            p = respawn_particle(idx, p.kind_seed.z);
            particles[idx] = p;
            let slot = atomicAdd(&indirect.instance_count, 1u);
            alive_indices[slot] = idx;
        } else {
            p.kind_seed.w = flags_life & (~FLAG_ALIVE);
            p.color_alpha.w = 0.0;
            particles[idx] = p;
        }
        return;
    }

    let kind = p.kind_seed.x;
    let e_idx = min(p.kind_seed.y, max(u.counts.y, 1u) - 1u);
    var seed = wang_hash(p.kind_seed.z ^ u.counts.z);
    let age_norm = clamp(new_age / max_life_s, 0.0, 1.0);

    var pos = p.pos_age.xyz;
    var vel = p.vel_size.xyz;
    var size_m = p.vel_size.w;

    // 1. Lean divergence-free 3D curl turbulence (2-octave on mist/foam, 1-octave on droplets) + buoyancy.
    var curl_raw = vec3<f32>(0.0);
    if (curl_amp > 1e-5) {
        if (kind == KIND_MIST || kind == KIND_SURF_FOAM) {
            curl_raw = curl_noise_3d(pos, curl_freq, elapsed_t);
        } else {
            curl_raw = curl_noise_octave(pos, curl_freq, elapsed_t);
        }
    }
    var acc = vec3<f32>(0.0, gravity, 0.0);
    var drag_rate = droplet_drag;

    if (kind == KIND_MIST) {
        // Buoyant waterfall mist billows softly upward and curls outward like dense aerosol plumes.
        acc = vec3<f32>(0.0, gravity * 0.10 + mist_updraft * (1.0 - age_norm * 0.65), 0.0)
            + curl_raw * (curl_amp * 1.35);
        drag_rate = mist_drag;
    } else if (kind == KIND_PLUNGE_SPRAY) {
        acc = vec3<f32>(0.0, gravity, 0.0) + curl_raw * (curl_amp * 0.35);
        drag_rate = droplet_drag;
    } else if (kind == KIND_SURF_FOAM) {
        acc = vec3<f32>(0.0, gravity * 0.72, 0.0) + curl_raw * (curl_amp * 0.62);
        drag_rate = mix(droplet_drag, mist_drag, 0.45);
    } else {
        // KIND_WADE_SPLASH
        acc = vec3<f32>(0.0, gravity, 0.0) + curl_raw * (curl_amp * 0.18);
        drag_rate = droplet_drag * 0.85;
    }

    // 2. Analytic exponential aerodynamic drag relative to ambient wind field.
    let wind_coupling = select(0.25, 1.0, kind == KIND_MIST || kind == KIND_SURF_FOAM);
    let target_air = wind * wind_coupling;
    let rel_vel = vel - target_air;
    vel = target_air + rel_vel * exp(-drag_rate * dt) + acc * dt;

    // Clamp extreme velocities so numerical integration stays strictly finite.
    let spd = length(vel);
    if (spd > 45.0) {
        vel = vel * (45.0 / spd);
    }
    pos = pos + vel * dt;

    // 3. Plunge-pool / sea-level water impact bounce & radial mist expansion.
    if (pos.y <= water_y) {
        pos.y = water_y + 0.015;
        flags_life = flags_life | FLAG_IMPACTED_WATER;

        // Compute outward radial direction from the particle's emitter center in XZ.
        var radial_xz = vec2<f32>(1.0, 0.0);
        if (u.counts.y > 0u) {
            let em_origin = emitters[e_idx].origin_radius.xz;
            let away = pos.xz - em_origin;
            let away_len = length(away);
            if (away_len > 0.05) {
                radial_xz = away / away_len;
            } else {
                let ang = rand01(seed) * TAU;
                radial_xz = vec2<f32>(cos(ang), sin(ang));
            }
        } else {
            let ang = rand01(seed) * TAU;
            radial_xz = vec2<f32>(cos(ang), sin(ang));
        }

        let u_jit = rand01(wang_hash(seed));
        if (vel.y < 0.0) {
            if (kind == KIND_MIST) {
                vel.y = max(abs(vel.y) * 0.25, 0.90) + impact_radial_expand * 0.35;
                vel.x = vel.x + radial_xz.x * impact_radial_expand * (0.75 + 0.5 * u_jit);
                vel.z = vel.z + radial_xz.y * impact_radial_expand * (0.75 + 0.5 * u_jit);
                size_m = min(size_m + mist_growth_rate * dt * 3.0, mist_max_radius);
            } else if (kind == KIND_PLUNGE_SPRAY) {
                vel.y = abs(vel.y) * restitution + 1.15 * (0.45 + 0.55 * u_jit);
                vel.x = vel.x * 0.72 + radial_xz.x * impact_radial_expand * 0.72;
                vel.z = vel.z * 0.72 + radial_xz.y * impact_radial_expand * 0.72;
                size_m = min(size_m + 0.06 * dt, 0.45);
            } else if (kind == KIND_SURF_FOAM) {
                // Surf foam wisps skim horizontally across the water plane after surf impact.
                vel.y = abs(vel.y) * restitution * 0.25;
                vel.x = vel.x * 0.85 + radial_xz.x * impact_radial_expand * 0.55;
                vel.z = vel.z * 0.85 + radial_xz.y * impact_radial_expand * 0.55;
            } else {
                vel.y = abs(vel.y) * restitution * 0.65 + 0.35 * u_jit;
                vel.x = vel.x * 0.80 + radial_xz.x * impact_radial_expand * 0.45;
                vel.z = vel.z * 0.80 + radial_xz.y * impact_radial_expand * 0.45;
            }
        }
    }

    // 4. Continuous mist billowing expansion & life-curve alpha shaping.
    var alpha = p.color_alpha.w;
    if (kind == KIND_MIST) {
        size_m = min(size_m + mist_growth_rate * dt, mist_max_radius);
        let fade_in = smoothstep(0.0, 0.12, age_norm);
        let fade_out = 1.0 - smoothstep(0.55, 1.0, age_norm);
        alpha = clamp(fade_in * fade_out * 0.58, 0.0, 1.0);
    } else if (kind == KIND_PLUNGE_SPRAY) {
        size_m = min(size_m + 0.04 * dt, 0.45);
        alpha = clamp((1.0 - smoothstep(0.65, 1.0, age_norm)) * 0.88, 0.0, 1.0);
    } else if (kind == KIND_SURF_FOAM) {
        size_m = min(size_m + 0.25 * dt, 1.2);
        let fade_in = smoothstep(0.0, 0.10, age_norm);
        let fade_out = 1.0 - smoothstep(0.50, 1.0, age_norm);
        alpha = clamp(fade_in * fade_out * 0.72, 0.0, 1.0);
    } else {
        size_m = max(size_m * (1.0 - 0.06 * dt), 0.015);
        alpha = clamp((1.0 - smoothstep(0.62, 1.0, age_norm)) * 0.92, 0.0, 1.0);
    }

    p.pos_age = vec4<f32>(pos, new_age);
    p.vel_size = vec4<f32>(vel, size_m);
    p.color_alpha.w = alpha;
    p.kind_seed.z = seed;
    p.kind_seed.w = flags_life;
    particles[idx] = p;

    let slot = atomicAdd(&indirect.instance_count, 1u);
    alive_indices[slot] = idx;
}
"#;

// ============================================================================
// 4. WGSL Indirect Billboard Render Shader & Pipeline (`FluidParticlesRenderPass`)
// ============================================================================

/// 112-byte GPU uniform block bound at `@group(0) @binding(0)` by [`FluidParticlesRenderPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluidRenderUniforms {
    /// Column-major clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = normalized camera right vector, `w` = simulated elapsed time (s).
    pub camera_right_time: [f32; 4],
    /// `xyz` = normalized camera up vector, `w` = `1.0` when target expects linear color (`Rgba16Float`/sRGB).
    pub camera_up_meta: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = world water level Y (m).
    pub sun_dir_water: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFluidRenderUniforms>() == 112);

#[inline]
fn target_expects_linear(format: wgpu::TextureFormat) -> bool {
    format.is_srgb()
        || matches!(
            format,
            wgpu::TextureFormat::Rgba16Float
                | wgpu::TextureFormat::Rgba32Float
                | wgpu::TextureFormat::Rg11b10Ufloat
        )
}

#[inline]
fn orthogonalize_up(right: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let dot = right[0] * up[0] + right[1] * up[1] + right[2] * up[2];
    let ortho = [
        up[0] - right[0] * dot,
        up[1] - right[1] * dot,
        up[2] - right[2] * dot,
    ];
    normalize_or(ortho, [0.0, 1.0, 0.0])
}

/// Complete Metal-safe WGSL indirect billboard vertex + fragment shader for [`FluidParticlesGpu`].
///
/// Entry points: `vs_fluid_particle` and `fs_fluid_particle`.
pub const FLUID_PARTICLES_RENDER_WGSL: &str = r#"
struct FluidRenderUniforms {
    view_proj: mat4x4<f32>,
    camera_right_time: vec4<f32>, // xyz = unit camera right, w = elapsed_time_s
    camera_up_meta: vec4<f32>,    // xyz = unit camera up, w = linear_target (1.0 = HDR/sRGB, 0.0 = gamma)
    sun_dir_water: vec4<f32>,     // xyz = unit sun dir (toward sun), w = water_level_y
};

struct FluidParticle {
    pos_age: vec4<f32>,     // xyz = world position (m), w = age (s)
    vel_size: vec4<f32>,    // xyz = velocity (m/s), w = radius/size (m)
    color_alpha: vec4<f32>, // rgb = linear color, a = alpha
    kind_seed: vec4<u32>,   // [kind, emitter_index, rng_seed, flags_and_life_ms]
};

@group(0) @binding(0) var<uniform> draw_u: FluidRenderUniforms;
@group(0) @binding(1) var<storage, read> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> alive_indices: array<u32>;

const KIND_MIST: u32 = 0u;
const KIND_PLUNGE_SPRAY: u32 = 1u;
const KIND_SURF_FOAM: u32 = 2u;
const KIND_WADE_SPLASH: u32 = 3u;

const FLAG_ALIVE: u32 = 131072u; // 1 << 17
const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;

struct FluidParticleVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) rot_uv: vec2<f32>,
    @location(2) color_alpha: vec4<f32>,
    @location(3) sun_local: vec3<f32>,
    @location(4) scatter_meta: vec4<f32>, // [cos_forward, sun_elev, speed_norm, age_s]
    @location(5) @interpolate(flat) kind_seed: vec2<u32>,
};

fn wang_hash_render(seed_in: u32) -> u32 {
    var x = seed_in * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rand01_render(seed: u32) -> f32 {
    return f32(wang_hash_render(seed) & 16777215u) / 16777216.0;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-8) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

@vertex
fn vs_fluid_particle(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> FluidParticleVertexOut {
    var quad_offsets = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let quad = quad_offsets[vert_idx % 6u];

    if (inst_idx >= arrayLength(&alive_indices)) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<u32>(0u, 0u),
        );
    }

    let p_idx = alive_indices[inst_idx];
    if (p_idx >= arrayLength(&particles)) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<u32>(0u, 0u),
        );
    }

    let p = particles[p_idx];
    let is_alive = (p.kind_seed.w & FLAG_ALIVE) != 0u;
    let size_m = p.vel_size.w;
    if (!is_alive || p.color_alpha.w <= 0.001 || size_m <= 0.0005) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<u32>(0u, 0u),
        );
    }

    let center = p.pos_age.xyz;
    let age_s = p.pos_age.w;
    let vel = p.vel_size.xyz;
    let kind = p.kind_seed.x;
    let seed = p.kind_seed.z;
    let elapsed_t = draw_u.camera_right_time.w;

    let cam_right = safe_normalize(draw_u.camera_right_time.xyz, vec3<f32>(1.0, 0.0, 0.0));
    let raw_up = safe_normalize(draw_u.camera_up_meta.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let cam_up = safe_normalize(raw_up - cam_right * dot(raw_up, cam_right), vec3<f32>(0.0, 1.0, 0.0));

    // Recover camera-facing axis invariant to caller handedness.
    let cam_cross = safe_normalize(cross(cam_right, cam_up), vec3<f32>(0.0, 0.0, 1.0));
    let test_clip = draw_u.view_proj * vec4<f32>(cam_cross, 0.0);
    let points_away = select(test_clip.z > 0.0, test_clip.w > 0.0, abs(test_clip.w) > 1e-5);
    let to_cam = select(cam_cross, -cam_cross, points_away);

    let sun_dir = safe_normalize(draw_u.sun_dir_water.xyz, vec3<f32>(0.45, 0.80, 0.39));

    var axis_x = cam_right;
    var axis_y = cam_up;
    var half_w = size_m;
    var half_h = size_m;

    let rot_spin = (rand01_render(seed ^ 2654435761u) - 0.5) * 0.45;
    let rot_angle = rand01_render(seed) * TAU + elapsed_t * rot_spin;
    let c_rot = cos(rot_angle);
    let s_rot = sin(rot_angle);
    let rot_uv = vec2<f32>(
        quad.x * c_rot - quad.y * s_rot,
        quad.x * s_rot + quad.y * c_rot,
    );

    if (kind == KIND_MIST) {
        axis_x = cam_right * c_rot + cam_up * s_rot;
        axis_y = -cam_right * s_rot + cam_up * c_rot;
        half_w = size_m * 1.05;
        half_h = size_m * 0.95;
    } else if (kind == KIND_SURF_FOAM) {
        axis_x = cam_right * c_rot + cam_up * s_rot;
        axis_y = -cam_right * s_rot + cam_up * c_rot;
        half_w = size_m * 1.18;
        half_h = size_m * 0.88;
    } else {
        // Ballistic water droplets (PlungeSpray / WadeSplash) stretch smoothly along projected velocity.
        let vx = dot(vel, cam_right);
        let vy = dot(vel, cam_up);
        let vel_2d = vec2<f32>(vx, vy);
        let speed_2d = length(vel_2d);
        if (speed_2d > 0.35) {
            let dir_2d = vel_2d / speed_2d;
            axis_y = safe_normalize(cam_right * dir_2d.x + cam_up * dir_2d.y, cam_up);
            axis_x = safe_normalize(cam_right * dir_2d.y - cam_up * dir_2d.x, cam_right);
            let stretch = 1.0 + clamp(speed_2d * 0.085, 0.0, 1.85);
            half_w = size_m * 0.88;
            half_h = size_m * stretch;
        }
    }

    let world_pos = center + axis_x * (quad.x * half_w) + axis_y * (quad.y * half_h);
    let clip_pos = draw_u.view_proj * vec4<f32>(world_pos, 1.0);
    let center_clip = draw_u.view_proj * vec4<f32>(center, 1.0);
    let near_fade = smoothstep(0.12, 0.80, center_clip.w);

    let sun_local = vec3<f32>(
        dot(sun_dir, axis_x),
        dot(sun_dir, axis_y),
        dot(sun_dir, to_cam),
    );
    // View ray from camera toward particle = -to_cam, so backlit alignment is dot(-to_cam, sun_dir).
    let cos_forward = -sun_local.z;
    let speed_norm = clamp(length(vel) / 14.0, 0.0, 1.0);

    var color_alpha = p.color_alpha;
    color_alpha.w = color_alpha.w * near_fade;

    return FluidParticleVertexOut(
        clip_pos,
        quad,
        rot_uv,
        color_alpha,
        sun_local,
        vec4<f32>(cos_forward, sun_dir.y, speed_norm, age_s),
        vec2<u32>(kind, seed),
    );
}

@fragment
fn fs_fluid_particle(in: FluidParticleVertexOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 >= 1.0) {
        discard;
    }

    let n_z = sqrt(max(1.0 - r2, 0.0));
    let n_local = vec3<f32>(in.local_uv.x, in.local_uv.y, n_z);
    let sun_local = safe_normalize(in.sun_local, vec3<f32>(0.3, 0.7, 0.6));

    let cos_forward = in.scatter_meta.x;
    let sun_elev = in.scatter_meta.y;
    let kind = in.kind_seed.x;
    let seed = in.kind_seed.y;

    let day = clamp(sun_elev * 2.5 + 0.35, 0.12, 1.0);
    let warm_t = clamp(sun_elev * 2.2, 0.0, 1.0);
    let sun_warm = mix(
        vec3<f32>(1.24, 0.85, 0.52),
        vec3<f32>(1.12, 1.04, 0.92),
        warm_t
    ) * day;
    let cool_sky = vec3<f32>(0.40, 0.56, 0.80) * (0.48 + 0.52 * day);

    var premul_rgb = vec3<f32>(0.0);
    var out_alpha = 0.0;

    if (kind == KIND_MIST) {
        // Soft multi-lobe volumetric cloud alpha centered on exp(-r2 * 2.8)
        let base_gauss = exp(-r2 * 2.8);
        let edge_taper = smoothstep(1.0, 0.22, r2);
        let a1 = rand01_render(seed ^ 2654435761u) * TAU;
        let a2 = rand01_render(seed ^ 2246822519u) * TAU;
        let off1 = vec2<f32>(cos(a1), sin(a1)) * 0.26;
        let off2 = vec2<f32>(cos(a2), sin(a2)) * 0.28;
        let d1 = in.rot_uv - off1;
        let d2 = in.rot_uv - off2;
        let lobe1 = exp(-dot(d1, d1) * 4.2);
        let lobe2 = exp(-dot(d2, d2) * 4.6);
        let shape = clamp((0.68 * base_gauss + 0.22 * lobe1 + 0.18 * lobe2) * edge_taper, 0.0, 1.0);

        let wrap_ndl = clamp(dot(n_local, sun_local) * 0.5 + 0.5, 0.0, 1.0);
        let hg = hg_phase(cos_forward, 0.58);
        let rim_transmit = 0.45 + 0.85 * (1.0 - shape * 0.65);
        let lit_rgb = in.color_alpha.rgb * mix(cool_sky, sun_warm * 1.12, pow(wrap_ndl, 0.85))
            + sun_warm * (hg * rim_transmit * 1.15);

        out_alpha = clamp(in.color_alpha.a * shape * 0.68, 0.0, 0.82);
        premul_rgb = lit_rgb * out_alpha;
    } else if (kind == KIND_SURF_FOAM) {
        // Soft bubbly whitewater puff
        let base_foam = exp(-r2 * 3.4) * smoothstep(1.0, 0.14, r2);
        let p0 = rand01_render(seed) * TAU;
        let p1 = rand01_render(seed ^ 2246822519u) * TAU;
        let p2 = rand01_render(seed ^ 3266489917u) * TAU;
        let b0 = sin(in.rot_uv.x * 8.2 + p0) * cos(in.rot_uv.y * 8.2 + p1);
        let b1 = sin((in.rot_uv.x - in.rot_uv.y) * 11.5 + p2);
        let bubble = 0.78 + 0.22 * (0.60 * b0 + 0.40 * b1);
        let shape = clamp(base_foam * bubble, 0.0, 1.0);

        let wrap_ndl = clamp(dot(n_local, sun_local) * 0.5 + 0.5, 0.0, 1.0);
        let under_teal = vec3<f32>(0.50, 0.76, 0.80) * (0.5 + 0.5 * day);
        let shadow_fill = mix(cool_sky, under_teal, 0.45);
        let foam_rgb = in.color_alpha.rgb * mix(shadow_fill, sun_warm * 1.18, pow(wrap_ndl, 0.78));

        out_alpha = clamp(in.color_alpha.a * shape * 0.86, 0.0, 0.92);
        premul_rgb = foam_rgb * out_alpha;
    } else {
        // Crisp bright water-droplet core with sunlit specular glint (PlungeSpray / WadeSplash)
        let is_wade = (kind == KIND_WADE_SPLASH);
        let core_k = select(6.8, 8.2, is_wade);
        let core = exp(-r2 * core_k) * smoothstep(1.0, 0.14, r2);
        let rim = exp(-r2 * 3.0) * (1.0 - r2);
        let shape = clamp(0.78 * core + 0.28 * rim, 0.0, 1.0);

        let fresnel = pow(clamp(1.0 - n_z, 0.0, 1.0), 2.2);
        let half_local = safe_normalize(sun_local + vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
        let ndh = max(dot(n_local, half_local), 0.0);
        let spec_broad = pow(ndh, 36.0);
        let spec_glint = pow(ndh, 120.0);

        let sky_refl = mix(
            vec3<f32>(0.52, 0.72, 0.94),
            vec3<f32>(0.94, 0.99, 1.05),
            0.5 + 0.5 * n_local.y
        );
        let wrap_ndl = clamp(dot(n_local, sun_local) * 0.45 + 0.55, 0.0, 1.0);
        let droplet_tint = mix(in.color_alpha.rgb, sky_refl, 0.28 + 0.42 * fresnel);
        let lit_rgb = droplet_tint * mix(cool_sky * 1.15, sun_warm * 1.15, wrap_ndl);
        let glint_hdr = sun_warm * (spec_broad * 0.95 + spec_glint * 2.2) * (0.45 + 0.55 * core);

        out_alpha = clamp(in.color_alpha.a * shape, 0.0, 0.95);
        premul_rgb = lit_rgb * out_alpha + glint_hdr * (in.color_alpha.a * smoothstep(1.0, 0.15, r2));
    }

    if (out_alpha < 0.002) {
        discard;
    }

    let safe_rgb = max(premul_rgb, vec3<f32>(0.0));
    if (draw_u.camera_up_meta.w > 0.5) {
        return vec4<f32>(safe_rgb, out_alpha);
    }
    let straight = safe_rgb / max(out_alpha, 1e-4);
    let mapped = straight / (vec3<f32>(1.0) + straight);
    let gamma_rgb = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(gamma_rgb * out_alpha, out_alpha);
}
"#;

/// Built-in zero-readback `wgpu 30` GPU indirect billboard render pass for [`FluidParticlesGpu`].
///
/// Binds the simulation's `particle_buffer` and compacted `alive_indices_buffer` directly as
/// read-only vertex storage buffers and issues `render_pass.draw_indirect(indirect_args_buffer, 0)`
/// into an `Rgba16Float` HDR + `Depth32Float` render pass (`depth_write_enabled: false`,
/// `CompareFunction::LessEqual`, `BlendState::PREMULTIPLIED_ALPHA_BLENDING`).
#[derive(Debug)]
pub struct FluidParticlesRenderPass {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    uniform_buf: wgpu::Buffer,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
}

impl FluidParticlesRenderPass {
    /// Compile `FLUID_PARTICLES_RENDER_WGSL` and bind `particle_buffer` + `alive_indices_buffer`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        particle_buffer: &wgpu::Buffer,
        alive_indices_buffer: &wgpu::Buffer,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let initial_uniforms = GpuFluidRenderUniforms::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_render_uniforms"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_particles_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_RENDER_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_particles_render_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_particles_billboard_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fluid_particle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fluid_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_render_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alive_indices_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            color_format,
            depth_format,
            uniform_buf,
            pipeline,
            bind_group,
        }
    }

    /// Target color attachment format this render pipeline was compiled for.
    #[inline]
    #[must_use]
    pub const fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// Target depth attachment format this render pipeline was compiled for.
    #[inline]
    #[must_use]
    pub const fn depth_format(&self) -> wgpu::TextureFormat {
        self.depth_format
    }

    /// Upload camera/sun uniforms and record a zero-readback `draw_indirect` billboard draw.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        queue: &wgpu::Queue,
        indirect_args_buffer: &wgpu::Buffer,
        view_proj: [[f32; 4]; 4],
        camera_right: [f32; 3],
        camera_up: [f32; 3],
        sun_dir: [f32; 3],
        elapsed_time_s: f32,
        water_level_y: f32,
    ) {
        let right = normalize_or(camera_right, [1.0, 0.0, 0.0]);
        let up = orthogonalize_up(right, camera_up);
        let sun = normalize_or(sun_dir, [0.45, 0.80, 0.39]);
        let linear_flag = if target_expects_linear(self.color_format) {
            1.0
        } else {
            0.0
        };

        let uniforms = GpuFluidRenderUniforms {
            view_proj,
            camera_right_time: [right[0], right[1], right[2], elapsed_time_s],
            camera_up_meta: [up[0], up[1], up[2], linear_flag],
            sun_dir_water: [sun[0], sun[1], sun[2], water_level_y],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw_indirect(indirect_args_buffer, 0);
    }
}

// ============================================================================
// 5. Hardware `wgpu 30` Persistent Compute + Indirect Render (`FluidParticlesGpu`)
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

/// Persistent `wgpu 30` GPU particle-physics fluid solver (`8,192+` particles on Apple Silicon Metal).
///
/// Allocates particle, emitter, indirect-draw, and alive-compaction buffers once at startup and
/// executes [`Self::step_gpu`] / [`Self::step_substeps`] / [`Self::encode_step`] with zero
/// steady-state heap allocations.
#[derive(Debug)]
pub struct FluidParticlesGpu {
    config: FluidParticlesConfig,
    niagara_params: FluidParticlesNiagaraParams,
    emitter_count: u32,
    step_counter: u32,
    elapsed_time_s: f32,
    uniform_buf: wgpu::Buffer,
    particle_buf: wgpu::Buffer,
    emitter_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    indirect_clear_buf: wgpu::Buffer,
    alive_indices_buf: wgpu::Buffer,
    compute_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    render_pass: Option<FluidParticlesRenderPass>,
}

impl FluidParticlesGpu {
    /// Allocate GPU buffers and compile `cs_step_fluid_particles` on `device`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        config: FluidParticlesConfig,
        emitters: &[FluidParticleEmitter],
    ) -> Self {
        let count = config.particle_count.max(1);
        let clamped_emitters = &emitters[..emitters.len().min(MAX_FLUID_EMITTERS)];
        let emitter_count = clamped_emitters.len() as u32;

        let mut padded_emitters = vec![FluidParticleEmitter::default(); MAX_FLUID_EMITTERS];
        padded_emitters[..clamped_emitters.len()].copy_from_slice(clamped_emitters);

        let niagara_params = FluidParticlesNiagaraParams::default();
        let initial_particles =
            build_initial_fluid_particles(count, clamped_emitters, config.water_level_y);
        let uniforms =
            config.to_gpu_uniforms_with(emitter_count, 0, 1.0 / 60.0, 0.0, &niagara_params);
        let cleared_indirect = GpuFluidIndirectArgs::cleared(6);
        let zero_indices = vec![0_u32; count as usize];

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_buffer"),
            contents: bytemuck::cast_slice(&initial_particles),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let emitter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_emitters"),
            contents: bytemuck::cast_slice(&padded_emitters),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_indirect_args"),
            contents: bytemuck::bytes_of(&cleared_indirect),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_clear_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_indirect_clear"),
            contents: bytemuck::bytes_of(&cleared_indirect),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        let alive_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_alive_indices"),
            contents: bytemuck::cast_slice(&zero_indices),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_particles_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_GPU_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_particles_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_step_fluid_particles"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_step_fluid_particles"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: alive_indices_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            config: FluidParticlesConfig {
                particle_count: count,
                ..config
            },
            niagara_params,
            emitter_count,
            step_counter: 0,
            elapsed_time_s: 0.0,
            uniform_buf,
            particle_buf,
            emitter_buf,
            indirect_buf,
            indirect_clear_buf,
            alive_indices_buf,
            compute_pipeline,
            bind_group,
            render_pass: None,
        }
    }

    /// Construct a default `8,192`-particle waterfall crest, rock ledge, plunge boil, surf roller,
    /// and wading splash simulation preset.
    #[must_use]
    pub fn new_waterfall_and_surf_preset(device: &wgpu::Device, particle_count: u32) -> Self {
        let config = FluidParticlesConfig {
            particle_count: particle_count.max(1),
            ..FluidParticlesConfig::default()
        };
        let emitters = default_waterfall_and_surf_emitters(config.water_level_y);
        Self::new(device, config, &emitters)
    }

    /// Active solver configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidParticlesConfig {
        &self.config
    }

    /// Mutable access to simulation parameters (applied on next [`Self::step_gpu`] or upload).
    #[inline]
    pub fn config_mut(&mut self) -> &mut FluidParticlesConfig {
        &mut self.config
    }

    /// Niagara mist lifecycle parameters.
    #[inline]
    #[must_use]
    pub const fn niagara_params(&self) -> &FluidParticlesNiagaraParams {
        &self.niagara_params
    }

    /// Builder-style override for Niagara mist parameters.
    #[inline]
    #[must_use]
    pub const fn with_niagara_params(mut self, params: FluidParticlesNiagaraParams) -> Self {
        self.niagara_params = params;
        self
    }

    /// Update Niagara mist parameters in-place.
    #[inline]
    pub fn set_niagara_params(&mut self, params: FluidParticlesNiagaraParams) {
        self.niagara_params = params;
    }

    /// Number of configured emitters currently active (`<= MAX_FLUID_EMITTERS`).
    #[inline]
    #[must_use]
    pub const fn emitter_count(&self) -> u32 {
        self.emitter_count
    }

    /// Total GPU steps executed since initialization.
    #[inline]
    #[must_use]
    pub const fn step_counter(&self) -> u32 {
        self.step_counter
    }

    /// Simulated elapsed time in seconds.
    #[inline]
    #[must_use]
    pub const fn elapsed_time_s(&self) -> f32 {
        self.elapsed_time_s
    }

    /// GPU particle storage buffer (`particle_count * 64` bytes).
    #[inline]
    #[must_use]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buf
    }

    /// GPU indirect draw arguments buffer (`16` bytes).
    #[inline]
    #[must_use]
    pub fn indirect_args_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buf
    }

    /// GPU compacted alive particle index buffer (`particle_count * 4` bytes).
    #[inline]
    #[must_use]
    pub fn alive_indices_buffer(&self) -> &wgpu::Buffer {
        &self.alive_indices_buf
    }

    /// Initialize (or rebuild on format change) the built-in zero-readback indirect billboard
    /// render pipeline targeting `(color_format, depth_format)`.
    pub fn init_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) {
        let already_matches = self
            .render_pass
            .as_ref()
            .is_some_and(|rp| rp.color_format == color_format && rp.depth_format == depth_format);
        if already_matches {
            return;
        }
        self.render_pass = Some(FluidParticlesRenderPass::new(
            device,
            &self.particle_buf,
            &self.alive_indices_buf,
            color_format,
            depth_format,
        ));
    }

    /// Builder-style initialization of the built-in indirect billboard render pipeline.
    #[must_use]
    pub fn with_render_pipeline(
        mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        self.init_render_pipeline(device, color_format, depth_format);
        self
    }

    /// Returns `true` when the built-in indirect billboard render pipeline is initialized.
    #[inline]
    #[must_use]
    pub const fn has_render_pipeline(&self) -> bool {
        self.render_pass.is_some()
    }

    /// Access the compiled [`FluidParticlesRenderPass`], if initialized via [`Self::init_render_pipeline`].
    #[inline]
    #[must_use]
    pub const fn render_pass(&self) -> Option<&FluidParticlesRenderPass> {
        self.render_pass.as_ref()
    }

    /// Encode a 100% GPU-driven `draw_indirect` billboard render pass (`6` verts × `alive_count`
    /// instances, zero CPU readback) into `render_pass`.
    ///
    /// [`Self::init_render_pipeline`] must have been called for `(color_format, depth_format)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        queue: &wgpu::Queue,
        view_proj: [[f32; 4]; 4],
        camera_right: [f32; 3],
        camera_up: [f32; 3],
        sun_dir: [f32; 3],
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) {
        let Some(rp) = &self.render_pass else {
            return;
        };
        if rp.color_format != color_format || rp.depth_format != depth_format {
            return;
        }
        rp.encode_draw(
            render_pass,
            queue,
            &self.indirect_buf,
            view_proj,
            camera_right,
            camera_up,
            sun_dir,
            self.elapsed_time_s,
            self.config.water_level_y,
        );
    }

    /// Update configured emitters in-place on the GPU with zero buffer reallocations.
    pub fn update_emitters(&mut self, queue: &wgpu::Queue, emitters: &[FluidParticleEmitter]) {
        let clamped = &emitters[..emitters.len().min(MAX_FLUID_EMITTERS)];
        self.emitter_count = clamped.len() as u32;
        if !clamped.is_empty() {
            queue.write_buffer(&self.emitter_buf, 0, bytemuck::cast_slice(clamped));
        }
    }

    /// Upload an explicit particle array to the GPU particle buffer.
    pub fn upload_particles(&self, queue: &wgpu::Queue, particles: &[FluidParticle]) {
        assert_eq!(
            particles.len(),
            self.config.particle_count as usize,
            "particles length ({}) must equal particle_count ({})",
            particles.len(),
            self.config.particle_count
        );
        queue.write_buffer(&self.particle_buf, 0, bytemuck::cast_slice(particles));
    }

    /// Encode one `cs_step_fluid_particles` dispatch (and indirect counter reset) into `encoder`.
    ///
    /// Callers should write uniforms beforehand via [`Self::upload_uniforms`].
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.indirect_clear_buf, 0, &self.indirect_buf, 0, 16);
        let wg_x = self
            .config
            .particle_count
            .div_ceil(FLUID_PARTICLE_WORKGROUP_SIZE);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_particles_step_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg_x, 1, 1);
        }
        self.step_counter = self.step_counter.wrapping_add(1);
    }

    /// Upload current configuration uniforms for timestep `dt`.
    pub fn upload_uniforms(&mut self, queue: &wgpu::Queue, dt: f32) {
        let dt_clamped = dt.clamp(1e-5, 0.1);
        self.elapsed_time_s += dt_clamped;
        let uniforms = self.config.to_gpu_uniforms_with(
            self.emitter_count,
            self.step_counter,
            dt_clamped,
            self.elapsed_time_s,
            &self.niagara_params,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Execute one GPU compute simulation step of duration `dt` seconds.
    pub fn step_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        self.upload_uniforms(queue, dt);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_step_encoder"),
        });
        self.encode_step(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }

    /// Execute `substeps` consecutive compute steps of `sub_dt` seconds in a single GPU submission.
    pub fn step_substeps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sub_dt: f32,
        substeps: u32,
    ) {
        if substeps == 0 || sub_dt <= 0.0 || !sub_dt.is_finite() {
            return;
        }
        let dt_clamped = sub_dt.clamp(1e-5, 0.1);
        self.elapsed_time_s += dt_clamped * (substeps as f32);
        let uniforms = self.config.to_gpu_uniforms_with(
            self.emitter_count,
            self.step_counter,
            dt_clamped,
            self.elapsed_time_s,
            &self.niagara_params,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_substeps_encoder"),
        });
        for _ in 0..substeps {
            self.encode_step(&mut encoder);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Read back all [`FluidParticle`] records from GPU memory to CPU.
    pub fn readback_particles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<FluidParticle>, RenderHardwareError> {
        let byte_len = self.particle_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.particle_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back the GPU [`GpuFluidIndirectArgs`] counter populated by the last compute pass.
    pub fn readback_indirect_args(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuFluidIndirectArgs, RenderHardwareError> {
        let byte_len = self.indirect_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_indirect_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_indirect_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.indirect_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(*bytemuck::from_bytes(&raw[..std::mem::size_of::<GpuFluidIndirectArgs>()]))
    }

    /// Read back particles and compute aggregate [`FluidParticlesStats`].
    pub fn readback_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FluidParticlesStats, RenderHardwareError> {
        let particles = self.readback_particles(device, queue)?;
        Ok(FluidParticlesStats::from_particles(&particles))
    }
}

// ============================================================================
// 6. Live Metal `wgpu 30` Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::WgpuRenderDevice;

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127_u32 - 15 + 1;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (e << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | (0xFF << 23) | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    fn readback_rgba16f_pixels(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 4]> {
        let bytes_per_pixel = 8_u32;
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let byte_len = (padded_row as usize) * (height as usize);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_hdr_readback"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_hdr_copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len).expect("HDR texture readback");
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
        for y in 0..(height as usize) {
            let row = y * (padded_row as usize);
            for x in 0..(width as usize) {
                let off = row + x * 8;
                let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                let a = f16_to_f32(u16::from_le_bytes([raw[off + 6], raw[off + 7]]));
                pixels.push([r, g, b, a]);
            }
        }
        pixels
    }

    #[test]
    fn fluid_particle_struct_is_64_bytes_and_aligned() {
        assert_eq!(std::mem::size_of::<FluidParticle>(), 64);
        assert_eq!(std::mem::size_of::<FluidParticleEmitter>(), 80);
        assert_eq!(std::mem::size_of::<GpuFluidParticlesUniforms>(), 80);
        assert_eq!(std::mem::size_of::<GpuFluidIndirectArgs>(), 16);
        assert_eq!(std::mem::size_of::<GpuFluidRenderUniforms>(), 112);

        let p = FluidParticle::new(
            [1.0, 2.0, 3.0],
            [0.5, -2.0, 0.25],
            0.18,
            [0.9, 0.96, 1.0, 0.55],
            FluidParticleKind::WaterfallMist,
            2,
            12345,
            2.5,
        );
        assert_eq!(p.kind(), FluidParticleKind::WaterfallMist);
        assert_eq!(p.emitter_index(), 2);
        assert_eq!(p.seed(), 12345);
        assert!(p.is_alive());
        assert!(!p.has_impacted_water());
        assert!((p.max_lifetime_s() - 2.5).abs() < 0.002);
        assert!(p.is_finite());
    }

    #[test]
    fn fluid_particles_wgsl_validates_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for FluidParticles WGSL validation");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_particles_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_GPU_WGSL.into()),
        });
        let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_step_fluid_particles"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_step_fluid_particles"),
            compilation_options: Default::default(),
            cache: None,
        });
        let solver = FluidParticlesGpu::new_waterfall_and_surf_preset(device, 64)
            .with_render_pipeline(
                device,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Depth32Float,
            );
        assert!(solver.has_render_pipeline());
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "FLUID_PARTICLES_GPU_WGSL / FLUID_PARTICLES_RENDER_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_fluid_particles_8192_step_and_boil() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute 8,192 fluid particles Metal compute test");
            }
            return;
        };

        let mut solver =
            FluidParticlesGpu::new_waterfall_and_surf_preset(device, DEFAULT_FLUID_PARTICLE_COUNT);
        let initial_stats = solver
            .readback_stats(device, queue)
            .expect("initial particle readback must succeed");
        assert_eq!(initial_stats.total_count, 8_192);
        assert_eq!(initial_stats.alive_count, 8_192);
        assert!(initial_stats.all_finite);
        assert!(initial_stats.waterfall_mist_count > 500);
        assert!(initial_stats.plunge_spray_count > 500);
        assert!(initial_stats.surf_foam_count > 500);
        assert!(initial_stats.wade_splash_count > 500);

        // Warm up Metal pipeline once before measuring per-step timing.
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal warmup poll must succeed");

        // Measure 60 steps (1.0 s of simulation) encoded in GPU frames on Metal.
        let steps = 60_u32;
        let dt = 1.0 / 60.0;
        let t_start = Instant::now();
        solver.step_substeps(device, queue, dt, steps);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal 60-step poll must succeed");
        let batched_ms_per_step = (t_start.elapsed().as_secs_f64() * 1000.0) / f64::from(steps);

        // Also benchmark individual per-frame step submissions.
        let frame_steps = 20_u32;
        let t_frame = Instant::now();
        for _ in 0..frame_steps {
            solver.step_gpu(device, queue, dt);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal per-frame poll must succeed");
        let per_frame_ms = (t_frame.elapsed().as_secs_f64() * 1000.0) / f64::from(frame_steps);

        let after_stats = solver
            .readback_stats(device, queue)
            .expect("post-step particle readback must succeed");
        let indirect = solver
            .readback_indirect_args(device, queue)
            .expect("indirect args readback must succeed");

        println!(
            "FluidParticlesGpu 8192 Metal compute: batched={batched_ms_per_step:.4} ms/step, per_frame={per_frame_ms:.4} ms/frame | mist_size: {:.3} -> {:.3} m (max {:.3} m) | mist_spread: {:.3} -> {:.3} m | impacted_water={}",
            initial_stats.mean_mist_size_m,
            after_stats.mean_mist_size_m,
            after_stats.max_mist_size_m,
            initial_stats.mist_radial_spread_m,
            after_stats.mist_radial_spread_m,
            after_stats.impacted_water_count
        );

        assert!(
            after_stats.all_finite,
            "all 8,192 particles must remain strictly finite after stepping"
        );
        assert_eq!(after_stats.alive_count, 8_192);
        assert_eq!(indirect.instance_count, 8_192);
        assert_eq!(indirect.vertex_count, 6);
        assert!(
            batched_ms_per_step < 1.0 && per_frame_ms < 1.0,
            "8,192-particle Metal GPU step must stay under 1.0 ms (batched={batched_ms_per_step:.4} ms, per_frame={per_frame_ms:.4} ms)"
        );
        assert!(
            after_stats.mean_mist_size_m > initial_stats.mean_mist_size_m + 0.15,
            "mist particle sizes must expand positively during billowing/boil: before={}, after={}",
            initial_stats.mean_mist_size_m,
            after_stats.mean_mist_size_m
        );
        assert!(
            after_stats.mist_radial_spread_m > initial_stats.mist_radial_spread_m + 0.25,
            "mist plume radial spread must expand positively: before={}, after={}",
            initial_stats.mist_radial_spread_m,
            after_stats.mist_radial_spread_m
        );
        assert!(
            after_stats.impacted_water_count > 100,
            "ballistic plunge/spray/surf droplets must impact water surface and trigger radial bounce/mist expansion, got {}",
            after_stats.impacted_water_count
        );
    }

    #[test]
    fn live_metal_fluid_particles_deterministic_respawn_and_bounce() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute deterministic respawn test");
            }
            return;
        };

        let config = FluidParticlesConfig {
            particle_count: 512,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let emitters = [FluidParticleEmitter::waterfall_crest(
            [0.0, 6.0, 0.0],
            [0.0, 0.0, 1.5],
            [0.5, -0.86, 0.0],
            4.0,
            0.25,
            0.40,
        )];

        let mut solver_a = FluidParticlesGpu::new(device, config, &emitters);
        let mut solver_b = FluidParticlesGpu::new(device, config, &emitters);

        // Run past maximum particle lifetime (2.8 s) to trigger multiple full deterministic respawn cycles.
        for _ in 0..180 {
            solver_a.step_gpu(device, queue, 1.0 / 60.0);
            solver_b.step_gpu(device, queue, 1.0 / 60.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");

        let particles_a = solver_a
            .readback_particles(device, queue)
            .expect("solver_a readback must succeed");
        let particles_b = solver_b
            .readback_particles(device, queue)
            .expect("solver_b readback must succeed");

        assert_eq!(
            particles_a, particles_b,
            "identical GPU inputs and emitters must produce bit-identical deterministic respawns"
        );
        assert!(
            particles_a.iter().all(|p| p.is_finite() && p.is_alive() && p.pos_age[1] >= 0.0),
            "respawned particles must stay alive, finite, and clamped at/above plunge-pool water level"
        );
    }

    #[test]
    fn live_metal_fluid_particles_indirect_billboard_draw_renders_to_hdr() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute indirect billboard HDR render test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let mut solver =
            FluidParticlesGpu::new_waterfall_and_surf_preset(device, DEFAULT_FLUID_PARTICLE_COUNT);
        solver.init_render_pipeline(device, color_format, depth_format);
        assert!(solver.has_render_pipeline());

        // Advance 20 frames so mist expands, droplets fall/bounce, and all 4 particle kinds are live.
        solver.step_substeps(device, queue, 1.0 / 60.0, 20);

        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_hdr_target"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_depth_target"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let mut cam = crate::PerspectiveCamera3D::new(
            bevy_math::Vec3::new(9.0, 7.5, 19.0),
            60.0,
            1.0,
        );
        cam.look_at(bevy_math::Vec3::new(-7.0, 4.0, -7.0), bevy_math::Vec3::Y);
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let cam_right = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cam_up = (cam.rotation * bevy_math::Vec3::Y).to_array();
        // Low sun behind the waterfall triggers backlit mist forward-scattering + droplet specular glints.
        let sun_dir = [-0.45, 0.32, -0.83];

        // Single-encoder compute step -> zero-readback draw_indirect into Rgba16Float + Depth32Float.
        solver.upload_uniforms(queue, 1.0 / 60.0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_compute_plus_indirect_hdr_encoder"),
        });
        solver.encode_step(&mut encoder);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_particles_hdr_indirect_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            solver.encode_draw(
                &mut rpass,
                queue,
                view_proj,
                cam_right,
                cam_up,
                sun_dir,
                color_format,
                depth_format,
            );
        }
        queue.submit(Some(encoder.finish()));

        let pixels = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
        let mut lit_pixels = 0_usize;
        let mut max_channel = 0.0_f32;
        let mut total_energy = 0.0_f64;
        for px in &pixels {
            assert!(
                px.iter().all(|c| c.is_finite()),
                "Rgba16Float HDR particle pixel must remain finite: {px:?}"
            );
            let lum = px[0].max(px[1]).max(px[2]);
            if lum > 0.01 {
                lit_pixels += 1;
            }
            max_channel = max_channel.max(lum);
            total_energy += f64::from(px[0] + px[1] + px[2]);
        }

        // Verify Depth32Float LessEqual occlusion: clearing depth to 0.0 represents an opaque cliff
        // rock right at the near plane, so all particles behind it must be cleanly depth-rejected.
        let mut occ_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_depth_occlusion_encoder"),
        });
        {
            let mut rpass = occ_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_particles_depth_occluded_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            solver.encode_draw(
                &mut rpass,
                queue,
                view_proj,
                cam_right,
                cam_up,
                sun_dir,
                color_format,
                depth_format,
            );
        }
        queue.submit(Some(occ_encoder.finish()));

        let occluded_pixels = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
        let occluded_lit = occluded_pixels
            .iter()
            .filter(|px| px[0].max(px[1]).max(px[2]) > 1e-4)
            .count();

        let validation_err = pollster::block_on(scope.pop());
        println!(
            "FluidParticlesGpu 8192 Metal indirect HDR billboard draw ({width}x{height} Rgba16Float): lit_pixels={lit_pixels}/{}, max_hdr_channel={max_channel:.3}, total_energy={total_energy:.2}, occluded_lit={occluded_lit}",
            pixels.len()
        );

        assert!(
            validation_err.is_none(),
            "Metal indirect billboard draw must emit zero validation errors: {validation_err:?}"
        );
        assert!(
            lit_pixels > 250,
            "8,192 live GPU particles must illuminate >250 HDR pixels via draw_indirect, got {lit_pixels}"
        );
        assert!(
            max_channel > 0.25,
            "HDR particle radiance must show substantial sunlit scattering/glint (>0.25), got {max_channel:.4}"
        );
        assert_eq!(
            occluded_lit, 0,
            "Depth32Float LessEqual test must reject all particles behind opaque cliff depth=0.0, got {occluded_lit} lit pixels"
        );
    }
}
