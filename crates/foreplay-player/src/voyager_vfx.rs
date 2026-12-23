// SPDX-License-Identifier: GPL-3.0-only
//! Voyager FPS GPU-instanced elemental VFX simulation and `wgpu 30` HDR renderer.
//!
//! Provides:
//! - [`VoyagerVfxSim`]: deterministic particle, ribbon, 3D curl-noise turbulence,
//!   thermal buoyancy, raycast surface slide/deflection, [`GroundFirePatch`] emitters,
//!   and flickering [`VfxLightPulse`] dynamic lights.
//! - [`VoyagerVfxGpu`]: `wgpu 30` instanced billboard + camera-facing ribbon renderer
//!   targeting `Rgba16Float` HDR + `Depth32Float` (`depth_write_enabled: false`,
//!   `CompareFunction::LessEqual`) with dual alpha-blended and additive-HDR pipelines
//!   and SubUV flipbook frame interpolation across Voyager's extracted PNG atlases.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

/// Maximum concurrent active particles and ribbon segments in [`VoyagerVfxSim`].
pub const MAX_VFX_PARTICLES: usize = 2048;

/// Maximum lingering surface fire patches tracked by [`VoyagerVfxSim`].
pub const MAX_GROUND_FIRE_PATCHES: usize = 24;

/// Maximum flickering dynamic point lights emitted by [`VoyagerVfxSim::dynamic_lights`].
pub const MAX_DYNAMIC_VFX_LIGHTS: usize = 24;

/// Texture slot indices inside [`VoyagerVfxGpu`].
pub const VFX_TEX_FIRE: u32 = 0;
pub const VFX_TEX_SMOKE: u32 = 1;
pub const VFX_TEX_EXPLOSION: u32 = 2;
pub const VFX_TEX_SPARK: u32 = 3;
pub const VFX_TEX_ELECTRIC: u32 = 4;

/// Instance bitflags packed into the low 16 bits of [`GpuVfxInstance::meta`]`[3]`.
pub const VFX_FLAG_ADDITIVE: u32 = 1 << 0;
pub const VFX_FLAG_STRETCHED: u32 = 1 << 1;
pub const VFX_FLAG_RIBBON: u32 = 1 << 2;
pub const VFX_FLAG_TRAIL: u32 = 1 << 3;
pub const VFX_FLAG_THERMAL_MASK: u32 = 1 << 4;
pub const VFX_FLAG_EXPLOSION_PACKED: u32 = 1 << 5;
pub const VFX_FLAG_FLARE_BLACK_BG: u32 = 1 << 6;
pub const VFX_FLAG_PLASMA: u32 = 1 << 7;
pub const VFX_FLAG_SHOCKWAVE: u32 = 1 << 8;

const VFX_TEXTURE_REL_PATHS: [&str; 5] = [
    "textures/7258_T_Fire_subUV_6X6_M.png",
    "textures/7548_T_SmokeBall_01_8_8.png",
    "textures/3493_T_Explosion_Areal_E64.png",
    "textures/3487_T_ExplosionFlare.png",
    "textures/7400_T_EFX_Beam_Electricity_02.png",
];

const FLAMETHROWER_CONE_HALF_ANGLE_RAD: f32 = 7.0 * (PI / 180.0);
const FLAMETHROWER_SPEED_MPS: f32 = 23.0;
const GRAVITY_MPS2: f32 = 11.5;
const PATCH_MERGE_RADIUS_M: f32 = 0.75;
const PATCH_DEFAULT_LIFETIME_S: f32 = 3.6;
const PATCH_MAX_LIFETIME_S: f32 = 4.6;
const PATCH_EMIT_INTERVAL_S: f32 = 0.08;
const MAX_SUBSTEP_DT_S: f32 = 0.025;

/// Visual archetype and atlas binding for a Voyager particle or ribbon segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VfxKind {
    /// `6×6` SubUV fire mask (`textures/7258_T_Fire_subUV_6X6_M.png`) shaded with an
    /// additive HDR white-yellow -> orange -> red -> soot thermal ramp.
    FlamePlume,
    /// `8×8` SubUV billowing smoke (`textures/7548_T_SmokeBall_01_8_8.png`), alpha-blended.
    SmokePlume,
    /// `8×8` SubUV pyro/plasma detonation (`textures/3493_T_Explosion_Areal_E64.png`), additive HDR.
    PyroExplosion,
    /// `1×1` radial flare (`textures/3487_T_ExplosionFlare.png`), shaded procedurally as a
    /// razor-clean `RendStar` 4-rayed star + exponential core, additive HDR `> 1.0`,
    /// velocity-stretched when moving or used as a glowing trail ribbon.
    SparkEmber,
    /// `1×1` crackling beam (`textures/7400_T_EFX_Beam_Electricity_02.png`), additive HDR cyan-blue.
    ElectricArc,
    /// Procedural expanding HDR shockwave ring billboard (`line_aa` + `radial_mask`), additive HDR.
    ShockwaveRing,
}

impl VfxKind {
    /// GPU texture slot index `[0..5)` for this kind.
    #[must_use]
    pub const fn texture_index(self) -> u32 {
        match self {
            Self::FlamePlume => VFX_TEX_FIRE,
            Self::SmokePlume => VFX_TEX_SMOKE,
            Self::PyroExplosion => VFX_TEX_EXPLOSION,
            Self::SparkEmber | Self::ShockwaveRing => VFX_TEX_SPARK,
            Self::ElectricArc => VFX_TEX_ELECTRIC,
        }
    }

    /// `(cols, rows)` SubUV flipbook grid dimensions.
    #[must_use]
    pub const fn subuv_grid(self) -> (u32, u32) {
        match self {
            Self::FlamePlume => (6, 6),
            Self::SmokePlume | Self::PyroExplosion => (8, 8),
            Self::SparkEmber | Self::ElectricArc | Self::ShockwaveRing => (1, 1),
        }
    }

    /// Returns `true` if this kind renders through the back-to-front alpha-blended pipeline.
    #[must_use]
    pub const fn is_alpha_blended(self) -> bool {
        matches!(self, Self::SmokePlume)
    }

    /// Archive-relative PNG path under `scene/`.
    #[must_use]
    pub const fn asset_rel_path(self) -> &'static str {
        VFX_TEXTURE_REL_PATHS[self.texture_index() as usize]
    }
}

/// Flickering HDR point-light pulse emitted by flames, explosions, and electric arcs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VfxLightPulse {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
}

/// Lingering elemental fire patch spawned where flamethrower plumes strike world geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundFirePatch {
    pub pos: Vec3,
    pub normal: Vec3,
    pub remaining_s: f32,
    pub radius_m: f32,
}

/// Simulated CPU-side billboard particle or world-space ribbon segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VfxParticle {
    pub kind: VfxKind,
    pub pos: Vec3,
    pub vel: Vec3,
    pub end_pos: Vec3,
    pub size: f32,
    pub growth_rate: f32,
    pub age_s: f32,
    pub max_age_s: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    pub roll_rad: f32,
    pub spin_rad_s: f32,
    pub is_ribbon: bool,
    pub is_trail: bool,
    pub can_spawn_patch: bool,
    pub is_plasma: bool,
}

impl VfxParticle {
    /// Normalized lifetime in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn age_norm(&self) -> f32 {
        if !self.max_age_s.is_finite() || self.max_age_s <= 1e-5 {
            1.0
        } else {
            (self.age_s / self.max_age_s).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TransientLight {
    pos: Vec3,
    color: [f32; 3],
    base_intensity: f32,
    radius: f32,
    remaining_s: f32,
    duration_s: f32,
    phase: f32,
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 * (1.0 / ((1u32 << 24) as f32))
    }
}

/// CPU-side elemental particle, ribbon, and surface-combustion simulator for Voyager FPS.
#[derive(Debug, Clone)]
pub struct VoyagerVfxSim {
    particles: Vec<VfxParticle>,
    patches: Vec<GroundFirePatch>,
    patch_emit_accum: Vec<f32>,
    patch_emit_cycles: Vec<u32>,
    lights: Vec<TransientLight>,
    sim_time_s: f32,
    flame_emit_accum: f32,
    spark_emit_accum: f32,
    flame_smoke_accum: f32,
    rng: SplitMix64,
}

impl Default for VoyagerVfxSim {
    fn default() -> Self {
        Self::new()
    }
}

impl VoyagerVfxSim {
    /// Create an empty VFX simulation with deterministic turbulence & emitter state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(512),
            patches: Vec::with_capacity(MAX_GROUND_FIRE_PATCHES),
            patch_emit_accum: Vec::with_capacity(MAX_GROUND_FIRE_PATCHES),
            patch_emit_cycles: Vec::with_capacity(MAX_GROUND_FIRE_PATCHES),
            lights: Vec::with_capacity(32),
            sim_time_s: 0.0,
            flame_emit_accum: 0.0,
            spark_emit_accum: 0.0,
            flame_smoke_accum: 0.0,
            rng: SplitMix64(0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Clear all active particles, ground fire patches, and transient lights.
    pub fn clear(&mut self) {
        self.particles.clear();
        self.patches.clear();
        self.patch_emit_accum.clear();
        self.patch_emit_cycles.clear();
        self.lights.clear();
        self.flame_emit_accum = 0.0;
        self.spark_emit_accum = 0.0;
        self.flame_smoke_accum = 0.0;
    }

    /// Cumulative simulation time in seconds.
    #[must_use]
    pub fn sim_time_s(&self) -> f32 {
        self.sim_time_s
    }

    /// Number of live particles and ribbon segments.
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Slice of all live particles and ribbon segments.
    #[must_use]
    pub fn particles(&self) -> &[VfxParticle] {
        &self.particles
    }

    /// Slice of all active lingering [`GroundFirePatch`] emitters.
    #[must_use]
    pub fn ground_fire_patches(&self) -> &[GroundFirePatch] {
        &self.patches
    }

    /// Emit a continuous flamethrower burst from `muzzle` along `dir` (`14°` cone, `~23 m/s`).
    ///
    /// Emits `FlamePlume` (`6×6`), velocity-stretched `SparkEmber`, occasional `SmokePlume`,
    /// and a flickering muzzle stream light pulse with framerate-independent `dt` accumulators.
    pub fn spawn_flamethrower_burst(&mut self, muzzle: Vec3, dir: Vec3, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !muzzle.is_finite() {
            return;
        }
        let clamped_dt = dt.min(0.1);
        let fwd = dir.normalize_or(Vec3::NEG_Z);
        let (right, up) = orthonormal_basis(fwd);

        self.flame_emit_accum = (self.flame_emit_accum + clamped_dt * 180.0).min(12.0);
        let flame_count = self.flame_emit_accum.floor() as usize;
        self.flame_emit_accum -= flame_count as f32;

        for _ in 0..flame_count {
            let p_dir = sample_cone_dir(
                fwd,
                right,
                up,
                FLAMETHROWER_CONE_HALF_ANGLE_RAD,
                self.rng.next_f32(),
                self.rng.next_f32(),
            );
            let speed = FLAMETHROWER_SPEED_MPS + (self.rng.next_f32() - 0.5) * 3.2;
            let jitter_pos = p_dir * (self.rng.next_f32() * 0.14);
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::FlamePlume,
                    pos: muzzle + jitter_pos,
                    vel: p_dir * speed,
                    end_pos: Vec3::ZERO,
                    size: 0.30 + self.rng.next_f32() * 0.14,
                    growth_rate: 0.65 + self.rng.next_f32() * 0.40,
                    age_s: 0.0,
                    max_age_s: 0.44 + self.rng.next_f32() * 0.22,
                    color: [1.0, 0.90, 0.78],
                    alpha: 0.95,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 3.6,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: true,
                    is_plasma: false,
                },
            );
        }

        self.spark_emit_accum = (self.spark_emit_accum + clamped_dt * 75.0).min(6.0);
        let spark_count = self.spark_emit_accum.floor() as usize;
        self.spark_emit_accum -= spark_count as f32;

        for _ in 0..spark_count {
            let p_dir = sample_cone_dir(
                fwd,
                right,
                up,
                FLAMETHROWER_CONE_HALF_ANGLE_RAD * 1.35,
                self.rng.next_f32(),
                self.rng.next_f32(),
            );
            let speed = 20.5 + self.rng.next_f32() * 6.5;
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: muzzle + p_dir * 0.08,
                    vel: p_dir * speed,
                    end_pos: Vec3::ZERO,
                    size: 0.065 + self.rng.next_f32() * 0.045,
                    growth_rate: -0.04,
                    age_s: 0.0,
                    max_age_s: 0.36 + self.rng.next_f32() * 0.30,
                    color: [3.6, 1.75, 0.48],
                    alpha: 0.95,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        self.flame_smoke_accum = (self.flame_smoke_accum + clamped_dt).min(0.12);
        let mut smoke_emitted = 0usize;
        while self.flame_smoke_accum >= 0.038 && smoke_emitted < 2 {
            self.flame_smoke_accum -= 0.038;
            smoke_emitted += 1;
            let p_dir = sample_cone_dir(
                fwd,
                right,
                up,
                FLAMETHROWER_CONE_HALF_ANGLE_RAD * 1.1,
                self.rng.next_f32(),
                self.rng.next_f32(),
            );
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: muzzle + p_dir * 0.55,
                    vel: p_dir * (12.0 + self.rng.next_f32() * 4.0) + Vec3::Y * 0.6,
                    end_pos: Vec3::ZERO,
                    size: 0.34 + self.rng.next_f32() * 0.16,
                    growth_rate: 0.85,
                    age_s: 0.0,
                    max_age_s: 1.05 + self.rng.next_f32() * 0.55,
                    color: [0.22, 0.20, 0.19],
                    alpha: 0.44,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.6,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        self.upsert_transient_light(muzzle + fwd * 1.35, [1.0, 0.56, 0.18], 14.5, 7.5, 0.09, 0.9);
    }

    /// Emit `NS_CharBurn` fire, rising soot smoke, and hot embers on burning characters or barrels.
    pub fn spawn_char_burn(&mut self, pos: Vec3, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !pos.is_finite() {
            return;
        }
        let flame_count = ((dt * 55.0).ceil() as usize).clamp(1, 4);
        for _ in 0..flame_count {
            let off = Vec3::new(
                (self.rng.next_f32() - 0.5) * 0.34,
                self.rng.next_f32() * 0.38,
                (self.rng.next_f32() - 0.5) * 0.34,
            );
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::FlamePlume,
                    pos: pos + off,
                    vel: Vec3::new(
                        (self.rng.next_f32() - 0.5) * 0.9,
                        1.1 + self.rng.next_f32() * 1.5,
                        (self.rng.next_f32() - 0.5) * 0.9,
                    ),
                    end_pos: Vec3::ZERO,
                    size: 0.26 + self.rng.next_f32() * 0.18,
                    growth_rate: 0.48,
                    age_s: 0.0,
                    max_age_s: 0.36 + self.rng.next_f32() * 0.24,
                    color: [1.0, 0.88, 0.76],
                    alpha: 0.92,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 2.4,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        let smoke_count = ((dt * 28.0).ceil() as usize).clamp(1, 2);
        for _ in 0..smoke_count {
            let off = Vec3::new(
                (self.rng.next_f32() - 0.5) * 0.28,
                0.22 + self.rng.next_f32() * 0.28,
                (self.rng.next_f32() - 0.5) * 0.28,
            );
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: pos + off,
                    vel: Vec3::new(
                        (self.rng.next_f32() - 0.5) * 0.65,
                        1.0 + self.rng.next_f32() * 0.9,
                        (self.rng.next_f32() - 0.5) * 0.65,
                    ),
                    end_pos: Vec3::ZERO,
                    size: 0.34 + self.rng.next_f32() * 0.22,
                    growth_rate: 0.55,
                    age_s: 0.0,
                    max_age_s: 0.95 + self.rng.next_f32() * 0.45,
                    color: [0.16, 0.15, 0.15],
                    alpha: 0.52,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.4,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        if self.rng.next_f32() < (dt * 24.0).clamp(0.2, 1.0) {
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: pos + Vec3::Y * 0.25,
                    vel: Vec3::new(
                        (self.rng.next_f32() - 0.5) * 2.2,
                        2.2 + self.rng.next_f32() * 2.4,
                        (self.rng.next_f32() - 0.5) * 2.2,
                    ),
                    end_pos: Vec3::ZERO,
                    size: 0.045 + self.rng.next_f32() * 0.03,
                    growth_rate: -0.02,
                    age_s: 0.0,
                    max_age_s: 0.45 + self.rng.next_f32() * 0.30,
                    color: [3.2, 1.4, 0.35],
                    alpha: 0.95,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        self.upsert_transient_light(
            pos + Vec3::Y * 0.45,
            [1.0, 0.44, 0.12],
            5.8,
            4.5,
            0.12,
            0.55,
        );
    }

    /// Spawn a radial pyro or plasma detonation (10 overlapping `PyroExplosion` 8×8 lobes +
    /// `SparkEmber` radial burst + billowing `SmokePlume` soot + 1 `ShockwaveRing` + flickering
    /// [`VfxLightPulse`]).
    pub fn spawn_explosion(&mut self, pos: Vec3, radius_m: f32, is_plasma: bool) {
        if !pos.is_finite() {
            return;
        }
        let r = if radius_m.is_finite() {
            radius_m.clamp(0.4, 25.0)
        } else {
            2.5
        };

        let (core_color, spark_color, smoke_color, shock_color, light_color) = if is_plasma {
            (
                [0.92, 1.04, 1.24],
                [0.55, 2.35, 4.40],
                [0.16, 0.22, 0.32],
                [0.36, 1.65, 3.40],
                [0.32, 0.86, 1.00],
            )
        } else {
            (
                [1.00, 0.90, 0.78],
                [4.20, 1.95, 0.52],
                [0.14, 0.13, 0.12],
                [2.40, 1.15, 0.35],
                [1.00, 0.56, 0.20],
            )
        };

        // 10 overlapping smaller 8x8 SubUV detonation lobes for volumetric fireball breakup.
        for i in 0..10 {
            let dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            let offset = if i == 0 {
                Vec3::ZERO
            } else {
                dir * (r * (0.12 + 0.24 * self.rng.next_f32()))
            };
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::PyroExplosion,
                    pos: pos + offset,
                    vel: dir * (0.65 + self.rng.next_f32() * 1.45)
                        + Vec3::Y * (0.50 + self.rng.next_f32() * 0.85),
                    end_pos: Vec3::ZERO,
                    size: r * (0.26 + self.rng.next_f32() * 0.18),
                    growth_rate: r * 0.42,
                    age_s: 0.0,
                    max_age_s: 0.56 + self.rng.next_f32() * 0.26,
                    color: core_color,
                    alpha: 1.0,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.4,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        // High-speed radial velocity-stretched HDR sparks (> 1.0 for AgX bloom).
        for _ in 0..22 {
            let mut dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            if dir.y < -0.25 {
                dir.y = -dir.y * 0.6;
                dir = dir.normalize_or(Vec3::Y);
            }
            let speed = 6.5 + r * 2.4 + self.rng.next_f32() * (9.0 + r * 1.8);
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: pos + dir * (r * 0.08),
                    vel: dir * speed,
                    end_pos: Vec3::ZERO,
                    size: 0.075 + self.rng.next_f32() * 0.065,
                    growth_rate: -0.04,
                    age_s: 0.0,
                    max_age_s: 0.45 + self.rng.next_f32() * 0.50,
                    color: spark_color,
                    alpha: 1.0,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        // Billowing 8x8 soot smoke ring.
        for _ in 0..8 {
            let dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            let outward = Vec3::new(dir.x, dir.y.abs() * 0.7 + 0.2, dir.z).normalize_or(Vec3::Y);
            let speed = 1.8 + self.rng.next_f32() * (2.2 + r * 0.75);
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: pos + outward * (r * 0.22),
                    vel: outward * speed,
                    end_pos: Vec3::ZERO,
                    size: r * (0.42 + self.rng.next_f32() * 0.24),
                    growth_rate: r * 0.52,
                    age_s: 0.0,
                    max_age_s: 1.35 + self.rng.next_f32() * 0.85,
                    color: smoke_color,
                    alpha: 0.72,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.3,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        // 1 procedural expanding HDR shockwave ring billboard.
        self.spawn_shockwave_ring(pos + Vec3::Y * 0.05, r * 1.25, shock_color);

        let phase = self.rng.next_f32() * TAU;
        self.lights.push(TransientLight {
            pos: pos + Vec3::Y * 0.3,
            color: light_color,
            base_intensity: (18.0 + r * 8.0).min(64.0),
            radius: (r * 3.4).max(6.5),
            remaining_s: 0.60,
            duration_s: 0.60,
            phase,
        });
    }

    /// Spawn a procedural 4-point star muzzle flash + compact forward flame burst (zero boxes).
    pub fn spawn_muzzle_flash(&mut self, pos: Vec3, dir: Vec3, color: [f32; 3], scale: f32) {
        if !pos.is_finite() {
            return;
        }
        let fwd = dir.normalize_or(Vec3::NEG_Z);
        let (right, up) = orthonormal_basis(fwd);
        let s = if scale.is_finite() {
            scale.clamp(0.15, 4.0)
        } else {
            1.0
        };
        let c = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 6.0)
            } else {
                1.0
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 6.0)
            } else {
                0.6
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 6.0)
            } else {
                0.2
            },
        ];
        let is_plasma = c[2] > c[0] * 1.4;
        let star_roll = self.rng.next_f32() * TAU;
        let star_color = [c[0] * 2.2, c[1] * 2.2, c[2] * 2.2];

        // Dual crossed procedural 4-point RendStar glints at the muzzle.
        for i in 0..2 {
            let size = if i == 0 { 0.34 * s } else { 0.24 * s };
            let roll = if i == 0 {
                star_roll
            } else {
                star_roll + PI * 0.25
            };
            let life = if i == 0 { 0.065 } else { 0.05 };
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: pos + fwd * (0.04 * s),
                    vel: Vec3::ZERO,
                    end_pos: Vec3::ZERO,
                    size,
                    growth_rate: -1.4 * s,
                    age_s: 0.0,
                    max_age_s: life,
                    color: star_color,
                    alpha: 1.0,
                    roll_rad: roll,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        // Small directional muzzle flame burst.
        let flame_tint = [
            c[0].clamp(0.2, 1.3),
            c[1].clamp(0.2, 1.3),
            c[2].clamp(0.2, 1.3),
        ];
        for _ in 0..3 {
            let p_dir = sample_cone_dir(
                fwd,
                right,
                up,
                FLAMETHROWER_CONE_HALF_ANGLE_RAD * 1.4,
                self.rng.next_f32(),
                self.rng.next_f32(),
            );
            let speed = (3.4 + self.rng.next_f32() * 2.8) * s.sqrt();
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::FlamePlume,
                    pos: pos + p_dir * (0.06 * s),
                    vel: p_dir * speed,
                    end_pos: Vec3::ZERO,
                    size: (0.14 + self.rng.next_f32() * 0.08) * s,
                    growth_rate: 0.72 * s,
                    age_s: 0.0,
                    max_age_s: 0.075 + self.rng.next_f32() * 0.04,
                    color: flame_tint,
                    alpha: 0.92,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 4.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        self.upsert_transient_light(
            pos + fwd * (0.25 * s),
            [
                c[0].clamp(0.0, 1.5),
                c[1].clamp(0.0, 1.5),
                c[2].clamp(0.0, 1.5),
            ],
            8.5 * s,
            (4.5 * s).clamp(2.5, 9.0),
            0.065,
            0.5,
        );
    }

    /// Spawn a crisp bullet impact (`SparkEmber` burst + `SmokePlume` puff, zero cylinders).
    pub fn spawn_bullet_impact(&mut self, pos: Vec3, color: [f32; 3], is_metal: bool) {
        if !pos.is_finite() {
            return;
        }
        let c = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 6.0)
            } else {
                1.0
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 6.0)
            } else {
                0.75
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 6.0)
            } else {
                0.35
            },
        ];
        let is_plasma = c[2] > c[0] * 1.4;
        let spark_count = if is_metal { 10 } else { 4 };
        let spark_gain = if is_metal { 3.2 } else { 2.2 };

        if is_metal {
            // Brief pinpoint impact star glint.
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos,
                    vel: Vec3::ZERO,
                    end_pos: Vec3::ZERO,
                    size: 0.22,
                    growth_rate: -0.9,
                    age_s: 0.0,
                    max_age_s: 0.06,
                    color: [c[0] * 2.6, c[1] * 2.6, c[2] * 2.6],
                    alpha: 1.0,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        for _ in 0..spark_count {
            let mut dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            if dir.y < 0.0 {
                dir.y = -dir.y * 0.75;
                dir = dir.normalize_or(Vec3::Y);
            }
            let speed = if is_metal {
                4.5 + self.rng.next_f32() * 7.0
            } else {
                2.0 + self.rng.next_f32() * 3.5
            };
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: pos + dir * 0.03,
                    vel: dir * speed,
                    end_pos: Vec3::ZERO,
                    size: if is_metal {
                        0.045 + self.rng.next_f32() * 0.040
                    } else {
                        0.035 + self.rng.next_f32() * 0.025
                    },
                    growth_rate: -0.04,
                    age_s: 0.0,
                    max_age_s: if is_metal {
                        0.16 + self.rng.next_f32() * 0.18
                    } else {
                        0.12 + self.rng.next_f32() * 0.10
                    },
                    color: [c[0] * spark_gain, c[1] * spark_gain, c[2] * spark_gain],
                    alpha: 1.0,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma,
                },
            );
        }

        let smoke_count = if is_metal { 2 } else { 4 };
        for _ in 0..smoke_count {
            let dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            let outward = Vec3::new(dir.x, dir.y.abs() * 0.75 + 0.25, dir.z).normalize_or(Vec3::Y);
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: pos + outward * 0.06,
                    vel: outward * (0.8 + self.rng.next_f32() * 1.4),
                    end_pos: Vec3::ZERO,
                    size: if is_metal {
                        0.16 + self.rng.next_f32() * 0.08
                    } else {
                        0.20 + self.rng.next_f32() * 0.12
                    },
                    growth_rate: if is_metal { 0.45 } else { 0.58 },
                    age_s: 0.0,
                    max_age_s: if is_metal {
                        0.45 + self.rng.next_f32() * 0.20
                    } else {
                        0.55 + self.rng.next_f32() * 0.30
                    },
                    color: [0.42, 0.40, 0.39],
                    alpha: if is_metal { 0.36 } else { 0.48 },
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 2.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }

        if is_metal {
            self.upsert_transient_light(
                pos + Vec3::Y * 0.08,
                [
                    c[0].clamp(0.0, 1.5),
                    c[1].clamp(0.0, 1.5),
                    c[2].clamp(0.0, 1.5),
                ],
                4.0,
                3.2,
                0.08,
                0.6,
            );
        }
    }

    /// Spawn a procedural expanding [`VfxKind::ShockwaveRing`] billboard (`line_aa` + `radial_mask`,
    /// zero polygon cylinders).
    pub fn spawn_shockwave_ring(&mut self, pos: Vec3, max_radius: f32, color: [f32; 3]) {
        if !pos.is_finite() {
            return;
        }
        let max_r = if max_radius.is_finite() {
            max_radius.clamp(0.2, 30.0)
        } else {
            2.5
        };
        let c = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 6.0)
            } else {
                1.8
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 6.0)
            } else {
                1.1
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 6.0)
            } else {
                0.4
            },
        ];
        let is_plasma = c[2] > c[0] * 1.4;
        let duration_s = (0.34 + max_r * 0.032).clamp(0.32, 0.65);
        let start_size = max_r * 0.72;
        let end_size = max_r * 2.40;
        Self::push_particle_into(
            &mut self.particles,
            VfxParticle {
                kind: VfxKind::ShockwaveRing,
                pos,
                vel: Vec3::ZERO,
                end_pos: Vec3::ZERO,
                size: start_size,
                growth_rate: (end_size - start_size) / duration_s,
                age_s: 0.0,
                max_age_s: duration_s,
                color: c,
                alpha: 0.92,
                roll_rad: 0.0,
                spin_rad_s: 0.0,
                is_ribbon: false,
                is_trail: false,
                can_spawn_patch: false,
                is_plasma,
            },
        );
    }

    /// Spawn a `SmokePlume` cloud when destructible props or barriers shatter.
    pub fn spawn_destructible_smoke(&mut self, pos: Vec3) {
        if !pos.is_finite() {
            return;
        }
        for _ in 0..7 {
            let dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            let outward = Vec3::new(dir.x, dir.y.abs() * 0.6 + 0.25, dir.z).normalize_or(Vec3::Y);
            let speed = 1.4 + self.rng.next_f32() * 2.4;
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: pos + outward * 0.25,
                    vel: outward * speed,
                    end_pos: Vec3::ZERO,
                    size: 0.42 + self.rng.next_f32() * 0.34,
                    growth_rate: 0.65,
                    age_s: 0.0,
                    max_age_s: 1.15 + self.rng.next_f32() * 0.75,
                    color: [0.44, 0.41, 0.39],
                    alpha: 0.62,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.6,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }
    }

    /// Build a jittered multi-segment `ElectricArc` ribbon chain between `start` and `end`
    /// plus HDR cyan-white impact sparks and an electric [`VfxLightPulse`].
    pub fn spawn_electric_arc(&mut self, start: Vec3, end: Vec3, intensity: f32) {
        if !start.is_finite() || !end.is_finite() {
            return;
        }
        let intens = if intensity.is_finite() {
            intensity.clamp(0.15, 4.0)
        } else {
            1.0
        };
        let span = end - start;
        let dist = span.length();
        if dist < 1e-3 {
            return;
        }

        let segs = ((dist / 0.55).round() as usize).clamp(4, 24);
        let fwd = span / dist;
        let (right, up) = orthonormal_basis(fwd);
        let jitter_amp = (0.07 + (dist * 0.032).min(0.26)) * (0.7 + 0.3 * intens);
        let hdr_scale = 1.15 + intens * 0.95;
        let arc_color = [0.38 * hdr_scale, 1.25 * hdr_scale, 3.10 * hdr_scale];
        let arc_width = 0.14 * (0.65 + 0.35 * intens);
        let arc_life = 0.14 + 0.04 * intens.min(1.5);

        let mut pts = Vec::with_capacity(segs + 1);
        pts.push(start);
        for i in 1..segs {
            let t = i as f32 / segs as f32;
            let env = (t * PI).sin();
            let jx = (self.rng.next_f32() * 2.0 - 1.0) * jitter_amp * env;
            let jy = (self.rng.next_f32() * 2.0 - 1.0) * jitter_amp * env;
            pts.push(start.lerp(end, t) + right * jx + up * jy);
        }
        pts.push(end);

        for w in pts.windows(2) {
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::ElectricArc,
                    pos: w[0],
                    vel: Vec3::ZERO,
                    end_pos: w[1],
                    size: arc_width,
                    growth_rate: 0.0,
                    age_s: 0.0,
                    max_age_s: arc_life,
                    color: arc_color,
                    alpha: 1.0,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: true,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: true,
                },
            );
        }

        // Secondary thinner branch for high-intensity arcs.
        if intens >= 0.75 && segs >= 6 {
            let branch_segs = (segs / 2).clamp(3, 10);
            let branch_start_idx = segs / 3;
            let b_start = pts[branch_start_idx];
            let b_end = start.lerp(end, 0.85)
                + right * ((self.rng.next_f32() - 0.5) * jitter_amp * 2.2)
                + up * ((self.rng.next_f32() - 0.5) * jitter_amp * 2.2);
            let mut prev = b_start;
            for i in 1..=branch_segs {
                let t = i as f32 / branch_segs as f32;
                let env = (t * PI).sin();
                let next = b_start.lerp(b_end, t)
                    + right * ((self.rng.next_f32() * 2.0 - 1.0) * jitter_amp * 0.75 * env)
                    + up * ((self.rng.next_f32() * 2.0 - 1.0) * jitter_amp * 0.75 * env);
                Self::push_particle_into(
                    &mut self.particles,
                    VfxParticle {
                        kind: VfxKind::ElectricArc,
                        pos: prev,
                        vel: Vec3::ZERO,
                        end_pos: next,
                        size: arc_width * 0.58,
                        growth_rate: 0.0,
                        age_s: 0.0,
                        max_age_s: arc_life * 0.85,
                        color: [arc_color[0] * 0.85, arc_color[1] * 0.85, arc_color[2]],
                        alpha: 0.9,
                        roll_rad: 0.0,
                        spin_rad_s: 0.0,
                        is_ribbon: true,
                        is_trail: false,
                        can_spawn_patch: false,
                        is_plasma: true,
                    },
                );
                prev = next;
            }
        }

        // Impact sparks at endpoint + small spark at origin.
        for i in 0..5 {
            let spawn_p = if i == 0 { start } else { end };
            let dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
            let speed = 3.5 + self.rng.next_f32() * 7.5;
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SparkEmber,
                    pos: spawn_p,
                    vel: dir * speed,
                    end_pos: Vec3::ZERO,
                    size: 0.055 + self.rng.next_f32() * 0.045,
                    growth_rate: -0.04,
                    age_s: 0.0,
                    max_age_s: 0.18 + self.rng.next_f32() * 0.18,
                    color: [1.1, 2.7, 5.2],
                    alpha: 1.0,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: true,
                },
            );
        }

        let phase = self.rng.next_f32() * TAU;
        self.lights.push(TransientLight {
            pos: start.lerp(end, 0.72),
            color: [0.32, 0.88, 1.0],
            base_intensity: 12.0 * intens,
            radius: 6.5,
            remaining_s: arc_life,
            duration_s: arc_life,
            phase,
        });
    }

    /// Spawn a glowing additive HDR ribbon trail segment (`NS_RocketTrailV2` / `NS_PlasmaTrail`).
    pub fn spawn_ribbon_trail(
        &mut self,
        start: Vec3,
        end: Vec3,
        color: [f32; 3],
        width: f32,
        duration_s: f32,
    ) {
        if !start.is_finite()
            || !end.is_finite()
            || !width.is_finite()
            || !duration_s.is_finite()
            || duration_s <= 0.0
            || (end - start).length_squared() < 1e-8
        {
            return;
        }
        self.push_particle(VfxParticle {
            kind: VfxKind::SparkEmber,
            pos: start,
            vel: Vec3::ZERO,
            end_pos: end,
            size: width.max(0.01),
            growth_rate: 0.0,
            age_s: 0.0,
            max_age_s: duration_s,
            color,
            alpha: 1.0,
            roll_rad: 0.0,
            spin_rad_s: 0.0,
            is_ribbon: true,
            is_trail: true,
            can_spawn_patch: false,
            is_plasma: false,
        });
    }

    /// Advance particle physics, 3D curl-noise turbulence, thermal buoyancy, gravity,
    /// raycast surface slide/deflection, and [`GroundFirePatch`] emitters by `dt` seconds.
    pub fn step<F>(&mut self, dt: f32, mut raycast: F)
    where
        F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
    {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let steps = ((dt / MAX_SUBSTEP_DT_S).ceil() as usize).clamp(1, 240);
        let sub_dt = dt / steps as f32;

        for _ in 0..steps {
            self.step_substep(sub_dt, &mut raycast);
        }
    }

    /// Collect flickering [`VfxLightPulse`] point lights from active explosions, arcs,
    /// flames, and lingering [`GroundFirePatch`]es.
    #[must_use]
    pub fn dynamic_lights(&self) -> Vec<VfxLightPulse> {
        let mut out = Vec::with_capacity(MAX_DYNAMIC_VFX_LIGHTS);
        let t = self.sim_time_s;

        for tl in &self.lights {
            let norm = if tl.duration_s > 1e-5 {
                (tl.remaining_s / tl.duration_s).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if norm <= 0.0 {
                continue;
            }
            let flicker =
                0.86 + 0.14 * (t * 29.0 + tl.phase).sin() * (t * 13.0 + tl.phase * 1.7).cos();
            let intensity = tl.base_intensity * norm * flicker;
            if intensity > 0.05 {
                out.push(VfxLightPulse {
                    pos: tl.pos,
                    color: tl.color,
                    intensity,
                    radius: tl.radius,
                });
            }
        }

        for (idx, patch) in self.patches.iter().enumerate() {
            let fade = (patch.remaining_s / 0.85).clamp(0.0, 1.0);
            let idx_f = idx as f32;
            let flicker = 0.80
                + 0.20 * ((t * 21.0 + idx_f * 2.3).sin() * 0.6 + (t * 39.0 + idx_f).cos() * 0.4);
            let intensity = 6.5 * fade * flicker;
            if intensity > 0.05 {
                out.push(VfxLightPulse {
                    pos: patch.pos + patch.normal * 0.28 + Vec3::Y * 0.25,
                    color: [1.0, 0.46, 0.14],
                    intensity,
                    radius: (patch.radius_m * 5.6).clamp(4.0, 7.8),
                });
            }
        }

        // Add representative mid-stream light when active flame plumes exist without patch coverage.
        let mut flame_sum = Vec3::ZERO;
        let mut flame_count = 0usize;
        for p in &self.particles {
            if p.kind == VfxKind::FlamePlume {
                flame_sum += p.pos;
                flame_count += 1;
            }
        }
        if flame_count > 0 && out.len() < MAX_DYNAMIC_VFX_LIGHTS {
            let centroid = flame_sum / flame_count as f32;
            let flicker = 0.85 + 0.15 * (t * 31.0).sin();
            out.push(VfxLightPulse {
                pos: centroid,
                color: [1.0, 0.52, 0.16],
                intensity: (4.5 + (flame_count as f32 * 0.35).min(8.5)) * flicker,
                radius: 6.5,
            });
        }

        out.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
        out.truncate(MAX_DYNAMIC_VFX_LIGHTS);
        out
    }

    fn step_substep<F>(&mut self, sub_dt: f32, raycast: &mut F)
    where
        F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
    {
        self.sim_time_s += sub_dt;

        // 1. Decay transient lights.
        self.lights.retain_mut(|tl| {
            tl.remaining_s -= sub_dt;
            tl.remaining_s > 0.0
        });

        // 2. Step ground fire patches and emit upward flames/smoke.
        let mut idx = 0usize;
        let mut patch_emits: Vec<(Vec3, Vec3, f32, bool)> = Vec::new();
        while idx < self.patches.len() {
            self.patches[idx].remaining_s -= sub_dt;
            if self.patches[idx].remaining_s <= 0.0 {
                self.patches.swap_remove(idx);
                self.patch_emit_accum.swap_remove(idx);
                self.patch_emit_cycles.swap_remove(idx);
                continue;
            }
            self.patch_emit_accum[idx] += sub_dt;
            while self.patch_emit_accum[idx] >= PATCH_EMIT_INTERVAL_S {
                self.patch_emit_accum[idx] -= PATCH_EMIT_INTERVAL_S;
                let cycle = self.patch_emit_cycles[idx];
                self.patch_emit_cycles[idx] = cycle.wrapping_add(1);
                let p = self.patches[idx];
                patch_emits.push((p.pos, p.normal, p.radius_m, cycle % 2 == 0));
            }
            idx += 1;
        }

        for (p_pos, p_normal, p_rad, emit_smoke) in patch_emits {
            self.emit_ground_patch_particles(p_pos, p_normal, p_rad, emit_smoke);
        }

        // 3. Step particles and collect surface hits for FlamePlume patches.
        let mut pending_patches: Vec<(Vec3, Vec3)> = Vec::new();
        let sim_t = self.sim_time_s;

        let mut i = 0usize;
        while i < self.particles.len() {
            self.particles[i].age_s += sub_dt;
            if self.particles[i].age_s >= self.particles[i].max_age_s {
                self.particles.swap_remove(i);
                continue;
            }

            if self.particles[i].is_ribbon {
                i += 1;
                continue;
            }

            let p = &mut self.particles[i];
            let curl_strength = match p.kind {
                VfxKind::FlamePlume => 3.8,
                VfxKind::SmokePlume => 2.2,
                VfxKind::PyroExplosion => 1.4,
                VfxKind::SparkEmber => 1.6,
                VfxKind::ElectricArc | VfxKind::ShockwaveRing => 0.0,
            };
            let curl_freq = match p.kind {
                VfxKind::SmokePlume => 0.55,
                _ => 0.90,
            };
            let curl = curl_noise_3d(p.pos * curl_freq, sim_t * 1.25) * curl_strength;

            match p.kind {
                VfxKind::FlamePlume => {
                    // Strong upward thermal buoyancy + aerodynamic drag on flamethrower jet.
                    p.vel += (Vec3::Y * 7.2 + curl) * sub_dt;
                    p.vel *= (-2.05 * sub_dt).exp();
                }
                VfxKind::SmokePlume => {
                    p.vel += (Vec3::Y * 2.6 + curl) * sub_dt;
                    p.vel *= (-1.85 * sub_dt).exp();
                }
                VfxKind::PyroExplosion => {
                    p.vel += (Vec3::Y * 1.4 + curl) * sub_dt;
                    p.vel *= (-2.60 * sub_dt).exp();
                }
                VfxKind::SparkEmber => {
                    p.vel += (Vec3::new(0.0, -GRAVITY_MPS2, 0.0) + curl) * sub_dt;
                    p.vel *= (-1.30 * sub_dt).exp();
                }
                VfxKind::ElectricArc | VfxKind::ShockwaveRing => {}
            }

            p.size = (p.size + p.growth_rate * sub_dt).max(0.015);
            p.roll_rad += p.spin_rad_s * sub_dt;

            let disp = p.vel * sub_dt;
            if matches!(p.kind, VfxKind::FlamePlume | VfxKind::SparkEmber) {
                let step_dist = disp.length();
                if step_dist > 1e-5 {
                    let vel_dir = disp / step_dist;
                    if let Some((hit_dist, raw_n)) = raycast(p.pos, vel_dir, step_dist)
                        && hit_dist.is_finite()
                        && hit_dist >= 0.0
                        && hit_dist <= step_dist + 1e-4
                    {
                        let n = raw_n.normalize_or(Vec3::Y);
                        let hit_pos = p.pos + vel_dir * hit_dist;
                        p.pos = hit_pos + n * 0.035;

                        // Slide & deflect along surface normal: vel_t * 0.82 + vel_n * -0.15
                        let vn_scalar = p.vel.dot(n);
                        let v_n = n * vn_scalar.min(0.0);
                        let v_t = p.vel - n * vn_scalar;
                        p.vel = v_t * 0.82 + v_n * -0.15;

                        if p.kind == VfxKind::FlamePlume && p.can_spawn_patch {
                            p.can_spawn_patch = false;
                            pending_patches.push((hit_pos + n * 0.02, n));
                        }
                    } else {
                        p.pos += disp;
                    }
                } else {
                    p.pos += disp;
                }
            } else {
                p.pos += disp;
            }

            i += 1;
        }

        for (hit_pos, normal) in pending_patches {
            self.add_or_refresh_ground_patch(hit_pos, normal);
        }
    }

    fn emit_ground_patch_particles(
        &mut self,
        pos: Vec3,
        normal: Vec3,
        radius_m: f32,
        emit_smoke: bool,
    ) {
        let (t1, t2) = orthonormal_basis(normal);
        let angle = self.rng.next_f32() * TAU;
        let rad = radius_m * 0.55 * self.rng.next_f32().sqrt();
        let disk_pos = pos + (t1 * angle.cos() + t2 * angle.sin()) * rad;
        let rise_dir = (normal * 0.45 + Vec3::Y * 0.90).normalize_or(Vec3::Y);

        Self::push_particle_into(
            &mut self.particles,
            VfxParticle {
                kind: VfxKind::FlamePlume,
                pos: disk_pos,
                vel: rise_dir * (1.8 + self.rng.next_f32() * 1.4),
                end_pos: Vec3::ZERO,
                size: (0.28 + self.rng.next_f32() * 0.16) * radius_m.clamp(0.65, 1.4),
                growth_rate: 0.45,
                age_s: 0.0,
                max_age_s: 0.38 + self.rng.next_f32() * 0.24,
                color: [1.0, 0.88, 0.76],
                alpha: 0.90,
                roll_rad: self.rng.next_f32() * TAU,
                spin_rad_s: (self.rng.next_f32() - 0.5) * 2.5,
                is_ribbon: false,
                is_trail: false,
                can_spawn_patch: false,
                is_plasma: false,
            },
        );

        if emit_smoke {
            Self::push_particle_into(
                &mut self.particles,
                VfxParticle {
                    kind: VfxKind::SmokePlume,
                    pos: disk_pos + rise_dir * 0.18,
                    vel: rise_dir * (1.2 + self.rng.next_f32() * 0.9),
                    end_pos: Vec3::ZERO,
                    size: 0.35 + self.rng.next_f32() * 0.20,
                    growth_rate: 0.62,
                    age_s: 0.0,
                    max_age_s: 0.95 + self.rng.next_f32() * 0.45,
                    color: [0.18, 0.17, 0.16],
                    alpha: 0.42,
                    roll_rad: self.rng.next_f32() * TAU,
                    spin_rad_s: (self.rng.next_f32() - 0.5) * 1.2,
                    is_ribbon: false,
                    is_trail: false,
                    can_spawn_patch: false,
                    is_plasma: false,
                },
            );
        }
    }

    fn add_or_refresh_ground_patch(&mut self, pos: Vec3, normal: Vec3) {
        let merge_sq = PATCH_MERGE_RADIUS_M * PATCH_MERGE_RADIUS_M;
        for patch in &mut self.patches {
            if (patch.pos - pos).length_squared() <= merge_sq && patch.normal.dot(normal) > 0.5 {
                patch.remaining_s = (patch.remaining_s + 0.9).min(PATCH_MAX_LIFETIME_S);
                patch.radius_m = (patch.radius_m + 0.04).min(1.15);
                return;
            }
        }

        let new_patch = GroundFirePatch {
            pos,
            normal,
            remaining_s: PATCH_DEFAULT_LIFETIME_S,
            radius_m: 0.78 + self.rng.next_f32() * 0.22,
        };

        if self.patches.len() < MAX_GROUND_FIRE_PATCHES {
            self.patches.push(new_patch);
            self.patch_emit_accum.push(PATCH_EMIT_INTERVAL_S * 0.5);
            self.patch_emit_cycles.push(0);
        } else if let Some((oldest_idx, _)) = self
            .patches
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.remaining_s.total_cmp(&b.1.remaining_s))
        {
            self.patches[oldest_idx] = new_patch;
            self.patch_emit_accum[oldest_idx] = PATCH_EMIT_INTERVAL_S * 0.5;
            self.patch_emit_cycles[oldest_idx] = 0;
        }
    }

    fn upsert_transient_light(
        &mut self,
        pos: Vec3,
        color: [f32; 3],
        base_intensity: f32,
        radius: f32,
        duration_s: f32,
        merge_dist_m: f32,
    ) {
        let merge_sq = merge_dist_m * merge_dist_m;
        for tl in &mut self.lights {
            if (tl.pos - pos).length_squared() <= merge_sq {
                tl.pos = pos;
                tl.color = color;
                tl.base_intensity = base_intensity;
                tl.radius = radius;
                tl.remaining_s = duration_s;
                tl.duration_s = duration_s;
                return;
            }
        }
        let phase = self.rng.next_f32() * TAU;
        self.lights.push(TransientLight {
            pos,
            color,
            base_intensity,
            radius,
            remaining_s: duration_s,
            duration_s,
            phase,
        });
    }

    fn push_particle(&mut self, particle: VfxParticle) {
        Self::push_particle_into(&mut self.particles, particle);
    }

    fn push_particle_into(particles: &mut Vec<VfxParticle>, particle: VfxParticle) {
        if particles.len() < MAX_VFX_PARTICLES {
            particles.push(particle);
            return;
        }
        if let Some((evict_idx, _)) = particles
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.age_norm().total_cmp(&b.1.age_norm()))
        {
            particles[evict_idx] = particle;
        }
    }
}

#[inline]
fn orthonormal_basis(fwd: Vec3) -> (Vec3, Vec3) {
    let f = fwd.normalize_or(Vec3::NEG_Z);
    let up_ref = if f.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
    let right = f.cross(up_ref).normalize_or(Vec3::X);
    let up = right.cross(f).normalize_or(Vec3::Y);
    (right, up)
}

#[inline]
fn sample_cone_dir(
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    half_angle_rad: f32,
    u0: f32,
    u1: f32,
) -> Vec3 {
    let phi = u0 * TAU;
    let theta = half_angle_rad * u1.sqrt();
    let (sin_t, cos_t) = theta.sin_cos();
    let (sin_p, cos_p) = phi.sin_cos();
    (fwd * cos_t + (right * cos_p + up * sin_p) * sin_t).normalize_or(fwd)
}

#[inline]
fn sample_sphere_dir(u0: f32, u1: f32) -> Vec3 {
    let z = u0 * 2.0 - 1.0;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = u1 * TAU;
    let (sin_p, cos_p) = phi.sin_cos();
    Vec3::new(r * cos_p, z, r * sin_p).normalize_or(Vec3::Y)
}

#[inline]
fn hash_lattice_3d(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ (iz as u32).wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_215.0)
}

fn value_noise_3d(p: Vec3) -> f32 {
    let fx = p.x.floor();
    let fy = p.y.floor();
    let fz = p.z.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let iz = fz as i32;

    let tx = p.x - fx;
    let ty = p.y - fy;
    let tz = p.z - fz;

    let u = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0);
    let v = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0);
    let w = tz * tz * tz * (tz * (tz * 6.0 - 15.0) + 10.0);

    let c000 = hash_lattice_3d(ix, iy, iz);
    let c100 = hash_lattice_3d(ix + 1, iy, iz);
    let c010 = hash_lattice_3d(ix, iy + 1, iz);
    let c110 = hash_lattice_3d(ix + 1, iy + 1, iz);
    let c001 = hash_lattice_3d(ix, iy, iz + 1);
    let c101 = hash_lattice_3d(ix + 1, iy, iz + 1);
    let c011 = hash_lattice_3d(ix, iy + 1, iz + 1);
    let c111 = hash_lattice_3d(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * u;
    let x10 = c010 + (c110 - c010) * u;
    let x01 = c001 + (c101 - c001) * u;
    let x11 = c011 + (c111 - c011) * u;

    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    (y0 + (y1 - y0) * w) * 2.0 - 1.0
}

#[inline]
fn potential_3d(p: Vec3, t: f32) -> Vec3 {
    let shift = Vec3::new(t * 0.35, -t * 0.62, t * 0.28);
    let q = p + shift;
    Vec3::new(
        value_noise_3d(q),
        value_noise_3d(q + Vec3::new(31.7, 17.3, 47.1)),
        value_noise_3d(q + Vec3::new(73.1, 59.9, 11.7)),
    )
}

/// Divergence-free 3D curl-noise turbulence vector for natural flame and smoke swirling.
#[must_use]
pub fn curl_noise_3d(p: Vec3, t: f32) -> Vec3 {
    if !p.is_finite() || !t.is_finite() {
        return Vec3::ZERO;
    }
    const EPS: f32 = 0.08;
    const INV_2EPS: f32 = 1.0 / (2.0 * EPS);

    let px0 = potential_3d(p - Vec3::X * EPS, t);
    let px1 = potential_3d(p + Vec3::X * EPS, t);
    let py0 = potential_3d(p - Vec3::Y * EPS, t);
    let py1 = potential_3d(p + Vec3::Y * EPS, t);
    let pz0 = potential_3d(p - Vec3::Z * EPS, t);
    let pz1 = potential_3d(p + Vec3::Z * EPS, t);

    let dpsi_z_dy = (py1.z - py0.z) * INV_2EPS;
    let dpsi_y_dz = (pz1.y - pz0.y) * INV_2EPS;
    let dpsi_x_dz = (pz1.x - pz0.x) * INV_2EPS;
    let dpsi_z_dx = (px1.z - px0.z) * INV_2EPS;
    let dpsi_y_dx = (px1.y - px0.y) * INV_2EPS;
    let dpsi_x_dy = (py1.x - py0.x) * INV_2EPS;

    Vec3::new(
        dpsi_z_dy - dpsi_y_dz,
        dpsi_x_dz - dpsi_z_dx,
        dpsi_y_dx - dpsi_x_dy,
    )
}

// ============================================================================
// 2. wgpu 30 HDR Billboard & Ribbon Renderer
// ============================================================================

/// GPU-packed 64-byte billboard / ribbon instance record (`bytemuck::Pod`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuVfxInstance {
    /// World center (`xyz`) + billboard size or ribbon width (`w`).
    pub pos_size: [f32; 4],
    /// Particle velocity (`xyz`) or ribbon segment delta (`end - start`), plus `age_norm` (`w`).
    pub vel_age: [f32; 4],
    /// Linear HDR RGB tint (`xyz`) + opacity (`w`).
    pub color_alpha: [f32; 4],
    /// `[tex_idx, grid_cols, grid_rows, flags_and_rot]`.
    pub meta: [u32; 4],
}

impl GpuVfxInstance {
    const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x4,
        1 => Float32x4,
        2 => Float32x4,
        3 => Uint32x4,
    ];

    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &Self::ATTRIBS,
    };

    /// Convert a CPU [`VfxParticle`] into a GPU [`GpuVfxInstance`].
    #[must_use]
    pub fn from_particle(p: &VfxParticle) -> Self {
        let (cols, rows) = p.kind.subuv_grid();
        let mut flags = match p.kind {
            VfxKind::FlamePlume => VFX_FLAG_ADDITIVE | VFX_FLAG_THERMAL_MASK,
            VfxKind::SmokePlume => 0,
            VfxKind::PyroExplosion => VFX_FLAG_ADDITIVE | VFX_FLAG_EXPLOSION_PACKED,
            VfxKind::SparkEmber => VFX_FLAG_ADDITIVE | VFX_FLAG_FLARE_BLACK_BG | VFX_FLAG_STRETCHED,
            VfxKind::ElectricArc => VFX_FLAG_ADDITIVE,
            VfxKind::ShockwaveRing => VFX_FLAG_ADDITIVE | VFX_FLAG_SHOCKWAVE,
        };
        if p.is_ribbon {
            flags |= VFX_FLAG_RIBBON;
            flags &= !VFX_FLAG_STRETCHED;
        }
        if p.is_trail {
            flags |= VFX_FLAG_TRAIL;
        }
        if p.is_plasma {
            flags |= VFX_FLAG_PLASMA;
        }

        let rot_norm = (p.roll_rad.rem_euclid(TAU)) / TAU;
        let rot_u16 = (rot_norm * 65535.0).round().clamp(0.0, 65535.0) as u32;
        let packed_flags = (flags & 0xFFFF) | (rot_u16 << 16);

        let (pos_size, vel_age) = if p.is_ribbon {
            let mid = (p.pos + p.end_pos) * 0.5;
            let delta = p.end_pos - p.pos;
            (
                [mid.x, mid.y, mid.z, p.size],
                [delta.x, delta.y, delta.z, p.age_norm()],
            )
        } else {
            (
                [p.pos.x, p.pos.y, p.pos.z, p.size],
                [p.vel.x, p.vel.y, p.vel.z, p.age_norm()],
            )
        };

        Self {
            pos_size,
            vel_age,
            color_alpha: [p.color[0], p.color[1], p.color[2], p.alpha],
            meta: [p.kind.texture_index(), cols, rows, packed_flags],
        }
    }
}

/// Self-contained `@group(0)` view uniform block for [`VoyagerVfxGpu`] (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VfxViewUniform {
    pub view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
}

const VOYAGER_VFX_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

const FLAG_STRETCHED: u32 = 2u;
const FLAG_RIBBON: u32 = 4u;
const FLAG_TRAIL: u32 = 8u;
const FLAG_THERMAL_MASK: u32 = 16u;
const FLAG_EXPLOSION_PACKED: u32 = 32u;
const FLAG_FLARE_BLACK_BG: u32 = 64u;
const FLAG_PLASMA: u32 = 128u;
const FLAG_SHOCKWAVE: u32 = 256u;

struct VfxViewUniform {
    view_proj: mat4x4f,
    cam_pos: vec4f, // xyz: camera world position, w: sim_time_s
}

@group(0) @binding(0) var<uniform> view_u: VfxViewUniform;
@group(0) @binding(1) var tex_fire: texture_2d<f32>;
@group(0) @binding(2) var tex_smoke: texture_2d<f32>;
@group(0) @binding(3) var tex_explosion: texture_2d<f32>;
@group(0) @binding(4) var tex_spark: texture_2d<f32>;
@group(0) @binding(5) var tex_electric: texture_2d<f32>;
@group(0) @binding(6) var vfx_samp: sampler;
@group(0) @binding(7) var scene_depth_tex: texture_depth_2d;

struct InstanceIn {
    @location(0) pos_size: vec4f,
    @location(1) vel_age: vec4f,
    @location(2) color_alpha: vec4f,
    @location(3) vfx_meta: vec4u,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec3f,
    @location(2) alpha: f32,
    @location(3) age_norm: f32,
    @location(4) @interpolate(flat) tex_idx: u32,
    @location(5) @interpolate(flat) cols_rows: vec2u,
    @location(6) @interpolate(flat) flags: u32,
}

const QUAD_CORNERS = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0,  1.0),
);

fn safe_norm(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

@vertex
fn vs_vfx(
    @builtin(vertex_index) vid: u32,
    inst: InstanceIn,
) -> VertexOut {
    let corner = QUAD_CORNERS[vid % 6u];
    let center = inst.pos_size.xyz;
    let size = max(inst.pos_size.w, 0.005);
    let flags = inst.vfx_meta.w & 0xFFFFu;
    let rot_rad = f32(inst.vfx_meta.w >> 16u) * (TAU / 65535.0);
    let to_cam = safe_norm(view_u.cam_pos.xyz - center, vec3f(0.0, 0.0, 1.0));

    var world_pos = center;
    var uv = vec2f(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);

    if ((flags & FLAG_RIBBON) != 0u) {
        let seg_vec = inst.vel_age.xyz;
        let p0 = center - seg_vec * 0.5;
        let p1 = center + seg_vec * 0.5;
        let tangent = safe_norm(seg_vec, vec3f(0.0, 0.0, 1.0));
        var side = cross(tangent, to_cam);
        if (dot(side, side) < 1e-6) {
            let alt = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(tangent.y) > 0.96);
            side = cross(tangent, alt);
        }
        side = safe_norm(side, vec3f(1.0, 0.0, 0.0));
        let u_t = corner.x * 0.5 + 0.5;
        let v_s = corner.y;
        world_pos = mix(p0, p1, u_t) + side * (v_s * size * 0.5);
        uv = vec2f(u_t, v_s * 0.5 + 0.5);
    } else if ((flags & FLAG_STRETCHED) != 0u) {
        let vel = inst.vel_age.xyz;
        let speed = length(vel);
        let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(to_cam.y) > 0.96);
        let cam_right = safe_norm(cross(up_ref, to_cam), vec3f(1.0, 0.0, 0.0));
        let cam_up = safe_norm(cross(to_cam, cam_right), vec3f(0.0, 1.0, 0.0));

        if (speed > 0.25) {
            let vel_dir = vel / speed;
            var side = cross(vel_dir, to_cam);
            let side_len2 = dot(side, side);
            if (side_len2 < 1e-4) {
                side = cam_right;
            } else {
                side = side * inverseSqrt(side_len2);
            }
            let axis_aligned = abs(dot(vel_dir, to_cam));
            let stretch = mix(1.0 + min(speed * 0.22, 4.5), 1.0, axis_aligned * axis_aligned);
            let half_len = size * 0.55 * stretch;
            let half_wid = size * 0.45;
            world_pos = center + vel_dir * (corner.x * half_len) + side * (corner.y * half_wid);
        } else {
            let c = cos(rot_rad);
            let s = sin(rot_rad);
            let right = cam_right * c + cam_up * s;
            let up = -cam_right * s + cam_up * c;
            world_pos = center + (right * corner.x + up * corner.y) * (size * 0.5);
        }
    } else {
        let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(to_cam.y) > 0.96);
        let base_right = safe_norm(cross(up_ref, to_cam), vec3f(1.0, 0.0, 0.0));
        let base_up = safe_norm(cross(to_cam, base_right), vec3f(0.0, 1.0, 0.0));
        let c = cos(rot_rad);
        let s = sin(rot_rad);
        let right = base_right * c + base_up * s;
        let up = -base_right * s + base_up * c;
        world_pos = center + (right * corner.x + up * corner.y) * (size * 0.5);
    }

    var out: VertexOut;
    out.clip_pos = view_u.view_proj * vec4f(world_pos, 1.0);
    out.uv = uv;
    out.color = inst.color_alpha.rgb;
    out.alpha = inst.color_alpha.a;
    out.age_norm = clamp(inst.vel_age.w, 0.0, 1.0);
    out.tex_idx = inst.vfx_meta.x;
    out.cols_rows = max(inst.vfx_meta.yz, vec2u(1u, 1u));
    out.flags = flags;
    return out;
}

fn subuv_coords(local_uv: vec2f, frame_idx: f32, cols: f32, rows: f32) -> vec2f {
    let c = frame_idx - floor(frame_idx / cols) * cols;
    let r = floor(frame_idx / cols);
    let safe_uv = clamp(local_uv, vec2f(0.03), vec2f(0.97));
    return (vec2f(c, r) + safe_uv) / vec2f(cols, rows);
}

fn sample_tex_grad(tex_idx: u32, uv: vec2f, ddx: vec2f, ddy: vec2f) -> vec4f {
    switch (tex_idx) {
        case 0u: { return textureSampleGrad(tex_fire, vfx_samp, uv, ddx, ddy); }
        case 1u: { return textureSampleGrad(tex_smoke, vfx_samp, uv, ddx, ddy); }
        case 2u: { return textureSampleGrad(tex_explosion, vfx_samp, uv, ddx, ddy); }
        case 3u: { return textureSampleGrad(tex_spark, vfx_samp, uv, ddx, ddy); }
        default: { return textureSampleGrad(tex_electric, vfx_samp, uv, ddx, ddy); }
    }
}

fn sample_atlas_blended_grad(in: VertexOut, uv_override: vec2f, uv_ddx: vec2f, uv_ddy: vec2f) -> vec4f {
    let cols = f32(in.cols_rows.x);
    let rows = f32(in.cols_rows.y);
    let total = cols * rows;
    if (total <= 1.0) {
        return sample_tex_grad(in.tex_idx, uv_override, uv_ddx, uv_ddy);
    }

    let f_pos = clamp(in.age_norm, 0.0, 0.999) * (total - 1.0);
    let f0 = floor(f_pos);
    let f1 = min(f0 + 1.0, total - 1.0);
    let blend = fract(f_pos);

    let uv0 = subuv_coords(uv_override, f0, cols, rows);
    let uv1 = subuv_coords(uv_override, f1, cols, rows);
    let ddx = uv_ddx / vec2f(cols, rows);
    let ddy = uv_ddy / vec2f(cols, rows);

    let s0 = sample_tex_grad(in.tex_idx, uv0, ddx, ddy);
    let s1 = sample_tex_grad(in.tex_idx, uv1, ddx, ddy);
    return mix(s0, s1, blend);
}

fn blackbody_rgb(kelvin: f32) -> vec3f {
    let t = clamp(kelvin, 1000.0, 12000.0) * 0.01;
    let r_hi = pow(max(t - 60.0, 0.1), -0.1332047) * 1.2929362;
    let r = clamp(mix(r_hi, 1.0, step(t, 66.0)), 0.0, 1.0);
    let g_lo = log(max(t, 1.0)) * 0.3900816 - 0.6318414;
    let g_hi = pow(max(t - 60.0, 0.1), -0.0755148) * 1.1298909;
    let g = clamp(mix(g_hi, g_lo, step(t, 66.0)), 0.0, 1.0);
    let b_mid = log(max(t - 10.0, 1.0)) * 0.5432068 - 1.196254;
    let b_lo = mix(b_mid, 0.0, step(t, 19.0));
    let b = clamp(mix(1.0, b_lo, step(t, 66.0)), 0.0, 1.0);
    let c = vec3f(r, g, b);
    return c * c * (c * 0.4 + vec3f(0.6));
}

fn hash21(p: vec2f) -> f32 {
    let h = dot(p, vec2f(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2f(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn flame_fbm(uv: vec2f, rise: f32) -> f32 {
    let warp = vec2f(
        vnoise2(uv * 3.1 + vec2f(3.7, -rise * 0.85)),
        vnoise2(uv * 3.1 + vec2f(19.3, -rise * 1.15))
    ) - vec2f(0.5);
    let p0 = (uv + warp * 0.16) * 4.0 - vec2f(0.0, rise);
    let n0 = vnoise2(p0);
    let p1 = p0 * 2.12 + vec2f((n0 - 0.5) * 0.75, -rise * 1.6);
    let n1 = vnoise2(p1);
    let p2 = p1 * 2.05 + vec2f(-rise * 0.4, (n1 - 0.5) * 0.55);
    let n2 = vnoise2(p2);
    return clamp(n0 * 0.50 + n1 * 0.34 + n2 * 0.16, 0.0, 1.0);
}

fn line_aa_fw(field: f32, width: f32, grad: f32) -> f32 {
    let g = max(grad, 1e-4);
    let px = abs(field) / g;
    let want = max(width / g, 0.35);
    let w = max(want, 1.0);
    return (1.0 - smoothstep(0.0, w, px)) * (want / w);
}

fn thermal_fire_ramp(heat: f32) -> vec3f {
    let kelvin = mix(1150.0, 5600.0, pow(clamp(heat, 0.0, 1.0), 1.20));
    let hdr_gain = mix(0.22, 2.2, smoothstep(0.05, 0.95, heat));
    return blackbody_rgb(kelvin) * hdr_gain;
}

fn plasma_fire_ramp(heat: f32) -> vec3f {
    let h = clamp(heat, 0.0, 1.0);
    let kelvin = mix(5500.0, 11000.0, h);
    let tint = mix(vec3f(0.55, 0.26, 1.22), vec3f(0.24, 0.98, 1.24), smoothstep(0.15, 0.85, h));
    let hdr_gain = mix(0.32, 2.2, smoothstep(0.05, 0.95, h));
    return blackbody_rgb(kelvin) * tint * hdr_gain;
}

fn radial_edge_mask(in: VertexOut) -> f32 {
    if ((in.flags & FLAG_RIBBON) != 0u) {
        return 1.0;
    }
    let r = length(in.uv * 2.0 - 1.0);
    return 1.0 - smoothstep(0.56, 0.94, r);
}

fn linearize_depth(ndc_z: f32) -> f32 {
    let near = 0.06;
    let far = 320.0;
    let z = clamp(ndc_z, 0.0, 1.0);
    return (near * far) / max(far - z * (far - near), 1e-5);
}

fn soft_particle_fade(in: VertexOut) -> f32 {
    if ((in.flags & FLAG_RIBBON) != 0u) {
        return 1.0;
    }
    let dims = max(vec2i(textureDimensions(scene_depth_tex, 0)), vec2i(1));
    let coord = clamp(vec2i(in.clip_pos.xy), vec2i(0), dims - vec2i(1));
    let scene_z = textureLoad(scene_depth_tex, coord, 0);
    if (scene_z >= 0.99999) {
        return 1.0;
    }
    let lin_scene = linearize_depth(scene_z);
    let lin_part = linearize_depth(in.clip_pos.z);
    return smoothstep(0.0, 0.45, max(lin_scene - lin_part, 0.0));
}

@fragment
fn fs_alpha(in: VertexOut) -> @location(0) vec4f {
    let uv_ddx = dpdx(in.uv);
    let uv_ddy = dpdy(in.uv);
    let s = sample_atlas_blended_grad(in, in.uv, uv_ddx, uv_ddy);
    let radial_mask = radial_edge_mask(in);
    let soft_fade = soft_particle_fade(in);
    let env_fade = smoothstep(0.0, 0.10, in.age_norm) * (1.0 - smoothstep(0.58, 1.0, in.age_norm));
    let alpha = clamp(s.a * radial_mask * in.alpha * env_fade * soft_fade, 0.0, 0.96);
    if (alpha <= 0.002) {
        discard;
    }
    return vec4f(max(s.rgb * in.color, vec3f(0.0)), alpha);
}

@fragment
fn fs_additive(in: VertexOut) -> @location(0) vec4f {
    // Compute all derivatives in uniform control flow before per-archetype branches.
    let uv_ddx = dpdx(in.uv);
    let uv_ddy = dpdy(in.uv);
    let scroll_uv = vec2f(in.uv.x * 1.35 + view_u.cam_pos.w * 2.4, in.uv.y);
    let scroll_ddx = dpdx(scroll_uv);
    let scroll_ddy = dpdy(scroll_uv);
    let radial_r = length(in.uv * 2.0 - 1.0);
    let radial_fw = max(fwidth(radial_r), 1e-4);
    let edge_dist = abs(in.uv.y - 0.5) * 2.0;
    let edge_fw = max(fwidth(edge_dist), 1e-4);

    let radial_mask = radial_edge_mask(in);
    let soft_fade = soft_particle_fade(in);

    if ((in.flags & FLAG_TRAIL) != 0u) {
        let s = sample_atlas_blended_grad(in, in.uv, uv_ddx, uv_ddy);
        let core = line_aa_fw(edge_dist, 0.32, edge_fw)
            + pow(max(1.0 - edge_dist, 0.0), 2.2) * 0.55;
        let flare_boost = 0.65 + 0.55 * dot(s.rgb, vec3f(0.299, 0.587, 0.114));
        let fade = 1.0 - smoothstep(0.25, 1.0, in.age_norm);
        let alpha = clamp(core * fade * in.alpha, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        return vec4f(in.color * flare_boost * (1.2 + 0.9 * core), alpha);
    }

    if ((in.flags & FLAG_SHOCKWAVE) != 0u) {
        let ring_r = mix(0.22, 0.86, in.age_norm);
        let ring_w = mix(0.085, 0.035, in.age_norm);
        let ring_core = line_aa_fw(radial_r - ring_r, ring_w, radial_fw);
        let halo_sigma = ring_w * 2.6;
        let halo_d = (radial_r - ring_r) / halo_sigma;
        let ring_halo = exp(-(halo_d * halo_d)) * 0.45;
        let env_fade = smoothstep(0.0, 0.06, in.age_norm) * (1.0 - smoothstep(0.45, 1.0, in.age_norm));
        let alpha = clamp((ring_core + ring_halo) * radial_mask * env_fade * in.alpha * soft_fade, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        return vec4f(in.color * (0.85 + 1.45 * ring_core), alpha);
    }

    if ((in.flags & FLAG_THERMAL_MASK) != 0u) {
        let s = sample_atlas_blended_grad(in, in.uv, uv_ddx, uv_ddy);
        let fbm = flame_fbm(in.uv, view_u.cam_pos.w * 1.4 + in.age_norm * 2.2);
        let eroded = smoothstep(0.16 + 0.35 * in.age_norm, 0.78, s.a * (0.65 + 0.55 * fbm)) * radial_mask;
        let heat = clamp(eroded * (1.12 - 0.72 * in.age_norm), 0.0, 1.0);
        let ramp = select(
            thermal_fire_ramp(heat),
            plasma_fire_ramp(heat),
            (in.flags & FLAG_PLASMA) != 0u,
        );
        let env_fade = smoothstep(0.0, 0.07, in.age_norm) * (1.0 - smoothstep(0.64, 1.0, in.age_norm));
        let alpha = clamp(eroded * env_fade * in.alpha * soft_fade, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        return vec4f(ramp * in.color, alpha);
    }

    if ((in.flags & FLAG_EXPLOSION_PACKED) != 0u) {
        // 3493_T_Explosion_Areal_E64 packs cloud opacity in A and blackbody fire heat in G.
        let s = sample_atlas_blended_grad(in, in.uv, uv_ddx, uv_ddy);
        let mask = s.a * radial_mask;
        let heat = smoothstep(0.16, 0.90, s.g) * (1.0 - 0.58 * in.age_norm);
        let ramp = select(
            thermal_fire_ramp(heat),
            plasma_fire_ramp(heat),
            (in.flags & FLAG_PLASMA) != 0u,
        );
        let env_fade = smoothstep(0.0, 0.04, in.age_norm) * (1.0 - smoothstep(0.58, 1.0, in.age_norm));
        let fire_density = smoothstep(0.03, 0.42, heat + mask * 0.18);
        let alpha = clamp(mask * fire_density * env_fade * in.alpha * soft_fade, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        return vec4f(ramp * in.color, alpha);
    }

    if ((in.flags & FLAG_FLARE_BLACK_BG) != 0u) {
        // Procedural RendStar 4-rayed star + exponential core + soft radial window.
        let p = in.uv * 2.0 - 1.0;
        let r2 = dot(p, p);
        let core = exp(-r2 / 0.015);
        let ax = abs(p.x);
        let ay = abs(p.y);
        let ray_x = exp(-ay * 18.0) * exp(-ax * 2.6);
        let ray_y = exp(-ax * 18.0) * exp(-ay * 2.6);
        let star = max(ray_x, ray_y) * 0.80;
        let flare_shape = (core + star) * radial_mask;
        let env_fade = 1.0 - smoothstep(0.52, 1.0, in.age_norm);
        let alpha = clamp(flare_shape * env_fade * in.alpha * soft_fade, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        let flare_hdr = in.color * (0.45 + 1.15 * core + 0.70 * star) * radial_mask;
        return vec4f(flare_hdr, alpha);
    }

    // ElectricArc (`7400_T_EFX_Beam_Electricity_02.png` with continuous scroll gradients).
    let beam_uv = vec2f(fract(scroll_uv.x), clamp(scroll_uv.y, 0.02, 0.98));
    let s = sample_atlas_blended_grad(in, beam_uv, scroll_ddx, scroll_ddy);
    let end_taper = smoothstep(0.0, 0.12, in.uv.x) * smoothstep(1.0, 0.88, in.uv.x);
    let core = line_aa_fw(edge_dist, 0.25, edge_fw);
    let beam_luma = max(s.a, max(s.r, max(s.g, s.b)));
    let arc_mask = max(beam_luma * 0.85, core) * end_taper;
    let env_fade = 1.0 - smoothstep(0.45, 1.0, in.age_norm);
    let alpha = clamp(arc_mask * env_fade * in.alpha, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    let arc_hdr = (s.rgb * 0.9 + vec3f(0.28, 0.88, 1.65) * (beam_luma * 0.6 + core * 1.35))
        * in.color
        * end_taper;
    return vec4f(arc_hdr, alpha);
}
"#;

/// `wgpu 30` HDR billboard and camera-facing ribbon renderer for [`VoyagerVfxSim`].
#[derive(Debug)]
pub struct VoyagerVfxGpu {
    alpha_pipeline: wgpu::RenderPipeline,
    additive_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    view_uniform_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    staging_alpha: Vec<(f32, GpuVfxInstance)>,
    staging_instances: Vec<GpuVfxInstance>,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_size: (u32, u32),
    _textures: Vec<wgpu::Texture>,
    _texture_views: Vec<wgpu::TextureView>,
    _sampler: wgpu::Sampler,
    loaded_png_count: usize,
    last_alpha_count: u32,
    last_additive_count: u32,
}

impl VoyagerVfxGpu {
    /// Load Voyager's 5 VFX PNG textures from `<archive_dir>/scene/textures/` (falling back
    /// cleanly to `1×1` white textures offline) and compile both HDR `Rgba16Float` + `Depth32Float`
    /// billboard/ribbon pipelines (`alpha-blended` and `additive-HDR`) with a `1×1` `Depth32Float`
    /// `1.0` fallback soft-particle depth texture at `@group(0) @binding(7)`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        archive_dir: Option<&Path>,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let mut textures = Vec::with_capacity(VFX_TEXTURE_REL_PATHS.len());
        let mut texture_views = Vec::with_capacity(VFX_TEXTURE_REL_PATHS.len());
        let mut loaded_png_count = 0usize;

        for (slot, rel_path) in VFX_TEXTURE_REL_PATHS.iter().enumerate() {
            // SubUV atlases (slots 0, 1, 2) use mip_level_count = 1 to eliminate cross-cell bleed.
            let max_mips = if slot <= VFX_TEX_EXPLOSION as usize {
                1
            } else {
                u32::MAX
            };
            let (tex, view, loaded_real) =
                load_vfx_texture_or_fallback(device, queue, archive_dir, rel_path, max_mips);
            if loaded_real {
                loaded_png_count += 1;
            }
            textures.push(tex);
            texture_views.push(view);
        }

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Voyager VFX Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let view_uniform_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Voyager VFX View Uniform"),
            contents: bytemuck::bytes_of(&VfxViewUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                cam_pos: [0.0, 0.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (depth_tex, depth_view) = create_vfx_depth_target(device, 1, 1);
        clear_depth_target_to_one(device, queue, &depth_view);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager VFX BindGroupLayout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_bgl_entry(1),
                tex_bgl_entry(2),
                tex_bgl_entry(3),
                tex_bgl_entry(4),
                tex_bgl_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = create_vfx_bind_group(
            device,
            &bind_group_layout,
            &view_uniform_buf,
            &texture_views,
            &sampler,
            &depth_view,
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Voyager VFX WGSL"),
            source: wgpu::ShaderSource::Wgsl(VOYAGER_VFX_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager VFX PipelineLayout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let alpha_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Voyager VFX Alpha Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_vfx"),
                buffers: &[Some(GpuVfxInstance::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_alpha"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let additive_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Voyager VFX Additive HDR Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_vfx"),
                buffers: &[Some(GpuVfxInstance::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_additive"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let instance_capacity = MAX_VFX_PARTICLES;
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voyager VFX Instance Buffer"),
            size: (instance_capacity * std::mem::size_of::<GpuVfxInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            alpha_pipeline,
            additive_pipeline,
            bind_group_layout,
            bind_group,
            view_uniform_buf,
            instance_buf,
            instance_capacity,
            staging_alpha: Vec::with_capacity(512),
            staging_instances: Vec::with_capacity(MAX_VFX_PARTICLES),
            depth_tex,
            depth_view,
            depth_size: (1, 1),
            _textures: textures,
            _texture_views: texture_views,
            _sampler: sampler,
            loaded_png_count,
            last_alpha_count: 0,
            last_additive_count: 0,
        }
    }

    /// Ensure the internal `Depth32Float` soft-particle depth copy target matches `(width, height)`.
    ///
    /// Rebuilds the depth texture and `@group(0)` bind group only when dimensions change, so
    /// steady-state frames incur zero GPU allocations.
    pub fn ensure_depth_target(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.depth_size == (w, h) {
            return;
        }
        let (depth_tex, depth_view) = create_vfx_depth_target(device, w, h);
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.depth_size = (w, h);
        self.bind_group = create_vfx_bind_group(
            device,
            &self.bind_group_layout,
            &self.view_uniform_buf,
            &self._texture_views,
            &self._sampler,
            &self.depth_view,
        );
    }

    /// Copy the scene's `Depth32Float` depth buffer into the VFX soft-particle target with zero
    /// per-frame allocation (call [`Self::ensure_depth_target`] on resize prior to recording).
    pub fn copy_scene_depth(&self, encoder: &mut wgpu::CommandEncoder, src_depth: &wgpu::Texture) {
        let w = src_depth.width();
        let h = src_depth.height();
        if w == 0
            || h == 0
            || self.depth_size != (w, h)
            || src_depth.format() != wgpu::TextureFormat::Depth32Float
        {
            return;
        }
        encoder.copy_texture_to_texture(
            src_depth.as_image_copy(),
            self.depth_tex.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Number of real PNG textures successfully loaded from disk (out of 5).
    #[must_use]
    pub fn loaded_texture_count(&self) -> usize {
        self.loaded_png_count
    }

    /// `(alpha_count, additive_count)` uploaded in the most recent [`Self::upload_and_draw`] call.
    #[must_use]
    pub fn last_instance_counts(&self) -> (u32, u32) {
        (self.last_alpha_count, self.last_additive_count)
    }

    /// Sort alpha smoke back-to-front, pack all live instances from `sim`, upload uniforms &
    /// instance data, and issue alpha-blended + additive-HDR draw calls into `pass`.
    pub fn upload_and_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        view_proj: Mat4,
        cam_pos: Vec3,
        sim: &VoyagerVfxSim,
    ) {
        let uniform = VfxViewUniform {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, sim.sim_time_s()],
        };
        queue.write_buffer(&self.view_uniform_buf, 0, bytemuck::bytes_of(&uniform));

        self.staging_alpha.clear();
        self.staging_instances.clear();

        for p in sim.particles() {
            if p.kind.is_alpha_blended() {
                let d2 = (p.pos - cam_pos).length_squared();
                self.staging_alpha
                    .push((d2, GpuVfxInstance::from_particle(p)));
            }
        }
        self.staging_alpha.sort_by(|a, b| b.0.total_cmp(&a.0));

        let alpha_count = self.staging_alpha.len() as u32;
        for (_, inst) in self.staging_alpha.drain(..) {
            self.staging_instances.push(inst);
        }

        for p in sim.particles() {
            if !p.kind.is_alpha_blended() {
                self.staging_instances
                    .push(GpuVfxInstance::from_particle(p));
            }
        }

        let total_count = self.staging_instances.len() as u32;
        let additive_count = total_count - alpha_count;
        self.last_alpha_count = alpha_count;
        self.last_additive_count = additive_count;

        if total_count == 0 {
            return;
        }

        if self.staging_instances.len() > self.instance_capacity {
            self.instance_capacity = self.staging_instances.len().next_power_of_two().max(256);
            self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Voyager VFX Instance Buffer"),
                size: (self.instance_capacity * std::mem::size_of::<GpuVfxInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&self.staging_instances),
        );

        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.instance_buf.slice(..));

        if alpha_count > 0 {
            pass.set_pipeline(&self.alpha_pipeline);
            pass.draw(0..6, 0..alpha_count);
        }
        if additive_count > 0 {
            pass.set_pipeline(&self.additive_pipeline);
            pass.draw(0..6, alpha_count..total_count);
        }
    }
}

fn create_vfx_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Voyager VFX Scene Depth Copy"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn clear_depth_target_to_one(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    depth_view: &wgpu::TextureView,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Voyager VFX Clear Fallback Depth"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Voyager VFX Clear Fallback Depth Pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit([encoder.finish()]);
}

fn create_vfx_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view_uniform_buf: &wgpu::Buffer,
    texture_views: &[wgpu::TextureView],
    sampler: &wgpu::Sampler,
    depth_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Voyager VFX BindGroup"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: view_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&texture_views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&texture_views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&texture_views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&texture_views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&texture_views[4]),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
        ],
    })
}

#[inline]
const fn tex_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn resolve_vfx_texture_path(archive_dir: &Path, rel_path: &str) -> Option<PathBuf> {
    let candidates = [
        archive_dir.join("scene").join(rel_path),
        archive_dir.join(rel_path),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn load_vfx_texture_or_fallback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    archive_dir: Option<&Path>,
    rel_path: &str,
    max_mips: u32,
) -> (wgpu::Texture, wgpu::TextureView, bool) {
    if let Some(dir) = archive_dir
        && let Some(full_path) = resolve_vfx_texture_path(dir, rel_path)
        && let Ok(img) = image::open(&full_path)
    {
        let rgba = img.to_rgba8();
        let w = rgba.width().max(1);
        let h = rgba.height().max(1);
        let (tex, view) =
            upload_rgba8_mipmapped(device, queue, rel_path, w, h, &rgba.into_raw(), max_mips);
        return (tex, view, true);
    }

    let (tex, view) =
        upload_rgba8_mipmapped(device, queue, rel_path, 1, 1, &[255, 255, 255, 255], 1);
    (tex, view, false)
}

fn upload_rgba8_mipmapped(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    max_mips: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let full_mips = width.max(height).ilog2() + 1;
    let mip_level_count = full_mips.min(max_mips.max(1));
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_buf: Vec<u8> = Vec::new();
    for mip in 0..mip_level_count {
        let data = if mip == 0 { rgba } else { &cur_buf };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_w * 4),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < mip_level_count {
            let (nw, nh, next) = downsample_rgba8_box2x(cur_w, cur_h, data);
            cur_w = nw;
            cur_h = nh;
            cur_buf = next;
        }
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn downsample_rgba8_box2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let p00 = ((sy0 * w + sx0) * 4) as usize;
            let p10 = ((sy0 * w + sx1) * 4) as usize;
            let p01 = ((sy1 * w + sx0) * 4) as usize;
            let p11 = ((sy1 * w + sx1) * 4) as usize;
            let di = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let sum = u32::from(src[p00 + c])
                    + u32::from(src[p10 + c])
                    + u32::from(src[p01 + c])
                    + u32::from(src[p11 + c]);
                dst[di + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

// ============================================================================
// 3. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;
    use std::future::Future;
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread::Thread;

    struct ThreadUnparker(Thread);

    impl Wake for ThreadUnparker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    fn block_on_safe<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let waker = Waker::from(Arc::new(ThreadUnparker(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(val) => return val,
                Poll::Pending => std::thread::park(),
            }
        }
    }

    fn find_voyager_archive_dir() -> Option<PathBuf> {
        let candidates = [
            PathBuf::from("port_mounts/port-archives/voyager-fps"),
            PathBuf::from("../../port_mounts/port-archives/voyager-fps"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("scene/textures").is_dir())
    }

    #[test]
    fn flamethrower_wall_collision_deflects_and_spawns_capped_ground_patches() {
        let mut sim = VoyagerVfxSim::new();
        let muzzle = Vec3::new(0.0, 1.5, 0.0);
        let aim = Vec3::NEG_Z;

        sim.spawn_flamethrower_burst(muzzle, aim, 0.05);
        assert!(sim.particle_count() >= 5);

        // Verify flamethrower particles emit within the 14° cone (~7° half-angle) around `aim`
        // at ~23 m/s.
        let mut saw_flame = false;
        let mut saw_spark = false;
        for p in sim.particles() {
            if p.kind == VfxKind::FlamePlume {
                saw_flame = true;
                let speed = p.vel.length();
                assert!(
                    (19.5..=26.5).contains(&speed),
                    "unexpected flame plume speed: {speed}"
                );
                let cos_ang = p.vel.normalize().dot(aim).clamp(-1.0, 1.0);
                let ang_deg = cos_ang.acos().to_degrees();
                assert!(
                    ang_deg <= 7.5,
                    "flame plume exceeded 14° cone (half-angle {ang_deg:.2}°)"
                );
                assert!(
                    (0.65..=1.05).contains(&p.growth_rate),
                    "flamethrower FlamePlume growth_rate should be moderate (0.65..1.05), got {}",
                    p.growth_rate
                );
            } else if p.kind == VfxKind::SparkEmber {
                saw_spark = true;
            }
        }
        assert!(saw_flame && saw_spark);

        // Synthetic wall plane at z = -3.0 with normal +Z.
        let wall_z = -3.0_f32;
        let wall_raycast = |pos: Vec3, dir: Vec3, max_dist: f32| -> Option<(f32, Vec3)> {
            if dir.z < -1e-4 && pos.z >= wall_z {
                let t = (wall_z - pos.z) / dir.z;
                if t >= 0.0 && t <= max_dist {
                    return Some((t, Vec3::Z));
                }
            }
            None
        };

        // Step long enough for ~23 m/s plumes to impact the z = -3.0 wall (~0.13s).
        for _ in 0..16 {
            sim.step(0.016, wall_raycast);
        }

        assert!(
            !sim.ground_fire_patches().is_empty(),
            "FlamePlume wall impacts should spawn GroundFirePatch emitters"
        );
        for patch in sim.ground_fire_patches() {
            assert!((patch.normal - Vec3::Z).length() < 1e-4);
            assert!((patch.pos.z - wall_z).abs() < 0.1);
            assert!(patch.remaining_s > 0.0);
        }

        // Verify exact slide/deflection formula (`vel_t * 0.82`, `vel_n * -0.15`) on a known hit.
        let mut exact_sim = VoyagerVfxSim::new();
        exact_sim.push_particle(VfxParticle {
            kind: VfxKind::SparkEmber,
            pos: Vec3::new(0.0, 1.0, -2.9),
            vel: Vec3::new(10.0, 0.0, -20.0),
            end_pos: Vec3::ZERO,
            size: 0.1,
            growth_rate: 0.0,
            age_s: 0.0,
            max_age_s: 2.0,
            color: [2.0, 1.0, 0.5],
            alpha: 1.0,
            roll_rad: 0.0,
            spin_rad_s: 0.0,
            is_ribbon: false,
            is_trail: false,
            can_spawn_patch: false,
            is_plasma: false,
        });
        exact_sim.step(0.016, wall_raycast);
        let bounced = exact_sim.particles()[0];
        assert!(
            bounced.vel.z > 0.0 && bounced.vel.z < 4.0,
            "normal velocity should invert gently by -0.15, got {}",
            bounced.vel.z
        );
        assert!(
            bounced.vel.x > 6.5 && bounced.vel.x < 9.0,
            "tangential velocity should slide at ~0.82, got {}",
            bounced.vel.x
        );

        // Stress-test ground fire patch emitter generation & expiration.
        sim.clear();
        sim.spawn_flamethrower_burst(Vec3::new(0.0, 1.5, -2.5), aim, 0.05);
        for _ in 0..5 {
            sim.step(0.02, wall_raycast);
        }
        assert!(!sim.ground_fire_patches().is_empty());
        let patch_lights = sim.dynamic_lights();
        assert!(
            !patch_lights.is_empty(),
            "GroundFirePatch should emit dynamic lights"
        );
        // Advance past particle lifetimes (0.6s) while patch (3.6s) is still alive -> patch must keep emitting flames.
        sim.step(0.75, |_, _, _| None);
        assert!(
            sim.particles()
                .iter()
                .any(|p| p.kind == VfxKind::FlamePlume),
            "active GroundFirePatch should continuously emit fresh FlamePlume particles"
        );
        // Advance past patch lifetime -> everything clears.
        sim.step(4.5, |_, _, _| None);
        assert!(sim.ground_fire_patches().is_empty());

        // Stress-test ground fire patch cap at MAX_GROUND_FIRE_PATCHES (24).
        for k in 0..40 {
            let x = (k as f32) * 1.6;
            sim.spawn_flamethrower_burst(Vec3::new(x, 1.5, -2.8), aim, 0.04);
            sim.step(0.02, wall_raycast);
        }
        assert!(
            sim.ground_fire_patches().len() <= MAX_GROUND_FIRE_PATCHES,
            "patches exceeded cap: {}",
            sim.ground_fire_patches().len()
        );
    }

    #[test]
    fn thermal_buoyancy_lifts_flames_and_smoke_while_gravity_pulls_sparks() {
        let mut sim = VoyagerVfxSim::new();
        sim.spawn_char_burn(Vec3::new(0.0, 1.0, 0.0), 0.05);
        sim.push_particle(VfxParticle {
            kind: VfxKind::SparkEmber,
            pos: Vec3::new(2.0, 5.0, 0.0),
            vel: Vec3::new(4.0, 0.0, 0.0),
            end_pos: Vec3::ZERO,
            size: 0.08,
            growth_rate: 0.0,
            age_s: 0.0,
            max_age_s: 2.0,
            color: [3.0, 1.5, 0.4],
            alpha: 1.0,
            roll_rad: 0.0,
            spin_rad_s: 0.0,
            is_ribbon: false,
            is_trail: false,
            can_spawn_patch: false,
            is_plasma: false,
        });

        let initial_flame_vy: f32 = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::FlamePlume)
            .map(|p| p.vel.y)
            .sum::<f32>();

        for _ in 0..10 {
            sim.step(0.025, |_, _, _| None);
        }

        let after_flame_vy: Vec<f32> = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::FlamePlume)
            .map(|p| p.vel.y)
            .collect();
        assert!(!after_flame_vy.is_empty());
        let avg_after_vy = after_flame_vy.iter().sum::<f32>() / after_flame_vy.len() as f32;
        assert!(
            avg_after_vy > initial_flame_vy * 0.25 && avg_after_vy > 1.5,
            "thermal buoyancy should sustain strong upward flame rise (avg_vy={avg_after_vy})"
        );

        let avg_smoke_vy: f32 = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::SmokePlume)
            .map(|p| p.vel.y)
            .sum::<f32>()
            / sim
                .particles()
                .iter()
                .filter(|p| p.kind == VfxKind::SmokePlume)
                .count()
                .max(1) as f32;
        assert!(
            avg_smoke_vy > 0.5,
            "thermal buoyancy should keep SmokePlume rising"
        );

        let spark = sim
            .particles()
            .iter()
            .find(|p| p.kind == VfxKind::SparkEmber && p.pos.x >= 2.0)
            .expect("horizontal spark should still be alive");
        assert!(
            spark.vel.y < -1.5,
            "gravity should pull SparkEmber downward, got vel.y={}",
            spark.vel.y
        );
    }

    #[test]
    fn explosion_electric_arc_destructible_smoke_ribbon_and_dynamic_lights() {
        let mut sim = VoyagerVfxSim::new();

        // Pyro explosion: 10 overlapping smaller lobes + SmokePlume + SparkEmber + 1 ShockwaveRing.
        sim.spawn_explosion(Vec3::new(0.0, 1.0, -5.0), 3.0, false);
        let pyro_lobes: Vec<&VfxParticle> = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::PyroExplosion)
            .collect();
        assert_eq!(
            pyro_lobes.len(),
            10,
            "expected 10 overlapping pyro explosion lobes"
        );
        for lobe in &pyro_lobes {
            assert!(
                (3.0 * 0.25..=3.0 * 0.45).contains(&lobe.size),
                "unexpected lobe size {}",
                lobe.size
            );
            assert!((lobe.growth_rate - 3.0 * 0.42).abs() < 1e-4);
            let inst = GpuVfxInstance::from_particle(lobe);
            assert_eq!(inst.meta[3] & VFX_FLAG_PLASMA, 0);
        }
        assert_eq!(
            sim.particles()
                .iter()
                .filter(|p| p.kind == VfxKind::ShockwaveRing)
                .count(),
            1,
            "spawn_explosion must emit 1 ShockwaveRing"
        );
        assert!(
            sim.particles()
                .iter()
                .any(|p| p.kind == VfxKind::SmokePlume)
        );
        assert!(
            sim.particles()
                .iter()
                .any(|p| p.kind == VfxKind::SparkEmber)
        );

        // Plasma explosion sets VFX_FLAG_PLASMA on plasma lobes.
        sim.spawn_explosion(Vec3::new(6.0, 1.0, -5.0), 2.5, true);
        let plasma_lobe = sim
            .particles()
            .iter()
            .find(|p| p.kind == VfxKind::PyroExplosion && p.is_plasma)
            .expect("plasma explosion should spawn plasma PyroExplosion lobes");
        assert_ne!(
            GpuVfxInstance::from_particle(plasma_lobe).meta[3] & VFX_FLAG_PLASMA,
            0
        );

        // Electric arc with jittered multi-segment ribbon chain.
        let arc_start = Vec3::new(-2.0, 1.5, 0.0);
        let arc_end = Vec3::new(-2.0, 2.0, -8.0);
        sim.spawn_electric_arc(arc_start, arc_end, 1.2);
        let arc_segs: Vec<&VfxParticle> = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::ElectricArc && p.is_ribbon)
            .collect();
        assert!(
            arc_segs.len() >= 6,
            "electric arc should generate multi-segment ribbon chain"
        );
        assert!(arc_segs.iter().any(|s| s.pos == arc_start));
        assert!(arc_segs.iter().any(|s| s.end_pos == arc_end));

        // Destructible smoke + ribbon trail.
        sim.spawn_destructible_smoke(Vec3::new(3.0, 1.2, -3.0));
        sim.spawn_ribbon_trail(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, -2.5),
            [1.8, 0.9, 0.2],
            0.12,
            0.25,
        );
        assert!(sim.particles().iter().any(|p| p.is_trail && p.is_ribbon));

        let lights = sim.dynamic_lights();
        assert!(
            lights.len() >= 3,
            "expected explosion + arc pulses, got {}",
            lights.len()
        );
        assert!(lights.iter().any(|l| l.color[0] > l.color[2])); // pyro orange
        assert!(lights.iter().any(|l| l.color[2] > l.color[0])); // plasma / electric cyan-blue

        // Verify flickering across small dt.
        let intensities_before: Vec<f32> = lights.iter().map(|l| l.intensity).collect();
        sim.step(0.03, |_, _, _| None);
        let lights_after = sim.dynamic_lights();
        assert!(!lights_after.is_empty());
        assert_ne!(
            intensities_before[0], lights_after[0].intensity,
            "lights should decay and flicker smoothly over time"
        );

        // Stepping past all lifetimes expires everything cleanly.
        sim.step(4.0, |_, _, _| None);
        assert_eq!(sim.particle_count(), 0);
        assert!(sim.dynamic_lights().is_empty());
    }

    #[test]
    fn gpu_renderer_validates_on_wgpu_hdr_and_depth() {
        assert_eq!(std::mem::size_of::<GpuVfxInstance>(), 64);
        assert_eq!(std::mem::size_of::<VfxViewUniform>(), 80);

        let instance = wgpu::Instance::default();
        let Some(adapter) = block_on_safe(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok() else {
            return;
        };
        let Ok((device, queue)) = block_on_safe(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Voyager VFX Test Device"),
            ..Default::default()
        })) else {
            return;
        };

        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let archive_dir = find_voyager_archive_dir();

        // Validate both offline fallback and (when present) real PNG archive loading.
        let mut gpu_offline = VoyagerVfxGpu::new(&device, &queue, None, hdr_format, depth_format);
        assert_eq!(gpu_offline.loaded_texture_count(), 0);

        let mut gpu_archive = archive_dir.as_deref().map(|dir| {
            let loaded = VoyagerVfxGpu::new(&device, &queue, Some(dir), hdr_format, depth_format);
            assert_eq!(loaded.loaded_texture_count(), 5);
            loaded
        });

        let mut sim = VoyagerVfxSim::new();
        sim.spawn_flamethrower_burst(Vec3::new(0.0, 1.5, 0.0), Vec3::NEG_Z, 0.04);
        sim.spawn_explosion(Vec3::new(2.0, 1.2, -6.0), 2.5, false);
        sim.spawn_electric_arc(Vec3::new(-1.0, 1.5, -1.0), Vec3::new(-1.0, 1.8, -7.0), 1.0);
        sim.spawn_ribbon_trail(
            Vec3::new(1.0, 1.6, -1.0),
            Vec3::new(1.0, 1.6, -4.0),
            [0.3, 1.2, 2.8],
            0.1,
            0.3,
        );
        sim.step(0.03, |_, _, _| None);

        let hdr_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Test HDR Target"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: hdr_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let depth_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Test Depth Target"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: depth_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let cam_pos = Vec3::new(0.0, 1.7, 2.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.06, 320.0)
            * Mat4::from_translation(-cam_pos);

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager VFX Validation Pass"),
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
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            gpu_offline.upload_and_draw(&device, &queue, &mut pass, view_proj, cam_pos, &sim);
        }
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            block_on_safe(guard.pop()).is_none(),
            "VoyagerVfxGpu offline draw should produce zero wgpu validation errors"
        );
        let (alpha_n, add_n) = gpu_offline.last_instance_counts();
        assert!(
            alpha_n > 0 && add_n > 0,
            "expected both alpha & additive draws"
        );

        if let Some(ref mut gpu) = gpu_archive {
            let guard2 = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder2 = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder2.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Voyager VFX Archive Pass"),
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
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                gpu.upload_and_draw(&device, &queue, &mut pass, view_proj, cam_pos, &sim);
            }
            queue.submit([encoder2.finish()]);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                block_on_safe(guard2.pop()).is_none(),
                "VoyagerVfxGpu archive draw should produce zero wgpu validation errors"
            );
            let (a2, ad2) = gpu.last_instance_counts();
            assert_eq!((a2, ad2), (alpha_n, add_n));
        }
    }

    #[test]
    fn muzzle_flash_bullet_impact_shockwave_ring_and_flamethrower_rate_parity() {
        let mut sim = VoyagerVfxSim::new();

        // 1. Muzzle flash: procedural 4-point star SparkEmber + compact FlamePlume burst.
        sim.spawn_muzzle_flash(
            Vec3::new(0.0, 1.4, -0.5),
            Vec3::NEG_Z,
            [1.4, 0.7, 0.25],
            1.1,
        );
        assert!(
            sim.particles()
                .iter()
                .any(|p| p.kind == VfxKind::SparkEmber && p.vel == Vec3::ZERO),
            "muzzle flash should spawn stationary procedural 4-point star glints"
        );
        assert!(
            sim.particles()
                .iter()
                .any(|p| p.kind == VfxKind::FlamePlume && !p.can_spawn_patch),
            "muzzle flash should spawn compact FlamePlume burst"
        );
        assert!(!sim.dynamic_lights().is_empty());

        // 2. Bullet impacts (metal vs non-metal).
        sim.clear();
        sim.spawn_bullet_impact(Vec3::new(1.0, 1.2, -4.0), [1.5, 0.85, 0.3], true);
        let metal_sparks = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::SparkEmber)
            .count();
        let metal_smoke = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::SmokePlume)
            .count();
        assert!(metal_sparks >= 10 && metal_smoke >= 2);

        sim.clear();
        sim.spawn_bullet_impact(Vec3::new(2.0, 0.5, -4.0), [0.9, 0.75, 0.55], false);
        let nonmetal_sparks = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::SparkEmber)
            .count();
        let nonmetal_smoke = sim
            .particles()
            .iter()
            .filter(|p| p.kind == VfxKind::SmokePlume)
            .count();
        assert!(nonmetal_sparks < metal_sparks && nonmetal_smoke >= 4);

        // 3. ShockwaveRing billboard spawns, flags VFX_FLAG_SHOCKWAVE, expands, and expires.
        sim.clear();
        sim.spawn_shockwave_ring(Vec3::new(0.0, 0.1, -6.0), 4.0, [2.2, 1.0, 0.3]);
        assert_eq!(sim.particle_count(), 1);
        let ring0 = sim.particles()[0];
        assert_eq!(ring0.kind, VfxKind::ShockwaveRing);
        assert!(!ring0.is_ribbon);
        assert!(!ring0.kind.is_alpha_blended());
        let inst = GpuVfxInstance::from_particle(&ring0);
        assert_ne!(inst.meta[3] & VFX_FLAG_SHOCKWAVE, 0);
        assert_eq!(inst.meta[3] & VFX_FLAG_RIBBON, 0);
        sim.step(0.15, |_, _, _| None);
        assert!(
            sim.particles()[0].size > ring0.size,
            "ShockwaveRing should expand smoothly over time"
        );
        sim.step(1.0, |_, _, _| None);
        assert_eq!(sim.particle_count(), 0);

        // 4. Flamethrower dt accumulation parity between 60 Hz and 120 Hz.
        let mut sim_60 = VoyagerVfxSim::new();
        for _ in 0..30 {
            sim_60.spawn_flamethrower_burst(Vec3::ZERO, Vec3::NEG_Z, 1.0 / 60.0);
        }
        let mut sim_120 = VoyagerVfxSim::new();
        for _ in 0..60 {
            sim_120.spawn_flamethrower_burst(Vec3::ZERO, Vec3::NEG_Z, 1.0 / 120.0);
        }
        let diff = sim_60.particle_count().abs_diff(sim_120.particle_count());
        assert!(
            diff <= 2,
            "60 Hz ({}) vs 120 Hz ({}) flamethrower emission should match closely",
            sim_60.particle_count(),
            sim_120.particle_count()
        );
    }

    #[test]
    fn ensure_depth_target_and_copy_scene_depth_validate_without_errors() {
        let instance = wgpu::Instance::default();
        let Some(adapter) = block_on_safe(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok() else {
            return;
        };
        let Ok((device, queue)) = block_on_safe(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Voyager VFX Soft Depth Test Device"),
            ..Default::default()
        })) else {
            return;
        };

        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let mut gpu = VoyagerVfxGpu::new(&device, &queue, None, hdr_format, depth_format);

        // Resize to 64x64, verify idempotent call, resize to 96x48, then back to 64x64.
        gpu.ensure_depth_target(&device, 64, 64);
        gpu.ensure_depth_target(&device, 64, 64);
        assert_eq!(gpu.depth_size, (64, 64));
        gpu.ensure_depth_target(&device, 96, 48);
        assert_eq!(gpu.depth_size, (96, 48));
        gpu.ensure_depth_target(&device, 64, 64);
        assert_eq!(gpu.depth_size, (64, 64));

        let hdr_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Soft Depth HDR"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: hdr_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Soft Depth Scene Depth"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let scene_depth_view = scene_depth_tex.create_view(&Default::default());

        let mut sim = VoyagerVfxSim::new();
        sim.spawn_flamethrower_burst(Vec3::new(0.0, 1.5, 0.0), Vec3::NEG_Z, 0.04);
        sim.spawn_explosion(Vec3::new(2.0, 1.2, -5.0), 2.5, true);
        sim.spawn_muzzle_flash(
            Vec3::new(-0.5, 1.5, -1.0),
            Vec3::NEG_Z,
            [1.5, 0.9, 0.3],
            1.0,
        );
        sim.spawn_bullet_impact(Vec3::new(1.2, 1.0, -3.5), [1.8, 1.0, 0.4], true);
        sim.spawn_shockwave_ring(Vec3::new(0.0, 0.5, -4.0), 3.0, [0.4, 1.6, 3.2]);
        sim.spawn_electric_arc(Vec3::new(-1.5, 1.4, -1.0), Vec3::new(-1.5, 1.8, -6.0), 1.0);
        sim.step(0.02, |_, _, _| None);

        let cam_pos = Vec3::new(0.0, 1.7, 2.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.06, 320.0)
            * Mat4::from_translation(-cam_pos);

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());

        // Populate scene depth first (simulating opaque pass clearing/writing depth).
        {
            let _opaque_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mock Opaque Depth Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.85),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }

        // Copy scene depth into VFX soft-particle target outside the render pass.
        gpu.copy_scene_depth(&mut encoder, &scene_depth_tex);

        {
            let mut vfx_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager VFX Soft Depth Pass"),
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
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            gpu.upload_and_draw(&device, &queue, &mut vfx_pass, view_proj, cam_pos, &sim);
        }

        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            block_on_safe(guard.pop()).is_none(),
            "ensure_depth_target + copy_scene_depth + upload_and_draw should produce zero wgpu validation errors"
        );
        let (alpha_n, add_n) = gpu.last_instance_counts();
        assert!(alpha_n > 0 && add_n > 0);
    }
}
