// SPDX-License-Identifier: MPL-2.0
//! Elemental & world billboard particle VFX system and `wgpu 30` HDR pass for Oxide.
//!
//! Provides:
//! - [`OxideVfxKind`]: seven elemental and gameplay particle classes (`FireEmber`, `FrostMist`,
//!   `LightningArc`, `PoisonSpores`, `WeaponTracer`, `HitSpark`, `WaterSplash`).
//! - [`OxideVfxSystem`]: fixed-capacity ring-buffer CPU particle pool (`DEFAULT_VFX_CAPACITY = 2048`)
//!   with zero per-frame heap allocations, deterministic PRNG, thermal buoyancy, curl-like swirl
//!   turbulence, exponential drag, and ballistic gravity in Y-up meters.
//! - [`OxideVfxPass`]: `wgpu 30` instanced billboard render pass featuring a self-contained WGSL
//!   shader with soft radial falloff, additive blending, and read-only depth testing
//!   (`CompareFunction::LessEqual`, `depth_write_enabled: false`).

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};
use std::num::NonZeroU64;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::continuum_vfx::spawn_water_splash_burst_at_time;
use foreplay_render::fluid_surface::{FluidSurfaceSample, SampleFluidSurface};

/// Default fixed ring-buffer particle capacity for [`OxideVfxSystem`] and [`OxideVfxPass`].
pub const DEFAULT_VFX_CAPACITY: usize = 2048;

const MAX_SUBSTEP_DT_S: f32 = 0.05;
const MAX_TOTAL_STEP_DT_S: f32 = 30.0;
const MAX_SUBSTEPS_PER_CALL: u32 = 600;
const MIN_PARTICLE_SIZE_M: f32 = 0.01;

/// Elemental, combat, and environmental particle effect classes for Oxide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum OxideVfxKind {
    /// Campfire, standing torch, furnace, and burn status — warm orange-gold rising embers.
    FireEmber = 0,
    /// Ice and chill status — pale cyan drifting crystals.
    FrostMist = 1,
    /// Shock and stun discharge — bright electric-blue crisp flashes.
    LightningArc = 2,
    /// Toxic and venom cloud — emerald-green swirling spores.
    PoisonSpores = 3,
    /// Muzzle flash and bullet/arrow luminous trail.
    WeaponTracer = 4,
    /// Melee, projectile, and ore/timber impact bursts.
    HitSpark = 5,
    /// Pond and ocean footsteps plus fishing ripples.
    WaterSplash = 6,
}

impl OxideVfxKind {
    /// Canonical list of all seven [`OxideVfxKind`] variants.
    pub const ALL: [Self; 7] = [
        Self::FireEmber,
        Self::FrostMist,
        Self::LightningArc,
        Self::PoisonSpores,
        Self::WeaponTracer,
        Self::HitSpark,
        Self::WaterSplash,
    ];

    /// Numeric shader discriminant (`0..7`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Human-readable Oxide effect label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FireEmber => "Fire Ember",
            Self::FrostMist => "Frost Mist",
            Self::LightningArc => "Lightning Arc",
            Self::PoisonSpores => "Poison Spores",
            Self::WeaponTracer => "Weapon Tracer",
            Self::HitSpark => "Hit Spark",
            Self::WaterSplash => "Water Splash",
        }
    }

    /// Whether billboards stretch along their projected velocity vector.
    #[inline]
    #[must_use]
    pub const fn uses_velocity_stretch(self) -> bool {
        matches!(
            self,
            Self::WeaponTracer | Self::HitSpark | Self::LightningArc
        )
    }

    const fn profile(self) -> KindProfile {
        match self {
            Self::FireEmber => KindProfile {
                color_start: [4.60, 1.28, 0.14],
                color_end: [1.35, 0.30, 0.05],
                alpha: 0.92,
                size_range_m: [0.055, 0.125],
                growth_rate_mps: -0.025,
                lifetime_range_s: [0.35, 0.95],
                speed_range_mps: [0.55, 1.75],
                spawn_radius_m: 0.12,
                cone_half_angle_rad: 26.0 * (PI / 180.0),
                accel_y_mps2: 1.85,
                drag: 1.0,
                turbulence: 1.15,
                speed_limit_mps: 10.0,
                spin_range_rad_s: 2.2,
                default_dir: Vec3::Y,
            },
            Self::FrostMist => KindProfile {
                color_start: [0.52, 1.32, 1.98],
                color_end: [0.76, 1.62, 2.30],
                alpha: 0.72,
                size_range_m: [0.10, 0.24],
                growth_rate_mps: 0.08,
                lifetime_range_s: [0.75, 1.45],
                speed_range_mps: [0.25, 0.95],
                spawn_radius_m: 0.24,
                cone_half_angle_rad: PI,
                accel_y_mps2: -0.22,
                drag: 1.8,
                turbulence: 0.55,
                speed_limit_mps: 6.0,
                spin_range_rad_s: 1.4,
                default_dir: Vec3::Y,
            },
            Self::LightningArc => KindProfile {
                color_start: [1.35, 2.15, 4.40],
                color_end: [0.55, 1.40, 3.60],
                alpha: 0.98,
                size_range_m: [0.14, 0.32],
                growth_rate_mps: 0.25,
                lifetime_range_s: [0.08, 0.20],
                speed_range_mps: [2.2, 5.6],
                spawn_radius_m: 0.10,
                cone_half_angle_rad: PI,
                accel_y_mps2: 0.0,
                drag: 0.45,
                turbulence: 2.40,
                speed_limit_mps: 12.0,
                spin_range_rad_s: 8.5,
                default_dir: Vec3::Y,
            },
            Self::PoisonSpores => KindProfile {
                color_start: [0.26, 1.78, 0.42],
                color_end: [0.46, 2.10, 0.30],
                alpha: 0.78,
                size_range_m: [0.075, 0.17],
                growth_rate_mps: 0.045,
                lifetime_range_s: [0.85, 1.60],
                speed_range_mps: [0.32, 1.15],
                spawn_radius_m: 0.22,
                cone_half_angle_rad: 75.0 * (PI / 180.0),
                accel_y_mps2: 0.32,
                drag: 1.35,
                turbulence: 0.90,
                speed_limit_mps: 6.0,
                spin_range_rad_s: 2.0,
                default_dir: Vec3::Y,
            },
            Self::WeaponTracer => KindProfile {
                color_start: [3.20, 2.10, 0.92],
                color_end: [2.40, 1.35, 0.48],
                alpha: 0.98,
                size_range_m: [0.06, 0.12],
                growth_rate_mps: -0.10,
                lifetime_range_s: [0.09, 0.22],
                speed_range_mps: [16.0, 26.0],
                spawn_radius_m: 0.03,
                cone_half_angle_rad: 4.0 * (PI / 180.0),
                accel_y_mps2: -0.80,
                drag: 0.20,
                turbulence: 0.0,
                speed_limit_mps: 32.0,
                spin_range_rad_s: 0.0,
                default_dir: Vec3::NEG_Z,
            },
            Self::HitSpark => KindProfile {
                color_start: [3.00, 1.95, 0.72],
                color_end: [2.05, 0.72, 0.18],
                alpha: 0.96,
                size_range_m: [0.045, 0.095],
                growth_rate_mps: -0.05,
                lifetime_range_s: [0.18, 0.44],
                speed_range_mps: [3.2, 8.6],
                spawn_radius_m: 0.05,
                cone_half_angle_rad: 48.0 * (PI / 180.0),
                accel_y_mps2: -9.8,
                drag: 0.85,
                turbulence: 0.25,
                speed_limit_mps: 14.0,
                spin_range_rad_s: 4.0,
                default_dir: Vec3::Y,
            },
            Self::WaterSplash => KindProfile {
                color_start: [0.62, 1.02, 1.36],
                color_end: [0.92, 1.24, 1.44],
                alpha: 0.76,
                size_range_m: [0.08, 0.24],
                growth_rate_mps: 0.24,
                lifetime_range_s: [0.32, 0.78],
                speed_range_mps: [1.15, 3.25],
                spawn_radius_m: 0.15,
                cone_half_angle_rad: 32.0 * (PI / 180.0),
                accel_y_mps2: -6.2,
                drag: 1.0,
                turbulence: 0.35,
                speed_limit_mps: 10.0,
                spin_range_rad_s: 1.6,
                default_dir: Vec3::Y,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct KindProfile {
    color_start: [f32; 3],
    color_end: [f32; 3],
    alpha: f32,
    size_range_m: [f32; 2],
    growth_rate_mps: f32,
    lifetime_range_s: [f32; 2],
    speed_range_mps: [f32; 2],
    spawn_radius_m: f32,
    cone_half_angle_rad: f32,
    accel_y_mps2: f32,
    drag: f32,
    turbulence: f32,
    speed_limit_mps: f32,
    spin_range_rad_s: f32,
    default_dir: Vec3,
}

/// CPU simulation state for a single particle slot inside [`OxideVfxSystem`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OxideParticle {
    /// Visual & behavioral archetype.
    pub kind: OxideVfxKind,
    /// World-space center position in meters (Y-up).
    pub pos: Vec3,
    /// World-space velocity in meters/second.
    pub vel: Vec3,
    /// Linear HDR RGB tint at spawn.
    pub color_start: [f32; 3],
    /// Linear HDR RGB tint near expiration.
    pub color_end: [f32; 3],
    /// Base opacity multiplier in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Billboard world-space diameter in meters.
    pub size_m: f32,
    /// Rate of size change in meters/second.
    pub growth_rate: f32,
    /// Elapsed particle age in seconds.
    pub age_s: f32,
    /// Total particle lifetime in seconds (`<= 0.0` marks an inactive slot).
    pub max_age_s: f32,
    /// Billboard roll angle around the camera forward axis in radians.
    pub roll_rad: f32,
    /// Angular spin velocity in radians/second.
    pub spin_rad_s: f32,
    /// Deterministic per-particle seed for shader flicker & turbulence phase.
    pub seed: u16,
}

impl OxideParticle {
    /// Inactive sentinel slot stored in the pre-allocated ring buffer.
    pub const DEAD: Self = Self {
        kind: OxideVfxKind::FireEmber,
        pos: Vec3::ZERO,
        vel: Vec3::ZERO,
        color_start: [0.0; 3],
        color_end: [0.0; 3],
        alpha: 0.0,
        size_m: 0.0,
        growth_rate: 0.0,
        age_s: 0.0,
        max_age_s: 0.0,
        roll_rad: 0.0,
        spin_rad_s: 0.0,
        seed: 0,
    };

    /// Returns `true` when this particle slot is currently live.
    #[inline]
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.max_age_s > 0.0 && self.age_s < self.max_age_s
    }

    /// Normalized lifetime progress in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn age_norm(&self) -> f32 {
        if !self.max_age_s.is_finite() || self.max_age_s <= 1e-6 {
            1.0
        } else {
            (self.age_s / self.max_age_s).clamp(0.0, 1.0)
        }
    }

    /// Interpolated linear HDR RGB color at the particle's current [`Self::age_norm`].
    #[inline]
    #[must_use]
    pub fn current_color(&self) -> [f32; 3] {
        let t = self.age_norm();
        [
            lerp_f32(self.color_start[0], self.color_end[0], t),
            lerp_f32(self.color_start[1], self.color_end[1], t),
            lerp_f32(self.color_start[2], self.color_end[2], t),
        ]
    }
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

    #[inline]
    fn range(&mut self, min_val: f32, max_val: f32) -> f32 {
        min_val + (max_val - min_val) * self.next_f32()
    }
}

/// Fixed-capacity CPU particle ring buffer with zero per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct OxideVfxSystem {
    slots: Box<[OxideParticle]>,
    write_cursor: usize,
    active_count: usize,
    sim_time_s: f32,
    rng: SplitMix64,
}

impl Default for OxideVfxSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl OxideVfxSystem {
    /// Allocate a fixed [`DEFAULT_VFX_CAPACITY`] (`2048`) particle ring buffer once.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_VFX_CAPACITY)
    }

    /// Allocate a fixed-capacity particle ring buffer with `capacity.max(1)` slots.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: vec![OxideParticle::DEAD; cap].into_boxed_slice(),
            write_cursor: 0,
            active_count: 0,
            sim_time_s: 0.0,
            rng: SplitMix64(0x517C_C1B7_2722_0A95),
        }
    }

    /// Fixed ring-buffer slot capacity.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently live particles in the ring buffer.
    #[inline]
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Next ring-buffer write index (`0..self.capacity()`).
    #[inline]
    #[must_use]
    pub fn write_cursor(&self) -> usize {
        self.write_cursor
    }

    /// Cumulative elapsed simulation time in seconds.
    #[inline]
    #[must_use]
    pub fn sim_time_s(&self) -> f32 {
        self.sim_time_s
    }

    /// Read-only slice of all ring-buffer slots (including inactive sentinel slots).
    #[inline]
    #[must_use]
    pub fn slots(&self) -> &[OxideParticle] {
        &self.slots
    }

    /// Iterator over all currently live [`OxideParticle`] entries.
    pub fn particles(&self) -> impl Iterator<Item = &OxideParticle> {
        self.slots.iter().filter(|p| p.is_alive())
    }

    /// Spawn a water entry using the shared Continuum emitter and this view's particle pool.
    pub fn emit_surface_entry(&mut self, pos: Vec3, height: f32, flow: Vec3, impact: f32) {
        #[derive(Debug)]
        struct Surface(FluidSurfaceSample);

        impl SampleFluidSurface for Surface {
            fn sample_fluid_surface(&self, _: [f32; 3], _: f32) -> FluidSurfaceSample {
                self.0
            }
        }

        let strength = (impact / 12.0).clamp(0.18, 1.0);
        let surface = Surface(FluidSurfaceSample {
            height,
            flow_velocity: flow.to_array(),
            foam_density: strength,
            ..FluidSurfaceSample::default()
        });
        let count = (10.0 + strength * 32.0) as usize;
        for (i, splash) in
            spawn_water_splash_burst_at_time(&surface, pos.to_array(), self.sim_time_s, count)
                .into_iter()
                .enumerate()
        {
            let [r, g, b, size] = splash.color_size;
            self.spawn_particle(OxideParticle {
                kind: OxideVfxKind::WaterSplash,
                pos: Vec3::from_array(splash.position()),
                vel: Vec3::from_array(splash.velocity()) * (0.60 + strength * 0.40),
                color_start: [r, g, b],
                color_end: [r * 0.46, g * 0.60, b * 0.66],
                alpha: 0.68,
                size_m: size,
                growth_rate: 0.03,
                age_s: 0.0,
                max_age_s: splash.vel_life[3] * 0.63,
                roll_rad: 0.0,
                spin_rad_s: 0.0,
                seed: i as u16,
            });
        }
    }

    /// Reset all particle slots in place with zero heap allocation.
    pub fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            *slot = OxideParticle::DEAD;
        }
        self.write_cursor = 0;
        self.active_count = 0;
    }

    /// Push a custom [`OxideParticle`] directly into the ring buffer, overwriting the oldest slot
    /// when full. Non-finite transforms/sizes are sanitized cleanly.
    pub fn spawn_particle(&mut self, mut particle: OxideParticle) {
        if !particle.pos.is_finite() {
            return;
        }
        if !particle.vel.is_finite() {
            particle.vel = Vec3::ZERO;
        }
        if !particle.max_age_s.is_finite() || particle.max_age_s <= 0.0 {
            return;
        }
        if !particle.age_s.is_finite() || particle.age_s < 0.0 {
            particle.age_s = 0.0;
        }
        if particle.age_s >= particle.max_age_s {
            return;
        }
        particle.size_m = if particle.size_m.is_finite() {
            particle.size_m.max(MIN_PARTICLE_SIZE_M)
        } else {
            0.1
        };
        particle.alpha = if particle.alpha.is_finite() {
            particle.alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        for c in &mut particle.color_start {
            *c = if c.is_finite() { c.max(0.0) } else { 1.0 };
        }
        for c in &mut particle.color_end {
            *c = if c.is_finite() { c.max(0.0) } else { 1.0 };
        }
        self.write_slot(particle);
    }

    /// Emit an instantaneous burst of `count` particles of `kind` at `pos` biased around `dir`.
    pub fn emit_burst(&mut self, kind: OxideVfxKind, pos: Vec3, dir: Vec3, count: u32) {
        if count == 0 || !pos.is_finite() {
            return;
        }
        let profile = kind.profile();
        let axis = sanitize_dir(dir, profile.default_dir);
        for _ in 0..count {
            let p = self.build_particle(kind, &profile, pos, axis);
            self.write_slot(p);
        }
    }

    /// Emit particles continuously at `rate_hz` over `dt` seconds around `pos` using the kind's
    /// default emitter axis. Stateless across emitters (zero per-emitter allocation).
    pub fn emit_continuous(&mut self, kind: OxideVfxKind, pos: Vec3, rate_hz: f32, dt: f32) {
        self.emit_continuous_with_dir(kind, pos, kind.profile().default_dir, rate_hz, dt);
    }

    /// Emit particles continuously at `rate_hz` over `dt` seconds around `pos` biased along `dir`.
    pub fn emit_continuous_with_dir(
        &mut self,
        kind: OxideVfxKind,
        pos: Vec3,
        dir: Vec3,
        rate_hz: f32,
        dt: f32,
    ) {
        if !pos.is_finite()
            || !rate_hz.is_finite()
            || rate_hz <= 0.0
            || !dt.is_finite()
            || dt <= 0.0
        {
            return;
        }
        let clamped_dt = dt.min(0.5);
        let expected = rate_hz * clamped_dt;
        let whole = expected.floor() as u32;
        let frac = expected - whole as f32;
        let extra = u32::from(self.rng.next_f32() < frac);
        let count = whole.saturating_add(extra).min(self.slots.len() as u32);
        if count > 0 {
            self.emit_burst(kind, pos, dir, count);
        }
    }

    /// Advance all active particles by `dt` seconds (integrating buoyancy/gravity, curl-like
    /// swirl turbulence, drag, size growth, spin, and expiring finished lifetimes).
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.min(MAX_TOTAL_STEP_DT_S);
        let substeps = if clamped <= MAX_SUBSTEP_DT_S {
            1
        } else {
            ((clamped / MAX_SUBSTEP_DT_S).ceil() as u32).clamp(1, MAX_SUBSTEPS_PER_CALL)
        };
        let sub_dt = clamped / substeps as f32;

        for _ in 0..substeps {
            self.step_substep(sub_dt);
        }
    }

    fn step_substep(&mut self, dt: f32) {
        self.sim_time_s += dt;
        let t = self.sim_time_s;

        for slot in self.slots.iter_mut() {
            if !slot.is_alive() {
                continue;
            }
            slot.age_s += dt;
            if slot.age_s >= slot.max_age_s {
                *slot = OxideParticle::DEAD;
                self.active_count = self.active_count.saturating_sub(1);
                continue;
            }

            let profile = slot.kind.profile();
            let mut vel = slot.vel;
            vel.y += profile.accel_y_mps2 * dt;

            if profile.turbulence > 0.0 {
                let swirl = analytic_curl_swirl(slot.pos, t, slot.seed);
                vel += swirl * (profile.turbulence * dt);
            }

            let drag_damp = (-profile.drag * dt).exp();
            vel *= drag_damp;

            let speed_sq = vel.length_squared();
            let limit_sq = profile.speed_limit_mps * profile.speed_limit_mps;
            if speed_sq > limit_sq && speed_sq > 1e-8 {
                vel *= profile.speed_limit_mps / speed_sq.sqrt();
            }

            slot.vel = vel;
            slot.pos += vel * dt;
            slot.size_m = (slot.size_m + slot.growth_rate * dt).max(MIN_PARTICLE_SIZE_M);
            slot.roll_rad = (slot.roll_rad + slot.spin_rad_s * dt).rem_euclid(TAU);
        }
    }

    fn write_slot(&mut self, particle: OxideParticle) {
        let len = self.slots.len();
        let idx = self.write_cursor;
        if !self.slots[idx].is_alive() {
            self.active_count += 1;
        }
        self.slots[idx] = particle;
        self.write_cursor = (idx + 1) % len;
    }

    fn build_particle(
        &mut self,
        kind: OxideVfxKind,
        profile: &KindProfile,
        pos: Vec3,
        axis: Vec3,
    ) -> OxideParticle {
        let (right, up) = orthonormal_basis(axis);
        let dir = sample_cone_dir(
            axis,
            right,
            up,
            profile.cone_half_angle_rad,
            self.rng.next_f32(),
            self.rng.next_f32(),
        );
        let offset_dir = sample_sphere_dir(self.rng.next_f32(), self.rng.next_f32());
        let offset_dist = profile.spawn_radius_m * self.rng.next_f32().cbrt();
        let speed = self
            .rng
            .range(profile.speed_range_mps[0], profile.speed_range_mps[1]);
        let size_m = self
            .rng
            .range(profile.size_range_m[0], profile.size_range_m[1]);
        let max_age_s = self
            .rng
            .range(profile.lifetime_range_s[0], profile.lifetime_range_s[1])
            .max(0.02);
        let roll_rad = self.rng.next_f32() * TAU;
        let spin_rad_s = (self.rng.next_f32() * 2.0 - 1.0) * profile.spin_range_rad_s;
        let tint_jitter = self.rng.range(0.86, 1.14);
        let seed = (self.rng.next_u64() & 0xFFFF) as u16;

        OxideParticle {
            kind,
            pos: pos + offset_dir * offset_dist,
            vel: dir * speed,
            color_start: [
                profile.color_start[0] * tint_jitter,
                profile.color_start[1] * tint_jitter,
                profile.color_start[2] * tint_jitter,
            ],
            color_end: profile.color_end,
            alpha: profile.alpha,
            size_m,
            growth_rate: profile.growth_rate_mps,
            age_s: 0.0,
            max_age_s,
            roll_rad,
            spin_rad_s,
            seed,
        }
    }
}

/// GPU-packed 64-byte billboard instance record (`bytemuck::Pod`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuVfxInstance {
    /// `[world_x, world_y, world_z, size_m]`
    pub pos_size: [f32; 4],
    /// `[vel_x, vel_y, vel_z, age_norm]`
    pub vel_age: [f32; 4],
    /// `[color_r, color_g, color_b, alpha]`
    pub color_alpha: [f32; 4],
    /// `[kind_id, rot_u16 | (seed_u16 << 16), stretch_flag, 0]`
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

    /// Convert a live [`OxideParticle`] into a 64-byte [`GpuVfxInstance`].
    #[must_use]
    pub fn from_particle(p: &OxideParticle) -> Self {
        let color = p.current_color();
        let rot_norm = p.roll_rad.rem_euclid(TAU) / TAU;
        let rot_u16 = (rot_norm * 65535.0).round().clamp(0.0, 65535.0) as u32;
        let rot_seed = (rot_u16 & 0xFFFF) | ((u32::from(p.seed)) << 16);
        let stretch_flag = u32::from(p.kind.uses_velocity_stretch());

        Self {
            pos_size: [p.pos.x, p.pos.y, p.pos.z, p.size_m.max(MIN_PARTICLE_SIZE_M)],
            vel_age: [p.vel.x, p.vel.y, p.vel.z, p.age_norm()],
            color_alpha: [color[0], color[1], color[2], p.alpha.clamp(0.0, 1.0)],
            meta: [p.kind.as_u32(), rot_seed, stretch_flag, 0],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct VfxCameraUniform {
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
}

/// Self-contained WGSL instanced billboard shader with soft radial falloff and per-kind shaping.
pub const OXIDE_VFX_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

const KIND_FIRE_EMBER: u32 = 0u;
const KIND_FROST_MIST: u32 = 1u;
const KIND_LIGHTNING_ARC: u32 = 2u;
const KIND_POISON_SPORES: u32 = 3u;
const KIND_WEAPON_TRACER: u32 = 4u;
const KIND_HIT_SPARK: u32 = 5u;
const KIND_WATER_SPLASH: u32 = 6u;

struct VfxCameraUniform {
    view_proj: mat4x4f,
    cam_right: vec4f, // xyz: camera right, w: sim_time_s
    cam_up: vec4f,    // xyz: camera up, w: unused
}

@group(0) @binding(0) var<uniform> cam: VfxCameraUniform;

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
    @location(4) @interpolate(flat) kind: u32,
    @location(5) @interpolate(flat) seed_norm: f32,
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
    let size = max(inst.pos_size.w, 0.01);
    let vel = inst.vel_age.xyz;
    let age_norm = clamp(inst.vel_age.w, 0.0, 1.0);
    let kind = inst.vfx_meta.x;
    let rot_rad = f32(inst.vfx_meta.y & 0xFFFFu) * (TAU / 65535.0);
    let seed_norm = f32(inst.vfx_meta.y >> 16u) * (1.0 / 65535.0);
    let stretched = inst.vfx_meta.z != 0u;

    let cam_r = safe_norm(cam.cam_right.xyz, vec3f(1.0, 0.0, 0.0));
    let cam_u = safe_norm(cam.cam_up.xyz, vec3f(0.0, 1.0, 0.0));
    let cam_fwd = safe_norm(cross(cam_r, cam_u), vec3f(0.0, 0.0, 1.0));

    var world_pos = center;
    let speed = length(vel);
    if (stretched && speed > 0.25) {
        let vel_dir = vel / speed;
        var side = cross(vel_dir, cam_fwd);
        let side_l2 = dot(side, side);
        if (side_l2 < 1e-4) {
            side = cam_r;
        } else {
            side = side * inverseSqrt(side_l2);
        }
        let view_align = abs(dot(vel_dir, cam_fwd));
        let max_stretch = select(3.2, 5.4, kind == KIND_WEAPON_TRACER);
        let stretch = mix(1.0 + min(speed * 0.24, max_stretch), 1.0, view_align * view_align);
        let half_len = size * 0.5 * stretch;
        let half_wid = size * 0.45;
        world_pos = center + vel_dir * (corner.x * half_len) + side * (corner.y * half_wid);
    } else {
        let c = cos(rot_rad);
        let s = sin(rot_rad);
        let right = cam_r * c + cam_u * s;
        let up = -cam_r * s + cam_u * c;
        world_pos = center + (right * corner.x + up * corner.y) * (size * 0.5);
    }

    var out: VertexOut;
    out.clip_pos = cam.view_proj * vec4f(world_pos, 1.0);
    out.uv = corner * 0.5 + 0.5;
    out.color = inst.color_alpha.rgb;
    out.alpha = inst.color_alpha.a;
    out.age_norm = age_norm;
    out.kind = kind;
    out.seed_norm = seed_norm;
    return out;
}

@fragment
fn fs_vfx(in: VertexOut) -> @location(0) vec4f {
    let p = in.uv * 2.0 - 1.0;
    let r2 = dot(p, p);
    let r = sqrt(r2);

    // Soft radial falloff envelope shared across every billboard so quad edges never clip.
    let soft_window = 1.0 - smoothstep(0.32, 0.98, r);
    let radial_gauss = exp(-r2 * 3.6) * soft_window;

    var shape = radial_gauss;
    var intensity = 1.0;
    var age_fade = smoothstep(0.0, 0.08, in.age_norm) * (1.0 - smoothstep(0.48, 1.0, in.age_norm));

    switch (in.kind) {
        case KIND_FIRE_EMBER: {
            let core = exp(-r2 * 9.5) * soft_window;
            let pulse = 0.85 + 0.15 * sin(cam.cam_right.w * 14.0 + in.seed_norm * TAU);
            shape = clamp(core * 0.85 + radial_gauss * 0.65, 0.0, 1.0);
            intensity = (0.75 + 1.35 * core) * pulse;
        }
        case KIND_FROST_MIST: {
            let diamond = exp(-abs(p.x * p.y) * 18.0) * exp(-r2 * 4.5);
            let crystal = (radial_gauss * 0.72 + diamond * 0.45) * soft_window;
            shape = clamp(crystal, 0.0, 1.0);
            intensity = 0.70 + 0.75 * diamond;
        }
        case KIND_LIGHTNING_ARC: {
            let core = exp(-r2 * 16.0);
            let arc_x = exp(-abs(p.y) * 11.0) * exp(-abs(p.x) * 2.6);
            let arc_y = exp(-abs(p.x) * 11.0) * exp(-abs(p.y) * 2.6);
            let flicker = 0.76 + 0.24 * sin(cam.cam_right.w * 52.0 + in.seed_norm * TAU);
            shape = clamp((core + max(arc_x, arc_y) * 0.85) * soft_window, 0.0, 1.0);
            intensity = (1.10 + 1.65 * core) * flicker;
            age_fade = 1.0 - smoothstep(0.28, 1.0, in.age_norm);
        }
        case KIND_POISON_SPORES: {
            let ring_d = (r - 0.46) * 5.2;
            let aura_ring = exp(-(ring_d * ring_d)) * 0.42;
            let swirl = 0.86 + 0.14 * sin(cam.cam_right.w * 7.5 + atan2(p.y, p.x) * 2.0 + in.seed_norm * TAU);
            shape = clamp((radial_gauss * 0.78 + aura_ring) * soft_window, 0.0, 1.0);
            intensity = (0.75 + 0.55 * radial_gauss) * swirl;
        }
        case KIND_WEAPON_TRACER: {
            let streak = exp(-(p.y * p.y * 6.5 + p.x * p.x * 1.45)) * (1.0 - smoothstep(0.70, 1.0, max(abs(p.x), abs(p.y))));
            shape = clamp(streak, 0.0, 1.0);
            intensity = 1.05 + 1.35 * streak;
            age_fade = 1.0 - smoothstep(0.32, 1.0, in.age_norm);
        }
        case KIND_HIT_SPARK: {
            let spark = exp(-(p.y * p.y * 9.0 + p.x * p.x * 2.1)) * soft_window;
            let hot_core = exp(-r2 * 12.0) * soft_window;
            shape = clamp(spark + hot_core * 0.5, 0.0, 1.0);
            intensity = 0.95 + 1.45 * hot_core;
            age_fade = 1.0 - smoothstep(0.35, 1.0, in.age_norm);
        }
        default: {
            // KIND_WATER_SPLASH: soft mist droplet + expanding surface ripple halo.
            let ring_r = mix(0.24, 0.70, in.age_norm);
            let ring_d = (r - ring_r) * 5.8;
            let ripple = exp(-(ring_d * ring_d)) * 0.52;
            shape = clamp((radial_gauss * 0.62 + ripple) * soft_window, 0.0, 1.0);
            intensity = 0.75 + 0.45 * radial_gauss;
        }
    }

    let alpha = clamp(shape * age_fade * in.alpha, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    return vec4f(max(in.color * intensity, vec3f(0.0)), alpha);
}
"#;

/// `wgpu 30` GPU instanced additive billboard render pass for [`OxideVfxSystem`].
#[derive(Debug)]
pub struct OxideVfxPass {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buf: wgpu::Buffer,
    capacity: usize,
    staging: Vec<GpuVfxInstance>,
    last_drawn_count: u32,
}

impl OxideVfxPass {
    /// Compile the self-contained WGSL billboard shader and pre-allocate GPU buffers for
    /// [`DEFAULT_VFX_CAPACITY`] (`2048`) instances with zero per-frame allocations.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        Self::with_capacity(device, color_format, depth_format, DEFAULT_VFX_CAPACITY)
    }

    /// Create an [`OxideVfxPass`] pre-sized for `capacity.max(1)` particle instances.
    #[must_use]
    pub fn with_capacity(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        capacity: usize,
    ) -> Self {
        let cap = capacity.max(1);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Oxide VFX Billboard Shader"),
            source: wgpu::ShaderSource::Wgsl(OXIDE_VFX_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide VFX Camera BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<VfxCameraUniform>() as u64),
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide VFX Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Oxide VFX Additive Billboard Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_vfx"),
                buffers: &[Some(GpuVfxInstance::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_vfx"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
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

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide VFX Camera Uniform"),
            size: size_of::<VfxCameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Oxide VFX Bind Group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });

        let instance_buf = create_instance_buffer(device, cap);

        Self {
            color_format,
            depth_format,
            pipeline,
            camera_buf,
            bind_group,
            instance_buf,
            capacity: cap,
            staging: Vec::with_capacity(cap),
            last_drawn_count: 0,
        }
    }

    /// Render target color format configured for this pass.
    #[inline]
    #[must_use]
    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// Depth attachment format configured for this pass.
    #[inline]
    #[must_use]
    pub fn depth_format(&self) -> wgpu::TextureFormat {
        self.depth_format
    }

    /// Pre-allocated GPU instance buffer capacity.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of particle instances drawn during the most recent [`Self::render`] call.
    #[inline]
    #[must_use]
    pub fn last_drawn_count(&self) -> u32 {
        self.last_drawn_count
    }

    /// Upload live instances from `system` and record an additive depth-tested billboard pass
    /// onto `encoder` targeting `color_view` and `depth_view` (both loaded without clearing).
    ///
    /// Performs zero heap or GPU allocations when `system.active_count() <= self.capacity()`.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        view_proj: Mat4,
        cam_right: Vec3,
        cam_up: Vec3,
        system: &OxideVfxSystem,
    ) {
        self.staging.clear();
        for p in system.particles() {
            self.staging.push(GpuVfxInstance::from_particle(p));
        }

        let count = self.staging.len();
        self.last_drawn_count = count as u32;
        if count == 0 {
            return;
        }

        if count > self.capacity {
            let next_cap = count.next_power_of_two().max(DEFAULT_VFX_CAPACITY);
            self.instance_buf = create_instance_buffer(device, next_cap);
            self.capacity = next_cap;
        }

        let safe_vp = if view_proj.is_finite() {
            view_proj
        } else {
            Mat4::IDENTITY
        };
        let safe_right = sanitize_dir(cam_right, Vec3::X);
        let safe_up = sanitize_dir(cam_up, Vec3::Y);
        let camera_uniform = VfxCameraUniform {
            view_proj: safe_vp.to_cols_array_2d(),
            cam_right: [
                safe_right.x,
                safe_right.y,
                safe_right.z,
                system.sim_time_s(),
            ],
            cam_up: [safe_up.x, safe_up.y, safe_up.z, 0.0],
        };

        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&camera_uniform));
        queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&self.staging));

        let byte_len = (count * size_of::<GpuVfxInstance>()) as u64;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Oxide VFX Billboard Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.instance_buf.slice(0..byte_len));
        pass.draw(0..6, 0..count as u32);
    }
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Oxide VFX Instance Buffer"),
        size: (capacity.max(1) * size_of::<GpuVfxInstance>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn sanitize_dir(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        v.try_normalize().unwrap_or(fallback)
    } else {
        fallback
    }
}

fn orthonormal_basis(axis: Vec3) -> (Vec3, Vec3) {
    let ref_up = if axis.y.abs() > 0.92 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let right = axis.cross(ref_up).normalize_or(Vec3::X);
    let up = right.cross(axis).normalize_or(Vec3::Y);
    (right, up)
}

fn sample_cone_dir(
    axis: Vec3,
    right: Vec3,
    up: Vec3,
    half_angle_rad: f32,
    u0: f32,
    u1: f32,
) -> Vec3 {
    let cos_max = half_angle_rad.clamp(0.0, PI).cos();
    let cos_theta = cos_max + (1.0 - cos_max) * u0.clamp(0.0, 1.0);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = u1 * TAU;
    let (sin_phi, cos_phi) = phi.sin_cos();
    (axis * cos_theta + (right * cos_phi + up * sin_phi) * sin_theta).normalize_or(axis)
}

fn sample_sphere_dir(u0: f32, u1: f32) -> Vec3 {
    let z = u0 * 2.0 - 1.0;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = u1 * TAU;
    let (s, c) = phi.sin_cos();
    Vec3::new(r * c, z, r * s)
}

fn analytic_curl_swirl(pos: Vec3, time_s: f32, seed: u16) -> Vec3 {
    let phase = f32::from(seed) * 0.00073 * TAU;
    let px = pos.x * 1.45 + time_s * 1.35 + phase;
    let py = pos.y * 1.45 - time_s * 0.95;
    let pz = pos.z * 1.45 + time_s * 1.15 - phase;
    Vec3::new(
        (py.sin() - pz.cos()) * 0.707,
        (pz.sin() - px.cos()) * 0.45,
        (px.sin() - py.cos()) * 0.707,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;

    fn make_metal_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Oxide VFX test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize")
    }

    fn readback_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide VFX Readback"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            })
            .expect("device poll should succeed");
        rx.recv()
            .expect("map_async callback should fire")
            .expect("map_async should succeed");
        let view = slice.get_mapped_range().expect("mapped readback buffer");
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * bytes_per_row as usize;
            out.extend_from_slice(&view[start..start + (width * 4) as usize]);
        }
        drop(view);
        readback_buf.unmap();
        out
    }

    #[test]
    fn oxide_vfx_all_kinds_emit_step_and_expire() {
        let mut sys = OxideVfxSystem::new();
        assert_eq!(sys.capacity(), DEFAULT_VFX_CAPACITY);
        assert_eq!(sys.active_count(), 0);

        for (i, &kind) in OxideVfxKind::ALL.iter().enumerate() {
            sys.emit_burst(kind, Vec3::new(i as f32 * 2.0, 1.0, 0.0), Vec3::Y, 12);
        }
        assert_eq!(sys.active_count(), 7 * 12);

        let before: Vec<Vec3> = sys.particles().map(|p| p.pos).collect();
        sys.step(0.05);
        assert_eq!(sys.active_count(), 7 * 12);
        assert!((sys.sim_time_s() - 0.05).abs() < 1e-6);

        let after: Vec<Vec3> = sys.particles().map(|p| p.pos).collect();
        let moved_count = before
            .iter()
            .zip(after.iter())
            .filter(|(a, b)| (**a - **b).length_squared() > 1e-7)
            .count();
        assert_eq!(
            moved_count,
            7 * 12,
            "all emitted particles should advect on step"
        );

        for p in sys.particles() {
            assert!(p.pos.is_finite() && p.vel.is_finite());
            assert!(p.size_m >= MIN_PARTICLE_SIZE_M);
            assert!((0.0..=1.0).contains(&p.age_norm()));
        }

        // Advance well beyond the longest kind lifetime (1.60 s) and verify full expiration.
        sys.step(2.5);
        assert_eq!(sys.active_count(), 0);
        assert_eq!(sys.particles().count(), 0);
    }

    #[test]
    fn oxide_vfx_ring_buffer_wraps_at_fixed_capacity() {
        let mut sys = OxideVfxSystem::new();
        sys.emit_burst(OxideVfxKind::FireEmber, Vec3::ZERO, Vec3::Y, 2048);
        assert_eq!(sys.active_count(), 2048);
        assert_eq!(sys.write_cursor(), 0);

        // Emit 512 more: must overwrite slots 0..512 without growing capacity or count.
        sys.emit_burst(
            OxideVfxKind::FrostMist,
            Vec3::new(5.0, 2.0, 0.0),
            Vec3::Y,
            512,
        );
        assert_eq!(sys.capacity(), 2048);
        assert_eq!(sys.slots().len(), 2048);
        assert_eq!(sys.active_count(), 2048);
        assert_eq!(sys.write_cursor(), 512);

        for slot in &sys.slots()[..512] {
            assert_eq!(slot.kind, OxideVfxKind::FrostMist);
        }
        for slot in &sys.slots()[512..] {
            assert_eq!(slot.kind, OxideVfxKind::FireEmber);
        }

        // Exact slot-order wrap test on small fixed ring buffer.
        let mut small = OxideVfxSystem::with_capacity(8);
        for i in 0..10u32 {
            small.spawn_particle(OxideParticle {
                kind: OxideVfxKind::HitSpark,
                pos: Vec3::new(i as f32, 0.0, 0.0),
                vel: Vec3::ZERO,
                color_start: [1.0; 3],
                color_end: [1.0; 3],
                alpha: 1.0,
                size_m: 0.1,
                growth_rate: 0.0,
                age_s: 0.0,
                max_age_s: 1.0,
                roll_rad: 0.0,
                spin_rad_s: 0.0,
                seed: i as u16,
            });
        }
        assert_eq!(small.active_count(), 8);
        assert_eq!(small.write_cursor(), 2);
        assert_eq!(small.slots()[0].pos.x, 8.0);
        assert_eq!(small.slots()[1].pos.x, 9.0);
        assert_eq!(small.slots()[2].pos.x, 2.0);
    }

    #[test]
    fn oxide_vfx_emit_continuous_and_invalid_input_guards() {
        let mut sys = OxideVfxSystem::new();
        sys.emit_continuous(
            OxideVfxKind::PoisonSpores,
            Vec3::new(1.0, 0.5, -2.0),
            60.0,
            0.5,
        );
        assert_eq!(sys.active_count(), 30);

        // Invalid inputs must never panic or poison buffer state.
        sys.emit_burst(OxideVfxKind::FireEmber, Vec3::NAN, Vec3::Y, 10);
        sys.emit_continuous(OxideVfxKind::FrostMist, Vec3::ZERO, f32::NAN, 0.016);
        sys.emit_continuous(OxideVfxKind::FrostMist, Vec3::ZERO, -5.0, 0.016);
        sys.step(f32::NAN);
        sys.step(-0.1);
        assert_eq!(sys.active_count(), 30);

        sys.clear();
        assert_eq!(sys.active_count(), 0);
        assert_eq!(sys.write_cursor(), 0);
    }

    #[test]
    fn oxide_vfx_gpu_layouts_and_trademark_audit() {
        assert_eq!(size_of::<VfxCameraUniform>(), 96);
        assert_eq!(size_of::<VfxCameraUniform>() % 16, 0);
        assert_eq!(size_of::<GpuVfxInstance>(), 64);
        assert_eq!(size_of::<GpuVfxInstance>() % 16, 0);

        let expected_labels = [
            "Fire Ember",
            "Frost Mist",
            "Lightning Arc",
            "Poison Spores",
            "Weapon Tracer",
            "Hit Spark",
            "Water Splash",
        ];
        for (expected_idx, kind) in OxideVfxKind::ALL.iter().enumerate() {
            assert_eq!(kind.as_u32(), expected_idx as u32);
            assert_eq!(kind.label(), expected_labels[expected_idx]);
        }
    }

    #[test]
    fn oxide_vfx_headless_metal_renders_with_zero_validation_errors() {
        let (device, queue) = make_metal_device();
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let width = 64u32;
        let height = 64u32;

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide VFX Test Depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let eye = Vec3::new(0.0, 1.5, 5.0);
        let focus = Vec3::new(0.0, 1.5, 0.0);
        let view = Mat4::from_translation(-eye);
        let projection = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 200.0);
        let view_proj = projection * view;
        let cam_right = Vec3::X;
        let cam_up = Vec3::Y;

        let mut sys = OxideVfxSystem::new();
        for (i, &kind) in OxideVfxKind::ALL.iter().enumerate() {
            let x = (i as f32 - 3.0) * 0.45;
            sys.emit_burst(kind, Vec3::new(x, 1.5, 0.0), Vec3::new(0.0, 1.0, 0.3), 16);
        }
        sys.step(0.016);

        for color_format in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let mut vfx_pass = OxideVfxPass::new(&device, color_format, depth_format);
            let staging_cap_before = vfx_pass.staging.capacity();

            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Oxide VFX Test Color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&Default::default());

            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Oxide VFX Test Clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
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
            }

            vfx_pass.render(
                &device,
                &queue,
                &mut encoder,
                &color_view,
                &depth_view,
                view_proj,
                cam_right,
                cam_up,
                &sys,
            );
            queue.submit([encoder.finish()]);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });

            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "zero wgpu validation errors expected for {color_format:?}"
            );
            assert_eq!(vfx_pass.last_drawn_count(), 7 * 16);
            assert_eq!(
                vfx_pass.staging.capacity(),
                staging_cap_before,
                "render() must perform zero staging reallocations"
            );

            if color_format == wgpu::TextureFormat::Rgba8Unorm {
                let pixels = readback_rgba8(&device, &queue, &color_tex, width, height);
                let lit_pixels = pixels
                    .chunks_exact(4)
                    .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
                    .count();
                assert!(
                    lit_pixels > 20,
                    "billboards should rasterize visible additive pixels on Metal (got {lit_pixels})"
                );

                // Depth test check (CompareFunction::LessEqual, depth_write_enabled: false):
                // clearing depth to 0.0 must occlude every billboard in front of the camera.
                let guard_occ = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let mut enc_occ = device.create_command_encoder(&Default::default());
                {
                    let _clear_occ = enc_occ.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Oxide VFX Occluded Clear"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &color_view,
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
                }
                vfx_pass.render(
                    &device,
                    &queue,
                    &mut enc_occ,
                    &color_view,
                    &depth_view,
                    view_proj,
                    cam_right,
                    cam_up,
                    &sys,
                );
                queue.submit([enc_occ.finish()]);
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                });
                assert!(pollster::block_on(guard_occ.pop()).is_none());
                let occ_pixels = readback_rgba8(&device, &queue, &color_tex, width, height);
                let occ_lit = occ_pixels
                    .chunks_exact(4)
                    .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
                    .count();
                assert_eq!(
                    occ_lit, 0,
                    "depth buffer cleared to 0.0 must occlude all billboards under LessEqual"
                );
            }
        }

        // Full ring wrap + empty render also produce zero validation errors.
        let mut wrap_pass = OxideVfxPass::new(
            &device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        );
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide VFX Wrap Color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());

        sys.emit_burst(OxideVfxKind::FireEmber, focus, Vec3::Y, 2500);
        assert_eq!(sys.active_count(), DEFAULT_VFX_CAPACITY);

        let guard_wrap = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc_wrap = device.create_command_encoder(&Default::default());
        wrap_pass.render(
            &device,
            &queue,
            &mut enc_wrap,
            &hdr_view,
            &depth_view,
            view_proj,
            cam_right,
            cam_up,
            &sys,
        );
        sys.clear();
        wrap_pass.render(
            &device,
            &queue,
            &mut enc_wrap,
            &hdr_view,
            &depth_view,
            view_proj,
            cam_right,
            cam_up,
            &sys,
        );
        queue.submit([enc_wrap.finish()]);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(pollster::block_on(guard_wrap.pop()).is_none());
        assert_eq!(wrap_pass.last_drawn_count(), 0);
    }
}
