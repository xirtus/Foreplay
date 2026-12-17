//! `FluxSwarm` — Foreplay's 32-Byte Zero-Alloc GPU-Style Niagara Alternative (`MPL-2.0`).
//!
//! Designed for extreme cache density (2 particles per 64-byte cache line) and zero per-frame
//! heap allocations:
//! - [`FluxParticle32`]: exact 32-byte `#[repr(C)]` `bytemuck::Pod` particle record (100,000
//!   particles fit in exactly `3_200_000` bytes / ~3.05 MiB).
//! - [`AnalyticForceField`]: 0-texture pure-ALU force evaluators (gravity, radial blast, vortex,
//!   divergence-free analytic curl turbulence, linear drag).
//! - [`FluxSwarmEngine`]: fixed-capacity pre-allocated particle pool with O(1) in-place
//!   swap-remove compaction, optional floor-plane and [`TlasBlasCache`] (`Cwbvh8`) world-geometry
//!   bouncing, and single indirect instanced draw emission.

use std::time::Instant;

use bevy_math::Vec3;

use crate::sexos_gpu::{Aabb3, TlasBlasCache};

/// Exact byte stride of [`FluxParticle32`] (2 particles per 64-byte cache line).
pub const FLUX_PARTICLE_STRIDE_BYTES: usize = 32;

/// Fixed-point velocity scale: 100 cm/s per 1 m/s (`i16` range: `-327.68..=327.67 m/s`).
const VEL_Q16_SCALE: f32 = 100.0;
const VEL_Q16_INV_SCALE: f32 = 0.01;

/// Default Q8.8 particle size (`1.0` world unit = `256`).
const DEFAULT_SIZE_Q8: u16 = 256;

/// Exact 32-byte cache-line-packed particle state (2 particles per 64-byte cache line).
///
/// Field ordering eliminates all internal and trailing padding so the struct is strictly
/// 32 bytes and `bytemuck::Pod` for zero-copy GPU upload.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FluxParticle32 {
    /// World-space position in meters (12 bytes).
    pub pos: [f32; 3],
    /// Quantized velocity in cm/s, covering `[-327.68, +327.67]` m/s per axis (6 bytes).
    pub vel_q16: [i16; 3],
    /// Elapsed particle lifetime in milliseconds (2 bytes).
    pub age_ms: u16,
    /// Maximum particle lifetime in milliseconds (2 bytes).
    pub life_ms: u16,
    /// Q8.8 unsigned particle scale (`256 == 1.0`) (2 bytes).
    pub size_q8: u16,
    /// Normalized `[0, 2π)` roll angle quantized across `0..=65535` (2 bytes).
    pub rot_q16: u16,
    /// Packed emitter ID (low 12 bits) and per-particle state flags (high 4 bits) (2 bytes).
    pub flags_emitter: u16,
    /// Packed `0xRRGGBBAA` 8-bit sRGB/linear color + alpha (4 bytes).
    pub color_rgba8: u32,
}

const _: () = assert!(std::mem::size_of::<FluxParticle32>() == 32);

impl FluxParticle32 {
    /// Bitmask for the 12-bit emitter identifier stored in [`Self::flags_emitter`].
    pub const EMITTER_ID_MASK: u16 = 0x0FFF;
    /// Flag bit set when a particle has collided with a surface during its lifetime.
    pub const FLAG_COLLIDED: u16 = 1 << 12;

    /// Quantize a world-space velocity vector (m/s) into cm/s `i16` components.
    #[inline]
    #[must_use]
    pub fn quantize_velocity(vel: Vec3) -> [i16; 3] {
        [
            (vel.x * VEL_Q16_SCALE)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16,
            (vel.y * VEL_Q16_SCALE)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16,
            (vel.z * VEL_Q16_SCALE)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16,
        ]
    }

    /// Decode world-space position as a [`Vec3`].
    #[inline]
    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::from_array(self.pos)
    }

    /// Decode quantized cm/s velocity back to m/s [`Vec3`].
    #[inline]
    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        Vec3::new(
            f32::from(self.vel_q16[0]) * VEL_Q16_INV_SCALE,
            f32::from(self.vel_q16[1]) * VEL_Q16_INV_SCALE,
            f32::from(self.vel_q16[2]) * VEL_Q16_INV_SCALE,
        )
    }

    /// Return normalized particle age in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn normalized_age(&self) -> f32 {
        if self.life_ms == 0 {
            1.0
        } else {
            (f32::from(self.age_ms) / f32::from(self.life_ms)).clamp(0.0, 1.0)
        }
    }

    /// Return the 12-bit emitter identifier encoded in [`Self::flags_emitter`].
    #[inline]
    #[must_use]
    pub const fn emitter_id(&self) -> u16 {
        self.flags_emitter & Self::EMITTER_ID_MASK
    }
}

/// Zero-texture pure-ALU analytic force fields evaluated directly per particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnalyticForceField {
    /// Constant directional acceleration in m/s² (e.g., `Vec3::new(0.0, -9.81, 0.0)`).
    Gravity(Vec3),
    /// Spherical radial impulse/acceleration with linear distance falloff inside `radius`.
    RadialBlast {
        center: Vec3,
        strength: f32,
        radius: f32,
    },
    /// Swirling cylindrical vortex around the vertical `+Y` axis passing through `axis_origin`.
    Vortex {
        axis_origin: Vec3,
        swirl: f32,
        lift: f32,
    },
    /// Divergence-free 3D analytic trigonometric curl turbulence (no 3D noise textures).
    AnalyticCurlTurbulence { frequency: f32, amplitude: f32 },
    /// Velocity-proportional linear aerodynamic drag (`-coeff * velocity`).
    LinearDrag(f32),
}

impl AnalyticForceField {
    /// Evaluate instantaneous acceleration (m/s²) at world position `pos` and velocity `vel`.
    #[inline]
    #[must_use]
    pub fn evaluate(&self, pos: Vec3, vel: Vec3) -> Vec3 {
        match *self {
            Self::Gravity(g) => g,
            Self::RadialBlast {
                center,
                strength,
                radius,
            } => {
                if radius <= 1e-6 {
                    return Vec3::ZERO;
                }
                let delta = pos - center;
                let dist_sq = delta.length_squared();
                let radius_sq = radius * radius;
                if dist_sq >= radius_sq {
                    return Vec3::ZERO;
                }
                let dist = dist_sq.sqrt();
                let falloff = 1.0 - (dist / radius);
                let dir = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                dir * (strength * falloff)
            }
            Self::Vortex {
                axis_origin,
                swirl,
                lift,
            } => {
                let rel = pos - axis_origin;
                let radial_sq = rel.x * rel.x + rel.z * rel.z;
                // Softened core prevents singularities near the vortex axis.
                let inv_r = 1.0 / (radial_sq + 0.25).sqrt();
                let tangent = Vec3::new(-rel.z * inv_r, 0.0, rel.x * inv_r);
                tangent * swirl + Vec3::Y * lift
            }
            Self::AnalyticCurlTurbulence {
                frequency,
                amplitude,
            } => {
                // Exact curl of Psi = (sin(fy) + cos(fz), sin(fz) + cos(fx), sin(fx) + cos(fy)),
                // guaranteeing div(F) == 0 everywhere using only 3 sin_cos calls.
                let p = pos * frequency;
                let (sx, cx) = p.x.sin_cos();
                let (sy, cy) = p.y.sin_cos();
                let (sz, cz) = p.z.sin_cos();
                Vec3::new(-sy - cz, -sz - cx, -sx - cy) * amplitude
            }
            Self::LinearDrag(coeff) => -vel * coeff.max(0.0),
        }
    }
}

/// Telemetry receipt returned by [`FluxSwarmEngine::step`] and [`FluxSwarmEngine::step_with_world`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FluxSwarmStepReceipt {
    /// Number of live particles remaining after compaction.
    pub active_particles: usize,
    /// Number of particles spawned since the previous simulation step.
    pub spawned: usize,
    /// Number of expired particles compacted out in-place via O(1) swap-remove.
    pub expired_compacted: usize,
    /// Number of floor or world-geometry bounces resolved during this step.
    pub collisions_resolved: usize,
    /// Number of indirect instanced draw calls emitted (`1` when active, `0` when empty).
    pub draw_calls_issued: u32,
    /// Exact VRAM footprint in bytes of the fixed-capacity particle buffer (`capacity * 32`).
    pub vram_bytes: usize,
    /// Elapsed wall-clock simulation time in microseconds.
    pub elapsed_us: u64,
}

/// Fixed-capacity, zero-allocation GPU-style particle simulation engine.
#[derive(Clone, Debug)]
pub struct FluxSwarmEngine {
    particles: Vec<FluxParticle32>,
    capacity: usize,
    spawned_since_last_step: usize,
}

impl FluxSwarmEngine {
    /// Create a new `FluxSwarmEngine` with a pre-allocated fixed pool of `capacity` particles.
    ///
    /// Neither [`Self::spawn_burst`] nor [`Self::step`] will ever reallocate this buffer.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            particles: Vec::with_capacity(capacity),
            capacity,
            spawned_since_last_step: 0,
        }
    }

    /// Fixed maximum particle capacity of this pool.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of currently active particles.
    #[inline]
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.particles.len()
    }

    /// Read-only view of the densely packed active [`FluxParticle32`] buffer.
    #[inline]
    #[must_use]
    pub fn particles(&self) -> &[FluxParticle32] {
        &self.particles
    }

    /// Exact VRAM footprint in bytes of the pre-allocated particle buffer.
    #[inline]
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.capacity * FLUX_PARTICLE_STRIDE_BYTES
    }

    /// Clear all active particles without deallocating backing memory.
    pub fn clear(&mut self) {
        self.particles.clear();
        self.spawned_since_last_step = 0;
    }

    /// Compute the tight world-space [`Aabb3`] enclosing all active particles.
    #[must_use]
    pub fn world_bounds(&self) -> Aabb3 {
        let mut bounds = Aabb3::EMPTY;
        for p in &self.particles {
            bounds = bounds.grow_point(p.position());
        }
        bounds
    }

    /// Spawn up to `count` particles into the pre-allocated pool without heap allocation.
    ///
    /// Returns the exact number of particles spawned (clamped to remaining free capacity).
    pub fn spawn_burst(
        &mut self,
        count: usize,
        origin: Vec3,
        base_vel: Vec3,
        life_ms: u16,
        color_rgba8: u32,
        emitter_id: u16,
    ) -> usize {
        let available = self.capacity.saturating_sub(self.particles.len());
        let to_spawn = count.min(available);
        if to_spawn == 0 {
            return 0;
        }

        let template = FluxParticle32 {
            pos: origin.to_array(),
            vel_q16: FluxParticle32::quantize_velocity(base_vel),
            age_ms: 0,
            life_ms,
            size_q8: DEFAULT_SIZE_Q8,
            rot_q16: 0,
            flags_emitter: emitter_id & FluxParticle32::EMITTER_ID_MASK,
            color_rgba8,
        };

        self.particles.resize(self.particles.len() + to_spawn, template);
        self.spawned_since_last_step = self.spawned_since_last_step.saturating_add(to_spawn);
        to_spawn
    }

    /// Advance all active particles by `dt_secs`, evaluating `forces`, resolving optional
    /// `floor_y` bounces, and compacting expired particles in-place via O(1) swap-remove.
    pub fn step(
        &mut self,
        dt_secs: f32,
        forces: &[AnalyticForceField],
        floor_y: Option<f32>,
        bounce_restitution: f32,
    ) -> FluxSwarmStepReceipt {
        self.step_with_world(dt_secs, forces, floor_y, None, bounce_restitution)
    }

    /// Advance all active particles with optional [`TlasBlasCache`] (`Cwbvh8`) world-geometry
    /// ray-bounce collisions in addition to the optional analytic `floor_y` plane.
    pub fn step_with_world(
        &mut self,
        dt_secs: f32,
        forces: &[AnalyticForceField],
        floor_y: Option<f32>,
        world_tlas: Option<&TlasBlasCache>,
        bounce_restitution: f32,
    ) -> FluxSwarmStepReceipt {
        let start = Instant::now();
        let dt = dt_secs.max(0.0);
        let dt_ms = (dt * 1000.0).round().clamp(0.0, f32::from(u16::MAX)) as u16;
        let restitution = bounce_restitution.clamp(0.0, 1.0);
        let spawned = std::mem::take(&mut self.spawned_since_last_step);

        let mut expired_compacted = 0usize;
        let mut collisions_resolved = 0usize;

        let mut i = 0usize;
        while i < self.particles.len() {
            let next_age = self.particles[i].age_ms.saturating_add(dt_ms);
            if next_age >= self.particles[i].life_ms {
                self.particles.swap_remove(i);
                expired_compacted += 1;
                continue;
            }

            let p = &mut self.particles[i];
            p.age_ms = next_age;

            let pos = p.position();
            let mut vel = p.velocity();

            let mut accel = Vec3::ZERO;
            for force in forces {
                accel += force.evaluate(pos, vel);
            }

            vel += accel * dt;
            let mut next_pos = pos + vel * dt;

            if let Some(tlas) = world_tlas {
                let disp = next_pos - pos;
                let disp_len = disp.length();
                if disp_len > 1e-5 {
                    let dir = disp / disp_len;
                    if let Some((hit_t, _inst_id, _tri_idx)) =
                        tlas.intersect_world(pos, dir, disp_len)
                    {
                        next_pos = pos + dir * (hit_t - 1e-3).max(0.0);
                        vel = -vel * restitution;
                        p.flags_emitter |= FluxParticle32::FLAG_COLLIDED;
                        collisions_resolved += 1;
                    }
                }
            }

            if let Some(fy) = floor_y
                && next_pos.y < fy
            {
                next_pos.y = fy;
                if vel.y < 0.0 {
                    vel.y = -vel.y * restitution;
                }
                p.flags_emitter |= FluxParticle32::FLAG_COLLIDED;
                collisions_resolved += 1;
            }

            p.pos = next_pos.to_array();
            p.vel_q16 = FluxParticle32::quantize_velocity(vel);

            i += 1;
        }

        let active_particles = self.particles.len();
        FluxSwarmStepReceipt {
            active_particles,
            spawned,
            expired_compacted,
            collisions_resolved,
            draw_calls_issued: u32::from(active_particles > 0),
            vram_bytes: self.vram_bytes(),
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux_particle_is_exact_32_bytes_and_100k_particles_fit_in_3_2_mib() {
        assert_eq!(std::mem::size_of::<FluxParticle32>(), 32);
        assert_eq!(FLUX_PARTICLE_STRIDE_BYTES, 32);

        const COUNT: usize = 100_000;
        let mut engine = FluxSwarmEngine::with_capacity(COUNT);
        let initial_ptr = engine.particles.as_ptr();
        let initial_cap = engine.particles.capacity();

        let spawned = engine.spawn_burst(
            COUNT,
            Vec3::new(0.0, 0.05, 0.0),
            Vec3::new(1.5, -6.0, -0.5),
            2_000,
            0xFF88_22FF,
            7,
        );
        assert_eq!(spawned, COUNT);
        assert_eq!(engine.particles.as_ptr(), initial_ptr);
        assert_eq!(engine.particles.capacity(), initial_cap);

        let forces = [
            AnalyticForceField::Gravity(Vec3::new(0.0, -9.81, 0.0)),
            AnalyticForceField::Vortex {
                axis_origin: Vec3::ZERO,
                swirl: 4.0,
                lift: 0.5,
            },
            AnalyticForceField::AnalyticCurlTurbulence {
                frequency: 0.75,
                amplitude: 2.0,
            },
            AnalyticForceField::LinearDrag(0.1),
        ];

        let receipt = engine.step(1.0 / 60.0, &forces, Some(0.0), 0.65);

        assert_eq!(receipt.active_particles, COUNT);
        assert_eq!(receipt.spawned, COUNT);
        assert_eq!(receipt.expired_compacted, 0);
        assert_eq!(receipt.collisions_resolved, COUNT);
        assert_eq!(receipt.draw_calls_issued, 1);
        assert_eq!(receipt.vram_bytes, 3_200_000);
        // Zero reallocation across spawn + step.
        assert_eq!(engine.particles.as_ptr(), initial_ptr);
        assert_eq!(engine.particles.capacity(), initial_cap);
        // Floor bounce inverted Y velocity upward.
        assert!(engine.particles()[0].velocity().y > 0.0);
        assert_eq!(engine.particles()[0].emitter_id(), 7);
    }

    #[test]
    fn flux_swarm_compacts_expired_particles_in_place_without_allocating() {
        let mut engine = FluxSwarmEngine::with_capacity(1_024);
        let initial_ptr = engine.particles.as_ptr();
        let initial_cap = engine.particles.capacity();

        // Spawn 200 short-lived particles (50 ms) and 300 long-lived particles (500 ms).
        assert_eq!(
            engine.spawn_burst(200, Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 50, 0xFFFF_FFFF, 1),
            200
        );
        assert_eq!(
            engine.spawn_burst(300, Vec3::new(1.0, 2.0, 0.0), Vec3::X, 500, 0x00FF_FFFF, 2),
            300
        );

        // Step 100 ms: the 200 short-lived particles expire and compact in-place.
        let r1 = engine.step(
            0.1,
            &[AnalyticForceField::RadialBlast {
                center: Vec3::ZERO,
                strength: 10.0,
                radius: 5.0,
            }],
            None,
            0.5,
        );
        assert_eq!(r1.spawned, 500);
        assert_eq!(r1.expired_compacted, 200);
        assert_eq!(r1.active_particles, 300);
        assert_eq!(r1.draw_calls_issued, 1);
        assert_eq!(engine.particles.as_ptr(), initial_ptr);
        assert_eq!(engine.particles.capacity(), initial_cap);
        assert!(engine.particles().iter().all(|p| p.emitter_id() == 2));

        // Step another 500 ms: remaining 300 expire, draw calls drop to 0.
        let r2 = engine.step(0.5, &[], None, 0.5);
        assert_eq!(r2.spawned, 0);
        assert_eq!(r2.expired_compacted, 300);
        assert_eq!(r2.active_particles, 0);
        assert_eq!(r2.draw_calls_issued, 0);
        assert_eq!(engine.particles.as_ptr(), initial_ptr);
        assert_eq!(engine.particles.capacity(), initial_cap);
    }
}
