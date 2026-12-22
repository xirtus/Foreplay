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
use bytemuck::{Pod, Zeroable};

use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuBufferPool, copy_mapped_pod_into, create_compute_bgl,
    create_compute_pipelines, map_and_wait_read_buffers,
};
use crate::sexos_gpu::{Aabb3, TlasBlasCache};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};

pub use crate::continuum::{
    ContinuumFluxBridge, ContinuumStatelessPass, continuum_to_flux_particle,
    flux_to_continuum_particle,
};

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

        self.particles
            .resize(self.particles.len() + to_spawn, template);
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

    /// Execute one simulation step on the GPU via [`WGSL_FLUX_SWARM_STEP`] when a live
    /// `wgpu::Device` is available (updating `self.particles` via explicit readback when
    /// `readback == true`), falling back gracefully to [`Self::step`] when headless.
    pub fn step_gpu(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt_secs: f32,
        forces: &[AnalyticForceField],
        floor_y: Option<f32>,
        bounce_restitution: f32,
        readback: bool,
    ) -> Result<FluxSwarmGpuReceipt, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            let cpu = self.step(dt_secs, forces, floor_y, bounce_restitution);
            return Ok(FluxSwarmGpuReceipt {
                step: cpu,
                alive_indices: (0..self.particles.len() as u32).collect(),
                indirect_args: FluxIndirectArgs {
                    vertex_count: 6,
                    instance_count: self.particles.len() as u32,
                    first_vertex: 0,
                    first_instance: 0,
                },
                used_hardware_gpu: false,
            });
        };

        let mut runner = FluxSwarmGpuRunner::new(device, None);
        let out = runner.run(
            device,
            queue,
            &self.particles,
            dt_secs,
            forces,
            floor_y,
            bounce_restitution,
            readback,
        )?;
        let spawned = std::mem::take(&mut self.spawned_since_last_step);
        let mut step = out.step;
        step.spawned = spawned;
        step.vram_bytes = self.vram_bytes();
        if readback {
            let prev_len = self.particles.len();
            self.particles = out
                .alive_indices
                .iter()
                .filter_map(|&idx| out.particles.get(idx as usize).copied())
                .collect();
            step.expired_compacted = prev_len.saturating_sub(self.particles.len());
            step.active_particles = self.particles.len();
        }
        Ok(FluxSwarmGpuReceipt {
            step,
            alive_indices: out.alive_indices,
            indirect_args: out.indirect_args,
            used_hardware_gpu: true,
        })
    }
}

// ============================================================================
// GPU FluxSwarm Compute Shader (`WGSL_FLUX_SWARM_STEP`) & Runner
// ============================================================================

/// 16-byte GPU indirect draw arguments (`wgpu::util::DrawIndirectArgs` ABI) for `FluxSwarm`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct FluxIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct FluxSwarmUniforms {
    /// `[dt_secs, bounce_restitution, floor_y, has_floor (1.0 or 0.0)]`.
    params: [f32; 4],
    /// `[particle_count, force_count, vertices_per_particle, dt_ms]`.
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuAnalyticForceField {
    /// `x` = kind (`0=Gravity, 1=RadialBlast, 2=Vortex, 3=Curl, 4=LinearDrag`), `yzw` = vec3 param.
    kind_vec: [f32; 4],
    /// Extra scalar parameters `[a, b, 0, 0]`.
    scalars: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct FluxGpuCounters {
    collisions_resolved: u32,
    expired_compacted: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Output of running [`WGSL_FLUX_SWARM_STEP`] on GPU (or CPU fallback).
#[derive(Clone, Debug, PartialEq)]
pub struct FluxSwarmGpuOutput {
    pub particles: Vec<FluxParticle32>,
    pub alive_indices: Vec<u32>,
    pub indirect_args: FluxIndirectArgs,
    pub step: FluxSwarmStepReceipt,
    pub used_hardware_gpu: bool,
}

/// Receipt returned by [`FluxSwarmEngine::step_gpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct FluxSwarmGpuReceipt {
    pub step: FluxSwarmStepReceipt,
    pub alive_indices: Vec<u32>,
    pub indirect_args: FluxIndirectArgs,
    pub used_hardware_gpu: bool,
}

fn pack_forces(forces: &[AnalyticForceField]) -> Vec<GpuAnalyticForceField> {
    if forces.is_empty() {
        return vec![GpuAnalyticForceField::default()];
    }
    forces
        .iter()
        .map(|f| match *f {
            AnalyticForceField::Gravity(g) => GpuAnalyticForceField {
                kind_vec: [0.0, g.x, g.y, g.z],
                scalars: [0.0; 4],
            },
            AnalyticForceField::RadialBlast {
                center,
                strength,
                radius,
            } => GpuAnalyticForceField {
                kind_vec: [1.0, center.x, center.y, center.z],
                scalars: [strength, radius, 0.0, 0.0],
            },
            AnalyticForceField::Vortex {
                axis_origin,
                swirl,
                lift,
            } => GpuAnalyticForceField {
                kind_vec: [2.0, axis_origin.x, axis_origin.y, axis_origin.z],
                scalars: [swirl, lift, 0.0, 0.0],
            },
            AnalyticForceField::AnalyticCurlTurbulence {
                frequency,
                amplitude,
            } => GpuAnalyticForceField {
                kind_vec: [3.0, 0.0, 0.0, 0.0],
                scalars: [frequency, amplitude, 0.0, 0.0],
            },
            AnalyticForceField::LinearDrag(coeff) => GpuAnalyticForceField {
                kind_vec: [4.0, 0.0, 0.0, 0.0],
                scalars: [coeff, 0.0, 0.0, 0.0],
            },
        })
        .collect()
}

/// Live `wgpu` WGSL compute shader (`@workgroup_size(64, 1, 1)`) stepping [`FluxParticle32`]
/// pools 100% on GPU with zero `u16`/`i16` WGSL extension dependencies.
pub const WGSL_FLUX_SWARM_STEP: &str = r#"
struct FluxSwarmUniforms {
    params: vec4<f32>,
    counts: vec4<u32>,
};

struct GpuAnalyticForceField {
    kind_vec: vec4<f32>,
    scalars: vec4<f32>,
};

struct FluxParticleWords {
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    w4: u32,
    w5: u32,
    w6: u32,
    w7: u32,
};

struct FluxIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct FluxGpuCountersAtomic {
    collisions_resolved: atomic<u32>,
    expired_compacted: atomic<u32>,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> u_cfg: FluxSwarmUniforms;
@group(0) @binding(1) var<storage, read> forces: array<GpuAnalyticForceField>;
@group(0) @binding(2) var<storage, read_write> particles: array<FluxParticleWords>;
@group(0) @binding(3) var<storage, read_write> alive_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect: FluxIndirectArgsAtomic;
@group(0) @binding(5) var<storage, read_write> counters: FluxGpuCountersAtomic;

const FLAG_COLLIDED: u32 = 4096u; // 1u << 12u

fn eval_force(f: GpuAnalyticForceField, pos: vec3<f32>, vel: vec3<f32>) -> vec3<f32> {
    let kind = u32(f.kind_vec.x + 0.5);
    if kind == 0u {
        return f.kind_vec.yzw;
    } else if kind == 1u {
        let radius = f.scalars.y;
        if radius <= 1e-6 {
            return vec3<f32>(0.0);
        }
        let delta = pos - f.kind_vec.yzw;
        let dist_sq = dot(delta, delta);
        if dist_sq >= radius * radius {
            return vec3<f32>(0.0);
        }
        let dist = sqrt(dist_sq);
        let falloff = 1.0 - (dist / radius);
        let dir = select(vec3<f32>(0.0, 1.0, 0.0), delta / dist, dist > 1e-6);
        return dir * (f.scalars.x * falloff);
    } else if kind == 2u {
        let rel = pos - f.kind_vec.yzw;
        let radial_sq = rel.x * rel.x + rel.z * rel.z;
        let inv_r = inverseSqrt(radial_sq + 0.25);
        let tangent = vec3<f32>(-rel.z * inv_r, 0.0, rel.x * inv_r);
        return tangent * f.scalars.x + vec3<f32>(0.0, f.scalars.y, 0.0);
    } else if kind == 3u {
        let p = pos * f.scalars.x;
        let sx = sin(p.x);
        let cx = cos(p.x);
        let sy = sin(p.y);
        let cy = cos(p.y);
        let sz = sin(p.z);
        let cz = cos(p.z);
        return vec3<f32>(-sy - cz, -sz - cx, -sx - cy) * f.scalars.y;
    } else {
        return -vel * max(f.scalars.x, 0.0);
    }
}

fn quantize_vel_i16(v: f32) -> u32 {
    let q = clamp(i32(round(v * 100.0)), -32768, 32767);
    return u32(q) & 0xFFFFu;
}

@compute @workgroup_size(64, 1, 1)
fn cs_flux_swarm_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u_cfg.counts.x {
        return;
    }

    var pw = particles[idx];
    let age_ms = (pw.w4 >> 16u) & 0xFFFFu;
    let life_ms = pw.w5 & 0xFFFFu;
    let dt_ms = u_cfg.counts.w;
    let next_age = min(age_ms + dt_ms, 65535u);

    if life_ms == 0u || age_ms >= life_ms || next_age >= life_ms {
        pw.w4 = (pw.w4 & 0xFFFFu) | (life_ms << 16u);
        particles[idx] = pw;
        atomicAdd(&counters.expired_compacted, 1u);
        return;
    }

    let pos = vec3<f32>(bitcast<f32>(pw.w0), bitcast<f32>(pw.w1), bitcast<f32>(pw.w2));
    let vx_q = extractBits(i32(pw.w3), 0u, 16u);
    let vy_q = extractBits(i32(pw.w3), 16u, 16u);
    let vz_q = extractBits(i32(pw.w4), 0u, 16u);
    var vel = vec3<f32>(f32(vx_q), f32(vy_q), f32(vz_q)) * 0.01;

    let dt = u_cfg.params.x;
    let restitution = u_cfg.params.y;
    let floor_y = u_cfg.params.z;
    let has_floor = u_cfg.params.w > 0.5;

    var accel = vec3<f32>(0.0);
    let force_count = u_cfg.counts.y;
    for (var fi = 0u; fi < force_count; fi = fi + 1u) {
        accel += eval_force(forces[fi], pos, vel);
    }

    vel += accel * dt;
    var next_pos = pos + vel * dt;
    var flags_emitter = (pw.w6 >> 16u) & 0xFFFFu;

    if has_floor && next_pos.y < floor_y {
        next_pos.y = floor_y;
        if vel.y < 0.0 {
            vel.y = -vel.y * restitution;
        }
        flags_emitter = flags_emitter | FLAG_COLLIDED;
        atomicAdd(&counters.collisions_resolved, 1u);
    }

    pw.w0 = bitcast<u32>(next_pos.x);
    pw.w1 = bitcast<u32>(next_pos.y);
    pw.w2 = bitcast<u32>(next_pos.z);

    let qx = quantize_vel_i16(vel.x);
    let qy = quantize_vel_i16(vel.y);
    let qz = quantize_vel_i16(vel.z);

    pw.w3 = qx | (qy << 16u);
    pw.w4 = qz | (next_age << 16u);
    pw.w6 = (pw.w6 & 0xFFFFu) | (flags_emitter << 16u);
    particles[idx] = pw;

    let slot = atomicAdd(&indirect.instance_count, 1u);
    alive_indices[slot] = idx;
}
"#;

/// Zero-alloc cached GPU runner for [`WGSL_FLUX_SWARM_STEP`].
#[derive(Debug)]
pub struct FluxSwarmGpuRunner {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    has_dispatched: bool,
}

impl FluxSwarmGpuRunner {
    /// Create a cached GPU compute runner for `FluxSwarm`.
    #[must_use]
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "flux_swarm_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let pipe = create_compute_pipelines(
            device,
            "wgsl_flux_swarm_step",
            WGSL_FLUX_SWARM_STEP,
            &bgl,
            &["cs_flux_swarm_step"],
            cache,
        )
        .pop()
        .expect("cs_flux_swarm_step");
        Self {
            bgl,
            pipe,
            pool: GpuBufferPool::new(),
            has_dispatched: false,
        }
    }

    /// Dispatch [`WGSL_FLUX_SWARM_STEP`] on GPU. When `readback` is `false`, performs zero CPU
    /// mapping stalls and keeps particles resident on GPU (`flx_p`, `flx_alive`, `flx_ind`).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &[FluxParticle32],
        dt_secs: f32,
        forces: &[AnalyticForceField],
        floor_y: Option<f32>,
        bounce_restitution: f32,
        readback: bool,
    ) -> Result<FluxSwarmGpuOutput, RenderHardwareError> {
        let start = Instant::now();
        let count = particles.len();
        if count == 0 {
            return Ok(FluxSwarmGpuOutput {
                particles: Vec::new(),
                alive_indices: Vec::new(),
                indirect_args: FluxIndirectArgs {
                    vertex_count: 6,
                    instance_count: 0,
                    first_vertex: 0,
                    first_instance: 0,
                },
                step: FluxSwarmStepReceipt {
                    elapsed_us: start.elapsed().as_micros() as u64,
                    ..FluxSwarmStepReceipt::default()
                },
                used_hardware_gpu: true,
            });
        }

        let dt = dt_secs.max(0.0);
        let dt_ms = (dt * 1000.0).round().clamp(0.0, f32::from(u16::MAX)) as u32;
        let uniforms = FluxSwarmUniforms {
            params: [
                dt,
                bounce_restitution.clamp(0.0, 1.0),
                floor_y.unwrap_or(0.0),
                if floor_y.is_some() { 1.0 } else { 0.0 },
            ],
            counts: [count as u32, forces.len() as u32, 6, dt_ms],
        };
        let gpu_forces = pack_forces(forces);
        let init_indirect = FluxIndirectArgs {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };

        let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let p_bytes = (count * FLUX_PARTICLE_STRIDE_BYTES) as u64;
        let alive_bytes = (count * std::mem::size_of::<u32>()) as u64;
        let ind_bytes = std::mem::size_of::<FluxIndirectArgs>() as u64;
        let cnt_bytes = std::mem::size_of::<FluxGpuCounters>() as u64;

        self.pool.write_pod(
            device,
            queue,
            "flx_u",
            &uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "flx_f",
            &gpu_forces,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool
            .write_slice(device, queue, "flx_p", particles, rw_src);
        self.pool.ensure_storage(
            device,
            "flx_alive",
            alive_bytes.max(16),
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.write_pod(
            device,
            queue,
            "flx_ind",
            &init_indirect,
            rw_src | wgpu::BufferUsages::INDIRECT,
        );
        self.pool.write_pod(
            device,
            queue,
            "flx_cnt",
            &FluxGpuCounters::default(),
            rw_src,
        );

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "flx_bg",
            &self.bgl,
            &["flx_u", "flx_f", "flx_p", "flx_alive", "flx_ind", "flx_cnt"],
        );

        let wg = (count as u32).div_ceil(64);
        let mut enc = ComputeEncoderHelper::new(device, "flux_swarm_enc");
        enc.dispatch(
            "cs_flux_swarm_step",
            &self.pipe,
            self.pool.bind_group("flx_bg"),
            [wg, 1, 1],
        );

        if readback {
            self.pool
                .ensure_readback(device, "flx_rb_p", p_bytes.max(16));
            self.pool
                .ensure_readback(device, "flx_rb_alive", alive_bytes.max(16));
            self.pool.ensure_readback(device, "flx_rb_ind", ind_bytes);
            self.pool.ensure_readback(device, "flx_rb_cnt", cnt_bytes);
            enc.copy_buf(
                self.pool.buffer("flx_p"),
                self.pool.buffer("flx_rb_p"),
                p_bytes,
            );
            enc.copy_buf(
                self.pool.buffer("flx_alive"),
                self.pool.buffer("flx_rb_alive"),
                alive_bytes,
            );
            enc.copy_buf(
                self.pool.buffer("flx_ind"),
                self.pool.buffer("flx_rb_ind"),
                ind_bytes,
            );
            enc.copy_buf(
                self.pool.buffer("flx_cnt"),
                self.pool.buffer("flx_rb_cnt"),
                cnt_bytes,
            );
        }
        enc.submit(queue);
        self.has_dispatched = true;

        if !readback {
            return Ok(FluxSwarmGpuOutput {
                particles: Vec::new(),
                alive_indices: Vec::new(),
                indirect_args: init_indirect,
                step: FluxSwarmStepReceipt {
                    active_particles: count,
                    spawned: 0,
                    expired_compacted: 0,
                    collisions_resolved: 0,
                    draw_calls_issued: 1,
                    vram_bytes: p_bytes as usize,
                    elapsed_us: start.elapsed().as_micros() as u64,
                },
                used_hardware_gpu: true,
            });
        }

        let (rb_p, rb_alive, rb_ind, rb_cnt) = (
            self.pool.buffer("flx_rb_p"),
            self.pool.buffer("flx_rb_alive"),
            self.pool.buffer("flx_rb_ind"),
            self.pool.buffer("flx_rb_cnt"),
        );
        map_and_wait_read_buffers(device, &[rb_p, rb_alive, rb_ind, rb_cnt])?;

        let mut out_particles: Vec<FluxParticle32> = Vec::new();
        let mut all_alive: Vec<u32> = Vec::new();
        let mut ind_vec: Vec<FluxIndirectArgs> = Vec::new();
        let mut cnt_vec: Vec<FluxGpuCounters> = Vec::new();
        copy_mapped_pod_into(rb_p, count, &mut out_particles)?;
        copy_mapped_pod_into(rb_alive, count, &mut all_alive)?;
        copy_mapped_pod_into(rb_ind, 1, &mut ind_vec)?;
        copy_mapped_pod_into(rb_cnt, 1, &mut cnt_vec)?;

        let indirect_args = ind_vec[0];
        let alive_count = (indirect_args.instance_count as usize).min(count);
        all_alive.truncate(alive_count);
        let counters = cnt_vec[0];

        Ok(FluxSwarmGpuOutput {
            particles: out_particles,
            alive_indices: all_alive,
            indirect_args,
            step: FluxSwarmStepReceipt {
                active_particles: alive_count,
                spawned: 0,
                expired_compacted: counters.expired_compacted as usize,
                collisions_resolved: counters.collisions_resolved as usize,
                draw_calls_issued: u32::from(alive_count > 0),
                vram_bytes: p_bytes as usize,
                elapsed_us: start.elapsed().as_micros() as u64,
            },
            used_hardware_gpu: true,
        })
    }

    /// Direct read-only access to the GPU-resident particle storage buffer (`flx_p`).
    #[must_use]
    pub fn particle_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("flx_p"))
    }

    /// Direct read-only access to the GPU indirect draw arguments buffer (`flx_ind`).
    #[must_use]
    pub fn indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("flx_ind"))
    }
}

/// Step a slice of [`FluxParticle32`] via [`WGSL_FLUX_SWARM_STEP`] on GPU, falling back
/// cleanly to [`FluxSwarmEngine::step`] when headless.
pub fn step_flux_swarm_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    particles: &[FluxParticle32],
    dt_secs: f32,
    forces: &[AnalyticForceField],
    floor_y: Option<f32>,
    bounce_restitution: f32,
    readback: bool,
) -> Result<FluxSwarmGpuOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        let mut engine = FluxSwarmEngine::with_capacity(particles.len());
        engine.particles = particles.to_vec();
        let step = engine.step(dt_secs, forces, floor_y, bounce_restitution);
        let alive_count = engine.particles.len();
        return Ok(FluxSwarmGpuOutput {
            particles: engine.particles,
            alive_indices: (0..alive_count as u32).collect(),
            indirect_args: FluxIndirectArgs {
                vertex_count: 6,
                instance_count: alive_count as u32,
                first_vertex: 0,
                first_instance: 0,
            },
            step,
            used_hardware_gpu: false,
        });
    };
    FluxSwarmGpuRunner::new(device, None).run(
        device,
        queue,
        particles,
        dt_secs,
        forces,
        floor_y,
        bounce_restitution,
        readback,
    )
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

    #[test]
    fn wgsl_flux_swarm_step_validates_and_matches_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        if let Some(device) = gpu.device() {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("validate_wgsl_flux_swarm_step"),
                source: wgpu::ShaderSource::Wgsl(WGSL_FLUX_SWARM_STEP.into()),
            });
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("validate_cs_flux_swarm_step"),
                layout: None,
                module: &sm,
                entry_point: Some("cs_flux_swarm_step"),
                compilation_options: Default::default(),
                cache: None,
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "WGSL_FLUX_SWARM_STEP failed validation: {err:?}"
            );
        }

        let mut engine = FluxSwarmEngine::with_capacity(256);
        engine.spawn_burst(
            128,
            Vec3::new(0.0, 0.05, 0.0),
            Vec3::new(1.5, -5.0, -0.5),
            1_500,
            0xFF88_22FF,
            3,
        );
        engine.spawn_burst(
            64,
            Vec3::new(1.0, 2.0, 0.5),
            Vec3::new(-0.5, 1.0, 0.5),
            20,
            0x00FF_FFFF,
            4,
        );
        let initial = engine.particles().to_vec();

        let forces = [
            AnalyticForceField::Gravity(Vec3::new(0.0, -9.81, 0.0)),
            AnalyticForceField::RadialBlast {
                center: Vec3::new(0.5, 0.5, 0.0),
                strength: 6.0,
                radius: 4.0,
            },
            AnalyticForceField::Vortex {
                axis_origin: Vec3::ZERO,
                swirl: 3.5,
                lift: 0.4,
            },
            AnalyticForceField::AnalyticCurlTurbulence {
                frequency: 0.8,
                amplitude: 1.5,
            },
            AnalyticForceField::LinearDrag(0.15),
        ];

        let cpu_receipt = engine.step(0.025, &forces, Some(0.0), 0.6);
        let gpu_out =
            step_flux_swarm_gpu(Some(&gpu), &initial, 0.025, &forces, Some(0.0), 0.6, true)
                .expect("GPU flux swarm step");

        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }
        assert_eq!(gpu_out.step.active_particles, cpu_receipt.active_particles);
        assert_eq!(
            gpu_out.step.expired_compacted,
            cpu_receipt.expired_compacted
        );
        assert_eq!(
            gpu_out.step.collisions_resolved,
            cpu_receipt.collisions_resolved
        );
        assert_eq!(
            gpu_out.indirect_args.instance_count as usize,
            cpu_receipt.active_particles
        );

        for (i, &idx) in gpu_out.alive_indices.iter().enumerate() {
            let gp = gpu_out.particles[idx as usize];
            let cp = engine.particles()[i];
            assert!((gp.position() - cp.position()).length() < 5e-3);
            assert!((gp.velocity() - cp.velocity()).length() < 0.05);
            assert_eq!(gp.flags_emitter, cp.flags_emitter);
        }

        // Verify zero-readback GPU-resident path runs cleanly without CPU stall.
        let gpu_no_rb =
            step_flux_swarm_gpu(Some(&gpu), &initial, 0.025, &forces, Some(0.0), 0.6, false)
                .expect("GPU flux swarm no-readback step");
        assert!(gpu_no_rb.particles.is_empty() || !gpu_no_rb.used_hardware_gpu);
    }
}
