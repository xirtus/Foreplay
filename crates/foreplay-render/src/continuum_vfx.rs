// SPDX-License-Identifier: MPL-2.0
//! Convergence Niagara-Superior GPU Continuum & VFX Compute Engine (`MPL-2.0`).
//!
//! Unified GPU compute particle simulation coupled directly to [`SampleFluidSurface`],
//! combining:
//! - Compact 48-byte, 16-byte-aligned [`GpuContinuumParticle`] layout (`100,000` live particles
//!   in `4.8 MB` VRAM).
//! - Analytical 3D divergence-free curl-noise turbulence (`∇ · (∇ × Ψ) ≡ 0`).
//! - Analytical SDF sphere collision bounce + ground-plane restitution/friction + fluid-surface
//!   splash/flow coupling.
//! - GPU atomic alive-particle compaction into [`ContinuumIndirectArgs`] (`16 B` `draw_indirect`
//!   buffer) so dead particles incur zero vertex shader invocations.
//! - Bit-aligned CPU reference ([`step_continuum_particles_cpu`]) and live `wgpu 30` Metal/Vulkan
//!   compute dispatcher ([`step_continuum_particles_gpu`]).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::fluid_surface::{FluidSurfaceSample, SampleFluidSurface};
use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuBufferPool, copy_mapped_pod_into, create_compute_bgl,
    create_compute_pipelines, f16_bits_to_f32, f32_to_f16_bits, map_and_wait_read_buffers,
};
use crate::{RenderHardwareError, WgpuRenderDevice};

/// Byte stride of a single [`GpuContinuumParticle`] (`48 B`, 16-byte aligned).
pub const CONTINUUM_PARTICLE_BYTES: usize = 48;

/// VRAM footprint for `100,000` live continuum particles (`4,800,000 B` = `4.8 MB`).
pub const CONTINUUM_100K_VRAM_BYTES: usize = 100_000 * CONTINUUM_PARTICLE_BYTES;

/// Default vertices per particle billboard instance (two-triangle quad = 6 vertices).
pub const DEFAULT_VERTICES_PER_PARTICLE: u32 = 6;

/// Compute shader workgroup size (`@workgroup_size(64, 1, 1)`).
pub const CONTINUUM_WORKGROUP_SIZE: u32 = 64;

// ============================================================================
// 1. GPU-Packed Particle, Config, Uniforms & Indirect Draw Structures
// ============================================================================

/// 48-byte, 16-byte-aligned GPU continuum particle (`100,000` particles = `4.8 MB` VRAM).
///
/// A particle is alive iff `vel_life[3] > 0.0 && pos_age[3] < vel_life[3]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuContinuumParticle {
    /// `xyz` = world-space position (m), `w` = elapsed age (s).
    pub pos_age: [f32; 4],
    /// `xyz` = world-space velocity (m/s), `w` = maximum lifetime (s; `<= 0.0` means dead).
    pub vel_life: [f32; 4],
    /// `rgb` = linear emissive/albedo color, `w` = billboard size/radius (m).
    pub color_size: [f32; 4],
}

impl GpuContinuumParticle {
    /// Construct a live continuum particle with initial position, velocity, lifetime, color, and size.
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        velocity: [f32; 3],
        lifetime: f32,
        color_rgb: [f32; 3],
        size: f32,
    ) -> Self {
        Self {
            pos_age: [position[0], position[1], position[2], 0.0],
            vel_life: [velocity[0], velocity[1], velocity[2], lifetime],
            color_size: [color_rgb[0], color_rgb[1], color_rgb[2], size],
        }
    }

    /// Construct a dead / inactive particle slot.
    #[must_use]
    pub const fn dead() -> Self {
        Self {
            pos_age: [0.0, 0.0, 0.0, 0.0],
            vel_life: [0.0, 0.0, 0.0, 0.0],
            color_size: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Returns `true` if the particle is currently alive (`lifetime > 0.0 && age < lifetime`).
    #[inline]
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.vel_life[3] > 0.0 && self.pos_age[3] < self.vel_life[3]
    }

    /// World-space position `[x, y, z]` in meters.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        [self.pos_age[0], self.pos_age[1], self.pos_age[2]]
    }

    /// World-space velocity `[vx, vy, vz]` in m/s.
    #[inline]
    #[must_use]
    pub const fn velocity(&self) -> [f32; 3] {
        [self.vel_life[0], self.vel_life[1], self.vel_life[2]]
    }

    /// Elapsed age in seconds.
    #[inline]
    #[must_use]
    pub const fn age(&self) -> f32 {
        self.pos_age[3]
    }

    /// Maximum lifetime in seconds.
    #[inline]
    #[must_use]
    pub const fn lifetime(&self) -> f32 {
        self.vel_life[3]
    }

    /// Billboard radius/size in meters.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> f32 {
        self.color_size[3]
    }
}

/// 16-byte GPU indirect draw arguments (`wgpu::util::DrawIndirectArgs` ABI) populated
/// atomically on the GPU so dead particles cost zero vertex invocations.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ContinuumIndirectArgs {
    /// Vertices drawn per alive particle instance (default `6` for a billboard quad).
    pub vertex_count: u32,
    /// Alive particle count atomically incremented on GPU during the compute step.
    pub instance_count: u32,
    /// First vertex offset (`0`).
    pub first_vertex: u32,
    /// First instance offset (`0`).
    pub first_instance: u32,
}

impl ContinuumIndirectArgs {
    /// Initialize cleared indirect draw arguments ready for a compute dispatch.
    #[must_use]
    pub const fn cleared(vertices_per_particle: u32) -> Self {
        Self {
            vertex_count: vertices_per_particle,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        }
    }
}

/// Simulation parameters for the unified GPU continuum VFX compute pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuumEmitterConfig {
    /// Constant gravitational acceleration `[gx, gy, gz]` in m/s² (default `[0.0, -9.81, 0.0]`).
    pub gravity: [f32; 3],
    /// Linear aerodynamic drag coefficient in `1/s` (default `0.35`).
    pub drag: f32,
    /// Amplitude of 3D divergence-free curl-noise turbulence in m/s² (default `1.8`).
    pub curl_amplitude: f32,
    /// Spatial frequency of 3D curl noise in rad/m (default `0.65`).
    pub curl_frequency: f32,
    /// Ground plane Y elevation in meters for bounce collisions (default `0.0`).
    pub floor_y: f32,
    /// Restitution `[0.0, 1.0]` applied on floor, SDF, and water collisions (default `0.45`).
    pub bounce_restitution: f32,
    /// Tangential surface friction `[0.0, 1.0]` applied on collisions (default `0.25`).
    pub bounce_friction: f32,
    /// Coupled fluid surface elevation in meters (set below `floor_y - 100.0` to disable).
    pub water_surface_y: f32,
    /// Horizontal fluid surface flow velocity `[vx, vz]` in m/s coupled into splashing particles.
    pub water_flow_xz: [f32; 2],
    /// Upward splash impulse (m/s) imparted when descending particles strike `water_surface_y`.
    pub water_splash_boost: f32,
    /// Analytical SDF sphere obstacle center in world meters.
    pub sdf_sphere_center: [f32; 3],
    /// Analytical SDF sphere obstacle radius in meters (`<= 0.0` disables sphere collision).
    pub sdf_sphere_radius: f32,
    /// Vertices per billboard instance written into [`ContinuumIndirectArgs::vertex_count`].
    pub vertices_per_particle: u32,
}

impl Default for ContinuumEmitterConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            drag: 0.35,
            curl_amplitude: 1.8,
            curl_frequency: 0.65,
            floor_y: 0.0,
            bounce_restitution: 0.45,
            bounce_friction: 0.25,
            water_surface_y: -1000.0,
            water_flow_xz: [0.0, 0.0],
            water_splash_boost: 0.55,
            sdf_sphere_center: [0.0, -1000.0, 0.0],
            sdf_sphere_radius: 0.0,
            vertices_per_particle: DEFAULT_VERTICES_PER_PARTICLE,
        }
    }
}

impl ContinuumEmitterConfig {
    /// Configure water-surface height, flow coupling, and splash boost directly from a
    /// [`FluidSurfaceSample`].
    #[must_use]
    pub fn with_fluid_sample(mut self, sample: &FluidSurfaceSample) -> Self {
        self.water_surface_y = sample.height;
        self.water_flow_xz = [sample.flow_velocity[0], sample.flow_velocity[2]];
        self.water_splash_boost = 0.45 + 0.85 * sample.foam_density.clamp(0.0, 1.0);
        self
    }

    /// Pack into a 96-byte 16-byte-aligned GPU uniform buffer.
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        dt: f32,
        time_secs: f32,
        particle_count: u32,
    ) -> GpuContinuumUniforms {
        GpuContinuumUniforms {
            gravity_drag: [
                self.gravity[0],
                self.gravity[1],
                self.gravity[2],
                self.drag.max(0.0),
            ],
            curl_time: [
                self.curl_amplitude,
                self.curl_frequency,
                dt.max(0.0),
                time_secs,
            ],
            floor_bounce: [
                self.floor_y,
                self.bounce_restitution.clamp(0.0, 1.0),
                self.bounce_friction.clamp(0.0, 1.0),
                self.water_surface_y,
            ],
            water_coupling: [
                self.water_flow_xz[0],
                self.water_flow_xz[1],
                self.water_splash_boost.max(0.0),
                0.0,
            ],
            sdf_sphere: [
                self.sdf_sphere_center[0],
                self.sdf_sphere_center[1],
                self.sdf_sphere_center[2],
                self.sdf_sphere_radius.max(0.0),
            ],
            counts: [particle_count, self.vertices_per_particle.max(1), 0, 0],
        }
    }
}

/// 96-byte, 16-byte-aligned GPU uniform buffer for [`CONTINUUM_VFX_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuContinuumUniforms {
    /// `xyz` = gravity (m/s²), `w` = linear air drag (`1/s`).
    pub gravity_drag: [f32; 4],
    /// `[curl_amplitude, curl_frequency, dt, time_secs]`.
    pub curl_time: [f32; 4],
    /// `[floor_y, bounce_restitution, bounce_friction, water_surface_y]`.
    pub floor_bounce: [f32; 4],
    /// `[water_flow_x, water_flow_z, water_splash_boost, 0.0]`.
    pub water_coupling: [f32; 4],
    /// `xyz` = analytical SDF sphere center, `w` = radius (`<= 0.0` disables).
    pub sdf_sphere: [f32; 4],
    /// `[particle_count, vertices_per_particle, 0, 0]`.
    pub counts: [u32; 4],
}

/// Output of a single continuum particle simulation step on CPU or GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuumStepOutput {
    /// Updated particle state buffer (same length and slot indexing as input).
    pub particles: Vec<GpuContinuumParticle>,
    /// Compacted indices of surviving alive particles (`len() == alive_count`).
    pub alive_indices: Vec<u32>,
    /// GPU-populated 16-byte `draw_indirect` arguments (`instance_count == alive_count`).
    pub indirect_args: ContinuumIndirectArgs,
    /// Number of surviving alive particles after the step.
    pub alive_count: u32,
    /// `true` when executed on a real hardware `wgpu::Device`.
    pub used_hardware_gpu: bool,
}

// ============================================================================
// 2. WGSL Compute Shader (`CONTINUUM_VFX_WGSL`)
// ============================================================================

/// Portable `wgpu 30` WGSL compute shader (`@workgroup_size(64, 1, 1)`) stepping continuum
/// particles with analytical divergence-free 3D curl noise, gravity, air drag, analytical SDF
/// sphere bounce, water-surface splash coupling, ground bounce, life decay, and atomic
/// alive-particle compaction into `ContinuumIndirectArgs`.
pub const CONTINUUM_VFX_WGSL: &str = r#"
struct GpuContinuumParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
};

struct GpuContinuumUniforms {
    gravity_drag: vec4<f32>,
    curl_time: vec4<f32>,
    floor_bounce: vec4<f32>,
    water_coupling: vec4<f32>,
    sdf_sphere: vec4<f32>,
    counts: vec4<u32>,
};

struct ContinuumIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_cfg: GpuContinuumUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<GpuContinuumParticle>;
@group(0) @binding(2) var<storage, read_write> alive_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: ContinuumIndirectArgsAtomic;

// Analytical divergence-free 3D curl noise: curl(Psi(q)) where
// Psi_x = sin(qy)*cos(qz) + 0.5*cos(1.7*qy - 0.8*qz)
// Psi_y = sin(qz)*cos(qx) + 0.5*cos(1.7*qz - 0.8*qx)
// Psi_z = sin(qx)*cos(qy) + 0.5*cos(1.7*qx - 0.8*qy)
// By vector calculus identity, div(curl(Psi)) == 0 identically everywhere.
fn curl_noise_3d(pos: vec3<f32>, freq: f32, time_secs: f32) -> vec3<f32> {
    let q = pos * freq + vec3<f32>(0.37 * time_secs, -0.29 * time_secs, 0.43 * time_secs);

    let sx = sin(q.x);
    let cx = cos(q.x);
    let sy = sin(q.y);
    let cy = cos(q.y);
    let sz = sin(q.z);
    let cz = cos(q.z);

    let s_xy = sin(1.7 * q.x - 0.8 * q.y);
    let s_yz = sin(1.7 * q.y - 0.8 * q.z);
    let s_zx = sin(1.7 * q.z - 0.8 * q.x);

    let d_psi_z_dy = -sx * sy + 0.4 * s_xy;
    let d_psi_y_dz = cz * cx - 0.85 * s_zx;

    let d_psi_x_dz = -sy * sz + 0.4 * s_yz;
    let d_psi_z_dx = cx * cy - 0.85 * s_xy;

    let d_psi_y_dx = -sz * sx + 0.4 * s_zx;
    let d_psi_x_dy = cy * cz - 0.85 * s_yz;

    return vec3<f32>(
        d_psi_z_dy - d_psi_y_dz,
        d_psi_x_dz - d_psi_z_dx,
        d_psi_y_dx - d_psi_x_dy,
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_continuum_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u_cfg.counts.x;
    if (idx >= count) {
        return;
    }

    var p = particles[idx];
    let age = p.pos_age.w;
    let life = p.vel_life.w;

    // Dead particles skip physics and never increment indirect.instance_count.
    if (life <= 0.0 || age >= life) {
        return;
    }

    let dt = u_cfg.curl_time.z;
    let new_age = age + dt;
    if (new_age >= life) {
        p.pos_age.w = life;
        particles[idx] = p;
        return;
    }

    let gravity = u_cfg.gravity_drag.xyz;
    let drag = u_cfg.gravity_drag.w;
    let curl_amp = u_cfg.curl_time.x;
    let curl_freq = u_cfg.curl_time.y;
    let time_secs = u_cfg.curl_time.w;

    let floor_y = u_cfg.floor_bounce.x;
    let restitution = u_cfg.floor_bounce.y;
    let friction = u_cfg.floor_bounce.z;
    let water_y = u_cfg.floor_bounce.w;

    let water_flow_x = u_cfg.water_coupling.x;
    let water_flow_z = u_cfg.water_coupling.y;
    let water_splash_boost = u_cfg.water_coupling.z;

    let sdf_center = u_cfg.sdf_sphere.xyz;
    let sdf_radius = u_cfg.sdf_sphere.w;

    var pos = p.pos_age.xyz;
    var vel = p.vel_life.xyz;

    // 1. Divergence-free 3D curl-noise turbulence + gravity + linear drag.
    let curl_acc = curl_noise_3d(pos, curl_freq, time_secs) * curl_amp;
    vel = vel + (gravity + curl_acc) * dt;
    let drag_factor = max(0.0, 1.0 - drag * dt);
    vel = vel * drag_factor;
    pos = pos + vel * dt;

    // 2. Analytical SDF sphere collision bounce (when sdf_radius > 0).
    if (sdf_radius > 0.0) {
        let to_p = pos - sdf_center;
        let dist = length(to_p);
        let min_dist = sdf_radius + max(p.color_size.w * 0.5, 0.01);
        if (dist < min_dist) {
            var n = vec3<f32>(0.0, 1.0, 0.0);
            if (dist > 1e-5) {
                n = to_p / dist;
            }
            pos = sdf_center + n * min_dist;
            let vn = dot(vel, n);
            if (vn < 0.0) {
                let v_normal = n * vn;
                let v_tangent = vel - v_normal;
                vel = v_tangent * max(0.0, 1.0 - friction) - v_normal * restitution;
            }
        }
    }

    // 3. Coupled fluid surface splash bounce & horizontal flow entrainment.
    if (water_y > floor_y - 100.0 && pos.y < water_y) {
        pos.y = water_y;
        if (vel.y < 0.0) {
            vel.y = -vel.y * restitution + water_splash_boost;
        }
        let damp = max(0.0, 1.0 - 0.25 * friction);
        vel.x = vel.x * damp + water_flow_x * 0.25;
        vel.z = vel.z * damp + water_flow_z * 0.25;
    }

    // 4. Ground plane bounce with restitution and tangential friction.
    if (pos.y < floor_y) {
        pos.y = floor_y;
        if (vel.y < 0.0) {
            vel.y = -vel.y * restitution;
            let tan_damp = max(0.0, 1.0 - friction);
            vel.x = vel.x * tan_damp;
            vel.z = vel.z * tan_damp;
        }
    }

    p.pos_age = vec4<f32>(pos, new_age);
    p.vel_life = vec4<f32>(vel, life);
    particles[idx] = p;

    // 5. Atomic alive-count compaction into GPU draw_indirect args.
    let slot = atomicAdd(&indirect.instance_count, 1u);
    alive_indices[slot] = idx;
}
"#;

// ============================================================================
// 3. Analytical Curl Noise & CPU Reference Step
// ============================================================================

/// Evaluate the exact analytical divergence-free 3D curl noise matching `CONTINUUM_VFX_WGSL`.
#[inline]
#[must_use]
pub fn curl_noise_3d_cpu(pos: [f32; 3], freq: f32, time_secs: f32) -> [f32; 3] {
    let qx = pos[0] * freq + 0.37 * time_secs;
    let qy = pos[1] * freq - 0.29 * time_secs;
    let qz = pos[2] * freq + 0.43 * time_secs;

    let (sx, cx) = qx.sin_cos();
    let (sy, cy) = qy.sin_cos();
    let (sz, cz) = qz.sin_cos();

    let s_xy = (1.7 * qx - 0.8 * qy).sin();
    let s_yz = (1.7 * qy - 0.8 * qz).sin();
    let s_zx = (1.7 * qz - 0.8 * qx).sin();

    let d_psi_z_dy = -sx * sy + 0.4 * s_xy;
    let d_psi_y_dz = cz * cx - 0.85 * s_zx;

    let d_psi_x_dz = -sy * sz + 0.4 * s_yz;
    let d_psi_z_dx = cx * cy - 0.85 * s_xy;

    let d_psi_y_dx = -sz * sx + 0.4 * s_zx;
    let d_psi_x_dy = cy * cz - 0.85 * s_yz;

    [
        d_psi_z_dy - d_psi_y_dz,
        d_psi_x_dz - d_psi_z_dx,
        d_psi_y_dx - d_psi_x_dy,
    ]
}

/// Deterministic CPU reference implementation of [`CONTINUUM_VFX_WGSL`].
#[must_use]
pub fn step_continuum_particles_cpu(
    initial_particles: &[GpuContinuumParticle],
    config: &ContinuumEmitterConfig,
    dt: f32,
    time_secs: f32,
) -> ContinuumStepOutput {
    let u = config.to_gpu_uniforms(dt, time_secs, initial_particles.len() as u32);
    let mut particles = initial_particles.to_vec();
    let mut alive_indices = Vec::with_capacity(particles.len());

    let gravity = [u.gravity_drag[0], u.gravity_drag[1], u.gravity_drag[2]];
    let drag = u.gravity_drag[3];
    let curl_amp = u.curl_time[0];
    let curl_freq = u.curl_time[1];
    let dt_clamped = u.curl_time[2];
    let t = u.curl_time[3];

    let floor_y = u.floor_bounce[0];
    let restitution = u.floor_bounce[1];
    let friction = u.floor_bounce[2];
    let water_y = u.floor_bounce[3];

    let water_flow_x = u.water_coupling[0];
    let water_flow_z = u.water_coupling[1];
    let water_splash_boost = u.water_coupling[2];

    let sdf_center = [u.sdf_sphere[0], u.sdf_sphere[1], u.sdf_sphere[2]];
    let sdf_radius = u.sdf_sphere[3];

    for (idx, p) in particles.iter_mut().enumerate() {
        let age = p.pos_age[3];
        let life = p.vel_life[3];

        if life <= 0.0 || age >= life {
            continue;
        }

        let new_age = age + dt_clamped;
        if new_age >= life {
            p.pos_age[3] = life;
            continue;
        }

        let mut pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let mut vel = [p.vel_life[0], p.vel_life[1], p.vel_life[2]];

        // 1. Divergence-free 3D curl-noise turbulence + gravity + linear drag.
        let curl = curl_noise_3d_cpu(pos, curl_freq, t);
        let drag_factor = (1.0 - drag * dt_clamped).max(0.0);
        for axis in 0..3 {
            vel[axis] =
                (vel[axis] + (gravity[axis] + curl[axis] * curl_amp) * dt_clamped) * drag_factor;
            pos[axis] += vel[axis] * dt_clamped;
        }

        // 2. Analytical SDF sphere collision bounce.
        if sdf_radius > 0.0 {
            let to_p = [
                pos[0] - sdf_center[0],
                pos[1] - sdf_center[1],
                pos[2] - sdf_center[2],
            ];
            let dist = (to_p[0] * to_p[0] + to_p[1] * to_p[1] + to_p[2] * to_p[2]).sqrt();
            let min_dist = sdf_radius + (p.color_size[3] * 0.5).max(0.01);
            if dist < min_dist {
                let n = if dist > 1e-5 {
                    [to_p[0] / dist, to_p[1] / dist, to_p[2] / dist]
                } else {
                    [0.0, 1.0, 0.0]
                };
                pos = [
                    sdf_center[0] + n[0] * min_dist,
                    sdf_center[1] + n[1] * min_dist,
                    sdf_center[2] + n[2] * min_dist,
                ];
                let vn = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
                if vn < 0.0 {
                    let tan_damp = (1.0 - friction).max(0.0);
                    for axis in 0..3 {
                        let v_normal = n[axis] * vn;
                        let v_tangent = vel[axis] - v_normal;
                        vel[axis] = v_tangent * tan_damp - v_normal * restitution;
                    }
                }
            }
        }

        // 3. Coupled fluid surface splash bounce & horizontal flow entrainment.
        if water_y > floor_y - 100.0 && pos[1] < water_y {
            pos[1] = water_y;
            if vel[1] < 0.0 {
                vel[1] = -vel[1] * restitution + water_splash_boost;
            }
            let damp = (1.0 - 0.25 * friction).max(0.0);
            vel[0] = vel[0] * damp + water_flow_x * 0.25;
            vel[2] = vel[2] * damp + water_flow_z * 0.25;
        }

        // 4. Ground plane bounce.
        if pos[1] < floor_y {
            pos[1] = floor_y;
            if vel[1] < 0.0 {
                vel[1] = -vel[1] * restitution;
                let tan_damp = (1.0 - friction).max(0.0);
                vel[0] *= tan_damp;
                vel[2] *= tan_damp;
            }
        }

        p.pos_age = [pos[0], pos[1], pos[2], new_age];
        p.vel_life = [vel[0], vel[1], vel[2], life];
        alive_indices.push(idx as u32);
    }

    let alive_count = alive_indices.len() as u32;
    let indirect_args = ContinuumIndirectArgs {
        vertex_count: u.counts[1],
        instance_count: alive_count,
        first_vertex: 0,
        first_instance: 0,
    };

    ContinuumStepOutput {
        particles,
        alive_indices,
        indirect_args,
        alive_count,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 4. Fluid-Coupled Water Splash Burst Spawner (`SampleFluidSurface`)
// ============================================================================

/// Deterministic hash in `[0.0, 1.0)` for reproducible splash spray distributions.
#[inline]
fn deterministic_unit_hash(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Spawn a deterministic burst of water splash/spray particles coupled directly to a
/// [`SampleFluidSurface`] at `origin` (at `time_secs = 0.0`).
///
/// Spawned particles inherit the sampled water surface elevation, surface normal spray cone,
/// horizontal/orbital `flow_velocity`, and foam-modulated whitecap color & upward speed.
#[must_use]
pub fn spawn_water_splash_burst(
    fluid: &dyn SampleFluidSurface,
    origin: [f32; 3],
    count: usize,
) -> Vec<GpuContinuumParticle> {
    spawn_water_splash_burst_at_time(fluid, origin, 0.0, count)
}

/// Spawn a deterministic burst of water splash/spray particles coupled directly to a
/// [`SampleFluidSurface`] at `origin` and simulation timestamp `time_secs`.
#[must_use]
pub fn spawn_water_splash_burst_at_time(
    fluid: &dyn SampleFluidSurface,
    origin: [f32; 3],
    time_secs: f32,
    count: usize,
) -> Vec<GpuContinuumParticle> {
    if count == 0 {
        return Vec::new();
    }

    let sample = fluid.sample_fluid_surface(origin, time_secs);
    let foam = sample.foam_density.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(count);

    // Golden-angle spiral around origin for uniform non-clumping radial spray.
    const GOLDEN_ANGLE: f32 = 2.399_963_2;

    for i in 0..count {
        let idx = i as u32;
        let u0 = deterministic_unit_hash(idx.wrapping_mul(3).wrapping_add(1));
        let u1 = deterministic_unit_hash(idx.wrapping_mul(3).wrapping_add(2));
        let u2 = deterministic_unit_hash(idx.wrapping_mul(3).wrapping_add(3));

        let angle = (i as f32) * GOLDEN_ANGLE + u0 * 0.35;
        let (sin_a, cos_a) = angle.sin_cos();

        let radial_offset = 0.05 + 0.35 * u1.sqrt();
        let px = origin[0] + cos_a * radial_offset;
        let pz = origin[2] + sin_a * radial_offset;
        let local_sample = fluid.sample_fluid_surface([px, origin[1], pz], time_secs);
        let local_foam = local_sample.foam_density.clamp(0.0, 1.0).max(foam * 0.5);

        // Spawn right above the live fluid surface elevation.
        let py = local_sample.height + 0.02 + 0.06 * u2;

        // Spray velocity couples fluid orbital/river flow + foam-energized upward normal jet + radial fan.
        let radial_speed = 0.8 + 1.6 * u0 + 1.1 * local_foam;
        let normal_jet = (2.2 + 2.4 * u1) * (1.0 + 1.2 * local_foam);
        let vx = local_sample.flow_velocity[0]
            + local_sample.normal[0] * normal_jet
            + cos_a * radial_speed;
        let vy = local_sample.flow_velocity[1].max(0.0) + local_sample.normal[1] * normal_jet;
        let vz = local_sample.flow_velocity[2]
            + local_sample.normal[2] * normal_jet
            + sin_a * radial_speed;

        // Blend translucent ocean cyan into bright aerated whitecap foam color.
        let r = 0.52 + (0.96 - 0.52) * local_foam;
        let g = 0.80 + (0.98 - 0.80) * local_foam;
        let b = 0.94 + (1.00 - 0.94) * local_foam;
        let size = 0.035 + 0.045 * u2 + 0.03 * local_foam;
        let lifetime = 0.65 + 1.15 * u1;

        out.push(GpuContinuumParticle::new(
            [px, py, pz],
            [vx, vy, vz],
            lifetime,
            [r, g, b],
            size,
        ));
    }

    out
}

// ============================================================================
// 5. Real `wgpu 30` Hardware GPU Compute Dispatcher (with Graceful Fallback)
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

/// Dispatch [`CONTINUUM_VFX_WGSL`] (`cs_step_continuum_particles`) on a live `wgpu 30` hardware
/// device (Apple Silicon Metal / Vulkan / DX12), falling back gracefully to
/// [`step_continuum_particles_cpu`] when no hardware adapter is available.
pub fn step_continuum_particles_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    initial_particles: &[GpuContinuumParticle],
    config: &ContinuumEmitterConfig,
    dt: f32,
    time_secs: f32,
) -> Result<ContinuumStepOutput, RenderHardwareError> {
    if initial_particles.is_empty() {
        let indirect_args = ContinuumIndirectArgs::cleared(config.vertices_per_particle.max(1));
        return Ok(ContinuumStepOutput {
            particles: Vec::new(),
            alive_indices: Vec::new(),
            indirect_args,
            alive_count: 0,
            used_hardware_gpu: device_wrap
                .and_then(|d| d.device().zip(d.queue()))
                .is_some(),
        });
    }

    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(step_continuum_particles_cpu(
            initial_particles,
            config,
            dt,
            time_secs,
        ));
    };

    let particle_count = initial_particles.len() as u32;
    let uniforms = config.to_gpu_uniforms(dt, time_secs, particle_count);
    let init_indirect = ContinuumIndirectArgs::cleared(uniforms.counts[1]);

    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("continuum_vfx_wgsl"),
        source: wgpu::ShaderSource::Wgsl(CONTINUUM_VFX_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("continuum_vfx_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, false),
            bgl_storage(2, false),
            bgl_storage(3, false),
        ],
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("continuum_vfx_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_step_continuum_particles"),
        layout: Some(&pipe_layout),
        module: &shader_module,
        entry_point: Some("cs_step_continuum_particles"),
        compilation_options: Default::default(),
        cache: None,
    });

    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("continuum_vfx_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let particles_bytes = std::mem::size_of_val(initial_particles) as u64;
    let particles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("continuum_vfx_particles"),
        contents: bytemuck::cast_slice(initial_particles),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let alive_indices_bytes = (initial_particles.len() * std::mem::size_of::<u32>()) as u64;
    let alive_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_vfx_alive_indices"),
        size: alive_indices_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let indirect_bytes = std::mem::size_of::<ContinuumIndirectArgs>() as u64;
    let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("continuum_vfx_indirect_args"),
        contents: bytemuck::bytes_of(&init_indirect),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_SRC,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("continuum_vfx_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: particles_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: alive_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: indirect_buf.as_entire_binding(),
            },
        ],
    });

    let readback_particles = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_vfx_readback_particles"),
        size: particles_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback_alive = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_vfx_readback_alive"),
        size: alive_indices_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback_indirect = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_vfx_readback_indirect"),
        size: indirect_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let workgroups_x = particle_count.div_ceil(CONTINUUM_WORKGROUP_SIZE);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("continuum_vfx_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_step_continuum_particles_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups_x, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&particles_buf, 0, &readback_particles, 0, particles_bytes);
    encoder.copy_buffer_to_buffer(
        &alive_indices_buf,
        0,
        &readback_alive,
        0,
        alive_indices_bytes,
    );
    encoder.copy_buffer_to_buffer(&indirect_buf, 0, &readback_indirect, 0, indirect_bytes);
    queue.submit(Some(encoder.finish()));

    let particles_raw = read_mapped_bytes(device, &readback_particles, particles_bytes as usize)?;
    let alive_raw = read_mapped_bytes(device, &readback_alive, alive_indices_bytes as usize)?;
    let indirect_raw = read_mapped_bytes(device, &readback_indirect, indirect_bytes as usize)?;

    let particles: Vec<GpuContinuumParticle> = bytemuck::cast_slice(&particles_raw).to_vec();
    let indirect_args: ContinuumIndirectArgs = *bytemuck::from_bytes(&indirect_raw);
    let alive_count = indirect_args.instance_count.min(particle_count);
    let all_alive: &[u32] = bytemuck::cast_slice(&alive_raw);
    let alive_indices = all_alive[..alive_count as usize].to_vec();

    Ok(ContinuumStepOutput {
        particles,
        alive_indices,
        indirect_args,
        alive_count,
        used_hardware_gpu: true,
    })
}

// ============================================================================
// 6. Unit & Live Hardware Metal GPU Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid_surface::{OceanCascade6, RiverFlowSegment, UnifiedFluidWorld};

    #[test]
    fn continuum_particle_layout_and_100k_vram_budget() {
        assert_eq!(
            std::mem::size_of::<GpuContinuumParticle>(),
            CONTINUUM_PARTICLE_BYTES
        );
        assert_eq!(std::mem::size_of::<GpuContinuumParticle>() % 16, 0);
        assert_eq!(std::mem::size_of::<ContinuumIndirectArgs>(), 16);
        assert_eq!(std::mem::size_of::<GpuContinuumUniforms>(), 96);
        assert_eq!(std::mem::size_of::<GpuContinuumUniforms>() % 16, 0);

        // 100,000 live particles fit in exactly 4.8 MB VRAM (4,800,000 bytes).
        let vram_100k = 100_000 * std::mem::size_of::<GpuContinuumParticle>();
        assert_eq!(vram_100k, CONTINUUM_100K_VRAM_BYTES);
        assert_eq!(vram_100k, 4_800_000);

        // Verify bytemuck Pod roundtrip on GpuContinuumParticle and ContinuumIndirectArgs.
        let p = GpuContinuumParticle::new(
            [1.0, 2.0, 3.0],
            [0.5, -1.0, 0.25],
            2.5,
            [0.8, 0.9, 1.0],
            0.12,
        );
        assert!(p.is_alive());
        let bytes = bytemuck::bytes_of(&p);
        assert_eq!(bytes.len(), 48);
        let decoded: &GpuContinuumParticle = bytemuck::from_bytes(bytes);
        assert_eq!(*decoded, p);

        // Verify analytical 3D curl noise is divergence-free via central finite differences.
        let eps = 1e-3_f32;
        let freq = 0.85_f32;
        let t = 2.4_f32;
        for sample_pos in [[0.3, 1.2, -0.7], [-2.5, 0.4, 3.1], [4.7, -1.9, 0.2]] {
            let cx_p =
                curl_noise_3d_cpu([sample_pos[0] + eps, sample_pos[1], sample_pos[2]], freq, t)[0];
            let cx_m =
                curl_noise_3d_cpu([sample_pos[0] - eps, sample_pos[1], sample_pos[2]], freq, t)[0];
            let cy_p =
                curl_noise_3d_cpu([sample_pos[0], sample_pos[1] + eps, sample_pos[2]], freq, t)[1];
            let cy_m =
                curl_noise_3d_cpu([sample_pos[0], sample_pos[1] - eps, sample_pos[2]], freq, t)[1];
            let cz_p =
                curl_noise_3d_cpu([sample_pos[0], sample_pos[1], sample_pos[2] + eps], freq, t)[2];
            let cz_m =
                curl_noise_3d_cpu([sample_pos[0], sample_pos[1], sample_pos[2] - eps], freq, t)[2];
            let divergence = (cx_p - cx_m + cy_p - cy_m + cz_p - cz_m) / (2.0 * eps);
            assert!(
                divergence.abs() < 1e-3,
                "analytical curl noise must be divergence-free, got div={divergence} at {sample_pos:?}"
            );
        }
    }

    #[test]
    fn water_splash_burst_couples_to_sample_fluid_surface() {
        // 1. Flat calm ocean vs elevated storm swell
        let calm = OceanCascade6::flat(1.0);
        let storm = OceanCascade6::storm_swell(4.5);

        let calm_particles = spawn_water_splash_burst(&calm, [2.0, 0.0, -3.0], 64);
        let storm_particles = spawn_water_splash_burst(&storm, [2.0, 0.0, -3.0], 64);

        assert_eq!(calm_particles.len(), 64);
        assert_eq!(storm_particles.len(), 64);

        let avg_calm_y: f32 = calm_particles.iter().map(|p| p.position()[1]).sum::<f32>()
            / calm_particles.len() as f32;
        let avg_storm_y: f32 = storm_particles.iter().map(|p| p.position()[1]).sum::<f32>()
            / storm_particles.len() as f32;
        assert!(
            (avg_calm_y - 1.05).abs() < 0.1,
            "calm splash should spawn right above flat sea level 1.0 m, got {avg_calm_y}"
        );
        assert!(
            avg_storm_y > avg_calm_y + 2.0,
            "storm splash at base_level=4.5 must couple to elevated fluid surface (calm={avg_calm_y}, storm={avg_storm_y})"
        );

        // 2. River flow coupling: downstream velocity (+X) must carry spray particles downstream.
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        let mut river =
            RiverFlowSegment::new([0.0, 0.0], [40.0, 0.0], 3.0, 2.0, 6.0, 2.0, 2.5, 5.0);
        river.turbulence_foam = 0.9;
        world.add_river(river);

        let river_origin = [20.0, 0.0, 0.0];
        let river_sample = world.sample_fluid_surface(river_origin, 0.0);
        assert!(river_sample.flow_velocity[0] > 3.0);

        let river_splash = spawn_water_splash_burst(&world, river_origin, 96);
        let avg_vx: f32 =
            river_splash.iter().map(|p| p.velocity()[0]).sum::<f32>() / river_splash.len() as f32;
        let avg_vy: f32 =
            river_splash.iter().map(|p| p.velocity()[1]).sum::<f32>() / river_splash.len() as f32;
        let avg_red: f32 =
            river_splash.iter().map(|p| p.color_size[0]).sum::<f32>() / river_splash.len() as f32;

        assert!(
            avg_vx > 3.5,
            "river splash particles must inherit downstream flow velocity, got avg_vx={avg_vx}"
        );
        assert!(
            avg_vy > 2.5,
            "river rapids splash must eject upward, got avg_vy={avg_vy}"
        );
        assert!(
            avg_red > 0.72,
            "high-foam rapids must brighten spray toward whitecap foam, got avg_r={avg_red}"
        );
        assert!(river_splash.iter().all(GpuContinuumParticle::is_alive));
    }

    #[test]
    fn continuum_vfx_wgsl_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_continuum_vfx_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CONTINUUM_VFX_WGSL.into()),
        });
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_step_continuum_particles"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_step_continuum_particles"),
            compilation_options: Default::default(),
            cache: None,
        });
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "CONTINUUM_VFX_WGSL validation error: {err:?}"
        );
    }

    #[test]
    fn live_wgpu_continuum_vfx_gpu_cpu_parity_and_alive_count() {
        // Build a mixed 512-particle workload exercising every branch of CONTINUUM_VFX_WGSL:
        // - 0..256: live spray burst coupled to storm ocean surface
        // - 256..320: particles colliding with analytical SDF sphere obstacle
        // - 320..384: particles striking water surface and floor plane
        // - 384..448: particles expiring during this exact dt step (age + dt >= life)
        // - 448..512: already-dead particles (must be culled from indirect_args)
        let ocean = OceanCascade6::storm_swell(1.25);
        let sample = ocean.sample_fluid_surface([0.0, 0.0, 0.0], 1.5);
        let mut particles = spawn_water_splash_burst_at_time(&ocean, [0.0, 0.0, 0.0], 1.5, 256);

        // SDF sphere collision group (sphere centered at [2.0, 3.0, 0.0], radius 1.0)
        for i in 0..64 {
            let angle = (i as f32) * 0.19;
            particles.push(GpuContinuumParticle::new(
                [2.0 + 0.65 * angle.cos(), 3.65, 0.65 * angle.sin()],
                [-0.5 * angle.cos(), -4.5, -0.5 * angle.sin()],
                2.0,
                [0.9, 0.6, 0.3],
                0.08,
            ));
        }

        // Water-surface splash & floor bounce group
        for i in 0..64 {
            let x = -4.0 + (i as f32) * 0.12;
            let y = if i % 2 == 0 {
                sample.height + 0.01
            } else {
                0.01
            };
            particles.push(GpuContinuumParticle::new(
                [x, y, 0.5],
                [0.4, -3.8, -0.3],
                1.5,
                [0.7, 0.88, 0.98],
                0.06,
            ));
        }

        // Expiring-this-step group
        for i in 0..64 {
            let mut p = GpuContinuumParticle::new(
                [0.1 * i as f32, 2.0, -1.0],
                [0.0, 1.0, 0.0],
                1.0,
                [1.0, 1.0, 1.0],
                0.05,
            );
            p.pos_age[3] = 0.99; // dt = 1/60 (~0.01667) -> new_age >= 1.0 -> dies!
            particles.push(p);
        }

        // Already-dead group
        for _ in 0..64 {
            particles.push(GpuContinuumParticle::dead());
        }
        assert_eq!(particles.len(), 512);

        let config = ContinuumEmitterConfig {
            floor_y: 0.0,
            bounce_restitution: 0.5,
            bounce_friction: 0.2,
            sdf_sphere_center: [2.0, 3.0, 0.0],
            sdf_sphere_radius: 1.0,
            ..ContinuumEmitterConfig::default()
        }
        .with_fluid_sample(&sample);

        let dt = 1.0_f32 / 60.0_f32;
        let time_secs = 1.5_f32;

        let cpu_out = step_continuum_particles_cpu(&particles, &config, dt, time_secs);
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let gpu_out =
            step_continuum_particles_gpu(Some(&device_wrap), &particles, &config, dt, time_secs)
                .expect("GPU continuum VFX compute dispatch must succeed");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal adapter must execute CONTINUUM_VFX_WGSL on hardware GPU"
            );
        }

        // Exact alive count and indirect draw args parity (384 alive, 128 dead culled).
        assert_eq!(cpu_out.alive_count, 384);
        assert_eq!(
            gpu_out.alive_count, cpu_out.alive_count,
            "GPU alive count ({}) != CPU alive count ({})",
            gpu_out.alive_count, cpu_out.alive_count
        );
        assert_eq!(gpu_out.indirect_args, cpu_out.indirect_args);
        assert_eq!(
            gpu_out.indirect_args.vertex_count,
            DEFAULT_VERTICES_PER_PARTICLE
        );
        assert_eq!(gpu_out.indirect_args.instance_count, 384);

        // Compacted alive index sets must match 100% (order is non-deterministic across GPU workgroups).
        let mut gpu_alive_sorted = gpu_out.alive_indices.clone();
        gpu_alive_sorted.sort_unstable();
        assert_eq!(gpu_alive_sorted, cpu_out.alive_indices);

        // Per-particle position, velocity, age, lifetime, and color/size parity.
        let mut max_pos_diff = 0.0_f32;
        let mut max_vel_diff = 0.0_f32;
        let mut max_age_diff = 0.0_f32;

        for (idx, (gp, cp)) in gpu_out
            .particles
            .iter()
            .zip(cpu_out.particles.iter())
            .enumerate()
        {
            for axis in 0..3 {
                assert!(
                    gp.pos_age[axis].is_finite(),
                    "particle {idx} non-finite pos"
                );
                assert!(
                    gp.vel_life[axis].is_finite(),
                    "particle {idx} non-finite vel"
                );
                max_pos_diff = max_pos_diff.max((gp.pos_age[axis] - cp.pos_age[axis]).abs());
                max_vel_diff = max_vel_diff.max((gp.vel_life[axis] - cp.vel_life[axis]).abs());
            }
            max_age_diff = max_age_diff.max((gp.pos_age[3] - cp.pos_age[3]).abs());
            assert_eq!(gp.vel_life[3], cp.vel_life[3]);
            assert_eq!(gp.color_size, cp.color_size);
        }

        println!(
            "ContinuumVFX Metal GPU/CPU parity: total={}, alive={}, culled_dead={}, indirect=({}v x {}i), max_pos_diff={:.2e}, max_vel_diff={:.2e}, max_age_diff={:.2e}, 100k_vram={:.2} MB",
            particles.len(),
            gpu_out.alive_count,
            particles.len() as u32 - gpu_out.alive_count,
            gpu_out.indirect_args.vertex_count,
            gpu_out.indirect_args.instance_count,
            max_pos_diff,
            max_vel_diff,
            max_age_diff,
            CONTINUUM_100K_VRAM_BYTES as f32 / 1_000_000.0,
        );

        assert!(
            max_pos_diff < 1e-4,
            "GPU vs CPU particle position diff too large: {max_pos_diff}"
        );
        assert!(
            max_vel_diff < 1e-4,
            "GPU vs CPU particle velocity diff too large: {max_vel_diff}"
        );
        assert!(
            max_age_diff < 1e-6,
            "GPU vs CPU particle age diff too large: {max_age_diff}"
        );
    }

    #[test]
    fn lbm_3tier_fp16_pad_wind_scent_advection_and_wgsl_validate() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        if let Some(device) = gpu.device() {
            for (label, wgsl, entries) in [
                (
                    "LBM_WIND_CASCADE_WGSL",
                    LBM_WIND_CASCADE_WGSL,
                    vec!["cs_lbm_wind_step", "cs_lbm_vorticity_and_scent"],
                ),
                (
                    "WGSL_NIAGARA_GAS_3D",
                    WGSL_NIAGARA_GAS_3D,
                    vec!["cs_niagara_gas_3d_step"],
                ),
                (
                    "WGSL_GRES_ECOSYSTEM_SWEEP",
                    WGSL_GRES_ECOSYSTEM_SWEEP,
                    vec!["cs_gres_ecosystem_sweep"],
                ),
                (
                    "WGSL_POLLINATOR_BOIDS",
                    WGSL_POLLINATOR_BOIDS,
                    vec![
                        "cs_pollinator_hash_clear",
                        "cs_pollinator_hash_insert",
                        "cs_pollinator_boids_step",
                    ],
                ),
            ] {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                for entry in entries {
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
                    "{label} failed wgpu/naga validation: {err:?}"
                );
            }
        }

        // 1. 3-Tier fp16 64x32x64 LBM PAD wind cascade + PAD porous drag + vorticity + scent filament
        let mut lbm = LbmWindCascadeGpu::new(0.5, [6.0, 0.0, 0.0]);
        assert_eq!(lbm.tiers.len(), 3);
        assert_eq!(lbm.tiers[0].cell_count(), 64 * 32 * 64);

        // Place a dense canopy PAD sphere and a floral scent bloom inside Tier 0.
        let canopy_pos = [16.0, 8.0, 16.0];
        lbm.inject_pad_sphere(0, canopy_pos, 3.0, 2.5);
        lbm.inject_floral_scent(0, [13.0, 8.0, 16.0], 2.0, 1.0);

        for _ in 0..4 {
            lbm.step_cpu_tier(0, 0.05);
        }
        let u_canopy = lbm.sample_wind(canopy_pos);
        let u_open = lbm.sample_wind([4.0, 8.0, 4.0]);
        let speed_canopy =
            (u_canopy[0] * u_canopy[0] + u_canopy[1] * u_canopy[1] + u_canopy[2] * u_canopy[2])
                .sqrt();
        let speed_open =
            (u_open[0] * u_open[0] + u_open[1] * u_open[1] + u_open[2] * u_open[2]).sqrt();
        assert!(
            speed_canopy < speed_open,
            "PAD porous drag must decelerate wind inside canopy: canopy={speed_canopy}, open={speed_open}"
        );
        let vort_wake = lbm.sample_vorticity([18.5, 8.0, 16.0]);
        assert!(
            vort_wake > 0.01,
            "canopy wake must generate nonzero LBM vorticity: {vort_wake}"
        );

        // Scent advected downwind (+X) from [13, 8, 16] toward [14..16, 8, 16]
        let scent_downwind = lbm.sample_scent([14.5, 8.0, 16.0]);
        assert!(
            scent_downwind > 0.0,
            "floral scent filament must advect downwind: {scent_downwind}"
        );

        // Live GPU LBM step check on Tier 0
        let gpu_lbm_ok = lbm
            .step_gpu_tier(Some(&gpu), 0, 0.05, true)
            .expect("GPU LBM tier step");
        if gpu.device().is_some() {
            assert!(gpu_lbm_ok);
        }

        // 2. NiagaraGasGrid3D GPU step
        let mut gas = NiagaraGasGrid3D::new([16, 16, 16], 0.5);
        gas.inject_plume([4.0, 1.5, 4.0], 1.2, 1.0, 65.0);
        let used_gpu_gas = gas
            .step_gpu(Some(&gpu), 0.03, [1.5, 0.0, 0.0], true)
            .expect("GPU NiagaraGasGrid3D step");
        if gpu.device().is_some() {
            assert!(used_gpu_gas);
        }
        let rose = gas.sample_density([4.0, 2.0, 4.0]);
        assert!(rose >= 0.0 && rose.is_finite());

        // 3. Moonshot #1 GRES (16 B/plant vec4<u32>) staggered 1/16th compute sweep
        assert_eq!(std::mem::size_of::<GresPlantRecord>(), 16);
        let mut plants: Vec<GresPlantRecord> = (0..32)
            .map(|i| {
                GresPlantRecord::new(
                    [i as f32, 0.5, 0.0],
                    0.85, // high TR-CTSA sunlight transmittance
                    0.4,  // initial bloom
                    0.3,  // initial nectar
                    0.9,  // heavy snow load
                    0.75, // moist soil
                    1,
                )
            })
            .collect();
        let gres_cfg = GresSweepConfig {
            frame_index: 0,
            wind_speed_mps: 12.0, // |u|^2 = 144 > tau_shed = 64 -> sheds snow!
            tau_shed_m2_s2: 64.0,
            dt: 0.25,
        };
        let gres_out =
            step_gres_ecosystem_gpu(Some(&gpu), &mut plants, &gres_cfg, true).expect("GRES sweep");
        // Only idx % 16 == 0 (indices 0 and 16) swept on frame 0!
        assert!(
            plants[0].snow_load() < 0.89,
            "swept plant 0 must shed snow under wind shear"
        );
        assert!(
            (plants[1].snow_load() - 0.9).abs() < 0.02,
            "non-swept plant 1 must stay untouched on frame 0 (staggered 1/16th sweep)"
        );
        assert!(
            !gres_out.burst_requests.is_empty(),
            "GRES swept plants must append GPU particle burst requests without waking CPU ECS"
        );

        // 4. GPU Spatial-Hash Pollinator Boids (64x16x64, tested with 10,240 boids on Metal!)
        let mut boids = PollinatorSwarmGpu::spawn_grid(10_240, [32.0, 6.0, 32.0], 24.0);
        let p_cfg = PollinatorBoidGpuConfig {
            wind_velocity: [3.0, 0.0, 0.0],
            scent_source_pos: [24.0, 6.0, 32.0],
            scent_strength: 0.85,
            acoustic_impulse_origin: [32.0, 6.0, 32.0],
            acoustic_impulse_radius: 6.0,
            acoustic_impulse_strength: 1.4,
            dt: 1.0 / 60.0,
            time_secs: 1.0,
        };
        let boid_out = boids
            .step_gpu(Some(&gpu), &p_cfg, true)
            .expect("GPU 10k pollinator boids step");
        if gpu.device().is_some() {
            assert!(boid_out.used_hardware_gpu);
        }
        assert_eq!(boid_out.boids_stepped, 10_240);
        assert!(boids.boids[0].pos_age[0].is_finite());
    }
}

// ============================================================================
// 7. 3-Tier fp16 Clipmap LBM / Multigrid PAD Wind Cascade + Scent Advection
// ============================================================================

/// Grid dimensions per clipmap tier (`64 x 32 x 64 = 131,072` cells/tier).
pub const LBM_TIER_NX: usize = 64;
pub const LBM_TIER_NY: usize = 32;
pub const LBM_TIER_NZ: usize = 64;
pub const LBM_TIER_CELLS: usize = LBM_TIER_NX * LBM_TIER_NY * LBM_TIER_NZ;
pub const LBM_TIER_COUNT: usize = 3;

/// Packed `fp16` LBM cell state (`12 x u32` = `48 B/cell`):
/// - `f_fp16[0..10]`: 19 D3Q19 populations (`f0..f18`) + 1 `fp16` scent concentration (`f19` slot)
/// - `vel_vort_fp16[0..2]`: `fp16(ux), fp16(uy), fp16(uz), fp16(|curl(u)|)`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LbmCellFp16 {
    pub f_fp16: [u32; 10],
    pub vel_vort_fp16: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<LbmCellFp16>() == 48);

/// Packed `fp16` environment cell (`8 B/cell`): `[fp16(pad_density), fp16(scent_source_rate), fp16(scent_conc), fp16(updraft)]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LbmEnvFp16 {
    pub pad_and_src: u32,
    pub scent_and_updraft: u32,
}

const _: () = assert!(std::mem::size_of::<LbmEnvFp16>() == 8);

#[inline]
fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(a)) | (u32::from(f32_to_f16_bits(b)) << 16)
}

#[inline]
fn unpack_f16x2(word: u32) -> (f32, f32) {
    (
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32(((word >> 16) & 0xFFFF) as u16),
    )
}

const D3Q19_WEIGHTS: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

const D3Q19_DIRS: [[i32; 3]; 19] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
];

const D3Q19_OPP: [usize; 19] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
];

/// Single `64x32x64` `fp16` clipmap LBM wind tier.
#[derive(Clone, Debug)]
pub struct LbmWindTier {
    pub origin_m: [f32; 3],
    pub cell_size_m: f32,
    pub cells: Vec<LbmCellFp16>,
    pub scratch: Vec<LbmCellFp16>,
    pub env: Vec<LbmEnvFp16>,
}

impl LbmWindTier {
    #[must_use]
    pub fn new(origin_m: [f32; 3], cell_size_m: f32, ambient_wind: [f32; 3]) -> Self {
        let cs = cell_size_m.max(0.25);
        let init_cell = Self::make_equilibrium_cell(ambient_wind, 0.0);
        Self {
            origin_m,
            cell_size_m: cs,
            cells: vec![init_cell; LBM_TIER_CELLS],
            scratch: vec![init_cell; LBM_TIER_CELLS],
            env: vec![LbmEnvFp16::default(); LBM_TIER_CELLS],
        }
    }

    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        LBM_TIER_CELLS
    }

    #[inline]
    fn idx(x: usize, y: usize, z: usize) -> usize {
        (z * LBM_TIER_NY + y) * LBM_TIER_NX + x
    }

    fn make_equilibrium_cell(u: [f32; 3], scent: f32) -> LbmCellFp16 {
        // Scale physical m/s into stable lattice units (c_s^2 = 1/3, lattice Ma < 0.25).
        let lu = [
            (u[0] * 0.012).clamp(-0.22, 0.22),
            (u[1] * 0.012).clamp(-0.22, 0.22),
            (u[2] * 0.012).clamp(-0.22, 0.22),
        ];
        let u2 = lu[0] * lu[0] + lu[1] * lu[1] + lu[2] * lu[2];
        let mut f = [0.0_f32; 20];
        for i in 0..19 {
            let cu = (D3Q19_DIRS[i][0] as f32) * lu[0]
                + (D3Q19_DIRS[i][1] as f32) * lu[1]
                + (D3Q19_DIRS[i][2] as f32) * lu[2];
            f[i] = D3Q19_WEIGHTS[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        }
        f[19] = scent;
        let mut f_fp16 = [0u32; 10];
        for p in 0..10 {
            f_fp16[p] = pack_f16x2(f[p * 2], f[p * 2 + 1]);
        }
        LbmCellFp16 {
            f_fp16,
            vel_vort_fp16: [pack_f16x2(u[0], u[1]), pack_f16x2(u[2], 0.0)],
        }
    }

    #[inline]
    fn world_to_grid(&self, pos: [f32; 3]) -> Option<(usize, usize, usize)> {
        let ix = ((pos[0] - self.origin_m[0]) / self.cell_size_m).floor() as isize;
        let iy = ((pos[1] - self.origin_m[1]) / self.cell_size_m).floor() as isize;
        let iz = ((pos[2] - self.origin_m[2]) / self.cell_size_m).floor() as isize;
        if ix >= 0
            && iy >= 0
            && iz >= 0
            && (ix as usize) < LBM_TIER_NX
            && (iy as usize) < LBM_TIER_NY
            && (iz as usize) < LBM_TIER_NZ
        {
            Some((ix as usize, iy as usize, iz as usize))
        } else {
            None
        }
    }
}

/// 3-Tier `fp16` Clipmap LBM / Multigrid PAD Wind Cascade (`64x32x64` per tier) with
/// partial bounce-back porous drag ($\mathbf{F}_{\text{drag}} = -\rho_0 C_d \text{PAD} |\mathbf{u}| \mathbf{u}$),
/// vorticity $|\nabla \times \mathbf{u}|$, and Moonshot #5 volatile floral scent filament advection.
#[derive(Clone, Debug)]
pub struct LbmWindCascadeGpu {
    pub tiers: [LbmWindTier; LBM_TIER_COUNT],
    pub ambient_wind: [f32; 3],
    pub pad_drag_cd: f32,
    pub air_density_rho0: f32,
    pub omega_bgk: f32,
}

impl LbmWindCascadeGpu {
    /// Construct a 3-tier clipmap LBM wind cascade (`64x32x64` per tier with `4x` tier scaling).
    #[must_use]
    pub fn new(tier0_cell_size_m: f32, ambient_wind: [f32; 3]) -> Self {
        let c0 = tier0_cell_size_m.max(0.25);
        let c1 = c0 * 4.0;
        let c2 = c1 * 4.0;
        Self {
            tiers: [
                LbmWindTier::new([0.0, 0.0, 0.0], c0, ambient_wind),
                LbmWindTier::new([0.0, 0.0, 0.0], c1, ambient_wind),
                LbmWindTier::new([0.0, 0.0, 0.0], c2, ambient_wind),
            ],
            ambient_wind,
            pad_drag_cd: 0.65,
            air_density_rho0: 1.225,
            omega_bgk: 1.25,
        }
    }

    /// Inject Plant Area Density $\text{PAD}(\mathbf{x})$ porous canopy drag inside a world sphere.
    pub fn inject_pad_sphere(
        &mut self,
        tier_idx: usize,
        center: [f32; 3],
        radius_m: f32,
        pad_value: f32,
    ) {
        let Some(tier) = self.tiers.get_mut(tier_idx) else {
            return;
        };
        let r2 = radius_m.max(0.1) * radius_m.max(0.1);
        for z in 0..LBM_TIER_NZ {
            let wz = tier.origin_m[2] + (z as f32 + 0.5) * tier.cell_size_m;
            let dz = wz - center[2];
            for y in 0..LBM_TIER_NY {
                let wy = tier.origin_m[1] + (y as f32 + 0.5) * tier.cell_size_m;
                let dy = wy - center[1];
                for x in 0..LBM_TIER_NX {
                    let wx = tier.origin_m[0] + (x as f32 + 0.5) * tier.cell_size_m;
                    let dx = wx - center[0];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r2 {
                        let falloff = 1.0 - (d2 / r2).sqrt();
                        let idx = LbmWindTier::idx(x, y, z);
                        let (cur_pad, cur_src) = unpack_f16x2(tier.env[idx].pad_and_src);
                        tier.env[idx].pad_and_src =
                            pack_f16x2((cur_pad + pad_value * falloff).clamp(0.0, 12.0), cur_src);
                    }
                }
            }
        }
    }

    /// Inject volatile floral scent source emission inside `tier_idx` (Moonshot #5).
    pub fn inject_floral_scent(
        &mut self,
        tier_idx: usize,
        center: [f32; 3],
        radius_m: f32,
        scent_rate: f32,
    ) {
        let Some(tier) = self.tiers.get_mut(tier_idx) else {
            return;
        };
        let r2 = radius_m.max(0.1) * radius_m.max(0.1);
        for z in 0..LBM_TIER_NZ {
            let wz = tier.origin_m[2] + (z as f32 + 0.5) * tier.cell_size_m;
            let dz = wz - center[2];
            for y in 0..LBM_TIER_NY {
                let wy = tier.origin_m[1] + (y as f32 + 0.5) * tier.cell_size_m;
                let dy = wy - center[1];
                for x in 0..LBM_TIER_NX {
                    let wx = tier.origin_m[0] + (x as f32 + 0.5) * tier.cell_size_m;
                    let dx = wx - center[0];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r2 {
                        let falloff = 1.0 - (d2 / r2).sqrt();
                        let idx = LbmWindTier::idx(x, y, z);
                        let (cur_pad, cur_src) = unpack_f16x2(tier.env[idx].pad_and_src);
                        let (cur_scent, cur_up) = unpack_f16x2(tier.env[idx].scent_and_updraft);
                        let add = scent_rate * falloff;
                        tier.env[idx].pad_and_src =
                            pack_f16x2(cur_pad, (cur_src + add).clamp(0.0, 10.0));
                        tier.env[idx].scent_and_updraft =
                            pack_f16x2((cur_scent + add).clamp(0.0, 10.0), cur_up);
                    }
                }
            }
        }
    }

    /// CPU reference step for one `64x32x64` tier (D3Q19 pull-stream + BGK + PAD partial
    /// bounce-back drag + central-difference vorticity + Moonshot #5 floral scent advection).
    pub fn step_cpu_tier(&mut self, tier_idx: usize, dt: f32) {
        let Some(tier) = self.tiers.get_mut(tier_idx) else {
            return;
        };
        let omega = self.omega_bgk.clamp(0.5, 1.9);
        let cd = self.pad_drag_cd.max(0.0);
        let rho0 = self.air_density_rho0.max(0.1);
        let amb = self.ambient_wind;
        let inv_lat = 1.0 / 0.012;

        // Pass 1: D3Q19 pull-streaming + PAD partial bounce-back + BGK collision.
        for z in 0..LBM_TIER_NZ {
            for y in 0..LBM_TIER_NY {
                for x in 0..LBM_TIER_NX {
                    let idx = LbmWindTier::idx(x, y, z);
                    let is_boundary = x == 0
                        || y == 0
                        || z == 0
                        || x + 1 == LBM_TIER_NX
                        || y + 1 == LBM_TIER_NY
                        || z + 1 == LBM_TIER_NZ;
                    if is_boundary {
                        tier.scratch[idx] = LbmWindTier::make_equilibrium_cell(amb, 0.0);
                        continue;
                    }

                    let mut f = [0.0_f32; 19];
                    for (i, d) in D3Q19_DIRS.iter().enumerate() {
                        let nx = (x as i32 - d[0]) as usize;
                        let ny = (y as i32 - d[1]) as usize;
                        let nz = (z as i32 - d[2]) as usize;
                        let n_cell = &tier.cells[LbmWindTier::idx(nx, ny, nz)];
                        let word = n_cell.f_fp16[i / 2];
                        let (lo, hi) = unpack_f16x2(word);
                        f[i] = if i % 2 == 0 { lo } else { hi };
                    }

                    let mut rho = 0.0_f32;
                    let mut mom = [0.0_f32; 3];
                    for (i, d) in D3Q19_DIRS.iter().enumerate() {
                        rho += f[i];
                        mom[0] += (d[0] as f32) * f[i];
                        mom[1] += (d[1] as f32) * f[i];
                        mom[2] += (d[2] as f32) * f[i];
                    }
                    let inv_rho = 1.0 / rho.max(0.25);
                    let mut u_phys = [
                        mom[0] * inv_rho * inv_lat,
                        mom[1] * inv_rho * inv_lat,
                        mom[2] * inv_rho * inv_lat,
                    ];

                    let (pad, _src) = unpack_f16x2(tier.env[idx].pad_and_src);
                    let (_scent, updraft) = unpack_f16x2(tier.env[idx].scent_and_updraft);
                    u_phys[1] += updraft * dt.max(0.0);

                    // F_drag = -rho0 * Cd * PAD * |u| * u
                    let speed =
                        (u_phys[0] * u_phys[0] + u_phys[1] * u_phys[1] + u_phys[2] * u_phys[2])
                            .sqrt();
                    let drag_k = (rho0 * cd * pad * speed * dt.max(0.0)).clamp(0.0, 0.92);
                    for v in &mut u_phys {
                        *v *= 1.0 - drag_k;
                    }

                    // Partial bounce-back blending alpha = (PAD * Cd) / (1 + PAD * Cd)
                    let alpha_pbb = ((pad * cd) / (1.0 + pad * cd)).clamp(0.0, 0.85);
                    let lu = [
                        (u_phys[0] * 0.012).clamp(-0.22, 0.22),
                        (u_phys[1] * 0.012).clamp(-0.22, 0.22),
                        (u_phys[2] * 0.012).clamp(-0.22, 0.22),
                    ];
                    let u2 = lu[0] * lu[0] + lu[1] * lu[1] + lu[2] * lu[2];

                    let mut f_out = [0.0_f32; 20];
                    for i in 0..19 {
                        let cu = (D3Q19_DIRS[i][0] as f32) * lu[0]
                            + (D3Q19_DIRS[i][1] as f32) * lu[1]
                            + (D3Q19_DIRS[i][2] as f32) * lu[2];
                        let feq =
                            D3Q19_WEIGHTS[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                        let f_coll = f[i] + omega * (feq - f[i]);
                        f_out[i] = f_coll * (1.0 - alpha_pbb) + f[D3Q19_OPP[i]] * alpha_pbb;
                    }

                    let mut words = [0u32; 10];
                    for p in 0..10 {
                        words[p] = pack_f16x2(f_out[p * 2], f_out[p * 2 + 1]);
                    }
                    tier.scratch[idx] = LbmCellFp16 {
                        f_fp16: words,
                        vel_vort_fp16: [
                            pack_f16x2(u_phys[0], u_phys[1]),
                            pack_f16x2(u_phys[2], 0.0),
                        ],
                    };
                }
            }
        }
        std::mem::swap(&mut tier.cells, &mut tier.scratch);

        // Pass 2: Central-difference vorticity |curl(u)| + Moonshot #5 volatile floral scent advection.
        let inv_2h = 1.0 / (2.0 * tier.cell_size_m);
        let mut new_scents = vec![0.0_f32; LBM_TIER_CELLS];
        for z in 1..(LBM_TIER_NZ - 1) {
            for y in 1..(LBM_TIER_NY - 1) {
                for x in 1..(LBM_TIER_NX - 1) {
                    let idx = LbmWindTier::idx(x, y, z);
                    let read_u = |cx: usize, cy: usize, cz: usize| -> [f32; 3] {
                        let c = &tier.cells[LbmWindTier::idx(cx, cy, cz)];
                        let (ux, uy) = unpack_f16x2(c.vel_vort_fp16[0]);
                        let (uz, _) = unpack_f16x2(c.vel_vort_fp16[1]);
                        [ux, uy, uz]
                    };
                    let u_c = read_u(x, y, z);
                    let ux_p = read_u(x + 1, y, z);
                    let ux_m = read_u(x - 1, y, z);
                    let uy_p = read_u(x, y + 1, z);
                    let uy_m = read_u(x, y - 1, z);
                    let uz_p = read_u(x, y, z + 1);
                    let uz_m = read_u(x, y, z - 1);

                    let curl_x = (uy_p[2] - uy_m[2] - (uz_p[1] - uz_m[1])) * inv_2h;
                    let curl_y = (uz_p[0] - uz_m[0] - (ux_p[2] - ux_m[2])) * inv_2h;
                    let curl_z = (ux_p[1] - ux_m[1] - (uy_p[0] - uy_m[0])) * inv_2h;
                    let vort_mag = (curl_x * curl_x + curl_y * curl_y + curl_z * curl_z).sqrt();

                    tier.cells[idx].vel_vort_fp16[1] = pack_f16x2(u_c[2], vort_mag);

                    // Semi-Lagrangian scent filament backtrace
                    let bx = (x as f32 - u_c[0] * dt / tier.cell_size_m)
                        .clamp(0.0, (LBM_TIER_NX - 2) as f32);
                    let by = (y as f32 - u_c[1] * dt / tier.cell_size_m)
                        .clamp(0.0, (LBM_TIER_NY - 2) as f32);
                    let bz = (z as f32 - u_c[2] * dt / tier.cell_size_m)
                        .clamp(0.0, (LBM_TIER_NZ - 2) as f32);
                    let ix = bx as usize;
                    let iy = by as usize;
                    let iz = bz as usize;
                    let tx = bx - ix as f32;
                    let ty = by - iy as f32;
                    let tz = bz - iz as f32;

                    let s_at = |cx: usize, cy: usize, cz: usize| -> f32 {
                        unpack_f16x2(tier.env[LbmWindTier::idx(cx, cy, cz)].scent_and_updraft).0
                    };
                    let c00 = s_at(ix, iy, iz) * (1.0 - tx) + s_at(ix + 1, iy, iz) * tx;
                    let c10 = s_at(ix, iy + 1, iz) * (1.0 - tx) + s_at(ix + 1, iy + 1, iz) * tx;
                    let c01 = s_at(ix, iy, iz + 1) * (1.0 - tx) + s_at(ix + 1, iy, iz + 1) * tx;
                    let c11 =
                        s_at(ix, iy + 1, iz + 1) * (1.0 - tx) + s_at(ix + 1, iy + 1, iz + 1) * tx;
                    let advected = (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz)
                        + (c01 * (1.0 - ty) + c11 * ty) * tz;

                    let (_, src_rate) = unpack_f16x2(tier.env[idx].pad_and_src);
                    let decay = (-0.15 * dt.max(0.0)).exp();
                    new_scents[idx] = (advected * decay + src_rate * dt.max(0.0)).clamp(0.0, 10.0);
                }
            }
        }
        for (idx, &scent) in new_scents.iter().enumerate().take(LBM_TIER_CELLS) {
            let (_, up) = unpack_f16x2(tier.env[idx].scent_and_updraft);
            tier.env[idx].scent_and_updraft = pack_f16x2(scent, up);
        }
    }

    /// Execute one LBM tier step on GPU via [`LBM_WIND_CASCADE_WGSL`].
    pub fn step_gpu_tier(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        tier_idx: usize,
        dt: f32,
        readback: bool,
    ) -> Result<bool, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            self.step_cpu_tier(tier_idx, dt);
            return Ok(false);
        };
        let Some(tier) = self.tiers.get_mut(tier_idx) else {
            return Ok(false);
        };

        let u = LbmStepUniforms {
            ambient_and_dt: [
                self.ambient_wind[0],
                self.ambient_wind[1],
                self.ambient_wind[2],
                dt.max(0.0),
            ],
            physics: [
                self.omega_bgk,
                self.pad_drag_cd,
                self.air_density_rho0,
                tier.cell_size_m,
            ],
            dims: [
                LBM_TIER_NX as u32,
                LBM_TIER_NY as u32,
                LBM_TIER_NZ as u32,
                0,
            ],
        };

        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "lbm_wind_bgl",
            &[B::Uniform, B::StorageRo, B::StorageRw, B::StorageRw],
        );
        let mut pipes = create_compute_pipelines(
            device,
            "lbm_wind_cascade_wgsl",
            LBM_WIND_CASCADE_WGSL,
            &bgl,
            &["cs_lbm_wind_step", "cs_lbm_vorticity_and_scent"],
            None,
        );
        let vort_pipe = pipes.pop().expect("vort_pipe");
        let step_pipe = pipes.pop().expect("step_pipe");

        let mut pool = GpuBufferPool::new();
        let cells_bytes = (LBM_TIER_CELLS * std::mem::size_of::<LbmCellFp16>()) as u64;
        let env_bytes = (LBM_TIER_CELLS * std::mem::size_of::<LbmEnvFp16>()) as u64;
        let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;

        pool.write_pod(device, queue, "lbm_u", &u, wgpu::BufferUsages::UNIFORM);
        pool.write_slice(
            device,
            queue,
            "lbm_in",
            &tier.cells,
            wgpu::BufferUsages::STORAGE,
        );
        pool.ensure_storage(device, "lbm_out", cells_bytes, wgpu::BufferUsages::COPY_SRC);
        pool.write_slice(device, queue, "lbm_env", &tier.env, rw_src);

        let _ = pool.ensure_buffer_bind_group(
            device,
            "lbm_bg",
            &bgl,
            &["lbm_u", "lbm_in", "lbm_out", "lbm_env"],
        );

        let wg = [
            (LBM_TIER_NX as u32).div_ceil(4),
            (LBM_TIER_NY as u32).div_ceil(4),
            (LBM_TIER_NZ as u32).div_ceil(4),
        ];
        let mut enc = ComputeEncoderHelper::new(device, "lbm_wind_enc");
        enc.dispatch(
            "cs_lbm_wind_step",
            &step_pipe,
            pool.bind_group("lbm_bg"),
            wg,
        );
        enc.dispatch(
            "cs_lbm_vorticity_and_scent",
            &vort_pipe,
            pool.bind_group("lbm_bg"),
            wg,
        );
        if readback {
            pool.ensure_readback(device, "lbm_rb_cells", cells_bytes);
            pool.ensure_readback(device, "lbm_rb_env", env_bytes);
            enc.copy_buf(
                pool.buffer("lbm_out"),
                pool.buffer("lbm_rb_cells"),
                cells_bytes,
            );
            enc.copy_buf(pool.buffer("lbm_env"), pool.buffer("lbm_rb_env"), env_bytes);
        }
        enc.submit(queue);

        if readback {
            let (rb_c, rb_e) = (pool.buffer("lbm_rb_cells"), pool.buffer("lbm_rb_env"));
            map_and_wait_read_buffers(device, &[rb_c, rb_e])?;
            let mut out_cells = Vec::with_capacity(LBM_TIER_CELLS);
            let mut out_env = Vec::with_capacity(LBM_TIER_CELLS);
            copy_mapped_pod_into(rb_c, LBM_TIER_CELLS, &mut out_cells)?;
            copy_mapped_pod_into(rb_e, LBM_TIER_CELLS, &mut out_env)?;
            tier.cells.copy_from_slice(&out_cells);
            tier.env.copy_from_slice(&out_env);
        }
        Ok(true)
    }

    /// Sample wind velocity (m/s) at `world_pos`, cascading from finest Tier 0 to Tier 2.
    #[must_use]
    pub fn sample_wind(&self, world_pos: [f32; 3]) -> [f32; 3] {
        for tier in &self.tiers {
            if let Some((x, y, z)) = tier.world_to_grid(world_pos) {
                let c = &tier.cells[LbmWindTier::idx(x, y, z)];
                let (ux, uy) = unpack_f16x2(c.vel_vort_fp16[0]);
                let (uz, _) = unpack_f16x2(c.vel_vort_fp16[1]);
                return [ux, uy, uz];
            }
        }
        self.ambient_wind
    }

    /// Sample vorticity magnitude $|\nabla \times \mathbf{u}|$ (1/s) at `world_pos`.
    #[must_use]
    pub fn sample_vorticity(&self, world_pos: [f32; 3]) -> f32 {
        for tier in &self.tiers {
            if let Some((x, y, z)) = tier.world_to_grid(world_pos) {
                let c = &tier.cells[LbmWindTier::idx(x, y, z)];
                return unpack_f16x2(c.vel_vort_fp16[1]).1;
            }
        }
        0.0
    }

    /// Sample Moonshot #5 volatile floral scent concentration at `world_pos`.
    #[must_use]
    pub fn sample_scent(&self, world_pos: [f32; 3]) -> f32 {
        for tier in &self.tiers {
            if let Some((x, y, z)) = tier.world_to_grid(world_pos) {
                return unpack_f16x2(tier.env[LbmWindTier::idx(x, y, z)].scent_and_updraft).0;
            }
        }
        0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct LbmStepUniforms {
    ambient_and_dt: [f32; 4],
    physics: [f32; 4],
    dims: [u32; 4],
}

/// WGSL compute shader for 3-tier `fp16` (`pack2x16float`/`unpack2x16float`) `64x32x64`
/// D3Q19 PAD wind cascade, vorticity, and Moonshot #5 floral scent advection.
pub const LBM_WIND_CASCADE_WGSL: &str = r#"
struct LbmStepUniforms {
    ambient_and_dt: vec4<f32>,
    physics: vec4<f32>,
    dims: vec4<u32>,
};

struct LbmCellFp16 {
    f_fp16: array<u32, 10>,
    vel_vort_fp16: array<u32, 2>,
};

struct LbmEnvFp16 {
    pad_and_src: u32,
    scent_and_updraft: u32,
};

@group(0) @binding(0) var<uniform> u: LbmStepUniforms;
@group(0) @binding(1) var<storage, read> cells_in: array<LbmCellFp16>;
@group(0) @binding(2) var<storage, read_write> cells_out: array<LbmCellFp16>;
@group(0) @binding(3) var<storage, read_write> env: array<LbmEnvFp16>;

fn cell_idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * u.dims.y + y) * u.dims.x + x;
}

fn d3q19_dir(i: u32) -> vec3<i32> {
    switch i {
        case 0u: { return vec3<i32>(0, 0, 0); }
        case 1u: { return vec3<i32>(1, 0, 0); }
        case 2u: { return vec3<i32>(-1, 0, 0); }
        case 3u: { return vec3<i32>(0, 1, 0); }
        case 4u: { return vec3<i32>(0, -1, 0); }
        case 5u: { return vec3<i32>(0, 0, 1); }
        case 6u: { return vec3<i32>(0, 0, -1); }
        case 7u: { return vec3<i32>(1, 1, 0); }
        case 8u: { return vec3<i32>(-1, -1, 0); }
        case 9u: { return vec3<i32>(1, -1, 0); }
        case 10u: { return vec3<i32>(-1, 1, 0); }
        case 11u: { return vec3<i32>(1, 0, 1); }
        case 12u: { return vec3<i32>(-1, 0, -1); }
        case 13u: { return vec3<i32>(1, 0, -1); }
        case 14u: { return vec3<i32>(-1, 0, 1); }
        case 15u: { return vec3<i32>(0, 1, 1); }
        case 16u: { return vec3<i32>(0, -1, -1); }
        case 17u: { return vec3<i32>(0, 1, -1); }
        default: { return vec3<i32>(0, -1, 1); }
    }
}

fn d3q19_weight(i: u32) -> f32 {
    if i == 0u { return 1.0 / 3.0; }
    if i <= 6u { return 1.0 / 18.0; }
    return 1.0 / 36.0;
}

fn d3q19_opp(i: u32) -> u32 {
    if i == 0u { return 0u; }
    if (i & 1u) == 1u { return i + 1u; }
    return i - 1u;
}

@compute @workgroup_size(4, 4, 4)
fn cs_lbm_wind_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.dims.x || gid.y >= u.dims.y || gid.z >= u.dims.z {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let is_bnd = gid.x == 0u || gid.y == 0u || gid.z == 0u
        || gid.x + 1u == u.dims.x || gid.y + 1u == u.dims.y || gid.z + 1u == u.dims.z;

    if is_bnd {
        var c_out = cells_in[idx];
        c_out.vel_vort_fp16[0] = pack2x16float(u.ambient_and_dt.xy);
        c_out.vel_vort_fp16[1] = pack2x16float(vec2<f32>(u.ambient_and_dt.z, 0.0));
        cells_out[idx] = c_out;
        return;
    }

    var f: array<f32, 19>;
    var rho = 0.0;
    var mom = vec3<f32>(0.0);
    for (var i = 0u; i < 19u; i = i + 1u) {
        let d = d3q19_dir(i);
        let nx = u32(i32(gid.x) - d.x);
        let ny = u32(i32(gid.y) - d.y);
        let nz = u32(i32(gid.z) - d.z);
        let n_idx = cell_idx(nx, ny, nz);
        let pair = unpack2x16float(cells_in[n_idx].f_fp16[i / 2u]);
        let fi = select(pair.y, pair.x, (i & 1u) == 0u);
        f[i] = fi;
        rho += fi;
        mom += vec3<f32>(f32(d.x), f32(d.y), f32(d.z)) * fi;
    }

    let inv_rho = 1.0 / max(rho, 0.25);
    let inv_lat = 1.0 / 0.012;
    var u_phys = mom * (inv_rho * inv_lat);

    let ev = env[idx];
    let pad_src = unpack2x16float(ev.pad_and_src);
    let scent_up = unpack2x16float(ev.scent_and_updraft);
    u_phys.y += scent_up.y * max(u.ambient_and_dt.w, 0.0);

    let spd = length(u_phys);
    let drag_k = clamp(u.physics.z * u.physics.y * pad_src.x * spd * max(u.ambient_and_dt.w, 0.0), 0.0, 0.92);
    u_phys *= (1.0 - drag_k);

    let alpha_pbb = clamp((pad_src.x * u.physics.y) / (1.0 + pad_src.x * u.physics.y), 0.0, 0.85);
    let lu = clamp(u_phys * 0.012, vec3<f32>(-0.22), vec3<f32>(0.22));
    let u2 = dot(lu, lu);
    let omega = clamp(u.physics.x, 0.5, 1.9);

    var f_post: array<f32, 20>;
    f_post[19] = 0.0;
    for (var i = 0u; i < 19u; i = i + 1u) {
        let d = d3q19_dir(i);
        let cu = dot(vec3<f32>(f32(d.x), f32(d.y), f32(d.z)), lu);
        let feq = d3q19_weight(i) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        let f_coll = f[i] + omega * (feq - f[i]);
        f_post[i] = f_coll * (1.0 - alpha_pbb) + f[d3q19_opp(i)] * alpha_pbb;
    }

    var out_c: LbmCellFp16;
    for (var p = 0u; p < 10u; p = p + 1u) {
        out_c.f_fp16[p] = pack2x16float(vec2<f32>(f_post[p * 2u], f_post[p * 2u + 1u]));
    }
    out_c.vel_vort_fp16[0] = pack2x16float(u_phys.xy);
    out_c.vel_vort_fp16[1] = pack2x16float(vec2<f32>(u_phys.z, 0.0));
    cells_out[idx] = out_c;
}

fn read_u(x: u32, y: u32, z: u32) -> vec3<f32> {
    let c = cells_out[cell_idx(x, y, z)];
    let a = unpack2x16float(c.vel_vort_fp16[0]);
    let b = unpack2x16float(c.vel_vort_fp16[1]);
    return vec3<f32>(a.x, a.y, b.x);
}

@compute @workgroup_size(4, 4, 4)
fn cs_lbm_vorticity_and_scent(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x == 0u || gid.y == 0u || gid.z == 0u
        || gid.x + 1u >= u.dims.x || gid.y + 1u >= u.dims.y || gid.z + 1u >= u.dims.z {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let inv_2h = 1.0 / (2.0 * max(u.physics.w, 0.1));
    let u_c = read_u(gid.x, gid.y, gid.z);
    let ux_p = read_u(gid.x + 1u, gid.y, gid.z);
    let ux_m = read_u(gid.x - 1u, gid.y, gid.z);
    let uy_p = read_u(gid.x, gid.y + 1u, gid.z);
    let uy_m = read_u(gid.x, gid.y - 1u, gid.z);
    let uz_p = read_u(gid.x, gid.y, gid.z + 1u);
    let uz_m = read_u(gid.x, gid.y, gid.z - 1u);

    let curl = vec3<f32>(
        (uy_p.z - uy_m.z - (uz_p.y - uz_m.y)) * inv_2h,
        (uz_p.x - uz_m.x - (ux_p.z - ux_m.z)) * inv_2h,
        (ux_p.y - ux_m.y - (uy_p.x - uy_m.x)) * inv_2h
    );
    cells_out[idx].vel_vort_fp16[1] = pack2x16float(vec2<f32>(u_c.z, length(curl)));

    let dt = max(u.ambient_and_dt.w, 0.0);
    let cs = max(u.physics.w, 0.1);
    let bpos = clamp(
        vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) - u_c * (dt / cs),
        vec3<f32>(0.0),
        vec3<f32>(f32(u.dims.x - 2u), f32(u.dims.y - 2u), f32(u.dims.z - 2u))
    );
    let ix = u32(bpos.x);
    let iy = u32(bpos.y);
    let iz = u32(bpos.z);
    let s0 = unpack2x16float(env[cell_idx(ix, iy, iz)].scent_and_updraft).x;
    let pad_src = unpack2x16float(env[idx].pad_and_src);
    let old_su = unpack2x16float(env[idx].scent_and_updraft);
    let new_scent = clamp(s0 * exp(-0.15 * dt) + pad_src.y * dt, 0.0, 10.0);
    env[idx].scent_and_updraft = pack2x16float(vec2<f32>(new_scent, old_su.y));
}
"#;

// ============================================================================
// 8. GPU NiagaraGasGrid3D (3D Eulerian Smoke / Steam / Buoyancy)
// ============================================================================

/// Packed 32-byte voxel cell for [`NiagaraGasGrid3D`] (`vel.xyz + density`, `temp + 3 pads`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GasGridVoxel32 {
    pub vel_density: [f32; 4],
    pub temp_vort: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GasGridVoxel32>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GasGridUniforms {
    wind_and_dt: [f32; 4],
    buoyancy_and_cs: [f32; 4],
    dims: [u32; 4],
}

/// 3D Eulerian gas/smoke/steam solver running 100% on GPU via [`WGSL_NIAGARA_GAS_3D`]
/// with deterministic CPU fallback.
#[derive(Clone, Debug)]
pub struct NiagaraGasGrid3D {
    pub dims: [u32; 3],
    pub cell_size_m: f32,
    pub voxels: Vec<GasGridVoxel32>,
    pub buoyancy_alpha: f32,
    pub dissipation: f32,
}

impl NiagaraGasGrid3D {
    #[must_use]
    pub fn new(dims: [u32; 3], cell_size_m: f32) -> Self {
        let nx = dims[0].clamp(4, 64);
        let ny = dims[1].clamp(4, 64);
        let nz = dims[2].clamp(4, 64);
        let total = (nx * ny * nz) as usize;
        Self {
            dims: [nx, ny, nz],
            cell_size_m: cell_size_m.max(0.1),
            voxels: vec![GasGridVoxel32::default(); total],
            buoyancy_alpha: 0.45,
            dissipation: 0.96,
        }
    }

    #[inline]
    fn idx(&self, x: u32, y: u32, z: u32) -> usize {
        ((z * self.dims[1] + y) * self.dims[0] + x) as usize
    }

    /// Inject a buoyant smoke/steam plume inside a world sphere.
    pub fn inject_plume(&mut self, center: [f32; 3], radius_m: f32, density: f32, temp_c: f32) {
        let r2 = radius_m.max(0.1) * radius_m.max(0.1);
        for z in 0..self.dims[2] {
            let wz = (z as f32 + 0.5) * self.cell_size_m;
            for y in 0..self.dims[1] {
                let wy = (y as f32 + 0.5) * self.cell_size_m;
                for x in 0..self.dims[0] {
                    let wx = (x as f32 + 0.5) * self.cell_size_m;
                    let dx = wx - center[0];
                    let dy = wy - center[1];
                    let dz = wz - center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r2 {
                        let w = 1.0 - (d2 / r2).sqrt();
                        let i = self.idx(x, y, z);
                        self.voxels[i].vel_density[3] =
                            (self.voxels[i].vel_density[3] + density * w).min(5.0);
                        self.voxels[i].temp_vort[0] =
                            (self.voxels[i].temp_vort[0] + temp_c * w).min(400.0);
                    }
                }
            }
        }
    }

    /// Sample interpolated density at world `pos`.
    #[must_use]
    pub fn sample_density(&self, pos: [f32; 3]) -> f32 {
        let ix = ((pos[0] / self.cell_size_m) as u32).min(self.dims[0] - 1);
        let iy = ((pos[1] / self.cell_size_m) as u32).min(self.dims[1] - 1);
        let iz = ((pos[2] / self.cell_size_m) as u32).min(self.dims[2] - 1);
        self.voxels[self.idx(ix, iy, iz)].vel_density[3]
    }

    /// CPU reference gas grid advection + thermal buoyancy step.
    pub fn step_cpu(&mut self, dt: f32, ambient_wind: [f32; 3]) {
        let [nx, ny, nz] = self.dims;
        let mut next = self.voxels.clone();
        let cs = self.cell_size_m;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = self.idx(x, y, z);
                    let cur = self.voxels[i];
                    let mut vx = cur.vel_density[0] * 0.9 + ambient_wind[0] * 0.1;
                    let mut vy = cur.vel_density[1] * 0.9
                        + ambient_wind[1] * 0.1
                        + cur.temp_vort[0] * self.buoyancy_alpha * dt * 0.02;
                    let mut vz = cur.vel_density[2] * 0.9 + ambient_wind[2] * 0.1;

                    let bx = (x as f32 - vx * dt / cs).clamp(0.0, (nx - 1) as f32) as u32;
                    let by = (y as f32 - vy * dt / cs).clamp(0.0, (ny - 1) as f32) as u32;
                    let bz = (z as f32 - vz * dt / cs).clamp(0.0, (nz - 1) as f32) as u32;
                    let back = self.voxels[self.idx(bx, by, bz)];
                    if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                        vx *= 0.5;
                        vy *= 0.5;
                        vz *= 0.5;
                    }
                    next[i].vel_density = [vx, vy, vz, back.vel_density[3] * self.dissipation];
                    next[i].temp_vort[0] = back.temp_vort[0] * self.dissipation;
                }
            }
        }
        self.voxels = next;
    }

    /// Execute one gas grid step on GPU via [`WGSL_NIAGARA_GAS_3D`].
    pub fn step_gpu(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
        ambient_wind: [f32; 3],
        readback: bool,
    ) -> Result<bool, RenderHardwareError> {
        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            self.step_cpu(dt, ambient_wind);
            return Ok(false);
        };

        let u = GasGridUniforms {
            wind_and_dt: [
                ambient_wind[0],
                ambient_wind[1],
                ambient_wind[2],
                dt.max(0.0),
            ],
            buoyancy_and_cs: [self.buoyancy_alpha, self.dissipation, self.cell_size_m, 0.0],
            dims: [self.dims[0], self.dims[1], self.dims[2], 0],
        };

        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "niagara_gas_bgl",
            &[B::Uniform, B::StorageRo, B::StorageRw],
        );
        let pipe = create_compute_pipelines(
            device,
            "wgsl_niagara_gas_3d",
            WGSL_NIAGARA_GAS_3D,
            &bgl,
            &["cs_niagara_gas_3d_step"],
            None,
        )
        .pop()
        .expect("cs_niagara_gas_3d_step");

        let mut pool = GpuBufferPool::new();
        let bytes = std::mem::size_of_val(self.voxels.as_slice()) as u64;
        pool.write_pod(device, queue, "gas_u", &u, wgpu::BufferUsages::UNIFORM);
        pool.write_slice(
            device,
            queue,
            "gas_in",
            &self.voxels,
            wgpu::BufferUsages::STORAGE,
        );
        pool.ensure_storage(
            device,
            "gas_out",
            bytes.max(16),
            wgpu::BufferUsages::COPY_SRC,
        );
        let _ =
            pool.ensure_buffer_bind_group(device, "gas_bg", &bgl, &["gas_u", "gas_in", "gas_out"]);

        let wg = [
            self.dims[0].div_ceil(4),
            self.dims[1].div_ceil(4),
            self.dims[2].div_ceil(4),
        ];
        let mut enc = ComputeEncoderHelper::new(device, "niagara_gas_enc");
        enc.dispatch(
            "cs_niagara_gas_3d_step",
            &pipe,
            pool.bind_group("gas_bg"),
            wg,
        );
        if readback {
            pool.ensure_readback(device, "gas_rb", bytes.max(16));
            enc.copy_buf(pool.buffer("gas_out"), pool.buffer("gas_rb"), bytes);
        }
        enc.submit(queue);

        if readback {
            let rb = pool.buffer("gas_rb");
            map_and_wait_read_buffers(device, &[rb])?;
            let mut out = Vec::with_capacity(self.voxels.len());
            copy_mapped_pod_into(rb, self.voxels.len(), &mut out)?;
            self.voxels.copy_from_slice(&out);
        }
        Ok(true)
    }
}

/// WGSL compute shader for 3D Eulerian smoke/gas/buoyancy simulation (`NiagaraGasGrid3D`).
pub const WGSL_NIAGARA_GAS_3D: &str = r#"
struct GasGridUniforms {
    wind_and_dt: vec4<f32>,
    buoyancy_and_cs: vec4<f32>,
    dims: vec4<u32>,
};

struct GasGridVoxel32 {
    vel_density: vec4<f32>,
    temp_vort: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GasGridUniforms;
@group(0) @binding(1) var<storage, read> grid_in: array<GasGridVoxel32>;
@group(0) @binding(2) var<storage, read_write> grid_out: array<GasGridVoxel32>;

fn gas_idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * u.dims.y + y) * u.dims.x + x;
}

@compute @workgroup_size(4, 4, 4)
fn cs_niagara_gas_3d_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.dims.x || gid.y >= u.dims.y || gid.z >= u.dims.z {
        return;
    }
    let idx = gas_idx(gid.x, gid.y, gid.z);
    let cur = grid_in[idx];
    let dt = max(u.wind_and_dt.w, 0.0);
    let cs = max(u.buoyancy_and_cs.z, 0.1);
    let diss = u.buoyancy_and_cs.y;

    var vel = cur.vel_density.xyz * 0.9 + u.wind_and_dt.xyz * 0.1;
    vel.y += cur.temp_vort.x * u.buoyancy_and_cs.x * dt * 0.02;

    let bx = u32(clamp(f32(gid.x) - vel.x * dt / cs, 0.0, f32(u.dims.x - 1u)));
    let by = u32(clamp(f32(gid.y) - vel.y * dt / cs, 0.0, f32(u.dims.y - 1u)));
    let bz = u32(clamp(f32(gid.z) - vel.z * dt / cs, 0.0, f32(u.dims.z - 1u)));
    let back = grid_in[gas_idx(bx, by, bz)];

    if gid.x == 0u || gid.y == 0u || gid.z == 0u
        || gid.x + 1u == u.dims.x || gid.y + 1u == u.dims.y || gid.z + 1u == u.dims.z {
        vel *= 0.5;
    }

    var out_v: GasGridVoxel32;
    out_v.vel_density = vec4<f32>(vel, back.vel_density.w * diss);
    out_v.temp_vort = vec4<f32>(back.temp_vort.x * diss, cur.temp_vort.y, cur.temp_vort.z, cur.temp_vort.w);
    grid_out[idx] = out_v;
}
"#;

/// Unified VFX World orchestrating `LbmWindCascadeGpu`, `NiagaraGasGrid3D`, and
/// `GpuContinuumParticle` swarms on CPU & GPU (`Tier 0` substrate).
#[derive(Clone, Debug)]
pub struct ContinuumVfxWorld {
    pub wind_cascade: LbmWindCascadeGpu,
    pub gas_grid: NiagaraGasGrid3D,
    pub emitter_config: ContinuumEmitterConfig,
    pub particles: Vec<GpuContinuumParticle>,
    pub time_secs: f32,
}

impl ContinuumVfxWorld {
    /// Create a new [`ContinuumVfxWorld`] with default `LbmWindCascadeGpu` and `NiagaraGasGrid3D`.
    #[must_use]
    pub fn new(
        tier0_cell_size_m: f32,
        ambient_wind: [f32; 3],
        gas_dims: [u32; 3],
        gas_cell_size_m: f32,
    ) -> Self {
        Self {
            wind_cascade: LbmWindCascadeGpu::new(tier0_cell_size_m, ambient_wind),
            gas_grid: NiagaraGasGrid3D::new(gas_dims, gas_cell_size_m),
            emitter_config: ContinuumEmitterConfig::default(),
            particles: Vec::new(),
            time_secs: 0.0,
        }
    }

    /// Advance LBM wind cascade tier 0, Eulerian gas grid, and continuum particles on CPU.
    pub fn step_cpu(&mut self, dt: f32) -> ContinuumStepOutput {
        let dt = dt.max(0.0);
        self.time_secs += dt;
        self.wind_cascade.step_cpu_tier(0, dt);
        let center_wind = self.wind_cascade.sample_wind([
            self.gas_grid.dims[0] as f32 * 0.5 * self.gas_grid.cell_size_m,
            self.gas_grid.dims[1] as f32 * 0.5 * self.gas_grid.cell_size_m,
            self.gas_grid.dims[2] as f32 * 0.5 * self.gas_grid.cell_size_m,
        ]);
        self.gas_grid.step_cpu(dt, center_wind);
        let out =
            step_continuum_particles_cpu(&self.particles, &self.emitter_config, dt, self.time_secs);
        self.particles = out.particles.clone();
        out
    }

    /// Advance LBM wind cascade, Eulerian gas grid, and continuum particles on GPU (or CPU fallback).
    pub fn step_gpu(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
    ) -> Result<ContinuumStepOutput, RenderHardwareError> {
        let dt = dt.max(0.0);
        self.time_secs += dt;
        let _ = self.wind_cascade.step_gpu_tier(device_wrap, 0, dt, true)?;
        let center_wind = self.wind_cascade.sample_wind([
            self.gas_grid.dims[0] as f32 * 0.5 * self.gas_grid.cell_size_m,
            self.gas_grid.dims[1] as f32 * 0.5 * self.gas_grid.cell_size_m,
            self.gas_grid.dims[2] as f32 * 0.5 * self.gas_grid.cell_size_m,
        ]);
        let _ = self.gas_grid.step_gpu(device_wrap, dt, center_wind, true)?;
        let out = step_continuum_particles_gpu(
            device_wrap,
            &self.particles,
            &self.emitter_config,
            dt,
            self.time_secs,
        )?;
        self.particles = out.particles.clone();
        Ok(out)
    }
}

// ============================================================================
// 9. Moonshot #1 — GRES (16 B/plant vec4<u32> GPU-Resident Ecosystem Table)
// ============================================================================

/// Exact 16-byte (`vec4<u32>`) GPU-Resident Ecosystem Table entry (`GRES` Moonshot #1).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GresPlantRecord {
    /// `pack2x16float(world_x, world_z)`.
    pub pos_xz_fp16: u32,
    /// `pack2x16float(world_y, tr_ctsa_sun_transmittance)`.
    pub y_ctsa_fp16: u32,
    /// `[bloom_u8, nectar_u8, snow_load_u8, soil_moisture_u8]`.
    pub state_u8x4: u32,
    /// `species_id (16b) | stage (4b) | cooldown (4b) | flags (8b)`.
    pub species_stage_flags: u32,
}

const _: () = assert!(std::mem::size_of::<GresPlantRecord>() == 16);

impl GresPlantRecord {
    /// Pack a `16 B` `GRES` plant record with `TR-CTSA` floor sunlight transmittance.
    #[must_use]
    pub fn new(
        pos: [f32; 3],
        tr_ctsa_transmittance: f32,
        bloom: f32,
        nectar: f32,
        snow_load: f32,
        soil_moisture: f32,
        species_id: u16,
    ) -> Self {
        let b = (bloom.clamp(0.0, 1.0) * 255.0).round() as u32;
        let n = (nectar.clamp(0.0, 1.0) * 255.0).round() as u32;
        let s = (snow_load.clamp(0.0, 1.0) * 255.0).round() as u32;
        let m = (soil_moisture.clamp(0.0, 1.0) * 255.0).round() as u32;
        Self {
            pos_xz_fp16: pack_f16x2(pos[0], pos[2]),
            y_ctsa_fp16: pack_f16x2(pos[1], tr_ctsa_transmittance.clamp(0.0, 1.0)),
            state_u8x4: b | (n << 8) | (s << 16) | (m << 24),
            species_stage_flags: u32::from(species_id),
        }
    }

    #[must_use]
    pub fn bloom(&self) -> f32 {
        (self.state_u8x4 & 0xFF) as f32 / 255.0
    }

    #[must_use]
    pub fn nectar(&self) -> f32 {
        ((self.state_u8x4 >> 8) & 0xFF) as f32 / 255.0
    }

    #[must_use]
    pub fn snow_load(&self) -> f32 {
        ((self.state_u8x4 >> 16) & 0xFF) as f32 / 255.0
    }
}

/// 32-byte GPU-emitted particle burst request appended by [`WGSL_GRES_ECOSYSTEM_SWEEP`]
/// without waking CPU ECS (`burst_kind`: `0 = Pollen`, `1 = SnowAvalanche`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GresBurstSpawnRequest {
    pub pos_kind: [f32; 4],
    pub vel_count: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GresBurstSpawnRequest>() == 32);

/// Parameters for the staggered `1/16th`-per-frame `GRES` sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GresSweepConfig {
    pub frame_index: u32,
    pub wind_speed_mps: f32,
    pub tau_shed_m2_s2: f32,
    pub dt: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GresUniforms {
    wind_tau_dt: [f32; 4],
    counts: [u32; 4],
}

/// Output of [`step_gres_ecosystem_gpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct GresSweepOutput {
    pub burst_requests: Vec<GresBurstSpawnRequest>,
    pub used_hardware_gpu: bool,
}

/// WGSL compute shader performing the staggered `1/16th`-per-frame `GRES` sweep
/// (`idx % 16u == frame_index % 16u`) driven by `TR-CTSA` floor sunlight transmittance,
/// soil moisture, and LBM wind shear without waking CPU ECS.
pub const WGSL_GRES_ECOSYSTEM_SWEEP: &str = r#"
struct GresUniforms {
    wind_tau_dt: vec4<f32>,
    counts: vec4<u32>,
};

struct GresBurstSpawnRequest {
    pos_kind: vec4<f32>,
    vel_count: vec4<f32>,
};

struct GresCounters {
    burst_count: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> u: GresUniforms;
@group(0) @binding(1) var<storage, read_write> plants: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> bursts: array<GresBurstSpawnRequest>;
@group(0) @binding(3) var<storage, read_write> counters: GresCounters;

@compute @workgroup_size(64, 1, 1)
fn cs_gres_ecosystem_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts.x {
        return;
    }
    // Staggered 1/16th-per-frame GPU-resident ecosystem sweep.
    if (idx & 15u) != (u.counts.y & 15u) {
        return;
    }

    var rec = plants[idx];
    let xz = unpack2x16float(rec.x);
    let y_ctsa = unpack2x16float(rec.y);
    let ctsa = y_ctsa.y;

    let bloom_u = f32(rec.z & 0xFFu) / 255.0;
    let nectar_u = f32((rec.z >> 8u) & 0xFFu) / 255.0;
    let snow_u = f32((rec.z >> 16u) & 0xFFu) / 255.0;
    let moist_u = f32((rec.z >> 24u) & 0xFFu) / 255.0;

    let dt_eff = max(u.wind_tau_dt.z, 0.0) * 16.0;
    let wind_spd = u.wind_tau_dt.x;
    let u2 = wind_spd * wind_spd;
    let tau_shed = max(u.wind_tau_dt.y, 1.0);

    // 1. TR-CTSA sunlight transmittance + moisture drives bloom progression & nectar synthesis.
    let growth = clamp((ctsa - 0.20) * moist_u, 0.0, 1.0) * 0.08 * dt_eff;
    let new_bloom = clamp(bloom_u + growth, 0.0, 1.0);
    var new_nectar = clamp(nectar_u + growth * 0.65, 0.0, 1.0);

    // 2. Wind-shear snow shedding + pollen burst emission (0 CPU wakeups).
    var new_snow = snow_u;
    if u2 > tau_shed && snow_u > 0.08 {
        let shed = clamp(snow_u * 0.65, 0.0, snow_u);
        new_snow = snow_u - shed;
        let slot = atomicAdd(&counters.burst_count, 1u);
        if slot < u.counts.z {
            bursts[slot] = GresBurstSpawnRequest(
                vec4<f32>(xz.x, y_ctsa.x, xz.y, 1.0),
                vec4<f32>(wind_spd * 0.6, -1.5, 0.0, 16.0)
            );
        }
    } else if new_bloom > 0.45 && wind_spd > 2.5 && new_nectar > 0.15 {
        new_nectar = max(0.0, new_nectar - 0.03 * dt_eff);
        let slot = atomicAdd(&counters.burst_count, 1u);
        if slot < u.counts.z {
            bursts[slot] = GresBurstSpawnRequest(
                vec4<f32>(xz.x, y_ctsa.x, xz.y, 0.0),
                vec4<f32>(wind_spd * 0.8, 0.4, 0.0, 8.0)
            );
        }
    }

    let nb = u32(round(new_bloom * 255.0)) & 0xFFu;
    let nn = u32(round(new_nectar * 255.0)) & 0xFFu;
    let ns = u32(round(new_snow * 255.0)) & 0xFFu;
    let nm = (rec.z >> 24u) & 0xFFu;
    rec.z = nb | (nn << 8u) | (ns << 16u) | (nm << 24u);
    plants[idx] = rec;
}
"#;

/// Step the Moonshot #1 `16 B/plant` `GRES` staggered `1/16th` sweep on GPU (or CPU fallback).
pub fn step_gres_ecosystem_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    plants: &mut [GresPlantRecord],
    cfg: &GresSweepConfig,
    readback: bool,
) -> Result<GresSweepOutput, RenderHardwareError> {
    if plants.is_empty() {
        return Ok(GresSweepOutput {
            burst_requests: Vec::new(),
            used_hardware_gpu: false,
        });
    }
    let max_bursts = plants.len().min(4096) as u32;
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        let mut bursts = Vec::new();
        let dt_eff = cfg.dt.max(0.0) * 16.0;
        let u2 = cfg.wind_speed_mps * cfg.wind_speed_mps;
        for (idx, rec) in plants.iter_mut().enumerate() {
            if (idx & 15) != ((cfg.frame_index as usize) & 15) {
                continue;
            }
            let (px, pz) = unpack_f16x2(rec.pos_xz_fp16);
            let (py, ctsa) = unpack_f16x2(rec.y_ctsa_fp16);
            let bloom_u = rec.bloom();
            let nectar_u = rec.nectar();
            let snow_u = rec.snow_load();
            let moist_u = ((rec.state_u8x4 >> 24) & 0xFF) as f32 / 255.0;
            let growth = ((ctsa - 0.20) * moist_u).clamp(0.0, 1.0) * 0.08 * dt_eff;
            let new_bloom = (bloom_u + growth).clamp(0.0, 1.0);
            let mut new_nectar = (nectar_u + growth * 0.65).clamp(0.0, 1.0);
            let mut new_snow = snow_u;
            if u2 > cfg.tau_shed_m2_s2.max(1.0) && snow_u > 0.08 {
                new_snow = snow_u - (snow_u * 0.65).clamp(0.0, snow_u);
                if (bursts.len() as u32) < max_bursts {
                    bursts.push(GresBurstSpawnRequest {
                        pos_kind: [px, py, pz, 1.0],
                        vel_count: [cfg.wind_speed_mps * 0.6, -1.5, 0.0, 16.0],
                    });
                }
            } else if new_bloom > 0.45 && cfg.wind_speed_mps > 2.5 && new_nectar > 0.15 {
                new_nectar = (new_nectar - 0.03 * dt_eff).max(0.0);
                if (bursts.len() as u32) < max_bursts {
                    bursts.push(GresBurstSpawnRequest {
                        pos_kind: [px, py, pz, 0.0],
                        vel_count: [cfg.wind_speed_mps * 0.8, 0.4, 0.0, 8.0],
                    });
                }
            }
            let nb = (new_bloom * 255.0).round() as u32 & 0xFF;
            let nn = (new_nectar * 255.0).round() as u32 & 0xFF;
            let ns = (new_snow * 255.0).round() as u32 & 0xFF;
            let nm = (rec.state_u8x4 >> 24) & 0xFF;
            rec.state_u8x4 = nb | (nn << 8) | (ns << 16) | (nm << 24);
        }
        return Ok(GresSweepOutput {
            burst_requests: bursts,
            used_hardware_gpu: false,
        });
    };

    let u = GresUniforms {
        wind_tau_dt: [cfg.wind_speed_mps, cfg.tau_shed_m2_s2, cfg.dt, 0.0],
        counts: [plants.len() as u32, cfg.frame_index, max_bursts, 0],
    };
    use ComputeBinding as B;
    let bgl = create_compute_bgl(
        device,
        "gres_bgl",
        &[B::Uniform, B::StorageRw, B::StorageRw, B::StorageRw],
    );
    let pipe = create_compute_pipelines(
        device,
        "wgsl_gres_ecosystem_sweep",
        WGSL_GRES_ECOSYSTEM_SWEEP,
        &bgl,
        &["cs_gres_ecosystem_sweep"],
        None,
    )
    .pop()
    .expect("cs_gres_ecosystem_sweep");

    let mut pool = GpuBufferPool::new();
    let p_bytes = std::mem::size_of_val(plants) as u64;
    let b_bytes = (max_bursts as usize * std::mem::size_of::<GresBurstSpawnRequest>()) as u64;
    let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;

    pool.write_pod(device, queue, "gres_u", &u, wgpu::BufferUsages::UNIFORM);
    pool.write_slice(device, queue, "gres_p", plants, rw_src);
    pool.ensure_storage(
        device,
        "gres_b",
        b_bytes.max(32),
        wgpu::BufferUsages::COPY_SRC,
    );
    pool.write_pod(device, queue, "gres_c", &[0u32; 4], rw_src);
    let _ = pool.ensure_buffer_bind_group(
        device,
        "gres_bg",
        &bgl,
        &["gres_u", "gres_p", "gres_b", "gres_c"],
    );

    let mut enc = ComputeEncoderHelper::new(device, "gres_enc");
    enc.dispatch(
        "cs_gres_ecosystem_sweep",
        &pipe,
        pool.bind_group("gres_bg"),
        [(plants.len() as u32).div_ceil(64), 1, 1],
    );
    if readback {
        pool.ensure_readback(device, "gres_rb_p", p_bytes.max(16));
        pool.ensure_readback(device, "gres_rb_b", b_bytes.max(32));
        pool.ensure_readback(device, "gres_rb_c", 16);
        enc.copy_buf(pool.buffer("gres_p"), pool.buffer("gres_rb_p"), p_bytes);
        enc.copy_buf(pool.buffer("gres_b"), pool.buffer("gres_rb_b"), b_bytes);
        enc.copy_buf(pool.buffer("gres_c"), pool.buffer("gres_rb_c"), 16);
    }
    enc.submit(queue);

    if !readback {
        return Ok(GresSweepOutput {
            burst_requests: Vec::new(),
            used_hardware_gpu: true,
        });
    }

    let (rb_p, rb_b, rb_c) = (
        pool.buffer("gres_rb_p"),
        pool.buffer("gres_rb_b"),
        pool.buffer("gres_rb_c"),
    );
    map_and_wait_read_buffers(device, &[rb_p, rb_b, rb_c])?;
    let mut out_p = Vec::new();
    let mut out_b = Vec::new();
    let mut out_c: Vec<[u32; 4]> = Vec::new();
    copy_mapped_pod_into(rb_p, plants.len(), &mut out_p)?;
    copy_mapped_pod_into(rb_b, max_bursts as usize, &mut out_b)?;
    copy_mapped_pod_into(rb_c, 1, &mut out_c)?;
    plants.copy_from_slice(&out_p);
    let burst_count = (out_c[0][0]).min(max_bursts) as usize;
    out_b.truncate(burst_count);

    Ok(GresSweepOutput {
        burst_requests: out_b,
        used_hardware_gpu: true,
    })
}

// ============================================================================
// 10. GPU Spatial-Hash Pollinator & Micro-Fauna Boids (64x16x64, 10k-50k)
// ============================================================================

/// Spatial hash grid dimensions (`64 x 16 x 64 = 65,536` buckets).
pub const POLLINATOR_HASH_DIMS: [u32; 3] = [64, 16, 64];
pub const POLLINATOR_HASH_BUCKETS: usize = 64 * 16 * 64;

/// 48-byte GPU pollinator / micro-fauna boid record (`10k-50k` live boids).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuPollinatorBoid {
    pub pos_age: [f32; 4],
    pub vel_species: [f32; 4],
    /// `[anemotaxis_state, seed, cell_hash, flags]`.
    pub state_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuPollinatorBoid>() == 48);

/// Steering parameters for [`PollinatorSwarmGpu::step_gpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PollinatorBoidGpuConfig {
    pub wind_velocity: [f32; 3],
    pub scent_source_pos: [f32; 3],
    pub scent_strength: f32,
    pub acoustic_impulse_origin: [f32; 3],
    pub acoustic_impulse_radius: f32,
    pub acoustic_impulse_strength: f32,
    pub dt: f32,
    pub time_secs: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct PollinatorUniforms {
    wind_dt: [f32; 4],
    scent_pos_strength: [f32; 4],
    acoustic_origin_rad: [f32; 4],
    acoustic_strength_time: [f32; 4],
    counts: [u32; 4],
}

/// Output of [`PollinatorSwarmGpu::step_gpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollinatorSwarmStepOutput {
    pub boids_stepped: usize,
    pub used_hardware_gpu: bool,
}

/// GPU spatial-hash (`64x16x64`) pollinator & micro-fauna boid swarm (`10k-50k` capacity).
#[derive(Clone, Debug)]
pub struct PollinatorSwarmGpu {
    pub boids: Vec<GpuPollinatorBoid>,
}

impl PollinatorSwarmGpu {
    /// Deterministically populate `count` pollinators/micro-fauna inside a meadow volume.
    #[must_use]
    pub fn spawn_grid(count: usize, center: [f32; 3], span_m: f32) -> Self {
        let mut boids = Vec::with_capacity(count);
        for i in 0..count {
            let u0 = deterministic_unit_hash((i as u32).wrapping_mul(3).wrapping_add(1));
            let u1 = deterministic_unit_hash((i as u32).wrapping_mul(3).wrapping_add(2));
            let u2 = deterministic_unit_hash((i as u32).wrapping_mul(3).wrapping_add(3));
            let pos = [
                center[0] + (u0 - 0.5) * span_m,
                center[1] + (u1 - 0.5) * (span_m * 0.25),
                center[2] + (u2 - 0.5) * span_m,
            ];
            let species = (i % 4) as f32; // 0=bee, 1=butterfly, 2=firefly, 3=bird
            boids.push(GpuPollinatorBoid {
                pos_age: [pos[0], pos[1], pos[2], 0.0],
                vel_species: [1.5 * (u0 - 0.5), 0.1, 1.5 * (u2 - 0.5), species],
                state_meta: [0, (i as u32).wrapping_add(1), 0, 1],
            });
        }
        Self { boids }
    }

    /// Execute the 3-pass `64x16x64` spatial-hash GPU pollinator boids pipeline
    /// (`cs_pollinator_hash_clear` -> `cs_pollinator_hash_insert` -> `cs_pollinator_boids_step`).
    pub fn step_gpu(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        cfg: &PollinatorBoidGpuConfig,
        readback: bool,
    ) -> Result<PollinatorSwarmStepOutput, RenderHardwareError> {
        let count = self.boids.len();
        if count == 0 {
            return Ok(PollinatorSwarmStepOutput {
                boids_stepped: 0,
                used_hardware_gpu: false,
            });
        }

        let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
            let dt = cfg.dt.max(0.0);
            for b in &mut self.boids {
                let mut pos = [b.pos_age[0], b.pos_age[1], b.pos_age[2]];
                let mut vel = [b.vel_species[0], b.vel_species[1], b.vel_species[2]];
                let curl = curl_noise_3d_cpu(pos, 0.35, cfg.time_secs);
                let to_scent = [
                    cfg.scent_source_pos[0] - pos[0],
                    cfg.scent_source_pos[1] - pos[1],
                    cfg.scent_source_pos[2] - pos[2],
                ];
                let d_scent = (to_scent[0] * to_scent[0]
                    + to_scent[1] * to_scent[1]
                    + to_scent[2] * to_scent[2])
                    .sqrt()
                    .max(1e-4);
                let scent_steer = cfg.scent_strength * 2.5 / d_scent;
                for a in 0..3 {
                    vel[a] += (curl[a] * 1.4 + to_scent[a] * scent_steer
                        - cfg.wind_velocity[a] * 0.15)
                        * dt;
                    pos[a] += vel[a] * dt;
                }
                b.pos_age = [pos[0], pos[1], pos[2], b.pos_age[3] + dt];
                b.vel_species = [vel[0], vel[1], vel[2], b.vel_species[3]];
            }
            return Ok(PollinatorSwarmStepOutput {
                boids_stepped: count,
                used_hardware_gpu: false,
            });
        };

        let u = PollinatorUniforms {
            wind_dt: [
                cfg.wind_velocity[0],
                cfg.wind_velocity[1],
                cfg.wind_velocity[2],
                cfg.dt.max(0.0),
            ],
            scent_pos_strength: [
                cfg.scent_source_pos[0],
                cfg.scent_source_pos[1],
                cfg.scent_source_pos[2],
                cfg.scent_strength,
            ],
            acoustic_origin_rad: [
                cfg.acoustic_impulse_origin[0],
                cfg.acoustic_impulse_origin[1],
                cfg.acoustic_impulse_origin[2],
                cfg.acoustic_impulse_radius.max(0.5),
            ],
            acoustic_strength_time: [cfg.acoustic_impulse_strength, cfg.time_secs, 0.0, 0.0],
            counts: [count as u32, POLLINATOR_HASH_BUCKETS as u32, 0, 0],
        };

        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "pollinator_boids_bgl",
            &[B::Uniform, B::StorageRw, B::StorageRw],
        );
        let mut pipes = create_compute_pipelines(
            device,
            "wgsl_pollinator_boids",
            WGSL_POLLINATOR_BOIDS,
            &bgl,
            &[
                "cs_pollinator_hash_clear",
                "cs_pollinator_hash_insert",
                "cs_pollinator_boids_step",
            ],
            None,
        );
        let step_pipe = pipes.pop().expect("step_pipe");
        let insert_pipe = pipes.pop().expect("insert_pipe");
        let clear_pipe = pipes.pop().expect("clear_pipe");

        let mut pool = GpuBufferPool::new();
        let b_bytes = std::mem::size_of_val(self.boids.as_slice()) as u64;
        let hash_bytes = (POLLINATOR_HASH_BUCKETS * std::mem::size_of::<u32>()) as u64;
        pool.write_pod(device, queue, "pb_u", &u, wgpu::BufferUsages::UNIFORM);
        pool.write_slice(
            device,
            queue,
            "pb_b",
            &self.boids,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        pool.ensure_storage(device, "pb_h", hash_bytes, wgpu::BufferUsages::empty());
        let _ = pool.ensure_buffer_bind_group(device, "pb_bg", &bgl, &["pb_u", "pb_b", "pb_h"]);

        let mut enc = ComputeEncoderHelper::new(device, "pollinator_boids_enc");
        enc.dispatch(
            "cs_pollinator_hash_clear",
            &clear_pipe,
            pool.bind_group("pb_bg"),
            [(POLLINATOR_HASH_BUCKETS as u32).div_ceil(64), 1, 1],
        );
        enc.dispatch(
            "cs_pollinator_hash_insert",
            &insert_pipe,
            pool.bind_group("pb_bg"),
            [(count as u32).div_ceil(64), 1, 1],
        );
        enc.dispatch(
            "cs_pollinator_boids_step",
            &step_pipe,
            pool.bind_group("pb_bg"),
            [(count as u32).div_ceil(64), 1, 1],
        );
        if readback {
            pool.ensure_readback(device, "pb_rb", b_bytes.max(16));
            enc.copy_buf(pool.buffer("pb_b"), pool.buffer("pb_rb"), b_bytes);
        }
        enc.submit(queue);

        if readback {
            let rb = pool.buffer("pb_rb");
            map_and_wait_read_buffers(device, &[rb])?;
            let mut out = Vec::with_capacity(count);
            copy_mapped_pod_into(rb, count, &mut out)?;
            self.boids.copy_from_slice(&out);
        }

        Ok(PollinatorSwarmStepOutput {
            boids_stepped: count,
            used_hardware_gpu: true,
        })
    }
}

/// WGSL compute shader for `64x16x64` spatial-hash pollinator & micro-fauna boids (`10k-50k`).
pub const WGSL_POLLINATOR_BOIDS: &str = r#"
struct PollinatorUniforms {
    wind_dt: vec4<f32>,
    scent_pos_strength: vec4<f32>,
    acoustic_origin_rad: vec4<f32>,
    acoustic_strength_time: vec4<f32>,
    counts: vec4<u32>,
};

struct GpuPollinatorBoid {
    pos_age: vec4<f32>,
    vel_species: vec4<f32>,
    state_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: PollinatorUniforms;
@group(0) @binding(1) var<storage, read_write> boids: array<GpuPollinatorBoid>;
@group(0) @binding(2) var<storage, read_write> cell_head: array<atomic<u32>>;

fn spatial_hash_64x16x64(pos: vec3<f32>) -> u32 {
    let gx = u32(clamp(floor(pos.x), 0.0, 63.0));
    let gy = u32(clamp(floor(pos.y), 0.0, 15.0));
    let gz = u32(clamp(floor(pos.z), 0.0, 63.0));
    return (gz * 16u + gy) * 64u + gx;
}

@compute @workgroup_size(64, 1, 1)
fn cs_pollinator_hash_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < u.counts.y {
        atomicStore(&cell_head[gid.x], 0xFFFFFFFFu);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_pollinator_hash_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts.x {
        return;
    }
    let h = spatial_hash_64x16x64(boids[idx].pos_age.xyz);
    boids[idx].state_meta.z = h;
    atomicExchange(&cell_head[h], idx);
}

@compute @workgroup_size(64, 1, 1)
fn cs_pollinator_boids_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts.x {
        return;
    }
    var b = boids[idx];
    var pos = b.pos_age.xyz;
    var vel = b.vel_species.xyz;
    let dt = max(u.wind_dt.w, 0.0);
    let t = u.acoustic_strength_time.y;

    // 1. Spatial-hash neighbor separation & alignment via 64x16x64 cell representative.
    let h = b.state_meta.z;
    let rep = atomicLoad(&cell_head[h]);
    var boid_steer = vec3<f32>(0.0);
    if rep != 0xFFFFFFFFu && rep != idx && rep < u.counts.x {
        let other = boids[rep];
        let delta = pos - other.pos_age.xyz;
        let d2 = dot(delta, delta);
        if d2 > 1e-5 && d2 < 2.25 {
            boid_steer += normalize(delta) * 4.0;
        }
        boid_steer += (other.vel_species.xyz - vel) * 0.6;
    }

    // 2. LBM scent-plume anemotaxis (upwind surge + zigzag toward scent source).
    let wind = u.wind_dt.xyz;
    let wind_dir = select(vec3<f32>(1.0, 0.0, 0.0), normalize(wind), dot(wind, wind) > 1e-4);
    let cross_wind = vec3<f32>(-wind_dir.z, 0.0, wind_dir.x);
    let to_scent = u.scent_pos_strength.xyz - pos;
    let scent_dir = select(vec3<f32>(0.0), normalize(to_scent), dot(to_scent, to_scent) > 1e-4);
    let zigzag = cross_wind * sin(t * 4.5 + f32(idx) * 0.17) * 1.2;
    let anemo = (scent_dir * 2.5 - wind_dir * 0.8 + zigzag) * u.scent_pos_strength.w;

    // 3. Divergence-free analytic curl turbulence.
    let q = pos * 0.4 + vec3<f32>(t * 0.3, -t * 0.2, t * 0.4);
    let curl = vec3<f32>(-sin(q.y) - cos(q.z), -sin(q.z) - cos(q.x), -sin(q.x) - cos(q.y)) * 1.5;

    // 4. Player acoustic disturbance impulse flush.
    var flush = vec3<f32>(0.0);
    let away = pos - u.acoustic_origin_rad.xyz;
    let dist_ac = length(away);
    if u.acoustic_strength_time.x > 0.2 && dist_ac < u.acoustic_origin_rad.w {
        let dir_ac = select(vec3<f32>(0.0, 1.0, 0.0), normalize(away + vec3<f32>(0.0, 2.0, 0.0)), dist_ac > 1e-4);
        flush = dir_ac * (u.acoustic_strength_time.x * 10.0 * (1.0 - dist_ac / u.acoustic_origin_rad.w));
        b.state_meta.x = 4u; // AcousticFlush
    }

    vel += (boid_steer + anemo + curl + flush) * dt;
    let spd = length(vel);
    if spd > 8.0 {
        vel = vel * (8.0 / spd);
    }
    pos += vel * dt;

    b.pos_age = vec4<f32>(pos, b.pos_age.w + dt);
    b.vel_species = vec4<f32>(vel, b.vel_species.w);
    boids[idx] = b;
}
"#;
