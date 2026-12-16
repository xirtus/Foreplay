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

use wgpu::util::DeviceExt;

use crate::fluid_surface::{FluidSurfaceSample, SampleFluidSurface};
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
            vel[axis] = (vel[axis] + (gravity[axis] + curl[axis] * curl_amp) * dt_clamped)
                * drag_factor;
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
        let vx = local_sample.flow_velocity[0] + local_sample.normal[0] * normal_jet + cos_a * radial_speed;
        let vy = local_sample.flow_velocity[1].max(0.0) + local_sample.normal[1] * normal_jet;
        let vz = local_sample.flow_velocity[2] + local_sample.normal[2] * normal_jet + sin_a * radial_speed;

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
        let p = GpuContinuumParticle::new([1.0, 2.0, 3.0], [0.5, -1.0, 0.25], 2.5, [0.8, 0.9, 1.0], 0.12);
        assert!(p.is_alive());
        let bytes = bytemuck::bytes_of(&p);
        assert_eq!(bytes.len(), 48);
        let decoded: &GpuContinuumParticle = bytemuck::from_bytes(bytes);
        assert_eq!(*decoded, p);

        // Verify analytical 3D curl noise is divergence-free via central finite differences.
        let eps = 1e-3_f32;
        let freq = 0.85_f32;
        let t = 2.4_f32;
        for sample_pos in [
            [0.3, 1.2, -0.7],
            [-2.5, 0.4, 3.1],
            [4.7, -1.9, 0.2],
        ] {
            let cx_p = curl_noise_3d_cpu([sample_pos[0] + eps, sample_pos[1], sample_pos[2]], freq, t)[0];
            let cx_m = curl_noise_3d_cpu([sample_pos[0] - eps, sample_pos[1], sample_pos[2]], freq, t)[0];
            let cy_p = curl_noise_3d_cpu([sample_pos[0], sample_pos[1] + eps, sample_pos[2]], freq, t)[1];
            let cy_m = curl_noise_3d_cpu([sample_pos[0], sample_pos[1] - eps, sample_pos[2]], freq, t)[1];
            let cz_p = curl_noise_3d_cpu([sample_pos[0], sample_pos[1], sample_pos[2] + eps], freq, t)[2];
            let cz_m = curl_noise_3d_cpu([sample_pos[0], sample_pos[1], sample_pos[2] - eps], freq, t)[2];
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

        let avg_calm_y: f32 =
            calm_particles.iter().map(|p| p.position()[1]).sum::<f32>() / calm_particles.len() as f32;
        let avg_storm_y: f32 =
            storm_particles.iter().map(|p| p.position()[1]).sum::<f32>() / storm_particles.len() as f32;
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
        let mut river = RiverFlowSegment::new(
            [0.0, 0.0],
            [40.0, 0.0],
            3.0,
            2.0,
            6.0,
            2.0,
            2.5,
            5.0,
        );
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
        let gpu_out = step_continuum_particles_gpu(
            Some(&device_wrap),
            &particles,
            &config,
            dt,
            time_secs,
        )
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
                assert!(gp.pos_age[axis].is_finite(), "particle {idx} non-finite pos");
                assert!(gp.vel_life[axis].is_finite(), "particle {idx} non-finite vel");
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
}
