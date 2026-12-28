// SPDX-License-Identifier: MPL-2.0
//! Advanced GPU Particles: Attractors, SDF/HeightField Colliders, Trail Rings & Sub-Emitters (`MPL-2.0`).
//!
//! `Mirrors ParticlesStorage / GPUParticlesAttractor3D / GPUParticlesCollision3D /`
//! `RibbonTrailMesh / TubeTrailMesh`
//! (`servers/rendering/renderer_rd/storage_rd/particles_storage.cpp`,
//! `servers/rendering/renderer_rd/shaders/particles.glsl`,
//! `scene/3d/gpu_particles_attractor_3d.cpp`, `scene/3d/gpu_particles_collision_3d.cpp`),
//! implementing a unified GPU-first compute architecture:
//! 1. **Attractors (`cs_particles_step`):**
//!    - [`GPUParticlesAttractorBox3D`]: local OBB sink / directional force field.
//!    - [`GPUParticlesAttractorSphere3D`]: radial / directional spherical field.
//!    - [`GPUParticlesAttractorVectorField3D`]: trilinear 3D curl/flow grid force field.
//! 2. **Colliders (`cs_particles_step`):**
//!    - [`GPUParticlesCollisionBox3D`], [`GPUParticlesCollisionSphere3D`],
//!      [`GPUParticlesCollisionHeightField3D`] (bilinear terrain height + gradient normal), and
//!      [`GPUParticlesCollisionSDF3D`] (trilinear 3D SDF + central-difference gradient normal)
//!      with `Bounce`, `Slide`, and `Kill` collision responses.
//! 3. **GPU Ring-Buffer Ribbon & Tube Trails ([`RibbonTrailMesh`], [`TubeTrailMesh`], `cs_build_trail_geometry`):**
//!    Records per-particle position history into a fixed-stride GPU ring buffer and tessellates
//!    camera-aligned ribbon strips or parallel-transported Frenet tube rings with width taper.
//! 4. **Atomic Sub-Emitter Spawn Rings (`cs_consume_sub_emitters`):**
//!    Parent collision/death events append to a bounded GPU atomic queue (`atomicAdd`), which
//!    spawns child particles into a dedicated child ring slice with velocity inheritance and
//!    exact spawn conservation. The resident path (`step_resident`) adds a deterministic four-pass
//!    expansion with a frozen event snapshot, generation tags (`state_meta[0]` high bits) and a
//!    per-step child-pool budget, so children (`max_generation > 1`) can cascade to grandchildren
//!    without a full-state upload or in-step slot-write race.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::time::Instant;

use crate::gen2_moonshots::ChronosEmitter64;
use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, FNV1A_64_OFFSET, GpuAllocMetrics, GpuBufferPool,
    copy_mapped_pod_into, create_compute_bgl, create_compute_pipelines, fnv1a_mix_u64,
    hash_pcg_u32_unit as hash_u32_unit, map_and_wait_read_buffers,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

/// Particle is alive (`pos_age.w < vel_life.w && vel_life.w > 0.0`).
pub const PARTICLE_FLAG_ALIVE: u32 = 1 << 0;
/// Particle experienced at least one collision during the latest simulation step.
pub const PARTICLE_FLAG_COLLIDED_THIS_STEP: u32 = 1 << 1;
/// Particle expired (`age >= lifetime`) or was killed by a collider during the latest step.
pub const PARTICLE_FLAG_DIED_THIS_STEP: u32 = 1 << 2;
/// Particle writes its trajectory into the trail ring buffer.
pub const PARTICLE_FLAG_EMIT_TRAIL: u32 = 1 << 3;
/// Sub-emitter generation lives in the high 24 bits of `state_meta[0]` (`[flags | generation]`),
/// keeping the low byte for the existing flags. Authored particles start at generation `0`.
pub const PARTICLE_GENERATION_SHIFT: u32 = 8;
/// Bit mask of the sub-emitter generation field in `state_meta[0]`.
pub const PARTICLE_GENERATION_MASK: u32 = 0xffff_ff00;
/// Largest representable sub-emitter generation (24 bits).
pub const MAX_SUB_EMITTER_GENERATION: u32 = 0x00ff_ffff;

/// Collision response mode for particle colliders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ParticleCollisionAction {
    #[default]
    Bounce = 0,
    Slide = 1,
    Kill = 2,
}

/// 64-byte, 16-byte-aligned GPU particle record supporting trails and sub-emitter state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AdvancedGpuParticle {
    /// `xyz` = world position (m), `w` = current age (s).
    pub pos_age: [f32; 4],
    /// `xyz` = world velocity (m/s), `w` = total lifetime (s; `<= 0` = dead).
    pub vel_life: [f32; 4],
    /// `rgb` = linear color/emission, `w` = collision/trail base radius (m).
    pub color_size: [f32; 4],
    /// `[flags, rng_seed, trail_ring_head, collision_count]`.
    pub state_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<AdvancedGpuParticle>() == 64);

impl AdvancedGpuParticle {
    /// Construct a live particle with optional trail emission enabled.
    #[must_use]
    pub const fn new(
        position: Vec3,
        velocity: Vec3,
        lifetime: f32,
        color: [f32; 3],
        radius: f32,
        seed: u32,
        emit_trail: bool,
    ) -> Self {
        let flags = PARTICLE_FLAG_ALIVE
            | if emit_trail {
                PARTICLE_FLAG_EMIT_TRAIL
            } else {
                0
            };
        Self {
            pos_age: [position.x, position.y, position.z, 0.0],
            vel_life: [velocity.x, velocity.y, velocity.z, lifetime],
            color_size: [color[0], color[1], color[2], radius],
            state_meta: [flags, seed, 0, 0],
        }
    }

    /// Construct an inactive particle slot.
    #[must_use]
    pub const fn dead() -> Self {
        Self {
            pos_age: [0.0; 4],
            vel_life: [0.0; 4],
            color_size: [0.0; 4],
            state_meta: [0; 4],
        }
    }

    /// Sub-emitter generation of this particle (`0` for authored particles, `1` for children,
    /// `2` for grandchildren, ...).
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u32 {
        (self.state_meta[0] & PARTICLE_GENERATION_MASK) >> PARTICLE_GENERATION_SHIFT
    }

    /// Replace the sub-emitter generation field of `state_meta[0]`, preserving the flags byte
    /// and the other `state_meta` words.
    #[must_use]
    pub const fn with_generation(mut self, generation: u32) -> Self {
        self.state_meta[0] = (self.state_meta[0] & !PARTICLE_GENERATION_MASK)
            | ((generation << PARTICLE_GENERATION_SHIFT) & PARTICLE_GENERATION_MASK);
        self
    }

    /// Returns `true` when this particle is active.
    #[inline]
    #[must_use]
    pub fn is_alive(self) -> bool {
        (self.state_meta[0] & PARTICLE_FLAG_ALIVE) != 0
            && self.vel_life[3] > 0.0
            && self.pos_age[3] < self.vel_life[3]
    }
}

// ============================================================================
// 1. Attractors (Box, Sphere, 3D VectorField)
// ============================================================================

/// Box-shaped particle attractor with optional directional bias (`-Z`).
///
/// `Mirrors GPUParticlesAttractorBox3D (scene/3d/gpu_particles_attractor_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GPUParticlesAttractorBox3D {
    pub transform: Mat4,
    pub extents: Vec3,
    pub strength: f32,
    pub attenuation: f32,
    pub directionality: f32,
}

impl Default for GPUParticlesAttractorBox3D {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            extents: Vec3::splat(2.0),
            strength: 5.0,
            attenuation: 1.0,
            directionality: 0.0,
        }
    }
}

/// Spherical radial/directional particle attractor.
///
/// `Mirrors GPUParticlesAttractorSphere3D (scene/3d/gpu_particles_attractor_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GPUParticlesAttractorSphere3D {
    pub transform: Mat4,
    pub radius: f32,
    pub strength: f32,
    pub attenuation: f32,
    pub directionality: f32,
}

impl Default for GPUParticlesAttractorSphere3D {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            radius: 2.0,
            strength: 5.0,
            attenuation: 1.0,
            directionality: 0.0,
        }
    }
}

/// 3D grid vector-field particle attractor supporting trilinear curl/flow force interpolation.
///
/// `Mirrors GPUParticlesAttractorVectorField3D (scene/3d/gpu_particles_attractor_3d.h)`.
#[derive(Clone, Debug, PartialEq)]
pub struct GPUParticlesAttractorVectorField3D {
    pub transform: Mat4,
    pub extents: Vec3,
    pub grid_dims: [u32; 3],
    pub vectors: Vec<[f32; 3]>,
    pub strength: f32,
    pub attenuation: f32,
}

impl GPUParticlesAttractorVectorField3D {
    /// Generate a divergence-free 3D curl-vortex vector field grid of size `dims`.
    #[must_use]
    pub fn curl_flow(extents: Vec3, dims: [u32; 3], frequency: f32, strength: f32) -> Self {
        let nx = dims[0].max(2);
        let ny = dims[1].max(2);
        let nz = dims[2].max(2);
        let mut vectors = Vec::with_capacity((nx * ny * nz) as usize);
        let f = frequency.max(0.05);
        for iz in 0..nz {
            let z = ((iz as f32 / (nz - 1) as f32) - 0.5) * extents.z;
            for iy in 0..ny {
                let y = ((iy as f32 / (ny - 1) as f32) - 0.5) * extents.y;
                for ix in 0..nx {
                    let x = ((ix as f32 / (nx - 1) as f32) - 0.5) * extents.x;
                    // Analytical curl of potential Psi = (cos(f*y)*sin(f*z), cos(f*z)*sin(f*x), cos(f*x)*sin(f*y))
                    let vx = f * ((f * y).cos() * (f * x).cos() - (f * x).sin() * (f * z).sin());
                    let vy = f * ((f * z).cos() * (f * y).cos() - (f * y).sin() * (f * x).sin());
                    let vz = f * ((f * x).cos() * (f * z).cos() - (f * z).sin() * (f * y).sin());
                    vectors.push([vx, vy, vz]);
                }
            }
        }
        Self {
            transform: Mat4::IDENTITY,
            extents: extents.max(Vec3::splat(0.1)),
            grid_dims: [nx, ny, nz],
            vectors,
            strength,
            attenuation: 0.5,
        }
    }
}

/// Polymorphic 3D particle attractor.
#[derive(Clone, Debug, PartialEq)]
pub enum ParticleAttractor3D {
    Box(GPUParticlesAttractorBox3D),
    Sphere(GPUParticlesAttractorSphere3D),
    VectorField(GPUParticlesAttractorVectorField3D),
}

// ============================================================================
// 2. Colliders (Box, Sphere, HeightField, 3D SDF)
// ============================================================================

/// Box particle collider (`[-extents/2, +extents/2]`).
///
/// `Mirrors GPUParticlesCollisionBox3D (scene/3d/gpu_particles_collision_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GPUParticlesCollisionBox3D {
    pub transform: Mat4,
    pub extents: Vec3,
    pub restitution: f32,
    pub friction: f32,
    pub action: ParticleCollisionAction,
}

impl Default for GPUParticlesCollisionBox3D {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            extents: Vec3::splat(2.0),
            restitution: 0.6,
            friction: 0.1,
            action: ParticleCollisionAction::Bounce,
        }
    }
}

/// Sphere particle collider.
///
/// `Mirrors GPUParticlesCollisionSphere3D (scene/3d/gpu_particles_collision_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GPUParticlesCollisionSphere3D {
    pub transform: Mat4,
    pub radius: f32,
    pub restitution: f32,
    pub friction: f32,
    pub action: ParticleCollisionAction,
}

impl Default for GPUParticlesCollisionSphere3D {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            radius: 1.0,
            restitution: 0.6,
            friction: 0.1,
            action: ParticleCollisionAction::Bounce,
        }
    }
}

/// 2D terrain heightfield collider spanning `[-extents.x/2..+extents.x/2]` x `[-extents.z/2..+extents.z/2]`.
///
/// `Mirrors GPUParticlesCollisionHeightField3D (scene/3d/gpu_particles_collision_3d.h)`.
#[derive(Clone, Debug, PartialEq)]
pub struct GPUParticlesCollisionHeightField3D {
    pub transform: Mat4,
    pub extents: Vec3,
    pub width: u32,
    pub depth: u32,
    /// Height values in local Y meters (`width * depth`).
    pub heights: Vec<f32>,
    pub restitution: f32,
    pub friction: f32,
    pub action: ParticleCollisionAction,
}

impl GPUParticlesCollisionHeightField3D {
    /// Construct a flat or procedural heightfield grid.
    #[must_use]
    pub fn from_fn<F: FnMut(f32, f32) -> f32>(
        transform: Mat4,
        extents: Vec3,
        width: u32,
        depth: u32,
        mut height_fn: F,
    ) -> Self {
        let w = width.max(2);
        let d = depth.max(2);
        let mut heights = Vec::with_capacity((w * d) as usize);
        for iz in 0..d {
            let z = ((iz as f32 / (d - 1) as f32) - 0.5) * extents.z;
            for ix in 0..w {
                let x = ((ix as f32 / (w - 1) as f32) - 0.5) * extents.x;
                heights.push(height_fn(x, z));
            }
        }
        Self {
            transform,
            extents: extents.max(Vec3::splat(0.1)),
            width: w,
            depth: d,
            heights,
            restitution: 0.5,
            friction: 0.15,
            action: ParticleCollisionAction::Bounce,
        }
    }
}

/// 3D Signed Distance Field collider supporting trilinear gradient normals.
///
/// `Mirrors GPUParticlesCollisionSDF3D (scene/3d/gpu_particles_collision_3d.h)`.
#[derive(Clone, Debug, PartialEq)]
pub struct GPUParticlesCollisionSDF3D {
    pub transform: Mat4,
    pub extents: Vec3,
    pub grid_dims: [u32; 3],
    /// Signed distances in meters (`nx * ny * nz`, `< 0` inside solid).
    pub distances: Vec<f32>,
    pub thickness: f32,
    pub restitution: f32,
    pub friction: f32,
    pub action: ParticleCollisionAction,
}

impl GPUParticlesCollisionSDF3D {
    /// Bake an analytical SDF closure `f(local_pos) -> signed_distance` into a 3D grid.
    #[must_use]
    pub fn bake_from_fn<F: FnMut(Vec3) -> f32>(
        transform: Mat4,
        extents: Vec3,
        grid_dims: [u32; 3],
        mut sdf_fn: F,
    ) -> Self {
        let nx = grid_dims[0].max(2);
        let ny = grid_dims[1].max(2);
        let nz = grid_dims[2].max(2);
        let mut distances = Vec::with_capacity((nx * ny * nz) as usize);
        for iz in 0..nz {
            let z = ((iz as f32 / (nz - 1) as f32) - 0.5) * extents.z;
            for iy in 0..ny {
                let y = ((iy as f32 / (ny - 1) as f32) - 0.5) * extents.y;
                for ix in 0..nx {
                    let x = ((ix as f32 / (nx - 1) as f32) - 0.5) * extents.x;
                    distances.push(sdf_fn(Vec3::new(x, y, z)));
                }
            }
        }
        Self {
            transform,
            extents: extents.max(Vec3::splat(0.1)),
            grid_dims: [nx, ny, nz],
            distances,
            thickness: 0.5,
            restitution: 0.6,
            friction: 0.1,
            action: ParticleCollisionAction::Bounce,
        }
    }
}

/// Polymorphic 3D particle collider.
#[derive(Clone, Debug, PartialEq)]
pub enum ParticleCollider3D {
    Box(GPUParticlesCollisionBox3D),
    Sphere(GPUParticlesCollisionSphere3D),
    HeightField(GPUParticlesCollisionHeightField3D),
    Sdf(GPUParticlesCollisionSDF3D),
}

// ============================================================================
// 3. GPU Ring-Buffer Ribbon/Tube Trails & Atomic Sub-Emitters
// ============================================================================

/// Camera-aligned tapered ribbon trail descriptor.
///
/// `Mirrors RibbonTrailMesh (scene/resources/3d/primitive_meshes.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RibbonTrailMesh {
    pub size: f32,
    pub sections: u32,
    pub taper_tail: bool,
}

impl Default for RibbonTrailMesh {
    fn default() -> Self {
        Self {
            size: 0.25,
            sections: 8,
            taper_tail: true,
        }
    }
}

/// Parallel-transported cylindrical tube trail descriptor.
///
/// `Mirrors TubeTrailMesh (scene/resources/3d/primitive_meshes.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeTrailMesh {
    pub radius: f32,
    pub radial_steps: u32,
    pub sections: u32,
    pub taper_tail: bool,
}

impl Default for TubeTrailMesh {
    fn default() -> Self {
        Self {
            radius: 0.12,
            radial_steps: 6,
            sections: 8,
            taper_tail: true,
        }
    }
}

/// Trail geometry output vertex (`48 bytes`, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TrailVertex {
    pub position_u: [f32; 4],
    pub normal_v: [f32; 4],
    pub color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TrailVertex>() == 48);

/// Trigger condition for GPU atomic sub-emitter spawning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SubEmitterTrigger {
    #[default]
    OnDeath = 0,
    OnCollision = 1,
}

/// Sub-emitter configuration spawned into the dedicated child pool slice `[child_pool_offset..]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubEmitterConfig {
    pub trigger: SubEmitterTrigger,
    pub spawn_count: u32,
    pub inherit_velocity: f32,
    pub speed_spread: f32,
    pub child_lifetime: f32,
    pub child_radius: f32,
    pub child_color: [f32; 3],
    /// Starting particle index of the child pool inside `particles`.
    pub child_pool_offset: u32,
    /// Capacity of the child ring slice inside `particles`.
    pub child_pool_len: u32,
    /// Highest sub-emitter generation that may exist. Authored particles are generation `0`;
    /// a generation `g` particle may emit only while `g < max_generation`, and its children are
    /// generation `g + 1`. `1` (default) is the legacy single-generation pool (parents only).
    /// `2` enables a cascade `generation 0 -> 1 -> 2`; `N` allows `N` child generations.
    ///
    /// Cascade expands the resident event window from `[0, child_pool_offset)` to the full
    /// active slot range. Per-step children are capped to `child_pool_len` (overflow is counted,
    /// never allowed to wrap two writes onto one slot in the same step), so a cascade can never
    /// exceed the reserved resident capacity or recurse in host code. Values above
    /// [`MAX_SUB_EMITTER_GENERATION`] are rejected by `step_resident`.
    pub max_generation: u32,
}

impl Default for SubEmitterConfig {
    fn default() -> Self {
        Self {
            trigger: SubEmitterTrigger::OnCollision,
            spawn_count: 4,
            inherit_velocity: 0.35,
            speed_spread: 2.0,
            child_lifetime: 1.0,
            child_radius: 0.05,
            child_color: [1.0, 0.7, 0.2],
            child_pool_offset: 0,
            child_pool_len: 0,
            max_generation: 1,
        }
    }
}

/// One deterministic **GPU-expanded particle burst** for the resident runner.
///
/// A burst is a single descriptor. [`AdvancedParticlesGpuRunner::burst_resident`] uploads it in
/// one small uniform block and dispatches `cs_expand_particle_burst`, which writes `count`
/// consecutive resident slots `[active..active+count)` — position, velocity, lifetime, colour,
/// flags, per-particle seed and the initial trail-ring rows — on the GPU from `seed`. The host
/// never builds or uploads the per-particle records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleBurst {
    pub origin: Vec3,
    pub velocity: Vec3,
    pub color: [f32; 3],
    pub radius: f32,
    pub lifetime: f32,
    /// Number of consecutive resident slots to fill.
    pub count: u32,
    /// Base hash seed; slot `k` uses `seed + k * 977`.
    pub seed: u32,
    /// Per-particle radial offset scatter (m) around `origin`.
    pub position_spread: f32,
    /// Per-particle speed jitter (m/s) along the hash direction.
    pub speed_spread: f32,
    /// Fractional lifetime variation (`lifetime * (1 + jitter * signed hash)`).
    pub lifetime_jitter: f32,
    pub emit_trail: bool,
    /// Fixed-capacity recycling (Niagara-style): instead of appending past the active range,
    /// write the `count` slots at the runner's ring cursor over the whole reserved capacity,
    /// wrapping at the end and overwriting the oldest slots. This keeps a sustained emitter at a
    /// steady live count with no growth and no host upload. `false` keeps the append semantics.
    pub recycle: bool,
}

impl ParticleBurst {
    /// Create a burst with no spread: every slot gets `origin`, `velocity` and `lifetime`.
    #[must_use]
    pub const fn new(origin: Vec3, velocity: Vec3, lifetime: f32, count: u32, seed: u32) -> Self {
        Self {
            origin,
            velocity,
            color: [1.0, 0.9, 0.7],
            radius: 0.05,
            lifetime,
            count,
            seed,
            position_spread: 0.0,
            speed_spread: 0.0,
            lifetime_jitter: 0.0,
            emit_trail: false,
            recycle: false,
        }
    }

    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3], radius: f32) -> Self {
        self.color = color;
        self.radius = radius;
        self
    }

    #[must_use]
    pub const fn with_spread(
        mut self,
        position_spread: f32,
        speed_spread: f32,
        lifetime_jitter: f32,
    ) -> Self {
        self.position_spread = position_spread;
        self.speed_spread = speed_spread;
        self.lifetime_jitter = lifetime_jitter;
        self
    }

    #[must_use]
    pub const fn with_emit_trail(mut self, emit_trail: bool) -> Self {
        self.emit_trail = emit_trail;
        self
    }

    /// Recycle the oldest resident slots at the ring cursor (see [`Self::recycle`]).
    #[must_use]
    pub const fn with_recycle(mut self, recycle: bool) -> Self {
        self.recycle = recycle;
        self
    }
}

/// Simulation parameters for [`step_advanced_particles_cpu`] / [`step_advanced_particles_gpu`].
#[derive(Clone, Debug)]
pub struct AdvancedParticleSimInput {
    pub dt: f32,
    pub gravity: Vec3,
    pub damping: f32,
    pub camera_pos: Vec3,
    pub trail_capacity: u32,
    pub ribbon_mesh: RibbonTrailMesh,
    pub particles: Vec<AdvancedGpuParticle>,
    /// Pre-sized trail ring buffer (`particles.len() * trail_capacity`).
    pub trail_ring: Vec<[f32; 4]>,
    pub attractors: Vec<ParticleAttractor3D>,
    pub colliders: Vec<ParticleCollider3D>,
    pub sub_emitter: Option<SubEmitterConfig>,
    pub child_cursor: u32,
    pub frame_index: u32,
    /// Opt-in synchronous CPU readback telemetry (`false` by default = zero per-frame CPU stall).
    pub debug_readback: bool,
    /// When `true`, the cached unified-renderer consumer calls
    /// [`AdvancedParticlesGpuRunner::step_resident`] instead of the stateless
    /// [`AdvancedParticlesGpuRunner::run`] oracle. `particles` / `trail_ring` then carry the
    /// authored **initial state**, uploaded once when the resident layout is seeded; later frames
    /// upload only the per-step uniform/dynamics blocks and step the same GPU buffers in place.
    pub resident_state: bool,
    /// Renderer-only billboard radius multiplier read by the unified particle draw (default
    /// `1.0` preserves the historic radius clamp exactly). It is a per-effect visual knob, not
    /// simulation state: it is never uploaded into `pt_p` and does not change particle digests.
    pub render_radius_scale: f32,
    /// Spare resident slot capacity reserved at the seed **in addition to** `particles.len()`
    /// when `resident_state` is true (default `0` = no headroom = the spawn channel rejects).
    ///
    /// The resident runner seeds buffers for `max(particles.len(), resident_capacity)` slots
    /// once; the unused tail is then filled incrementally by
    /// [`AdvancedParticlesGpuRunner::append_resident_particles`] /
    /// [`AdvancedParticlesGpuRunner::burst_resident`] (or by the one-shot
    /// [`Self::resident_spawns`] / [`Self::resident_bursts`] fields) without rewriting the
    /// seeded particle array. Keep this value stable in every per-step input: a changed
    /// capacity is a new layout and re-seeds.
    pub resident_capacity: u32,
    /// One-shot host-authored particle records appended to the resident tail **before** this
    /// step (ignored by the stateless oracle). Submitted once per call: resubmitting the same
    /// input appends the batch again, subject to the reserved capacity. Cannot be combined with
    /// the seeding call (seed first, then submit spawns on a later call).
    pub resident_spawns: Vec<AdvancedGpuParticle>,
    /// One-shot GPU-expanded burst descriptors appended before this step (see
    /// [`ParticleBurst`] and [`Self::resident_spawns`] for the submission semantics).
    pub resident_bursts: Vec<ParticleBurst>,
}

impl AdvancedParticleSimInput {
    /// Create a simulation state with `particles` and a pre-allocated trail ring buffer.
    #[must_use]
    pub fn new(particles: Vec<AdvancedGpuParticle>, trail_capacity: u32) -> Self {
        let cap = trail_capacity.clamp(2, 32);
        let mut trail_ring = vec![[0.0_f32; 4]; particles.len() * (cap as usize)];
        for (i, p) in particles.iter().enumerate() {
            let base = i * (cap as usize);
            for slot in &mut trail_ring[base..base + cap as usize] {
                *slot = [p.pos_age[0], p.pos_age[1], p.pos_age[2], 0.0];
            }
        }
        Self {
            dt: 1.0 / 60.0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.02,
            camera_pos: Vec3::new(0.0, 2.0, 8.0),
            trail_capacity: cap,
            ribbon_mesh: RibbonTrailMesh::default(),
            particles,
            trail_ring,
            attractors: Vec::new(),
            colliders: Vec::new(),
            sub_emitter: None,
            child_cursor: 0,
            frame_index: 0,
            debug_readback: false,
            resident_state: false,
            render_radius_scale: 1.0,
            resident_capacity: 0,
            resident_spawns: Vec::new(),
            resident_bursts: Vec::new(),
        }
    }

    /// Explicitly opt into synchronous CPU readback debug telemetry.
    #[must_use]
    pub const fn with_debug_readback(mut self, enabled: bool) -> Self {
        self.debug_readback = enabled;
        self
    }

    /// Mark this input as the seed of a persistent (GPU-resident) particle effect.
    ///
    /// The cached unified renderer then takes the stateful
    /// [`AdvancedParticlesGpuRunner::step_resident`] path: the first frame uploads this initial
    /// state, and later frames reuse the GPU-resident `pt_p` / `pt_tr` / `pt_cnt` buffers instead
    /// of rewriting them from `self.particles`.
    #[must_use]
    pub const fn with_resident_state(mut self, enabled: bool) -> Self {
        self.resident_state = enabled;
        self
    }

    /// Scale the unified billboard radius only (default `1.0` = unchanged historic clamp).
    #[must_use]
    pub const fn with_render_radius_scale(mut self, scale: f32) -> Self {
        self.render_radius_scale = scale;
        self
    }

    /// Reserve `capacity` resident particle slots (must be at least `particles.len()` to add
    /// headroom) for incremental spawns after the seed.
    #[must_use]
    pub const fn with_resident_capacity(mut self, capacity: u32) -> Self {
        self.resident_capacity = capacity;
        self
    }

    /// Attach the one-shot batch of host-authored particle records to append before this step.
    #[must_use]
    pub fn with_resident_spawns(mut self, spawns: Vec<AdvancedGpuParticle>) -> Self {
        self.resident_spawns = spawns;
        self
    }

    /// Attach the one-shot list of GPU-expanded bursts to append before this step.
    #[must_use]
    pub fn with_resident_bursts(mut self, bursts: Vec<ParticleBurst>) -> Self {
        self.resident_bursts = bursts;
        self
    }
}

/// Output of stepping the advanced GPU particle simulation, including sub-emitter counters and ribbon vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct AdvancedParticleSimOutput {
    pub particles: Vec<AdvancedGpuParticle>,
    pub trail_ring: Vec<[f32; 4]>,
    pub ribbon_vertices: Vec<TrailVertex>,
    pub queued_spawn_events: u32,
    pub spawned_children: u32,
    pub parent_collisions: u32,
    pub parent_deaths: u32,
    /// Sub-emitter children dropped because a single step tried to create more children than
    /// the child ring holds. The deterministic per-step budget is `min(queued_events *
    /// spawn_count, child_pool_len)`; trailing children beyond it are dropped (never written
    /// twice into one slot). `0` when the child ring never overflows.
    pub overflow_children: u32,
    pub next_child_cursor: u32,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuAttractor {
    world_to_local: [[f32; 4]; 4],
    local_to_world: [[f32; 4]; 4],
    /// `xyz` = half_extents (or radius in x), `w` = kind (`0=Box, 1=Sphere, 2=VectorField`).
    extents_and_kind: [f32; 4],
    /// `x` = strength, `y` = attenuation, `z` = directionality, `w` = pad.
    params: [f32; 4],
    /// `[nx, ny, nz, data_offset]` for VectorField.
    grid_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuAttractor>() == 176);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuCollider {
    world_to_local: [[f32; 4]; 4],
    local_to_world: [[f32; 4]; 4],
    /// `xyz` = half_extents (or radius in x), `w` = kind (`0=Box, 1=Sphere, 2=HeightField, 3=SDF`).
    extents_and_kind: [f32; 4],
    /// `x` = restitution, `y` = friction, `z` = thickness, `w` = action (`0=Bounce, 1=Slide, 2=Kill`).
    params: [f32; 4],
    /// `[nx, ny, nz, data_offset]` for HeightField (`nz=1`) or SDF.
    grid_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuCollider>() == 176);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct ParticleSimUniforms {
    gravity_and_dt: [f32; 4],
    camera_and_damping: [f32; 4],
    /// `[particle_count, parent_limit, attractor_count, collider_count]`
    counts: [u32; 4],
    /// `[trail_capacity, ribbon_sections, sub_trigger, sub_spawn_count]`
    trail_and_sub: [u32; 4],
    /// `[child_pool_offset, child_pool_len, initial_child_cursor, frame_index]`
    pool_and_frame: [u32; 4],
    /// `[inherit_vel, speed_spread, child_lifetime, child_radius]`
    sub_params: [f32; 4],
    /// `rgb` = child_color, `w` = ribbon_size
    sub_color_and_ribbon: [f32; 4],
    /// `[max_generation, 0, 0, 0]` — sub-emitter generation cap.
    cascade: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<ParticleSimUniforms>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuSpawnEvent {
    pos_and_seed: [f32; 4],
    vel_and_count: [f32; 4],
    /// `[parent_generation, 0, 0, 0]` — the child becomes `parent_generation + 1`.
    meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSpawnEvent>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SimCounters {
    queued_events: u32,
    spawned_children: u32,
    parent_collisions: u32,
    parent_deaths: u32,
    /// Children dropped by the per-step child-pool budget (reset every resident step).
    overflow_children: u32,
    /// Stateless-oracle attempt counter used to grant at most `child_pool_len` child slots per
    /// call without relying on atomic queue order (reset every step).
    attempted_children: u32,
}

/// Uniform block for `cs_expand_particle_burst` (five `vec4`s = 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct ParticleBurstUniforms {
    origin_lifetime: [f32; 4],
    velocity_spread: [f32; 4],
    color_radius: [f32; 4],
    /// `[slot_offset, count, base_seed, emit_trail]`
    params: [u32; 4],
    /// `[position_spread, lifetime_jitter, trail_capacity, 0]`
    params2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ParticleBurstUniforms>() == 80);

fn pack_attractors_and_colliders(
    attractors: &[ParticleAttractor3D],
    colliders: &[ParticleCollider3D],
) -> (Vec<GpuAttractor>, Vec<[f32; 4]>, Vec<GpuCollider>, Vec<f32>) {
    let mut gpu_att = Vec::with_capacity(attractors.len().max(1));
    let mut vec_data: Vec<[f32; 4]> = Vec::new();
    for a in attractors {
        match a {
            ParticleAttractor3D::Box(b) => gpu_att.push(GpuAttractor {
                world_to_local: b.transform.inverse().to_cols_array_2d(),
                local_to_world: b.transform.to_cols_array_2d(),
                extents_and_kind: [
                    (b.extents.x * 0.5).max(1e-3),
                    (b.extents.y * 0.5).max(1e-3),
                    (b.extents.z * 0.5).max(1e-3),
                    0.0,
                ],
                params: [
                    b.strength,
                    b.attenuation.max(0.0),
                    b.directionality.clamp(0.0, 1.0),
                    0.0,
                ],
                grid_meta: [0; 4],
            }),
            ParticleAttractor3D::Sphere(s) => gpu_att.push(GpuAttractor {
                world_to_local: s.transform.inverse().to_cols_array_2d(),
                local_to_world: s.transform.to_cols_array_2d(),
                extents_and_kind: [
                    s.radius.max(1e-3),
                    s.radius.max(1e-3),
                    s.radius.max(1e-3),
                    1.0,
                ],
                params: [
                    s.strength,
                    s.attenuation.max(0.0),
                    s.directionality.clamp(0.0, 1.0),
                    0.0,
                ],
                grid_meta: [0; 4],
            }),
            ParticleAttractor3D::VectorField(vf) => {
                let off = vec_data.len() as u32;
                let nx = vf.grid_dims[0].max(2);
                let ny = vf.grid_dims[1].max(2);
                let nz = vf.grid_dims[2].max(2);
                let expected = (nx * ny * nz) as usize;
                for i in 0..expected {
                    let v = vf.vectors.get(i).copied().unwrap_or([0.0; 3]);
                    vec_data.push([v[0], v[1], v[2], 0.0]);
                }
                gpu_att.push(GpuAttractor {
                    world_to_local: vf.transform.inverse().to_cols_array_2d(),
                    local_to_world: vf.transform.to_cols_array_2d(),
                    extents_and_kind: [
                        (vf.extents.x * 0.5).max(1e-3),
                        (vf.extents.y * 0.5).max(1e-3),
                        (vf.extents.z * 0.5).max(1e-3),
                        2.0,
                    ],
                    params: [vf.strength, vf.attenuation.max(0.0), 0.0, 0.0],
                    grid_meta: [nx, ny, nz, off],
                });
            }
        }
    }
    if gpu_att.is_empty() {
        gpu_att.push(GpuAttractor::default());
    }
    if vec_data.is_empty() {
        vec_data.push([0.0; 4]);
    }

    let mut gpu_col = Vec::with_capacity(colliders.len().max(1));
    let mut scalar_data: Vec<f32> = Vec::new();
    for c in colliders {
        match c {
            ParticleCollider3D::Box(b) => gpu_col.push(GpuCollider {
                world_to_local: b.transform.inverse().to_cols_array_2d(),
                local_to_world: b.transform.to_cols_array_2d(),
                extents_and_kind: [
                    (b.extents.x * 0.5).max(1e-3),
                    (b.extents.y * 0.5).max(1e-3),
                    (b.extents.z * 0.5).max(1e-3),
                    0.0,
                ],
                params: [
                    b.restitution.clamp(0.0, 1.0),
                    b.friction.clamp(0.0, 1.0),
                    0.1,
                    (b.action as u32) as f32,
                ],
                grid_meta: [0; 4],
            }),
            ParticleCollider3D::Sphere(s) => gpu_col.push(GpuCollider {
                world_to_local: s.transform.inverse().to_cols_array_2d(),
                local_to_world: s.transform.to_cols_array_2d(),
                extents_and_kind: [
                    s.radius.max(1e-3),
                    s.radius.max(1e-3),
                    s.radius.max(1e-3),
                    1.0,
                ],
                params: [
                    s.restitution.clamp(0.0, 1.0),
                    s.friction.clamp(0.0, 1.0),
                    0.1,
                    (s.action as u32) as f32,
                ],
                grid_meta: [0; 4],
            }),
            ParticleCollider3D::HeightField(hf) => {
                let off = scalar_data.len() as u32;
                let w = hf.width.max(2);
                let d = hf.depth.max(2);
                let expected = (w * d) as usize;
                for i in 0..expected {
                    scalar_data.push(hf.heights.get(i).copied().unwrap_or(0.0));
                }
                gpu_col.push(GpuCollider {
                    world_to_local: hf.transform.inverse().to_cols_array_2d(),
                    local_to_world: hf.transform.to_cols_array_2d(),
                    extents_and_kind: [
                        (hf.extents.x * 0.5).max(1e-3),
                        (hf.extents.y * 0.5).max(1e-3),
                        (hf.extents.z * 0.5).max(1e-3),
                        2.0,
                    ],
                    params: [
                        hf.restitution.clamp(0.0, 1.0),
                        hf.friction.clamp(0.0, 1.0),
                        0.2,
                        (hf.action as u32) as f32,
                    ],
                    grid_meta: [w, 1, d, off],
                });
            }
            ParticleCollider3D::Sdf(sdf) => {
                let off = scalar_data.len() as u32;
                let nx = sdf.grid_dims[0].max(2);
                let ny = sdf.grid_dims[1].max(2);
                let nz = sdf.grid_dims[2].max(2);
                let expected = (nx * ny * nz) as usize;
                for i in 0..expected {
                    scalar_data.push(sdf.distances.get(i).copied().unwrap_or(1.0));
                }
                gpu_col.push(GpuCollider {
                    world_to_local: sdf.transform.inverse().to_cols_array_2d(),
                    local_to_world: sdf.transform.to_cols_array_2d(),
                    extents_and_kind: [
                        (sdf.extents.x * 0.5).max(1e-3),
                        (sdf.extents.y * 0.5).max(1e-3),
                        (sdf.extents.z * 0.5).max(1e-3),
                        3.0,
                    ],
                    params: [
                        sdf.restitution.clamp(0.0, 1.0),
                        sdf.friction.clamp(0.0, 1.0),
                        sdf.thickness.max(0.01),
                        (sdf.action as u32) as f32,
                    ],
                    grid_meta: [nx, ny, nz, off],
                });
            }
        }
    }
    if gpu_col.is_empty() {
        gpu_col.push(GpuCollider::default());
    }
    if scalar_data.is_empty() {
        scalar_data.push(1.0);
    }

    (gpu_att, vec_data, gpu_col, scalar_data)
}

impl AdvancedParticleSimInput {
    fn to_uniforms(&self) -> ParticleSimUniforms {
        let p_count = self.particles.len() as u32;
        let sub = self.sub_emitter.unwrap_or_default();
        // Cascade (max_generation > 1) widens the event window from the authored parent range
        // `[0, child_pool_offset)` to every active slot. The generation gate (`g < max_generation`)
        // then decides which child generations may still emit; generation 1 children only start
        // firing on the *next* step (children are created after `cs_particles_step`).
        let cascade = sub.max_generation > 1;
        let parent_limit = if self.sub_emitter.is_some() && sub.child_pool_len > 0 {
            if cascade {
                p_count
            } else {
                sub.child_pool_offset.min(p_count)
            }
        } else {
            p_count
        };
        let sub_enabled_count = if self.sub_emitter.is_some() && sub.child_pool_len > 0 {
            sub.spawn_count
        } else {
            0
        };
        let cap = self.trail_capacity.clamp(2, 32);
        ParticleSimUniforms {
            gravity_and_dt: [
                self.gravity.x,
                self.gravity.y,
                self.gravity.z,
                self.dt.max(0.0),
            ],
            camera_and_damping: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                self.damping.clamp(0.0, 10.0),
            ],
            counts: [
                p_count,
                parent_limit,
                self.attractors.len() as u32,
                self.colliders.len() as u32,
            ],
            trail_and_sub: [
                cap,
                self.ribbon_mesh.sections.clamp(1, cap - 1),
                sub.trigger as u32,
                sub_enabled_count,
            ],
            pool_and_frame: [
                sub.child_pool_offset,
                sub.child_pool_len,
                self.child_cursor,
                self.frame_index,
            ],
            sub_params: [
                sub.inherit_velocity,
                sub.speed_spread.max(0.0),
                sub.child_lifetime.max(0.05),
                sub.child_radius.max(1e-3),
            ],
            sub_color_and_ribbon: [
                sub.child_color[0],
                sub.child_color[1],
                sub.child_color[2],
                self.ribbon_mesh.size.max(1e-3),
            ],
            cascade: [sub.max_generation, 0, 0, 0],
        }
    }
}

// ============================================================================
// 4. CPU Reference Evaluator (Bit-Tight Parity with WGSL Compute Kernels)
// ============================================================================

fn sample_vector_field_trilinear(
    att: &GpuAttractor,
    vec_data: &[[f32; 4]],
    local_pos: Vec3,
    half_extents: Vec3,
) -> Vec3 {
    let nx = att.grid_meta[0].max(2);
    let ny = att.grid_meta[1].max(2);
    let nz = att.grid_meta[2].max(2);
    let off = att.grid_meta[3] as usize;

    let uvw = (local_pos / (half_extents * 2.0) + Vec3::splat(0.5)).clamp(Vec3::ZERO, Vec3::ONE);
    let fx = uvw.x * (nx - 1) as f32;
    let fy = uvw.y * (ny - 1) as f32;
    let fz = uvw.z * (nz - 1) as f32;
    let x0 = (fx.floor() as u32).min(nx - 1);
    let y0 = (fy.floor() as u32).min(ny - 1);
    let z0 = (fz.floor() as u32).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let read = |x: u32, y: u32, z: u32| -> Vec3 {
        let idx = off + ((z * ny + y) * nx + x) as usize;
        let v = vec_data[idx];
        Vec3::new(v[0], v[1], v[2])
    };
    let c00 = read(x0, y0, z0).lerp(read(x1, y0, z0), tx);
    let c10 = read(x0, y1, z0).lerp(read(x1, y1, z0), tx);
    let c01 = read(x0, y0, z1).lerp(read(x1, y0, z1), tx);
    let c11 = read(x0, y1, z1).lerp(read(x1, y1, z1), tx);
    c00.lerp(c10, ty).lerp(c01.lerp(c11, ty), tz)
}

fn eval_attractor_force(att: &GpuAttractor, vec_data: &[[f32; 4]], world_pos: Vec3) -> Vec3 {
    let w2l = Mat4::from_cols_array_2d(&att.world_to_local);
    let l2w = Mat4::from_cols_array_2d(&att.local_to_world);
    let local_p = (w2l * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0)).truncate();
    let he = Vec3::new(
        att.extents_and_kind[0],
        att.extents_and_kind[1],
        att.extents_and_kind[2],
    );
    let kind = att.extents_and_kind[3] as u32;
    let strength = att.params[0];
    let attenuation = att.params[1];
    let directionality = att.params[2];

    let local_dir;
    let falloff;
    if kind == 0 {
        let q = local_p.abs() / he;
        let d = q.x.max(q.y).max(q.z);
        if d > 1.0 {
            return Vec3::ZERO;
        }
        falloff = (1.0 - d).clamp(0.0, 1.0).powf(attenuation);
        let radial = (-local_p).normalize_or_zero();
        local_dir = radial.lerp(Vec3::NEG_Z, directionality).normalize_or_zero();
    } else if kind == 1 {
        let d = local_p.length() / he.x.max(1e-3);
        if d > 1.0 {
            return Vec3::ZERO;
        }
        falloff = (1.0 - d).clamp(0.0, 1.0).powf(attenuation);
        let radial = (-local_p).normalize_or_zero();
        local_dir = radial.lerp(Vec3::NEG_Z, directionality).normalize_or_zero();
    } else {
        let q = local_p.abs() / he;
        let d = q.x.max(q.y).max(q.z);
        if d > 1.0 {
            return Vec3::ZERO;
        }
        falloff = (1.0 - d).clamp(0.0, 1.0).powf(attenuation);
        local_dir = sample_vector_field_trilinear(att, vec_data, local_p, he);
    }

    let world_dir = (l2w * Vec4::new(local_dir.x, local_dir.y, local_dir.z, 0.0)).truncate();
    world_dir * (strength * falloff)
}

fn sample_heightfield(col: &GpuCollider, scalar_data: &[f32], x: f32, z: f32) -> f32 {
    let w = col.grid_meta[0].max(2);
    let d = col.grid_meta[2].max(2);
    let off = col.grid_meta[3] as usize;
    let hx = col.extents_and_kind[0];
    let hz = col.extents_and_kind[2];
    let u = (x / (2.0 * hx) + 0.5).clamp(0.0, 1.0);
    let v = (z / (2.0 * hz) + 0.5).clamp(0.0, 1.0);
    let fx = u * (w - 1) as f32;
    let fz = v * (d - 1) as f32;
    let x0 = (fx.floor() as u32).min(w - 1);
    let z0 = (fz.floor() as u32).min(d - 1);
    let x1 = (x0 + 1).min(w - 1);
    let z1 = (z0 + 1).min(d - 1);
    let tx = fx - x0 as f32;
    let tz = fz - z0 as f32;

    let h00 = scalar_data[off + (z0 * w + x0) as usize];
    let h10 = scalar_data[off + (z0 * w + x1) as usize];
    let h01 = scalar_data[off + (z1 * w + x0) as usize];
    let h11 = scalar_data[off + (z1 * w + x1) as usize];
    let top = h00 + (h10 - h00) * tx;
    let bot = h01 + (h11 - h01) * tx;
    top + (bot - top) * tz
}

fn sample_sdf_grid(col: &GpuCollider, scalar_data: &[f32], local_p: Vec3) -> f32 {
    let nx = col.grid_meta[0].max(2);
    let ny = col.grid_meta[1].max(2);
    let nz = col.grid_meta[2].max(2);
    let off = col.grid_meta[3] as usize;
    let he = Vec3::new(
        col.extents_and_kind[0],
        col.extents_and_kind[1],
        col.extents_and_kind[2],
    );
    let uvw = (local_p / (he * 2.0) + Vec3::splat(0.5)).clamp(Vec3::ZERO, Vec3::ONE);
    let fx = uvw.x * (nx - 1) as f32;
    let fy = uvw.y * (ny - 1) as f32;
    let fz = uvw.z * (nz - 1) as f32;
    let x0 = (fx.floor() as u32).min(nx - 1);
    let y0 = (fy.floor() as u32).min(ny - 1);
    let z0 = (fz.floor() as u32).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let read =
        |x: u32, y: u32, z: u32| -> f32 { scalar_data[off + ((z * ny + y) * nx + x) as usize] };
    let c00 = read(x0, y0, z0) + (read(x1, y0, z0) - read(x0, y0, z0)) * tx;
    let c10 = read(x0, y1, z0) + (read(x1, y1, z0) - read(x0, y1, z0)) * tx;
    let c01 = read(x0, y0, z1) + (read(x1, y0, z1) - read(x0, y0, z1)) * tx;
    let c11 = read(x0, y1, z1) + (read(x1, y1, z1) - read(x0, y1, z1)) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
}

fn resolve_collider(
    col: &GpuCollider,
    scalar_data: &[f32],
    pos: &mut Vec3,
    vel: &mut Vec3,
    p_radius: f32,
) -> (bool, bool) {
    let w2l = Mat4::from_cols_array_2d(&col.world_to_local);
    let l2w = Mat4::from_cols_array_2d(&col.local_to_world);
    let local_p = (w2l * Vec4::new(pos.x, pos.y, pos.z, 1.0)).truncate();
    let he = Vec3::new(
        col.extents_and_kind[0],
        col.extents_and_kind[1],
        col.extents_and_kind[2],
    );
    let kind = col.extents_and_kind[3] as u32;
    let restitution = col.params[0];
    let friction = col.params[1];
    let thickness = col.params[2];
    let action = col.params[3] as u32;

    let mut hit = false;
    let mut local_n = Vec3::Y;
    let mut push_local = local_p;

    if kind == 0 {
        // Box collider
        let q = local_p.abs() - he;
        if q.x < p_radius && q.y < p_radius && q.z < p_radius {
            hit = true;
            let clamped = local_p.clamp(-he, he);
            let outside = local_p - clamped;
            if outside.length_squared() > 1e-8 {
                local_n = outside.normalize();
                push_local = clamped + local_n * p_radius;
            } else {
                let d = he - local_p.abs();
                if d.x <= d.y && d.x <= d.z {
                    let s = if local_p.x >= 0.0 { 1.0 } else { -1.0 };
                    local_n = Vec3::new(s, 0.0, 0.0);
                    push_local.x = s * (he.x + p_radius);
                } else if d.y <= d.z {
                    let s = if local_p.y >= 0.0 { 1.0 } else { -1.0 };
                    local_n = Vec3::new(0.0, s, 0.0);
                    push_local.y = s * (he.y + p_radius);
                } else {
                    let s = if local_p.z >= 0.0 { 1.0 } else { -1.0 };
                    local_n = Vec3::new(0.0, 0.0, s);
                    push_local.z = s * (he.z + p_radius);
                }
            }
        }
    } else if kind == 1 {
        // Sphere collider
        let dist = local_p.length();
        let target_r = he.x + p_radius;
        if dist < target_r {
            hit = true;
            local_n = if dist > 1e-5 { local_p / dist } else { Vec3::Y };
            push_local = local_n * target_r;
        }
    } else if kind == 2 {
        // HeightField collider
        if local_p.x.abs() <= he.x && local_p.z.abs() <= he.z {
            let h = sample_heightfield(col, scalar_data, local_p.x, local_p.z);
            if local_p.y < h + p_radius && local_p.y >= h - thickness - he.y {
                hit = true;
                let eps = (2.0 * he.x / col.grid_meta[0].max(2) as f32).max(1e-3);
                let hx0 = sample_heightfield(col, scalar_data, local_p.x - eps, local_p.z);
                let hx1 = sample_heightfield(col, scalar_data, local_p.x + eps, local_p.z);
                let hz0 = sample_heightfield(col, scalar_data, local_p.x, local_p.z - eps);
                let hz1 = sample_heightfield(col, scalar_data, local_p.x, local_p.z + eps);
                local_n = Vec3::new(-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps))
                    .normalize_or_zero();
                push_local.y = h + p_radius;
            }
        }
    } else {
        // 3D SDF collider
        if local_p.x.abs() <= he.x && local_p.y.abs() <= he.y && local_p.z.abs() <= he.z {
            let sdf = sample_sdf_grid(col, scalar_data, local_p);
            if sdf < p_radius && sdf > -thickness {
                hit = true;
                let eps = (2.0 * he.x / col.grid_meta[0].max(2) as f32).max(1e-3);
                let gx = sample_sdf_grid(col, scalar_data, local_p + Vec3::X * eps)
                    - sample_sdf_grid(col, scalar_data, local_p - Vec3::X * eps);
                let gy = sample_sdf_grid(col, scalar_data, local_p + Vec3::Y * eps)
                    - sample_sdf_grid(col, scalar_data, local_p - Vec3::Y * eps);
                let gz = sample_sdf_grid(col, scalar_data, local_p + Vec3::Z * eps)
                    - sample_sdf_grid(col, scalar_data, local_p - Vec3::Z * eps);
                local_n = Vec3::new(gx, gy, gz).normalize_or_zero();
                if local_n.length_squared() < 1e-6 {
                    local_n = Vec3::Y;
                }
                push_local = local_p + local_n * (p_radius - sdf);
            }
        }
    }

    if !hit {
        return (false, false);
    }

    if action == 2 {
        return (true, true);
    }

    *pos = (l2w * Vec4::new(push_local.x, push_local.y, push_local.z, 1.0)).truncate();
    let world_n = (l2w * Vec4::new(local_n.x, local_n.y, local_n.z, 0.0))
        .truncate()
        .normalize_or_zero();
    let vn = vel.dot(world_n);
    if vn < 0.0 {
        let vt = *vel - world_n * vn;
        let bounce = if action == 0 { restitution } else { 0.0 };
        *vel = vt * (1.0 - friction) - world_n * (vn * bounce);
    }
    (true, false)
}

/// Build camera-aligned [`RibbonTrailMesh`] quad-strip vertices (6 vertices per segment) on CPU.
#[must_use]
pub fn build_ribbon_trail_mesh_cpu(
    particles: &[AdvancedGpuParticle],
    trail_ring: &[[f32; 4]],
    trail_capacity: u32,
    ribbon: RibbonTrailMesh,
    camera_pos: Vec3,
) -> Vec<TrailVertex> {
    let cap = trail_capacity.clamp(2, 32);
    let sections = ribbon.sections.clamp(1, cap - 1);
    let verts_per_particle = (sections as usize) * 6;
    let mut out = vec![TrailVertex::default(); particles.len() * verts_per_particle];

    for (pi, p) in particles.iter().enumerate() {
        let alive = (p.state_meta[0] & PARTICLE_FLAG_ALIVE) != 0;
        let emit_trail = (p.state_meta[0] & PARTICLE_FLAG_EMIT_TRAIL) != 0;
        if !alive || !emit_trail {
            continue;
        }
        let head = p.state_meta[2];
        let base_ring = pi * (cap as usize);
        let base_v = pi * verts_per_particle;

        for s in 0..sections {
            let idx0 = (head.wrapping_sub(s)) % cap;
            let idx1 = (head.wrapping_sub(s + 1)) % cap;
            let p0 = Vec3::new(
                trail_ring[base_ring + idx0 as usize][0],
                trail_ring[base_ring + idx0 as usize][1],
                trail_ring[base_ring + idx0 as usize][2],
            );
            let p1 = Vec3::new(
                trail_ring[base_ring + idx1 as usize][0],
                trail_ring[base_ring + idx1 as usize][1],
                trail_ring[base_ring + idx1 as usize][2],
            );

            let tang = (p0 - p1).normalize_or_zero();
            let tang = if tang.length_squared() > 1e-6 {
                tang
            } else {
                Vec3::Y
            };
            let to_cam = (camera_pos - p0).normalize_or_zero();
            let side = tang.cross(to_cam).normalize_or_zero();
            let side = if side.length_squared() > 1e-6 {
                side
            } else {
                Vec3::X
            };
            let norm = side.cross(tang).normalize_or_zero();

            let u0 = s as f32 / sections as f32;
            let u1 = (s + 1) as f32 / sections as f32;
            let w0 = ribbon.size * 0.5 * if ribbon.taper_tail { 1.0 - u0 } else { 1.0 };
            let w1 = ribbon.size * 0.5 * if ribbon.taper_tail { 1.0 - u1 } else { 1.0 };

            let a = p0 - side * w0;
            let b = p0 + side * w0;
            let c = p1 + side * w1;
            let d = p1 - side * w1;
            let col = [p.color_size[0], p.color_size[1], p.color_size[2], 1.0 - u0];

            let off = base_v + (s as usize) * 6;
            out[off] = TrailVertex {
                position_u: [a.x, a.y, a.z, u0],
                normal_v: [norm.x, norm.y, norm.z, 0.0],
                color: col,
            };
            out[off + 1] = TrailVertex {
                position_u: [b.x, b.y, b.z, u0],
                normal_v: [norm.x, norm.y, norm.z, 1.0],
                color: col,
            };
            out[off + 2] = TrailVertex {
                position_u: [c.x, c.y, c.z, u1],
                normal_v: [norm.x, norm.y, norm.z, 1.0],
                color: col,
            };
            out[off + 3] = TrailVertex {
                position_u: [a.x, a.y, a.z, u0],
                normal_v: [norm.x, norm.y, norm.z, 0.0],
                color: col,
            };
            out[off + 4] = TrailVertex {
                position_u: [c.x, c.y, c.z, u1],
                normal_v: [norm.x, norm.y, norm.z, 1.0],
                color: col,
            };
            out[off + 5] = TrailVertex {
                position_u: [d.x, d.y, d.z, u1],
                normal_v: [norm.x, norm.y, norm.z, 0.0],
                color: col,
            };
        }
    }

    out
}

/// Build parallel-transported cylindrical [`TubeTrailMesh`] vertices on CPU.
#[must_use]
pub fn build_tube_trail_mesh_cpu(
    particles: &[AdvancedGpuParticle],
    trail_ring: &[[f32; 4]],
    trail_capacity: u32,
    tube: TubeTrailMesh,
) -> Vec<TrailVertex> {
    let cap = trail_capacity.clamp(2, 32);
    let sections = tube.sections.clamp(1, cap - 1);
    let radial = tube.radial_steps.clamp(3, 16);
    let mut out = Vec::new();

    for (pi, p) in particles.iter().enumerate() {
        if (p.state_meta[0] & PARTICLE_FLAG_ALIVE) == 0
            || (p.state_meta[0] & PARTICLE_FLAG_EMIT_TRAIL) == 0
        {
            continue;
        }
        let head = p.state_meta[2];
        let base_ring = pi * (cap as usize);
        let mut prev_n = Vec3::X;

        for s in 0..sections {
            let idx0 = (head.wrapping_sub(s)) % cap;
            let idx1 = (head.wrapping_sub(s + 1)) % cap;
            let p0 = Vec3::from_slice(&trail_ring[base_ring + idx0 as usize][..3]);
            let p1 = Vec3::from_slice(&trail_ring[base_ring + idx1 as usize][..3]);
            let mut tang = (p0 - p1).normalize_or_zero();
            if tang.length_squared() < 1e-6 {
                tang = Vec3::Y;
            }
            let mut n_vec = (prev_n - tang * prev_n.dot(tang)).normalize_or_zero();
            if n_vec.length_squared() < 1e-6 {
                n_vec = tang.any_orthogonal_vector();
            }
            prev_n = n_vec;
            let b_vec = tang.cross(n_vec).normalize_or_zero();

            let u0 = s as f32 / sections as f32;
            let u1 = (s + 1) as f32 / sections as f32;
            let r0 = tube.radius * if tube.taper_tail { 1.0 - u0 } else { 1.0 };
            let r1 = tube.radius * if tube.taper_tail { 1.0 - u1 } else { 1.0 };
            let col = [p.color_size[0], p.color_size[1], p.color_size[2], 1.0 - u0];

            for ri in 0..radial {
                let a0 = (ri as f32 / radial as f32) * 2.0 * PI;
                let a1 = ((ri + 1) as f32 / radial as f32) * 2.0 * PI;
                let dir0 = n_vec * a0.cos() + b_vec * a0.sin();
                let dir1 = n_vec * a1.cos() + b_vec * a1.sin();
                let v00 = p0 + dir0 * r0;
                let v10 = p0 + dir1 * r0;
                let v01 = p1 + dir0 * r1;
                let v11 = p1 + dir1 * r1;
                out.push(TrailVertex {
                    position_u: [v00.x, v00.y, v00.z, u0],
                    normal_v: [dir0.x, dir0.y, dir0.z, 0.0],
                    color: col,
                });
                out.push(TrailVertex {
                    position_u: [v10.x, v10.y, v10.z, u0],
                    normal_v: [dir1.x, dir1.y, dir1.z, 1.0],
                    color: col,
                });
                out.push(TrailVertex {
                    position_u: [v11.x, v11.y, v11.z, u1],
                    normal_v: [dir1.x, dir1.y, dir1.z, 1.0],
                    color: col,
                });
                out.push(TrailVertex {
                    position_u: [v00.x, v00.y, v00.z, u0],
                    normal_v: [dir0.x, dir0.y, dir0.z, 0.0],
                    color: col,
                });
                out.push(TrailVertex {
                    position_u: [v11.x, v11.y, v11.z, u1],
                    normal_v: [dir1.x, dir1.y, dir1.z, 1.0],
                    color: col,
                });
                out.push(TrailVertex {
                    position_u: [v01.x, v01.y, v01.z, u1],
                    normal_v: [dir0.x, dir0.y, dir0.z, 0.0],
                    color: col,
                });
            }
        }
    }

    out
}

/// Step advanced GPU particle simulation (attractors, colliders, trails, sub-emitters) on CPU.
#[must_use]
pub fn step_advanced_particles_cpu(input: &AdvancedParticleSimInput) -> AdvancedParticleSimOutput {
    let t0 = Instant::now();
    let u = input.to_uniforms();
    let (gpu_att, vec_data, gpu_col, scalar_data) =
        pack_attractors_and_colliders(&input.attractors, &input.colliders);

    let mut particles = input.particles.clone();
    let cap = u.trail_and_sub[0];
    let mut trail_ring = vec![[0.0_f32; 4]; particles.len() * (cap as usize)];
    let copy_tr = trail_ring.len().min(input.trail_ring.len());
    trail_ring[..copy_tr].copy_from_slice(&input.trail_ring[..copy_tr]);

    let mut events = Vec::<GpuSpawnEvent>::new();
    let mut counters = SimCounters::default();

    let dt = u.gravity_and_dt[3];
    let gravity = Vec3::new(
        u.gravity_and_dt[0],
        u.gravity_and_dt[1],
        u.gravity_and_dt[2],
    );
    let damping = u.camera_and_damping[3];
    let parent_limit = u.counts[1] as usize;
    let att_count = u.counts[2] as usize;
    let col_count = u.counts[3] as usize;
    let sub_trigger = u.trail_and_sub[2];
    let sub_spawn_count = u.trail_and_sub[3];
    let max_generation = u.cascade[0];

    for (pi, p) in particles.iter_mut().enumerate() {
        p.state_meta[0] &= !(PARTICLE_FLAG_COLLIDED_THIS_STEP | PARTICLE_FLAG_DIED_THIS_STEP);
        if !p.is_alive() {
            continue;
        }

        let mut pos = Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]);
        let mut vel = Vec3::new(p.vel_life[0], p.vel_life[1], p.vel_life[2]);
        let age = p.pos_age[3] + dt;
        let life = p.vel_life[3];
        let p_radius = p.color_size[3].max(1e-3);

        let mut accel = gravity;
        for att in gpu_att.iter().take(att_count) {
            accel += eval_attractor_force(att, &vec_data, pos);
        }
        vel += accel * dt;
        vel *= (1.0 - damping * dt).clamp(0.0, 1.0);
        pos += vel * dt;

        let mut collided = false;
        let mut killed = false;
        for col in gpu_col.iter().take(col_count) {
            let (h, k) = resolve_collider(col, &scalar_data, &mut pos, &mut vel, p_radius);
            if h {
                collided = true;
                p.state_meta[3] = p.state_meta[3].saturating_add(1);
            }
            if k {
                killed = true;
            }
        }

        let expired = age >= life || killed;
        if collided {
            p.state_meta[0] |= PARTICLE_FLAG_COLLIDED_THIS_STEP;
            if pi < parent_limit {
                counters.parent_collisions += 1;
            }
        }
        if expired {
            p.state_meta[0] &= !PARTICLE_FLAG_ALIVE;
            p.state_meta[0] |= PARTICLE_FLAG_DIED_THIS_STEP;
            if pi < parent_limit {
                counters.parent_deaths += 1;
            }
        }

        p.pos_age = [pos.x, pos.y, pos.z, age];
        p.vel_life = [vel.x, vel.y, vel.z, life];

        if (p.state_meta[0] & PARTICLE_FLAG_EMIT_TRAIL) != 0 {
            let head = p.state_meta[2].wrapping_add(1);
            p.state_meta[2] = head;
            let slot = pi * (cap as usize) + (head % cap) as usize;
            trail_ring[slot] = [pos.x, pos.y, pos.z, age];
        }

        if pi < parent_limit && sub_spawn_count > 0 && p.generation() < max_generation {
            let fire = (sub_trigger == 0 && expired) || (sub_trigger == 1 && collided);
            if fire {
                counters.queued_events += 1;
                events.push(GpuSpawnEvent {
                    pos_and_seed: [
                        pos.x,
                        pos.y,
                        pos.z,
                        f32::from_bits(p.state_meta[1] ^ u.pool_and_frame[3]),
                    ],
                    vel_and_count: [vel.x, vel.y, vel.z, sub_spawn_count as f32],
                    meta: [p.generation(), 0, 0, 0],
                });
            }
        }
    }

    // Consume sub-emitter spawn events into child pool ring
    let mut cursor = u.pool_and_frame[2];
    let pool_off = u.pool_and_frame[0];
    let pool_len = u.pool_and_frame[1];
    if pool_len > 0 && sub_spawn_count > 0 {
        // Deterministic per-step budget: a ring-wrapping single step would otherwise have two
        // event invocations write the same slot. Trailing children beyond `budget` are dropped
        // and counted; the cursor advances only by children that really exist.
        let total_children = (events.len() as u64).saturating_mul(u64::from(sub_spawn_count));
        let budget = total_children.min(u64::from(pool_len)) as u32;
        counters.overflow_children = total_children.saturating_sub(u64::from(budget)).min(u64::from(u32::MAX)) as u32;
        let mut spawned_this_step = 0u32;
        'events: for ev in &events {
            let ev_pos = Vec3::new(ev.pos_and_seed[0], ev.pos_and_seed[1], ev.pos_and_seed[2]);
            let ev_vel = Vec3::new(
                ev.vel_and_count[0],
                ev.vel_and_count[1],
                ev.vel_and_count[2],
            );
            let base_seed = ev.pos_and_seed[3].to_bits();
            let count = ev.vel_and_count[3] as u32;
            let child_generation = ev.meta[0].wrapping_add(1);
            for k in 0..count {
                if spawned_this_step >= budget {
                    break 'events;
                }
                let slot_idx = (pool_off + (cursor % pool_len)) as usize;
                cursor = cursor.wrapping_add(1);
                if let Some(child) = particles.get_mut(slot_idx) {
                    let s = base_seed.wrapping_add(k.wrapping_mul(977));
                    let rx = hash_u32_unit(s) * 2.0 - 1.0;
                    let ry = hash_u32_unit(s.wrapping_add(17)).abs();
                    let rz = hash_u32_unit(s.wrapping_add(53)) * 2.0 - 1.0;
                    let spread = Vec3::new(rx, ry, rz).normalize_or_zero() * u.sub_params[1];
                    let cvel = ev_vel * u.sub_params[0] + spread;
                    *child = AdvancedGpuParticle::new(
                        ev_pos,
                        cvel,
                        u.sub_params[2],
                        [
                            u.sub_color_and_ribbon[0],
                            u.sub_color_and_ribbon[1],
                            u.sub_color_and_ribbon[2],
                        ],
                        u.sub_params[3],
                        s,
                        false,
                    )
                    .with_generation(child_generation);
                    counters.spawned_children += 1;
                    spawned_this_step += 1;
                }
            }
        }
    }

    let ribbon_vertices = build_ribbon_trail_mesh_cpu(
        &particles,
        &trail_ring,
        cap,
        input.ribbon_mesh,
        input.camera_pos,
    );

    AdvancedParticleSimOutput {
        particles,
        trail_ring,
        ribbon_vertices,
        queued_spawn_events: counters.queued_events,
        spawned_children: counters.spawned_children,
        parent_collisions: counters.parent_collisions,
        parent_deaths: counters.parent_deaths,
        overflow_children: counters.overflow_children,
        next_child_cursor: cursor,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

/// Cumulative instrumentation for the stateful (`step_resident`) particle path.
///
/// The counters make the persistence claim checkable: the stateless
/// [`AdvancedParticlesGpuRunner::run`] oracle uploads the whole particle array and trail ring and
/// zeroes the counters on every call, while
/// [`AdvancedParticlesGpuRunner::step_resident`] performs those writes only when it seeds the
/// resident state. `resident_steps` counts every resident dispatch (seed call included).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParticleResidencyMetrics {
    /// Number of full `pt_p` CPU->GPU uploads (the whole particle array).
    pub particle_state_uploads: u64,
    /// Total bytes of those `pt_p` uploads.
    pub particle_state_bytes_uploaded: u64,
    /// Number of `pt_tr` (trail ring) CPU->GPU uploads.
    pub trail_ring_uploads: u64,
    /// Number of `pt_cnt` counter-buffer resets to zero.
    pub counter_resets: u64,
    /// Per-step uniform block (`pt_u`) uploads.
    pub uniform_uploads: u64,
    /// Resident-state seeds (first call, or particle count / trail layout changed).
    pub resident_seeds: u64,
    /// Dispatched resident steps (the seeding call counts as the first step).
    pub resident_steps: u64,
}

/// GPU-side alive-compaction instrumentation, additive to [`ParticleResidencyMetrics`].
///
/// The compaction pass and the indirect-argument reset are **compute dispatches**, so they add
/// no per-frame CPU upload. `indirect_arg_cpu_uploads` exists to make that check explicit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParticleCompactionMetrics {
    /// Logical alive-compaction sequences (one per simulation step).
    pub alive_compaction_steps: u64,
    /// Raw compaction compute dispatches: 3 per step (block counts → block scan → scatter).
    pub compaction_dispatches: u64,
    /// CPU `queue.write_buffer` uploads into `pt_args` / `pt_ribbon_args` (always 0).
    pub indirect_arg_cpu_uploads: u64,
    /// Verification-only readbacks of the compacted index lists / indirect args.
    pub compaction_readbacks: u64,
}

/// Snapshot of the GPU-side alive compaction for one simulation step.
///
/// `billboard_args` / `ribbon_args` are the raw non-indexed `draw_indirect` argument blocks
/// (`[vertex_count, instance_count, first_vertex, first_instance]`) consumed by the unified
/// renderer. `alive_indices` / `trail_indices` are the compacted particle-slot index lists the
/// vertex shaders dereference, in **stable ascending slot order** (deterministic: block counts →
/// single-workgroup block prefix scan → rank-ordered scatter; no atomic append order).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParticleCompactionReadback {
    /// `[alive_count * 6, 1, 0, 0]`.
    pub billboard_args: [u32; 4],
    /// `[trail_count * sections * 6, 1, 0, 0]`.
    pub ribbon_args: [u32; 4],
    /// Compacted particle-slot indices (length == alive count).
    pub alive_indices: Vec<u32>,
    /// Compacted alive trail-emitter particle-slot indices (length == trail emitter count).
    pub trail_indices: Vec<u32>,
    /// Particle storage slot capacity the index lists were compacted from.
    pub particle_slots: u32,
    /// Ribbon sections used for the trail vertex stride.
    pub sections: u32,
}

impl ParticleCompactionReadback {
    #[inline]
    #[must_use]
    pub fn alive_count(&self) -> u32 {
        self.alive_indices.len() as u32
    }

    #[inline]
    #[must_use]
    pub fn trail_count(&self) -> u32 {
        self.trail_indices.len() as u32
    }

    /// True when both indirect argument blocks exactly describe the compacted index lists.
    #[must_use]
    pub fn args_consistent(&self) -> bool {
        self.billboard_args == [self.alive_count().saturating_mul(6), 1, 0, 0]
            && self.ribbon_args
                == [
                    self.trail_count()
                        .saturating_mul(self.sections.max(1))
                        .saturating_mul(6),
                    1,
                    0,
                    0,
                ]
    }
}

/// Small verification-only readback of the GPU sub-emitter counters (`pt_cnt`), without copying
/// particle state, trail ring or ribbon vertices.
///
/// `spawned_children` is the persistent child-ring cursor for the resident path (cumulative
/// since the seed) and the per-call budget for the stateless oracle. `queued_events`,
/// `parent_collisions`, `parent_deaths`, `overflow_children` and `attempted_children` are reset
/// every step. This is a harness-only helper; the frame path never calls it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParticleSubEmitterCounters {
    /// Sub-emitter events queued by this step (after the generation gate).
    pub queued_events: u32,
    /// Resident: persistent child-ring cursor; stateless: children spawned this call.
    pub spawned_children: u32,
    /// Emitter-range collisions this step.
    pub parent_collisions: u32,
    /// Emitter-range deaths this step.
    pub parent_deaths: u32,
    /// Children dropped by the per-step child-pool budget this step.
    pub overflow_children: u32,
    /// Stateless-oracle attempt counter for this call (`child_pool_len` cap).
    pub attempted_children: u32,
}

/// Cumulative instrumentation of the resident **spawn / burst channel** (additive to
/// [`ParticleResidencyMetrics`], whose `particle_state_uploads` counts only whole-array
/// uploads). Direct slot appends and GPU burst expansions are counted separately so a proof can
/// show that appending slots never rewrites the seeded particle array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParticleSpawnMetrics {
    /// Successful spawn/burst calls.
    pub spawn_requests: u64,
    /// Particle slots appended to the resident tail.
    pub spawn_slots_appended: u64,
    /// Incremental `pt_p` slice uploads from
    /// [`AdvancedParticlesGpuRunner::append_resident_particles`].
    pub append_state_uploads: u64,
    /// Bytes written by those partial `pt_p` uploads.
    pub append_state_bytes_uploaded: u64,
    /// Incremental `pt_tr` slice uploads that initialise the new slots' trail rows.
    pub append_trail_uploads: u64,
    /// Bytes written by those partial `pt_tr` uploads.
    pub append_trail_bytes_uploaded: u64,
    /// Burst descriptor uniform uploads (`pt_burst_u`).
    pub burst_descriptor_uploads: u64,
    /// Bytes of those burst descriptors.
    pub burst_descriptor_bytes_uploaded: u64,
    /// `cs_expand_particle_burst` compute dispatches.
    pub burst_dispatches: u64,
    /// Rejected spawn/burst requests (not seeded, empty batch, overflow, non-finite input).
    pub spawn_rejections: u64,
}

/// Receipt returned by one resident spawn / burst call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParticleSpawnReceipt {
    /// First resident storage slot written by the call.
    pub slot_offset: u32,
    /// Number of slots appended.
    pub slot_count: u32,
    /// Resident active slot count after the call (the range the next step compacts).
    pub active_count: u32,
    /// Slot capacity reserved by the resident seed (`resident_capacity`).
    pub capacity: u32,
    /// Bytes uploaded to particle storage by this call (`64 * slot_count` for a direct append,
    /// `0` for a GPU burst).
    pub particle_state_bytes_uploaded: u64,
    /// Bytes uploaded to the trail ring for the new slots (0 for a GPU burst, which writes its
    /// own trail rows on the device).
    pub trail_ring_bytes_uploaded: u64,
    /// Bytes of the burst descriptor uniform (0 for a direct append).
    pub burst_descriptor_bytes_uploaded: u64,
    /// True when the slots were expanded by the GPU burst compute pipeline.
    pub gpu_burst: bool,
}

/// Per-step GPU timestamps around the four particle compute stages.
///
/// Captured with `wgpu::QueryType::Timestamp` (`TIMESTAMP_QUERY` +
/// `TIMESTAMP_QUERY_INSIDE_ENCODERS`); the readback/wait is outside the measured span.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParticleGpuStepTimings {
    pub particle_step_ms: f64,
    pub sub_emitter_ms: f64,
    /// `cs_reset_draw_args` + `cs_compact_alive`.
    pub alive_compaction_ms: f64,
    /// Sub-pass breakdown of `alive_compaction_ms`: `cs_compact_block_counts_pass`.
    pub compaction_block_counts_ms: f64,
    /// Sub-pass breakdown of `alive_compaction_ms`: `cs_compact_scan_blocks_pass`.
    pub compaction_scan_ms: f64,
    /// Sub-pass breakdown of `alive_compaction_ms`: `cs_compact_scatter_pass`.
    pub compaction_scatter_ms: f64,
    pub trail_geometry_ms: f64,
    /// Sum of all four compute stages.
    pub total_ms: f64,
}

#[derive(Debug)]
struct ParticleGpuTimers {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl ParticleGpuTimers {
    fn new(device: &wgpu::Device) -> Self {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu_particles_adv_timing_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: 12,
        });
        let size = 12 * std::mem::size_of::<u64>() as u64;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_particles_adv_timing_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_particles_adv_timing_staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            queries,
            resolve,
            staging,
        }
    }
}

/// Encode one compute pass with an optional begin/end timestamp pair (the
/// `ComputePassTimestampWrites` path for devices with `TIMESTAMP_QUERY` but without
/// `TIMESTAMP_QUERY_INSIDE_ENCODERS` — e.g. Apple Metal).
#[allow(clippy::too_many_arguments)]
fn encode_particle_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: [u32; 3],
    timestamps: Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)>,
) {
    let timestamp_writes = timestamps.map(|(query_set, begin, end)| {
        wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: begin,
            end_of_pass_write_index: end,
        }
    });
    let desc = wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes,
    };
    let mut pass = encoder.begin_compute_pass(&desc);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
}

/// Reusable cached GPU runner for Advanced Particles + Sub-Emitters + Ribbon Trails (0 allocs in steady state).
///
/// Two calling conventions share the same compiled pipelines and buffer pool:
/// - [`Self::run`] / [`Self::run_with_readback`]: **stateless oracle**, re-uploads the whole
///   `input.particles` / `input.trail_ring` state and resets the counters on every call (the
///   behaviour existing callers and CPU-parity tests rely on).
/// - [`Self::step_resident`] / [`Self::step_resident_with_readback`]: **stateful GPU-resident
///   step**. The first call (the seed) uploads the authored initial state once; later calls only
///   write the per-step uniform/dynamics blocks and dispatch the same in-place compute kernels,
///   so `pt_p` / `pt_tr` / `pt_cnt` are neither re-uploaded nor zeroed.
#[derive(Debug)]
pub struct AdvancedParticlesGpuRunner {
    bgl: wgpu::BindGroupLayout,
    trail_bgl: wgpu::BindGroupLayout,
    compact_bgl: wgpu::BindGroupLayout,
    step_pipe: wgpu::ComputePipeline,
    sub_pipe: wgpu::ComputePipeline,
    trail_pipe: wgpu::ComputePipeline,
    compact_count_pipe: wgpu::ComputePipeline,
    compact_scan_pipe: wgpu::ComputePipeline,
    compact_scatter_pipe: wgpu::ComputePipeline,
    sub_reset_pipe: wgpu::ComputePipeline,
    sub_det_bgl: wgpu::BindGroupLayout,
    sub_det_count_pipe: wgpu::ComputePipeline,
    sub_det_scan_pipe: wgpu::ComputePipeline,
    sub_det_collect_pipe: wgpu::ComputePipeline,
    sub_det_consume_pipe: wgpu::ComputePipeline,
    burst_bgl: wgpu::BindGroupLayout,
    burst_pipe: wgpu::ComputePipeline,
    pool: GpuBufferPool,
    trail_ring_scratch: Vec<[f32; 4]>,
    empty_events_scratch: Vec<GpuSpawnEvent>,
    seed_particles_scratch: Vec<AdvancedGpuParticle>,
    has_dispatched: bool,
    residency: ParticleResidencyMetrics,
    compaction: ParticleCompactionMetrics,
    spawn: ParticleSpawnMetrics,
    /// `(particle_count, trail_capacity, ribbon_sections)` of the seeded resident state.
    resident_layout: Option<(usize, u32, u32)>,
    /// Active resident slot range `[0, resident_active)` (the seed count, grown by appends).
    resident_active: u32,
    /// Resident slot capacity reserved at the seed for incremental spawns.
    resident_capacity: u32,
    /// Next slot a recycling burst writes (`[0, resident_capacity)`, wraps).
    resident_ring_cursor: u32,
    /// Child-ring cursor at the resident seed (`input.child_cursor`). After the seed the
    /// resident GPU counters carry the cursor; the host never round-trips it for the frame path.
    resident_child_cursor_base: u32,
    /// Cumulative children spawned since the seed, from the most recent readback.
    resident_children_total: u32,
    /// Layout of the most recent dispatch (not only resident seeds), for compaction readback.
    last_particle_count: usize,
    last_sections: u32,
    timers: Option<ParticleGpuTimers>,
}

impl AdvancedParticlesGpuRunner {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        use ComputeBinding as B;
        let bgl = create_compute_bgl(
            device,
            "gpu_particles_adv_bgl",
            &[
                B::Uniform,
                B::StorageRw,
                B::StorageRw,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let trail_bgl = create_compute_bgl(
            device,
            "gpu_trail_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let compact_bgl = create_compute_bgl(
            device,
            "gpu_particles_compact_bgl",
            &[
                B::Uniform,
                B::StorageRo,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let mut step_pipes = create_compute_pipelines(
            device,
            "gpu_particles_advanced_wgsl",
            GPU_PARTICLES_ADVANCED_WGSL,
            &bgl,
            &[
                "cs_particles_step",
                "cs_consume_sub_emitters",
                "cs_reset_sub_step_counters",
            ],
            cache,
        );
        let sub_reset_pipe = step_pipes.pop().expect("sub reset");
        let sub_pipe = step_pipes.pop().expect("sub");
        let step_pipe = step_pipes.pop().expect("step");
        // Deterministic resident sub-emitter expansion: block counts -> block scan -> event
        // snapshot -> consume. The snapshot is required for cascade: once children in the child
        // pool also emit, a parent slot can be overwritten by another invocation in the same
        // step, so the consume pass must never read live particle state.
        let sub_det_bgl = create_compute_bgl(
            device,
            "gpu_particles_sub_emitter_det_bgl",
            &[
                B::Uniform,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
                B::StorageRw,
            ],
        );
        let mut sub_det_pipes = create_compute_pipelines(
            device,
            "gpu_particles_sub_emitter_wgsl",
            GPU_PARTICLES_SUB_EMITTER_WGSL,
            &sub_det_bgl,
            &[
                "cs_sub_block_counts",
                "cs_sub_scan_blocks",
                "cs_sub_collect_events",
                "cs_sub_consume",
            ],
            cache,
        );
        let sub_det_consume_pipe = sub_det_pipes.pop().expect("sub det consume");
        let sub_det_collect_pipe = sub_det_pipes.pop().expect("sub det collect");
        let sub_det_scan_pipe = sub_det_pipes.pop().expect("sub det scan");
        let sub_det_count_pipe = sub_det_pipes.pop().expect("sub det count");
        let trail_pipe = create_compute_pipelines(
            device,
            "gpu_trail_geometry_wgsl",
            GPU_TRAIL_GEOMETRY_WGSL,
            &trail_bgl,
            &["cs_build_trail_geometry"],
            cache,
        )
        .pop()
        .expect("trail");
        let mut compact_pipes = create_compute_pipelines(
            device,
            "gpu_particles_compact_wgsl",
            GPU_PARTICLES_COMPACT_WGSL,
            &compact_bgl,
            &[
                "cs_compact_block_counts",
                "cs_compact_scan_blocks",
                "cs_compact_scatter",
            ],
            cache,
        );
        let compact_scatter_pipe = compact_pipes.pop().expect("compact scatter");
        let compact_scan_pipe = compact_pipes.pop().expect("compact scan");
        let compact_count_pipe = compact_pipes.pop().expect("compact count");

        // GPU burst expansion: one small uniform descriptor -> `count` resident particle slots.
        let burst_bgl = create_compute_bgl(
            device,
            "gpu_particles_burst_bgl",
            &[B::Uniform, B::StorageRw, B::StorageRw],
        );
        let burst_pipe = create_compute_pipelines(
            device,
            "gpu_particles_burst_wgsl",
            GPU_PARTICLES_BURST_WGSL,
            &burst_bgl,
            &["cs_expand_particle_burst"],
            cache,
        )
        .pop()
        .expect("burst");

        Self {
            bgl,
            trail_bgl,
            compact_bgl,
            step_pipe,
            sub_pipe,
            trail_pipe,
            compact_count_pipe,
            compact_scan_pipe,
            compact_scatter_pipe,
            sub_reset_pipe,
            sub_det_bgl,
            sub_det_count_pipe,
            sub_det_scan_pipe,
            sub_det_collect_pipe,
            sub_det_consume_pipe,
            burst_bgl,
            burst_pipe,
            pool: GpuBufferPool::new(),
            trail_ring_scratch: Vec::new(),
            empty_events_scratch: Vec::new(),
            seed_particles_scratch: Vec::new(),
            has_dispatched: false,
            residency: ParticleResidencyMetrics::default(),
            compaction: ParticleCompactionMetrics::default(),
            spawn: ParticleSpawnMetrics::default(),
            resident_layout: None,
            resident_active: 0,
            resident_ring_cursor: 0,
            resident_capacity: 0,
            resident_child_cursor_base: 0,
            resident_children_total: 0,
            last_particle_count: 0,
            last_sections: 1,
            timers: None,
        }
    }

    pub fn metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    /// Cumulative residency instrumentation (uploads, counter resets, resident steps).
    #[must_use]
    pub const fn residency_metrics(&self) -> ParticleResidencyMetrics {
        self.residency
    }

    /// Cumulative alive-compaction / indirect-argument counters.
    #[must_use]
    pub const fn compaction_metrics(&self) -> ParticleCompactionMetrics {
        self.compaction
    }

    /// Cumulative spawn/burst-channel instrumentation (direct slot appends + GPU burst
    /// descriptors/dispatches + rejections).
    #[must_use]
    pub const fn spawn_metrics(&self) -> ParticleSpawnMetrics {
        self.spawn
    }

    /// Active resident slot count (`[0, active)` is the range stepped and compacted). Starts at
    /// the seed's `particles.len()` and grows on each successful spawn/burst call.
    #[must_use]
    pub const fn resident_active_count(&self) -> u32 {
        self.resident_active
    }

    /// Slot capacity reserved by the resident seed (`max(seed len, resident_capacity)`).
    #[must_use]
    pub const fn resident_capacity(&self) -> u32 {
        self.resident_capacity
    }

    /// Spare resident slots still available to the spawn/burst channel.
    #[must_use]
    pub const fn resident_remaining_capacity(&self) -> u32 {
        self.resident_capacity.saturating_sub(self.resident_active)
    }

    /// Child-ring cursor base captured at the resident seed (`input.child_cursor`).
    #[must_use]
    pub const fn resident_child_cursor_base(&self) -> u32 {
        self.resident_child_cursor_base
    }

    /// Cumulative children spawned by the resident sub-emitter since the seed, as of the most
    /// recent readback. Equals `next_child_cursor - resident_child_cursor_base` (mod 2^32).
    #[must_use]
    pub const fn resident_children_spawned_total(&self) -> u32 {
        self.resident_children_total
    }

    /// Direct read-only access to the GPU-resident particle storage buffer (`pt_p`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn particle_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("pt_p"))
    }

    /// Direct read-only access to the GPU-resident ribbon vertex buffer (`pt_ribbon`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn ribbon_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("pt_ribbon"))
    }

    /// Direct read-only access to the compact draw-only ribbon payload (`pt_ribbon_draw`):
    /// one `vec4<f32>` per vertex = position.xyz + the section's colour alpha. The ribbon
    /// vertex shader takes rgb from the particle; `normal_v` and the per-vertex u coordinate
    /// are only produced on the explicit readback path.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn ribbon_draw_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched
            .then(|| self.pool.buffer("pt_ribbon_draw"))
    }

    /// Direct read-only access to the GPU simulation counters buffer (`pt_cnt`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn counters_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("pt_cnt"))
    }

    /// GPU-resident compacted alive particle-slot index list (`pt_alive`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn alive_index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("pt_alive"))
    }

    /// GPU-resident compacted alive trail-emitter index list (`pt_trail_alive`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn trail_index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched
            .then(|| self.pool.buffer("pt_trail_alive"))
    }

    /// GPU-resident billboard `draw_indirect` argument buffer (`pt_args`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn particle_indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched.then(|| self.pool.buffer("pt_args"))
    }

    /// GPU-resident ribbon `draw_indirect` argument buffer (`pt_ribbon_args`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn ribbon_indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_dispatched
            .then(|| self.pool.buffer("pt_ribbon_args"))
    }

    /// Generation hash of exactly the storage buffers the unified particle draw binds
    /// (`pt_p`, `pt_ribbon`, `pt_alive`, `pt_trail_alive`).
    ///
    /// Verification readback staging buffers are intentionally excluded: creating them must not
    /// invalidate the renderer's cached particle bind group.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn draw_resource_generation(&self) -> u64 {
        self.pool.generation_hash(
            &[
                "pt_p",
                "pt_ribbon",
                "pt_ribbon_draw",
                "pt_alive",
                "pt_trail_alive",
            ],
            &[],
            &[],
        )
    }

    /// Dispatch the 3-pass advanced GPU particle pipeline with ZERO mandatory CPU readback stalls
    /// unless `input.debug_readback` is explicitly set to `true`.
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.run_inner(device, queue, input, input.debug_readback)
    }

    /// Explicitly opt into synchronous CPU readback telemetry (`map_and_wait_read_buffers`).
    pub fn run_with_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.run_inner(device, queue, input, true)
    }

    /// **Stateful GPU-resident step** (no mandatory CPU readback).
    ///
    /// The first call for a given `(particle_count, trail_capacity, ribbon_sections)` layout is
    /// the seed: the authored `input.particles` and `input.trail_ring` are uploaded once and the
    /// counters are zeroed. Every later call uploads only the per-step uniform and dynamics
    /// blocks (`pt_u`, attractors/colliders) and dispatches the same in-place compute kernels;
    /// the particle state, trail ring and counters stay on the GPU and are never re-written from
    /// the CPU. A changed layout (or a fresh runner) seeds again.
    ///
    /// **Spawn/burst channel:** reserve spare slots with
    /// [`AdvancedParticleSimInput::resident_capacity`] at the seed, then either call
    /// [`Self::append_resident_particles`] / [`Self::burst_resident`] explicitly or carry a
    /// one-shot batch in [`AdvancedParticleSimInput::resident_spawns`] /
    /// [`AdvancedParticleSimInput::resident_bursts`]. On a non-seed call those batches are
    /// appended **before** this step, so the step and the alive compaction (and therefore the
    /// indirect args) include the new slots in the same frame. Spawn input on the seeding call
    /// is rejected: seed first, then submit spawns. The layout key is the reserved slot
    /// capacity, so growing the active range does not re-seed or re-upload the particle array.
    ///
    /// **Sub-emitters:** `sub_emitter = Some(config)` with `child_pool_len > 0` is accepted. The
    /// child pool must lie inside the reserved resident capacity
    /// (`child_pool_offset + child_pool_len <= capacity`); at the seed the active range is
    /// extended to cover the pool (dead slots, same as an authored dead child pool). With
    /// `max_generation = 1` (the default) emitters are the authored parent range
    /// `[0, child_pool_offset)`. With `max_generation > 1` the event window widens to the full
    /// active range and the generation gate (`generation < max_generation`) lets generation-1
    /// children emit on a later step, generation-2 grandchildren, ... The generation is stored
    /// in the high 24 bits of `state_meta[0]` (flags keep the low byte); children are created
    /// after `cs_particles_step`, so a child can only fire on the NEXT step. Per step the GPU
    /// expands at most `child_pool_len` children (`overflow_children` counts dropped trailing
    /// children, so one step can never wrap two writes onto one ring slot) using the
    /// deterministic four-pass expansion ([`GPU_PARTICLES_SUB_EMITTER_WGSL`], frozen event
    /// snapshot + ascending slot rank), and the same-frame alive compaction includes the new
    /// children. `max_generation > MAX_SUB_EMITTER_GENERATION` and a config whose
    /// `capacity * spawn_count` overflows the 32-bit child budget are rejected before mutation.
    /// Counter semantics: `queued_spawn_events`, `parent_collisions`, `parent_deaths` and
    /// `overflow_children` are per step; the child-ring cursor is persistent (it starts at the
    /// seed's `input.child_cursor`, advances only by the capped budget, and the runner reports
    /// `next_child_cursor` from the GPU counter). No sub-emitter state is uploaded after seed.
    /// `run` / `run_with_readback` remain the stateless sub-emitter oracle (atomic event queue,
    /// same generation gate and per-step budget).
    pub fn step_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.step_resident_inner(device, queue, input, false)
    }

    /// Stateful GPU-resident step with an explicit synchronous readback
    /// (`map_and_wait_read_buffers`, for parity / determinism harnesses only).
    pub fn step_resident_with_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.step_resident_inner(device, queue, input, true)
    }

    /// Stateful GPU-resident step that also records hardware timestamps around the four compute
    /// stages (`cs_particles_step`, `cs_consume_sub_emitters`, reset+`cs_compact_alive`,
    /// `cs_build_trail_geometry`).
    ///
    /// Returns `(output, None)` when the device lacks `TIMESTAMP_QUERY` /
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS` (explicitly NOT_MEASURED, never a fabricated number).
    /// Resolving the timestamps maps a small staging buffer after the step (harness-only).
    pub fn step_resident_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
    ) -> Result<(AdvancedParticleSimOutput, Option<ParticleGpuStepTimings>), RenderHardwareError>
    {
        self.step_resident_inner_timed(device, queue, input, false, true)
    }

    fn step_resident_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
        readback: bool,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.step_resident_inner_timed(device, queue, input, readback, false)
            .map(|(out, _)| out)
    }

    fn step_resident_inner_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
        readback: bool,
        timed: bool,
    ) -> Result<(AdvancedParticleSimOutput, Option<ParticleGpuStepTimings>), RenderHardwareError>
    {
        let cap = input.trail_capacity.clamp(2, 32);
        let sections = input.ribbon_mesh.sections.clamp(1, cap - 1);
        // The layout key is the *reserved slot capacity*: growing the active range with the
        // spawn/burst channel must not look like a new layout (which would re-seed and upload
        // the whole particle array).
        let capacity = input.particles.len().max(input.resident_capacity as usize);
        // Resident sub-emitter validation happens before any state mutation (spawn batches
        // below, counter resets, uniform uploads). The child ring slice must lie inside the
        // reserved resident slot capacity so the GPU consumer can never write past it.
        if let Some(sub) = input.sub_emitter.filter(|sub| sub.child_pool_len > 0) {
            let pool_end = u64::from(sub.child_pool_offset) + u64::from(sub.child_pool_len);
            if pool_end > capacity as u64 {
                return Err(RenderHardwareError::Execution(format!(
                    "step_resident: sub-emitter child pool [{}..{}) exceeds the resident capacity {capacity}",
                    sub.child_pool_offset, pool_end
                )));
            }
            let finite = [
                sub.inherit_velocity,
                sub.speed_spread,
                sub.child_lifetime,
                sub.child_radius,
                sub.child_color[0],
                sub.child_color[1],
                sub.child_color[2],
            ]
            .iter()
            .all(|v| v.is_finite());
            if !finite {
                return Err(RenderHardwareError::Execution(
                    "step_resident: non-finite sub-emitter parameter".into(),
                ));
            }
            if sub.max_generation > MAX_SUB_EMITTER_GENERATION {
                return Err(RenderHardwareError::Execution(format!(
                    "step_resident: sub-emitter max_generation {} exceeds the representable {MAX_SUB_EMITTER_GENERATION}",
                    sub.max_generation
                )));
            }
            // `cs_sub_scan_blocks` computes `queued_events * spawn_count` in 32-bit arithmetic.
            // Reject a configuration that could overflow it before any state mutation: an
            // overflowing per-step child budget would defeat the child-ring cap.
            if (capacity as u128).saturating_mul(u128::from(sub.spawn_count))
                > u128::from(u32::MAX)
            {
                return Err(RenderHardwareError::Execution(format!(
                    "step_resident: sub-emitter spawn_count {} x capacity {capacity} overflows the 32-bit child budget",
                    sub.spawn_count
                )));
            }
        }
        let layout = (capacity, cap, sections);
        let seed = self.resident_layout != Some(layout);
        let has_spawns = !input.resident_spawns.is_empty() || !input.resident_bursts.is_empty();
        if seed && has_spawns {
            return Err(RenderHardwareError::Execution(
                "step_resident: resident_spawns/resident_bursts cannot be combined with the seeding call; seed the resident state first, then submit spawns on a later call".into(),
            ));
        }
        if seed && input.particles.is_empty() {
            // Fail closed: a seedless per-frame input (empty `particles` / `trail_ring`, sent by
            // `ContinuumParticleProducer::frame_input` after its seed frame) is only valid for an
            // already-seeded runner with the same `(capacity, cap, sections)` layout. Seeding
            // from an omitted payload would silently seed a dead/empty particle array.
            return Err(RenderHardwareError::Execution(format!(
                "step_resident: seeding resident layout {layout:?} needs the authored particle seed; input.particles is empty"
            )));
        }
        if seed {
            self.resident_layout = Some(layout);
            self.residency.resident_seeds += 1;
        } else if has_spawns {
            // One-shot incremental spawn inputs carried on the per-step input (the unified
            // renderer's frame path): append/burst BEFORE this step so the step and the alive
            // compaction below see the new slots in the same frame.
            if !input.resident_spawns.is_empty() {
                self.append_resident_particles(device, queue, &input.resident_spawns)?;
            }
            for burst in &input.resident_bursts {
                self.burst_resident(device, queue, burst)?;
            }
        }
        self.dispatch_inner_timed(device, queue, input, readback, Some(seed), timed)
    }

    fn run_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
        readback: bool,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.dispatch_inner(device, queue, input, readback, None)
    }

    /// Shared encoder for the stateless oracle (`resident = None`) and the stateful path
    /// (`resident = Some(seed_this_call)`).
    fn dispatch_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
        readback: bool,
        resident: Option<bool>,
    ) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
        self.dispatch_inner_timed(device, queue, input, readback, resident, false)
            .map(|(out, _)| out)
    }

    /// Shared encoder for the stateless oracle (`resident = None`) and the stateful path
    /// (`resident = Some(seed_this_call)`), optionally recording hardware timestamp queries.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_inner_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &AdvancedParticleSimInput,
        readback: bool,
        resident: Option<bool>,
        timed: bool,
    ) -> Result<(AdvancedParticleSimOutput, Option<ParticleGpuStepTimings>), RenderHardwareError>
    {
        let t0 = Instant::now();
        let timing_active = timed && device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if timing_active && self.timers.is_none() {
            self.timers = Some(ParticleGpuTimers::new(device));
        }
        // Resident slot bookkeeping. On the seed the active range is the authored particle
        // count and the capacity is `max(particles.len(), resident_capacity)` (spare tail
        // slots); on later resident calls the runner's own active count is authoritative, so
        // appended spawn slots require no re-seed and no full-array upload.
        if resident == Some(true) {
            self.resident_active = input.particles.len() as u32;
            self.resident_capacity =
                input.particles.len().max(input.resident_capacity as usize) as u32;
            self.resident_child_cursor_base = input.child_cursor;
            self.resident_children_total = 0;
            // Recycling bursts first fill the spare tail, then wrap over the oldest seed slots.
            self.resident_ring_cursor = self.resident_active % self.resident_capacity.max(1);
        }
        // Sub-emitter child pool: it lives inside the reserved resident capacity. The active
        // range is extended once (monotonically) to cover the pool so the dead pool slots join
        // the step + alive-compaction range without a re-seed (the layout key is unchanged).
        let resident_sub_active = resident.is_some()
            && input
                .sub_emitter
                .is_some_and(|sub| sub.child_pool_len > 0);
        if resident.is_some() {
            if let Some(sub) = input.sub_emitter.filter(|sub| sub.child_pool_len > 0) {
                let pool_end = u64::from(sub.child_pool_offset) + u64::from(sub.child_pool_len);
                if pool_end > u64::from(self.resident_capacity) {
                    return Err(RenderHardwareError::Execution(format!(
                        "step_resident: sub-emitter child pool [{}..{}) exceeds the resident capacity {}",
                        sub.child_pool_offset, pool_end, self.resident_capacity
                    )));
                }
                if u64::from(self.resident_active) < pool_end {
                    self.resident_active = pool_end as u32;
                }
            }
        }
        let (active_count, capacity_count) = match resident {
            Some(_) => (
                self.resident_active as usize,
                self.resident_capacity as usize,
            ),
            None => (input.particles.len(), input.particles.len()),
        };
        let mut u = input.to_uniforms();
        // `cascade.y` is unused outside the trail shader: 1 = write the full 48-byte TrailVertex
        // for the explicit readback/parity path; 0 = drawer-only compact 16-byte payload.
        u.cascade[1] = u32::from(readback);
        if resident.is_some() {
            // The step range is the active slot count (seed + appends + the child pool). With a
            // legacy single-generation sub-emitter the parent limit is the child-pool offset
            // (same rule as `to_uniforms`), so only slots below the pool emit events. With a
            // cascade (`max_generation > 1`) the window widens to every active slot and the
            // generation gate (`generation < max_generation`) stops the recursion. The resident
            // cursor is GPU-owned (the cumulative `spawned_children` counter); the seed's
            // `child_cursor` is its base.
            u.counts[0] = active_count as u32;
            u.counts[1] = match input.sub_emitter.filter(|sub| sub.child_pool_len > 0) {
                Some(sub) if sub.max_generation > 1 => active_count as u32,
                Some(sub) => sub.child_pool_offset.min(active_count as u32),
                None => active_count as u32,
            };
            u.pool_and_frame[2] = self.resident_child_cursor_base;
        }
        let (gpu_att, vec_data, gpu_col, scalar_data) =
            pack_attractors_and_colliders(&input.attractors, &input.colliders);

        // Storage / dispatch range: the whole reserved slot capacity (>= active count). For the
        // stateless oracle and every pre-spawn resident input capacity == particles.len().
        let p_count = capacity_count.max(1);

        let cap = u.trail_and_sub[0];
        // The trail-ring / event scratch copies are only read by the seed (upload_state) upload
        // below. A resident non-seed step uploads no state, so it must not copy the 12.8 MB
        // trail ring (100k * 8 * 16 B) or clear the event buffer every frame.
        let max_events = p_count.max(16);

        let sections = u.trail_and_sub[1];
        let ribbon_vert_count = p_count * (sections as usize) * 6;
        let ribbon_bytes = (ribbon_vert_count * std::mem::size_of::<TrailVertex>()).max(16) as u64;

        // Readback / copy size: the active slot range only.
        let p_bytes = active_count * std::mem::size_of::<AdvancedGpuParticle>();
        let tr_bytes = active_count * (cap as usize) * std::mem::size_of::<[f32; 4]>();
        let rb_bytes =
            active_count * (sections as usize) * 6 * std::mem::size_of::<TrailVertex>();
        let cnt_bytes = std::mem::size_of::<SimCounters>();

        let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        // Stateless oracle and resident seed: rewrite the CPU-owned state. Resident non-seed
        // step: only the small per-step parameter blocks below are uploaded.
        let upload_state = !matches!(resident, Some(false));
        self.pool
            .write_pod(device, queue, "pt_u", &u, wgpu::BufferUsages::UNIFORM);
        self.residency.uniform_uploads += 1;
        if upload_state {
            // Seed/stateless upload: the authored particles plus a dead-filled tail up to the
            // reserved slot capacity (a dead slot can never enter the compacted alive list).
            self.seed_particles_scratch.clear();
            self.seed_particles_scratch.extend_from_slice(&input.particles);
            self.seed_particles_scratch
                .resize(p_count, AdvancedGpuParticle::dead());
            self.pool.write_slice(
                device,
                queue,
                "pt_p",
                &self.seed_particles_scratch,
                rw_src,
            );
            let ring_len = p_count * (cap as usize);
            self.trail_ring_scratch.clear();
            self.trail_ring_scratch.resize(ring_len, [0.0_f32; 4]);
            let copy_tr = ring_len.min(input.trail_ring.len());
            self.trail_ring_scratch[..copy_tr].copy_from_slice(&input.trail_ring[..copy_tr]);
            self.residency.particle_state_uploads += 1;
            self.residency.particle_state_bytes_uploaded +=
                (p_count * std::mem::size_of::<AdvancedGpuParticle>()) as u64;
            self.pool
                .write_slice(device, queue, "pt_tr", &self.trail_ring_scratch, rw_src);
            self.residency.trail_ring_uploads += 1;
        }
        self.pool.write_slice(
            device,
            queue,
            "pt_att",
            &gpu_att,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "pt_vec",
            &vec_data,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "pt_col",
            &gpu_col,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "pt_scal",
            &scalar_data,
            wgpu::BufferUsages::STORAGE,
        );
        if upload_state {
            self.empty_events_scratch.clear();
            self.empty_events_scratch
                .resize(max_events, GpuSpawnEvent::default());
            self.pool.write_slice(
                device,
                queue,
                "pt_ev",
                &self.empty_events_scratch,
                wgpu::BufferUsages::STORAGE,
            );
            // Resident seeds start the persistent child-ring cursor at the seed's
            // `child_cursor` (stateless oracle calls still reset every counter per call).
            let seed_counters = if resident == Some(true) {
                SimCounters {
                    spawned_children: input.child_cursor,
                    ..SimCounters::default()
                }
            } else {
                SimCounters::default()
            };
            self.pool
                .write_pod(device, queue, "pt_cnt", &seed_counters, rw_src);
            self.residency.counter_resets += 1;
        }
        // The full 48-byte TrailVertex buffer is written only on readback steps (`cascade.y`);
        // frame steps write the 16-byte draw payload alone. Sizing `pt_ribbon` for every step
        // put 1,728 B per slot in one storage binding (172.8 MB at 100k), above the 128 MiB
        // `max_storage_buffer_binding_size` of many Vulkan drivers (lavapipe rejects it).
        let draw_bytes = (ribbon_bytes / 3).max(16);
        let max_binding = u64::from(device.limits().max_storage_buffer_binding_size);
        if draw_bytes > max_binding || (readback && ribbon_bytes > max_binding) {
            return Err(RenderHardwareError::Execution(format!(
                "particle ribbon buffer of {} bytes for {p_count} slot(s) exceeds this device's storage binding limit of {max_binding} bytes",
                if readback { ribbon_bytes } else { draw_bytes }
            )));
        }
        self.pool.ensure_storage(
            device,
            "pt_ribbon",
            if readback { ribbon_bytes } else { std::mem::size_of::<TrailVertex>() as u64 },
            wgpu::BufferUsages::COPY_SRC,
        );
        // Compact draw-only ribbon payload: one 16-byte vec4 per vertex (position + alpha).
        // 3x less write traffic than the 48-byte TrailVertex; readback still copies pt_ribbon.
        self.pool.ensure_storage(
            device,
            "pt_ribbon_draw",
            draw_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        // GPU-side alive compaction outputs. These are never written from the CPU: the
        // deterministic block-count -> block-scan -> stable-scatter passes fill the index lists
        // and write both indirect argument blocks on the GPU.
        let alive_bytes = (p_count * std::mem::size_of::<u32>()).max(16) as u64;
        self.pool.ensure_buffer(
            device,
            "pt_alive",
            alive_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_buffer(
            device,
            "pt_trail_alive",
            alive_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let indirect_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_SRC;
        self.pool
            .ensure_buffer(device, "pt_args", 16, indirect_usage);
        self.pool
            .ensure_buffer(device, "pt_ribbon_args", 16, indirect_usage);
        let block_count_bytes =
            (p_count.div_ceil(64) * 2 * std::mem::size_of::<u32>()).max(16) as u64;
        self.pool.ensure_buffer(
            device,
            "pt_block_counts",
            block_count_bytes,
            wgpu::BufferUsages::STORAGE,
        );

        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "pt_bg",
            &self.bgl,
            &[
                "pt_u", "pt_p", "pt_tr", "pt_att", "pt_vec", "pt_col", "pt_scal", "pt_ev", "pt_cnt",
            ],
        );
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "pt_trail_bg",
            &self.trail_bgl,
            &["pt_u", "pt_p", "pt_tr", "pt_ribbon", "pt_ribbon_draw"],
        );
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "pt_compact_bg",
            &self.compact_bgl,
            &[
                "pt_u",
                "pt_p",
                "pt_alive",
                "pt_trail_alive",
                "pt_args",
                "pt_ribbon_args",
                "pt_block_counts",
            ],
        );
        if resident_sub_active {
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "pt_sub_bg",
                &self.sub_det_bgl,
                &["pt_u", "pt_p", "pt_block_counts", "pt_cnt", "pt_ev"],
            );
        }

        let wg_p = (p_count as u32).div_ceil(64);
        let mut enc = ComputeEncoderHelper::new(device, "gpu_particles_adv_enc");
        // Two timestamp modes, same 12 query slots (begin/end per compute pass):
        // - TIMESTAMP_QUERY_INSIDE_ENCODERS: encoder.write_timestamp around each pass.
        // - TIMESTAMP_QUERY only (e.g. Apple Metal): ComputePassTimestampWrites on each pass.
        //   This is the same fallback UnifiedEncoderTimestamps uses.
        let enc_ts = timing_active
            && device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let pass_ts = timing_active && !enc_ts;
        let queries: Option<&wgpu::QuerySet> =
            if timing_active { self.timers.as_ref().map(|t| &t.queries) } else { None };
        let pass_window =
            |begin: u32, end: u32| -> Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)> {
            if pass_ts {
                queries.map(|q| (q, Some(begin), Some(end)))
            } else {
                None
            }
        };
        // The deterministic resident sub-emitter stage is three passes; the timestamp window
        // spans the first pass's beginning and the last pass's end.
        let pass_begin = |begin: u32| -> Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)> {
            if pass_ts {
                queries.map(|q| (q, Some(begin), None))
            } else {
                None
            }
        };
        let pass_end = |end: u32| -> Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)> {
            if pass_ts {
                queries.map(|q| (q, None, Some(end)))
            } else {
                None
            }
        };

        if let Some(q) = queries {
            if enc_ts {
                enc.encoder_mut().write_timestamp(q, 0);
            }
        }
        if resident_sub_active {
            // Per-step sub-emitter counters (event queue + parent stats), GPU-side; the child
            // cursor (`spawned_children`) is persistent and deliberately not reset.
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_reset_sub_step_counters_pass",
                &self.sub_reset_pipe,
                self.pool.bind_group("pt_bg"),
                [1, 1, 1],
                None,
            );
        }
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_particles_step_pass",
            &self.step_pipe,
            self.pool.bind_group("pt_bg"),
            [wg_p, 1, 1],
            pass_window(0, 1),
        );
        if let Some(q) = queries {
            if enc_ts {
                enc.encoder_mut().write_timestamp(q, 1);
                enc.encoder_mut().write_timestamp(q, 2);
            }
        }
        if resident_sub_active {
            // Deterministic resident sub-emitter: event block counts -> exclusive block scan
            // (advances the child cursor by the capped budget) -> event snapshot -> consume.
            // The snapshot pass is what makes cascade race-free: children may overwrite parent
            // slots in the same step, so the consume pass reads only the frozen event records.
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_sub_block_counts_pass",
                &self.sub_det_count_pipe,
                self.pool.bind_group("pt_sub_bg"),
                [wg_p, 1, 1],
                pass_begin(2),
            );
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_sub_scan_blocks_pass",
                &self.sub_det_scan_pipe,
                self.pool.bind_group("pt_sub_bg"),
                [1, 1, 1],
                None,
            );
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_sub_collect_events_pass",
                &self.sub_det_collect_pipe,
                self.pool.bind_group("pt_sub_bg"),
                [wg_p, 1, 1],
                None,
            );
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_sub_consume_pass",
                &self.sub_det_consume_pipe,
                self.pool.bind_group("pt_sub_bg"),
                [wg_p, 1, 1],
                pass_end(3),
            );
        } else {
            encode_particle_pass(
                enc.encoder_mut(),
                "cs_consume_sub_emitters_pass",
                &self.sub_pipe,
                self.pool.bind_group("pt_bg"),
                [(max_events as u32).div_ceil(64), 1, 1],
                pass_window(2, 3),
            );
        }
        if let Some(q) = queries {
            if enc_ts {
                enc.encoder_mut().write_timestamp(q, 3);
            }
        }
        // Alive compaction runs after the step/sub-emitter updates and before trail geometry, so
        // newly spawned particles are visible in the same frame and the compacted trail list
        // matches the freshly built ribbon vertices. Three deterministic passes, no atomics.
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_compact_block_counts_pass",
            &self.compact_count_pipe,
            self.pool.bind_group("pt_compact_bg"),
            [wg_p, 1, 1],
            pass_window(4, 5),
        );
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_compact_scan_blocks_pass",
            &self.compact_scan_pipe,
            self.pool.bind_group("pt_compact_bg"),
            [1, 1, 1],
            pass_window(6, 7),
        );
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_compact_scatter_pass",
            &self.compact_scatter_pipe,
            self.pool.bind_group("pt_compact_bg"),
            [wg_p, 1, 1],
            pass_window(8, 9),
        );
        if let Some(q) = queries {
            if enc_ts {
                enc.encoder_mut().write_timestamp(q, 4);
                enc.encoder_mut().write_timestamp(q, 5);
                enc.encoder_mut().write_timestamp(q, 6);
                enc.encoder_mut().write_timestamp(q, 7);
                enc.encoder_mut().write_timestamp(q, 8);
                enc.encoder_mut().write_timestamp(q, 9);
            }
        }
        self.compaction.alive_compaction_steps += 1;
        self.compaction.compaction_dispatches += 3;
        self.last_particle_count = p_count;
        self.last_sections = sections;
        // Section-major trail geometry: one invocation per (particle, section) computes the
        // section once and writes its six adjacent 16-byte compact records (consecutive lanes
        // cover consecutive memory). The 2D workgroup split only guards the 65535-workgroup
        // per-dimension limit for large capacities / many sections.
        let trail_threads = (active_count as u64) * (sections as u64);
        let trail_wgs = trail_threads.div_ceil(64).max(1);
        let trail_wg_x = trail_wgs.min(65_535) as u32;
        let trail_wg_y = trail_wgs.div_ceil(u64::from(trail_wg_x)) as u32;
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_build_trail_geometry_pass",
            &self.trail_pipe,
            self.pool.bind_group("pt_trail_bg"),
            [trail_wg_x, trail_wg_y, 1],
            pass_window(10, 11),
        );
        if let Some(q) = queries {
            if enc_ts {
                enc.encoder_mut().write_timestamp(q, 10);
                enc.encoder_mut().write_timestamp(q, 11);
            }
        }

        if readback {
            self.pool
                .ensure_readback(device, "pt_rb_p", (p_bytes as u64).max(16));
            self.pool
                .ensure_readback(device, "pt_rb_tr", (tr_bytes as u64).max(16));
            self.pool
                .ensure_readback(device, "pt_rb_ribbon", (rb_bytes as u64).max(16));
            self.pool
                .ensure_readback(device, "pt_rb_cnt", cnt_bytes as u64);
            if p_bytes > 0 {
                enc.copy_buf(
                    self.pool.buffer("pt_p"),
                    self.pool.buffer("pt_rb_p"),
                    p_bytes as u64,
                );
                enc.copy_buf(
                    self.pool.buffer("pt_tr"),
                    self.pool.buffer("pt_rb_tr"),
                    tr_bytes as u64,
                );
                enc.copy_buf(
                    self.pool.buffer("pt_ribbon"),
                    self.pool.buffer("pt_rb_ribbon"),
                    rb_bytes as u64,
                );
            }
            enc.copy_buf(
                self.pool.buffer("pt_cnt"),
                self.pool.buffer("pt_rb_cnt"),
                cnt_bytes as u64,
            );
        }
        enc.submit(queue);
        self.has_dispatched = true;
        if resident.is_some() {
            self.residency.resident_steps += 1;
        }

        // Resolve the hardware timestamps of this step (harness-only path; the frame path never
        // enables `timed`). A zero tick means the backend did not record a usable timestamp.
        let timings = if timing_active {
            if let Some(t) = &self.timers {
                let mut resolve_enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("gpu_particles_adv_timing_resolve"),
                    });
                resolve_enc.resolve_query_set(&t.queries, 0..12, &t.resolve, 0);
                resolve_enc.copy_buffer_to_buffer(
                    &t.resolve,
                    0,
                    &t.staging,
                    0,
                    12 * std::mem::size_of::<u64>() as u64,
                );
                queue.submit(Some(resolve_enc.finish()));
                map_and_wait_read_buffers(device, &[&t.staging])?;
                let mut ticks: Vec<u64> = Vec::with_capacity(12);
                copy_mapped_pod_into(&t.staging, 12, &mut ticks)?;
                if ticks.iter().all(|&tick| tick != 0) {
                    let ns_per_tick = f64::from(queue.get_timestamp_period());
                    let span_ms =
                        |a: u64, b: u64| b.saturating_sub(a) as f64 * ns_per_tick / 1_000_000.0;
                    Some(ParticleGpuStepTimings {
                        particle_step_ms: span_ms(ticks[0], ticks[1]),
                        sub_emitter_ms: span_ms(ticks[2], ticks[3]),
                        alive_compaction_ms: span_ms(ticks[4], ticks[9]),
                        compaction_block_counts_ms: span_ms(ticks[4], ticks[5]),
                        compaction_scan_ms: span_ms(ticks[6], ticks[7]),
                        compaction_scatter_ms: span_ms(ticks[8], ticks[9]),
                        trail_geometry_ms: span_ms(ticks[10], ticks[11]),
                        total_ms: span_ms(ticks[0], ticks[11]),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if !readback {
            return Ok((
                AdvancedParticleSimOutput {
                    particles: Vec::new(),
                    trail_ring: Vec::new(),
                    ribbon_vertices: Vec::new(),
                    queued_spawn_events: 0,
                    spawned_children: 0,
                    parent_collisions: 0,
                    parent_deaths: 0,
                    overflow_children: 0,
                    next_child_cursor: if resident.is_some() {
                        self.resident_child_cursor_base
                            .wrapping_add(self.resident_children_total)
                    } else {
                        input.child_cursor
                    },
                    dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    used_hardware_gpu: true,
                },
                timings,
            ));
        }

        let (rb_p, rb_tr, rb_rib, rb_cnt) = (
            self.pool.buffer("pt_rb_p"),
            self.pool.buffer("pt_rb_tr"),
            self.pool.buffer("pt_rb_ribbon"),
            self.pool.buffer("pt_rb_cnt"),
        );
        if p_bytes > 0 {
            map_and_wait_read_buffers(device, &[rb_p, rb_tr, rb_rib, rb_cnt])?;
        } else {
            map_and_wait_read_buffers(device, &[rb_cnt])?;
        }

        let mut particles = Vec::new();
        let mut trail_ring = Vec::new();
        let mut ribbon_vertices = Vec::new();
        if p_bytes > 0 {
            copy_mapped_pod_into(rb_p, active_count, &mut particles)?;
            copy_mapped_pod_into(
                rb_tr,
                active_count * (cap as usize),
                &mut trail_ring,
            )?;
            copy_mapped_pod_into(
                rb_rib,
                active_count * (sections as usize) * 6,
                &mut ribbon_vertices,
            )?;
        }
        let mut cnt_vec: Vec<SimCounters> = Vec::with_capacity(1);
        copy_mapped_pod_into(rb_cnt, 1, &mut cnt_vec)?;
        let counters = cnt_vec[0];
        // Resident sub-emitter counters: `spawned_children` is the persistent child-ring
        // cursor/total, advanced by the capped per-step budget. The per-step child count is the
        // attempted event total minus the dropped overflow count (0 for the stateless oracle,
        // which reports its per-call spawned_children directly).
        let step_children = if resident.is_some() {
            let attempted = u64::from(counters.queued_events)
                * u64::from(u.trail_and_sub[3]);
            attempted
                .saturating_sub(u64::from(counters.overflow_children))
                .min(u64::from(u32::MAX)) as u32
        } else {
            counters.spawned_children
        };
        let next_child_cursor = if resident.is_some() {
            self.resident_children_total =
                counters.spawned_children.wrapping_sub(self.resident_child_cursor_base);
            counters.spawned_children
        } else {
            input.child_cursor.wrapping_add(counters.spawned_children)
        };

        Ok((
            AdvancedParticleSimOutput {
                particles,
                trail_ring,
                ribbon_vertices,
                queued_spawn_events: counters.queued_events,
                spawned_children: step_children,
                parent_collisions: counters.parent_collisions,
                parent_deaths: counters.parent_deaths,
                overflow_children: counters.overflow_children,
                next_child_cursor,
                dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
                used_hardware_gpu: true,
            },
            timings,
        ))
    }

    /// Append host-authored particle records to the resident slot tail **incrementally**.
    ///
    /// This is the direct half of the spawn channel: it writes only the new 64-byte particle
    /// records at `slot_offset..slot_offset+count` (`queue.write_buffer` at a byte offset, never
    /// a whole-array upload) plus the initial trail-ring rows for exactly those slots. The alive
    /// list and both indirect argument blocks are refreshed by the next [`Self::step_resident`]
    /// (compaction runs after the step in stable slot order, so the new slots appear in the
    /// same frame). Capacity must have been reserved at the seed via
    /// [`AdvancedParticleSimInput::resident_capacity`].
    pub fn append_resident_particles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &[AdvancedGpuParticle],
    ) -> Result<ParticleSpawnReceipt, RenderHardwareError> {
        let _ = device; // partial `queue.write_buffer` uploads need no new device resources
        let Some(layout) = self.resident_layout else {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "append_resident_particles: no resident state has been seeded; call step_resident first".into(),
            ));
        };
        if !self.has_dispatched {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "append_resident_particles: no particle dispatch has been recorded yet".into(),
            ));
        }
        let count = particles.len();
        let offset = self.resident_active;
        if count == 0 || offset as u64 + count as u64 > self.resident_capacity as u64 {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(format!(
                "append_resident_particles: requested {count} slot(s) at offset {offset}, but only {} of {} reserved slot(s) remain",
                self.resident_remaining_capacity(),
                self.resident_capacity
            )));
        }
        if particles.iter().any(|p| {
            p.pos_age
                .iter()
                .chain(p.vel_life.iter())
                .chain(p.color_size.iter())
                .any(|v| !v.is_finite())
        }) {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "append_resident_particles: non-finite particle record".into(),
            ));
        }
        let cap = layout.1;
        let particle_bytes = count * std::mem::size_of::<AdvancedGpuParticle>();
        queue.write_buffer(
            self.pool.buffer("pt_p"),
            offset as u64 * std::mem::size_of::<AdvancedGpuParticle>() as u64,
            bytemuck::cast_slice(particles),
        );
        // Initial trail-ring rows for the new slots only (matches AdvancedParticleSimInput::new).
        let mut trail = Vec::with_capacity(count * cap as usize);
        for p in particles {
            for _ in 0..cap {
                trail.push([p.pos_age[0], p.pos_age[1], p.pos_age[2], 0.0_f32]);
            }
        }
        let trail_bytes = trail.len() * std::mem::size_of::<[f32; 4]>();
        queue.write_buffer(
            self.pool.buffer("pt_tr"),
            offset as u64 * cap as u64 * std::mem::size_of::<[f32; 4]>() as u64,
            bytemuck::cast_slice(&trail),
        );
        self.resident_active = offset + count as u32;
        self.spawn.spawn_requests += 1;
        self.spawn.spawn_slots_appended += count as u64;
        self.spawn.append_state_uploads += 1;
        self.spawn.append_state_bytes_uploaded += particle_bytes as u64;
        self.spawn.append_trail_uploads += 1;
        self.spawn.append_trail_bytes_uploaded += trail_bytes as u64;
        Ok(ParticleSpawnReceipt {
            slot_offset: offset,
            slot_count: count as u32,
            active_count: self.resident_active,
            capacity: self.resident_capacity,
            particle_state_bytes_uploaded: particle_bytes as u64,
            trail_ring_bytes_uploaded: trail_bytes as u64,
            burst_descriptor_bytes_uploaded: 0,
            gpu_burst: false,
        })
    }

    /// Expand a deterministic burst descriptor into the resident tail on the GPU.
    ///
    /// Uploads only one 80-byte `ParticleBurstUniforms` block (`pt_burst_u`) and dispatches
    /// `cs_expand_particle_burst`, which writes the `count` new particle records and their
    /// trail-ring rows directly on the device (no `pt_p` upload at all). Slots
    /// `[active..active+count)` are filled from `burst.seed`; the next [`Self::step_resident`]
    /// steps them and refreshes the alive list / indirect args.
    pub fn burst_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        burst: &ParticleBurst,
    ) -> Result<ParticleSpawnReceipt, RenderHardwareError> {
        let Some(layout) = self.resident_layout else {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "burst_resident: no resident state has been seeded; call step_resident first".into(),
            ));
        };
        if !self.has_dispatched {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "burst_resident: no particle dispatch has been recorded yet".into(),
            ));
        }
        let count = burst.count;
        let ring_len = if burst.recycle { self.resident_capacity } else { 0 };
        let offset = if burst.recycle {
            self.resident_ring_cursor % self.resident_capacity.max(1)
        } else {
            self.resident_active
        };
        if burst.recycle && (count == 0 || count > self.resident_capacity) {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(format!(
                "burst_resident: recycling burst of {count} slot(s) needs 1..={} (the reserved capacity)",
                self.resident_capacity
            )));
        }
        if !burst.recycle && (count == 0 || offset as u64 + count as u64 > self.resident_capacity as u64) {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(format!(
                "burst_resident: requested {count} slot(s) at offset {offset}, but only {} of {} reserved slot(s) remain",
                self.resident_remaining_capacity(),
                self.resident_capacity
            )));
        }
        let finite = [
            burst.origin.x,
            burst.origin.y,
            burst.origin.z,
            burst.velocity.x,
            burst.velocity.y,
            burst.velocity.z,
            burst.color[0],
            burst.color[1],
            burst.color[2],
            burst.radius,
            burst.lifetime,
            burst.position_spread,
            burst.speed_spread,
            burst.lifetime_jitter,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite || burst.lifetime <= 0.0 {
            self.spawn.spawn_rejections += 1;
            return Err(RenderHardwareError::Execution(
                "burst_resident: non-finite burst parameter or non-positive lifetime".into(),
            ));
        }
        let cap = layout.1;
        let descriptor = ParticleBurstUniforms {
            origin_lifetime: [
                burst.origin.x,
                burst.origin.y,
                burst.origin.z,
                burst.lifetime,
            ],
            velocity_spread: [
                burst.velocity.x,
                burst.velocity.y,
                burst.velocity.z,
                burst.speed_spread,
            ],
            color_radius: [burst.color[0], burst.color[1], burst.color[2], burst.radius],
            params: [offset, count, burst.seed, u32::from(burst.emit_trail)],
            // `w` = ring length for recycling bursts (0 = append). f32 holds slot counts exactly
            // up to 2^24, far above any resident capacity.
            params2: [burst.position_spread, burst.lifetime_jitter, cap as f32, ring_len as f32],
        };
        self.pool.write_pod(
            device,
            queue,
            "pt_burst_u",
            &descriptor,
            wgpu::BufferUsages::UNIFORM,
        );
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "pt_burst_bg",
            &self.burst_bgl,
            &["pt_burst_u", "pt_p", "pt_tr"],
        );
        let mut enc = ComputeEncoderHelper::new(device, "gpu_particles_burst_enc");
        encode_particle_pass(
            enc.encoder_mut(),
            "cs_expand_particle_burst_pass",
            &self.burst_pipe,
            self.pool.bind_group("pt_burst_bg"),
            [count.div_ceil(64), 1, 1],
            None,
        );
        enc.submit(queue);
        if burst.recycle {
            let end = offset as u64 + count as u64;
            if end >= self.resident_capacity as u64 {
                // Wrapped (or reached the end): every reserved slot is now in the active range.
                self.resident_active = self.resident_capacity;
            } else {
                self.resident_active = self.resident_active.max(end as u32);
            }
            self.resident_ring_cursor = (end % self.resident_capacity as u64) as u32;
        } else {
            self.resident_active = offset + count;
        }
        let descriptor_bytes = std::mem::size_of::<ParticleBurstUniforms>() as u64;
        self.spawn.spawn_requests += 1;
        self.spawn.spawn_slots_appended += count as u64;
        self.spawn.burst_descriptor_uploads += 1;
        self.spawn.burst_descriptor_bytes_uploaded += descriptor_bytes;
        self.spawn.burst_dispatches += 1;
        Ok(ParticleSpawnReceipt {
            slot_offset: offset,
            slot_count: count,
            active_count: self.resident_active,
            capacity: self.resident_capacity,
            particle_state_bytes_uploaded: 0,
            trail_ring_bytes_uploaded: 0,
            burst_descriptor_bytes_uploaded: descriptor_bytes,
            gpu_burst: true,
        })
    }

    /// Verification-only readback of the GPU compaction output: the two indirect-argument blocks
    /// plus the compacted alive / trail-emitter index lists.
    ///
    /// This maps a staging buffer (harness-only); the unified frame path never calls it. The
    /// values are the exact bytes the vertex shaders consume (`alive_indices[vid / 6]` etc.).
    pub fn read_compaction_state(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<ParticleCompactionReadback, RenderHardwareError> {
        if !self.has_dispatched {
            return Err(RenderHardwareError::Execution(
                "read_compaction_state: no particle dispatch has been recorded yet".into(),
            ));
        }
        let p_count = self.last_particle_count.max(1);
        let alive_bytes = (p_count * std::mem::size_of::<u32>()) as u64;
        self.pool.ensure_readback(device, "pt_rb_args", 16);
        self.pool.ensure_readback(device, "pt_rb_ribbon_args", 16);
        self.pool
            .ensure_readback(device, "pt_rb_alive", alive_bytes);
        self.pool
            .ensure_readback(device, "pt_rb_trail_alive", alive_bytes);
        {
            let mut enc = ComputeEncoderHelper::new(device, "gpu_particles_compact_readback");
            enc.copy_buf(
                self.pool.buffer("pt_args"),
                self.pool.buffer("pt_rb_args"),
                16,
            );
            enc.copy_buf(
                self.pool.buffer("pt_ribbon_args"),
                self.pool.buffer("pt_rb_ribbon_args"),
                16,
            );
            enc.copy_buf(
                self.pool.buffer("pt_alive"),
                self.pool.buffer("pt_rb_alive"),
                alive_bytes,
            );
            enc.copy_buf(
                self.pool.buffer("pt_trail_alive"),
                self.pool.buffer("pt_rb_trail_alive"),
                alive_bytes,
            );
            enc.submit(queue);
        }
        map_and_wait_read_buffers(
            device,
            &[
                self.pool.buffer("pt_rb_args"),
                self.pool.buffer("pt_rb_ribbon_args"),
                self.pool.buffer("pt_rb_alive"),
                self.pool.buffer("pt_rb_trail_alive"),
            ],
        )?;

        let mut billboard: Vec<u32> = Vec::with_capacity(4);
        copy_mapped_pod_into(self.pool.buffer("pt_rb_args"), 4, &mut billboard)?;
        let mut ribbon: Vec<u32> = Vec::with_capacity(4);
        copy_mapped_pod_into(self.pool.buffer("pt_rb_ribbon_args"), 4, &mut ribbon)?;
        let mut alive_all: Vec<u32> = Vec::with_capacity(p_count);
        copy_mapped_pod_into(self.pool.buffer("pt_rb_alive"), p_count, &mut alive_all)?;
        let mut trail_all: Vec<u32> = Vec::with_capacity(p_count);
        copy_mapped_pod_into(
            self.pool.buffer("pt_rb_trail_alive"),
            p_count,
            &mut trail_all,
        )?;

        let sections = self.last_sections.max(1);
        let alive_slots = (billboard[0] / 6).min(p_count as u32) as usize;
        let trail_stride = sections.saturating_mul(6).max(1);
        let trail_slots = (ribbon[0] / trail_stride).min(p_count as u32) as usize;
        alive_all.truncate(alive_slots);
        trail_all.truncate(trail_slots);
        self.compaction.compaction_readbacks += 1;
        Ok(ParticleCompactionReadback {
            billboard_args: [billboard[0], billboard[1], billboard[2], billboard[3]],
            ribbon_args: [ribbon[0], ribbon[1], ribbon[2], ribbon[3]],
            alive_indices: alive_all,
            trail_indices: trail_all,
            particle_slots: p_count as u32,
            sections,
        })
    }

    /// Verification-only readback of the GPU sub-emitter counters (`pt_cnt`): a 24-byte copy,
    /// no particle/trail/ribbon state. Harness-only; the frame path never calls it.
    pub fn read_subemitter_counters(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<ParticleSubEmitterCounters, RenderHardwareError> {
        if !self.has_dispatched {
            return Err(RenderHardwareError::Execution(
                "read_subemitter_counters: no particle dispatch has been recorded yet".into(),
            ));
        }
        let cnt_bytes = std::mem::size_of::<SimCounters>() as u64;
        self.pool.ensure_readback(device, "pt_rb_cnt", cnt_bytes);
        {
            let mut enc =
                ComputeEncoderHelper::new(device, "gpu_particles_sub_counter_readback");
            enc.copy_buf(
                self.pool.buffer("pt_cnt"),
                self.pool.buffer("pt_rb_cnt"),
                cnt_bytes,
            );
            enc.submit(queue);
        }
        map_and_wait_read_buffers(device, &[self.pool.buffer("pt_rb_cnt")])?;
        let mut counters: Vec<SimCounters> = Vec::with_capacity(1);
        copy_mapped_pod_into(self.pool.buffer("pt_rb_cnt"), 1, &mut counters)?;
        let c = counters[0];
        Ok(ParticleSubEmitterCounters {
            queued_events: c.queued_events,
            spawned_children: c.spawned_children,
            parent_collisions: c.parent_collisions,
            parent_deaths: c.parent_deaths,
            overflow_children: c.overflow_children,
            attempted_children: c.attempted_children,
        })
    }
}

/// Step the advanced GPU particle compute pipeline (`GPU_PARTICLES_ADVANCED_WGSL`) on a live `wgpu::Device`
/// with explicit readback telemetry (for parity tests and diagnostics).
///
/// Falls back cleanly to [`step_advanced_particles_cpu`] if no hardware device is available.
pub fn step_advanced_particles_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    input: &AdvancedParticleSimInput,
) -> Result<AdvancedParticleSimOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(step_advanced_particles_cpu(input));
    };
    AdvancedParticlesGpuRunner::new(device, None).run_with_readback(device, queue, input)
}

/// WGSL deterministic alive compaction + GPU-side indirect draw argument generation.
///
/// Three compute dispatches per step, **no CPU upload and no atomic append order**:
/// 1. `cs_compact_block_counts` counts alive slots and alive trail emitters per 64-particle
///    block (`block_counts[2*i .. 2*i+2]`).
/// 2. `cs_compact_scan_blocks` is one workgroup that exclusive-scans those block counts (Hillis-
///    Steele over 64 lanes, chunked over all blocks), writes the exclusive per-block prefixes
///    back in place, and writes both `DrawArgs` blocks from the totals on the GPU.
/// 3. `cs_compact_scatter` ranks each lane inside its block and scatters slot indices into
///    `alive_indices` / `trail_indices` in ascending particle-slot order.
///
/// The unified renderer consumes the two `DrawArgs` blocks with `draw_indirect` (`vertex_count`
/// = alive count * 6 for billboards / trail count * sections * 6 for ribbons), so the alive set
/// and the vertex count are never computed on the CPU and dead particles are never submitted.
/// Stable slot order also makes the additive-blended particle image bit-reproducible.
pub const GPU_PARTICLES_COMPACT_WGSL: &str = r#"
struct ParticleSimUniforms {
    gravity_and_dt: vec4<f32>,
    camera_and_damping: vec4<f32>,
    counts: vec4<u32>,
    trail_and_sub: vec4<u32>,
    pool_and_frame: vec4<u32>,
    sub_params: vec4<f32>,
    sub_color_and_ribbon: vec4<f32>,
    cascade: vec4<u32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

// Same 16-byte layout as the non-indexed `draw_indirect` argument block
// [vertex_count, instance_count, first_vertex, first_instance].
struct DrawArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: ParticleSimUniforms;
@group(0) @binding(1) var<storage, read> particles: array<AdvancedGpuParticle>;
@group(0) @binding(2) var<storage, read_write> alive_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> trail_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> billboard_args: DrawArgs;
@group(0) @binding(5) var<storage, read_write> ribbon_args: DrawArgs;
// 2 u32 per 64-particle block: [alive_count, trail_emitter_count]; then exclusive prefixes.
@group(0) @binding(6) var<storage, read_write> block_counts: array<u32>;

const FLAG_ALIVE: u32 = 1u;
const FLAG_EMIT_TRAIL: u32 = 8u;

var<workgroup> s_alive_flags: array<u32, 64>;
var<workgroup> s_trail_flags: array<u32, 64>;
var<workgroup> s_scan_alive: array<u32, 64>;
var<workgroup> s_scan_trail: array<u32, 64>;

fn particle_flags(pi: u32) -> vec2<u32> {
    var flags = vec2<u32>(0u, 0u);
    if (pi >= u.counts.x) {
        return flags;
    }
    let p = particles[pi];
    let alive = (p.state_meta.x & FLAG_ALIVE) != 0u
        && p.vel_life.w > 0.0
        && p.pos_age.w < p.vel_life.w;
    if (alive) {
        flags.x = 1u;
        if ((p.state_meta.x & FLAG_EMIT_TRAIL) != 0u) {
            flags.y = 1u;
        }
    }
    return flags;
}

// Pass 1: per-64-particle-block alive / trail-emitter counts (order-independent).
@compute @workgroup_size(64, 1, 1)
fn cs_compact_block_counts(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let block = wid.x;
    let f = particle_flags(block * 64u + lane);
    s_alive_flags[lane] = f.x;
    s_trail_flags[lane] = f.y;
    workgroupBarrier();
    if (lane == 0u) {
        var ca = 0u;
        var ct = 0u;
        for (var k = 0u; k < 64u; k = k + 1u) {
            ca = ca + s_alive_flags[k];
            ct = ct + s_trail_flags[k];
        }
        block_counts[block * 2u] = ca;
        block_counts[block * 2u + 1u] = ct;
    }
}

// Pass 2: a single workgroup turns the per-block counts into exclusive block prefixes and
// writes the indirect draw argument blocks from the totals. Deterministic (no atomics).
@compute @workgroup_size(64, 1, 1)
fn cs_compact_scan_blocks(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let blocks = (u.counts.x + 63u) / 64u;
    var running_alive = 0u;
    var running_trail = 0u;
    for (var base = 0u; base < blocks; base = base + 64u) {
        let bi = base + lane;
        var a = 0u;
        var t = 0u;
        if (bi < blocks) {
            a = block_counts[bi * 2u];
            t = block_counts[bi * 2u + 1u];
        }
        s_scan_alive[lane] = a;
        s_scan_trail[lane] = t;
        workgroupBarrier();
        // Inclusive Hillis-Steele scan over the 64 lanes of this chunk.
        for (var off = 1u; off < 64u; off = off * 2u) {
            var pa = s_scan_alive[lane];
            var pt = s_scan_trail[lane];
            if (lane >= off) {
                pa = pa + s_scan_alive[lane - off];
                pt = pt + s_scan_trail[lane - off];
            }
            workgroupBarrier();
            s_scan_alive[lane] = pa;
            s_scan_trail[lane] = pt;
            workgroupBarrier();
        }
        let incl_a = s_scan_alive[lane];
        let incl_t = s_scan_trail[lane];
        if (bi < blocks) {
            // Replace the per-block count with its exclusive prefix (stable slot order).
            block_counts[bi * 2u] = running_alive + incl_a - a;
            block_counts[bi * 2u + 1u] = running_trail + incl_t - t;
        }
        running_alive = running_alive + s_scan_alive[63u];
        running_trail = running_trail + s_scan_trail[63u];
        workgroupBarrier();
    }
    if (lane == 0u) {
        billboard_args.vertex_count = running_alive * 6u;
        billboard_args.instance_count = 1u;
        billboard_args.first_vertex = 0u;
        billboard_args.first_instance = 0u;
        let stride = max(u.trail_and_sub.y, 1u) * 6u;
        ribbon_args.vertex_count = running_trail * stride;
        ribbon_args.instance_count = 1u;
        ribbon_args.first_vertex = 0u;
        ribbon_args.first_instance = 0u;
    }
}

// Pass 3: stable scatter. Each block reads its exclusive prefix; each lane counts the alive
// flags of lower lanes, so the final index list is ascending particle-slot order.
@compute @workgroup_size(64, 1, 1)
fn cs_compact_scatter(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let block = wid.x;
    let pi = block * 64u + lane;
    let f = particle_flags(pi);
    s_alive_flags[lane] = f.x;
    s_trail_flags[lane] = f.y;
    workgroupBarrier();
    var rank_alive = 0u;
    var rank_trail = 0u;
    for (var k = 0u; k < lane; k = k + 1u) {
        rank_alive = rank_alive + s_alive_flags[k];
        rank_trail = rank_trail + s_trail_flags[k];
    }
    if (f.x == 1u) {
        let slot = block_counts[block * 2u] + rank_alive;
        alive_indices[slot] = pi;
    }
    if (f.y == 1u) {
        let slot = block_counts[block * 2u + 1u] + rank_trail;
        trail_indices[slot] = pi;
    }
}
"#;

/// WGSL compute kernel for [`AdvancedParticlesGpuRunner::burst_resident`]: expand one 80-byte
/// burst descriptor into `count` consecutive resident particle slots (and their initial
/// trail-ring rows) on the GPU. Deterministic: slot `k` is derived from `seed + k * 977` with
/// the same integer hash the sub-emitter oracle uses.
pub const GPU_PARTICLES_BURST_WGSL: &str = r#"
struct ParticleBurstUniforms {
    origin_lifetime: vec4<f32>,
    velocity_spread: vec4<f32>,
    color_radius: vec4<f32>,
    params: vec4<u32>,
    params2: vec4<f32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> b: ParticleBurstUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<AdvancedGpuParticle>;
@group(0) @binding(2) var<storage, read_write> trail_ring: array<vec4<f32>>;

const FLAG_ALIVE: u32 = 1u;
const FLAG_EMIT_TRAIL: u32 = 8u;

fn burst_hash(seed_in: u32) -> f32 {
    var seed = seed_in * 747796405u + 2891336453u;
    seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    seed = seed ^ (seed >> 22u);
    return f32(seed >> 8u) / 16777216.0;
}

fn burst_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-10 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

@compute @workgroup_size(64, 1, 1)
fn cs_expand_particle_burst(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= b.params.y {
        return;
    }
    let ring = u32(b.params2.w);
    let slot = select(b.params.x + k, (b.params.x + k) % max(ring, 1u), ring > 0u);
    if slot >= arrayLength(&particles) {
        return;
    }
    let s = b.params.z + k * 977u;
    let rx = burst_hash(s) * 2.0 - 1.0;
    let ry = abs(burst_hash(s + 17u));
    let rz = burst_hash(s + 53u) * 2.0 - 1.0;
    let dir = burst_normalize(vec3<f32>(rx, ry, rz), vec3<f32>(0.0, 1.0, 0.0));
    let radial = burst_hash(s + 211u) * 2.0 - 1.0;
    let jitter = burst_hash(s + 131u) * 2.0 - 1.0;
    let pos = b.origin_lifetime.xyz + dir * (b.params2.x * radial);
    let vel = b.velocity_spread.xyz + dir * b.velocity_spread.w;
    let lifetime = max(b.origin_lifetime.w * (1.0 + b.params2.y * jitter), 1e-3);
    let flags = FLAG_ALIVE | select(0u, FLAG_EMIT_TRAIL, b.params.w != 0u);
    particles[slot] = AdvancedGpuParticle(
        vec4<f32>(pos, 0.0),
        vec4<f32>(vel, lifetime),
        vec4<f32>(b.color_radius.xyz, b.color_radius.w),
        vec4<u32>(flags, s, 0u, 0u),
    );
    let cap = max(u32(b.params2.z), 2u);
    for (var c = 0u; c < cap; c = c + 1u) {
        trail_ring[slot * cap + c] = vec4<f32>(pos, 0.0);
    }
}
"#;

/// 2-pass WGSL compute shader for attractors, SDF/heightfield colliders,
/// and atomic sub-emitter spawn rings (`<= 8` storage buffers per stage).
pub const GPU_PARTICLES_ADVANCED_WGSL: &str = r#"
struct ParticleSimUniforms {
    gravity_and_dt: vec4<f32>,
    camera_and_damping: vec4<f32>,
    counts: vec4<u32>,
    trail_and_sub: vec4<u32>,
    pool_and_frame: vec4<u32>,
    sub_params: vec4<f32>,
    sub_color_and_ribbon: vec4<f32>,
    cascade: vec4<u32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

struct GpuAttractor {
    world_to_local: mat4x4<f32>,
    local_to_world: mat4x4<f32>,
    extents_and_kind: vec4<f32>,
    params: vec4<f32>,
    grid_meta: vec4<u32>,
};

struct GpuCollider {
    world_to_local: mat4x4<f32>,
    local_to_world: mat4x4<f32>,
    extents_and_kind: vec4<f32>,
    params: vec4<f32>,
    grid_meta: vec4<u32>,
};

struct GpuSpawnEvent {
    pos_and_seed: vec4<f32>,
    vel_and_count: vec4<f32>,
    event_meta: vec4<u32>,
};

struct SimCounters {
    queued_events: atomic<u32>,
    spawned_children: atomic<u32>,
    parent_collisions: atomic<u32>,
    parent_deaths: atomic<u32>,
    overflow_children: atomic<u32>,
    attempted_children: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: ParticleSimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<AdvancedGpuParticle>;
@group(0) @binding(2) var<storage, read_write> trail_ring: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> attractors: array<GpuAttractor>;
@group(0) @binding(4) var<storage, read> vector_fields: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> colliders: array<GpuCollider>;
@group(0) @binding(6) var<storage, read> scalar_fields: array<f32>;
@group(0) @binding(7) var<storage, read_write> spawn_events: array<GpuSpawnEvent>;
@group(0) @binding(8) var<storage, read_write> counters: SimCounters;

const FLAG_ALIVE: u32 = 1u;
const FLAG_COLLIDED: u32 = 2u;
const FLAG_DIED: u32 = 4u;
const FLAG_EMIT_TRAIL: u32 = 8u;

fn hash_u32_unit(seed_in: u32) -> f32 {
    var seed = seed_in * 747796405u + 2891336453u;
    seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    seed = seed ^ (seed >> 22u);
    return f32(seed >> 8u) / 16777216.0;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-10 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn sample_vector_field(att: GpuAttractor, local_p: vec3<f32>, he: vec3<f32>) -> vec3<f32> {
    let nx = max(att.grid_meta.x, 2u);
    let ny = max(att.grid_meta.y, 2u);
    let nz = max(att.grid_meta.z, 2u);
    let off = att.grid_meta.w;
    let uvw = clamp(local_p / (he * 2.0) + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let fx = uvw.x * f32(nx - 1u);
    let fy = uvw.y * f32(ny - 1u);
    let fz = uvw.z * f32(nz - 1u);
    let x0 = min(u32(floor(fx)), nx - 1u);
    let y0 = min(u32(floor(fy)), ny - 1u);
    let z0 = min(u32(floor(fz)), nz - 1u);
    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = f32(z0);
    let tz_f = fz - tz;

    let c000 = vector_fields[off + (z0 * ny + y0) * nx + x0].xyz;
    let c100 = vector_fields[off + (z0 * ny + y0) * nx + x1].xyz;
    let c010 = vector_fields[off + (z0 * ny + y1) * nx + x0].xyz;
    let c110 = vector_fields[off + (z0 * ny + y1) * nx + x1].xyz;
    let c001 = vector_fields[off + (z1 * ny + y0) * nx + x0].xyz;
    let c101 = vector_fields[off + (z1 * ny + y0) * nx + x1].xyz;
    let c011 = vector_fields[off + (z1 * ny + y1) * nx + x0].xyz;
    let c111 = vector_fields[off + (z1 * ny + y1) * nx + x1].xyz;

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz_f);
}

fn eval_attractor(att: GpuAttractor, world_pos: vec3<f32>) -> vec3<f32> {
    let local_p = (att.world_to_local * vec4<f32>(world_pos, 1.0)).xyz;
    let he = att.extents_and_kind.xyz;
    let kind = u32(att.extents_and_kind.w);
    let strength = att.params.x;
    let attenuation = att.params.y;
    let directionality = att.params.z;

    var local_dir = vec3<f32>(0.0);
    var falloff = 0.0;
    if kind == 0u {
        let q = abs(local_p) / he;
        let d = max(q.x, max(q.y, q.z));
        if d > 1.0 { return vec3<f32>(0.0); }
        falloff = pow(clamp(1.0 - d, 0.0, 1.0), attenuation);
        let radial = safe_normalize(-local_p, vec3<f32>(0.0));
        local_dir = safe_normalize(mix(radial, vec3<f32>(0.0, 0.0, -1.0), directionality), vec3<f32>(0.0));
    } else if kind == 1u {
        let d = length(local_p) / max(he.x, 1e-3);
        if d > 1.0 { return vec3<f32>(0.0); }
        falloff = pow(clamp(1.0 - d, 0.0, 1.0), attenuation);
        let radial = safe_normalize(-local_p, vec3<f32>(0.0));
        local_dir = safe_normalize(mix(radial, vec3<f32>(0.0, 0.0, -1.0), directionality), vec3<f32>(0.0));
    } else {
        let q = abs(local_p) / he;
        let d = max(q.x, max(q.y, q.z));
        if d > 1.0 { return vec3<f32>(0.0); }
        falloff = pow(clamp(1.0 - d, 0.0, 1.0), attenuation);
        local_dir = sample_vector_field(att, local_p, he);
    }
    let world_dir = (att.local_to_world * vec4<f32>(local_dir, 0.0)).xyz;
    return world_dir * (strength * falloff);
}

fn sample_heightfield(col: GpuCollider, x: f32, z: f32) -> f32 {
    let w = max(col.grid_meta.x, 2u);
    let d = max(col.grid_meta.z, 2u);
    let off = col.grid_meta.w;
    let hx = col.extents_and_kind.x;
    let hz = col.extents_and_kind.z;
    let u_x = clamp(x / (2.0 * hx) + 0.5, 0.0, 1.0);
    let v_z = clamp(z / (2.0 * hz) + 0.5, 0.0, 1.0);
    let fx = u_x * f32(w - 1u);
    let fz = v_z * f32(d - 1u);
    let x0 = min(u32(floor(fx)), w - 1u);
    let z0 = min(u32(floor(fz)), d - 1u);
    let x1 = min(x0 + 1u, w - 1u);
    let z1 = min(z0 + 1u, d - 1u);
    let tx = fx - f32(x0);
    let tz = fz - f32(z0);

    let h00 = scalar_fields[off + z0 * w + x0];
    let h10 = scalar_fields[off + z0 * w + x1];
    let h01 = scalar_fields[off + z1 * w + x0];
    let h11 = scalar_fields[off + z1 * w + x1];
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

fn sample_sdf(col: GpuCollider, local_p: vec3<f32>) -> f32 {
    let nx = max(col.grid_meta.x, 2u);
    let ny = max(col.grid_meta.y, 2u);
    let nz = max(col.grid_meta.z, 2u);
    let off = col.grid_meta.w;
    let he = col.extents_and_kind.xyz;
    let uvw = clamp(local_p / (he * 2.0) + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let fx = uvw.x * f32(nx - 1u);
    let fy = uvw.y * f32(ny - 1u);
    let fz = uvw.z * f32(nz - 1u);
    let x0 = min(u32(floor(fx)), nx - 1u);
    let y0 = min(u32(floor(fy)), ny - 1u);
    let z0 = min(u32(floor(fz)), nz - 1u);
    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let c000 = scalar_fields[off + (z0 * ny + y0) * nx + x0];
    let c100 = scalar_fields[off + (z0 * ny + y0) * nx + x1];
    let c010 = scalar_fields[off + (z0 * ny + y1) * nx + x0];
    let c110 = scalar_fields[off + (z0 * ny + y1) * nx + x1];
    let c001 = scalar_fields[off + (z1 * ny + y0) * nx + x0];
    let c101 = scalar_fields[off + (z1 * ny + y0) * nx + x1];
    let c011 = scalar_fields[off + (z1 * ny + y1) * nx + x0];
    let c111 = scalar_fields[off + (z1 * ny + y1) * nx + x1];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

@compute @workgroup_size(64, 1, 1)
fn cs_particles_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pi = gid.x;
    if pi >= u.counts.x {
        return;
    }

    var p = particles[pi];
    p.state_meta.x = p.state_meta.x & (~(FLAG_COLLIDED | FLAG_DIED));
    if (p.state_meta.x & FLAG_ALIVE) == 0u || p.vel_life.w <= 0.0 || p.pos_age.w >= p.vel_life.w {
        particles[pi] = p;
        return;
    }

    let dt = u.gravity_and_dt.w;
    var pos = p.pos_age.xyz;
    var vel = p.vel_life.xyz;
    let age = p.pos_age.w + dt;
    let life = p.vel_life.w;
    let p_radius = max(p.color_size.w, 1e-3);

    var accel = u.gravity_and_dt.xyz;
    let att_count = u.counts.z;
    for (var ai = 0u; ai < att_count; ai = ai + 1u) {
        accel += eval_attractor(attractors[ai], pos);
    }
    vel += accel * dt;
    vel *= clamp(1.0 - u.camera_and_damping.w * dt, 0.0, 1.0);
    pos += vel * dt;

    var collided = false;
    var killed = false;
    let col_count = u.counts.w;
    for (var ci = 0u; ci < col_count; ci = ci + 1u) {
        let col = colliders[ci];
        let local_p = (col.world_to_local * vec4<f32>(pos, 1.0)).xyz;
        let he = col.extents_and_kind.xyz;
        let kind = u32(col.extents_and_kind.w);
        let action = u32(col.params.w);

        var hit = false;
        var local_n = vec3<f32>(0.0, 1.0, 0.0);
        var push_local = local_p;

        if kind == 0u {
            let q = abs(local_p) - he;
            if q.x < p_radius && q.y < p_radius && q.z < p_radius {
                hit = true;
                let clamped = clamp(local_p, -he, he);
                let outside = local_p - clamped;
                if dot(outside, outside) > 1e-8 {
                    local_n = normalize(outside);
                    push_local = clamped + local_n * p_radius;
                } else {
                    let d = he - abs(local_p);
                    if d.x <= d.y && d.x <= d.z {
                        let s = select(-1.0, 1.0, local_p.x >= 0.0);
                        local_n = vec3<f32>(s, 0.0, 0.0);
                        push_local.x = s * (he.x + p_radius);
                    } else if d.y <= d.z {
                        let s = select(-1.0, 1.0, local_p.y >= 0.0);
                        local_n = vec3<f32>(0.0, s, 0.0);
                        push_local.y = s * (he.y + p_radius);
                    } else {
                        let s = select(-1.0, 1.0, local_p.z >= 0.0);
                        local_n = vec3<f32>(0.0, 0.0, s);
                        push_local.z = s * (he.z + p_radius);
                    }
                }
            }
        } else if kind == 1u {
            let dist = length(local_p);
            let target_r = he.x + p_radius;
            if dist < target_r {
                hit = true;
                local_n = select(vec3<f32>(0.0, 1.0, 0.0), local_p / dist, dist > 1e-5);
                push_local = local_n * target_r;
            }
        } else if kind == 2u {
            if abs(local_p.x) <= he.x && abs(local_p.z) <= he.z {
                let h = sample_heightfield(col, local_p.x, local_p.z);
                if local_p.y < h + p_radius && local_p.y >= h - col.params.z - he.y {
                    hit = true;
                    let eps = max(2.0 * he.x / f32(max(col.grid_meta.x, 2u)), 1e-3);
                    let hx0 = sample_heightfield(col, local_p.x - eps, local_p.z);
                    let hx1 = sample_heightfield(col, local_p.x + eps, local_p.z);
                    let hz0 = sample_heightfield(col, local_p.x, local_p.z - eps);
                    let hz1 = sample_heightfield(col, local_p.x, local_p.z + eps);
                    local_n = safe_normalize(vec3<f32>(-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps)), vec3<f32>(0.0, 1.0, 0.0));
                    push_local.y = h + p_radius;
                }
            }
        } else {
            if abs(local_p.x) <= he.x && abs(local_p.y) <= he.y && abs(local_p.z) <= he.z {
                let sdf = sample_sdf(col, local_p);
                if sdf < p_radius && sdf > -col.params.z {
                    hit = true;
                    let eps = max(2.0 * he.x / f32(max(col.grid_meta.x, 2u)), 1e-3);
                    let gx = sample_sdf(col, local_p + vec3<f32>(eps, 0.0, 0.0)) - sample_sdf(col, local_p - vec3<f32>(eps, 0.0, 0.0));
                    let gy = sample_sdf(col, local_p + vec3<f32>(0.0, eps, 0.0)) - sample_sdf(col, local_p - vec3<f32>(0.0, eps, 0.0));
                    let gz = sample_sdf(col, local_p + vec3<f32>(0.0, 0.0, eps)) - sample_sdf(col, local_p - vec3<f32>(0.0, 0.0, eps));
                    local_n = safe_normalize(vec3<f32>(gx, gy, gz), vec3<f32>(0.0, 1.0, 0.0));
                    push_local = local_p + local_n * (p_radius - sdf);
                }
            }
        }

        if hit {
            collided = true;
            p.state_meta.w = p.state_meta.w + 1u;
            if action == 2u {
                killed = true;
            } else {
                pos = (col.local_to_world * vec4<f32>(push_local, 1.0)).xyz;
                let world_n = safe_normalize((col.local_to_world * vec4<f32>(local_n, 0.0)).xyz, vec3<f32>(0.0, 1.0, 0.0));
                let vn = dot(vel, world_n);
                if vn < 0.0 {
                    let vt = vel - world_n * vn;
                    let bounce = select(0.0, col.params.x, action == 0u);
                    vel = vt * (1.0 - col.params.y) - world_n * (vn * bounce);
                }
            }
        }
    }

    let expired = age >= life || killed;
    let parent_limit = u.counts.y;
    if collided {
        p.state_meta.x = p.state_meta.x | FLAG_COLLIDED;
        if pi < parent_limit {
            atomicAdd(&counters.parent_collisions, 1u);
        }
    }
    if expired {
        p.state_meta.x = (p.state_meta.x & (~FLAG_ALIVE)) | FLAG_DIED;
        if pi < parent_limit {
            atomicAdd(&counters.parent_deaths, 1u);
        }
    }

    p.pos_age = vec4<f32>(pos, age);
    p.vel_life = vec4<f32>(vel, life);

    if (p.state_meta.x & FLAG_EMIT_TRAIL) != 0u {
        let cap = u.trail_and_sub.x;
        let head = p.state_meta.z + 1u;
        p.state_meta.z = head;
        trail_ring[pi * cap + (head % cap)] = vec4<f32>(pos, age);
    }

    particles[pi] = p;

    let sub_spawn_count = u.trail_and_sub.w;
    let parent_generation = p.state_meta.x >> 8u;
    if pi < parent_limit && sub_spawn_count > 0u && parent_generation < u.cascade.x {
        let sub_trigger = u.trail_and_sub.z;
        if (sub_trigger == 0u && expired) || (sub_trigger == 1u && collided) {
            let slot = atomicAdd(&counters.queued_events, 1u);
            if slot < max(u.counts.x, 16u) {
                spawn_events[slot] = GpuSpawnEvent(
                    vec4<f32>(pos, bitcast<f32>(p.state_meta.y ^ u.pool_and_frame.w)),
                    vec4<f32>(vel, f32(sub_spawn_count)),
                    vec4<u32>(parent_generation, 0u, 0u, 0u)
                );
            }
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_consume_sub_emitters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ev_idx = gid.x;
    let q_count = min(atomicLoad(&counters.queued_events), max(u.counts.x, 16u));
    let pool_len = u.pool_and_frame.y;
    if ev_idx >= q_count || pool_len == 0u || u.trail_and_sub.w == 0u {
        return;
    }

    let ev = spawn_events[ev_idx];
    let cnt = u32(ev.vel_and_count.w);
    let base_seed = bitcast<u32>(ev.pos_and_seed.w);
    let pool_off = u.pool_and_frame.x;
    let init_cursor = u.pool_and_frame.z;
    let child_generation = (ev.event_meta.x + 1u) << 8u;

    for (var k = 0u; k < cnt; k = k + 1u) {
        // Deterministic capacity budget: only the first `pool_len` child attempts of this call
        // may take a cursor index. The rest are counted as overflow and never write a slot, so
        // two invocations can never target the same child-ring slot in one call.
        let attempt = atomicAdd(&counters.attempted_children, 1u);
        if attempt >= pool_len {
            atomicAdd(&counters.overflow_children, 1u);
            continue;
        }
        let c_idx = atomicAdd(&counters.spawned_children, 1u);
        let slot_idx = pool_off + ((init_cursor + c_idx) % pool_len);
        if slot_idx < u.counts.x {
            let s = base_seed + k * 977u;
            let rx = hash_u32_unit(s) * 2.0 - 1.0;
            let ry = abs(hash_u32_unit(s + 17u));
            let rz = hash_u32_unit(s + 53u) * 2.0 - 1.0;
            let spread = safe_normalize(vec3<f32>(rx, ry, rz), vec3<f32>(0.0, 1.0, 0.0)) * u.sub_params.y;
            let cvel = ev.vel_and_count.xyz * u.sub_params.x + spread;
            particles[slot_idx] = AdvancedGpuParticle(
                vec4<f32>(ev.pos_and_seed.xyz, 0.0),
                vec4<f32>(cvel, u.sub_params.z),
                vec4<f32>(u.sub_color_and_ribbon.xyz, u.sub_params.w),
                vec4<u32>(FLAG_ALIVE | child_generation, s, 0u, 0u)
            );
        }
    }
}

// Per-step counter reset for the resident sub-emitter path. `spawned_children` is deliberately
// left alone: it is the persistent child-ring cursor (it starts at the seed's child_cursor and
// grows by every spawned child). The deterministic resident passes write `queued_events`
// themselves; resetting it here keeps the stateless event queue from growing in the step pass.
@compute @workgroup_size(1, 1, 1)
fn cs_reset_sub_step_counters() {
    atomicStore(&counters.queued_events, 0u);
    atomicStore(&counters.parent_collisions, 0u);
    atomicStore(&counters.parent_deaths, 0u);
    atomicStore(&counters.overflow_children, 0u);
    atomicStore(&counters.attempted_children, 0u);
}

"#;

/// Deterministic resident sub-emitter expansion (Wave G G4e, cascaded in Wave H G4h).
///
/// The stateless oracle keeps the atomic event-queue consumer (`cs_consume_sub_emitters`).
/// The resident path runs these four passes instead, so events are processed in ascending
/// parent-slot order (the same order as `step_advanced_particles_cpu`) without atomics:
/// 1. `cs_sub_block_counts` — number of firing emitters per 64-slot block (`generation <
///    max_generation` and `pi < parent_limit`).
/// 2. `cs_sub_scan_blocks` — exclusive block prefixes; lane 0 writes the per-step event total
///    (`queued_events`), the capped child budget (`min(events * spawn_count, child_pool_len)`)
///    and the overflow count, and advances the persistent child cursor by only the budget.
/// 3. `cs_sub_collect_events` — freezes the firing emitter's position / velocity / seed /
///    generation into `events[event_rank]`. This snapshot is required for cascade: children
///    living in the child pool can be overwritten by another invocation in the same step, so the
///    consume pass must never read live particle state.
/// 4. `cs_sub_consume` — event index → child cursor index → child record (generation + 1).
///
/// A child's ring slot is `pool_offset + ((cursor_base + event_idx * spawn_count + k) %
/// pool_len)`, where `cursor_base` is the cumulative child count before this step. That is the
/// stateless oracle's ring order, but it is derived from the parent slot instead of an atomic
/// queue, so the same state yields the same children on every run. One step may spawn at most
/// `child_pool_len` children: trailing children beyond the budget are dropped and counted in
/// `overflow_children`, so two invocations can never target the same overwritten ring slot in a
/// step. Generation `g` emitters only fire while `g < max_generation` (`max_generation = 1`
/// preserves the legacy single-generation pool; larger values cascade, generation `g + 1`).
pub const GPU_PARTICLES_SUB_EMITTER_WGSL: &str = r#"
struct ParticleSimUniforms {
    gravity_and_dt: vec4<f32>,
    camera_and_damping: vec4<f32>,
    counts: vec4<u32>,
    trail_and_sub: vec4<u32>,
    pool_and_frame: vec4<u32>,
    sub_params: vec4<f32>,
    sub_color_and_ribbon: vec4<f32>,
    cascade: vec4<u32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

struct GpuSpawnEvent {
    pos_and_seed: vec4<f32>,
    vel_and_count: vec4<f32>,
    event_meta: vec4<u32>,
};

struct SimCounters {
    queued_events: atomic<u32>,
    spawned_children: atomic<u32>,
    parent_collisions: atomic<u32>,
    parent_deaths: atomic<u32>,
    overflow_children: atomic<u32>,
    attempted_children: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: ParticleSimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<AdvancedGpuParticle>;
// 1 u32 per 64-slot block: event count, rewritten in place with the exclusive prefix by pass 2.
@group(0) @binding(2) var<storage, read_write> block_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: SimCounters;
// Frozen this-step event snapshot: consume never reads live particle state. Cascade children
// may overwrite a parent slot from another invocation in the same step, so the snapshot is
// required for deterministic child records.
@group(0) @binding(4) var<storage, read_write> events: array<GpuSpawnEvent>;

const FLAG_COLLIDED: u32 = 2u;
const FLAG_DIED: u32 = 4u;

var<workgroup> s_sub_flags: array<u32, 64>;
var<workgroup> s_sub_scan: array<u32, 64>;

fn hash_u32_unit(seed_in: u32) -> f32 {
    var seed = seed_in * 747796405u + 2891336453u;
    seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    seed = seed ^ (seed >> 22u);
    return f32(seed >> 8u) / 16777216.0;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-10 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

// Same condition as `cs_particles_step`: parent slot < parent_limit, sub-emitter enabled, and
// the this-step flag matching the configured trigger.
fn sub_event(pi: u32) -> bool {
    if (pi >= u.counts.y || u.trail_and_sub.w == 0u || u.pool_and_frame.y == 0u) {
        return false;
    }
    let p = particles[pi];
    if ((p.state_meta.x >> 8u) >= u.cascade.x) {
        return false;
    }
    let trigger = u.trail_and_sub.z;
    if (trigger == 0u) {
        return (p.state_meta.x & FLAG_DIED) != 0u;
    }
    if (trigger == 1u) {
        return (p.state_meta.x & FLAG_COLLIDED) != 0u;
    }
    return false;
}

@compute @workgroup_size(64, 1, 1)
fn cs_sub_block_counts(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let block = wid.x;
    s_sub_flags[lane] = select(0u, 1u, sub_event(block * 64u + lane));
    workgroupBarrier();
    if (lane == 0u) {
        var c = 0u;
        for (var k = 0u; k < 64u; k = k + 1u) {
            c = c + s_sub_flags[k];
        }
        block_counts[block] = c;
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_sub_scan_blocks(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let blocks = (u.counts.x + 63u) / 64u;
    var running = 0u;
    for (var base = 0u; base < blocks; base = base + 64u) {
        let bi = base + lane;
        var a = 0u;
        if (bi < blocks) {
            a = block_counts[bi];
        }
        s_sub_scan[lane] = a;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off * 2u) {
            var p = s_sub_scan[lane];
            if (lane >= off) {
                p = p + s_sub_scan[lane - off];
            }
            workgroupBarrier();
            s_sub_scan[lane] = p;
            workgroupBarrier();
        }
        let incl = s_sub_scan[lane];
        if (bi < blocks) {
            block_counts[bi] = running + incl - a;
        }
        running = running + s_sub_scan[63u];
        workgroupBarrier();
    }
    if (lane == 0u) {
        let spawn_count = u.trail_and_sub.w;
        let pool_len = u.pool_and_frame.y;
        let old_total = atomicLoad(&counters.spawned_children);
        var attempted = 0u;
        var budget = 0u;
        if (spawn_count > 0u && pool_len > 0u) {
            attempted = running * spawn_count;
            if (running > pool_len / spawn_count) {
                budget = pool_len;
            } else {
                budget = attempted;
            }
        }
        atomicStore(&counters.queued_events, running);
        // Per-step capacity bound: at most `child_pool_len` children get a distinct cursor
        // index, so a single step can never wrap two invocations onto the same ring slot. The
        // excess is counted (never silently lost) and the cursor advances only by the budget.
        atomicStore(&counters.overflow_children, attempted - budget);
        atomicStore(&counters.spawned_children, old_total + budget);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_sub_collect_events(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let block = wid.x;
    let pi = block * 64u + lane;
    let ev = sub_event(pi);
    s_sub_flags[lane] = select(0u, 1u, ev);
    workgroupBarrier();
    if (!ev) {
        return;
    }
    var rank = 0u;
    for (var k = 0u; k < lane; k = k + 1u) {
        rank = rank + s_sub_flags[k];
    }
    let event_rank = block_counts[block] + rank;
    let p = particles[pi];
    events[event_rank] = GpuSpawnEvent(
        vec4<f32>(p.pos_age.xyz, bitcast<f32>(p.state_meta.y ^ u.pool_and_frame.w)),
        vec4<f32>(p.vel_life.xyz, f32(u.trail_and_sub.w)),
        vec4<u32>(p.state_meta.x >> 8u, 0u, 0u, 0u)
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_sub_consume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ev_idx = gid.x;
    let event_count = atomicLoad(&counters.queued_events);
    if (ev_idx >= event_count) {
        return;
    }
    let spawn_count = u.trail_and_sub.w;
    let pool_len = u.pool_and_frame.y;
    if (spawn_count == 0u || pool_len == 0u) {
        return;
    }
    let pool_off = u.pool_and_frame.x;
    let total_children = event_count * spawn_count;
    var budget = total_children;
    if (budget > pool_len) {
        budget = pool_len;
    }
    // `cs_sub_scan_blocks` advanced the persistent cursor by the capped budget, so the cursor
    // base is recoverable without a second counter.
    let cursor_base = atomicLoad(&counters.spawned_children) - budget;
    let ev = events[ev_idx];
    let child_generation = (ev.event_meta.x + 1u) << 8u;
    for (var k = 0u; k < spawn_count; k = k + 1u) {
        let child_idx = ev_idx * spawn_count + k;
        if (child_idx >= budget) {
            return;
        }
        let slot_idx = pool_off + ((cursor_base + child_idx) % pool_len);
        if (slot_idx < u.counts.x) {
            let s = bitcast<u32>(ev.pos_and_seed.w) + k * 977u;
            let rx = hash_u32_unit(s) * 2.0 - 1.0;
            let ry = abs(hash_u32_unit(s + 17u));
            let rz = hash_u32_unit(s + 53u) * 2.0 - 1.0;
            let spread = safe_normalize(vec3<f32>(rx, ry, rz), vec3<f32>(0.0, 1.0, 0.0)) * u.sub_params.y;
            let cvel = ev.vel_and_count.xyz * u.sub_params.x + spread;
            particles[slot_idx] = AdvancedGpuParticle(
                vec4<f32>(ev.pos_and_seed.xyz, 0.0),
                vec4<f32>(cvel, u.sub_params.z),
                vec4<f32>(u.sub_color_and_ribbon.xyz, u.sub_params.w),
                vec4<u32>(1u | child_generation, s, 0u, 0u)
            );
        }
    }
}
"#;

/// WGSL compute shader tessellating GPU ring-buffer ribbon trails (`cs_build_trail_geometry`).
pub const GPU_TRAIL_GEOMETRY_WGSL: &str = r#"
struct ParticleSimUniforms {
    gravity_and_dt: vec4<f32>,
    camera_and_damping: vec4<f32>,
    counts: vec4<u32>,
    trail_and_sub: vec4<u32>,
    pool_and_frame: vec4<u32>,
    sub_params: vec4<f32>,
    sub_color_and_ribbon: vec4<f32>,
    cascade: vec4<u32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

struct TrailVertex {
    position_u: vec4<f32>,
    normal_v: vec4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ParticleSimUniforms;
@group(0) @binding(1) var<storage, read> particles: array<AdvancedGpuParticle>;
@group(0) @binding(2) var<storage, read> trail_ring: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ribbon_verts: array<TrailVertex>;
// Draw-only compact payload: position.xyz + the section colour alpha (see the ribbon vertex
// shader). Always written; `ribbon_verts` is only written on the explicit readback path.
@group(0) @binding(4) var<storage, read_write> ribbon_pos: array<vec4<f32>>;

const FLAG_ALIVE: u32 = 1u;
const FLAG_EMIT_TRAIL: u32 = 8u;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-10 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

@compute @workgroup_size(64, 1, 1)
fn cs_build_trail_geometry(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let cap = u.trail_and_sub.x;
    let sections = u.trail_and_sub.y;
    let total = u.counts.x * sections;
    // Same workgroup split the host dispatches: ceil(total/64) workgroups, at most 65535 in x.
    let wg_x = min((total + 63u) / 64u, 65535u);
    let linear = (wid.y * wg_x + wid.x) * 64u + lid.x;
    if linear >= total {
        return;
    }
    // Section-major: one invocation per (particle, section). Consecutive lanes are consecutive
    // sections of the same particle and write six adjacent 16-byte records each, so a workgroup
    // still covers contiguous output. The section geometry (ring points, tangents, side) is
    // computed once for its six vertices instead of once per vertex.
    let pi = linear / sections;
    let s = linear % sections;
    let base_v = linear * 6u;

    let p = particles[pi];
    if (p.state_meta.x & FLAG_ALIVE) == 0u || (p.state_meta.x & FLAG_EMIT_TRAIL) == 0u {
        let zero_v = TrailVertex(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        for (var k = 0u; k < 6u; k = k + 1u) {
            ribbon_pos[base_v + k] = vec4<f32>(0.0);
            if (u.cascade.y == 1u) {
                ribbon_verts[base_v + k] = zero_v;
            }
        }
        return;
    }

    let head = p.state_meta.z;
    let base_ring = pi * cap;
    let cam_pos = u.camera_and_damping.xyz;
    let half_w = u.sub_color_and_ribbon.w * 0.5;

    let idx0 = (head - s) % cap;
    let idx1 = (head - s - 1u) % cap;
    let p0 = trail_ring[base_ring + idx0].xyz;
    let p1 = trail_ring[base_ring + idx1].xyz;

    let tang = safe_normalize(p0 - p1, vec3<f32>(0.0, 1.0, 0.0));
    let to_cam = safe_normalize(cam_pos - p0, vec3<f32>(0.0, 0.0, 1.0));
    let side = safe_normalize(cross(tang, to_cam), vec3<f32>(1.0, 0.0, 0.0));
    let norm = safe_normalize(cross(side, tang), vec3<f32>(0.0, 1.0, 0.0));

    let u0 = f32(s) / f32(sections);
    let u1 = f32(s + 1u) / f32(sections);
    let w0 = half_w * (1.0 - u0);
    let w1 = half_w * (1.0 - u1);

    let a = p0 - side * w0;
    let b = p0 + side * w0;
    let c = p1 + side * w1;
    let d = p1 - side * w1;
    let col = vec4<f32>(p.color_size.xyz, 1.0 - u0);

    // Compact draw payload: position.xyz + the section colour alpha (same for all six).
    ribbon_pos[base_v] = vec4<f32>(a, col.w);
    ribbon_pos[base_v + 1u] = vec4<f32>(b, col.w);
    ribbon_pos[base_v + 2u] = vec4<f32>(c, col.w);
    ribbon_pos[base_v + 3u] = vec4<f32>(a, col.w);
    ribbon_pos[base_v + 4u] = vec4<f32>(c, col.w);
    ribbon_pos[base_v + 5u] = vec4<f32>(d, col.w);

    if (u.cascade.y == 1u) {
        // Explicit readback/parity path only: the full 48-byte TrailVertex.
        ribbon_verts[base_v] = TrailVertex(vec4<f32>(a, u0), vec4<f32>(norm, 0.0), col);
        ribbon_verts[base_v + 1u] = TrailVertex(vec4<f32>(b, u0), vec4<f32>(norm, 1.0), col);
        ribbon_verts[base_v + 2u] = TrailVertex(vec4<f32>(c, u1), vec4<f32>(norm, 1.0), col);
        ribbon_verts[base_v + 3u] = TrailVertex(vec4<f32>(a, u0), vec4<f32>(norm, 0.0), col);
        ribbon_verts[base_v + 4u] = TrailVertex(vec4<f32>(c, u1), vec4<f32>(norm, 1.0), col);
        ribbon_verts[base_v + 5u] = TrailVertex(vec4<f32>(d, u1), vec4<f32>(norm, 0.0), col);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attractors_curl_field_and_sdf_heightfield_bounce_conservation() {
        // 1. Box, Sphere & Curl VectorField attractors accelerate particles smoothly
        let mut p_box = AdvancedGpuParticle::new(
            Vec3::new(0.8, 0.0, 0.0),
            Vec3::ZERO,
            2.0,
            [1.0; 3],
            0.05,
            1,
            true,
        );
        p_box.state_meta[2] = 0;
        let p_sphere = AdvancedGpuParticle::new(
            Vec3::new(0.0, 0.8, 3.0),
            Vec3::ZERO,
            2.0,
            [1.0; 3],
            0.05,
            2,
            false,
        );
        let p_curl = AdvancedGpuParticle::new(
            Vec3::new(0.4, 0.4, -3.0),
            Vec3::ZERO,
            2.0,
            [1.0; 3],
            0.05,
            3,
            false,
        );

        let mut sim = AdvancedParticleSimInput::new(vec![p_box, p_sphere, p_curl], 8);
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.attractors = vec![
            ParticleAttractor3D::Box(GPUParticlesAttractorBox3D {
                transform: Mat4::IDENTITY,
                extents: Vec3::splat(4.0),
                strength: 10.0,
                attenuation: 1.0,
                directionality: 0.0,
            }),
            ParticleAttractor3D::Sphere(GPUParticlesAttractorSphere3D {
                transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 3.0)),
                radius: 2.0,
                strength: 10.0,
                attenuation: 1.0,
                directionality: 0.0,
            }),
            ParticleAttractor3D::VectorField(GPUParticlesAttractorVectorField3D {
                transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
                ..GPUParticlesAttractorVectorField3D::curl_flow(
                    Vec3::splat(4.0),
                    [6, 6, 6],
                    1.2,
                    12.0,
                )
            }),
        ];

        let out = step_advanced_particles_cpu(&sim);
        assert!(
            out.particles[0].vel_life[0] < -0.01,
            "box attractor pulls toward origin"
        );
        assert!(
            out.particles[1].vel_life[1] < -0.01,
            "sphere attractor pulls toward center"
        );
        let curl_speed = Vec3::from_slice(&out.particles[2].vel_life[..3]).length();
        assert!(curl_speed > 0.01, "curl vector field accelerates particle");

        // 2. Sphere, Box, HeightField & 3D SDF colliders reflect and dissipate energy cleanly
        let falling = vec![
            AdvancedGpuParticle::new(
                Vec3::new(0.0, 0.9, 0.0),
                Vec3::new(0.0, -4.0, 0.0),
                2.0,
                [1.0; 3],
                0.1,
                10,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(5.0, 0.9, 0.0),
                Vec3::new(0.0, -4.0, 0.0),
                2.0,
                [1.0; 3],
                0.1,
                11,
                false,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(10.0, 0.05, 0.0),
                Vec3::new(0.0, -4.0, 0.0),
                2.0,
                [1.0; 3],
                0.1,
                12,
                false,
            ),
        ];
        let mut col_sim = AdvancedParticleSimInput::new(falling, 8);
        col_sim.dt = 0.02;
        col_sim.colliders = vec![
            ParticleCollider3D::Box(GPUParticlesCollisionBox3D {
                transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
                extents: Vec3::new(2.0, 1.8, 2.0),
                restitution: 0.75,
                friction: 0.0,
                action: ParticleCollisionAction::Bounce,
            }),
            ParticleCollider3D::Sdf(GPUParticlesCollisionSDF3D::bake_from_fn(
                Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)),
                Vec3::splat(3.0),
                [10, 10, 10],
                |p| p.length() - 0.95,
            )),
            ParticleCollider3D::HeightField(GPUParticlesCollisionHeightField3D::from_fn(
                Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
                Vec3::new(4.0, 2.0, 4.0),
                8,
                8,
                |_, _| 0.0,
            )),
        ];
        let col_out = step_advanced_particles_cpu(&col_sim);
        for (i, p) in col_out.particles.iter().enumerate() {
            assert_ne!(
                p.state_meta[0] & PARTICLE_FLAG_COLLIDED_THIS_STEP,
                0,
                "particle {i} must collide"
            );
            assert!(p.vel_life[1] > 0.0, "particle {i} must bounce upward (+Y)");
            assert!(
                p.vel_life[1] < 4.0,
                "restitution < 1 must conserve/dissipate kinetic energy"
            );
        }

        // Tube trail mesh builds non-empty valid geometry
        let tube = build_tube_trail_mesh_cpu(
            &out.particles,
            &out.trail_ring,
            sim.trail_capacity,
            TubeTrailMesh::default(),
        );
        assert!(!tube.is_empty());
        assert!(!out.ribbon_vertices.is_empty());
    }

    #[test]
    fn wgsl_gpu_particles_advanced_validates_and_matches_cpu_with_sub_emitters_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();

        // 4 parent particles (2 hitting floor collider -> spawning 3 children each = 6 children!)
        // + 8 child pool slots [4..12)
        let mut particles = vec![
            AdvancedGpuParticle::new(
                Vec3::new(-1.0, 0.05, 0.0),
                Vec3::new(0.5, -5.0, 0.0),
                2.0,
                [1.0, 0.5, 0.2],
                0.1,
                101,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(1.0, 0.05, 0.0),
                Vec3::new(-0.5, -5.0, 0.0),
                2.0,
                [0.2, 0.8, 1.0],
                0.1,
                202,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(0.0, 4.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                2.0,
                [0.8, 0.8, 0.8],
                0.1,
                303,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(0.5, 5.0, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
                2.0,
                [0.9, 0.9, 0.4],
                0.1,
                404,
                false,
            ),
        ];
        particles.resize(12, AdvancedGpuParticle::dead());

        let mut sim = AdvancedParticleSimInput::new(particles, 6);
        sim.dt = 1.0 / 60.0;
        sim.attractors = vec![ParticleAttractor3D::Sphere(GPUParticlesAttractorSphere3D {
            transform: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
            radius: 6.0,
            strength: 3.0,
            attenuation: 1.0,
            directionality: 0.25,
        })];
        sim.colliders = vec![ParticleCollider3D::Sphere(GPUParticlesCollisionSphere3D {
            transform: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            radius: 1.8,
            restitution: 0.65,
            friction: 0.1,
            action: ParticleCollisionAction::Bounce,
        })];
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnCollision,
            spawn_count: 3,
            inherit_velocity: 0.4,
            speed_spread: 2.5,
            child_lifetime: 0.75,
            child_radius: 0.04,
            child_color: [1.0, 0.8, 0.3],
            child_pool_offset: 4,
            child_pool_len: 8,
            max_generation: 1,
        });

        let cpu_out = step_advanced_particles_cpu(&sim);
        let gpu_out =
            step_advanced_particles_gpu(Some(&gpu), &sim).expect("GPU advanced particle dispatch");

        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        assert_eq!(cpu_out.parent_collisions, 2);
        assert_eq!(gpu_out.parent_collisions, 2);
        assert_eq!(gpu_out.queued_spawn_events, 2);
        assert_eq!(
            gpu_out.spawned_children, 6,
            "2 collisions * 3 children = 6 spawned"
        );

        // Parent particles [0..4) match CPU tightly
        let mut max_err = 0.0_f32;
        for i in 0..4 {
            for c in 0..4 {
                max_err = max_err
                    .max((cpu_out.particles[i].pos_age[c] - gpu_out.particles[i].pos_age[c]).abs());
                max_err = max_err.max(
                    (cpu_out.particles[i].vel_life[c] - gpu_out.particles[i].vel_life[c]).abs(),
                );
            }
            assert_eq!(
                cpu_out.particles[i].state_meta,
                gpu_out.particles[i].state_meta
            );
        }
        assert!(
            max_err < 1e-4,
            "parent particle GPU/CPU parity err={max_err}"
        );

        // Active child count in [4..10) equals exactly 6
        let alive_children = gpu_out.particles[4..12]
            .iter()
            .filter(|p| p.is_alive())
            .count();
        assert_eq!(alive_children, 6);

        // Ribbon trail vertices match CPU tightly
        assert_eq!(cpu_out.ribbon_vertices.len(), gpu_out.ribbon_vertices.len());
        let mut max_ribbon_err = 0.0_f32;
        for (a, b) in cpu_out
            .ribbon_vertices
            .iter()
            .zip(gpu_out.ribbon_vertices.iter())
        {
            for c in 0..4 {
                max_ribbon_err = max_ribbon_err.max((a.position_u[c] - b.position_u[c]).abs());
            }
        }
        assert!(
            max_ribbon_err < 1e-4,
            "ribbon vertex parity err={max_ribbon_err}"
        );
    }

    #[test]
    fn gpu_runner_default_run_skips_readback_stall_and_niagara2_subsystems_work() {
        let gpu = WgpuRenderDevice::new_or_fallback();

        if let Some(device) = gpu.device() {
            for (label, wgsl, entry) in [
                (
                    "WGSL_VECTOR_VM_EVAL",
                    WGSL_VECTOR_VM_EVAL,
                    "cs_vector_vm_eval",
                ),
                (
                    "WGSL_NIAGARA_NANITE_CLUSTER",
                    WGSL_NIAGARA_NANITE_CLUSTER,
                    "cs_niagara_nanite_step",
                ),
            ] {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &sm,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let err = pollster::block_on(scope.pop());
                assert!(
                    err.is_none(),
                    "{label} failed wgpu/naga validation: {err:?}"
                );
            }
        }

        // 1. Default AdvancedParticlesGpuRunner::run skips mandatory readback stall
        let particles = vec![AdvancedGpuParticle::new(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            2.0,
            [1.0; 3],
            0.1,
            7,
            false,
        )];
        let sim_no_rb = AdvancedParticleSimInput::new(particles.clone(), 4);
        assert!(!sim_no_rb.debug_readback);
        if let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) {
            let mut runner = AdvancedParticlesGpuRunner::new(device, None);
            let out = runner.run(device, queue, &sim_no_rb).expect("gpu-only run");
            assert!(out.used_hardware_gpu);
            assert!(
                out.particles.is_empty(),
                "default GPU-only run must not stall with readback"
            );
            assert!(runner.particle_buffer().is_some());
        }

        // 2. VectorVM-lite CPU + GPU WGSL parity (#064)
        let mut prog = VectorVmProgram::new();
        prog.push(VectorVmOp::LoadAttr(0, VectorVmAttr::VelY));
        prog.push(VectorVmOp::LoadAttr(1, VectorVmAttr::Dt));
        prog.push(VectorVmOp::LoadConst(2, -9.81));
        prog.push(VectorVmOp::Mad(0, 2, 1, 0)); // vy += -9.81 * dt
        prog.push(VectorVmOp::StoreAttr(VectorVmAttr::VelY, 0));
        prog.push(VectorVmOp::LoadAttr(3, VectorVmAttr::PosY));
        prog.push(VectorVmOp::Mad(3, 0, 1, 3)); // py += vy * dt
        prog.push(VectorVmOp::StoreAttr(VectorVmAttr::PosY, 3));
        prog.push(VectorVmOp::Halt);

        let mut vm_cpu = particles.clone();
        let mut vm_gpu = particles.clone();
        prog.eval_cpu_batch(&mut vm_cpu, 0.05, 1.0);
        let used_gpu = eval_vector_vm_gpu(Some(&gpu), &prog, &mut vm_gpu, 0.05, 1.0, true)
            .expect("VectorVM GPU eval");
        if gpu.device().is_some() {
            assert!(used_gpu);
        }
        assert!((vm_cpu[0].vel_life[1] - vm_gpu[0].vel_life[1]).abs() < 1e-4);
        assert!((vm_cpu[0].pos_age[1] - vm_gpu[0].pos_age[1]).abs() < 1e-4);

        // 3. NiagaraNanite meshlet particle cluster emitter (#063)
        let mut meshlets = vec![
            NiagaraNaniteMeshletParticle::new(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.5, 2.0, 0.0),
                0.35,
                42,
                0xFFAA_BBFF,
            ),
            NiagaraNaniteMeshletParticle::new(
                Vec3::new(0.0, 1.0, 1000.0),
                Vec3::ZERO,
                0.35,
                43,
                0xFFFF_FFFF,
            ),
        ];
        let mut m_cfg = NiagaraNaniteClusterConfig::default();
        m_cfg.camera_pos = Vec3::new(0.0, 1.5, 5.0);
        m_cfg.max_distance_m = 200.0;
        let m_out =
            step_niagara_nanite_cluster_gpu(Some(&gpu), &mut meshlets, &m_cfg, 1.0 / 60.0, true)
                .expect("NiagaraNanite GPU step");
        assert_eq!(
            m_out.visible_count, 1,
            "far meshlet particle at Z=1000 must be culled"
        );
        assert_eq!(m_out.indirect_args.instance_count, 1);

        // 4. NiagaraSimCaching deterministic scrub ring (#062)
        let mut cache = NiagaraSimCacheRing::new(8);
        let p0 = vec![AdvancedGpuParticle::new(
            Vec3::ZERO,
            Vec3::X,
            2.0,
            [1.0; 3],
            0.1,
            1,
            false,
        )];
        let p1 = vec![AdvancedGpuParticle::new(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::X,
            2.0,
            [1.0; 3],
            0.1,
            1,
            false,
        )];
        cache.record_frame(0, 0.0, &p0, 0, 0);
        cache.record_frame(1, 1.0, &p1, 0, 0);
        let scrubbed = cache.scrub_to_time(0.5).expect("interpolated scrub frame");
        assert!((scrubbed[0].pos_age[0] - 1.0).abs() < 1e-4);

        // 5. ChronosEmitter64 0-VRAM ambient pollen hook
        let pollen_hook = ChronosAmbientPollenHook::default();
        assert_eq!(std::mem::size_of::<ChronosEmitter64>(), 64);
        let fwd = pollen_hook.sample_pollen_cloud(Vec3::ZERO, 2.5, 16);
        assert_eq!(fwd.len(), 16);
        let rev = pollen_hook.sample_pollen_cloud(Vec3::ZERO, 2.5, 16);
        assert_eq!(
            fwd, rev,
            "ChronosEmitter64 pollen must be bit-exact time-reversible"
        );

        // 6. Dynamic snow load accumulation + wind-shear avalanche bursts
        let mut snow = CanopySnowLoadState::new(Vec3::new(0.0, 6.0, 0.0), 4.0, 90.0);
        // Calm snowfall accumulates snow load
        let calm = snow.step_accumulation_and_shed(2.0, Vec3::new(2.0, 0.0, 0.0), 1.0);
        assert!(snow.snow_load_kg_m2 > 0.0);
        assert!(calm.particles.is_empty());
        // Gale wind exceeding |u|^2 > tau_shed triggers avalanche burst
        let gale = snow.step_accumulation_and_shed(0.1, Vec3::new(14.0, 0.0, 3.0), 3.0);
        assert!(gale.shed_mass_kg > 0.0);
        assert!(
            !gale.particles.is_empty(),
            "wind shear > tau_shed must emit snow avalanche burst"
        );
    }

    #[test]
    fn niagara_sim_cache_ring_evicts_fifo_and_interpolates_across_wrap() {
        let mut cache = NiagaraSimCacheRing::new(2);
        let mk = |x: f32| {
            vec![AdvancedGpuParticle::new(
                Vec3::new(x, 0.0, 0.0),
                Vec3::X,
                4.0,
                [1.0; 3],
                0.1,
                1,
                false,
            )]
        };
        cache.record_frame(10, 0.0, &mk(0.0), 0, 0);
        cache.record_frame(11, 1.0, &mk(2.0), 0, 0);
        cache.record_frame(12, 2.0, &mk(6.0), 0, 0);

        assert!(cache.scrub_to_tick(10).is_none());
        assert!(cache.scrub_to_tick(11).is_some());
        assert!(cache.scrub_to_tick(12).is_some());

        let mid = cache.scrub_to_time(1.5).expect("interpolated wrapped frame");
        assert!((mid[0].pos_age[0] - 4.0).abs() < 1e-4);
        let late = cache.scrub_to_time(9.0).expect("clamped tail frame");
        assert!((late[0].pos_age[0] - 6.0).abs() < 1e-4);
    }

    #[test]
    fn gpu_runner_step_resident_keeps_state_on_gpu_and_is_deterministic() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 24 particles on a shell, gravity + a little tangential velocity.
        let mut particles = Vec::with_capacity(24);
        for i in 0..24u32 {
            let a = (i as f32) * 0.618_033_9 * std::f32::consts::TAU;
            let y = -0.6 + 1.2 * (i as f32 / 23.0);
            let r = (1.0 - y * y).max(0.0).sqrt();
            particles.push(AdvancedGpuParticle::new(
                Vec3::new(r * a.cos() * 0.7, y * 0.7, r * a.sin() * 0.7),
                Vec3::new(-a.sin() * 0.2, 0.3, a.cos() * 0.2),
                3.0,
                [1.0, 0.6, 0.2],
                0.15,
                1000 + i,
                true,
            ));
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 6);
        sim.dt = 1.0 / 60.0;
        sim.gravity = Vec3::new(0.0, -0.6, 0.0);
        sim.resident_state = true;

        // 8 stateful steps: the seed is the only state upload / counter reset.
        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut gpu_steps = Vec::new();
        for step in 0..8 {
            let out = runner
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident step");
            gpu_steps.push(out);
            let m = runner.residency_metrics();
            assert_eq!(m.particle_state_uploads, 1, "seed is the only state upload");
            assert_eq!(m.trail_ring_uploads, 1);
            assert_eq!(m.counter_resets, 1);
            assert_eq!(m.resident_seeds, 1);
            assert_eq!(m.resident_steps, step + 1);
        }

        // The GPU state advances across steps (it is not restarting from `sim.particles`).
        assert_ne!(
            gpu_steps[0].particles[0].pos_age,
            gpu_steps[7].particles[0].pos_age
        );
        assert!(gpu_steps[7].particles[0].pos_age[3] > gpu_steps[0].particles[0].pos_age[3]);

        // CPU reference iterated N steps from the same seed.
        let mut cpu_in = sim.clone();
        let mut max_pos_err = 0.0_f32;
        let mut max_vel_err = 0.0_f32;
        for (step, gpu_out) in gpu_steps.iter().enumerate() {
            let cpu_out = step_advanced_particles_cpu(&cpu_in);
            for (g, c) in gpu_out.particles.iter().zip(cpu_out.particles.iter()) {
                for k in 0..3 {
                    max_pos_err = max_pos_err.max((g.pos_age[k] - c.pos_age[k]).abs());
                    max_vel_err = max_vel_err.max((g.vel_life[k] - c.vel_life[k]).abs());
                }
                assert_eq!(g.state_meta, c.state_meta, "meta parity at step {step}");
            }
            cpu_in.particles = cpu_out.particles.clone();
            cpu_in.trail_ring = cpu_out.trail_ring.clone();
            cpu_in.child_cursor = cpu_out.next_child_cursor;
        }
        assert!(max_pos_err < 1e-3, "8-step CPU/GPU pos err {max_pos_err}");
        assert!(max_vel_err < 1e-2, "8-step CPU/GPU vel err {max_vel_err}");

        // Second fresh runner: identical per-step particle state.
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        for (i, gpu_out) in gpu_steps.iter().enumerate() {
            let again = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident step b");
            assert_eq!(again.particles, gpu_out.particles, "step {i} deterministic");
        }

        // Stateless oracle re-uploads from `input.particles` and restarts from the seed.
        let mut legacy = AdvancedParticlesGpuRunner::new(device, None);
        let l1 = legacy
            .run_with_readback(device, queue, &sim)
            .expect("oracle 1");
        let l2 = legacy
            .run_with_readback(device, queue, &sim)
            .expect("oracle 2");
        assert_eq!(
            l1.particles, l2.particles,
            "stateless oracle restarts from input"
        );
        assert_eq!(
            l1.particles, gpu_steps[0].particles,
            "resident first step == stateless oracle step from the same seed"
        );
        assert_eq!(legacy.residency_metrics().particle_state_uploads, 2);

        // A sub-emitter without a child pool is disabled (same rule as the stateless oracle)
        // and is accepted; a child pool outside the resident capacity is rejected without a
        // re-seed or a full-state upload.
        let mut sub = sim.clone();
        sub.sub_emitter = Some(SubEmitterConfig::default());
        assert!(
            runner
                .step_resident_with_readback(device, queue, &sub)
                .is_ok(),
            "a sub-emitter with child_pool_len == 0 is a no-op, not an error"
        );
        let mut bad = sim.clone();
        bad.sub_emitter = Some(SubEmitterConfig {
            child_pool_offset: 20,
            child_pool_len: 8,
            ..SubEmitterConfig::default()
        });
        assert!(
            runner
                .step_resident_with_readback(device, queue, &bad)
                .is_err(),
            "child pool outside the resident capacity is rejected"
        );
        assert_eq!(
            runner.residency_metrics().particle_state_uploads,
            1,
            "sub-emitter validation must not re-upload state"
        );
    }

    #[test]
    fn gpu_runner_alive_compaction_indirect_args_match_index_lists() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 64 slots: 16 dead slots, 16 flag-cleared, 16 age-expired, 16 alive (6 of which emit
        // trails). Only the last group may appear in the compacted list / indirect args.
        let mut particles = Vec::with_capacity(64);
        for i in 0..64u32 {
            let mut p = AdvancedGpuParticle::new(
                Vec3::new(i as f32 * 0.01, 1.0, 0.0),
                Vec3::ZERO,
                1.0,
                [1.0, 0.5, 0.2],
                0.05,
                100 + i,
                i % 3 == 0,
            );
            match i % 4 {
                0 => p = AdvancedGpuParticle::dead(),
                1 => p.state_meta[0] &= !PARTICLE_FLAG_ALIVE,
                2 => p.pos_age[3] = 2.0,
                _ => {}
            }
            particles.push(p);
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 4);
        sim.dt = 0.0;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.ribbon_mesh.sections = 2;
        sim.resident_state = true;

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let out = runner
            .step_resident_with_readback(device, queue, &sim)
            .expect("resident compaction step");
        let r = runner
            .read_compaction_state(device, queue)
            .expect("compaction readback");

        let expected_alive: Vec<u32> = out
            .particles
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_alive())
            .map(|(i, _)| i as u32)
            .collect();
        let mut alive_sorted = r.alive_indices.clone();
        alive_sorted.sort_unstable();
        assert_eq!(alive_sorted, expected_alive, "compacted alive set");
        assert_eq!(r.alive_count(), 16);
        assert_eq!(r.alive_indices.len(), 16);
        assert_eq!(r.billboard_args, [16 * 6, 1, 0, 0]);
        assert!(r.args_consistent());
        assert_eq!(r.sections, 2);
        assert_eq!(r.particle_slots, 64);

        let expected_trail: Vec<u32> = out
            .particles
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_alive() && (p.state_meta[0] & PARTICLE_FLAG_EMIT_TRAIL) != 0)
            .map(|(i, _)| i as u32)
            .collect();
        let mut trail_sorted = r.trail_indices.clone();
        trail_sorted.sort_unstable();
        assert_eq!(trail_sorted, expected_trail, "compacted trail-emitter set");
        assert_eq!(r.ribbon_args, [r.trail_count() * 2 * 6, 1, 0, 0]);

        let cm = runner.compaction_metrics();
        assert_eq!(cm.alive_compaction_steps, 1);
        assert_eq!(cm.compaction_dispatches, 3);
        assert_eq!(cm.indirect_arg_cpu_uploads, 0);
        assert_eq!(cm.compaction_readbacks, 1);

        // The count evolves on the GPU: short-lived particles expire on the second step.
        let mut evolving = sim.clone();
        evolving.dt = 1.0 / 60.0;
        for (i, p) in evolving.particles.iter_mut().enumerate() {
            if i % 4 == 3 {
                p.vel_life[3] = 0.02;
            }
        }
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        runner_b
            .step_resident_with_readback(device, queue, &evolving)
            .expect("evolving step 1");
        let r0 = runner_b
            .read_compaction_state(device, queue)
            .expect("evolving readback 1");
        runner_b
            .step_resident_with_readback(device, queue, &evolving)
            .expect("evolving step 2");
        let r1 = runner_b
            .read_compaction_state(device, queue)
            .expect("evolving readback 2");
        assert_eq!(r0.alive_count(), 16);
        assert_eq!(r1.alive_count(), 0, "short lifetimes expire on the GPU");
        assert_eq!(r1.billboard_args, [0, 1, 0, 0]);
        assert_eq!(r1.ribbon_args, [0, 1, 0, 0]);
        assert!(r1.alive_indices.is_empty() && r1.trail_indices.is_empty());
        assert!(r1.args_consistent());

        // Stateless oracle remains intact and now also compacts.
        let mut legacy = AdvancedParticlesGpuRunner::new(device, None);
        let legacy_out = legacy
            .run_with_readback(device, queue, &sim)
            .expect("stateless oracle");
        assert_eq!(legacy_out.particles, out.particles);
        let lr = legacy
            .read_compaction_state(device, queue)
            .expect("oracle compaction readback");
        assert_eq!(lr.billboard_args, r.billboard_args);
        // Stable deterministic compaction (block counts -> block scan -> rank-ordered scatter):
        // the list is ascending particle-slot order and identical for the resident and the
        // stateless fresh runner (no atomic append order).
        assert!(r.alive_indices.windows(2).all(|w| w[0] < w[1]));
        assert!(r.trail_indices.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(lr.alive_indices, r.alive_indices);
        assert_eq!(lr.trail_indices, r.trail_indices);
        assert!(lr.args_consistent());
        assert_eq!(legacy.residency_metrics().particle_state_uploads, 1);
    }

    #[test]
    fn gpu_runner_recycling_burst_keeps_a_steady_live_count_in_fixed_capacity() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };
        // Lifetime 0.105 s at dt 1/60: alive for the step that spawns it and five more,
        // expired on the seventh (age 7/60 >= 0.105). 4 per step => steady 24 alive.
        let life = 0.105_f32;
        let mut particles = Vec::new();
        for i in 0..8u32 {
            particles.push(AdvancedGpuParticle::new(
                Vec3::new(i as f32 * 0.1, 0.0, 0.0),
                Vec3::ZERO,
                life,
                [1.0, 0.5, 0.2],
                0.05,
                10 + i,
                false,
            ));
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 4);
        sim.dt = 1.0 / 60.0;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.resident_state = true;
        sim.resident_capacity = 32;
        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        runner.step_resident(device, queue, &sim).expect("seed");
        let uploads_after_seed = runner.residency_metrics().particle_state_uploads;

        let mut offsets = Vec::new();
        for step in 0..40u32 {
            let burst = ParticleBurst::new(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), life, 4, 9000 + step * 4)
                .with_spread(0.1, 0.2, 0.0)
                .with_recycle(true);
            let r = runner.burst_resident(device, queue, &burst).expect("recycling burst");
            assert!(r.gpu_burst);
            assert_eq!(r.particle_state_bytes_uploaded, 0);
            assert!(r.active_count <= 32, "never grows past the reserved capacity");
            offsets.push(r.slot_offset);
            runner.step_resident(device, queue, &sim).expect("step");
        }
        // The cursor starts after the 8 seed slots and wraps over the 32-slot ring.
        assert_eq!(&offsets[..8], &[8, 12, 16, 20, 24, 28, 0, 4]);
        assert_eq!(runner.resident_active_count(), 32);
        assert_eq!(runner.residency_metrics().particle_state_uploads, uploads_after_seed);
        let rb = runner.read_compaction_state(device, queue).expect("compaction readback");
        assert!(rb.args_consistent());
        assert_eq!(rb.alive_count(), 24, "steady state = rate x lifetime in steps");

        // A recycling burst larger than the ring is rejected, not silently clipped.
        let too_big = ParticleBurst::new(Vec3::ZERO, Vec3::ZERO, life, 33, 1).with_recycle(true);
        assert!(runner.burst_resident(device, queue, &too_big).is_err());
    }

    #[test]
    fn gpu_runner_spawn_burst_channel_updates_alive_list_without_full_upload() {
        fn fnv_particles(particles: &[AdvancedGpuParticle]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in bytemuck::cast_slice::<AdvancedGpuParticle, u8>(particles) {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        let mut particles = Vec::new();
        for i in 0..8u32 {
            particles.push(AdvancedGpuParticle::new(
                Vec3::new(-0.7 + i as f32 * 0.2, 0.3, 0.0),
                Vec3::new(0.0, 0.05, 0.0),
                5.0,
                [0.8, 0.4, 0.2],
                0.1,
                100 + i,
                false,
            ));
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 4);
        sim.dt = 1.0 / 60.0;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.resident_state = true;
        sim.resident_capacity = 32; // 8 initial + 24 spare slots reserved at the seed

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let seed_out = runner
            .step_resident_with_readback(device, queue, &sim)
            .expect("seed");
        assert_eq!(seed_out.particles.len(), 8);
        let rb0 = runner
            .read_compaction_state(device, queue)
            .expect("seed compaction readback");
        assert_eq!(rb0.alive_count(), 8);
        assert_eq!(rb0.billboard_args, [48, 1, 0, 0]);
        assert_eq!(rb0.particle_slots, 32);
        assert!(rb0.args_consistent());
        assert_eq!(runner.resident_active_count(), 8);
        assert_eq!(runner.resident_capacity(), 32);
        assert_eq!(runner.resident_remaining_capacity(), 24);
        let seed_res = runner.residency_metrics();
        assert_eq!(seed_res.particle_state_uploads, 1);
        assert_eq!(seed_res.particle_state_bytes_uploaded, 32 * 64);

        // --- direct incremental append: 5 slots at [8..13) ---
        let mut spawns = Vec::new();
        for k in 0..5u32 {
            spawns.push(AdvancedGpuParticle::new(
                Vec3::new(0.2 + k as f32 * 0.05, 0.6, -0.3),
                Vec3::new(0.4, 0.25, 0.0),
                2.0,
                [1.0, 0.3, 0.1],
                0.08,
                500 + k,
                false,
            ));
        }
        let receipt = runner
            .append_resident_particles(device, queue, &spawns)
            .expect("append resident particles");
        assert_eq!(receipt.slot_offset, 8);
        assert_eq!(receipt.slot_count, 5);
        assert_eq!(receipt.active_count, 13);
        assert_eq!(receipt.capacity, 32);
        assert_eq!(receipt.particle_state_bytes_uploaded, 5 * 64);
        assert!(!receipt.gpu_burst);
        assert_eq!(
            runner.residency_metrics().particle_state_uploads,
            1,
            "partial append must not re-upload the seeded array"
        );
        assert_eq!(
            runner.residency_metrics().particle_state_bytes_uploaded,
            seed_res.particle_state_bytes_uploaded
        );
        assert_eq!(runner.spawn_metrics().spawn_requests, 1);
        assert_eq!(runner.spawn_metrics().append_state_uploads, 1);
        assert_eq!(runner.spawn_metrics().append_state_bytes_uploaded, 5 * 64);
        assert_eq!(runner.spawn_metrics().spawn_slots_appended, 5);
        // Before the next step the previous compaction result is still in place.
        assert_eq!(
            runner
                .read_compaction_state(device, queue)
                .expect("rb before append step")
                .alive_count(),
            8
        );

        let out1 = runner
            .step_resident_with_readback(device, queue, &sim)
            .expect("step after append");
        assert_eq!(out1.particles.len(), 13);
        let rb1 = runner
            .read_compaction_state(device, queue)
            .expect("append compaction readback");
        assert_eq!(rb1.alive_count(), 13, "appended slots join the alive list");
        assert_eq!(rb1.billboard_args, [78, 1, 0, 0]);
        assert!(rb1.args_consistent());
        assert_eq!(rb1.alive_indices, (0..13u32).collect::<Vec<_>>());
        assert_eq!(runner.residency_metrics().resident_seeds, 1, "no re-seed");
        assert_eq!(runner.residency_metrics().particle_state_uploads, 1);
        for k in 0..5u32 {
            let p = out1.particles[8 + k as usize];
            assert!(p.is_alive(), "appended slot {} alive", 8 + k);
            assert!(
                (p.pos_age[3] - 1.0 / 60.0).abs() < 1e-5,
                "appended particle was stepped once in the same frame (age {})",
                p.pos_age[3]
            );
            let expected_x = spawns[k as usize].pos_age[0]
                + spawns[k as usize].vel_life[0] * (1.0 / 60.0);
            assert!(
                (p.pos_age[0] - expected_x).abs() < 1e-3,
                "appended particle moved by velocity * dt: {} vs {}",
                p.pos_age[0],
                expected_x
            );
            assert_eq!(p.state_meta[1], 500 + k);
        }

        // --- GPU burst expansion: 4 slots at [13..17), no particle-state upload at all ---
        let burst = ParticleBurst::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            4.0,
            4,
            4242,
        )
        .with_color([0.2, 0.9, 0.4], 0.12)
        .with_spread(0.25, 1.5, 0.25)
        .with_emit_trail(true);
        let receipt2 = runner
            .burst_resident(device, queue, &burst)
            .expect("GPU burst");
        assert_eq!(receipt2.slot_offset, 13);
        assert_eq!(receipt2.slot_count, 4);
        assert_eq!(receipt2.active_count, 17);
        assert!(receipt2.gpu_burst);
        assert_eq!(receipt2.particle_state_bytes_uploaded, 0);
        assert_eq!(receipt2.burst_descriptor_bytes_uploaded, 80);
        assert_eq!(runner.residency_metrics().particle_state_uploads, 1);
        assert_eq!(runner.spawn_metrics().burst_dispatches, 1);
        assert_eq!(runner.spawn_metrics().burst_descriptor_bytes_uploaded, 80);
        assert_eq!(runner.spawn_metrics().spawn_slots_appended, 9);

        let out2 = runner
            .step_resident_with_readback(device, queue, &sim)
            .expect("step after burst");
        assert_eq!(out2.particles.len(), 17);
        let rb2 = runner
            .read_compaction_state(device, queue)
            .expect("burst compaction readback");
        assert_eq!(rb2.alive_count(), 17, "burst slots join the alive list");
        assert_eq!(rb2.billboard_args, [102, 1, 0, 0]);
        assert!(rb2.args_consistent());
        assert_eq!(rb2.alive_indices, (0..17u32).collect::<Vec<_>>());
        assert!(rb2.trail_indices.windows(2).all(|w| w[0] < w[1]));
        for k in 0..4u32 {
            let p = out2.particles[13 + k as usize];
            assert!(p.is_alive(), "burst slot {} alive", 13 + k);
            assert_eq!(p.state_meta[1], 4242 + k * 977, "deterministic per-slot seed");
            assert!((p.color_size[0] - 0.2).abs() < 1e-6);
            assert_eq!(
                p.state_meta[0] & PARTICLE_FLAG_EMIT_TRAIL,
                PARTICLE_FLAG_EMIT_TRAIL
            );
            assert!(rb2.trail_indices.contains(&(13 + k)));
        }
        assert_ne!(
            out2.particles[13].pos_age, out2.particles[14].pos_age,
            "burst spread is deterministic but non-trivial"
        );

        // --- capacity overflow is rejected and leaves the resident state untouched ---
        let too_many = vec![AdvancedGpuParticle::dead(); 16];
        assert!(runner.append_resident_particles(device, queue, &too_many).is_err());
        assert_eq!(runner.resident_active_count(), 17);
        assert_eq!(runner.spawn_metrics().spawn_rejections, 1);
        assert_eq!(runner.residency_metrics().particle_state_uploads, 1);

        // --- input-embedded one-shot spawn/burst (unified frame path): deterministic ---
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        let mut bad_seed = sim.clone();
        bad_seed.resident_spawns = spawns.clone();
        assert!(
            runner_b.step_resident(device, queue, &bad_seed).is_err(),
            "spawn input on the seeding call is rejected"
        );
        let _ = runner_b
            .step_resident_with_readback(device, queue, &sim)
            .expect("seed b");
        let mut spawn_frame = sim.clone();
        spawn_frame.resident_spawns = spawns.clone();
        spawn_frame.resident_bursts = vec![burst];
        let out_b1 = runner_b
            .step_resident_with_readback(device, queue, &spawn_frame)
            .expect("embedded spawn+burst frame");
        assert_eq!(out_b1.particles.len(), 17);
        let rb_b1 = runner_b
            .read_compaction_state(device, queue)
            .expect("rb b1");
        assert_eq!(rb_b1.alive_count(), 17);
        assert_eq!(rb_b1.billboard_args, [102, 1, 0, 0]);
        assert_eq!(runner_b.spawn_metrics().spawn_slots_appended, 9);
        assert_eq!(runner_b.spawn_metrics().append_state_uploads, 1);
        assert_eq!(runner_b.spawn_metrics().burst_dispatches, 1);
        assert_eq!(runner_b.residency_metrics().particle_state_uploads, 1);
        let mut digests_b = vec![fnv_particles(&out_b1.particles)];
        let mut alive_b = vec![rb_b1.alive_count()];
        for _ in 0..3 {
            let out = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("step b");
            let rb = runner_b
                .read_compaction_state(device, queue)
                .expect("rb b");
            assert!(rb.args_consistent());
            digests_b.push(fnv_particles(&out.particles));
            alive_b.push(rb.alive_count());
        }

        // A second fresh runner following the same sequence produces identical digests.
        let mut runner_c = AdvancedParticlesGpuRunner::new(device, None);
        let _ = runner_c
            .step_resident_with_readback(device, queue, &sim)
            .expect("seed c");
        let out_c1 = runner_c
            .step_resident_with_readback(device, queue, &spawn_frame)
            .expect("embedded spawn+burst frame c");
        let mut digests_c = vec![fnv_particles(&out_c1.particles)];
        let mut alive_c = vec![runner_c
            .read_compaction_state(device, queue)
            .expect("rb c1")
            .alive_count()];
        for _ in 0..3 {
            let out = runner_c
                .step_resident_with_readback(device, queue, &sim)
                .expect("step c");
            let rb = runner_c
                .read_compaction_state(device, queue)
                .expect("rb c");
            digests_c.push(fnv_particles(&out.particles));
            alive_c.push(rb.alive_count());
        }
        assert_eq!(digests_b, digests_c, "two fresh runs: identical particle digests");
        assert_eq!(alive_b, alive_c, "two fresh runs: identical alive series");
        assert_eq!(runner_c.residency_metrics().particle_state_uploads, 1);
        assert_eq!(runner_c.residency_metrics().resident_seeds, 1);
    }

    /// Wave G G4e: the resident path accepts sub-emitters. Child events are expanded by the
    /// deterministic GPU passes in ascending parent-slot order (same order as the CPU oracle),
    /// the alive list / indirect args include the children, and only the seed uploads state.
    #[test]
    fn gpu_runner_resident_sub_emitter_matches_oracle_and_updates_alive_list() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 4 parents + 8 dead child-pool slots (the stateless oracle parity-test shape).
        let mut particles = vec![
            AdvancedGpuParticle::new(
                Vec3::new(-1.0, 0.05, 0.0),
                Vec3::new(0.5, -5.0, 0.0),
                2.0,
                [1.0, 0.5, 0.2],
                0.1,
                101,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(1.0, 0.05, 0.0),
                Vec3::new(-0.5, -5.0, 0.0),
                2.0,
                [0.2, 0.8, 1.0],
                0.1,
                202,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(0.0, 4.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                2.0,
                [0.8, 0.8, 0.8],
                0.1,
                303,
                true,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(0.5, 5.0, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
                2.0,
                [0.9, 0.9, 0.4],
                0.1,
                404,
                false,
            ),
        ];
        particles.resize(12, AdvancedGpuParticle::dead());

        let mut sim = AdvancedParticleSimInput::new(particles, 6);
        sim.dt = 1.0 / 60.0;
        sim.attractors = vec![ParticleAttractor3D::Sphere(GPUParticlesAttractorSphere3D {
            transform: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
            radius: 6.0,
            strength: 3.0,
            attenuation: 1.0,
            directionality: 0.25,
        })];
        sim.colliders = vec![ParticleCollider3D::Sphere(GPUParticlesCollisionSphere3D {
            transform: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            radius: 1.8,
            restitution: 0.65,
            friction: 0.1,
            action: ParticleCollisionAction::Bounce,
        })];
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnCollision,
            spawn_count: 3,
            inherit_velocity: 0.4,
            speed_spread: 2.5,
            child_lifetime: 0.75,
            child_radius: 0.04,
            child_color: [1.0, 0.8, 0.3],
            child_pool_offset: 4,
            child_pool_len: 8,
            max_generation: 1,
        });
        sim.resident_state = true;

        let steps = 4usize;
        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut resident_out = Vec::new();
        let mut alive_series = Vec::new();
        let mut alive_lists: Vec<Vec<u32>> = Vec::new();
        for step in 0..steps {
            let out = runner
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident sub-emitter step");
            let res = runner.residency_metrics();
            assert_eq!(res.particle_state_uploads, 1, "seed-only state upload step {step}");
            assert_eq!(res.trail_ring_uploads, 1);
            assert_eq!(res.counter_resets, 1);
            assert_eq!(res.resident_seeds, 1);
            assert_eq!(res.uniform_uploads, step as u64 + 1);
            let rb = runner
                .read_compaction_state(device, queue)
                .expect("sub-emitter compaction readback");
            assert!(rb.args_consistent(), "args consistent step {step}");
            assert_eq!(
                rb.alive_count(),
                out.particles.iter().filter(|p| p.is_alive()).count() as u32,
                "alive list matches particle state step {step}"
            );
            assert_eq!(rb.billboard_args[0], rb.alive_count() * 6);
            assert_eq!(rb.particle_slots, 12);
            alive_series.push(rb.alive_count());
            alive_lists.push(rb.alive_indices.clone());
            if step == 0 {
                // 2 collisions * 3 children: indices 0..6 of the child ring → slots 4..10.
                assert_eq!(out.queued_spawn_events, 2);
                assert_eq!(out.parent_collisions, 2);
                assert_eq!(out.spawned_children, 6);
                assert_eq!(out.next_child_cursor, 6);
                for slot in 4..10u32 {
                    assert!(rb.alive_indices.contains(&slot), "child slot {slot} in alive list");
                }
                assert_eq!(rb.alive_count(), 10, "4 parents + 6 children alive at step 1");
            }
            resident_out.push(out);
        }
        assert_eq!(
            runner.resident_children_spawned_total(),
            resident_out.last().unwrap().next_child_cursor
        );

        // CPU oracle iterated with the same initial state (particles + cursor carried forward):
        // event counts, child seeds and particle state must agree in ascending parent-slot order.
        let mut cpu_in = sim.clone();
        let mut max_pos_err = 0.0_f32;
        let mut max_vel_err = 0.0_f32;
        for (step, gpu_out) in resident_out.iter().enumerate() {
            let cpu_out = step_advanced_particles_cpu(&cpu_in);
            assert_eq!(gpu_out.queued_spawn_events, cpu_out.queued_spawn_events, "events {step}");
            assert_eq!(gpu_out.spawned_children, cpu_out.spawned_children, "children {step}");
            assert_eq!(gpu_out.parent_collisions, cpu_out.parent_collisions, "collisions {step}");
            assert_eq!(gpu_out.parent_deaths, cpu_out.parent_deaths, "deaths {step}");
            assert_eq!(gpu_out.next_child_cursor, cpu_out.next_child_cursor, "cursor {step}");
            for (g, c) in gpu_out.particles.iter().zip(cpu_out.particles.iter()) {
                assert_eq!(g.state_meta, c.state_meta, "state_meta parity step {step}");
                for k in 0..3 {
                    max_pos_err = max_pos_err.max((g.pos_age[k] - c.pos_age[k]).abs());
                    max_vel_err = max_vel_err.max((g.vel_life[k] - c.vel_life[k]).abs());
                }
            }
            cpu_in.particles = cpu_out.particles.clone();
            cpu_in.trail_ring = cpu_out.trail_ring.clone();
            cpu_in.child_cursor = cpu_out.next_child_cursor;
        }
        assert!(max_pos_err < 1e-3, "resident sub-emitter pos err {max_pos_err}");
        assert!(max_vel_err < 1e-2, "resident sub-emitter vel err {max_vel_err}");

        // A second fresh runner replaying the same 4 steps is bit-identical.
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        for (step, first) in resident_out.iter().enumerate() {
            let again = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident sub-emitter step b");
            assert_eq!(again.particles, first.particles, "step {step} deterministic");
            assert_eq!(again.next_child_cursor, first.next_child_cursor);
            assert_eq!(
                runner_b
                    .read_compaction_state(device, queue)
                    .expect("rb b")
                    .alive_indices,
                alive_lists[step],
                "step {step} deterministic alive list"
            );
        }
        assert_eq!(runner_b.residency_metrics().particle_state_uploads, 1);
        assert_eq!(runner_b.residency_metrics().resident_seeds, 1);
        assert!(alive_series[0] == 10);

        // Child pool outside the reserved resident capacity is rejected without a re-seed /
        // full-state upload and leaves the active count untouched.
        let active_before = runner.resident_active_count();
        let mut bad = sim.clone();
        bad.sub_emitter = Some(SubEmitterConfig {
            child_pool_offset: 8,
            child_pool_len: 8, // [8..16) > 12-slot resident capacity
            ..sim.sub_emitter.unwrap()
        });
        assert!(runner.step_resident_with_readback(device, queue, &bad).is_err());
        assert_eq!(runner.resident_active_count(), active_before);
        assert_eq!(runner.residency_metrics().particle_state_uploads, 1);
    }

    /// Wave G G4e: the child pool may sit in the reserved (not-yet-active) capacity; the seed
    /// grows the active range to cover it once, parents are `[0, child_pool_offset)`, the ring
    /// wraps across steps by the persistent cursor, and parent slots are never overwritten.
    #[test]
    fn gpu_runner_resident_sub_emitter_ring_wraps_in_reserved_capacity() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 6 parents that expire one per step (dt = 0.1, lifetimes 0.05 + 0.1*i), 2 children each;
        // capacity 10 = 6 parents + 4-slot child ring reserved behind the seed.
        let mut particles = Vec::new();
        for i in 0..6u32 {
            particles.push(AdvancedGpuParticle::new(
                Vec3::new(i as f32, 2.0, 0.0),
                Vec3::ZERO,
                0.05 + 0.1 * i as f32,
                [0.6, 0.3, 0.9],
                0.07,
                100 + i,
                false,
            ));
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 4);
        sim.dt = 0.1;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.resident_state = true;
        sim.resident_capacity = 10;
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnDeath,
            spawn_count: 2,
            inherit_velocity: 0.0,
            speed_spread: 1.0,
            child_lifetime: 5.0,
            child_radius: 0.05,
            child_color: [0.2, 1.0, 0.4],
            child_pool_offset: 6,
            child_pool_len: 4,
            max_generation: 1,
        });

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut per_step_children = Vec::new();
        let mut per_step_alive = Vec::new();
        let mut digests = Vec::new();
        for step in 0..6 {
            let out = runner
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident death sub-emitter step");
            if step == 0 {
                // Seed extended active to cover the reserved child pool, no upload of the pool.
                assert_eq!(runner.resident_active_count(), 10);
                assert_eq!(runner.resident_capacity(), 10);
                assert_eq!(runner.resident_remaining_capacity(), 0);
                assert_eq!(runner.residency_metrics().particle_state_bytes_uploaded, 10 * 64);
            }
            assert_eq!(runner.residency_metrics().particle_state_uploads, 1);
            assert_eq!(runner.residency_metrics().resident_seeds, 1);
            assert_eq!(out.queued_spawn_events, 1, "one parent expires per step {step}");
            assert_eq!(out.parent_deaths, 1);
            assert_eq!(out.spawned_children, 2);
            assert_eq!(out.next_child_cursor, 2 * (step as u32 + 1));
            let rb = runner
                .read_compaction_state(device, queue)
                .expect("ring compaction readback");
            assert!(rb.args_consistent());
            assert_eq!(rb.alive_count() as usize, out.particles.iter().filter(|p| p.is_alive()).count());
            assert!(rb.alive_indices.iter().all(|&i| i < 10));
            per_step_children.push(out.spawned_children);
            per_step_alive.push(rb.alive_count());
            digests.push(out.particles.clone());
            // Parent slots [0..6) always keep their authored seeds (never overwritten by children).
            for (i, p) in out.particles.iter().take(6).enumerate() {
                assert_eq!(p.state_meta[1], 100 + i as u32, "parent seed slot {i}");
            }
        }
        assert_eq!(per_step_children, vec![2, 2, 2, 2, 2, 2]);
        // 6 parents die one per step; children live 5 s and the ring holds 4, so the alive count
        // rises to 8 then follows 6 - step + 4 until only the 4 ring children remain.
        assert_eq!(per_step_alive, vec![7, 8, 7, 6, 5, 4]);
        assert_eq!(runner.resident_children_spawned_total(), 12);

        // Ring wrap: after 6 steps the alive children occupy slots 6..10 (cursor 12 → indices
        // 8..12 → slots 6..10), seeds follow 977-spacing per child.
        let last = digests.last().unwrap();
        for slot in 6..10usize {
            assert!(last[slot].is_alive(), "wrapped child slot {slot} alive");
        }

        // Two fresh runners: identical particle state at every checkpoint.
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        for (step, expected) in digests.iter().enumerate() {
            let again = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("ring step b");
            assert_eq!(&again.particles, expected, "ring wrap deterministic step {step}");
        }
        assert_eq!(runner.resident_active_count(), runner_b.resident_active_count());
        assert_eq!(
            runner.resident_children_spawned_total(),
            runner_b.resident_children_spawned_total()
        );

        // The reserved child ring occupies all remaining capacity → tail appends are rejected.
        let spill = vec![AdvancedGpuParticle::dead(); 1];
        assert!(runner.append_resident_particles(device, queue, &spill).is_err());
        assert_eq!(runner.resident_active_count(), 10);
    }

    /// Wave H G4h: generation-1 children emit on a later step and create generation-2
    /// grandchildren. `max_generation` stops the recursion, every step matches the stateless
    /// CPU oracle, and two fresh runners are bit-identical.
    #[test]
    fn gpu_runner_resident_sub_emitter_cascades_two_generations_with_oracle_parity() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 2 parents (generation 0), 8-slot child ring. dt = 0.1, parents die at step 1 and
        // spawn 2 children each (4 generation-1 children). Those live 0.2 s, so they die at
        // step 3 and spawn 2 grandchildren each (8 generation-2 children). Generation 2 is the
        // configured cap; their deaths at step 5 queue no events.
        let mut particles = vec![
            AdvancedGpuParticle::new(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::ZERO,
                0.1,
                [1.0, 0.4, 0.2],
                0.05,
                11,
                false,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::ZERO,
                0.1,
                [0.2, 0.4, 1.0],
                0.05,
                22,
                false,
            ),
        ];
        particles.resize(10, AdvancedGpuParticle::dead());
        let mut sim = AdvancedParticleSimInput::new(particles, 2);
        sim.dt = 0.1;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.resident_state = true;
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnDeath,
            spawn_count: 2,
            inherit_velocity: 0.0,
            speed_spread: 1.0,
            child_lifetime: 0.2,
            child_radius: 0.05,
            child_color: [0.2, 1.0, 0.4],
            child_pool_offset: 2,
            child_pool_len: 8,
            max_generation: 2,
        });

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut cpu_in = sim.clone();
        let mut saved_particles = Vec::new();
        let mut alive_by_generation = Vec::new();
        let mut events_series = Vec::new();
        let mut children_series = Vec::new();
        let mut cursor_series = Vec::new();
        let mut overflow_series = Vec::new();
        let mut deaths_series = Vec::new();
        for step in 0..5u32 {
            let out = runner
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident cascade step");
            let cpu_out = step_advanced_particles_cpu(&cpu_in);
            assert_eq!(out.queued_spawn_events, cpu_out.queued_spawn_events, "events step {step}");
            assert_eq!(out.spawned_children, cpu_out.spawned_children, "children step {step}");
            assert_eq!(out.parent_collisions, cpu_out.parent_collisions, "collisions step {step}");
            assert_eq!(out.parent_deaths, cpu_out.parent_deaths, "deaths step {step}");
            assert_eq!(out.overflow_children, cpu_out.overflow_children, "overflow step {step}");
            assert_eq!(out.next_child_cursor, cpu_out.next_child_cursor, "cursor step {step}");
            for (g, c) in out.particles.iter().zip(cpu_out.particles.iter()) {
                assert_eq!(g.state_meta, c.state_meta, "state_meta parity step {step}");
                for k in 0..3 {
                    assert!(
                        (g.pos_age[k] - c.pos_age[k]).abs() < 1e-3,
                        "pos parity step {step}"
                    );
                    assert!(
                        (g.vel_life[k] - c.vel_life[k]).abs() < 1e-2,
                        "vel parity step {step}"
                    );
                }
            }
            let mut generations = [0u32; 3];
            for p in &out.particles {
                if p.is_alive() {
                    let generation = p.generation() as usize;
                    assert!(generation < generations.len(), "generation {generation}");
                    generations[generation] += 1;
                }
            }
            alive_by_generation.push(generations);
            events_series.push(out.queued_spawn_events);
            children_series.push(out.spawned_children);
            cursor_series.push(out.next_child_cursor);
            overflow_series.push(out.overflow_children);
            deaths_series.push(out.parent_deaths);
            assert_eq!(runner.residency_metrics().particle_state_uploads, 1);
            assert_eq!(runner.residency_metrics().trail_ring_uploads, 1);
            assert_eq!(runner.residency_metrics().counter_resets, 1);
            assert_eq!(runner.residency_metrics().resident_seeds, 1);
            saved_particles.push(out.particles.clone());
            cpu_in.particles = cpu_out.particles.clone();
            cpu_in.trail_ring = cpu_out.trail_ring.clone();
            cpu_in.child_cursor = cpu_out.next_child_cursor;
        }
        assert_eq!(
            alive_by_generation,
            vec![[0, 4, 0], [0, 4, 0], [0, 0, 8], [0, 0, 8], [0, 0, 0]],
            "generation 0 -> 1 -> 2 alive counts"
        );
        assert_eq!(events_series, vec![2, 0, 4, 0, 0]);
        assert_eq!(children_series, vec![4, 0, 8, 0, 0]);
        assert_eq!(cursor_series, vec![4, 4, 12, 12, 12]);
        assert_eq!(overflow_series, vec![0, 0, 0, 0, 0]);
        assert_eq!(deaths_series, vec![2, 0, 4, 0, 8]);
        assert_eq!(runner.resident_children_spawned_total(), 12);

        // A second fresh runner replays the exact same state at every step.
        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        for (step, expected) in saved_particles.iter().enumerate() {
            let again = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("resident cascade step b");
            assert_eq!(&again.particles, expected, "cascade deterministic step {step}");
        }

        // Control: max_generation = 1 keeps the legacy single generation. Generation-1 children
        // dying at step 3 must NOT emit grandchildren.
        let mut single = sim.clone();
        single.sub_emitter.as_mut().unwrap().max_generation = 1;
        let mut runner_legacy = AdvancedParticlesGpuRunner::new(device, None);
        let mut legacy_children = Vec::new();
        let mut legacy_alive = Vec::new();
        for _ in 0..3 {
            let out = runner_legacy
                .step_resident_with_readback(device, queue, &single)
                .expect("legacy resident step");
            legacy_children.push(out.spawned_children);
            legacy_alive.push(out.particles.iter().filter(|p| p.is_alive()).count() as u32);
        }
        assert_eq!(legacy_children, vec![4, 0, 0], "max_generation=1 does not cascade");
        assert_eq!(legacy_alive, vec![4, 4, 0]);
    }

    /// Wave H G4h: a single step that would wrap more children than the ring holds is capped to
    /// `child_pool_len` (overflow counted, no two writes to one slot), deterministic across
    /// runners, in parity with the CPU oracle, and bad generation / overflowing spawn configs
    /// are rejected before any state mutation.
    #[test]
    fn gpu_runner_resident_sub_emitter_cascade_caps_per_step_children() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        // 2 parents die at step 1, spawn_count 4 into a 4-slot ring: 8 attempted, 4 budgeted.
        // The 4 generation-1 children die at step 3: 16 attempted, 4 budgeted, 12 overflow.
        let mut particles = vec![
            AdvancedGpuParticle::new(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::ZERO,
                0.1,
                [1.0, 0.4, 0.2],
                0.05,
                11,
                false,
            ),
            AdvancedGpuParticle::new(
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::ZERO,
                0.1,
                [0.2, 0.4, 1.0],
                0.05,
                22,
                false,
            ),
        ];
        particles.resize(6, AdvancedGpuParticle::dead());
        let mut sim = AdvancedParticleSimInput::new(particles, 2);
        sim.dt = 0.1;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.resident_state = true;
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnDeath,
            spawn_count: 4,
            inherit_velocity: 0.0,
            speed_spread: 1.0,
            child_lifetime: 0.15,
            child_radius: 0.05,
            child_color: [0.3, 0.9, 0.7],
            child_pool_offset: 2,
            child_pool_len: 4,
            max_generation: 2,
        });

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut cpu_in = sim.clone();
        let mut events_series = Vec::new();
        let mut children_series = Vec::new();
        let mut overflow_series = Vec::new();
        let mut cursor_series = Vec::new();
        let mut saved_particles = Vec::new();
        for step in 0..5u32 {
            let out = runner
                .step_resident_with_readback(device, queue, &sim)
                .expect("cascade capacity step");
            let cpu_out = step_advanced_particles_cpu(&cpu_in);
            assert_eq!(out.queued_spawn_events, cpu_out.queued_spawn_events, "events step {step}");
            assert_eq!(out.spawned_children, cpu_out.spawned_children, "children step {step}");
            assert_eq!(out.overflow_children, cpu_out.overflow_children, "overflow step {step}");
            assert_eq!(out.next_child_cursor, cpu_out.next_child_cursor, "cursor step {step}");
            assert!(
                out.spawned_children + out.overflow_children
                    == out.queued_spawn_events * 4,
                "attempted children are budget + overflow step {step}"
            );
            assert!(
                out.spawned_children <= 4,
                "per-step children never exceed the child ring {step}"
            );
            for (g, c) in out.particles.iter().zip(cpu_out.particles.iter()) {
                assert_eq!(g.state_meta, c.state_meta, "state_meta parity step {step}");
            }
            assert!(out
                .particles
                .iter()
                .filter(|p| p.is_alive())
                .all(|p| p.generation() <= 2));
            events_series.push(out.queued_spawn_events);
            children_series.push(out.spawned_children);
            overflow_series.push(out.overflow_children);
            cursor_series.push(out.next_child_cursor);
            saved_particles.push(out.particles.clone());
            cpu_in.particles = cpu_out.particles.clone();
            cpu_in.trail_ring = cpu_out.trail_ring.clone();
            cpu_in.child_cursor = cpu_out.next_child_cursor;
        }
        assert_eq!(events_series, vec![2, 0, 4, 0, 0]);
        assert_eq!(children_series, vec![4, 0, 4, 0, 0]);
        assert_eq!(overflow_series, vec![4, 0, 12, 0, 0]);
        assert_eq!(cursor_series, vec![4, 4, 8, 8, 8]);
        assert_eq!(runner.residency_metrics().particle_state_uploads, 1);

        let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
        for (step, expected) in saved_particles.iter().enumerate() {
            let again = runner_b
                .step_resident_with_readback(device, queue, &sim)
                .expect("cascade capacity step b");
            assert_eq!(&again.particles, expected, "capacity-capped deterministic step {step}");
        }

        // Bad configuration is rejected before any state mutation / upload.
        let active_before = runner.resident_active_count();
        let uploads_before = runner.residency_metrics().particle_state_uploads;
        let mut bad_generation = sim.clone();
        bad_generation.sub_emitter.as_mut().unwrap().max_generation =
            MAX_SUB_EMITTER_GENERATION + 1;
        assert!(
            runner
                .step_resident_with_readback(device, queue, &bad_generation)
                .is_err(),
            "max_generation above the 24-bit field is rejected"
        );
        let mut bad_spawn = sim.clone();
        bad_spawn.sub_emitter.as_mut().unwrap().spawn_count = u32::MAX;
        assert!(
            runner
                .step_resident_with_readback(device, queue, &bad_spawn)
                .is_err(),
            "capacity * spawn_count overflow is rejected"
        );
        assert_eq!(runner.resident_active_count(), active_before);
        assert_eq!(runner.residency_metrics().particle_state_uploads, uploads_before);
    }

    /// Wave H G4h: the stateless GPU oracle (`run_with_readback`, atomic event queue) and the CPU
    /// oracle agree for a cascaded sub-emitter when there is one event per step. spawn_count = 1
    /// into a 4-slot ring keeps the atomic ordering unambiguous.
    #[test]
    fn wgsl_stateless_oracle_matches_cpu_for_cascaded_sub_emitters() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        let mut particles = vec![AdvancedGpuParticle::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::ZERO,
            0.1,
            [1.0, 0.4, 0.2],
            0.05,
            11,
            false,
        )];
        particles.resize(5, AdvancedGpuParticle::dead());
        let mut sim = AdvancedParticleSimInput::new(particles, 2);
        sim.dt = 0.1;
        sim.gravity = Vec3::ZERO;
        sim.damping = 0.0;
        sim.sub_emitter = Some(SubEmitterConfig {
            trigger: SubEmitterTrigger::OnDeath,
            spawn_count: 1,
            inherit_velocity: 0.0,
            speed_spread: 1.0,
            child_lifetime: 0.2,
            child_radius: 0.05,
            child_color: [0.2, 1.0, 0.4],
            child_pool_offset: 1,
            child_pool_len: 4,
            max_generation: 2,
        });

        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut stateless_in = sim.clone();
        let mut alive_generation_series = Vec::new();
        let mut events_series = Vec::new();
        let mut children_series = Vec::new();
        let mut cursor_series = Vec::new();
        for step in 0..5u32 {
            let cpu_out = step_advanced_particles_cpu(&stateless_in);
            let gpu_out = runner
                .run_with_readback(device, queue, &stateless_in)
                .expect("stateless cascade step");
            assert!(gpu_out.used_hardware_gpu);
            assert_eq!(gpu_out.queued_spawn_events, cpu_out.queued_spawn_events, "events step {step}");
            assert_eq!(gpu_out.spawned_children, cpu_out.spawned_children, "children step {step}");
            assert_eq!(gpu_out.overflow_children, cpu_out.overflow_children, "overflow step {step}");
            assert_eq!(gpu_out.parent_deaths, cpu_out.parent_deaths, "deaths step {step}");
            assert_eq!(gpu_out.next_child_cursor, cpu_out.next_child_cursor, "cursor step {step}");
            for (g, c) in gpu_out.particles.iter().zip(cpu_out.particles.iter()) {
                assert_eq!(g.state_meta, c.state_meta, "state_meta parity step {step}");
                for k in 0..3 {
                    assert!(
                        (g.pos_age[k] - c.pos_age[k]).abs() < 1e-3,
                        "pos parity step {step}"
                    );
                    assert!(
                        (g.vel_life[k] - c.vel_life[k]).abs() < 1e-2,
                        "vel parity step {step}"
                    );
                }
            }
            let alive_generations: Vec<u32> = gpu_out
                .particles
                .iter()
                .filter(|p| p.is_alive())
                .map(|p| p.generation())
                .collect();
            alive_generation_series.push(alive_generations);
            events_series.push(gpu_out.queued_spawn_events);
            children_series.push(gpu_out.spawned_children);
            cursor_series.push(gpu_out.next_child_cursor);
            stateless_in.particles = cpu_out.particles.clone();
            stateless_in.trail_ring = cpu_out.trail_ring.clone();
            stateless_in.child_cursor = cpu_out.next_child_cursor;
        }
        assert_eq!(
            alive_generation_series,
            vec![vec![1], vec![1], vec![2], vec![2], Vec::<u32>::new()]
        );
        assert_eq!(events_series, vec![1, 0, 1, 0, 0]);
        assert_eq!(children_series, vec![1, 0, 1, 0, 0]);
        assert_eq!(cursor_series, vec![1, 1, 2, 2, 2]);
    }
}

// ============================================================================
// 4. VectorVM-lite SIMD/WGSL Bytecode Evaluator (#064)
// ============================================================================

/// Particle attribute register source/destination for [`VectorVmOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VectorVmAttr {
    PosX = 0,
    PosY = 1,
    PosZ = 2,
    Age = 3,
    VelX = 4,
    VelY = 5,
    VelZ = 6,
    Life = 7,
    Size = 8,
    Dt = 9,
    Time = 10,
    SeedUnit = 11,
}

/// High-level register bytecode operation for Niagara-style spawn/update graphs (`#064`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VectorVmOp {
    LoadConst(u8, f32),
    LoadAttr(u8, VectorVmAttr),
    StoreAttr(VectorVmAttr, u8),
    Add(u8, u8, u8),
    Sub(u8, u8, u8),
    Mul(u8, u8, u8),
    Div(u8, u8, u8),
    Mad(u8, u8, u8, u8),
    Sin(u8, u8),
    Cos(u8, u8),
    Sqrt(u8, u8),
    Abs(u8, u8),
    Clamp(u8, u8, f32),
    Lerp(u8, u8, u8, u8),
    CurlNoiseY(u8, u8, u8, u8),
    Halt,
}

/// Packed 16-byte GPU bytecode instruction for [`WGSL_VECTOR_VM_EVAL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVectorVmInstr {
    pub opcode: u32,
    /// Packed `[dst, src_a, src_b, src_c]` bytes.
    pub regs: u32,
    pub aux: u32,
    pub imm: f32,
}

const _: () = assert!(std::mem::size_of::<GpuVectorVmInstr>() == 16);

#[inline]
const fn pack_regs(dst: u8, a: u8, b: u8, c: u8) -> u32 {
    (dst as u32 & 0xF)
        | ((a as u32 & 0xF) << 8)
        | ((b as u32 & 0xF) << 16)
        | ((c as u32 & 0xF) << 24)
}

/// Compiled VectorVM-lite program supporting SIMD-friendly CPU batch execution and WGSL compute.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorVmProgram {
    pub ops: Vec<VectorVmOp>,
}

impl VectorVmProgram {
    #[must_use]
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn push(&mut self, op: VectorVmOp) {
        self.ops.push(op);
    }

    /// Compile into 16-byte GPU bytecode instructions.
    #[must_use]
    pub fn compile_gpu(&self) -> Vec<GpuVectorVmInstr> {
        self.ops
            .iter()
            .map(|&op| match op {
                VectorVmOp::LoadConst(d, v) => GpuVectorVmInstr {
                    opcode: 1,
                    regs: pack_regs(d, 0, 0, 0),
                    aux: 0,
                    imm: v,
                },
                VectorVmOp::LoadAttr(d, a) => GpuVectorVmInstr {
                    opcode: 2,
                    regs: pack_regs(d, 0, 0, 0),
                    aux: a as u32,
                    imm: 0.0,
                },
                VectorVmOp::StoreAttr(a, s) => GpuVectorVmInstr {
                    opcode: 3,
                    regs: pack_regs(0, s, 0, 0),
                    aux: a as u32,
                    imm: 0.0,
                },
                VectorVmOp::Add(d, a, b) => GpuVectorVmInstr {
                    opcode: 4,
                    regs: pack_regs(d, a, b, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Sub(d, a, b) => GpuVectorVmInstr {
                    opcode: 5,
                    regs: pack_regs(d, a, b, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Mul(d, a, b) => GpuVectorVmInstr {
                    opcode: 6,
                    regs: pack_regs(d, a, b, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Div(d, a, b) => GpuVectorVmInstr {
                    opcode: 7,
                    regs: pack_regs(d, a, b, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Mad(d, a, b, c) => GpuVectorVmInstr {
                    opcode: 8,
                    regs: pack_regs(d, a, b, c),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Sin(d, a) => GpuVectorVmInstr {
                    opcode: 9,
                    regs: pack_regs(d, a, 0, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Cos(d, a) => GpuVectorVmInstr {
                    opcode: 10,
                    regs: pack_regs(d, a, 0, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Sqrt(d, a) => GpuVectorVmInstr {
                    opcode: 11,
                    regs: pack_regs(d, a, 0, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Abs(d, a) => GpuVectorVmInstr {
                    opcode: 12,
                    regs: pack_regs(d, a, 0, 0),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Clamp(d, a, max_v) => GpuVectorVmInstr {
                    opcode: 13,
                    regs: pack_regs(d, a, 0, 0),
                    aux: 0,
                    imm: max_v,
                },
                VectorVmOp::Lerp(d, a, b, t) => GpuVectorVmInstr {
                    opcode: 14,
                    regs: pack_regs(d, a, b, t),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::CurlNoiseY(d, px, py, pz) => GpuVectorVmInstr {
                    opcode: 15,
                    regs: pack_regs(d, px, py, pz),
                    aux: 0,
                    imm: 0.0,
                },
                VectorVmOp::Halt => GpuVectorVmInstr {
                    opcode: 0,
                    regs: 0,
                    aux: 0,
                    imm: 0.0,
                },
            })
            .collect()
    }

    /// Evaluate the VectorVM bytecode in 8-wide SIMD-friendly particle batches on CPU.
    pub fn eval_cpu_batch(&self, particles: &mut [AdvancedGpuParticle], dt: f32, time_s: f32) {
        let mut regs = [[0.0_f32; 16]; 8];
        for chunk in particles.chunks_mut(8) {
            for (lane, p) in chunk.iter_mut().enumerate() {
                if (p.state_meta[0] & PARTICLE_FLAG_ALIVE) == 0 {
                    continue;
                }
                let r = &mut regs[lane];
                r.fill(0.0);
                for &op in &self.ops {
                    match op {
                        VectorVmOp::Halt => break,
                        VectorVmOp::LoadConst(d, v) => r[(d & 0xF) as usize] = v,
                        VectorVmOp::LoadAttr(d, attr) => {
                            r[(d & 0xF) as usize] = match attr {
                                VectorVmAttr::PosX => p.pos_age[0],
                                VectorVmAttr::PosY => p.pos_age[1],
                                VectorVmAttr::PosZ => p.pos_age[2],
                                VectorVmAttr::Age => p.pos_age[3],
                                VectorVmAttr::VelX => p.vel_life[0],
                                VectorVmAttr::VelY => p.vel_life[1],
                                VectorVmAttr::VelZ => p.vel_life[2],
                                VectorVmAttr::Life => p.vel_life[3],
                                VectorVmAttr::Size => p.color_size[3],
                                VectorVmAttr::Dt => dt,
                                VectorVmAttr::Time => time_s,
                                VectorVmAttr::SeedUnit => hash_u32_unit(p.state_meta[1]),
                            };
                        }
                        VectorVmOp::StoreAttr(attr, s) => {
                            let v = r[(s & 0xF) as usize];
                            match attr {
                                VectorVmAttr::PosX => p.pos_age[0] = v,
                                VectorVmAttr::PosY => p.pos_age[1] = v,
                                VectorVmAttr::PosZ => p.pos_age[2] = v,
                                VectorVmAttr::Age => p.pos_age[3] = v,
                                VectorVmAttr::VelX => p.vel_life[0] = v,
                                VectorVmAttr::VelY => p.vel_life[1] = v,
                                VectorVmAttr::VelZ => p.vel_life[2] = v,
                                VectorVmAttr::Life => p.vel_life[3] = v,
                                VectorVmAttr::Size => p.color_size[3] = v,
                                VectorVmAttr::Dt | VectorVmAttr::Time | VectorVmAttr::SeedUnit => {}
                            }
                        }
                        VectorVmOp::Add(d, a, b) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize] + r[(b & 0xF) as usize];
                        }
                        VectorVmOp::Sub(d, a, b) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize] - r[(b & 0xF) as usize];
                        }
                        VectorVmOp::Mul(d, a, b) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize] * r[(b & 0xF) as usize];
                        }
                        VectorVmOp::Div(d, a, b) => {
                            let denom = r[(b & 0xF) as usize];
                            r[(d & 0xF) as usize] = if denom.abs() > 1e-6 {
                                r[(a & 0xF) as usize] / denom
                            } else {
                                0.0
                            };
                        }
                        VectorVmOp::Mad(d, a, b, c) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize] * r[(b & 0xF) as usize]
                                + r[(c & 0xF) as usize];
                        }
                        VectorVmOp::Sin(d, a) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize].sin();
                        }
                        VectorVmOp::Cos(d, a) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize].cos();
                        }
                        VectorVmOp::Sqrt(d, a) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize].max(0.0).sqrt();
                        }
                        VectorVmOp::Abs(d, a) => {
                            r[(d & 0xF) as usize] = r[(a & 0xF) as usize].abs();
                        }
                        VectorVmOp::Clamp(d, a, max_v) => {
                            r[(d & 0xF) as usize] =
                                r[(a & 0xF) as usize].clamp(0.0, max_v.max(0.0));
                        }
                        VectorVmOp::Lerp(d, a, b, t) => {
                            let va = r[(a & 0xF) as usize];
                            let vb = r[(b & 0xF) as usize];
                            let vt = r[(t & 0xF) as usize];
                            r[(d & 0xF) as usize] = va + (vb - va) * vt;
                        }
                        VectorVmOp::CurlNoiseY(d, px, py, pz) => {
                            let x = r[(px & 0xF) as usize];
                            let y = r[(py & 0xF) as usize];
                            let z = r[(pz & 0xF) as usize];
                            r[(d & 0xF) as usize] = -z.sin() - x.cos() + 0.1 * y.cos();
                        }
                    }
                }
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct VectorVmUniforms {
    dt: f32,
    time_s: f32,
    particle_count: u32,
    instr_count: u32,
}

/// WGSL compute shader executing [`VectorVmProgram`] register bytecode on GPU (`#064`).
pub const WGSL_VECTOR_VM_EVAL: &str = r#"
struct VectorVmUniforms {
    dt: f32,
    time_s: f32,
    particle_count: u32,
    instr_count: u32,
};

struct GpuVectorVmInstr {
    opcode: u32,
    regs: u32,
    aux: u32,
    imm: f32,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: VectorVmUniforms;
@group(0) @binding(1) var<storage, read> instrs: array<GpuVectorVmInstr>;
@group(0) @binding(2) var<storage, read_write> particles: array<AdvancedGpuParticle>;

fn hash_u32_unit(seed_in: u32) -> f32 {
    var seed = seed_in * 747796405u + 2891336453u;
    seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    seed = seed ^ (seed >> 22u);
    return f32(seed >> 8u) / 16777216.0;
}

@compute @workgroup_size(64, 1, 1)
fn cs_vector_vm_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pi = gid.x;
    if pi >= u.particle_count {
        return;
    }
    var p = particles[pi];
    if (p.state_meta.x & 1u) == 0u {
        return;
    }

    var r: array<f32, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        r[k] = 0.0;
    }

    let n = u.instr_count;
    for (var ip = 0u; ip < n; ip = ip + 1u) {
        let ins = instrs[ip];
        if ins.opcode == 0u {
            break;
        }
        let d = ins.regs & 15u;
        let a = (ins.regs >> 8u) & 15u;
        let b = (ins.regs >> 16u) & 15u;
        let c = (ins.regs >> 24u) & 15u;

        if ins.opcode == 1u {
            r[d] = ins.imm;
        } else if ins.opcode == 2u {
            if ins.aux == 0u { r[d] = p.pos_age.x; }
            else if ins.aux == 1u { r[d] = p.pos_age.y; }
            else if ins.aux == 2u { r[d] = p.pos_age.z; }
            else if ins.aux == 3u { r[d] = p.pos_age.w; }
            else if ins.aux == 4u { r[d] = p.vel_life.x; }
            else if ins.aux == 5u { r[d] = p.vel_life.y; }
            else if ins.aux == 6u { r[d] = p.vel_life.z; }
            else if ins.aux == 7u { r[d] = p.vel_life.w; }
            else if ins.aux == 8u { r[d] = p.color_size.w; }
            else if ins.aux == 9u { r[d] = u.dt; }
            else if ins.aux == 10u { r[d] = u.time_s; }
            else if ins.aux == 11u { r[d] = hash_u32_unit(p.state_meta.y); }
        } else if ins.opcode == 3u {
            let v = r[a];
            if ins.aux == 0u { p.pos_age.x = v; }
            else if ins.aux == 1u { p.pos_age.y = v; }
            else if ins.aux == 2u { p.pos_age.z = v; }
            else if ins.aux == 3u { p.pos_age.w = v; }
            else if ins.aux == 4u { p.vel_life.x = v; }
            else if ins.aux == 5u { p.vel_life.y = v; }
            else if ins.aux == 6u { p.vel_life.z = v; }
            else if ins.aux == 7u { p.vel_life.w = v; }
            else if ins.aux == 8u { p.color_size.w = v; }
        } else if ins.opcode == 4u {
            r[d] = r[a] + r[b];
        } else if ins.opcode == 5u {
            r[d] = r[a] - r[b];
        } else if ins.opcode == 6u {
            r[d] = r[a] * r[b];
        } else if ins.opcode == 7u {
            r[d] = select(0.0, r[a] / r[b], abs(r[b]) > 1e-6);
        } else if ins.opcode == 8u {
            r[d] = r[a] * r[b] + r[c];
        } else if ins.opcode == 9u {
            r[d] = sin(r[a]);
        } else if ins.opcode == 10u {
            r[d] = cos(r[a]);
        } else if ins.opcode == 11u {
            r[d] = sqrt(max(r[a], 0.0));
        } else if ins.opcode == 12u {
            r[d] = abs(r[a]);
        } else if ins.opcode == 13u {
            r[d] = clamp(r[a], 0.0, max(ins.imm, 0.0));
        } else if ins.opcode == 14u {
            r[d] = mix(r[a], r[b], r[c]);
        } else if ins.opcode == 15u {
            r[d] = -sin(r[c]) - cos(r[a]) + 0.1 * cos(r[b]);
        }
    }

    particles[pi] = p;
}
"#;

/// Execute a [`VectorVmProgram`] on GPU via [`WGSL_VECTOR_VM_EVAL`] (falling back to CPU when headless).
pub fn eval_vector_vm_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    program: &VectorVmProgram,
    particles: &mut [AdvancedGpuParticle],
    dt: f32,
    time_s: f32,
    readback: bool,
) -> Result<bool, RenderHardwareError> {
    if particles.is_empty() || program.ops.is_empty() {
        return Ok(false);
    }
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        program.eval_cpu_batch(particles, dt, time_s);
        return Ok(false);
    };

    let instrs = program.compile_gpu();
    let u = VectorVmUniforms {
        dt,
        time_s,
        particle_count: particles.len() as u32,
        instr_count: instrs.len() as u32,
    };

    use ComputeBinding as B;
    let bgl = create_compute_bgl(
        device,
        "vector_vm_bgl",
        &[B::Uniform, B::StorageRo, B::StorageRw],
    );
    let pipe = create_compute_pipelines(
        device,
        "wgsl_vector_vm_eval",
        WGSL_VECTOR_VM_EVAL,
        &bgl,
        &["cs_vector_vm_eval"],
        None,
    )
    .pop()
    .expect("cs_vector_vm_eval");

    let mut pool = GpuBufferPool::new();
    let p_bytes = std::mem::size_of_val(particles) as u64;
    pool.write_pod(device, queue, "vm_u", &u, wgpu::BufferUsages::UNIFORM);
    pool.write_slice(device, queue, "vm_i", &instrs, wgpu::BufferUsages::STORAGE);
    pool.write_slice(
        device,
        queue,
        "vm_p",
        particles,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let _ = pool.ensure_buffer_bind_group(device, "vm_bg", &bgl, &["vm_u", "vm_i", "vm_p"]);

    let mut enc = ComputeEncoderHelper::new(device, "vector_vm_enc");
    enc.dispatch(
        "cs_vector_vm_eval",
        &pipe,
        pool.bind_group("vm_bg"),
        [(particles.len() as u32).div_ceil(64), 1, 1],
    );
    if readback {
        pool.ensure_readback(device, "vm_rb", p_bytes.max(16));
        enc.copy_buf(pool.buffer("vm_p"), pool.buffer("vm_rb"), p_bytes);
    }
    enc.submit(queue);

    if readback {
        let rb = pool.buffer("vm_rb");
        map_and_wait_read_buffers(device, &[rb])?;
        let mut out_vec = Vec::with_capacity(particles.len());
        copy_mapped_pod_into(rb, particles.len(), &mut out_vec)?;
        particles.copy_from_slice(&out_vec);
    }
    Ok(true)
}

// ============================================================================
// 5. NiagaraNanite Meshlet Particle Cluster Emitter (#063)
// ============================================================================

/// 64-byte GPU meshlet particle (leaves, pine cones, bark splinters, snow clumps) (`#063`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct NiagaraNaniteMeshletParticle {
    pub pos_age: [f32; 4],
    pub vel_life: [f32; 4],
    /// `xyz` = axis-angle spin rate (rad/s), `w` = uniform scale.
    pub rot_scale: [f32; 4],
    /// `[meshlet_id, lod_bias, tint_rgba8, flags]`.
    pub meshlet_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<NiagaraNaniteMeshletParticle>() == 64);

impl NiagaraNaniteMeshletParticle {
    #[must_use]
    pub const fn new(
        position: Vec3,
        velocity: Vec3,
        scale: f32,
        meshlet_id: u32,
        tint_rgba8: u32,
    ) -> Self {
        Self {
            pos_age: [position.x, position.y, position.z, 0.0],
            vel_life: [velocity.x, velocity.y, velocity.z, 4.0],
            rot_scale: [1.5, 2.2, 0.8, scale],
            meshlet_meta: [meshlet_id, 0, tint_rgba8, PARTICLE_FLAG_ALIVE],
        }
    }
}

/// 64-byte indirect instanced meshlet draw record emitted by [`WGSL_NIAGARA_NANITE_CLUSTER`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMeshletParticleDraw {
    pub model_row0: [f32; 4],
    pub model_row1: [f32; 4],
    pub model_row2: [f32; 4],
    /// `[meshlet_id, tint_rgba8, lod_tier, particle_idx]`.
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMeshletParticleDraw>() == 64);

/// 20-byte `DrawIndexedIndirectArgs` for Nanite meshlet particle clusters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct NiagaraNaniteIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

/// Configuration for [`step_niagara_nanite_cluster_gpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NiagaraNaniteClusterConfig {
    pub camera_pos: Vec3,
    pub max_distance_m: f32,
    pub gravity_y: f32,
    pub floor_y: f32,
    pub meshlet_index_count: u32,
}

impl Default for NiagaraNaniteClusterConfig {
    fn default() -> Self {
        Self {
            camera_pos: Vec3::new(0.0, 2.0, 8.0),
            max_distance_m: 250.0,
            gravity_y: -9.81,
            floor_y: 0.0,
            meshlet_index_count: 192,
        }
    }
}

/// Output of [`step_niagara_nanite_cluster_gpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct NiagaraNaniteStepOutput {
    pub draws: Vec<GpuMeshletParticleDraw>,
    pub indirect_args: NiagaraNaniteIndirectArgs,
    pub visible_count: u32,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct NiagaraNaniteUniforms {
    cam_and_max_dist: [f32; 4],
    physics: [f32; 4],
    counts: [u32; 4],
}

/// WGSL compute shader advancing meshlet particle clusters, distance culling, assigning LODs,
/// and compacting `GpuMeshletParticleDraw` + `DrawIndexedIndirectArgs` (`#063`).
pub const WGSL_NIAGARA_NANITE_CLUSTER: &str = r#"
struct NiagaraNaniteUniforms {
    cam_and_max_dist: vec4<f32>,
    physics: vec4<f32>,
    counts: vec4<u32>,
};

struct NiagaraNaniteMeshletParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    rot_scale: vec4<f32>,
    meshlet_meta: vec4<u32>,
};

struct GpuMeshletParticleDraw {
    model_row0: vec4<f32>,
    model_row1: vec4<f32>,
    model_row2: vec4<f32>,
    draw_meta: vec4<u32>,
};

struct NiagaraNaniteIndirectAtomic {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: NiagaraNaniteUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<NiagaraNaniteMeshletParticle>;
@group(0) @binding(2) var<storage, read_write> draws: array<GpuMeshletParticleDraw>;
@group(0) @binding(3) var<storage, read_write> indirect: NiagaraNaniteIndirectAtomic;

@compute @workgroup_size(64, 1, 1)
fn cs_niagara_nanite_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts.x {
        return;
    }
    var p = particles[idx];
    if (p.meshlet_meta.w & 1u) == 0u || p.pos_age.w >= p.vel_life.w {
        return;
    }

    let dt = u.physics.x;
    let new_age = p.pos_age.w + dt;
    if new_age >= p.vel_life.w {
        p.pos_age.w = p.vel_life.w;
        p.meshlet_meta.w = p.meshlet_meta.w & (~1u);
        particles[idx] = p;
        return;
    }

    var pos = p.pos_age.xyz;
    var vel = p.vel_life.xyz;
    vel.y += u.physics.y * dt;
    pos += vel * dt;
    if pos.y < u.physics.z {
        pos.y = u.physics.z;
        if vel.y < 0.0 {
            vel.y = -vel.y * 0.35;
            vel.x *= 0.7;
            vel.z *= 0.7;
        }
    }

    p.pos_age = vec4<f32>(pos, new_age);
    p.vel_life = vec4<f32>(vel, p.vel_life.w);
    particles[idx] = p;

    let dist = distance(pos, u.cam_and_max_dist.xyz);
    if dist > u.cam_and_max_dist.w {
        return;
    }

    let lod = select(select(0u, 1u, dist > 35.0), 2u, dist > 110.0) + p.meshlet_meta.y;
    let angle = new_age * length(p.rot_scale.xyz);
    let c = cos(angle) * p.rot_scale.w;
    let s = sin(angle) * p.rot_scale.w;

    let slot = atomicAdd(&indirect.instance_count, 1u);
    draws[slot] = GpuMeshletParticleDraw(
        vec4<f32>(c, 0.0, s, pos.x),
        vec4<f32>(0.0, p.rot_scale.w, 0.0, pos.y),
        vec4<f32>(-s, 0.0, c, pos.z),
        vec4<u32>(p.meshlet_meta.x, p.meshlet_meta.z, lod, idx)
    );
}
"#;

/// Step a [`NiagaraNaniteMeshletParticle`] cluster emitter on GPU (or CPU fallback).
pub fn step_niagara_nanite_cluster_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    particles: &mut [NiagaraNaniteMeshletParticle],
    cfg: &NiagaraNaniteClusterConfig,
    dt: f32,
    readback: bool,
) -> Result<NiagaraNaniteStepOutput, RenderHardwareError> {
    if particles.is_empty() {
        return Ok(NiagaraNaniteStepOutput {
            draws: Vec::new(),
            indirect_args: NiagaraNaniteIndirectArgs {
                index_count: cfg.meshlet_index_count,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            },
            visible_count: 0,
            used_hardware_gpu: false,
        });
    }

    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        let mut draws = Vec::new();
        for (idx, p) in particles.iter_mut().enumerate() {
            if (p.meshlet_meta[3] & PARTICLE_FLAG_ALIVE) == 0 || p.pos_age[3] >= p.vel_life[3] {
                continue;
            }
            let new_age = p.pos_age[3] + dt.max(0.0);
            if new_age >= p.vel_life[3] {
                p.pos_age[3] = p.vel_life[3];
                p.meshlet_meta[3] &= !PARTICLE_FLAG_ALIVE;
                continue;
            }
            let mut pos = Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]);
            let mut vel = Vec3::new(p.vel_life[0], p.vel_life[1], p.vel_life[2]);
            vel.y += cfg.gravity_y * dt.max(0.0);
            pos += vel * dt.max(0.0);
            if pos.y < cfg.floor_y {
                pos.y = cfg.floor_y;
                if vel.y < 0.0 {
                    vel.y = -vel.y * 0.35;
                    vel.x *= 0.7;
                    vel.z *= 0.7;
                }
            }
            p.pos_age = [pos.x, pos.y, pos.z, new_age];
            p.vel_life = [vel.x, vel.y, vel.z, p.vel_life[3]];
            let dist = pos.distance(cfg.camera_pos);
            if dist <= cfg.max_distance_m {
                let lod = if dist > 110.0 {
                    2
                } else if dist > 35.0 {
                    1
                } else {
                    0
                } + p.meshlet_meta[1];
                let angle = new_age * Vec3::from_slice(&p.rot_scale[..3]).length();
                let c = angle.cos() * p.rot_scale[3];
                let s = angle.sin() * p.rot_scale[3];
                draws.push(GpuMeshletParticleDraw {
                    model_row0: [c, 0.0, s, pos.x],
                    model_row1: [0.0, p.rot_scale[3], 0.0, pos.y],
                    model_row2: [-s, 0.0, c, pos.z],
                    meta: [p.meshlet_meta[0], p.meshlet_meta[2], lod, idx as u32],
                });
            }
        }
        let visible_count = draws.len() as u32;
        return Ok(NiagaraNaniteStepOutput {
            draws,
            indirect_args: NiagaraNaniteIndirectArgs {
                index_count: cfg.meshlet_index_count,
                instance_count: visible_count,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            },
            visible_count,
            used_hardware_gpu: false,
        });
    };

    let u = NiagaraNaniteUniforms {
        cam_and_max_dist: [
            cfg.camera_pos.x,
            cfg.camera_pos.y,
            cfg.camera_pos.z,
            cfg.max_distance_m.max(1.0),
        ],
        physics: [dt.max(0.0), cfg.gravity_y, cfg.floor_y, 0.0],
        counts: [particles.len() as u32, 0, 0, 0],
    };
    let init_ind = NiagaraNaniteIndirectArgs {
        index_count: cfg.meshlet_index_count,
        instance_count: 0,
        first_index: 0,
        base_vertex: 0,
        first_instance: 0,
    };

    use ComputeBinding as B;
    let bgl = create_compute_bgl(
        device,
        "niagara_nanite_bgl",
        &[B::Uniform, B::StorageRw, B::StorageRw, B::StorageRw],
    );
    let pipe = create_compute_pipelines(
        device,
        "wgsl_niagara_nanite_cluster",
        WGSL_NIAGARA_NANITE_CLUSTER,
        &bgl,
        &["cs_niagara_nanite_step"],
        None,
    )
    .pop()
    .expect("cs_niagara_nanite_step");

    let mut pool = GpuBufferPool::new();
    let p_bytes = std::mem::size_of_val(particles) as u64;
    let d_bytes = (particles.len() * std::mem::size_of::<GpuMeshletParticleDraw>()) as u64;
    let ind_bytes = std::mem::size_of::<NiagaraNaniteIndirectArgs>() as u64;

    let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    pool.write_pod(device, queue, "nn_u", &u, wgpu::BufferUsages::UNIFORM);
    pool.write_slice(device, queue, "nn_p", particles, rw_src);
    pool.ensure_storage(
        device,
        "nn_d",
        d_bytes.max(16),
        wgpu::BufferUsages::COPY_SRC,
    );
    pool.write_pod(
        device,
        queue,
        "nn_ind",
        &init_ind,
        rw_src | wgpu::BufferUsages::INDIRECT,
    );
    let _ =
        pool.ensure_buffer_bind_group(device, "nn_bg", &bgl, &["nn_u", "nn_p", "nn_d", "nn_ind"]);

    let mut enc = ComputeEncoderHelper::new(device, "niagara_nanite_enc");
    enc.dispatch(
        "cs_niagara_nanite_step",
        &pipe,
        pool.bind_group("nn_bg"),
        [(particles.len() as u32).div_ceil(64), 1, 1],
    );
    if readback {
        pool.ensure_readback(device, "nn_rb_p", p_bytes.max(16));
        pool.ensure_readback(device, "nn_rb_d", d_bytes.max(16));
        pool.ensure_readback(device, "nn_rb_ind", ind_bytes);
        enc.copy_buf(pool.buffer("nn_p"), pool.buffer("nn_rb_p"), p_bytes);
        enc.copy_buf(pool.buffer("nn_d"), pool.buffer("nn_rb_d"), d_bytes);
        enc.copy_buf(pool.buffer("nn_ind"), pool.buffer("nn_rb_ind"), ind_bytes);
    }
    enc.submit(queue);

    if !readback {
        return Ok(NiagaraNaniteStepOutput {
            draws: Vec::new(),
            indirect_args: init_ind,
            visible_count: 0,
            used_hardware_gpu: true,
        });
    }

    let (rb_p, rb_d, rb_ind) = (
        pool.buffer("nn_rb_p"),
        pool.buffer("nn_rb_d"),
        pool.buffer("nn_rb_ind"),
    );
    map_and_wait_read_buffers(device, &[rb_p, rb_d, rb_ind])?;

    let mut out_p: Vec<NiagaraNaniteMeshletParticle> = Vec::new();
    let mut out_d: Vec<GpuMeshletParticleDraw> = Vec::new();
    let mut out_ind: Vec<NiagaraNaniteIndirectArgs> = Vec::new();
    copy_mapped_pod_into(rb_p, particles.len(), &mut out_p)?;
    copy_mapped_pod_into(rb_d, particles.len(), &mut out_d)?;
    copy_mapped_pod_into(rb_ind, 1, &mut out_ind)?;
    particles.copy_from_slice(&out_p);

    let indirect_args = out_ind[0];
    let visible_count = indirect_args.instance_count.min(particles.len() as u32);
    out_d.truncate(visible_count as usize);

    Ok(NiagaraNaniteStepOutput {
        draws: out_d,
        indirect_args,
        visible_count,
        used_hardware_gpu: true,
    })
}

// ============================================================================
// 6. NiagaraSimCaching Deterministic Scrub Ring (#062)
// ============================================================================

/// Single recorded frame in [`NiagaraSimCacheRing`].
#[derive(Clone, Debug, PartialEq)]
pub struct NiagaraSimCacheFrame {
    pub tick: u64,
    pub sim_time: f32,
    pub particles: Vec<AdvancedGpuParticle>,
    pub parent_collisions: u32,
    pub parent_deaths: u32,
    pub digest_u64: u64,
}

/// Deterministic ring-buffer simulation cache enabling instant timeline scrubbing (`#062`).
#[derive(Clone, Debug)]
pub struct NiagaraSimCacheRing {
    capacity: usize,
    frames: VecDeque<NiagaraSimCacheFrame>,
}

impl NiagaraSimCacheRing {
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.max(2);
        Self {
            capacity: cap,
            frames: VecDeque::with_capacity(cap),
        }
    }

    /// Compute a bit-exact deterministic FNV-1a digest over a particle slice.
    #[must_use]
    pub fn frame_digest(particles: &[AdvancedGpuParticle]) -> u64 {
        let mut h = FNV1A_64_OFFSET;
        for p in particles {
            for &v in &p.pos_age {
                fnv1a_mix_u64(&mut h, u64::from(v.to_bits()));
            }
            for &v in &p.vel_life {
                fnv1a_mix_u64(&mut h, u64::from(v.to_bits()));
            }
            for &v in &p.state_meta {
                fnv1a_mix_u64(&mut h, u64::from(v));
            }
        }
        h
    }

    /// Record a particle frame into the bounded ring buffer.
    pub fn record_frame(
        &mut self,
        tick: u64,
        sim_time: f32,
        particles: &[AdvancedGpuParticle],
        parent_collisions: u32,
        parent_deaths: u32,
    ) -> u64 {
        let digest = Self::frame_digest(particles);
        if self.frames.len() >= self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(NiagaraSimCacheFrame {
            tick,
            sim_time,
            particles: particles.to_vec(),
            parent_collisions,
            parent_deaths,
            digest_u64: digest,
        });
        digest
    }

    /// Exact lookup by simulation tick.
    #[must_use]
    pub fn scrub_to_tick(&self, tick: u64) -> Option<&NiagaraSimCacheFrame> {
        self.frames.iter().find(|f| f.tick == tick)
    }

    /// Scrub to arbitrary continuous time `t`, interpolating positions, velocities, and ages
    /// between bracketing cached frames.
    #[must_use]
    pub fn scrub_to_time(&self, t: f32) -> Option<Vec<AdvancedGpuParticle>> {
        if self.frames.is_empty() {
            return None;
        }
        if self.frames.len() == 1 || t <= self.frames[0].sim_time {
            return Some(self.frames[0].particles.clone());
        }
        let last = self.frames.back().expect("non-empty");
        if t >= last.sim_time {
            return Some(last.particles.clone());
        }
        for idx in 0..self.frames.len() - 1 {
            let a = &self.frames[idx];
            let b = &self.frames[idx + 1];
            if t >= a.sim_time && t <= b.sim_time {
                let span = (b.sim_time - a.sim_time).max(1e-6);
                let alpha = ((t - a.sim_time) / span).clamp(0.0, 1.0);
                let count = a.particles.len().min(b.particles.len());
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    let pa = a.particles[i];
                    let pb = b.particles[i];
                    let mut p = pa;
                    for c in 0..4 {
                        p.pos_age[c] = pa.pos_age[c] + (pb.pos_age[c] - pa.pos_age[c]) * alpha;
                        p.vel_life[c] = pa.vel_life[c] + (pb.vel_life[c] - pa.vel_life[c]) * alpha;
                    }
                    out.push(p);
                }
                return Some(out);
            }
        }
        Some(last.particles.clone())
    }
}

// ============================================================================
// 7. ChronosEmitter64 0-VRAM Ambient Pollen / Spores Hook
// ============================================================================

/// Zero-VRAM ambient pollen, spore, and dust-mote emitter backed by [`ChronosEmitter64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChronosAmbientPollenHook {
    pub emitter: ChronosEmitter64,
    pub wind_velocity: [f32; 3],
    pub species_tint: [f32; 3],
    pub grain_radius_m: f32,
}

impl Default for ChronosAmbientPollenHook {
    fn default() -> Self {
        Self {
            emitter: ChronosEmitter64 {
                origin: [0.0, 3.0, 0.0],
                radius_m: 12.0,
                base_vel: [0.35, -0.08, 0.15],
                vel_spread: 0.45,
                gravity: [0.0, -0.05, 0.0],
                curl_amp: 0.85,
                curl_freq: 0.55,
                lifetime_s: 8.0,
                particle_count: 1_000_000,
                seed: 0xB011_E464,
            },
            wind_velocity: [0.8, 0.0, 0.2],
            species_tint: [0.95, 0.88, 0.42],
            grain_radius_m: 0.018,
        }
    }
}

impl ChronosAmbientPollenHook {
    /// Evaluate `count` stateless, time-reversible pollen/spore particles around `camera_pos`
    /// at continuous time `time_s` with zero persistent particle VRAM allocation.
    #[must_use]
    pub fn sample_pollen_cloud(
        &self,
        camera_pos: Vec3,
        time_s: f32,
        count: usize,
    ) -> Vec<AdvancedGpuParticle> {
        let mut out = Vec::with_capacity(count);
        let wind = Vec3::from_array(self.wind_velocity);
        for i in 0..count {
            let sample = self.emitter.eval_particle_with_origin(
                i as u32,
                camera_pos,
                self.emitter.radius_m,
                time_s,
            );
            let drifted_pos = sample.position + wind * (sample.normalized_age * 0.5);
            let mut p = AdvancedGpuParticle::new(
                drifted_pos,
                sample.velocity + wind * 0.25,
                self.emitter.lifetime_s,
                self.species_tint,
                self.grain_radius_m,
                self.emitter.seed ^ (i as u32),
                false,
            );
            p.pos_age[3] = sample.normalized_age * self.emitter.lifetime_s;
            out.push(p);
        }
        out
    }
}

// ============================================================================
// 8. Dynamic Snow Load Accumulation & Wind-Shear Avalanche Bursts
// ============================================================================

/// Result emitted by [`CanopySnowLoadState::step_accumulation_and_shed`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SnowAvalancheBurstReceipt {
    pub shed_mass_kg: f32,
    pub wind_shear_u2: f32,
    pub particles: Vec<AdvancedGpuParticle>,
}

/// Dynamic canopy snow-load accumulator with wind-shear avalanche bursts ($|\mathbf{u}|^2 > \tau_{\text{shed}}$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopySnowLoadState {
    pub canopy_origin: Vec3,
    pub canopy_radius_m: f32,
    pub snow_load_kg_m2: f32,
    pub max_snow_load_kg_m2: f32,
    pub snowfall_rate_kg_m2_s: f32,
    /// Critical wind-speed-squared shear threshold $\tau_{\text{shed}}$ ($\text{m}^2/\text{s}^2$).
    pub tau_shed_threshold_m2_s2: f32,
    pub burst_seed: u32,
}

impl CanopySnowLoadState {
    #[must_use]
    pub fn new(canopy_origin: Vec3, canopy_radius_m: f32, tau_shed_threshold_m2_s2: f32) -> Self {
        Self {
            canopy_origin,
            canopy_radius_m: canopy_radius_m.max(0.5),
            snow_load_kg_m2: 0.0,
            max_snow_load_kg_m2: 18.0,
            snowfall_rate_kg_m2_s: 0.45,
            tau_shed_threshold_m2_s2: tau_shed_threshold_m2_s2.max(1.0),
            burst_seed: 0x5407_B005,
        }
    }

    /// Accumulate snowfall when $|\mathbf{u}|^2 \le \tau_{\text{shed}}$, and trigger a
    /// wind-shear avalanche burst of snow clumps + spindrift when $|\mathbf{u}|^2 > \tau_{\text{shed}}$.
    pub fn step_accumulation_and_shed(
        &mut self,
        dt: f32,
        wind_velocity: Vec3,
        time_s: f32,
    ) -> SnowAvalancheBurstReceipt {
        let dt_c = dt.max(0.0);
        self.snow_load_kg_m2 = (self.snow_load_kg_m2 + self.snowfall_rate_kg_m2_s * dt_c)
            .min(self.max_snow_load_kg_m2);
        let u2 = wind_velocity.length_squared();
        if u2 <= self.tau_shed_threshold_m2_s2 || self.snow_load_kg_m2 <= 0.05 {
            return SnowAvalancheBurstReceipt {
                shed_mass_kg: 0.0,
                wind_shear_u2: u2,
                particles: Vec::new(),
            };
        }

        let excess_ratio =
            ((u2 - self.tau_shed_threshold_m2_s2) / self.tau_shed_threshold_m2_s2).clamp(0.05, 1.0);
        let shed_fraction = (0.35 + 0.55 * excess_ratio).clamp(0.1, 0.95);
        let shed_kg_m2 = self.snow_load_kg_m2 * shed_fraction;
        self.snow_load_kg_m2 = (self.snow_load_kg_m2 - shed_kg_m2).max(0.0);

        let area = PI * self.canopy_radius_m * self.canopy_radius_m;
        let shed_mass_kg = shed_kg_m2 * area;
        let count = ((shed_kg_m2 * 16.0).ceil() as usize).clamp(8, 128);
        let mut particles = Vec::with_capacity(count);

        let time_salt = (time_s * 100.0) as u32;
        for i in 0..count {
            let s = self
                .burst_seed
                .wrapping_add((i as u32).wrapping_mul(2654435761) ^ time_salt);
            let angle = hash_u32_unit(s) * std::f32::consts::TAU;
            let rad = self.canopy_radius_m * hash_u32_unit(s.wrapping_add(11)).sqrt();
            let pos = self.canopy_origin
                + Vec3::new(
                    angle.cos() * rad,
                    -0.25 * hash_u32_unit(s.wrapping_add(23)),
                    angle.sin() * rad,
                );
            let vel = wind_velocity * (0.45 + 0.35 * hash_u32_unit(s.wrapping_add(37)))
                + Vec3::new(0.0, -1.2 - 1.5 * hash_u32_unit(s.wrapping_add(41)), 0.0);
            let radius = 0.04 + 0.08 * hash_u32_unit(s.wrapping_add(53));
            particles.push(AdvancedGpuParticle::new(
                pos,
                vel,
                2.5,
                [0.94, 0.97, 1.0],
                radius,
                s,
                false,
            ));
        }

        SnowAvalancheBurstReceipt {
            shed_mass_kg,
            wind_shear_u2: u2,
            particles,
        }
    }
}
