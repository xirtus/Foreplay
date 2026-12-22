// SPDX-License-Identifier: MPL-2.0
//! Iguazu: GPU particles, fields and the world that steps them.
//!
//! Iguazu is the new name of Continuum. Write new code against the names here; the `Continuum*`
//! names stay as they are until every caller has moved. A smaller, standalone Iguazu lives in its
//! own public repository: <https://github.com/xirtus/iguazu>.

pub use crate::continuum::{
    ContinuumCageBinding as IguazuCageBinding,
    ContinuumClothModulation as IguazuClothModulation,
    ContinuumDeformSolver as IguazuDeformSolver,
    ContinuumFieldSnapshot as IguazuFieldSnapshot,
    ContinuumFluidBridge as IguazuFluidBridge,
    ContinuumFluxBridge as IguazuFluxBridge,
    ContinuumMatterSolver as IguazuMatterSolver,
    ContinuumStatelessPass as IguazuStatelessPass,
    ContinuumWorld as IguazuWorld,
    ContinuumWorldFieldSample as IguazuWorldFieldSample,
    ContinuumWorldReceipt as IguazuWorldReceipt,
    continuum_to_flux_particle as iguazu_to_flux_particle,
    fluid_particle_to_continuum as fluid_particle_to_iguazu,
    flux_to_continuum_particle as flux_to_iguazu_particle,
};
pub use crate::continuum_vfx::{
    CONTINUUM_100K_VRAM_BYTES as IGUAZU_100K_VRAM_BYTES,
    CONTINUUM_PARTICLE_BYTES as IGUAZU_PARTICLE_BYTES,
    CONTINUUM_VFX_WGSL as IGUAZU_VFX_WGSL,
    CONTINUUM_WORKGROUP_SIZE as IGUAZU_WORKGROUP_SIZE,
    ContinuumEmitterConfig as IguazuEmitterConfig,
    ContinuumIndirectArgs as IguazuIndirectArgs,
    ContinuumStepOutput as IguazuStepOutput,
    ContinuumVfxWorld as IguazuVfxWorld,
    GpuContinuumParticle as GpuIguazuParticle,
    GpuContinuumUniforms as GpuIguazuUniforms,
    step_continuum_particles_cpu as step_iguazu_particles_cpu,
    step_continuum_particles_gpu as step_iguazu_particles_gpu,
};
pub use crate::gpu_particles_advanced::{
    AdvancedParticleSimInput, AdvancedParticlesGpuRunner, ParticleBurst, ParticleCollider3D,
};
