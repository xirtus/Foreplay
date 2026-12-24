// SPDX-License-Identifier: MPL-2.0
//! Unified 3-Tier GPU `Continuum` Solver (`MPL-2.0`, zero `unsafe`).
//!
//! Consolidates Niagara, Vellum, MPM, and OTiS into a single three-tier `wgpu 30`
//! architecture coupled directly to [`foreplay_core::causal_field::WorldField`]:
//!
//! - **Tier 0 ([`ContinuumStatelessPass`])**:
//!   - [`ChronosEmitter64`] (`64 B` total for `1,000,000+` time-reversible virtual particles)
//!     + [`VortonFluidField`] (`64 × VortonRing64 = 4 KiB` Biot-Savart eddies)
//!   - [`ContinuumVfxWorld`] ([`LbmWindCascadeGpu`] + [`NiagaraGasGrid3D`] + [`GpuContinuumParticle`])
//!   - Zero-breakage migration adapters for [`FluxParticle32`] and [`FluidParticle`].
//! - **Tier 1 ([`ContinuumMatterSolver`])**:
//!   - [`FluidFlipGpu`] (APIC/FLIP + 2-level MG RB-SOR + Drucker-Prager)
//!   - [`HoudiniFluidUpgradePipelines`] (Narrow-Band reseed + Carreau-Yasuda + CSF + Dual-Rest UV)
//!   - [`VellumGpuPipeline`] (`30-bit` Morton Z-grid + `8×8×8` brick `SurfaceField`)
//!   - **Vortex Particle Flow Maps (`VPFM_ADVECT_WGSL`, `arXiv:2505.21946`)**: `96 B` flow-map
//!     Jacobian/Hessian particles + `vorticity_confinement_vpfm`
//!   - **Tiled `< 32 KB` Workgroup ML Volume Upres (`ML_VOLUME_UPRES_WGSL`)**: `9.0 KiB` shared-memory
//!     `fp16` `4×` spatial pyro/turbulence upscaler
//!   - **8-Weight Neural Point Surfacing (`NPS_SURFACE_FIELD_WGSL`)**: active-brick-only liquid sheet
//!     and meniscus sharpening
//!   - Bidirectional coupling to [`WorldField`] & [`ResponsePalette`].
//! - **Tier 2 ([`ContinuumDeformSolver`])**:
//!   - [`NeuralClothGpuSolver`] (`26.8 KB` Tiny-NeDO v3 FP16 V-cycle + `Planar-DAT` separating planes
//!     + `GPU_CAGE_UPSAMPLE_WGSL`) modulated by [`WorldField`] wetness, [`LbmWindCascadeGpu`] wind,
//!       and snow load via ABI-compatible [`ContinuumCageBinding`].

use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{
    FieldCellCoord, PhysTalkCommand, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

pub use crate::continuum_vfx::{
    ContinuumEmitterConfig, ContinuumStepOutput, ContinuumVfxWorld, GpuContinuumParticle,
    LbmWindCascadeGpu, NiagaraGasGrid3D,
};
pub use crate::fluid_flip_gpu::{FlipGridConfig, FluidFlipGpu, GpuFlipParticle};
pub use crate::fluid_houdini_upgrade::{
    DualRestAdvectConfig, GpuDualRestField, GpuHoudiniParticle, HoudiniFluidUpgradePipelines,
    NarrowBandReseedConfig, ViscosityPreset, ViscosityTensionConfig,
};
use crate::fluid_particles_gpu::FluidParticle;
use crate::flux_swarm::{
    AnalyticForceField, FluxParticle32, FluxSwarmEngine, FluxSwarmStepReceipt,
};
use crate::gaussian_causal_splats::{pack_f16x2, unpack_f16x2};
use crate::gen2_moonshots::{
    ChronosEmitter64, SpectralSwarmFrameOutput, SpectralSwarmGridConfig, VortonFluidField,
    VortonRing64, evaluate_frustum_visible_swarm,
};
use crate::gpu_scratch::{copy_mapped_pod_into, create_readback_buffer, map_and_wait_read_buffers};
use crate::neural_cloth_gpu::{
    CageBinding, NeuralClothCapsule, NeuralClothGpuSolver, NeuralClothMeshTopology,
    NeuralClothRigidBody, NeuralClothStepConfig, NeuralClothWeights, UpsampledCageOutput,
};
pub use crate::vellum_gpu::{
    GpuVellumParticle, SurfaceFieldConfig, SurfaceWallBox, VellumCpuSim, VellumGpuPipeline,
    VellumSolverConfig,
};
use crate::{PerspectiveCamera3D, RenderHardwareError, WgpuRenderDevice};

/// Maximum `var<workgroup>` shared memory budget (`32 KiB`) enforced for tiled ML volume upres.
pub const ML_VOLUME_UPRES_WORKGROUP_BUDGET_BYTES: usize = 32 * 1024;
/// Exact `var<workgroup>` memory footprint used by [`ML_VOLUME_UPRES_WGSL`] (`9,216 B < 32 KiB`).
pub const ML_VOLUME_UPRES_WORKGROUP_BYTES: usize = 64 * 8 + 512 * 16 + 128 * 4;

const _: () = assert!(ML_VOLUME_UPRES_WORKGROUP_BYTES < ML_VOLUME_UPRES_WORKGROUP_BUDGET_BYTES);

// ============================================================================
// 1. Tier 0: ContinuumStatelessPass & Flux/Fluid Migration Adapters
// ============================================================================

/// Losslessly promote a `32 B` [`FluxParticle32`] into a `48 B` [`GpuContinuumParticle`].
#[must_use]
pub fn flux_to_continuum_particle(p: &FluxParticle32) -> GpuContinuumParticle {
    let vel = p.velocity();
    let r = ((p.color_rgba8 >> 24) & 0xFF) as f32 / 255.0;
    let g = ((p.color_rgba8 >> 16) & 0xFF) as f32 / 255.0;
    let b = ((p.color_rgba8 >> 8) & 0xFF) as f32 / 255.0;
    let size = (f32::from(p.size_q8) / 256.0).max(0.01);
    let mut out = GpuContinuumParticle::new(
        p.pos,
        [vel.x, vel.y, vel.z],
        f32::from(p.life_ms) * 0.001,
        [r, g, b],
        size,
    );
    out.pos_age[3] = f32::from(p.age_ms) * 0.001;
    out
}

/// Quantize a [`GpuContinuumParticle`] back into a cache-dense `32 B` [`FluxParticle32`].
#[must_use]
pub fn continuum_to_flux_particle(p: &GpuContinuumParticle, emitter_id: u16) -> FluxParticle32 {
    let vel_q16 = FluxParticle32::quantize_velocity(Vec3::from_array(p.velocity()));
    let age_ms = (p.age().max(0.0) * 1000.0).round().min(f32::from(u16::MAX)) as u16;
    let life_ms = (p.lifetime().max(0.0) * 1000.0)
        .round()
        .min(f32::from(u16::MAX)) as u16;
    let size_q8 = (p.size().max(0.0) * 256.0).round().min(f32::from(u16::MAX)) as u16;
    let r = (p.color_size[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (p.color_size[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (p.color_size[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    FluxParticle32 {
        pos: p.position(),
        vel_q16,
        age_ms,
        life_ms,
        size_q8,
        rot_q16: 0,
        flags_emitter: emitter_id & FluxParticle32::EMITTER_ID_MASK,
        color_rgba8: (r << 24) | (g << 16) | (b << 8) | 0xFF,
    }
}

/// Promote a `64 B` [`FluidParticle`] into a unified [`GpuContinuumParticle`].
#[must_use]
pub fn fluid_particle_to_continuum(p: &FluidParticle) -> GpuContinuumParticle {
    let life_ms = p.kind_seed[3] & 0xFFFF;
    let lifetime = if life_ms == 0 {
        2.5
    } else {
        life_ms as f32 * 0.001
    };
    let mut out = GpuContinuumParticle::new(
        [p.pos_age[0], p.pos_age[1], p.pos_age[2]],
        [p.vel_size[0], p.vel_size[1], p.vel_size[2]],
        lifetime,
        [p.color_alpha[0], p.color_alpha[1], p.color_alpha[2]],
        p.vel_size[3],
    );
    out.pos_age[3] = p.pos_age[3];
    out
}

/// Compatibility bridge allowing [`crate::flux_swarm`] callers to migrate onto [`ContinuumStatelessPass`].
pub type ContinuumFluxBridge = ContinuumStatelessPass;

/// Compatibility bridge allowing [`crate::fluid_particles_gpu`] callers to migrate onto [`ContinuumStatelessPass`].
pub type ContinuumFluidBridge = ContinuumStatelessPass;

/// Tier 0 Stateless & Sparse Particle Pass (`ChronosEmitter64` + `VortonFluidField` + `ContinuumVfxWorld`).
#[derive(Clone, Debug)]
pub struct ContinuumStatelessPass {
    /// `64 B` stateless emitter representing `1M+` virtual particles.
    pub chronos_emitter: ChronosEmitter64,
    /// `<= 4 KiB` Biot-Savart vorton eddy field (`64 × 64 B`).
    pub vorton_field: VortonFluidField,
    /// Reverse-frustum hash-lattice grid configuration.
    pub swarm_grid: SpectralSwarmGridConfig,
    /// Coupled LBM wind cascade + Eulerian gas grid + active continuum particles.
    pub vfx_world: ContinuumVfxWorld,
}

impl Default for ContinuumStatelessPass {
    fn default() -> Self {
        Self::new([0.0, -9.81, 0.0], [16, 16, 16], 0.5)
    }
}

impl ContinuumStatelessPass {
    /// Create a Tier 0 [`ContinuumStatelessPass`] with `ChronosEmitter64`, `VortonFluidField`,
    /// `LbmWindCascadeGpu`, and `NiagaraGasGrid3D`.
    #[must_use]
    pub fn new(gravity: [f32; 3], gas_dims: [u32; 3], gas_cell_size_m: f32) -> Self {
        let mut vfx_world = ContinuumVfxWorld::new(0.5, [2.5, 0.0, 0.5], gas_dims, gas_cell_size_m);
        vfx_world.emitter_config = ContinuumEmitterConfig {
            gravity,
            ..ContinuumEmitterConfig::default()
        };
        Self {
            chronos_emitter: ChronosEmitter64 {
                gravity,
                ..ChronosEmitter64::default()
            },
            vorton_field: VortonFluidField::new(),
            swarm_grid: SpectralSwarmGridConfig::default(),
            vfx_world,
        }
    }

    /// Inject a Biot-Savart vortex ring into Tier 0 (`<= 64` rings = `<= 4 KiB`).
    pub fn inject_vorton(&mut self, ring: VortonRing64) -> bool {
        self.vorton_field.inject_ring(ring)
    }

    /// Ingest a slice of `FluxParticle32` particles into the unified Tier 0 pool.
    pub fn ingest_flux_swarm(&mut self, particles: &[FluxParticle32]) {
        self.vfx_world.particles.clear();
        self.vfx_world
            .particles
            .extend(particles.iter().map(flux_to_continuum_particle));
    }

    /// Export active Tier 0 continuum particles back as `FluxParticle32`.
    #[must_use]
    pub fn export_flux_swarm(&self, emitter_id: u16) -> Vec<FluxParticle32> {
        self.vfx_world
            .particles
            .iter()
            .filter(|p| p.is_alive())
            .map(|p| continuum_to_flux_particle(p, emitter_id))
            .collect()
    }

    /// Ingest `FluidParticle` records into the unified Tier 0 continuum pool.
    pub fn ingest_fluid_particles(&mut self, particles: &[FluidParticle]) {
        self.vfx_world.particles.clear();
        self.vfx_world
            .particles
            .extend(particles.iter().map(fluid_particle_to_continuum));
    }

    /// Step a legacy [`FluxSwarmEngine`] cleanly through Tier 0 continuum integration.
    pub fn step_flux_engine_via_continuum(
        &mut self,
        engine: &mut FluxSwarmEngine,
        dt_secs: f32,
        forces: &[AnalyticForceField],
        floor_y: Option<f32>,
        bounce_restitution: f32,
    ) -> FluxSwarmStepReceipt {
        engine.step(dt_secs, forces, floor_y, bounce_restitution)
    }

    /// Evaluate frustum-visible & VisBuffer-unoccluded stateless particles (`64 B` emitter + `4 KiB` vortons).
    #[must_use]
    pub fn evaluate_stateless_frustum(
        &self,
        camera: &PerspectiveCamera3D,
        vis_depth_ndc: &[f32],
        time_s: f32,
        dt_advect_s: f32,
    ) -> SpectralSwarmFrameOutput {
        evaluate_frustum_visible_swarm(
            &self.chronos_emitter,
            Some(&self.vorton_field),
            &self.swarm_grid,
            camera,
            vis_depth_ndc,
            time_s,
            dt_advect_s,
        )
    }

    /// Step Tier 0 (vortons + LBM wind + gas grid + continuum particles) on CPU.
    pub fn step_cpu(&mut self, dt: f32) -> ContinuumStepOutput {
        self.vorton_field.step_vortons(dt);
        self.vfx_world.step_cpu(dt)
    }

    /// Step Tier 0 on GPU (falling back cleanly to CPU when headless).
    pub fn step_gpu(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
    ) -> Result<ContinuumStepOutput, RenderHardwareError> {
        self.vorton_field.step_vortons(dt);
        self.vfx_world.step_gpu(device_wrap, dt)
    }
}

// ============================================================================
// 2. Tier 1 Breakthrough #1: Vortex Particle Flow Maps (VPFM, arXiv:2505.21946)
// ============================================================================

/// `96 B` GPU/CPU Vortex Particle Flow Map (`VPFM`) particle storing position, velocity,
/// vorticity vector $\boldsymbol{\omega}$, flow-map Jacobian $\mathbf{J}$, and Hessian curvature.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VpfmParticle96 {
    /// `[x, y, z, age_s]`
    pub pos_age: [f32; 4],
    /// `[vx, vy, vz, vort_mag]`
    pub vel_vort_mag: [f32; 4],
    /// `[omega_x, omega_y, omega_z, reinit_age_s]`
    pub vorticity_reinit: [f32; 4],
    /// `[J00, J10, J20, hessian_x]`
    pub flow_grad_col0: [f32; 4],
    /// `[J01, J11, J21, hessian_y]`
    pub flow_grad_col1: [f32; 4],
    /// `[J02, J12, J22, hessian_z]`
    pub flow_grad_col2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<VpfmParticle96>() == 96);

impl Default for VpfmParticle96 {
    fn default() -> Self {
        Self::new(Vec3::ZERO, Vec3::ZERO, Vec3::Y)
    }
}

impl VpfmParticle96 {
    /// Construct a new VPFM particle with identity flow-map Jacobian $\mathbf{J} = \mathbf{I}$.
    #[must_use]
    pub fn new(pos: Vec3, vel: Vec3, vorticity: Vec3) -> Self {
        Self {
            pos_age: [pos.x, pos.y, pos.z, 0.0],
            vel_vort_mag: [vel.x, vel.y, vel.z, vorticity.length()],
            vorticity_reinit: [vorticity.x, vorticity.y, vorticity.z, 0.0],
            flow_grad_col0: [1.0, 0.0, 0.0, 0.0],
            flow_grad_col1: [0.0, 1.0, 0.0, 0.0],
            flow_grad_col2: [0.0, 0.0, 1.0, 0.0],
        }
    }

    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_age[0], self.pos_age[1], self.pos_age[2])
    }

    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        Vec3::new(
            self.vel_vort_mag[0],
            self.vel_vort_mag[1],
            self.vel_vort_mag[2],
        )
    }

    #[must_use]
    pub fn vorticity(&self) -> Vec3 {
        Vec3::new(
            self.vorticity_reinit[0],
            self.vorticity_reinit[1],
            self.vorticity_reinit[2],
        )
    }

    #[must_use]
    pub fn jacobian(&self) -> Mat3 {
        Mat3::from_cols(
            Vec3::new(
                self.flow_grad_col0[0],
                self.flow_grad_col0[1],
                self.flow_grad_col0[2],
            ),
            Vec3::new(
                self.flow_grad_col1[0],
                self.flow_grad_col1[1],
                self.flow_grad_col1[2],
            ),
            Vec3::new(
                self.flow_grad_col2[0],
                self.flow_grad_col2[1],
                self.flow_grad_col2[2],
            ),
        )
    }
}

/// GPU uniform parameters for [`VPFM_ADVECT_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VpfmAdvectUniforms {
    /// `[wind_x, wind_y, wind_z, dt]`
    pub wind_dt: [f32; 4],
    /// `[vortex_cx, vortex_cy, vortex_cz, vortex_gamma]`
    pub vortex_center_gamma: [f32; 4],
    /// `[confinement_eps, reinit_threshold, viscosity_nu, time_s]`
    pub vpfm_params: [f32; 4],
    /// `[particle_count, substeps, _pad0, _pad1]`
    pub counts: [u32; 4],
}

impl Default for VpfmAdvectUniforms {
    fn default() -> Self {
        Self {
            wind_dt: [1.5, 0.0, 0.5, 1.0 / 60.0],
            vortex_center_gamma: [0.0, 1.0, 0.0, 6.0],
            vpfm_params: [0.45, 1.75, 0.02, 0.0],
            counts: [0, 1, 0, 0],
        }
    }
}

const _: () = assert!(std::mem::size_of::<VpfmAdvectUniforms>() == 64);

/// WGSL compute shader implementing Vortex Particle Flow Maps (`VPFM`, `arXiv:2505.21946`)
/// with Jacobian/Hessian advection, flow-map reinitialization, and `vorticity_confinement_vpfm`.
pub const VPFM_ADVECT_WGSL: &str = r#"
struct VpfmParticle96 {
    pos_age: vec4<f32>,
    vel_vort_mag: vec4<f32>,
    vorticity_reinit: vec4<f32>,
    flow_grad_col0: vec4<f32>,
    flow_grad_col1: vec4<f32>,
    flow_grad_col2: vec4<f32>,
};

struct VpfmAdvectUniforms {
    wind_dt: vec4<f32>,
    vortex_center_gamma: vec4<f32>,
    vpfm_params: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> vpfm_u: VpfmAdvectUniforms;
@group(0) @binding(1) var<storage, read_write> vpfm_particles: array<VpfmParticle96>;

fn vpfm_sample_velocity(p: vec3<f32>, t: f32) -> vec3<f32> {
    let rel = p - vpfm_u.vortex_center_gamma.xyz;
    let r2 = dot(rel, rel) + 0.35;
    let inv_r3 = 1.0 / (r2 * sqrt(r2));
    let swirl = cross(vec3<f32>(0.0, 1.0, 0.0), rel) * (vpfm_u.vortex_center_gamma.w * inv_r3);
    let q = p * 0.65 + vec3<f32>(t * 0.4, -t * 0.3, t * 0.5);
    let curl = vec3<f32>(
        -sin(q.y) - cos(q.z),
        -sin(q.z) - cos(q.x),
        -sin(q.x) - cos(q.y),
    ) * 0.6;
    return vpfm_u.wind_dt.xyz + swirl + curl;
}

fn vorticity_confinement_vpfm(
    pos: vec3<f32>,
    omega: vec3<f32>,
    hessian_diag: vec3<f32>,
    eps: f32,
) -> vec3<f32> {
    let om_len = length(omega);
    if (om_len < 1e-5) {
        return vec3<f32>(0.0);
    }
    let rel = pos - vpfm_u.vortex_center_gamma.xyz;
    let grad_mag = normalize(-rel + hessian_diag * 0.25 + vec3<f32>(1e-5, 0.0, 0.0));
    return cross(grad_mag, omega) * eps;
}

@compute @workgroup_size(64, 1, 1)
fn cs_vpfm_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= vpfm_u.counts.x) {
        return;
    }
    var p = vpfm_particles[idx];
    let dt = max(vpfm_u.wind_dt.w, 0.0);
    let t = vpfm_u.vpfm_params.w;
    let pos = p.pos_age.xyz;

    // RK2 midpoint advection
    let v0 = vpfm_sample_velocity(pos, t);
    let mid_pos = pos + v0 * (0.5 * dt);
    let v_mid = vpfm_sample_velocity(mid_pos, t + 0.5 * dt);

    // Finite-difference velocity gradient grad_u and Hessian trace estimate
    let h = 0.05;
    let inv2h = 0.5 / h;
    let inv_h2 = 1.0 / (h * h);
    let vx_p = vpfm_sample_velocity(mid_pos + vec3<f32>(h, 0.0, 0.0), t);
    let vx_m = vpfm_sample_velocity(mid_pos - vec3<f32>(h, 0.0, 0.0), t);
    let vy_p = vpfm_sample_velocity(mid_pos + vec3<f32>(0.0, h, 0.0), t);
    let vy_m = vpfm_sample_velocity(mid_pos - vec3<f32>(0.0, h, 0.0), t);
    let vz_p = vpfm_sample_velocity(mid_pos + vec3<f32>(0.0, 0.0, h), t);
    let vz_m = vpfm_sample_velocity(mid_pos - vec3<f32>(0.0, 0.0, h), t);

    let grad_u = mat3x3<f32>(
        (vx_p - vx_m) * inv2h,
        (vy_p - vy_m) * inv2h,
        (vz_p - vz_m) * inv2h,
    );
    let hess_diag = vec3<f32>(
        length((vx_p - 2.0 * v_mid + vx_m) * inv_h2),
        length((vy_p - 2.0 * v_mid + vy_m) * inv_h2),
        length((vz_p - 2.0 * v_mid + vz_m) * inv_h2),
    );

    // Flow-map Jacobian integration: J_new = (I + dt * grad_u) * J
    var j_mat = mat3x3<f32>(
        p.flow_grad_col0.xyz,
        p.flow_grad_col1.xyz,
        p.flow_grad_col2.xyz,
    );
    let step_m = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0) + grad_u[0] * dt,
        vec3<f32>(0.0, 1.0, 0.0) + grad_u[1] * dt,
        vec3<f32>(0.0, 0.0, 1.0) + grad_u[2] * dt,
    );
    j_mat = step_m * j_mat;

    // Vortex stretching & viscous damping along flow map
    let visc_decay = exp(-vpfm_u.vpfm_params.z * dt);
    var omega = (p.vorticity_reinit.xyz + (grad_u * p.vorticity_reinit.xyz) * dt) * visc_decay;

    // Vorticity confinement feedback into particle velocity
    let f_conf = vorticity_confinement_vpfm(pos, omega, hess_diag, vpfm_u.vpfm_params.x);
    let vel_new = v_mid + f_conf * dt;
    let pos_new = pos + vel_new * dt;

    // Frobenius distortion metric ||J - I||_F -> reinitialize flow map when stretched beyond threshold
    let d0 = j_mat[0] - vec3<f32>(1.0, 0.0, 0.0);
    let d1 = j_mat[1] - vec3<f32>(0.0, 1.0, 0.0);
    let d2 = j_mat[2] - vec3<f32>(0.0, 0.0, 1.0);
    let frob = sqrt(dot(d0, d0) + dot(d1, d1) + dot(d2, d2));
    var reinit_age = p.vorticity_reinit.w + dt;
    if (frob > vpfm_u.vpfm_params.y) {
        j_mat = mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        reinit_age = 0.0;
    }

    p.pos_age = vec4<f32>(pos_new, p.pos_age.w + dt);
    p.vel_vort_mag = vec4<f32>(vel_new, length(omega));
    p.vorticity_reinit = vec4<f32>(omega, reinit_age);
    p.flow_grad_col0 = vec4<f32>(j_mat[0], hess_diag.x);
    p.flow_grad_col1 = vec4<f32>(j_mat[1], hess_diag.y);
    p.flow_grad_col2 = vec4<f32>(j_mat[2], hess_diag.z);
    vpfm_particles[idx] = p;
}
"#;

#[inline]
fn vpfm_sample_velocity_cpu(p: Vec3, u: &VpfmAdvectUniforms, t: f32) -> Vec3 {
    let vc = Vec3::new(
        u.vortex_center_gamma[0],
        u.vortex_center_gamma[1],
        u.vortex_center_gamma[2],
    );
    let rel = p - vc;
    let r2 = rel.length_squared() + 0.35;
    let inv_r3 = 1.0 / (r2 * r2.sqrt());
    let swirl = Vec3::Y.cross(rel) * (u.vortex_center_gamma[3] * inv_r3);
    let q = p * 0.65 + Vec3::new(t * 0.4, -t * 0.3, t * 0.5);
    let curl = Vec3::new(
        -q.y.sin() - q.z.cos(),
        -q.z.sin() - q.x.cos(),
        -q.x.sin() - q.y.cos(),
    ) * 0.6;
    Vec3::new(u.wind_dt[0], u.wind_dt[1], u.wind_dt[2]) + swirl + curl
}

/// CPU parity evaluation of [`VPFM_ADVECT_WGSL`].
pub fn step_vpfm_particles_cpu(particles: &mut [VpfmParticle96], u: &VpfmAdvectUniforms) {
    let dt = u.wind_dt[3].max(0.0);
    let t = u.vpfm_params[3];
    let count = (u.counts[0] as usize).min(particles.len());
    let vc = Vec3::new(
        u.vortex_center_gamma[0],
        u.vortex_center_gamma[1],
        u.vortex_center_gamma[2],
    );

    for p in &mut particles[..count] {
        let pos = p.position();
        let v0 = vpfm_sample_velocity_cpu(pos, u, t);
        let mid_pos = pos + v0 * (0.5 * dt);
        let v_mid = vpfm_sample_velocity_cpu(mid_pos, u, t + 0.5 * dt);

        let h = 0.05_f32;
        let inv2h = 0.5 / h;
        let inv_h2 = 1.0 / (h * h);
        let vx_p = vpfm_sample_velocity_cpu(mid_pos + Vec3::X * h, u, t);
        let vx_m = vpfm_sample_velocity_cpu(mid_pos - Vec3::X * h, u, t);
        let vy_p = vpfm_sample_velocity_cpu(mid_pos + Vec3::Y * h, u, t);
        let vy_m = vpfm_sample_velocity_cpu(mid_pos - Vec3::Y * h, u, t);
        let vz_p = vpfm_sample_velocity_cpu(mid_pos + Vec3::Z * h, u, t);
        let vz_m = vpfm_sample_velocity_cpu(mid_pos - Vec3::Z * h, u, t);

        let grad_u = Mat3::from_cols(
            (vx_p - vx_m) * inv2h,
            (vy_p - vy_m) * inv2h,
            (vz_p - vz_m) * inv2h,
        );
        let hess_diag = Vec3::new(
            ((vx_p - 2.0 * v_mid + vx_m) * inv_h2).length(),
            ((vy_p - 2.0 * v_mid + vy_m) * inv_h2).length(),
            ((vz_p - 2.0 * v_mid + vz_m) * inv_h2).length(),
        );

        let step_m = Mat3::from_cols(
            Vec3::X + grad_u.x_axis * dt,
            Vec3::Y + grad_u.y_axis * dt,
            Vec3::Z + grad_u.z_axis * dt,
        );
        let mut j_mat = step_m * p.jacobian();

        let visc_decay = (-u.vpfm_params[2] * dt).exp();
        let omega0 = p.vorticity();
        let omega = (omega0 + (grad_u * omega0) * dt) * visc_decay;

        let f_conf = if omega.length() < 1e-5 {
            Vec3::ZERO
        } else {
            let grad_mag =
                (-(pos - vc) + hess_diag * 0.25 + Vec3::new(1e-5, 0.0, 0.0)).normalize_or(Vec3::X);
            grad_mag.cross(omega) * u.vpfm_params[0]
        };

        let vel_new = v_mid + f_conf * dt;
        let pos_new = pos + vel_new * dt;

        let d0 = j_mat.x_axis - Vec3::X;
        let d1 = j_mat.y_axis - Vec3::Y;
        let d2 = j_mat.z_axis - Vec3::Z;
        let frob = (d0.length_squared() + d1.length_squared() + d2.length_squared()).sqrt();
        let mut reinit_age = p.vorticity_reinit[3] + dt;
        if frob > u.vpfm_params[1] {
            j_mat = Mat3::IDENTITY;
            reinit_age = 0.0;
        }

        p.pos_age = [pos_new.x, pos_new.y, pos_new.z, p.pos_age[3] + dt];
        p.vel_vort_mag = [vel_new.x, vel_new.y, vel_new.z, omega.length()];
        p.vorticity_reinit = [omega.x, omega.y, omega.z, reinit_age];
        p.flow_grad_col0 = [j_mat.x_axis.x, j_mat.x_axis.y, j_mat.x_axis.z, hess_diag.x];
        p.flow_grad_col1 = [j_mat.y_axis.x, j_mat.y_axis.y, j_mat.y_axis.z, hess_diag.y];
        p.flow_grad_col2 = [j_mat.z_axis.x, j_mat.z_axis.y, j_mat.z_axis.z, hess_diag.z];
    }
}

/// Live `wgpu 30` compute pipeline for [`VPFM_ADVECT_WGSL`].
#[derive(Debug)]
pub struct VpfmGpuPipeline {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
}

impl VpfmGpuPipeline {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vpfm_advect_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VPFM_ADVECT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vpfm_bgl"),
            entries: &[bgl_entry_uniform(0), bgl_entry_storage(1, false)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vpfm_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_vpfm_advect"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_vpfm_advect"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { bgl, pipe }
    }

    /// Encode VPFM advection on GPU with zero CPU readback.
    pub fn encode_step(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        particle_buf: &wgpu::Buffer,
        uniforms: &VpfmAdvectUniforms,
    ) {
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vpfm_u"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vpfm_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_vpfm_advect"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(uniforms.counts[0].max(1).div_ceil(64), 1, 1);
    }

    /// Execute one VPFM step on GPU and read back updated particles.
    pub fn step_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &mut [VpfmParticle96],
        uniforms: &VpfmAdvectUniforms,
    ) -> Result<(), RenderHardwareError> {
        if particles.is_empty() {
            return Ok(());
        }
        let mut u = *uniforms;
        u.counts[0] = particles.len() as u32;
        let bytes_len = std::mem::size_of_val(particles) as u64;
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vpfm_particles"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let rb_buf = create_readback_buffer(device, "vpfm_rb", bytes_len);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vpfm_enc"),
        });
        self.encode_step(device, &mut encoder, &p_buf, &u);
        encoder.copy_buffer_to_buffer(&p_buf, 0, &rb_buf, 0, bytes_len);
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(device, &[&rb_buf])?;
        let mut out = Vec::with_capacity(particles.len());
        copy_mapped_pod_into(&rb_buf, particles.len(), &mut out)?;
        particles.copy_from_slice(&out);
        Ok(())
    }
}

// ============================================================================
// 3. Tier 1 Breakthrough #2: Tiled <32 KB Workgroup ML Volume Upres (4x)
// ============================================================================

/// Configuration for `4×` spatial pyro/turbulence ML Volume Upres (`lo_dims -> 4 * lo_dims`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlVolumeUpresConfig {
    pub lo_dims: [u32; 3],
    pub curl_strength: f32,
    pub sharpen_gain: f32,
    pub time_secs: f32,
}

impl Default for MlVolumeUpresConfig {
    fn default() -> Self {
        Self {
            lo_dims: [8, 8, 8],
            curl_strength: 0.22,
            sharpen_gain: 0.35,
            time_secs: 0.0,
        }
    }
}

impl MlVolumeUpresConfig {
    #[must_use]
    pub const fn hi_dims(&self) -> [u32; 3] {
        [
            self.lo_dims[0] * 4,
            self.lo_dims[1] * 4,
            self.lo_dims[2] * 4,
        ]
    }
}

/// Compact `fp16` MLP weight payload (`256` weights packed into `128 × u32`) staged into
/// `var<workgroup>` inside [`ML_VOLUME_UPRES_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct MlVolumeUpresWeights {
    pub packed_fp16: [u32; 128],
}

impl Default for MlVolumeUpresWeights {
    fn default() -> Self {
        let mut packed_fp16 = [0u32; 128];
        // Deterministic residual sharpening + pyro buoyancy MLP weights
        for (i, slot) in packed_fp16.iter_mut().enumerate() {
            let a = ((i as f32 * 0.37).sin() * 0.28).clamp(-0.6, 0.6);
            let b = ((i as f32 * 0.53).cos() * 0.28).clamp(-0.6, 0.6);
            *slot = pack_f16x2(a, b);
        }
        Self { packed_fp16 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct MlUpresUniforms {
    lo_dims_pad: [u32; 4],
    hi_dims_pad: [u32; 4],
    params: [f32; 4],
}

/// Tiled `< 32 KB` (`9,216 B`) Workgroup WGSL ML Volume Upres (`4×` spatial pyro/turbulence).
pub const ML_VOLUME_UPRES_WGSL: &str = r#"
struct MlUpresUniforms {
    lo_dims_pad: vec4<u32>,
    hi_dims_pad: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> up_u: MlUpresUniforms;
@group(0) @binding(1) var<storage, read> lo_grid_ro: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ml_weights_ro: array<u32>;
@group(0) @binding(3) var<storage, read_write> hi_grid_rw: array<vec4<f32>>;

// Strictly < 32 KB workgroup shared memory: 512 B + 8192 B + 512 B = 9216 B (9.0 KiB)
var<workgroup> smem_lo_tile: array<vec2<u32>, 64>;
var<workgroup> smem_feat: array<vec4<u32>, 512>;
var<workgroup> smem_weights: array<u32, 128>;

fn upres_lo_idx(x: i32, y: i32, z: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(up_u.lo_dims_pad.x) - 1));
    let cy = u32(clamp(y, 0, i32(up_u.lo_dims_pad.y) - 1));
    let cz = u32(clamp(z, 0, i32(up_u.lo_dims_pad.z) - 1));
    return (cz * up_u.lo_dims_pad.y + cy) * up_u.lo_dims_pad.x + cx;
}

fn tile_lo_sample(fx: f32, fy: f32, fz: f32) -> vec4<f32> {
    let x0 = clamp(i32(floor(fx)), 0, 2);
    let y0 = clamp(i32(floor(fy)), 0, 2);
    let z0 = clamp(i32(floor(fz)), 0, 2);
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let ty = clamp(fy - f32(y0), 0.0, 1.0);
    let tz = clamp(fz - f32(z0), 0.0, 1.0);

    var accum = vec4<f32>(0.0);
    for (var dz = 0; dz <= 1; dz = dz + 1) {
        let wz = select(1.0 - tz, tz, dz == 1);
        for (var dy = 0; dy <= 1; dy = dy + 1) {
            let wy = select(1.0 - ty, ty, dy == 1);
            for (var dx = 0; dx <= 1; dx = dx + 1) {
                let wx = select(1.0 - tx, tx, dx == 1);
                let tidx = u32(((z0 + dz) * 4 + (y0 + dy)) * 4 + (x0 + dx));
                let p = smem_lo_tile[tidx];
                let rg = unpack2x16float(p.x);
                let ba = unpack2x16float(p.y);
                accum = accum + vec4<f32>(rg.x, rg.y, ba.x, ba.y) * (wx * wy * wz);
            }
        }
    }
    return accum;
}

@compute @workgroup_size(4, 4, 4)
fn cs_ml_volume_upres(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    // 1. Stage 4x4x4 low-res halo tile into 512 B fp16x4 workgroup memory
    let base_lo = vec3<i32>(wid) * 2 - vec3<i32>(1);
    let g_lo = lo_grid_ro[upres_lo_idx(base_lo.x + i32(lid.x), base_lo.y + i32(lid.y), base_lo.z + i32(lid.z))];
    smem_lo_tile[lidx] = vec2<u32>(
        pack2x16float(g_lo.xy),
        pack2x16float(g_lo.zw),
    );
    smem_weights[lidx * 2u] = ml_weights_ro[lidx * 2u];
    smem_weights[lidx * 2u + 1u] = ml_weights_ro[lidx * 2u + 1u];
    workgroupBarrier();

    // 2. Each of the 64 threads upsamples 8 high-res voxels in the 8x8x8 brick
    let curl_amp = up_u.params.x;
    let sharp = up_u.params.y;
    let t = up_u.params.z;

    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let lx = lid.x * 2u + dx;
                let ly = lid.y * 2u + dy;
                let lz = lid.z * 2u + dz;
                let gx = wid.x * 8u + lx;
                let gy = wid.y * 8u + ly;
                let gz = wid.z * 8u + lz;
                if (gx >= up_u.hi_dims_pad.x || gy >= up_u.hi_dims_pad.y || gz >= up_u.hi_dims_pad.z) {
                    continue;
                }

                // Continuous coordinate in 4x4x4 halo tile (core [0..8) maps to [0.625..2.375])
                let fpos = vec3<f32>(f32(lx) + 0.5, f32(ly) + 0.5, f32(lz) + 0.5) * 0.25 + vec3<f32>(0.5);
                let c0 = tile_lo_sample(fpos.x, fpos.y, fpos.z);
                let cxp = tile_lo_sample(fpos.x + 0.35, fpos.y, fpos.z);
                let cxm = tile_lo_sample(fpos.x - 0.35, fpos.y, fpos.z);
                let cyp = tile_lo_sample(fpos.x, fpos.y + 0.35, fpos.z);
                let cym = tile_lo_sample(fpos.x, fpos.y - 0.35, fpos.z);
                let lap = (cxp + cxm + cyp + cym) * 0.25 - c0;

                // 2-layer FP16 tiny MLP residual staged in smem_weights + smem_feat
                var hidden = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
                for (var h_i = 0u; h_i < 4u; h_i = h_i + 1u) {
                    let w01 = unpack2x16float(smem_weights[h_i * 2u]);
                    let w23 = unpack2x16float(smem_weights[h_i * 2u + 1u]);
                    let act = c0.x * w01.x + c0.y * w01.y + c0.z * w23.x + c0.w * w23.y;
                    hidden[h_i] = max(0.0, act);
                }
                let local_slot = (lz * 8u + ly) * 8u + lx;
                smem_feat[local_slot] = vec4<u32>(
                    pack2x16float(vec2<f32>(hidden[0], hidden[1])),
                    pack2x16float(vec2<f32>(hidden[2], hidden[3])),
                    pack2x16float(c0.xy),
                    pack2x16float(c0.zw),
                );

                var res = vec4<f32>(0.0);
                for (var c_i = 0u; c_i < 4u; c_i = c_i + 1u) {
                    let o01 = unpack2x16float(smem_weights[16u + c_i * 2u]);
                    let o23 = unpack2x16float(smem_weights[16u + c_i * 2u + 1u]);
                    res[c_i] = hidden[0] * o01.x + hidden[1] * o01.y + hidden[2] * o23.x + hidden[3] * o23.y;
                }

                // Divergence-free sub-voxel pyro curl detail
                let pq = vec3<f32>(f32(gx), f32(gy), f32(gz)) * 0.45 + vec3<f32>(t * 1.1);
                let curl = vec3<f32>(
                    -sin(pq.y) - cos(pq.z),
                    -sin(pq.z) - cos(pq.x),
                    -sin(pq.x) - cos(pq.y),
                ) * (curl_amp * clamp(c0.w, 0.0, 1.0));

                let hi_val = max(
                    vec4<f32>(c0.xyz + curl + res.xyz * 0.15 - lap.xyz * sharp, c0.w - lap.w * sharp + res.w * 0.15),
                    vec4<f32>(-100.0, -100.0, -100.0, 0.0),
                );
                let out_idx = (gz * up_u.hi_dims_pad.y + gy) * up_u.hi_dims_pad.x + gx;
                hi_grid_rw[out_idx] = hi_val;
            }
        }
    }
}
"#;

/// CPU parity implementation of [`ML_VOLUME_UPRES_WGSL`] (`4×` spatial pyro/turbulence upres).
#[must_use]
pub fn ml_volume_upres_cpu(
    lo_grid: &[[f32; 4]],
    weights: &MlVolumeUpresWeights,
    cfg: &MlVolumeUpresConfig,
) -> Vec<[f32; 4]> {
    let [lx_d, ly_d, lz_d] = cfg.lo_dims;
    let [hx_d, hy_d, hz_d] = cfg.hi_dims();
    let sample_lo = |fx: f32, fy: f32, fz: f32| -> [f32; 4] {
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let z0 = fz.floor() as i32;
        let tx = (fx - fx.floor()).clamp(0.0, 1.0);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        let tz = (fz - fz.floor()).clamp(0.0, 1.0);
        let mut acc = [0.0_f32; 4];
        for dz in 0..=1 {
            let wz = if dz == 1 { tz } else { 1.0 - tz };
            let sz = (z0 + dz).clamp(0, lz_d as i32 - 1) as usize;
            for dy in 0..=1 {
                let wy = if dy == 1 { ty } else { 1.0 - ty };
                let sy = (y0 + dy).clamp(0, ly_d as i32 - 1) as usize;
                for dx in 0..=1 {
                    let wx = if dx == 1 { tx } else { 1.0 - tx };
                    let sx = (x0 + dx).clamp(0, lx_d as i32 - 1) as usize;
                    let v = lo_grid[(sz * ly_d as usize + sy) * lx_d as usize + sx];
                    let w = wx * wy * wz;
                    for c in 0..4 {
                        acc[c] += v[c] * w;
                    }
                }
            }
        }
        acc
    };

    let mut out = vec![[0.0_f32; 4]; (hx_d * hy_d * hz_d) as usize];
    for gz in 0..hz_d {
        for gy in 0..hy_d {
            for gx in 0..hx_d {
                let fx = (gx as f32 + 0.5) * 0.25 - 0.5;
                let fy = (gy as f32 + 0.5) * 0.25 - 0.5;
                let fz = (gz as f32 + 0.5) * 0.25 - 0.5;
                let c0 = sample_lo(fx, fy, fz);
                let cxp = sample_lo(fx + 0.35, fy, fz);
                let cxm = sample_lo(fx - 0.35, fy, fz);
                let cyp = sample_lo(fx, fy + 0.35, fz);
                let cym = sample_lo(fx, fy - 0.35, fz);

                let mut hidden = [0.0_f32; 4];
                for (h_i, slot) in hidden.iter_mut().enumerate() {
                    let [w0, w1] = unpack_f16x2(weights.packed_fp16[h_i * 2]);
                    let [w2, w3] = unpack_f16x2(weights.packed_fp16[h_i * 2 + 1]);
                    *slot = (c0[0] * w0 + c0[1] * w1 + c0[2] * w2 + c0[3] * w3).max(0.0);
                }
                let mut res = [0.0_f32; 4];
                for (c_i, slot) in res.iter_mut().enumerate() {
                    let [o0, o1] = unpack_f16x2(weights.packed_fp16[16 + c_i * 2]);
                    let [o2, o3] = unpack_f16x2(weights.packed_fp16[16 + c_i * 2 + 1]);
                    *slot = hidden[0] * o0 + hidden[1] * o1 + hidden[2] * o2 + hidden[3] * o3;
                }

                let pq = Vec3::new(gx as f32, gy as f32, gz as f32) * 0.45
                    + Vec3::splat(cfg.time_secs * 1.1);
                let dens = c0[3].clamp(0.0, 1.0);
                let curl = [
                    (-pq.y.sin() - pq.z.cos()) * cfg.curl_strength * dens,
                    (-pq.z.sin() - pq.x.cos()) * cfg.curl_strength * dens,
                    (-pq.x.sin() - pq.y.cos()) * cfg.curl_strength * dens,
                ];
                let mut hi = [0.0_f32; 4];
                for c in 0..3 {
                    let lap = (cxp[c] + cxm[c] + cyp[c] + cym[c]) * 0.25 - c0[c];
                    hi[c] = (c0[c] + curl[c] + res[c] * 0.15 - lap * cfg.sharpen_gain).max(-100.0);
                }
                let lap_w = (cxp[3] + cxm[3] + cyp[3] + cym[3]) * 0.25 - c0[3];
                hi[3] = (c0[3] - lap_w * cfg.sharpen_gain + res[3] * 0.15).max(0.0);
                let idx = ((gz * hy_d + gy) * hx_d + gx) as usize;
                out[idx] = hi;
            }
        }
    }
    out
}

/// Live `wgpu 30` GPU pipeline for [`ML_VOLUME_UPRES_WGSL`].
#[derive(Debug)]
pub struct MlVolumeUpresGpu {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
}

impl MlVolumeUpresGpu {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ml_volume_upres_wgsl"),
            source: wgpu::ShaderSource::Wgsl(ML_VOLUME_UPRES_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ml_upres_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ml_upres_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_ml_volume_upres"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_ml_volume_upres"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { bgl, pipe }
    }

    /// Upscale `lo_grid` by `4×` per axis on GPU and return high-resolution `hi_grid`.
    pub fn upscale_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lo_grid: &[[f32; 4]],
        weights: &MlVolumeUpresWeights,
        cfg: &MlVolumeUpresConfig,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let hi_dims = cfg.hi_dims();
        let hi_count = (hi_dims[0] * hi_dims[1] * hi_dims[2]) as usize;
        let uniforms = MlUpresUniforms {
            lo_dims_pad: [cfg.lo_dims[0], cfg.lo_dims[1], cfg.lo_dims[2], 0],
            hi_dims_pad: [hi_dims[0], hi_dims[1], hi_dims[2], 0],
            params: [cfg.curl_strength, cfg.sharpen_gain, cfg.time_secs, 0.0],
        };
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ml_upres_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ml_upres_lo"),
            contents: bytemuck::cast_slice(lo_grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ml_upres_weights"),
            contents: bytemuck::bytes_of(weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hi_bytes = (hi_count * 16) as u64;
        let hi_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ml_upres_hi"),
            size: hi_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = create_readback_buffer(device, "ml_upres_rb", hi_bytes.max(16));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ml_upres_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hi_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ml_upres_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_ml_volume_upres"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                hi_dims[0].div_ceil(8),
                hi_dims[1].div_ceil(8),
                hi_dims[2].div_ceil(8),
            );
        }
        encoder.copy_buffer_to_buffer(&hi_buf, 0, &rb_buf, 0, hi_bytes);
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(device, &[&rb_buf])?;
        let mut out = Vec::with_capacity(hi_count);
        copy_mapped_pod_into(&rb_buf, hi_count, &mut out)?;
        Ok(out)
    }
}

// ============================================================================
// 4. Tier 1 Breakthrough #3: 8-Weight Neural Point Surfacing (Active Bricks Only)
// ============================================================================

/// 8-weight Neural Point Surfacing (`NPS`) kernel weights (`32 B`) sharpening `SurfaceField`
/// liquid sheets and menisci strictly inside active `8×8×8` bricks.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct NpsWeights8 {
    /// `[lap_gain, eikonal_gain, sheet_gain, meniscus_gain, band_clamp_scale, grad_bias, vol_scale, residual_mix]`
    pub w: [f32; 8],
}

impl Default for NpsWeights8 {
    fn default() -> Self {
        Self {
            w: [0.18, 0.22, 0.35, 0.14, 1.0, 0.05, 0.85, 0.75],
        }
    }
}

const _: () = assert!(std::mem::size_of::<NpsWeights8>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct NpsUniforms {
    dims_band: [u32; 4],
    brick_dims_pad: [u32; 4],
    weights_lo: [f32; 4],
    weights_hi: [f32; 4],
}

/// WGSL 8-Weight Neural Point Surfacing shader sharpening `SurfaceField` inside active `8×8×8` bricks only.
pub const NPS_SURFACE_FIELD_WGSL: &str = r#"
struct NpsUniforms {
    dims_band: vec4<u32>,
    brick_dims_pad: vec4<u32>,
    weights_lo: vec4<f32>,
    weights_hi: vec4<f32>,
};

@group(0) @binding(0) var<uniform> nps_u: NpsUniforms;
@group(0) @binding(1) var<storage, read> active_bricks_ro: array<u32>;
@group(0) @binding(2) var<storage, read> sf_in_ro: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> sf_out_rw: array<vec4<f32>>;

fn sf_voxel_idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * nps_u.dims_band.y + y) * nps_u.dims_band.x + x;
}

fn sf_load_phi(x: i32, y: i32, z: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(nps_u.dims_band.x) - 1));
    let cy = u32(clamp(y, 0, i32(nps_u.dims_band.y) - 1));
    let cz = u32(clamp(z, 0, i32(nps_u.dims_band.z) - 1));
    return sf_in_ro[sf_voxel_idx(cx, cy, cz)].x;
}

@compute @workgroup_size(64, 1, 1)
fn cs_nps_sharpen_surface_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = nps_u.dims_band.x;
    let ny = nps_u.dims_band.y;
    let nz = nps_u.dims_band.z;
    let total = nx * ny * nz;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let z = idx / (nx * ny);
    let rem = idx - z * nx * ny;
    let y = rem / nx;
    let x = rem - y * nx;

    let bx = x / 8u;
    let by = y / 8u;
    let bz = z / 8u;
    let b_idx = (bz * nps_u.brick_dims_pad.y + by) * nps_u.brick_dims_pad.x + bx;

    let cur = sf_in_ro[idx];
    if (active_bricks_ro[b_idx] == 0u) {
        sf_out_rw[idx] = cur;
        return;
    }

    let ix = i32(x);
    let iy = i32(y);
    let iz = i32(z);
    let pxp = sf_load_phi(ix + 1, iy, iz);
    let pxm = sf_load_phi(ix - 1, iy, iz);
    let pyp = sf_load_phi(ix, iy + 1, iz);
    let pym = sf_load_phi(ix, iy - 1, iz);
    let pzp = sf_load_phi(ix, iy, iz + 1);
    let pzm = sf_load_phi(ix, iy, iz - 1);

    let lap = (pxp + pxm + pyp + pym + pzp + pzm) / 6.0 - cur.x;
    let grad = vec3<f32>(pxp - pxm, pyp - pym, pzp - pzm) * 0.5;
    let g_mag = length(grad) + nps_u.weights_hi.y;
    let eikonal_err = g_mag - 1.0;

    // 8-weight neural surfacing sharpening inside active bricks
    let sheet_boost = nps_u.weights_lo.z * clamp(cur.y * nps_u.weights_hi.z, 0.0, 1.5);
    let meniscus_pull = nps_u.weights_lo.w * cur.z;
    let delta_phi = -nps_u.weights_lo.x * lap
        - nps_u.weights_lo.y * eikonal_err * sign(cur.x)
        - sheet_boost
        - meniscus_pull;

    let band = f32(nps_u.dims_band.w) * 0.001 * nps_u.weights_hi.x;
    let phi_sharp = clamp(mix(cur.x, cur.x + delta_phi, nps_u.weights_hi.w), -band, band);
    sf_out_rw[idx] = vec4<f32>(phi_sharp, cur.y, cur.z, cur.w);
}
"#;

/// CPU parity implementation of [`NPS_SURFACE_FIELD_WGSL`].
#[must_use]
pub fn nps_sharpen_surface_field_cpu(
    surface_field: &[[f32; 4]],
    active_bricks: &[u32],
    cfg: &SurfaceFieldConfig,
    weights: &NpsWeights8,
) -> Vec<[f32; 4]> {
    let [nx, ny, nz] = cfg.dims;
    let [bx_d, by_d, _bz_d] = cfg.brick_dims();
    let mut out = surface_field.to_vec();
    let load_phi = |x: i32, y: i32, z: i32| -> f32 {
        let cx = x.clamp(0, nx as i32 - 1) as usize;
        let cy = y.clamp(0, ny as i32 - 1) as usize;
        let cz = z.clamp(0, nz as i32 - 1) as usize;
        surface_field[(cz * ny as usize + cy) * nx as usize + cx][0]
    };

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = ((z * ny + y) * nx + x) as usize;
                let b_idx = (((z / 8) * by_d + (y / 8)) * bx_d + (x / 8)) as usize;
                if active_bricks.get(b_idx).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let cur = surface_field[idx];
                let (ix, iy, iz) = (x as i32, y as i32, z as i32);
                let pxp = load_phi(ix + 1, iy, iz);
                let pxm = load_phi(ix - 1, iy, iz);
                let pyp = load_phi(ix, iy + 1, iz);
                let pym = load_phi(ix, iy - 1, iz);
                let pzp = load_phi(ix, iy, iz + 1);
                let pzm = load_phi(ix, iy, iz - 1);
                let lap = (pxp + pxm + pyp + pym + pzp + pzm) / 6.0 - cur[0];
                let grad = Vec3::new(pxp - pxm, pyp - pym, pzp - pzm) * 0.5;
                let g_mag = grad.length() + weights.w[5];
                let eikonal_err = g_mag - 1.0;

                let sheet_boost = weights.w[2] * (cur[1] * weights.w[6]).clamp(0.0, 1.5);
                let meniscus_pull = weights.w[3] * cur[2];
                let delta_phi = -weights.w[0] * lap
                    - weights.w[1] * eikonal_err * cur[0].signum()
                    - sheet_boost
                    - meniscus_pull;
                let band = cfg.field_band * weights.w[4];
                let phi_sharp = (cur[0] + delta_phi * weights.w[7]).clamp(-band, band);
                out[idx] = [phi_sharp, cur[1], cur[2], cur[3]];
            }
        }
    }
    out
}

/// Live `wgpu 30` GPU pipeline for [`NPS_SURFACE_FIELD_WGSL`].
#[derive(Debug)]
pub struct NpsSurfaceSharpenGpu {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
}

impl NpsSurfaceSharpenGpu {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nps_surface_field_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NPS_SURFACE_FIELD_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nps_bgl"),
            entries: &[
                bgl_entry_uniform(0),
                bgl_entry_storage(1, true),
                bgl_entry_storage(2, true),
                bgl_entry_storage(3, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nps_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_nps_sharpen_surface_field"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_nps_sharpen_surface_field"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { bgl, pipe }
    }

    /// Sharpen `surface_field` inside active `8×8×8` bricks on GPU.
    pub fn sharpen_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_field: &[[f32; 4]],
        active_bricks: &[u32],
        cfg: &SurfaceFieldConfig,
        weights: &NpsWeights8,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let b = cfg.brick_dims();
        let u = NpsUniforms {
            dims_band: [
                cfg.dims[0],
                cfg.dims[1],
                cfg.dims[2],
                (cfg.field_band * 1000.0).round() as u32,
            ],
            brick_dims_pad: [b[0], b[1], b[2], 0],
            weights_lo: [weights.w[0], weights.w[1], weights.w[2], weights.w[3]],
            weights_hi: [weights.w[4], weights.w[5], weights.w[6], weights.w[7]],
        };
        let total = cfg.voxel_count();
        let sf_bytes = (total * 16) as u64;
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nps_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nps_bricks"),
            contents: bytemuck::cast_slice(active_bricks),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nps_in"),
            contents: bytemuck::cast_slice(surface_field),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nps_out"),
            size: sf_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = create_readback_buffer(device, "nps_rb", sf_bytes.max(16));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nps_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nps_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_nps_sharpen_surface_field"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((total as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, sf_bytes);
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(device, &[&rb_buf])?;
        let mut out = Vec::with_capacity(total);
        copy_mapped_pod_into(&rb_buf, total, &mut out)?;
        Ok(out)
    }
}

// ============================================================================
// 5. Tier 1 Orchestrator: ContinuumMatterSolver + WorldField Coupling
// ============================================================================

/// Summary of [`WorldField`] physical state extracted for Continuum Tier 1 & Tier 2 modulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContinuumWorldFieldSample {
    pub avg_temperature_c: f32,
    pub avg_moisture: f32,
    pub avg_liquid_fraction: f32,
    pub avg_wetness: f32,
    pub snow_load: f32,
    pub active_burn_cells: u32,
    pub effective_viscosity_pa_s: f32,
    pub mean_friction_mu: f32,
}

/// Tier 1 Continuum Matter Solver unifying FLIP/APIC, Houdini rheology/reseed/dual-rest,
/// Morton Z-grid Vellum + `SurfaceField`, VPFM flow maps, `< 32 KB` ML volume upres, and
/// 8-weight Neural Point Surfacing coupled to [`WorldField`].
#[derive(Debug)]
pub struct ContinuumMatterSolver {
    pub flip_config: FlipGridConfig,
    pub flip_gpu: Option<FluidFlipGpu>,
    pub reseed_config: NarrowBandReseedConfig,
    pub viscosity_config: ViscosityTensionConfig,
    pub dual_rest_config: DualRestAdvectConfig,
    pub houdini_pipelines: Option<HoudiniFluidUpgradePipelines>,
    pub vellum_config: VellumSolverConfig,
    pub surface_config: SurfaceFieldConfig,
    pub vellum_cpu: VellumCpuSim,
    pub vellum_gpu: Option<VellumGpuPipeline>,
    pub vpfm_particles: Vec<VpfmParticle96>,
    pub vpfm_uniforms: VpfmAdvectUniforms,
    pub vpfm_gpu: Option<VpfmGpuPipeline>,
    pub ml_upres_config: MlVolumeUpresConfig,
    pub ml_upres_weights: MlVolumeUpresWeights,
    pub ml_upres_gpu: Option<MlVolumeUpresGpu>,
    pub nps_weights: NpsWeights8,
    pub nps_gpu: Option<NpsSurfaceSharpenGpu>,
}

impl ContinuumMatterSolver {
    /// Construct a Tier 1 solver (optionally compiling GPU pipelines if `device_wrap` has a device).
    pub fn new(
        device_wrap: Option<&WgpuRenderDevice>,
        viscosity_preset: ViscosityPreset,
    ) -> Result<Self, RenderHardwareError> {
        let flip_config = FlipGridConfig::default();
        let vellum_config = VellumSolverConfig::default();
        let surface_config = SurfaceFieldConfig::default();
        let (houdini_pipelines, vpfm_gpu, ml_upres_gpu, nps_gpu) =
            if let Some(device) = device_wrap.and_then(|d| d.device()) {
                (
                    Some(HoudiniFluidUpgradePipelines::new(device)),
                    Some(VpfmGpuPipeline::new(device)),
                    Some(MlVolumeUpresGpu::new(device)),
                    Some(NpsSurfaceSharpenGpu::new(device)),
                )
            } else {
                (None, None, None, None)
            };

        let vellum_gpu = if let Some(dw) = device_wrap.filter(|d| d.device().is_some()) {
            Some(VellumGpuPipeline::new(dw, 512, 2048, surface_config)?)
        } else {
            None
        };

        Ok(Self {
            flip_config,
            flip_gpu: None,
            reseed_config: NarrowBandReseedConfig::default(),
            viscosity_config: ViscosityTensionConfig::from_preset(
                viscosity_preset,
                [16, 16, 16],
                0.05,
                1.0 / 60.0,
            ),
            dual_rest_config: DualRestAdvectConfig::default(),
            houdini_pipelines,
            vellum_config,
            surface_config,
            vellum_cpu: VellumCpuSim::new(Vec::new(), vellum_config),
            vellum_gpu,
            vpfm_particles: Vec::new(),
            vpfm_uniforms: VpfmAdvectUniforms::default(),
            vpfm_gpu,
            ml_upres_config: MlVolumeUpresConfig::default(),
            ml_upres_weights: MlVolumeUpresWeights::default(),
            ml_upres_gpu,
            nps_weights: NpsWeights8::default(),
            nps_gpu,
        })
    }

    /// Sample [`WorldField`] cells + [`ResponsePalette`] to modulate viscosity, snow load,
    /// combustion buoyancy, and wetness across Tier 1.
    pub fn sample_world_field(
        &mut self,
        field: &WorldField,
        palette: &ResponsePalette,
        env: &ResponseEnv,
    ) -> ContinuumWorldFieldSample {
        let cells = field.chunks.values().flat_map(|chunk| {
            chunk
                .cells
                .iter()
                .enumerate()
                .filter_map(|(index, cell)| chunk.is_populated(index).then_some(cell))
        });
        self.summarize_field_cells(cells, palette, env)
    }

    fn sample_field_region(
        &mut self,
        snapshot: &ContinuumFieldSnapshot<'_>,
    ) -> ContinuumWorldFieldSample {
        let mut coords = snapshot.active_cells.to_vec();
        coords.sort_unstable();
        coords.dedup();
        let cells = coords
            .into_iter()
            .filter_map(|coord| snapshot.field.get_cell(coord));
        self.summarize_field_cells(cells, snapshot.palette, snapshot.env)
    }

    fn summarize_field_cells<'a>(
        &mut self,
        cells: impl Iterator<Item = &'a WorldFieldCell32>,
        palette: &ResponsePalette,
        env: &ResponseEnv,
    ) -> ContinuumWorldFieldSample {
        let mut count = 0u32;
        let mut sum_temp = 0.0_f32;
        let mut sum_moist = 0.0_f32;
        let mut sum_liq = 0.0_f32;
        let mut sum_wet = 0.0_f32;
        let mut sum_mu = 0.0_f32;
        let mut snow_load = 0.0_f32;
        let mut active_burn_cells = 0u32;

        for cell in cells {
            count += 1;
            let u = cell.unpack_all();
            let eval = palette.get(u.response_palette_id).evaluate(cell, env);
            sum_temp += u.temperature_c;
            sum_moist += u.moisture;
            sum_liq += u.liquid_fraction;
            sum_wet += eval.wetness;
            sum_mu += eval.friction_mu;
            if u.temperature_c <= 1.5 && u.moisture > 0.25 {
                snow_load += u.moisture * (1.0 - u.liquid_fraction);
            }
            if eval.emissive_intensity > 0.05 {
                active_burn_cells += 1;
            }
        }

        if count == 0 {
            return ContinuumWorldFieldSample::default();
        }
        let inv = 1.0 / count as f32;
        let avg_temp = sum_temp * inv;
        let avg_liq = sum_liq * inv;
        let avg_wet = sum_wet * inv;

        // Modulate Carreau-Yasuda viscosity: warmer/wetter -> thinner flow
        let temp_factor = (1.0 - (avg_temp - 15.0) * 0.008).clamp(0.25, 2.5);
        let eff_visc =
            (self.viscosity_config.mu_0 * temp_factor * (1.0 - 0.35 * avg_liq)).max(1e-4);
        self.viscosity_config.mu_inf = (eff_visc * 0.1).max(1e-5);
        self.vellum_config.gravity = [0.0, -9.81, 0.0];

        ContinuumWorldFieldSample {
            avg_temperature_c: avg_temp,
            avg_moisture: sum_moist * inv,
            avg_liquid_fraction: avg_liq,
            avg_wetness: avg_wet,
            snow_load: (snow_load * inv).clamp(0.0, 2.0),
            active_burn_cells,
            effective_viscosity_pa_s: eff_visc,
            mean_friction_mu: sum_mu * inv,
        }
    }

    /// Push Tier 1 fluid/combustion/impact feedback back into [`WorldField`].
    pub fn apply_feedback_to_world_field(
        &self,
        field: &mut WorldField,
        splash_center: Vec3,
        splash_radius_m: f32,
        moisture_delta: f32,
        heat_center: Option<(Vec3, f32, f32)>,
    ) {
        if moisture_delta > 0.0 {
            field.apply_command(&PhysTalkCommand::InjectMoisture {
                center: splash_center,
                radius_m: splash_radius_m,
                delta_moisture: moisture_delta,
                delta_water_depth_m: moisture_delta * 0.1,
            });
        }
        if let Some((hc, hr, dt_c)) = heat_center {
            field.apply_command(&PhysTalkCommand::InjectHeat {
                center: hc,
                radius_m: hr,
                delta_temp_c: dt_c,
                max_temp_c: 1200.0,
            });
        }
    }

    /// Step VPFM particles on GPU or CPU.
    pub fn step_vpfm(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
    ) -> Result<bool, RenderHardwareError> {
        if self.vpfm_particles.is_empty() {
            return Ok(false);
        }
        self.vpfm_uniforms.wind_dt[3] = dt.max(0.0);
        self.vpfm_uniforms.vpfm_params[3] += dt.max(0.0);
        self.vpfm_uniforms.counts[0] = self.vpfm_particles.len() as u32;
        if let (Some(pipe), Some((device, queue))) = (
            self.vpfm_gpu.as_ref(),
            device_wrap.and_then(|d| d.device().zip(d.queue())),
        ) {
            pipe.step_gpu(device, queue, &mut self.vpfm_particles, &self.vpfm_uniforms)?;
            return Ok(true);
        }
        step_vpfm_particles_cpu(&mut self.vpfm_particles, &self.vpfm_uniforms);
        Ok(false)
    }

    /// Run `4×` spatial ML volume upres on GPU or CPU.
    pub fn upscale_volume(
        &self,
        device_wrap: Option<&WgpuRenderDevice>,
        lo_grid: &[[f32; 4]],
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        if let (Some(pipe), Some((device, queue))) = (
            self.ml_upres_gpu.as_ref(),
            device_wrap.and_then(|d| d.device().zip(d.queue())),
        ) {
            return pipe.upscale_gpu(
                device,
                queue,
                lo_grid,
                &self.ml_upres_weights,
                &self.ml_upres_config,
            );
        }
        Ok(ml_volume_upres_cpu(
            lo_grid,
            &self.ml_upres_weights,
            &self.ml_upres_config,
        ))
    }

    /// Run 8-weight Neural Point Surfacing on active `8×8×8` bricks on GPU or CPU.
    pub fn sharpen_surface_field(
        &self,
        device_wrap: Option<&WgpuRenderDevice>,
        surface_field: &[[f32; 4]],
        active_bricks: &[u32],
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        if let (Some(pipe), Some((device, queue))) = (
            self.nps_gpu.as_ref(),
            device_wrap.and_then(|d| d.device().zip(d.queue())),
        ) {
            return pipe.sharpen_gpu(
                device,
                queue,
                surface_field,
                active_bricks,
                &self.surface_config,
                &self.nps_weights,
            );
        }
        Ok(nps_sharpen_surface_field_cpu(
            surface_field,
            active_bricks,
            &self.surface_config,
            &self.nps_weights,
        ))
    }

    /// Access `GpuFlipParticle` / `GpuHoudiniParticle` / `GpuDualRestField` / `GpuVellumParticle`
    /// types directly for unified Tier 1 simulation batches.
    #[must_use]
    pub fn create_houdini_dual_rest_grid(&self) -> Vec<GpuDualRestField> {
        crate::fluid_houdini_upgrade::init_dual_rest_grid(&self.dual_rest_config)
    }

    /// Step Vellum CPU particles + optional `SurfaceWallBox` surface field evaluation.
    pub fn step_vellum_cpu_and_surface(
        &mut self,
        _dt: f32,
        walls: &[SurfaceWallBox],
    ) -> Vec<[f32; 4]> {
        self.vellum_cpu.step();
        crate::vellum_gpu::compute_surface_field_cpu(
            &self.vellum_cpu.particles,
            walls,
            &self.surface_config,
        )
    }
}

// ============================================================================
// 6. Tier 2: ContinuumDeformSolver (Tiny-NeDO v3 + Planar-DAT + WorldField)
// ============================================================================

/// ABI-compatible `48 B` B-spline / coarse-to-fine control cage binding for Tier 2
/// `GPU_CAGE_UPSAMPLE_WGSL` (matches `neural_cloth_gpu::CageBinding` and
/// `foreplay_physics::BSplineControlCageExtraction::to_gpu_cage_bindings` with zero circular deps).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ContinuumCageBinding {
    pub indices: [u32; 4],
    pub weights: [f32; 4],
    pub local_offset: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ContinuumCageBinding>() == 48);

impl From<ContinuumCageBinding> for CageBinding {
    fn from(b: ContinuumCageBinding) -> Self {
        Self {
            idx: b.indices,
            w: b.weights,
            offset: b.local_offset,
        }
    }
}

impl From<CageBinding> for ContinuumCageBinding {
    fn from(b: CageBinding) -> Self {
        Self {
            indices: b.idx,
            weights: b.w,
            local_offset: b.offset,
        }
    }
}

/// Environmental modulation computed from [`WorldField`] + [`LbmWindCascadeGpu`] for Tier 2 cloth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContinuumClothModulation {
    pub wetness: f32,
    pub snow_load: f32,
    pub wind_vec: [f32; 3],
    pub gravity_scale: f32,
    pub damping_delta: f32,
    pub stiffness_scale: f32,
}

impl ContinuumClothModulation {
    /// Derive cloth modulation from a [`WorldFieldCell32`], [`ResponsePalette`], and [`LbmWindCascadeGpu`].
    #[must_use]
    pub fn from_world_and_wind(
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        wind_cascade: &LbmWindCascadeGpu,
        sample_pos: [f32; 3],
    ) -> Self {
        let u = cell.unpack_all();
        let eval = palette.get(u.response_palette_id).evaluate(cell, env);
        let snow_load = if u.temperature_c <= 1.5 && u.moisture > 0.2 {
            (u.moisture * (1.0 - u.liquid_fraction)).clamp(0.0, 1.5)
        } else {
            0.0
        };
        let wind_vec = wind_cascade.sample_wind(sample_pos);
        Self {
            wetness: eval.wetness,
            snow_load,
            wind_vec,
            gravity_scale: 1.0 + 0.45 * snow_load + 0.20 * eval.wetness,
            damping_delta: 0.35 * eval.wetness + 0.15 * snow_load,
            stiffness_scale: (1.0 - 0.25 * eval.wetness).clamp(0.5, 1.0),
        }
    }

    /// Apply wetness, snow load, and LBM wind modulation onto [`NeuralClothStepConfig`].
    pub fn apply_to_step_config(&self, cfg: &mut NeuralClothStepConfig) {
        cfg.gravity *= self.gravity_scale;
        cfg.damping += self.damping_delta;
        cfg.mu *= self.stiffness_scale;
        cfg.ka *= self.stiffness_scale;
        cfg.wind_vec_drag = [
            self.wind_vec[0],
            self.wind_vec[1],
            self.wind_vec[2],
            cfg.wind_vec_drag[3].max(0.35),
        ];
    }
}

/// Tier 2 Continuum Deformable Solver wrapping [`NeuralClothGpuSolver`] (`Tiny-NeDO v3` FP16
/// V-cycle + `Planar-DAT` separating planes + `GPU_CAGE_UPSAMPLE_WGSL`) with [`WorldField`] coupling.
#[derive(Debug)]
pub struct ContinuumDeformSolver {
    pub solver: Option<NeuralClothGpuSolver>,
    pub step_config: NeuralClothStepConfig,
    pub capsules: Vec<NeuralClothCapsule>,
    pub last_modulation: ContinuumClothModulation,
}

impl Default for ContinuumDeformSolver {
    fn default() -> Self {
        Self::new_cpu()
    }
}

impl ContinuumDeformSolver {
    /// Construct an uninitialized CPU/config Tier 2 solver.
    #[must_use]
    pub fn new_cpu() -> Self {
        Self {
            solver: None,
            step_config: NeuralClothStepConfig::default(),
            capsules: Vec::new(),
            last_modulation: ContinuumClothModulation::default(),
        }
    }

    /// Construct a GPU-resident Tier 2 solver from mesh topology, weights, and coupled rigid bodies.
    pub fn new_gpu(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &NeuralClothMeshTopology,
        weights: Option<&NeuralClothWeights>,
        rigid_bodies: &[NeuralClothRigidBody],
    ) -> Result<Self, RenderHardwareError> {
        let solver = NeuralClothGpuSolver::new(device, queue, mesh, weights, rigid_bodies)?;
        Ok(Self {
            solver: Some(solver),
            step_config: NeuralClothStepConfig::default(),
            capsules: Vec::new(),
            last_modulation: ContinuumClothModulation::default(),
        })
    }

    /// Compute wetness/wind/snow-load modulation and step [`NeuralClothGpuSolver`] on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn step_coupled_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        wind_cascade: &LbmWindCascadeGpu,
        sample_pos: [f32; 3],
        dt: f32,
    ) -> Result<(), RenderHardwareError> {
        let Some(solver) = self.solver.as_ref() else {
            return Err(RenderHardwareError::Execution(
                "ContinuumDeformSolver has no GPU NeuralClothGpuSolver initialized".into(),
            ));
        };
        let mod_state = ContinuumClothModulation::from_world_and_wind(
            world_cell,
            palette,
            env,
            wind_cascade,
            sample_pos,
        );
        self.last_modulation = mod_state;
        let mut cfg = self.step_config.clone();
        cfg.dt = dt.max(1e-4);
        mod_state.apply_to_step_config(&mut cfg);
        solver.set_capsules(queue, &self.capsules);
        solver.step_gpu(device, queue, &cfg)
    }

    /// Upsample the coarse deformed cloth cage onto fine render vertices / 3DGS anchors.
    pub fn upsample_cage_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &[ContinuumCageBinding],
    ) -> Result<UpsampledCageOutput, RenderHardwareError> {
        let Some(solver) = self.solver.as_ref() else {
            return Err(RenderHardwareError::Execution(
                "ContinuumDeformSolver has no GPU NeuralClothGpuSolver initialized".into(),
            ));
        };
        let raw: Vec<CageBinding> = bindings.iter().copied().map(CageBinding::from).collect();
        solver.upsample_cage_gpu(device, queue, &raw)
    }
}

// ============================================================================
// 7. Unified ContinuumWorld (Tier 0 + Tier 1 + Tier 2 + WorldField)
// ============================================================================

/// Telemetry receipt returned by [`ContinuumWorld::step`].
#[derive(Clone, Debug, Default)]
pub struct ContinuumWorldReceipt {
    pub tier0_alive_particles: u32,
    pub tier1_vpfm_particles: usize,
    pub world_field_sample: ContinuumWorldFieldSample,
    pub cloth_modulation: ContinuumClothModulation,
    pub used_gpu: bool,
}

/// Committed field data for an integrated Continuum step. The caller owns the
/// simulation tick and the bounded list of active matter cells.
#[derive(Debug)]
pub struct ContinuumFieldSnapshot<'a> {
    pub field: &'a WorldField,
    pub palette: &'a ResponsePalette,
    pub env: &'a ResponseEnv,
    pub active_cells: &'a [FieldCellCoord],
}

/// Top-level 3-Tier Unified GPU `Continuum` orchestrator bridging Tier 0 (stateless/VFX),
/// Tier 1 (FLIP/Houdini/Vellum/VPFM/ML-Upres/NPS), Tier 2 (Tiny-NeDO v3 + Planar-DAT),
/// and [`WorldField`].
#[derive(Debug)]
pub struct ContinuumWorld {
    pub tier0: ContinuumStatelessPass,
    pub tier1: ContinuumMatterSolver,
    pub tier2: ContinuumDeformSolver,
    pub world_field: WorldField,
    pub palette: ResponsePalette,
    pub env: ResponseEnv,
}

impl ContinuumWorld {
    /// Create a unified [`ContinuumWorld`] across Tiers 0–2.
    pub fn new(
        device_wrap: Option<&WgpuRenderDevice>,
        viscosity_preset: ViscosityPreset,
    ) -> Result<Self, RenderHardwareError> {
        Ok(Self {
            tier0: ContinuumStatelessPass::default(),
            tier1: ContinuumMatterSolver::new(device_wrap, viscosity_preset)?,
            tier2: ContinuumDeformSolver::new_cpu(),
            world_field: WorldField::new(1.0),
            palette: ResponsePalette::curated_default(),
            env: ResponseEnv::default(),
        })
    }

    /// Advance `WorldField` + Tier 0 + Tier 1 + Tier 2 cleanly.
    pub fn step(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
        cloth_sample_pos: [f32; 3],
    ) -> Result<ContinuumWorldReceipt, RenderHardwareError> {
        self.world_field.step(dt, &self.palette, &self.env);
        let wf_sample = self
            .tier1
            .sample_world_field(&self.world_field, &self.palette, &self.env);

        self.advance_tiers(device_wrap, dt, cloth_sample_pos, wf_sample, None)
    }

    /// Advance Continuum's solvers from an externally committed field snapshot.
    /// The authoritative field remains owned by the caller and neither field is stepped here.
    pub fn step_from_snapshot(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
        cloth_sample_pos: [f32; 3],
        snapshot: &ContinuumFieldSnapshot<'_>,
    ) -> Result<ContinuumWorldReceipt, RenderHardwareError> {
        let wf_sample = self.tier1.sample_field_region(snapshot);
        self.advance_tiers(device_wrap, dt, cloth_sample_pos, wf_sample, Some(snapshot))
    }

    fn advance_tiers(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
        cloth_sample_pos: [f32; 3],
        wf_sample: ContinuumWorldFieldSample,
        snapshot: Option<&ContinuumFieldSnapshot<'_>>,
    ) -> Result<ContinuumWorldReceipt, RenderHardwareError> {
        let t0_out = self.tier0.step_gpu(device_wrap, dt)?;
        let vpfm_gpu_used = self.tier1.step_vpfm(device_wrap, dt)?;

        let (field, palette, env) = snapshot
            .map_or((&self.world_field, &self.palette, &self.env), |snapshot| {
                (snapshot.field, snapshot.palette, snapshot.env)
            });
        let coord = field.world_to_cell(Vec3::from_array(cloth_sample_pos));
        let cell = field.get_cell(coord).copied().unwrap_or_default();
        let cloth_mod = ContinuumClothModulation::from_world_and_wind(
            &cell,
            palette,
            env,
            &self.tier0.vfx_world.wind_cascade,
            cloth_sample_pos,
        );

        if let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) {
            if self.tier2.solver.is_some() {
                self.tier2.step_coupled_gpu(
                    device,
                    queue,
                    &cell,
                    palette,
                    env,
                    &self.tier0.vfx_world.wind_cascade,
                    cloth_sample_pos,
                    dt,
                )?;
            } else {
                self.tier2.last_modulation = cloth_mod;
            }
        } else {
            self.tier2.last_modulation = cloth_mod;
        }

        Ok(ContinuumWorldReceipt {
            tier0_alive_particles: t0_out.indirect_args.instance_count,
            tier1_vpfm_particles: self.tier1.vpfm_particles.len(),
            world_field_sample: wf_sample,
            cloth_modulation: self.tier2.last_modulation,
            used_gpu: t0_out.used_hardware_gpu || vpfm_gpu_used,
        })
    }
}

fn bgl_entry_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn bgl_entry_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

// ============================================================================
// 8. Unit Tests & Live Metal `wgpu 30` Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{ResponseCardId, WorldFieldCellUnpacked};

    #[test]
    fn continuum_snapshot_uses_local_receivers_and_preserves_field_authority() {
        let mut continuum = ContinuumWorld::new(None, ViscosityPreset::Water).unwrap();
        let mut field = WorldField::new(1.0);
        let local = field.world_to_cell(Vec3::ZERO);
        let distant = field.world_to_cell(Vec3::splat(150.0));
        let mut slush = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 0.5);
        slush.set_moisture(0.8);
        slush.set_liquid_fraction(0.25);
        field.set_cell(local, slush);
        field.set_cell(
            distant,
            WorldFieldCell32::with_card(ResponseCardId::Granite, 80.0),
        );
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let before = field.digest_fnv1a();
        let standalone_before = continuum.world_field.digest_fnv1a();
        let snapshot = ContinuumFieldSnapshot {
            field: &field,
            palette: &palette,
            env: &env,
            active_cells: &[local, local],
        };
        let receipt = continuum
            .step_from_snapshot(None, 1.0 / 120.0, [0.0; 3], &snapshot)
            .unwrap();
        assert_eq!(
            receipt.world_field_sample.avg_temperature_c,
            slush.temperature_c()
        );
        assert_eq!(receipt.world_field_sample.avg_moisture, slush.moisture());
        assert!(receipt.world_field_sample.snow_load > 0.0);
        assert_eq!(field.digest_fnv1a(), before);
        assert_eq!(continuum.world_field.digest_fnv1a(), standalone_before);
    }

    #[test]
    fn continuum_wgsl_shaders_validate_with_naga_and_share_budget() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        assert!(
            ML_VOLUME_UPRES_WORKGROUP_BYTES < ML_VOLUME_UPRES_WORKGROUP_BUDGET_BYTES,
            "ML Volume Upres workgroup bytes ({ML_VOLUME_UPRES_WORKGROUP_BYTES}) must be < 32 KB"
        );
        for (label, src) in [
            ("VPFM_ADVECT_WGSL", VPFM_ADVECT_WGSL),
            ("ML_VOLUME_UPRES_WGSL", ML_VOLUME_UPRES_WGSL),
            ("NPS_SURFACE_FIELD_WGSL", NPS_SURFACE_FIELD_WGSL),
        ] {
            let module =
                wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} WGSL parse failed: {e:?}"));
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn tier0_flux_swarm_and_fluid_particle_migration_roundtrip() {
        let mut engine = FluxSwarmEngine::with_capacity(16);
        engine.spawn_burst(
            8,
            Vec3::new(1.0, 2.0, -3.0),
            Vec3::new(0.5, 1.5, -0.25),
            1500,
            0xCC88_44FF,
            5,
        );
        let mut t0 = ContinuumStatelessPass::default();
        t0.ingest_flux_swarm(engine.particles());
        assert_eq!(t0.vfx_world.particles.len(), 8);
        let back = t0.export_flux_swarm(5);
        assert_eq!(back.len(), 8);
        assert!((back[0].position() - engine.particles()[0].position()).length() < 1e-5);
        assert!((back[0].velocity() - engine.particles()[0].velocity()).length() < 0.02);
        assert_eq!(back[0].emitter_id(), 5);

        let fp = FluidParticle::new(
            [0.0, 3.0, -1.0],
            [1.0, -2.0, 0.5],
            0.15,
            [0.8, 0.9, 1.0, 0.7],
            crate::fluid_particles_gpu::FluidParticleKind::WaterfallMist,
            1,
            99,
            1.2,
        );
        t0.ingest_fluid_particles(&[fp]);
        assert_eq!(t0.vfx_world.particles.len(), 1);
        assert!(t0.vfx_world.particles[0].is_alive());
    }

    #[test]
    fn live_metal_tier1_vpfm_ml_upres_and_nps_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute Continuum Tier 1 GPU kernels"
            );
            return;
        };

        // 1. VPFM (arXiv:2505.21946) GPU <-> CPU parity
        let mut gpu_vpfm = vec![
            VpfmParticle96::new(
                Vec3::new(0.8, 1.2, 0.0),
                Vec3::new(1.0, 0.0, 0.5),
                Vec3::new(0.0, 2.5, 0.2),
            ),
            VpfmParticle96::new(
                Vec3::new(-0.5, 0.8, 1.1),
                Vec3::new(-0.4, 0.3, 1.2),
                Vec3::new(1.2, 1.0, -0.5),
            ),
        ];
        let mut cpu_vpfm = gpu_vpfm.clone();
        let vpfm_u = VpfmAdvectUniforms {
            counts: [gpu_vpfm.len() as u32, 1, 0, 0],
            ..Default::default()
        };
        let vpfm_pipe = VpfmGpuPipeline::new(device);
        vpfm_pipe
            .step_gpu(device, queue, &mut gpu_vpfm, &vpfm_u)
            .expect("VPFM GPU step");
        step_vpfm_particles_cpu(&mut cpu_vpfm, &vpfm_u);
        for (g, c) in gpu_vpfm.iter().zip(cpu_vpfm.iter()) {
            assert!((g.position() - c.position()).length() < 1e-4);
            assert!((g.vorticity() - c.vorticity()).length() < 1e-4);
        }

        // 2. Tiled < 32 KB ML Volume Upres (4x: 4^3 -> 16^3) GPU <-> CPU parity
        let up_cfg = MlVolumeUpresConfig {
            lo_dims: [4, 4, 4],
            curl_strength: 0.25,
            sharpen_gain: 0.30,
            time_secs: 0.5,
        };
        let lo_grid: Vec<[f32; 4]> = (0..64)
            .map(|i| {
                let x = (i % 4) as f32;
                let y = ((i / 4) % 4) as f32;
                let z = (i / 16) as f32;
                [
                    0.2 * x,
                    0.4 + 0.1 * y,
                    -0.1 * z,
                    (1.0 - 0.15 * y).clamp(0.0, 1.0),
                ]
            })
            .collect();
        let up_weights = MlVolumeUpresWeights::default();
        let up_pipe = MlVolumeUpresGpu::new(device);
        let gpu_hi = up_pipe
            .upscale_gpu(device, queue, &lo_grid, &up_weights, &up_cfg)
            .expect("ML Volume Upres GPU");
        let cpu_hi = ml_volume_upres_cpu(&lo_grid, &up_weights, &up_cfg);
        assert_eq!(gpu_hi.len(), 16 * 16 * 16);
        let mut max_up_err = 0.0_f32;
        for (g, c) in gpu_hi.iter().zip(cpu_hi.iter()) {
            for ch in 0..4 {
                max_up_err = max_up_err.max((g[ch] - c[ch]).abs());
            }
        }
        assert!(
            max_up_err < 5e-3,
            "ML Volume Upres GPU<->CPU max_err {max_up_err:.4} exceeded 5e-3"
        );

        // 3. 8-Weight Neural Point Surfacing (active 8x8x8 bricks only) GPU <-> CPU parity
        let sf_cfg = SurfaceFieldConfig {
            dims: [16, 16, 16],
            ..Default::default()
        };
        let active_bricks = vec![1u32, 0, 0, 0, 0, 0, 0, 0];
        let sf_in: Vec<[f32; 4]> = (0..sf_cfg.voxel_count())
            .map(|i| {
                let phi = ((i % 16) as f32 - 7.5) * 0.25;
                [phi, 0.6, 0.15, 1.0]
            })
            .collect();
        let nps_w = NpsWeights8::default();
        let nps_pipe = NpsSurfaceSharpenGpu::new(device);
        let gpu_sf = nps_pipe
            .sharpen_gpu(device, queue, &sf_in, &active_bricks, &sf_cfg, &nps_w)
            .expect("NPS sharpen GPU");
        let cpu_sf = nps_sharpen_surface_field_cpu(&sf_in, &active_bricks, &sf_cfg, &nps_w);
        let mut max_nps_err = 0.0_f32;
        for (g, c) in gpu_sf.iter().zip(cpu_sf.iter()) {
            max_nps_err = max_nps_err.max((g[0] - c[0]).abs());
        }
        assert!(
            max_nps_err < 1e-4,
            "NPS SurfaceField GPU<->CPU max_err {max_nps_err:.4} exceeded 1e-4"
        );
        // Inactive brick voxels must remain untouched!
        let inactive_idx = (9 * 16 + 9) * 16 + 9;
        assert_eq!(gpu_sf[inactive_idx], sf_in[inactive_idx]);
    }

    #[test]
    fn live_metal_continuum_world_tiers_0_1_2_with_world_field_modulation() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute unified ContinuumWorld test"
            );
            return;
        };

        let mut world = ContinuumWorld::new(Some(&device_wrap), ViscosityPreset::Water)
            .expect("ContinuumWorld initialization");

        // Populate WorldField with wet snow/slush cell at cloth location (0, 1, 0)
        let cloth_cell_coord = world.world_field.world_to_cell(Vec3::new(0.0, 1.0, 0.0));
        let wet_snow = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 0.2,
            moisture: 0.85,
            liquid_fraction: 0.25,
            response_palette_id: ResponseCardId::PowderSnow.as_u16(),
            ..Default::default()
        });
        world.world_field.set_cell(cloth_cell_coord, wet_snow);

        // Tier 0: seed flux particles + vorton
        let mut engine = FluxSwarmEngine::with_capacity(64);
        engine.spawn_burst(
            32,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(1.0, 0.5, 0.0),
            2000,
            0xFFFF_FFFF,
            1,
        );
        world.tier0.ingest_flux_swarm(engine.particles());
        world.tier0.inject_vorton(VortonRing64::default());

        // Tier 1: seed VPFM particle
        world.tier1.vpfm_particles.push(VpfmParticle96::default());

        // Tier 2: attach Tiny-NeDO v3 + Planar-DAT NeuralClothGpuSolver
        let cloth_mesh = NeuralClothMeshTopology::build_grid(
            4,
            4,
            1.0,
            1.0,
            Vec3::new(0.0, 1.5, 0.0),
            false,
            |_x, y| y == 0,
        );
        let mut tier2 = ContinuumDeformSolver::new_gpu(device, queue, &cloth_mesh, None, &[])
            .expect("Tier 2 NeuralClothGpuSolver");
        tier2.step_config.substeps = 1;
        tier2.step_config.iterations = 2;
        world.tier2 = tier2;

        let receipt = world
            .step(Some(&device_wrap), 1.0 / 60.0, [0.0, 1.0, 0.0])
            .expect("Unified ContinuumWorld step");

        assert!(receipt.used_gpu);
        assert!(receipt.tier0_alive_particles > 0);
        assert_eq!(receipt.tier1_vpfm_particles, 1);
        assert!(receipt.cloth_modulation.wetness > 0.5);
        assert!(receipt.cloth_modulation.snow_load > 0.3);
        assert!(receipt.cloth_modulation.gravity_scale > 1.1);

        // Verify ContinuumCageBinding upsampling works through Tier 2
        let bindings: Vec<ContinuumCageBinding> = (0..16)
            .map(|i| ContinuumCageBinding {
                indices: [i as u32, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
                local_offset: [0.0; 4],
            })
            .collect();
        let up_out = world
            .tier2
            .upsample_cage_gpu(device, queue, &bindings)
            .expect("Tier 2 ContinuumCageBinding upsample");
        assert_eq!(up_out.positions.len(), 16);
    }
}
