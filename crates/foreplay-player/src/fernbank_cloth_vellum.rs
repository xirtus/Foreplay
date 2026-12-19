// SPDX-License-Identifier: MPL-2.0
//! Fernbank Convergence Neural Cloth, B-Spline Banner & Vellum Splash FX (`MPL-2.0`).
//!
//! Strictly gated to Convergence / Fernbank (`--fernbank`) runtime execution so Track H
//! (`--hyper`) garment rendering and simulation paths remain 100% untouched.
//!
//! Combines:
//! - **Hero garment (`TinyNedoDeformSolver`):** deterministic 3-level V-cycle neural cloth
//!   deformation with aerodynamic wind coupling and Planar-DAT collision safety.
//! - **Steam-Deck / iGPU LOD (`BSplineClothPatch`):** `6x6` cubic B-spline control grid
//!   (`36` control-point DOFs) sampled to a `24x24` smooth render mesh (`576` vertices = `16x`
//!   DOF compression) for banners and distant garments.
//! - **Zero-VRAM Procedural Textile Optics (`FabricMaterialUniforms`):** `LinenCrossHatch` /
//!   `DenimTwill` weave synthesis requiring `0` external texture bytes, modulated every step
//!   via [`apply_porosity_wetness`].
//! - **Local Splash Basin (`VellumCpuSim` + `SurfaceFieldConfig`):** lightweight two-way
//!   `FluidPbf` + `ClothXpbd` splash simulation and brick-skipped Zhu-Bridson surface config.

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use foreplay_physics::bspline_cloth::{BSplineClothPatch, BSplineRenderMesh};
use foreplay_physics::neural_deform::{
    AnisotropicClothMembrane, TinyNedoDeformSolver, TinyNedoV3Weights,
};
use foreplay_render::fabric_optics::{
    apply_porosity_wetness, FabricMaterialUniforms, FabricWeavePreset, WetnessModulation,
};
use foreplay_render::vellum_gpu::{
    ClothDistanceConstraint, ClothLraTether, GpuVellumParticle, SurfaceFieldConfig, VellumCpuSim,
    VellumMaterialKind, VellumSolverConfig,
};

/// Deterministic seed for [`TinyNedoV3Weights::procedural_default`] on the Fernbank hero garment.
pub const FERNBANK_NEDO_WEIGHTS_SEED: u64 = 0xFE2A_BA4C;

/// Control-grid resolution along U and V for [`BSplineClothPatch`] (`6x6 = 36` control DOFs).
pub const BANNER_CONTROL_GRID_DIM: usize = 6;

/// Sampled triangle mesh resolution along U and V (`24x24 = 576` vertices = `16x` DOF compression).
pub const BANNER_RENDER_MESH_DIM: usize = 24;

/// External weave texture byte budget for procedural [`FabricMaterialUniforms`] (always `0`).
pub const FERNBANK_EXTERNAL_WEAVE_TEXTURE_BYTES: usize = 0;

/// Garment simulation LOD tier used by Fernbank Convergence runtime rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FernbankClothLodTier {
    /// Full hero-garment simulation via [`TinyNedoDeformSolver`].
    #[default]
    HeroNeural,
    /// Steam-Deck / iGPU-friendly `6x6` cubic B-spline patch sampled to `24x24` vertices.
    PerformanceBSpline,
}

/// Telemetry & shader-ready state snapshot for [`FernbankClothAndVellumFx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankGarmentSnapshot {
    /// Active simulation LOD tier.
    pub lod_tier: FernbankClothLodTier,
    /// Render-mesh vertex count for the active LOD tier.
    pub vertex_count: usize,
    /// Simulated degree-of-freedom node count for the active LOD tier.
    pub dof_count: usize,
    /// Ratio `vertex_count / dof_count` (`16.0` for `PerformanceBSpline`, `1.0` for `HeroNeural`).
    pub dof_compression_ratio: f32,
    /// Active zero-VRAM procedural weave preset.
    pub active_weave: FabricWeavePreset,
    /// Effective fabric wetness in `[0.0, 1.0]`.
    pub effective_wetness: f32,
    /// Ratio of wet diffuse albedo sum to dry diffuse albedo sum (`1.0` when dry, `< 1.0` when wet).
    pub wet_albedo_scale: f32,
    /// Wetness-modulated linear RGB diffuse albedo.
    pub effective_diffuse_albedo: [f32; 3],
    /// External weave texture footprint in bytes (`0`).
    pub external_weave_texture_bytes: usize,
    /// `true` iff all hero garment vertices, B-spline control points, Vellum particles, and
    /// fabric modulation channels are finite.
    pub finite: bool,
}

/// Live Convergence (`--fernbank`) Cloth & Vellum multiphysics controller.
#[derive(Clone, Debug)]
pub struct FernbankClothAndVellumFx {
    /// Active garment simulation LOD tier (`HeroNeural` vs `PerformanceBSpline`).
    pub lod_tier: FernbankClothLodTier,
    /// Hero garment simulated via Tiny-NeDO v3 3-level V-cycle neural optimization.
    pub hero_garment: TinyNedoDeformSolver,
    /// `6x6` cubic B-spline cloth patch (`24x24` sampled render mesh = `16x` DOF compression).
    pub banner_patch: BSplineClothPatch,
    /// Active zero-VRAM procedural weave preset (`LinenCrossHatch` or `DenimTwill`, etc.).
    pub active_weave: FabricWeavePreset,
    /// GPU uniform block for procedural weave & porosity wetness shading (`0` external texture bytes).
    pub fabric_uniforms: FabricMaterialUniforms,
    /// Latest CPU-side [`apply_porosity_wetness`] modulation result.
    pub wetness_modulation: WetnessModulation,
    /// Local two-way `FluidPbf` + `ClothXpbd` Vellum splash basin.
    pub vellum_sim: VellumCpuSim,
    /// Zhu-Bridson brick-skipped 3D `SurfaceField` configuration snapshot for puddle/splash rendering.
    pub surface_field: SurfaceFieldConfig,
    /// Effective wetness in `[0.0, 1.0]` applied to fabric optics & Vellum wet cloth mass.
    effective_wetness: f32,
    /// Dry baseline RGB sum used to compute `wet_albedo_scale`.
    dry_albedo_sum: f32,
}

impl Default for FernbankClothAndVellumFx {
    fn default() -> Self {
        Self::new(FabricWeavePreset::LinenCrossHatch)
    }
}

impl FernbankClothAndVellumFx {
    /// Create a new [`FernbankClothAndVellumFx`] with the requested [`FabricWeavePreset`]
    /// (typically [`FabricWeavePreset::LinenCrossHatch`] or [`FabricWeavePreset::DenimTwill`]).
    #[must_use]
    pub fn new(weave_preset: FabricWeavePreset) -> Self {
        let hero_garment = build_hero_garment_solver();
        let banner_patch = build_banner_bspline_patch();
        let fabric_uniforms = FabricMaterialUniforms::from_preset(weave_preset).with_wetness(0.0);
        let dry_albedo_sum = fabric_uniforms.base_albedo_porosity[0]
            + fabric_uniforms.base_albedo_porosity[1]
            + fabric_uniforms.base_albedo_porosity[2];
        let wetness_modulation = evaluate_wetness_modulation(&fabric_uniforms);
        let vellum_sim = build_splash_basin_vellum();
        let surface_field = SurfaceFieldConfig {
            dims: [16, 16, 16],
            origin: [-0.4, 0.0, -0.4],
            voxel_size: 0.05,
            ..SurfaceFieldConfig::default()
        };

        Self {
            lod_tier: FernbankClothLodTier::HeroNeural,
            hero_garment,
            banner_patch,
            active_weave: weave_preset,
            fabric_uniforms,
            wetness_modulation,
            vellum_sim,
            surface_field,
            effective_wetness: 0.0,
            dry_albedo_sum,
        }
    }

    /// Builder-style helper to set the initial [`FernbankClothLodTier`].
    #[must_use]
    pub fn with_lod_tier(mut self, tier: FernbankClothLodTier) -> Self {
        self.lod_tier = tier;
        self
    }

    /// Switch the procedural textile weave preset (`0` external texture bytes) while preserving
    /// current effective wetness.
    pub fn set_weave_preset(&mut self, weave_preset: FabricWeavePreset) {
        self.active_weave = weave_preset;
        self.fabric_uniforms =
            FabricMaterialUniforms::from_preset(weave_preset).with_wetness(self.effective_wetness);
        self.dry_albedo_sum = self.fabric_uniforms.base_albedo_porosity[0]
            + self.fabric_uniforms.base_albedo_porosity[1]
            + self.fabric_uniforms.base_albedo_porosity[2];
        self.wetness_modulation = evaluate_wetness_modulation(&self.fabric_uniforms);
    }

    /// Synchronize fabric porosity wetness and `SurfaceFieldConfig` meniscus parameters without
    /// advancing physics integration.
    pub fn sync_wetness(&mut self, surface_wetness: f32) {
        let w = if surface_wetness.is_finite() {
            surface_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.effective_wetness = w;
        self.fabric_uniforms = self.fabric_uniforms.with_wetness(w);
        self.wetness_modulation = evaluate_wetness_modulation(&self.fabric_uniforms);
        self.surface_field.meniscus_height = 0.02 + 0.08 * w;
        self.surface_field.surface_radius = 0.10 + 0.04 * w;
        for p in &mut self.vellum_sim.particles {
            if p.material_kind() == VellumMaterialKind::ClothXpbd {
                p.vel_phase[3] = w;
            }
        }
    }

    /// Advance hero neural garment, B-spline banner patch, Vellum `FluidPbf` + `ClothXpbd` splash
    /// basin, and porosity-wetness fabric optics at 120 Hz.
    pub fn step_120hz(&mut self, dt: f32, wind_velocity: [f32; 3], surface_wetness: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.clamp(0.0, 0.05);
        let wind = [
            if wind_velocity[0].is_finite() {
                wind_velocity[0]
            } else {
                0.0
            },
            if wind_velocity[1].is_finite() {
                wind_velocity[1]
            } else {
                0.0
            },
            if wind_velocity[2].is_finite() {
                wind_velocity[2]
            } else {
                0.0
            },
        ];

        self.sync_wetness(surface_wetness);

        if let Some(cloth) = &mut self.hero_garment.cloth {
            cloth.wind_vel = Vec3::from_array(wind);
        }
        self.hero_garment.step(dt, 2);

        let banner_wind = Vec3::new(wind[0] * 0.04, 0.0, (wind[2] + wind[0] * 0.35) * 0.08)
            .clamp_length_max(1.2);
        let banner_gravity = Vec3::new(banner_wind.x, -9.81, banner_wind.z);
        self.banner_patch
            .step(dt, 4, banner_gravity, &[], Some(0.0));

        self.vellum_sim.config.dt = dt;
        self.vellum_sim.step();
    }

    /// Evaluate the `24x24` sampled [`BSplineRenderMesh`] from the `6x6` control grid (`16x` DOF
    /// compression).
    #[must_use]
    pub fn sample_banner_mesh(&self) -> BSplineRenderMesh {
        self.banner_patch
            .sample_render_mesh(BANNER_RENDER_MESH_DIM, BANNER_RENDER_MESH_DIM)
    }

    /// Current wet-modulated linear RGB diffuse albedo.
    #[must_use]
    pub const fn effective_diffuse_albedo(&self) -> [f32; 3] {
        self.wetness_modulation.diffuse_albedo
    }

    /// Capture a [`FernbankGarmentSnapshot`] for the active [`Self::lod_tier`].
    #[must_use]
    pub fn snapshot(&self) -> FernbankGarmentSnapshot {
        self.snapshot_for_tier(self.lod_tier)
    }

    /// Capture a [`FernbankGarmentSnapshot`] for a specific [`FernbankClothLodTier`].
    #[must_use]
    pub fn snapshot_for_tier(&self, tier: FernbankClothLodTier) -> FernbankGarmentSnapshot {
        let (vertex_count, dof_count) = match tier {
            FernbankClothLodTier::HeroNeural => {
                let n = self.hero_garment.pos_curr.len();
                (n, n)
            }
            FernbankClothLodTier::PerformanceBSpline => (
                BANNER_RENDER_MESH_DIM * BANNER_RENDER_MESH_DIM,
                self.banner_patch.control_point_count(),
            ),
        };
        let dof_compression_ratio = if dof_count > 0 {
            vertex_count as f32 / dof_count as f32
        } else {
            1.0
        };

        let wet_sum = self.wetness_modulation.diffuse_albedo[0]
            + self.wetness_modulation.diffuse_albedo[1]
            + self.wetness_modulation.diffuse_albedo[2];
        let wet_albedo_scale = if self.dry_albedo_sum > 1.0e-6 {
            (wet_sum / self.dry_albedo_sum).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let finite = self
            .hero_garment
            .pos_curr
            .iter()
            .all(|v| v.is_finite())
            && self
                .banner_patch
                .control_points
                .iter()
                .all(|v| v.is_finite())
            && self.vellum_sim.particles.iter().all(|p| {
                p.position().iter().all(|x| x.is_finite())
                    && p.velocity().iter().all(|x| x.is_finite())
            })
            && self
                .wetness_modulation
                .diffuse_albedo
                .iter()
                .all(|c| c.is_finite());

        FernbankGarmentSnapshot {
            lod_tier: tier,
            vertex_count,
            dof_count,
            dof_compression_ratio,
            active_weave: self.active_weave,
            effective_wetness: self.effective_wetness,
            wet_albedo_scale,
            effective_diffuse_albedo: self.wetness_modulation.diffuse_albedo,
            external_weave_texture_bytes: FERNBANK_EXTERNAL_WEAVE_TEXTURE_BYTES,
            finite,
        }
    }
}

#[inline]
fn evaluate_wetness_modulation(uniforms: &FabricMaterialUniforms) -> WetnessModulation {
    apply_porosity_wetness(
        [
            uniforms.base_albedo_porosity[0],
            uniforms.base_albedo_porosity[1],
            uniforms.base_albedo_porosity[2],
        ],
        uniforms.base_albedo_porosity[3],
        uniforms.wet_seam_wrinkle_preset[0],
        uniforms.weave_freq_aniso[3],
        uniforms.stitch_color_specular[3],
    )
}

fn build_hero_garment_solver() -> TinyNedoDeformSolver {
    let cols = 4usize;
    let rows = 4usize;
    let spacing = 0.16_f32;
    let mut rest_positions = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let y = 1.40 - (r as f32) * spacing;
        for c in 0..cols {
            let x = ((c as f32) - 1.5) * spacing;
            rest_positions.push(Vec3::new(x, y, 0.0));
        }
    }

    let mut faces = Vec::with_capacity((cols - 1) * (rows - 1) * 2);
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let a = (r * cols + c) as u32;
            let b = a + 1;
            let d = a + cols as u32;
            let e = d + 1;
            faces.push([a, d, b]);
            faces.push([b, d, e]);
        }
    }

    let mut membrane = AnisotropicClothMembrane::from_rest_mesh(&rest_positions, faces, 24.0, 40.0);
    membrane.warp_scale = 1.2;
    membrane.weft_scale = 1.0;
    membrane.aero_drag = 0.65;
    membrane.aero_lift = 0.20;

    let weights = TinyNedoV3Weights::trained_v3();
    let mut solver = TinyNedoDeformSolver::new(rest_positions, &membrane.edges, weights);
    solver.cloth = Some(membrane);
    solver.damping = 3.0;
    for c in 0..cols {
        solver.pin_vertex(c);
    }
    solver
}

fn build_banner_bspline_patch() -> BSplineClothPatch {
    let mut patch = BSplineClothPatch::rectangular(
        BANNER_CONTROL_GRID_DIM,
        BANNER_CONTROL_GRID_DIM,
        Vec3::new(-0.4, 2.2, 0.0),
        Vec3::new(0.8, 0.0, 0.0),
        Vec3::new(0.0, -1.2, 0.0),
        80.0,
        0.12,
    );
    patch.damping = 0.95;
    for i in 0..BANNER_CONTROL_GRID_DIM {
        patch.pin_control_point(i, 0);
    }
    patch
}

fn build_splash_basin_vellum() -> VellumCpuSim {
    let mut cfg = VellumSolverConfig::water();
    cfg.dt = 1.0 / 120.0;
    cfg.substeps = 1;
    cfg.solver_iterations = 3;
    cfg.viscosity_iterations = 2;
    cfg.bounds_min = [-0.6, 0.0, -0.6];
    cfg.bounds_max = [0.6, 2.0, 0.6];

    let mut particles = Vec::new();
    let mut cloth_distance = Vec::new();
    let mut cloth_tethers = Vec::new();

    // Suspended 3x3 ClothXpbd hem above the puddle splash basin.
    let cols = 3usize;
    let rows = 3usize;
    let step = 0.08_f32;
    for rz in 0..rows {
        for rx in 0..cols {
            let mass = if rz == 0 { 0.0 } else { 0.04 };
            particles.push(GpuVellumParticle::new_cloth(
                [rx as f32 * step - step, 0.65, rz as f32 * step - step],
                [0.0; 3],
                mass,
                1,
                0xffd8d0c4,
            ));
        }
    }
    for rz in 0..rows {
        for rx in 0..cols {
            let idx = (rz * cols + rx) as u32;
            if rx + 1 < cols {
                cloth_distance.push(ClothDistanceConstraint {
                    a: idx,
                    b: idx + 1,
                    rest_length: step,
                    compliance: 1.0e-6,
                });
            }
            if rz + 1 < rows {
                cloth_distance.push(ClothDistanceConstraint {
                    a: idx,
                    b: idx + cols as u32,
                    rest_length: step,
                    compliance: 1.0e-6,
                });
            }
            if rz > 0 {
                cloth_tethers.push(ClothLraTether {
                    particle: idx,
                    anchor: rx as u32,
                    rest_radius: rz as f32 * step * 1.05,
                    compliance: 0.0,
                });
            }
        }
    }

    // Compact 2x2x2 FluidPbf droplet cluster resting in the splash basin.
    for y in 0..2 {
        for z in 0..2 {
            for x in 0..2 {
                particles.push(GpuVellumParticle::new_fluid(
                    [
                        -0.025 + x as f32 * 0.05,
                        0.04 + y as f32 * 0.05,
                        -0.025 + z as f32 * 0.05,
                    ],
                    [0.0, 0.0, 0.0],
                    cfg.fluid_mass,
                    0xff2a8fb0,
                ));
            }
        }
    }

    let mut sim = VellumCpuSim::new(particles, cfg);
    sim.cloth_distance = cloth_distance;
    sim.cloth_tethers = cloth_tethers;
    sim
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT_120HZ: f32 = 1.0 / 120.0;

    #[test]
    fn cloth_vellum_stepping_is_bit_deterministic() {
        fn run() -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 3]>, FernbankGarmentSnapshot) {
            let mut fx = FernbankClothAndVellumFx::new(FabricWeavePreset::DenimTwill);
            for i in 0..90 {
                let wet = (i as f32 / 89.0).clamp(0.0, 1.0);
                fx.step_120hz(DT_120HZ, [8.5, 0.0, 3.0], wet);
            }
            let snap = fx.snapshot();
            let vellum_pos = fx
                .vellum_sim
                .particles
                .iter()
                .map(|p| p.position())
                .collect();
            (
                fx.hero_garment.pos_curr,
                fx.banner_patch.control_points,
                vellum_pos,
                snap,
            )
        }

        let a = run();
        let b = run();
        assert_eq!(a, b);
        assert!(a.3.finite);
    }

    #[test]
    fn bspline_patch_achieves_16x_dof_compression_and_zero_external_textures() {
        let mut fx = FernbankClothAndVellumFx::new(FabricWeavePreset::LinenCrossHatch)
            .with_lod_tier(FernbankClothLodTier::PerformanceBSpline);
        fx.step_120hz(DT_120HZ, [6.0, 0.0, 2.0], 0.25);

        let snap = fx.snapshot();
        assert_eq!(snap.lod_tier, FernbankClothLodTier::PerformanceBSpline);
        assert_eq!(snap.dof_count, 36);
        assert_eq!(snap.vertex_count, 576);
        assert!(
            snap.dof_compression_ratio >= 16.0,
            "expected >= 16x DOF compression, got {}",
            snap.dof_compression_ratio
        );
        assert_eq!(snap.external_weave_texture_bytes, 0);

        let render_mesh = fx.sample_banner_mesh();
        assert_eq!(render_mesh.positions.len(), 576);
        assert_eq!(render_mesh.normals.len(), 576);
        assert!(render_mesh.positions.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn rainstorm_wetness_monotonically_darkens_fabric_diffuse_albedo() {
        for preset in [
            FabricWeavePreset::LinenCrossHatch,
            FabricWeavePreset::DenimTwill,
        ] {
            let mut fx = FernbankClothAndVellumFx::new(preset);
            let mut prev_albedo = fx.effective_diffuse_albedo();
            let mut prev_scale = fx.snapshot().wet_albedo_scale;
            assert!((prev_scale - 1.0).abs() < 1e-6);

            for step in 1..=120 {
                let wet = step as f32 / 120.0;
                fx.step_120hz(DT_120HZ, [18.0, 0.0, 6.0], wet);
                let cur_albedo = fx.effective_diffuse_albedo();
                let cur_scale = fx.snapshot().wet_albedo_scale;

                for ch in 0..3 {
                    assert!(
                        cur_albedo[ch] <= prev_albedo[ch] + 1.0e-7,
                        "{preset:?} channel {ch} brightened as wetness rose to {wet}: {} -> {}",
                        prev_albedo[ch],
                        cur_albedo[ch]
                    );
                }
                assert!(
                    cur_scale <= prev_scale + 1.0e-7,
                    "{preset:?} wet_albedo_scale increased: {prev_scale} -> {cur_scale}"
                );
                prev_albedo = cur_albedo;
                prev_scale = cur_scale;
            }

            let soaked_snap = fx.snapshot();
            assert!(soaked_snap.finite);
            assert!(
                soaked_snap.wet_albedo_scale < 0.55,
                "expected soaked {preset:?} albedo scale < 0.55, got {}",
                soaked_snap.wet_albedo_scale
            );
            assert_eq!(soaked_snap.external_weave_texture_bytes, 0);
        }
    }

    #[test]
    fn storm_wind_sustained_stepping_keeps_all_subsystems_finite() {
        let mut fx = FernbankClothAndVellumFx::new(FabricWeavePreset::LinenCrossHatch);
        for step in 0..600 {
            let wet = (step as f32 / 480.0).clamp(0.0, 1.0);
            fx.step_120hz(DT_120HZ, [20.0, 0.0, 8.5], wet);
            assert!(
                fx.hero_garment.pos_curr.iter().all(|v| v.is_finite()),
                "hero_garment non-finite at step {step}"
            );
            assert!(
                fx.banner_patch
                    .control_points
                    .iter()
                    .all(|v| v.is_finite()),
                "banner_patch non-finite at step {step}"
            );
            assert!(
                fx.vellum_sim
                    .particles
                    .iter()
                    .all(|p| p.position().iter().all(|x| x.is_finite())
                        && p.velocity().iter().all(|x| x.is_finite())),
                "vellum_sim non-finite at step {step}"
            );
        }
        assert!(fx.snapshot().finite);
    }
}
