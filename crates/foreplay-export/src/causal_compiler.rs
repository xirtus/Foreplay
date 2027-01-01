// SPDX-License-Identifier: GPL-3.0-only
//! MandalaEffect Offline Causal Compiler (`foreplay-export::causal_compiler`, `GPL-3.0-only`).
//!
//! Provides the complete scan-to-causal-asset compilation pipeline:
//! 1. **Scan-to-`.fhda` Inverse Compiler ([`ScanToFhdaCompiler`]):**
//!    Ingests point clouds, height samples, or depth scans; runs MCTS / Beam Search
//!    over `SopDag` recipes (`RockForge`, `Flora`, `VdbAdvect`) and differentiable
//!    `WrangleVM` (`CompiledWrangle::eval_with_gradients`) Chamfer/SDF optimization
//!    plus `invert_point_cloud_to_dna` to emit `< 4 KiB` editable [`FhdaAsset`]s.
//! 2. **VoMP / PhysGS Material & Uncertainty Estimator ([`VompPhysGsEstimator`]):**
//!    Estimates `ResponseCard` mixture weights plus explicit `aleatoric_uncertainty`
//!    and `epistemic_uncertainty` per spatial cluster so `foreplay-editor` can flag
//!    ambiguous material regions, and populates `WorldField` / `LangSplatV2Dict` /
//!    `CausalClusterBinding16` structures.
//! 3. **`VLMaterial` / `M-021` Differentiable `PolyCopGpu` Parameter Fitter ([`PolyCopMaterialFitter`]):**
//!    Optimizes `PolyCopGraph` procedural node parameters using `PolyCopGpu::new_offline`.
//! 4. **`.fntc-v2` Offline Baker ([`FntcV2Baker`]):**
//!    Fits a `<= 2.4 KiB` `ChebyshevKanMaterial` + 2-bit Lloyd-Max residual
//!    ([`FntcV2Material`]) enforcing the `>= 0.985` perceptual SSIM gate, with binary
//!    `.fntc-v2` blob encode/decode for `.fpck-v2` packaging.
//! 5. **`TensorTrainBtf6D` Rank `<= 8` ALS / TT-SVD Distiller ([`TensorTrainBtfDistiller`]):**
//!    Distills 6D reflectance fields `(u, v, L, V) -> RGB` into rank `<= 8` FP16
//!    Tensor-Train cores (`< 120 KiB`).

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    ActiveTier, CausalClusterBinding16, LangSplatV2Dict, ResponseCardId, ResponsePalette,
    SemanticSparseCode12, WorldField, WorldFieldCell32,
};
use foreplay_core::console_symbolic_math::ChebyshevKanMaterial;
use foreplay_core::rock_forge::RockArchetype;
use foreplay_polyamour::arbor_geometry::{
    FloraGenome, PointCloudSplat, StandCrownEnvelope, invert_point_cloud_to_dna,
};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail};
use foreplay_polyamour::sop_dag::{
    FhdaAsset, FhdaParamDef, FhdaParamType, FhdaParamValue, SopCache, SopDag, SopError, SopNodeId,
    SopOp, SopPrimitiveKind,
};
use foreplay_polyamour::wrangle_vm::{CompiledWrangle, WrangleError};
use foreplay_render::ntc::{
    CH_AO, CH_DIFFUSE_B, CH_DIFFUSE_G, CH_DIFFUSE_R, CH_DISPLACEMENT, CH_ROUGHNESS,
    FNTC_V2_KAN_BASE_BYTES, FNTC_V2_KAN_BUDGET_BYTES, FNTC_V2_MAGIC, FNTC_V2_UNIFORM_BYTES,
    FNTC_V2_VERSION, FntcV2Material, LloydMax2BitCodebook, TT_BTF_MAX_BYTES, TT_BTF_MAX_RANK,
    TensorTrainBtf6D, f16_bits_to_f32, f32_to_f16_bits,
};
use foreplay_render::perceptual::{compute_psnr_rgba8, compute_ssim_rgba8};
use foreplay_terrain::poly_cop::{
    CopCable, CopNodeId, CopNodeKind, CurlWarpConfig, PolyCopCache, PolyCopGpu, PolyCopGraph,
    StrataRampConfig, StrataRampStop, WorleyCellConfig, WorleyMode,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Strict maximum JSON byte budget (`4 KiB`) for inverse-compiled `.fhda` recipes.
pub const MAX_FHDA_RECIPE_BYTES: usize = 4096;

/// Minimum perceptual SSIM required by the `.fntc-v2` offline baker gate.
pub const FNTC_V2_SSIM_GATE: f64 = 0.985;

/// Compression ratio (vs BC7 PBR13) the `.fntc-v2` offline baker treats as its
/// rate target. When the cheap closed-form bake misses it, the baker first tries
/// the 1-bit residual stream and then spends time on the nonlinear KAN hidden
/// layer refinement. It is an effort heuristic, never a quality waiver.
pub const FNTC_V2_TARGET_COMPRESSION_RATIO_VS_BC7: f64 = 15.0;

/// Errors emitted by the MandalaEffect offline causal compiler.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CausalCompilerError {
    #[error("empty or invalid scan input: {0}")]
    InvalidScan(String),
    #[error("SOP DAG cook failed: {0}")]
    Sop(#[from] SopError),
    #[error("WrangleVM autodiff failed: {0}")]
    Wrangle(#[from] WrangleError),
    #[error("PolyCopGpu evaluation failed: {0}")]
    PolyCop(String),
    #[error("compiled .fhda recipe size {actual_bytes} B exceeds < 4 KiB budget ({limit_bytes} B)")]
    FhdaBudgetExceeded {
        actual_bytes: usize,
        limit_bytes: usize,
    },
    #[error(".fntc-v2 SSIM gate failed: got {ssim:.5}, required >= {required:.5}")]
    SsimGateFailed { ssim: f64, required: f64 },
    #[error("invalid .fntc-v2 binary container: {0}")]
    InvalidFntcV2Blob(String),
    #[error("TensorTrainBtf6D size {actual_bytes} B exceeds < 120 KiB limit ({limit_bytes} B)")]
    TensorTrainBudgetExceeded {
        actual_bytes: usize,
        limit_bytes: usize,
    },
}

// ============================================================================
// 1. Unified Scan Ingestion (Point Cloud / Height Samples / Depth Scans)
// ============================================================================

/// Single captured surface observation from photogrammetry, LiDAR, or depth scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScanPointSample {
    pub position: [f32; 3],
    pub normal: Option<[f32; 3]>,
    pub color_rgb: Option<[f32; 3]>,
    pub radius: f32,
    pub roughness_hint: Option<f32>,
    pub wetness_hint: Option<f32>,
    pub label_hint: Option<String>,
}

impl ScanPointSample {
    /// Construct a minimal scan point sample at `position`.
    #[must_use]
    pub fn from_position(position: [f32; 3]) -> Self {
        Self {
            position,
            normal: None,
            color_rgb: None,
            radius: 0.05,
            roughness_hint: None,
            wetness_hint: None,
            label_hint: None,
        }
    }
}

/// Grid-sampled heightfield capture (e.g. drone photogrammetry DEM or terrain patch).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightScanInput {
    pub width: u32,
    pub height: u32,
    pub bounds_min: [f32; 2],
    pub cell_size_m: f32,
    pub heights: Vec<f32>,
    pub rgb_opt: Option<Vec<[f32; 3]>>,
}

/// Perspective pinhole depth-buffer capture from an RGB-D camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepthScanInput {
    pub width: u32,
    pub height: u32,
    pub fov_y_rad: f32,
    pub origin: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub depths_m: Vec<f32>,
    pub rgb_opt: Option<Vec<[f32; 3]>>,
}

/// Normalized captured scan representation fed to [`ScanToFhdaCompiler`] and [`VompPhysGsEstimator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapturedScan {
    pub name: String,
    pub samples: Vec<ScanPointSample>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl CapturedScan {
    /// Ingest a raw point cloud / Gaussian splat centroid set.
    pub fn from_point_cloud(
        name: impl Into<String>,
        samples: Vec<ScanPointSample>,
    ) -> Result<Self, CausalCompilerError> {
        if samples.is_empty() {
            return Err(CausalCompilerError::InvalidScan(
                "point cloud contains zero samples".into(),
            ));
        }
        let (bounds_min, bounds_max) = compute_bounds(&samples);
        Ok(Self {
            name: name.into(),
            samples,
            bounds_min,
            bounds_max,
        })
    }

    /// Ingest heightfield elevation samples with finite-difference surface normals.
    pub fn from_height_samples(
        name: impl Into<String>,
        input: &HeightScanInput,
    ) -> Result<Self, CausalCompilerError> {
        let w = input.width as usize;
        let h = input.height as usize;
        if w == 0 || h == 0 || input.heights.len() < w * h {
            return Err(CausalCompilerError::InvalidScan(
                "height scan dimensions do not match sample length".into(),
            ));
        }
        let cell = input.cell_size_m.max(1e-3);
        let mut samples = Vec::with_capacity(w * h);
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let y = input.heights[idx];
                if !y.is_finite() {
                    continue;
                }
                let h_l = input.heights[z * w + x.saturating_sub(1)];
                let h_r = input.heights[z * w + (x + 1).min(w - 1)];
                let h_d = input.heights[z.saturating_sub(1) * w + x];
                let h_u = input.heights[(z + 1).min(h - 1) * w + x];
                let n = Vec3::new(
                    -(h_r - h_l) / (2.0 * cell),
                    1.0,
                    -(h_u - h_d) / (2.0 * cell),
                )
                .normalize_or(Vec3::Y);
                let color_rgb = input.rgb_opt.as_ref().and_then(|c| c.get(idx).copied());
                samples.push(ScanPointSample {
                    position: [
                        input.bounds_min[0] + x as f32 * cell,
                        y,
                        input.bounds_min[1] + z as f32 * cell,
                    ],
                    normal: Some(n.to_array()),
                    color_rgb,
                    radius: cell * 0.6,
                    roughness_hint: None,
                    wetness_hint: None,
                    label_hint: None,
                });
            }
        }
        Self::from_point_cloud(name, samples)
    }

    /// Backproject a pinhole RGB-D depth scan into world-space [`ScanPointSample`]s.
    pub fn from_depth_scan(
        name: impl Into<String>,
        input: &DepthScanInput,
    ) -> Result<Self, CausalCompilerError> {
        let w = input.width as usize;
        let h = input.height as usize;
        if w == 0 || h == 0 || input.depths_m.len() < w * h {
            return Err(CausalCompilerError::InvalidScan(
                "depth scan dimensions do not match depth buffer length".into(),
            ));
        }
        let origin = Vec3::from_array(input.origin);
        let fwd = Vec3::from_array(input.forward).normalize_or(Vec3::NEG_Z);
        let up_hint = Vec3::from_array(input.up).normalize_or(Vec3::Y);
        let right = fwd.cross(up_hint).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);

        let aspect = (w as f32) / (h as f32);
        let tan_half_y = (input.fov_y_rad.clamp(0.1, 2.8) * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;

        let mut samples = Vec::with_capacity(w * h);
        for y in 0..h {
            let ndc_y = 1.0 - 2.0 * ((y as f32 + 0.5) / h as f32);
            for x in 0..w {
                let idx = y * w + x;
                let depth = input.depths_m[idx];
                if !depth.is_finite() || depth <= 0.01 {
                    continue;
                }
                let ndc_x = 2.0 * ((x as f32 + 0.5) / w as f32) - 1.0;
                let dir = (fwd + right * (ndc_x * tan_half_x) + up * (ndc_y * tan_half_y))
                    .normalize_or(fwd);
                let pos = origin + dir * depth;
                let color_rgb = input.rgb_opt.as_ref().and_then(|c| c.get(idx).copied());
                samples.push(ScanPointSample {
                    position: pos.to_array(),
                    normal: Some((-dir).to_array()),
                    color_rgb,
                    radius: (depth * tan_half_y / h as f32).max(0.02),
                    roughness_hint: None,
                    wetness_hint: None,
                    label_hint: None,
                });
            }
        }
        Self::from_point_cloud(name, samples)
    }

    /// Spatial center of the scan bounding box.
    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        ]
    }

    /// Half-extents of the scan bounding box.
    #[must_use]
    pub fn half_extents(&self) -> [f32; 3] {
        [
            ((self.bounds_max[0] - self.bounds_min[0]) * 0.5).max(0.05),
            ((self.bounds_max[1] - self.bounds_min[1]) * 0.5).max(0.05),
            ((self.bounds_max[2] - self.bounds_min[2]) * 0.5).max(0.05),
        ]
    }
}

fn compute_bounds(samples: &[ScanPointSample]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for s in samples {
        for i in 0..3 {
            bmin[i] = bmin[i].min(s.position[i]);
            bmax[i] = bmax[i].max(s.position[i]);
        }
    }
    (bmin, bmax)
}

// ============================================================================
// 2. Scan-to-.fhda Inverse Compiler (MCTS / Beam Search + WrangleVM Autodiff)
// ============================================================================

/// Procedural recipe family explored by [`ScanToFhdaCompiler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InverseRecipeFamily {
    RockForge,
    FloraArbor,
    VdbAdvectRelief,
}

/// Configuration for [`ScanToFhdaCompiler`] MCTS/Beam search + `WrangleVM` gradient optimization.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamSearchConfig {
    pub beam_width: usize,
    pub mcts_rollouts: usize,
    pub max_depth: usize,
    pub wrangle_grad_steps: usize,
    pub learning_rate: f32,
    pub seed: u64,
    pub max_fhda_json_bytes: usize,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            beam_width: 4,
            mcts_rollouts: 14,
            max_depth: 3,
            wrangle_grad_steps: 14,
            learning_rate: 0.25,
            seed: 0xCA05_F4DA,
            max_fhda_json_bytes: MAX_FHDA_RECIPE_BYTES,
        }
    }
}

/// Botanical DNA recovered during inverse scan compilation (`ProcGen3D` / `invert_point_cloud_to_dna`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraDnaRecovery {
    pub genome: FloraGenome,
    pub crown_base_y: f32,
    pub crown_radius: f32,
    pub trunk_radius: f32,
    pub base_position: [f32; 3],
}

impl FloraDnaRecovery {
    fn from_pair(genome: FloraGenome, env: StandCrownEnvelope) -> Self {
        Self {
            genome,
            crown_base_y: env.crown_base_y,
            crown_radius: env.crown_radius,
            trunk_radius: env.trunk_radius,
            base_position: env.base_position.to_array(),
        }
    }
}

/// Output of [`ScanToFhdaCompiler::compile`], bundling an editable `< 4 KiB` [`FhdaAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FhdaInverseResult {
    pub family: InverseRecipeFamily,
    pub asset: FhdaAsset,
    pub fhda_json: String,
    pub fhda_bytes: usize,
    pub initial_chamfer_mse: f32,
    pub optimized_chamfer_mse: f32,
    pub beam_candidates_evaluated: usize,
    pub mcts_rollouts_executed: usize,
    pub wrangle_gradient_steps: usize,
    pub flora_dna: Option<FloraDnaRecovery>,
}

/// MCTS / Beam-search + `WrangleVM` autodiff compiler turning scans into `< 4 KiB` `.fhda` assets.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScanToFhdaCompiler {
    pub config: BeamSearchConfig,
}

impl ScanToFhdaCompiler {
    /// Create a compiler with explicit [`BeamSearchConfig`].
    #[must_use]
    pub const fn new(config: BeamSearchConfig) -> Self {
        Self { config }
    }

    /// Compile a [`CapturedScan`] into a `< 4 KiB` editable [`FhdaAsset`].
    pub fn compile(&self, scan: &CapturedScan) -> Result<FhdaInverseResult, CausalCompilerError> {
        let target_pts = subsample_positions(&scan.samples, 160);
        let center = Vec3::from_array(scan.center());
        let half_ext = Vec3::from_array(scan.half_extents());
        let horiz_r = half_ext.x.max(half_ext.z).max(0.2);
        let height_m = (half_ext.y * 2.0).max(0.2);

        // Also compute Flora DNA via `invert_point_cloud_to_dna` so botanical scans can be
        // matched directly against RockForge & VdbAdvect candidates.
        let splats: Vec<PointCloudSplat> = scan
            .samples
            .iter()
            .take(512)
            .map(|s| PointCloudSplat {
                position: Vec3::from_array(s.position),
                normal: s.normal.map(Vec3::from_array),
                color: s.color_rgb.map(|c| {
                    [
                        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
                    ]
                }),
                radius: s.radius.max(0.01),
            })
            .collect();
        let (flora_genome, flora_env) = invert_point_cloud_to_dna(&splats, self.config.seed);

        // Build candidate recipe arms for MCTS / Beam search over SopDag.
        let mut arms: Vec<CandidateArm> = vec![
            CandidateArm::rock(RockArchetype::BlockyGranite, horiz_r, height_m, 4, false),
            CandidateArm::rock(RockArchetype::ColumnarBasalt, horiz_r, height_m, 4, false),
            CandidateArm::rock(RockArchetype::LayeredSandstone, horiz_r, height_m, 4, true),
            CandidateArm::rock(RockArchetype::SlateSlabs, horiz_r, height_m, 4, false),
            CandidateArm::rock(RockArchetype::RiverCobble, horiz_r, height_m, 4, false),
            CandidateArm::flora(flora_genome, flora_env),
            CandidateArm::vdb_advect(
                SopPrimitiveKind::Cube,
                [horiz_r * 2.0, height_m, horiz_r * 2.0],
                0.22,
                1.2,
                0.08,
                0.6,
            ),
            CandidateArm::vdb_advect(
                SopPrimitiveKind::Sphere,
                [horiz_r * 2.0, height_m, horiz_r * 2.0],
                0.18,
                1.5,
                0.06,
                0.4,
            ),
        ];

        // Heightfield-like thin planar scans benefit from a Grid + VdbAdvect arm.
        if half_ext.y < horiz_r * 0.45 {
            arms.push(CandidateArm::vdb_advect(
                SopPrimitiveKind::Grid,
                [horiz_r * 2.0, height_m, horiz_r * 2.0],
                0.12,
                0.9,
                0.04,
                0.7,
            ));
        }

        // Depth-1 beam evaluation.
        let mut cache = SopCache::new();
        let mut stats = vec![MctsArmStats::default(); arms.len()];
        let mut evaluated_count = 0usize;

        for (i, arm) in arms.iter().enumerate() {
            let loss = self.eval_arm_loss(arm, center, &target_pts, &mut cache)?;
            let reward = 1.0 / (1.0 + loss);
            stats[i].visits = 1;
            stats[i].total_reward = reward;
            stats[i].best_loss = loss;
            evaluated_count += 1;
        }

        // Keep top beam_width arms and run MCTS UCB1 rollouts exploring refinements (depth 2..=max_depth).
        let beam_k = self.config.beam_width.clamp(1, arms.len());
        let mut beam_indices: Vec<usize> = (0..arms.len()).collect();
        beam_indices.sort_by(|&a, &b| stats[a].best_loss.total_cmp(&stats[b].best_loss));
        beam_indices.truncate(beam_k);

        let rollouts = self.config.mcts_rollouts.max(beam_k);
        for r in 0..rollouts {
            let total_visits: f32 = beam_indices
                .iter()
                .map(|&idx| stats[idx].visits as f32)
                .sum::<f32>()
                .max(1.0);
            let mut chosen_slot = beam_indices[0];
            let mut best_ucb = f32::NEG_INFINITY;
            for &idx in &beam_indices {
                let st = &stats[idx];
                let mean = st.total_reward / (st.visits as f32);
                let explore = 0.45 * (total_visits.ln() / (st.visits as f32)).sqrt();
                let ucb = mean + explore;
                if ucb > best_ucb {
                    best_ucb = ucb;
                    chosen_slot = idx;
                }
            }

            // Perturb arm refinement at rollout depth (e.g. advection or subdivision tweak).
            let mut refined = arms[chosen_slot].clone();
            refined.perturb_for_rollout(r, self.config.max_depth);
            let loss = self.eval_arm_loss(&refined, center, &target_pts, &mut cache)?;
            evaluated_count += 1;

            let reward = 1.0 / (1.0 + loss);
            stats[chosen_slot].visits += 1;
            stats[chosen_slot].total_reward += reward;
            if loss < stats[chosen_slot].best_loss {
                stats[chosen_slot].best_loss = loss;
                arms[chosen_slot] = refined;
            }
        }

        let best_idx = *beam_indices
            .iter()
            .min_by(|&&a, &&b| stats[a].best_loss.total_cmp(&stats[b].best_loss))
            .expect("beam non-empty");
        let best_arm = &arms[best_idx];

        // Build base SOP DAG without the final parametric Wrangle so we can optimize the
        // differentiable Wrangle parameters via `CompiledWrangle::eval_with_gradients`.
        let (mut dag, base_node, mut param_vals) =
            best_arm.build_base_dag(center, self.config.seed);
        let mut temp_cache = SopCache::new();
        let (base_geo, _) =
            dag.cook_node_with_report(base_node, &mut temp_cache, &[], &Default::default())?;

        let wrangle_code =
            "@P.x = @P.x * $sx + $ox;\n@P.y = @P.y * $sy + $oy;\n@P.z = @P.z * $sz + $oz;\n";
        let compiled = CompiledWrangle::compile(wrangle_code, AttrDomain::Point)?;
        let param_names = ["sx", "sy", "sz", "ox", "oy", "oz"];

        let initial_loss = eval_wrangle_chamfer_loss(
            &compiled,
            &base_geo,
            &param_names,
            &param_vals,
            &target_pts,
        )?;
        let mut best_params = param_vals;
        let mut best_loss = initial_loss;

        let mut lr = self.config.learning_rate.clamp(0.01, 0.8);
        let sample_count = base_geo.point_count.clamp(1, 48);
        let stride = (base_geo.point_count / sample_count).max(1);

        for _step in 0..self.config.wrangle_grad_steps {
            let mut grad_acc = [0.0_f32; 6];
            let mut used = 0usize;
            for pt_idx in (0..base_geo.point_count).step_by(stride).take(48) {
                let (px, gx) = compiled.eval_with_gradients(
                    &base_geo,
                    &param_names,
                    &param_vals,
                    "P",
                    0,
                    pt_idx,
                    0.0,
                )?;
                let (py, gy) = compiled.eval_with_gradients(
                    &base_geo,
                    &param_names,
                    &param_vals,
                    "P",
                    1,
                    pt_idx,
                    0.0,
                )?;
                let (pz, gz) = compiled.eval_with_gradients(
                    &base_geo,
                    &param_names,
                    &param_vals,
                    "P",
                    2,
                    pt_idx,
                    0.0,
                )?;
                let p = Vec3::new(px, py, pz);
                let nearest = nearest_point(p, &target_pts);
                let diff = p - nearest;
                for k in 0..6 {
                    grad_acc[k] += 2.0 * (diff.x * gx[k] + diff.y * gy[k] + diff.z * gz[k]);
                }
                used += 1;
            }
            if used > 0 {
                let inv = 1.0 / (used as f32);
                let mut cand = param_vals;
                for k in 0..6 {
                    let g = (grad_acc[k] * inv).clamp(-4.0, 4.0);
                    cand[k] -= lr * g;
                }
                // Clamp scales strictly positive and offsets bounded around scan center.
                for s in &mut cand[0..3] {
                    *s = s.clamp(0.2, 4.0);
                }
                for (i, o) in cand[3..6].iter_mut().enumerate() {
                    let c = center[i];
                    *o = o.clamp(c - half_ext[i] * 2.0 - 2.0, c + half_ext[i] * 2.0 + 2.0);
                }
                let cand_loss = eval_wrangle_chamfer_loss(
                    &compiled,
                    &base_geo,
                    &param_names,
                    &cand,
                    &target_pts,
                )?;
                if cand_loss <= best_loss {
                    best_loss = cand_loss;
                    best_params = cand;
                    param_vals = cand;
                } else {
                    lr *= 0.5;
                }
            }
        }

        // Attach the differentiable Wrangle node to the SOP DAG and finalize `< 4 KiB` FhdaAsset.
        let wrangle_node = dag.add_node(
            "fit",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: wrangle_code.into(),
            },
        );
        dag.connect(base_node, 0, wrangle_node, 0)?;
        dag.set_display_node(wrangle_node)?;

        let mut asset = FhdaAsset::new(scan.name.chars().take(32).collect::<String>(), dag);
        asset.author = "MandalaEffect".into();
        asset.description = format!("Inverse {:?} recipe", best_arm.family);
        let bounds = [
            (0.2_f32, 4.0_f32, "Scale X"),
            (0.2_f32, 4.0_f32, "Scale Y"),
            (0.2_f32, 4.0_f32, "Scale Z"),
            (center.x - 10.0, center.x + 10.0, "Offset X"),
            (center.y - 10.0, center.y + 10.0, "Offset Y"),
            (center.z - 10.0, center.z + 10.0, "Offset Z"),
        ];
        for (i, &name) in param_names.iter().enumerate() {
            asset.params.push(FhdaParamDef {
                key: name.into(),
                label: bounds[i].2.into(),
                kind: FhdaParamType::Float,
                default: FhdaParamValue::Float(best_params[i]),
                min: bounds[i].0,
                max: bounds[i].1,
                step: 0.01,
                semantic_hint: name.into(),
                target_node: wrangle_node,
                target_field: "params".into(),
            });
        }

        let mut fhda_json = asset.to_json()?;
        if fhda_json.len() >= self.config.max_fhda_json_bytes {
            // Multi-node recipes (volume, flora) only fit the budget without indentation.
            fhda_json = serde_json::to_string(&asset)
                .map_err(|e| SopError::Serialization(e.to_string()))?;
        }
        let fhda_bytes = fhda_json.len();
        if fhda_bytes >= self.config.max_fhda_json_bytes {
            return Err(CausalCompilerError::FhdaBudgetExceeded {
                actual_bytes: fhda_bytes,
                limit_bytes: self.config.max_fhda_json_bytes,
            });
        }

        // Verify the emitted `.fhda` cooks cleanly.
        let mut verify_cache = SopCache::new();
        let (cooked, _) = asset.cook(&[], &BTreeMap::new(), &mut verify_cache)?;
        let final_pts: Vec<Vec3> = (0..cooked.point_count)
            .map(|i| cooked.point_position(i))
            .collect();
        let optimized_chamfer_mse = symmetric_chamfer_mse(&final_pts, &target_pts);

        Ok(FhdaInverseResult {
            family: best_arm.family,
            asset,
            fhda_json,
            fhda_bytes,
            initial_chamfer_mse: initial_loss,
            optimized_chamfer_mse: optimized_chamfer_mse.min(best_loss),
            beam_candidates_evaluated: evaluated_count,
            mcts_rollouts_executed: rollouts,
            wrangle_gradient_steps: self.config.wrangle_grad_steps,
            flora_dna: (best_arm.family == InverseRecipeFamily::FloraArbor)
                .then(|| FloraDnaRecovery::from_pair(flora_genome, flora_env)),
        })
    }

    fn eval_arm_loss(
        &self,
        arm: &CandidateArm,
        center: Vec3,
        target_pts: &[Vec3],
        cache: &mut SopCache,
    ) -> Result<f32, CausalCompilerError> {
        let (mut dag, base_node, params) = arm.build_base_dag(center, self.config.seed);
        let translate = dag.add_node(
            "x",
            SopOp::Transform {
                translate: [params[3], params[4], params[5]],
                rotate_deg: [0.0, 0.0, 0.0],
                scale: [params[0], params[1], params[2]],
            },
        );
        dag.connect(base_node, 0, translate, 0)?;
        let (geo, _) = dag.cook_node_with_report(translate, cache, &[], &Default::default())?;
        let pts: Vec<Vec3> = (0..geo.point_count)
            .map(|i| geo.point_position(i))
            .collect();
        Ok(symmetric_chamfer_mse(&pts, target_pts))
    }
}

#[derive(Clone, Debug)]
struct CandidateArm {
    family: InverseRecipeFamily,
    rock_archetype: RockArchetype,
    rock_radius: f32,
    rock_height: f32,
    subdivisions: u8,
    fractured: bool,
    prim_kind: SopPrimitiveKind,
    prim_size: [f32; 3],
    vdb_voxel: f32,
    vdb_curl: f32,
    vdb_freq: f32,
    vdb_dt: f32,
    flora_genome: Option<FloraGenome>,
    flora_env: Option<StandCrownEnvelope>,
}

impl CandidateArm {
    fn rock(
        archetype: RockArchetype,
        radius_m: f32,
        height_m: f32,
        subdivisions: u8,
        fractured: bool,
    ) -> Self {
        Self {
            family: InverseRecipeFamily::RockForge,
            rock_archetype: archetype,
            rock_radius: radius_m.clamp(0.1, 50.0),
            rock_height: height_m.clamp(0.1, 50.0),
            subdivisions: subdivisions.clamp(2, 12),
            fractured,
            prim_kind: SopPrimitiveKind::Cube,
            prim_size: [1.0, 1.0, 1.0],
            vdb_voxel: 0.25,
            vdb_curl: 0.1,
            vdb_freq: 1.0,
            vdb_dt: 0.05,
            flora_genome: None,
            flora_env: None,
        }
    }

    fn flora(genome: FloraGenome, env: StandCrownEnvelope) -> Self {
        Self {
            family: InverseRecipeFamily::FloraArbor,
            rock_archetype: RockArchetype::BlockyGranite,
            rock_radius: env.crown_radius.max(0.2),
            rock_height: genome.height.max(0.3),
            subdivisions: 4,
            fractured: false,
            prim_kind: SopPrimitiveKind::Cone,
            prim_size: [
                (env.crown_radius * 2.0).max(0.3),
                genome.height.max(0.3),
                (env.crown_radius * 2.0).max(0.3),
            ],
            vdb_voxel: 0.25,
            vdb_curl: 0.08,
            vdb_freq: 1.0,
            vdb_dt: 0.04,
            flora_genome: Some(genome),
            flora_env: Some(env),
        }
    }

    fn vdb_advect(
        prim_kind: SopPrimitiveKind,
        prim_size: [f32; 3],
        vdb_voxel: f32,
        vdb_freq: f32,
        vdb_curl: f32,
        sharp: f32,
    ) -> Self {
        Self {
            family: InverseRecipeFamily::VdbAdvectRelief,
            rock_archetype: RockArchetype::BlockyGranite,
            rock_radius: prim_size[0] * 0.5,
            rock_height: prim_size[1],
            subdivisions: 4,
            fractured: false,
            prim_kind,
            prim_size,
            vdb_voxel: vdb_voxel.clamp(0.08, 1.0),
            vdb_curl,
            vdb_freq,
            vdb_dt: sharp * 0.08,
            flora_genome: None,
            flora_env: None,
        }
    }

    fn perturb_for_rollout(&mut self, rollout: usize, max_depth: usize) {
        let phase = ((rollout % max_depth.max(1)) as f32 + 1.0) * 0.12;
        match self.family {
            InverseRecipeFamily::RockForge => {
                self.rock_radius = (self.rock_radius * (0.9 + phase * 0.5)).clamp(0.1, 50.0);
                self.rock_height = (self.rock_height * (1.05 - phase * 0.3)).clamp(0.1, 50.0);
                if rollout.is_multiple_of(2) {
                    self.fractured = !self.fractured;
                }
            }
            InverseRecipeFamily::FloraArbor => {
                self.prim_size[0] *= 0.94 + phase * 0.3;
                self.prim_size[2] = self.prim_size[0];
            }
            InverseRecipeFamily::VdbAdvectRelief => {
                self.vdb_curl = (self.vdb_curl * (0.85 + phase)).clamp(0.02, 0.45);
                self.vdb_freq = (self.vdb_freq * (0.9 + phase * 0.4)).clamp(0.4, 3.0);
            }
        }
    }

    fn build_base_dag(&self, center: Vec3, seed: u64) -> (SopDag, SopNodeId, [f32; 6]) {
        let mut dag = SopDag::new();
        match self.family {
            InverseRecipeFamily::RockForge => {
                let n = dag.add_node(
                    "rock",
                    SopOp::RockForgeSop {
                        archetype: self.rock_archetype,
                        radius_m: self.rock_radius,
                        height_m: self.rock_height,
                        subdivisions: self.subdivisions,
                        seed,
                        fractured: self.fractured,
                    },
                );
                (dag, n, [1.0, 1.0, 1.0, center.x, center.y, center.z])
            }
            InverseRecipeFamily::FloraArbor => {
                let (h, crown_r, base_y, trunk_r) = match (self.flora_genome, self.flora_env) {
                    (Some(g), Some(e)) => (
                        g.height.max(0.3),
                        e.crown_radius.max(0.2),
                        e.base_position.y,
                        e.trunk_radius.max(0.04),
                    ),
                    _ => (2.0, 1.0, center.y - 1.0, 0.15),
                };
                let trunk = dag.add_node(
                    "trunk",
                    SopOp::PrimitiveGen {
                        kind: SopPrimitiveKind::Cylinder,
                        size: [trunk_r * 2.0, h * 0.45, trunk_r * 2.0],
                        segments: 6,
                        rings: 2,
                    },
                );
                let crown = dag.add_node(
                    "crown",
                    SopOp::PrimitiveGen {
                        kind: SopPrimitiveKind::Sphere,
                        size: [crown_r * 2.0, h * 0.65, crown_r * 2.0],
                        segments: 8,
                        rings: 4,
                    },
                );
                let shift = dag.add_node(
                    "c_off",
                    SopOp::Transform {
                        translate: [0.0, h * 0.35, 0.0],
                        rotate_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                );
                let merge = dag.add_node("tree", SopOp::Merge);
                let _ = dag.connect(crown, 0, shift, 0);
                let _ = dag.connect(trunk, 0, merge, 0);
                let _ = dag.connect(shift, 0, merge, 0);
                (
                    dag,
                    merge,
                    [1.0, 1.0, 1.0, center.x, base_y + h * 0.25, center.z],
                )
            }
            InverseRecipeFamily::VdbAdvectRelief => {
                let prim = dag.add_node(
                    "base",
                    SopOp::PrimitiveGen {
                        kind: self.prim_kind,
                        size: [1.0, 1.0, 1.0],
                        segments: 4,
                        rings: 3,
                    },
                );
                let vdb = dag.add_node(
                    "vdb",
                    SopOp::VdbFromPolygons {
                        voxel_size: self.vdb_voxel.max(0.18),
                        half_band_voxels: 2.5,
                        name: "s".into(),
                    },
                );
                let adv = dag.add_node(
                    "adv",
                    SopOp::VdbAdvect {
                        curl_scale: self.vdb_curl,
                        freq: self.vdb_freq,
                        dt: self.vdb_dt,
                        sharp_preserve: 0.5,
                    },
                );
                let conv = dag.add_node(
                    "conv",
                    SopOp::ConvertVdb {
                        transfer_attrs: false,
                    },
                );
                let _ = dag.connect(prim, 0, vdb, 0);
                let _ = dag.connect(vdb, 0, adv, 0);
                let _ = dag.connect(adv, 0, conv, 0);
                (
                    dag,
                    conv,
                    [
                        self.prim_size[0].max(0.2),
                        self.prim_size[1].max(0.2),
                        self.prim_size[2].max(0.2),
                        center.x,
                        center.y,
                        center.z,
                    ],
                )
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MctsArmStats {
    visits: usize,
    total_reward: f32,
    best_loss: f32,
}

fn subsample_positions(samples: &[ScanPointSample], max_pts: usize) -> Vec<Vec3> {
    if samples.len() <= max_pts {
        return samples
            .iter()
            .map(|s| Vec3::from_array(s.position))
            .collect();
    }
    let step = (samples.len() / max_pts).max(1);
    samples
        .iter()
        .step_by(step)
        .take(max_pts)
        .map(|s| Vec3::from_array(s.position))
        .collect()
}

fn nearest_point(p: Vec3, pts: &[Vec3]) -> Vec3 {
    let mut best = p;
    let mut best_d2 = f32::INFINITY;
    for &q in pts {
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best = q;
        }
    }
    best
}

fn symmetric_chamfer_mse(a: &[Vec3], b: &[Vec3]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 1e6;
    }
    let step_a = (a.len() / 64).max(1);
    let step_b = (b.len() / 64).max(1);

    let mut sum_ab = 0.0_f32;
    let mut cnt_a = 0usize;
    for &pa in a.iter().step_by(step_a).take(64) {
        let mut d2 = f32::INFINITY;
        for &pb in b.iter().step_by(step_b).take(64) {
            d2 = d2.min(pa.distance_squared(pb));
        }
        sum_ab += d2;
        cnt_a += 1;
    }

    let mut sum_ba = 0.0_f32;
    let mut cnt_b = 0usize;
    for &pb in b.iter().step_by(step_b).take(64) {
        let mut d2 = f32::INFINITY;
        for &pa in a.iter().step_by(step_a).take(64) {
            d2 = d2.min(pb.distance_squared(pa));
        }
        sum_ba += d2;
        cnt_b += 1;
    }

    (sum_ab / cnt_a.max(1) as f32) + (sum_ba / cnt_b.max(1) as f32)
}

fn eval_wrangle_chamfer_loss(
    compiled: &CompiledWrangle,
    base_geo: &GeoDetail,
    param_names: &[&str],
    param_vals: &[f32],
    target_pts: &[Vec3],
) -> Result<f32, CausalCompilerError> {
    if base_geo.point_count == 0 {
        return Ok(1e6);
    }
    let step = (base_geo.point_count / 48).max(1);
    let mut transformed = Vec::with_capacity(48);
    for pt_idx in (0..base_geo.point_count).step_by(step).take(48) {
        let (px, _) =
            compiled.eval_with_gradients(base_geo, param_names, param_vals, "P", 0, pt_idx, 0.0)?;
        let (py, _) =
            compiled.eval_with_gradients(base_geo, param_names, param_vals, "P", 1, pt_idx, 0.0)?;
        let (pz, _) =
            compiled.eval_with_gradients(base_geo, param_names, param_vals, "P", 2, pt_idx, 0.0)?;
        transformed.push(Vec3::new(px, py, pz));
    }
    Ok(symmetric_chamfer_mse(&transformed, target_pts))
}

// ============================================================================
// 3. VoMP / PhysGS Physical Material Estimator + Aleatoric/Epistemic Uncertainty
// ============================================================================

/// Configuration for [`VompPhysGsEstimator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VompClusterConfig {
    pub max_clusters: usize,
    pub ambiguity_threshold: f32,
    pub world_cell_size_m: f32,
    pub semantic_dim: usize,
    pub seed: u64,
}

impl Default for VompClusterConfig {
    fn default() -> Self {
        Self {
            max_clusters: 16,
            ambiguity_threshold: 0.45,
            world_cell_size_m: 1.0,
            semantic_dim: 32,
            seed: 0xCA05_A1F1,
        }
    }
}

/// Estimated material distribution & uncertainty for one spatial cluster (`VoMP` / `PhysGS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialMaterialCluster {
    pub cluster_id: u32,
    pub centroid: [f32; 3],
    pub radius_m: f32,
    pub sample_count: usize,
    pub dominant_card_id: u16,
    pub dominant_card_name: String,
    /// Normalized posterior probabilities across the 9 curated `ResponseCard`s.
    pub response_card_weights: [f32; 9],
    /// Inherent observation/mixture ambiguity (`[0.0, 1.0]`): posterior entropy + measurement noise.
    pub aleatoric_uncertainty: f32,
    /// Model knowledge / OOD uncertainty (`[0.0, 1.0]`): prototype distance + sparse coverage.
    pub epistemic_uncertainty: f32,
    /// Flag consumed by `foreplay-editor` to highlight ambiguous material regions.
    pub is_ambiguous: bool,
    pub mean_rgb: [f32; 3],
    pub estimated_roughness: f32,
    pub estimated_wetness: f32,
}

/// Complete `VoMP` / `PhysGS` output binding estimated materials into CausalField primitives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VompMaterialEstimate {
    pub clusters: Vec<SpatialMaterialCluster>,
    pub ambiguous_cluster_indices: Vec<usize>,
    pub world_field: WorldField,
    pub response_palette: ResponsePalette,
    pub lang_dict: LangSplatV2Dict,
    pub cluster_bindings: Vec<CausalClusterBinding16>,
    pub semantic_codes: Vec<SemanticSparseCode12>,
}

/// `VoMP` / `PhysGS` spatial material estimator with explicit aleatoric & epistemic uncertainty.
#[derive(Clone, Copy, Debug, Default)]
pub struct VompPhysGsEstimator {
    pub config: VompClusterConfig,
}

impl VompPhysGsEstimator {
    /// Construct an estimator with custom configuration.
    #[must_use]
    pub const fn new(config: VompClusterConfig) -> Self {
        Self { config }
    }

    /// Estimate `ResponseCard` weights, aleatoric/epistemic uncertainty, and `WorldField` bindings.
    pub fn estimate(
        &self,
        scan: &CapturedScan,
    ) -> Result<VompMaterialEstimate, CausalCompilerError> {
        if scan.samples.is_empty() {
            return Err(CausalCompilerError::InvalidScan(
                "cannot estimate materials on empty scan".into(),
            ));
        }

        let palette = ResponsePalette::curated_default();
        let dim = self.config.semantic_dim.clamp(8, 512);
        let mut lang_dict = LangSplatV2Dict::new_deterministic(dim, self.config.seed)
            .map_err(|e| CausalCompilerError::InvalidScan(e.to_string()))?;
        for card in &palette.cards {
            let emb = prototype_semantic_embedding(card.id, dim);
            lang_dict.set_atom(card.id as u8, &emb, &card.name);
        }

        // Spatial clustering via deterministic coarse voxel cell grouping, capped at max_clusters.
        let cell_m = (scan.half_extents()[0]
            .max(scan.half_extents()[1])
            .max(scan.half_extents()[2])
            * 0.5)
            .max(self.config.world_cell_size_m);
        let mut buckets: BTreeMap<[i32; 3], Vec<&ScanPointSample>> = BTreeMap::new();
        for s in &scan.samples {
            let key = [
                (s.position[0] / cell_m).floor() as i32,
                (s.position[1] / cell_m).floor() as i32,
                (s.position[2] / cell_m).floor() as i32,
            ];
            buckets.entry(key).or_default().push(s);
        }

        // Merge smallest buckets if exceeding max_clusters.
        let mut groups: Vec<Vec<&ScanPointSample>> = buckets.into_values().collect();
        groups.sort_by_key(|b| std::cmp::Reverse(b.len()));
        if groups.len() > self.config.max_clusters.max(1) {
            let keep = self.config.max_clusters.max(1);
            let tail: Vec<&ScanPointSample> = groups.drain(keep..).flatten().collect();
            groups[keep - 1].extend(tail);
        }

        let mut world_field = WorldField::new(self.config.world_cell_size_m);
        let mut clusters = Vec::with_capacity(groups.len());
        let mut ambiguous_cluster_indices = Vec::new();
        let mut cluster_bindings = Vec::with_capacity(groups.len());
        let mut semantic_codes = Vec::with_capacity(groups.len());

        for (cid, pts) in groups.iter().enumerate() {
            let cluster = self.score_cluster(cid as u32, pts, &palette);
            if cluster.is_ambiguous {
                ambiguous_cluster_indices.push(cid);
            }

            let centroid_v = Vec3::from_array(cluster.centroid);
            let cell_coord = world_field.world_to_cell(centroid_v);
            let mut cell = WorldFieldCell32::with_card(
                ResponseCardId::from_u16(cluster.dominant_card_id)
                    .unwrap_or(ResponseCardId::Granite),
                18.0,
            );
            cell.set_moisture(cluster.estimated_wetness);
            cell.set_active_tier(ActiveTier::Hz15);
            world_field.set_cell(cell_coord, cell);

            // Build 12-byte sparse semantic code as weighted combination of top response card atoms.
            let mut dense = vec![0.0_f32; dim];
            for (card_idx, &w) in cluster.response_card_weights.iter().enumerate() {
                if w > 0.02 {
                    let atom_emb = prototype_semantic_embedding(card_idx as u16, dim);
                    for (d, val) in atom_emb.iter().enumerate() {
                        dense[d] += w * val;
                    }
                }
            }
            let code = lang_dict.encode_dense(&dense);
            let cell_index = cid as u32;
            let binding = CausalClusterBinding16::new(
                cell_index,
                cluster.dominant_card_id,
                cid as u16,
                1.0 - cluster.aleatoric_uncertainty * 0.5,
                1.0,
                Vec3::ZERO,
                u8::from(cluster.is_ambiguous),
            );

            semantic_codes.push(code);
            cluster_bindings.push(binding);
            clusters.push(cluster);
        }

        Ok(VompMaterialEstimate {
            clusters,
            ambiguous_cluster_indices,
            world_field,
            response_palette: palette,
            lang_dict,
            cluster_bindings,
            semantic_codes,
        })
    }

    fn score_cluster(
        &self,
        cluster_id: u32,
        pts: &[&ScanPointSample],
        palette: &ResponsePalette,
    ) -> SpatialMaterialCluster {
        let n = pts.len().max(1) as f32;
        let mut sum_pos = Vec3::ZERO;
        let mut sum_rgb = [0.0_f32; 3];
        let mut rgb_count = 0usize;
        let mut sum_normal = Vec3::ZERO;
        let mut normal_count = 0usize;
        let mut rough_sum = 0.0_f32;
        let mut rough_cnt = 0usize;
        let mut wet_sum = 0.0_f32;
        let mut wet_cnt = 0usize;
        let mut label_votes = [0.0_f32; 9];

        for s in pts {
            sum_pos += Vec3::from_array(s.position);
            if let Some(rgb) = s.color_rgb {
                sum_rgb[0] += rgb[0];
                sum_rgb[1] += rgb[1];
                sum_rgb[2] += rgb[2];
                rgb_count += 1;
            }
            if let Some(nrm) = s.normal {
                sum_normal += Vec3::from_array(nrm);
                normal_count += 1;
            }
            if let Some(r) = s.roughness_hint {
                rough_sum += r;
                rough_cnt += 1;
            }
            if let Some(w) = s.wetness_hint {
                wet_sum += w;
                wet_cnt += 1;
            }
            if let Some(ref lbl) = s.label_hint {
                let lower = lbl.to_ascii_lowercase();
                for card in &palette.cards {
                    if lower.contains(&card.name.to_ascii_lowercase())
                        || (lower.contains("snow")
                            && card.id == ResponseCardId::PowderSnow.as_u16())
                        || (lower.contains("slush") && card.id == ResponseCardId::WetSlush.as_u16())
                        || (lower.contains("mud") && card.id == ResponseCardId::MuddyLoam.as_u16())
                        || (lower.contains("pine")
                            && card.id == ResponseCardId::DryPineNeedles.as_u16())
                        || (lower.contains("wood") && card.id == ResponseCardId::DryTimber.as_u16())
                        || (lower.contains("char")
                            && card.id == ResponseCardId::CharredWood.as_u16())
                        || (lower.contains("water")
                            && card.id == ResponseCardId::SeaFoamWater.as_u16())
                        || (lower.contains("basalt")
                            && card.id == ResponseCardId::WetBasalt.as_u16())
                        || (lower.contains("granite")
                            && card.id == ResponseCardId::Granite.as_u16())
                    {
                        label_votes[card.id as usize] += 1.0;
                    }
                }
            }
        }

        let centroid = sum_pos / n;
        let mean_rgb = if rgb_count > 0 {
            let inv = 1.0 / (rgb_count as f32);
            [sum_rgb[0] * inv, sum_rgb[1] * inv, sum_rgb[2] * inv]
        } else {
            [0.45, 0.45, 0.45]
        };

        // Measure color & normal variance for aleatoric uncertainty.
        let mut color_var = 0.0_f32;
        if rgb_count > 1 {
            for s in pts {
                if let Some(rgb) = s.color_rgb {
                    let dr = rgb[0] - mean_rgb[0];
                    let dg = rgb[1] - mean_rgb[1];
                    let db = rgb[2] - mean_rgb[2];
                    color_var += dr * dr + dg * dg + db * db;
                }
            }
            color_var /= rgb_count as f32;
        }
        let normal_dispersion = if normal_count > 1 {
            let avg_n_len = (sum_normal / normal_count as f32).length().clamp(0.0, 1.0);
            (1.0 - avg_n_len).clamp(0.0, 1.0)
        } else {
            0.25
        };

        let mut radius_m = 0.05_f32;
        for s in pts {
            radius_m = radius_m.max(centroid.distance(Vec3::from_array(s.position)) + s.radius);
        }

        let luma = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2];
        let green_bias = mean_rgb[1] - 0.5 * (mean_rgb[0] + mean_rgb[2]);
        let blue_bias = mean_rgb[2] - 0.5 * (mean_rgb[0] + mean_rgb[1]);
        let est_roughness = if rough_cnt > 0 {
            (rough_sum / rough_cnt as f32).clamp(0.02, 1.0)
        } else {
            (0.35 + normal_dispersion * 0.65).clamp(0.05, 0.98)
        };
        let est_wetness = if wet_cnt > 0 {
            (wet_sum / wet_cnt as f32).clamp(0.0, 1.0)
        } else {
            (0.45 * (1.0 - est_roughness) + 0.35 * blue_bias.max(0.0)).clamp(0.0, 1.0)
        };

        // Prototype feature vectors for the 9 curated ResponseCards:
        // [luma, green_bias, blue_bias, roughness, wetness]
        let prototypes: [[f32; 5]; 9] = [
            [0.52, -0.02, 0.00, 0.55, 0.08],  // 0: Granite
            [0.24, -0.01, 0.03, 0.22, 0.72],  // 1: WetBasalt
            [0.28, 0.12, -0.06, 0.85, 0.12],  // 2: DryPineNeedles
            [0.90, 0.00, 0.04, 0.68, 0.25],   // 3: PowderSnow
            [0.62, 0.00, 0.06, 0.28, 0.75],   // 4: WetSlush
            [0.26, -0.03, -0.05, 0.48, 0.68], // 5: MuddyLoam
            [0.44, -0.05, -0.09, 0.72, 0.12], // 6: DryTimber
            [0.08, 0.00, 0.00, 0.88, 0.02],   // 7: CharredWood
            [0.46, 0.04, 0.20, 0.06, 1.00],   // 8: SeaFoamWater
        ];

        let obs = [luma, green_bias, blue_bias, est_roughness, est_wetness];
        let mut logits = [0.0_f32; 9];
        let mut min_dist2 = f32::INFINITY;
        let inv_temp = 12.0_f32;
        for (i, proto) in prototypes.iter().enumerate() {
            let mut d2 = 0.0_f32;
            for k in 0..5 {
                let d = obs[k] - proto[k];
                d2 += d * d;
            }
            min_dist2 = min_dist2.min(d2);
            let label_bonus = (label_votes[i] / n) * 4.5;
            logits[i] = -inv_temp * d2 + label_bonus;
        }

        // Softmax over 9 ResponseCards.
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = [0.0_f32; 9];
        let mut sum_exp = 0.0_f32;
        for i in 0..9 {
            let e = (logits[i] - max_l).exp();
            weights[i] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-8);
        let mut best_id = 0usize;
        let mut best_w = -1.0_f32;
        let mut entropy = 0.0_f32;
        for (i, w) in weights.iter_mut().enumerate() {
            *w *= inv_sum;
            if *w > best_w {
                best_w = *w;
                best_id = i;
            }
            if *w > 1e-7 {
                entropy -= *w * w.ln();
            }
        }
        let norm_entropy = (entropy / (9.0_f32).ln()).clamp(0.0, 1.0);

        // Aleatoric uncertainty: mixture ambiguity (entropy) + sensor observation variance.
        let obs_noise = (color_var * 3.5 + normal_dispersion * 0.45).clamp(0.0, 1.0);
        let aleatoric_uncertainty = (0.65 * norm_entropy + 0.35 * obs_noise).clamp(0.0, 1.0);

        // Epistemic uncertainty: out-of-distribution feature distance + sample sparsity.
        let ood_dist = (min_dist2.sqrt() * 1.35).clamp(0.0, 1.0);
        let sparsity = (1.0 / (1.0 + (pts.len() as f32).sqrt() * 0.45)).clamp(0.0, 1.0);
        let missing_channels = if rgb_count == 0 || normal_count == 0 {
            0.22
        } else {
            0.0
        };
        let epistemic_uncertainty =
            (0.50 * ood_dist + 0.35 * sparsity + 0.15 * missing_channels).clamp(0.0, 1.0);

        let is_ambiguous = aleatoric_uncertainty >= self.config.ambiguity_threshold
            || epistemic_uncertainty >= self.config.ambiguity_threshold;

        SpatialMaterialCluster {
            cluster_id,
            centroid: centroid.to_array(),
            radius_m,
            sample_count: pts.len(),
            dominant_card_id: best_id as u16,
            dominant_card_name: palette.get(best_id as u16).name.clone(),
            response_card_weights: weights,
            aleatoric_uncertainty,
            epistemic_uncertainty,
            is_ambiguous,
            mean_rgb,
            estimated_roughness: est_roughness,
            estimated_wetness: est_wetness,
        }
    }
}

fn prototype_semantic_embedding(card_id: u16, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    let mut norm_sq = 0.0_f32;
    let phase = (f32::from(card_id) + 1.0) * 1.37;
    for (d, slot) in v.iter_mut().enumerate() {
        let val =
            ((d as f32 * 0.618 + phase).sin() + 0.5 * (d as f32 * 0.27 + phase * 2.1).cos()) * 0.5;
        *slot = val;
        norm_sq += val * val;
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for slot in &mut v {
        *slot *= inv;
    }
    v
}

// ============================================================================
// 4. VLMaterial / M-021 Differentiable PolyCopGpu Parameter Fitter
// ============================================================================

/// Configuration for [`PolyCopMaterialFitter`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyCopFitConfig {
    pub width: u32,
    pub height: u32,
    pub iterations: usize,
    pub step_size: f32,
}

impl Default for PolyCopFitConfig {
    fn default() -> Self {
        Self {
            width: 32,
            height: 32,
            iterations: 16,
            step_size: 0.15,
        }
    }
}

/// Fitted `PolyCopGraph` procedural material parameters & rendered RGBA output.
#[derive(Clone, Debug, PartialEq)]
pub struct PolyCopFitResult {
    pub graph: PolyCopGraph,
    pub output_node: CopNodeId,
    pub worley_frequency: f32,
    pub strata_period_m: f32,
    pub strata_warp_amplitude_m: f32,
    pub initial_rmse: f32,
    pub fitted_rmse: f32,
    pub rendered_rgba_f32: Vec<[f32; 4]>,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

/// `VLMaterial` / `M-021` differentiable `PolyCopGpu` parameter fitter.
#[derive(Clone, Copy, Debug, Default)]
pub struct PolyCopMaterialFitter {
    pub config: PolyCopFitConfig,
}

impl PolyCopMaterialFitter {
    /// Construct a `PolyCopMaterialFitter` with custom [`PolyCopFitConfig`].
    #[must_use]
    pub const fn new(config: PolyCopFitConfig) -> Self {
        Self { config }
    }

    /// Fit a `PolyCopGraph` (`WorleyCell -> CurlWarp -> StrataRamp -> Output`) to a target
    /// RGBA8 texture using `PolyCopGpu::new_offline` finite-difference gradient descent.
    pub fn fit_rgba8(
        &self,
        src_width: u32,
        src_height: u32,
        target_rgba8: &[u8],
    ) -> Result<PolyCopFitResult, CausalCompilerError> {
        let w = self.config.width.max(4);
        let h = self.config.height.max(4);
        let target_f32 = resample_rgba8_to_f32(src_width, src_height, target_rgba8, w, h);

        // Derive initial color stops from quantiles of target luminance.
        let mut sorted: Vec<(f32, [f32; 4])> = target_f32
            .iter()
            .map(|c| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], *c))
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let pick_stop = |frac: f32| -> StrataRampStop {
            let idx = ((sorted.len().saturating_sub(1)) as f32 * frac).round() as usize;
            StrataRampStop {
                rgba: sorted[idx].1,
            }
        };
        let stops = vec![
            pick_stop(0.10),
            pick_stop(0.38),
            pick_stop(0.68),
            pick_stop(0.92),
        ];

        let mut gpu = PolyCopGpu::new_offline(w, h)
            .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
        let mut cache = PolyCopCache::new();

        // Optimize [worley_freq, strata_period, warp_amp] via coordinate finite-difference steps.
        let mut params = [0.06_f32, 10.0_f32, 2.0_f32];
        let (mut graph, worley_id, curl_id, strata_id, out_id) =
            build_polycop_material_graph(w, h, params[0], params[1], params[2], &stops)?;

        let initial_rep = gpu
            .evaluate(&graph, out_id, &mut cache)
            .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
        let initial_rgba = initial_rep.output.to_rgba_f32();
        let initial_rmse = rgba_rmse(&initial_rgba, &target_f32);
        let mut best_rmse = initial_rmse;
        let mut best_rgba = initial_rgba;

        let eps = [0.015_f32, 1.5_f32, 0.5_f32];
        let bounds = [
            (0.01_f32, 0.35_f32),
            (2.0_f32, 48.0_f32),
            (0.0_f32, 12.0_f32),
        ];
        let mut step_scale = self.config.step_size.clamp(0.05, 1.0);

        for _iter in 0..self.config.iterations {
            let mut improved = false;
            for axis in 0..3 {
                let mut p_plus = params;
                let mut p_minus = params;
                p_plus[axis] = (params[axis] + eps[axis]).clamp(bounds[axis].0, bounds[axis].1);
                p_minus[axis] = (params[axis] - eps[axis]).clamp(bounds[axis].0, bounds[axis].1);

                let rmse_plus = eval_polycop_params(
                    &mut gpu,
                    &mut graph,
                    &mut cache,
                    worley_id,
                    curl_id,
                    strata_id,
                    out_id,
                    p_plus,
                    &stops,
                    &target_f32,
                )?
                .0;
                let rmse_minus = eval_polycop_params(
                    &mut gpu,
                    &mut graph,
                    &mut cache,
                    worley_id,
                    curl_id,
                    strata_id,
                    out_id,
                    p_minus,
                    &stops,
                    &target_f32,
                )?
                .0;

                let grad = (rmse_plus - rmse_minus) / (2.0 * eps[axis]).max(1e-5);
                let cand_val = (params[axis] - step_scale * grad * eps[axis] * 25.0)
                    .clamp(bounds[axis].0, bounds[axis].1);
                let mut cand_params = params;
                cand_params[axis] = cand_val;
                let (cand_rmse, cand_rgba) = eval_polycop_params(
                    &mut gpu,
                    &mut graph,
                    &mut cache,
                    worley_id,
                    curl_id,
                    strata_id,
                    out_id,
                    cand_params,
                    &stops,
                    &target_f32,
                )?;
                if cand_rmse < best_rmse {
                    best_rmse = cand_rmse;
                    params = cand_params;
                    best_rgba = cand_rgba;
                    improved = true;
                }
            }
            if !improved {
                step_scale *= 0.6;
            }
        }

        // Sync final best parameters onto `graph` and run final cached evaluation.
        let (final_rmse, final_rgba, report) = {
            update_polycop_nodes(&mut graph, worley_id, curl_id, strata_id, params, &stops)?;
            let rep = gpu
                .evaluate(&graph, out_id, &mut cache)
                .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
            let rgba = rep.output.to_rgba_f32();
            (rgba_rmse(&rgba, &target_f32), rgba, rep)
        };

        Ok(PolyCopFitResult {
            graph,
            output_node: out_id,
            worley_frequency: params[0],
            strata_period_m: params[1],
            strata_warp_amplitude_m: params[2],
            initial_rmse,
            fitted_rmse: final_rmse.min(best_rmse),
            rendered_rgba_f32: if final_rmse <= best_rmse {
                final_rgba
            } else {
                best_rgba
            },
            cache_hits: report.cache_hits,
            cache_misses: report.cache_misses,
        })
    }
}

fn build_polycop_material_graph(
    w: u32,
    h: u32,
    worley_freq: f32,
    strata_period: f32,
    warp_amp: f32,
    stops: &[StrataRampStop],
) -> Result<(PolyCopGraph, CopNodeId, CopNodeId, CopNodeId, CopNodeId), CausalCompilerError> {
    let mut graph = PolyCopGraph::new(w, h, bevy_math::Vec2::ZERO, 1.0);
    let worley = graph
        .add_node(
            "worley",
            CopNodeKind::WorleyCell(WorleyCellConfig {
                seed: 101,
                mode: WorleyMode::F2MinusF1,
                frequency: worley_freq,
                jitter: 0.9,
                gain: 1.0,
                bias: 0.0,
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    let curl = graph
        .add_node(
            "curl",
            CopNodeKind::CurlWarp(CurlWarpConfig {
                seed: 202,
                frequency: 0.04,
                amplitude_m: warp_amp,
                epsilon_m: 0.5,
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    let strata = graph
        .add_node(
            "strata",
            CopNodeKind::StrataRamp(StrataRampConfig {
                period_m: strata_period,
                warp_amplitude_m: warp_amp,
                warp_frequency: 0.03,
                dip_tilt_xz: bevy_math::Vec2::new(0.05, -0.03),
                stops: stops.to_vec(),
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    let out = graph
        .add_node("output", CopNodeKind::Output)
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;

    graph
        .connect(worley, curl, 0)
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    graph
        .connect(curl, strata, 0)
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    graph
        .connect(strata, out, 0)
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;

    Ok((graph, worley, curl, strata, out))
}

fn update_polycop_nodes(
    graph: &mut PolyCopGraph,
    worley_id: CopNodeId,
    curl_id: CopNodeId,
    strata_id: CopNodeId,
    params: [f32; 3],
    stops: &[StrataRampStop],
) -> Result<(), CausalCompilerError> {
    graph
        .set_node_kind(
            worley_id,
            CopNodeKind::WorleyCell(WorleyCellConfig {
                seed: 101,
                mode: WorleyMode::F2MinusF1,
                frequency: params[0],
                jitter: 0.9,
                gain: 1.0,
                bias: 0.0,
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    graph
        .set_node_kind(
            curl_id,
            CopNodeKind::CurlWarp(CurlWarpConfig {
                seed: 202,
                frequency: 0.04,
                amplitude_m: params[2],
                epsilon_m: 0.5,
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    graph
        .set_node_kind(
            strata_id,
            CopNodeKind::StrataRamp(StrataRampConfig {
                period_m: params[1],
                warp_amplitude_m: params[2],
                warp_frequency: 0.03,
                dip_tilt_xz: bevy_math::Vec2::new(0.05, -0.03),
                stops: stops.to_vec(),
            }),
        )
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_polycop_params(
    gpu: &mut PolyCopGpu,
    graph: &mut PolyCopGraph,
    cache: &mut PolyCopCache,
    worley_id: CopNodeId,
    curl_id: CopNodeId,
    strata_id: CopNodeId,
    out_id: CopNodeId,
    params: [f32; 3],
    stops: &[StrataRampStop],
    target_f32: &[[f32; 4]],
) -> Result<(f32, Vec<[f32; 4]>), CausalCompilerError> {
    update_polycop_nodes(graph, worley_id, curl_id, strata_id, params, stops)?;
    let rep = gpu
        .evaluate(graph, out_id, cache)
        .map_err(|e| CausalCompilerError::PolyCop(e.to_string()))?;
    let rgba = rep.output.to_rgba_f32();
    let rmse = rgba_rmse(&rgba, target_f32);
    Ok((rmse, rgba))
}

fn resample_rgba8_to_f32(
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Vec<[f32; 4]> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut out = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        let sy = (y * sh / dh).min(sh - 1);
        for x in 0..dw {
            let sx = (x * sw / dw).min(sw - 1);
            let off = (sy * sw + sx) * 4;
            if off + 3 < rgba8.len() {
                out.push([
                    f32::from(rgba8[off]) / 255.0,
                    f32::from(rgba8[off + 1]) / 255.0,
                    f32::from(rgba8[off + 2]) / 255.0,
                    f32::from(rgba8[off + 3]) / 255.0,
                ]);
            } else {
                out.push([0.5, 0.5, 0.5, 1.0]);
            }
        }
    }
    out
}

fn rgba_rmse(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    let n = a.len().min(b.len()).max(1);
    let mut acc = 0.0_f64;
    for i in 0..n {
        for c in 0..3 {
            let d = f64::from(a[i][c] - b[i][c]);
            acc += d * d;
        }
    }
    (acc / (n * 3) as f64).sqrt() as f32
}

// ============================================================================
// 5. `.fntc-v2` Offline Baker (`>= 0.985` SSIM Gate + Binary Serialization)
// ============================================================================

/// Output of [`FntcV2Baker::bake_rgba8`] with verified perceptual SSIM & binary blob.
#[derive(Clone, Debug, PartialEq)]
pub struct FntcV2BakeResult {
    pub material: FntcV2Material,
    pub encoded_blob: Vec<u8>,
    pub ssim: f64,
    pub psnr_db: f64,
    pub compression_ratio_vs_bc7: f64,
    pub vram_bytes: usize,
}

/// Offline `.fntc-v2` baker (`ChebyshevKanMaterial` `<= 2.4 KiB` + 2-bit Lloyd-Max residual)
/// enforcing the `>= 0.985` SSIM quality gate.
#[derive(Clone, Copy, Debug)]
pub struct FntcV2Baker {
    pub height_scale: f32,
    pub min_ssim_gate: f64,
}

impl Default for FntcV2Baker {
    fn default() -> Self {
        Self {
            height_scale: 0.05,
            min_ssim_gate: FNTC_V2_SSIM_GATE,
        }
    }
}

impl FntcV2Baker {
    /// Bake a target RGBA8 texture into an [`FntcV2Material`] + binary `.fntc-v2` blob,
    /// fitting spatial Chebyshev-KAN harmonics (`<= 2.4 KiB`) + dual-codebook 2-bit Lloyd-Max
    /// micro-residuals and enforcing `SSIM >= min_ssim_gate` (`0.985`).
    pub fn bake_rgba8(
        &self,
        width: u32,
        height: u32,
        target_rgba8: &[u8],
    ) -> Result<FntcV2BakeResult, CausalCompilerError> {
        let w = width.max(1);
        let h = height.max(1);
        if target_rgba8.len() < (w as usize) * (h as usize) * 4 {
            return Err(CausalCompilerError::InvalidScan(
                "RGBA8 buffer smaller than width * height * 4".into(),
            ));
        }

        const {
            assert!(FNTC_V2_KAN_BASE_BYTES <= FNTC_V2_KAN_BUDGET_BYTES);
        }

        // Candidate list: (material, decoded-SSIM). Selection below prefers the
        // smallest material (honest `total_vram_bytes`) that clears the SSIM gate,
        // tie-broken by higher SSIM.
        let mut candidates: Vec<(FntcV2Material, f64)> = Vec::new();
        let add_candidate = |candidates: &mut Vec<(FntcV2Material, f64)>,
                             material: FntcV2Material| {
            let decoded = material.decode_rgba8();
            let ssim = compute_ssim_rgba8(target_rgba8, &decoded, w, h);
            candidates.push((material, ssim));
        };

        // Fit spatial Chebyshev harmonics for RGB (T0, T1, T2 over periodic sin/cos(2pi u/v))
        // plus fallback to FntcV2Material::fit_from_rgba8 (mean KAN).
        let kan_spatial = fit_spatial_chebyshev_kan(w, h, target_rgba8);
        let mat_spatial = FntcV2Material::from_kan_and_targets(
            w,
            h,
            self.height_scale,
            kan_spatial.clone(),
            target_rgba8,
        );
        add_candidate(&mut candidates, mat_spatial);
        let mat_mean = FntcV2Material::fit_from_rgba8(w, h, target_rgba8, self.height_scale);
        let mean_kan = mat_mean.kan_base.clone();
        add_candidate(&mut candidates, mat_mean);

        // Only spend bake time chasing the rate target when the fixed KAN+uniform
        // overhead already leaves enough room for it to be reachable at all.
        let fixed_bytes = FNTC_V2_KAN_BASE_BYTES + FNTC_V2_UNIFORM_BYTES;
        let rate_target_reachable = candidates.first().is_some_and(|(m, _)| {
            (m.equivalent_bc7_pbr13_bytes() as f64) / FNTC_V2_TARGET_COMPRESSION_RATIO_VS_BC7
                >= fixed_bytes as f64
        });

        let pick_best = |candidates: &[(FntcV2Material, f64)]| -> Option<usize> {
            let mut best: Option<(usize, usize, f64)> = None;
            for (i, (material, ssim)) in candidates.iter().enumerate() {
                if *ssim < self.min_ssim_gate {
                    continue;
                }
                let bytes = material.total_vram_bytes();
                match best {
                    None => best = Some((i, bytes, *ssim)),
                    Some((_, best_bytes, best_ssim)) => {
                        if bytes < best_bytes || (bytes == best_bytes && *ssim > best_ssim) {
                            best = Some((i, bytes, *ssim));
                        }
                    }
                }
            }
            best.map(|(i, _, _)| i)
        };

        let mut tried_cheap_1bit = false;
        let mut tried_refined: Option<bool> = None;
        loop {
            let best = pick_best(&candidates);
            let need_more = if rate_target_reachable {
                match best {
                    Some(i) => {
                        candidates[i].0.compression_ratio_vs_bc7_pbr13()
                            < FNTC_V2_TARGET_COMPRESSION_RATIO_VS_BC7
                    }
                    None => true,
                }
            } else {
                false
            };
            if !need_more {
                break;
            }
            if !tried_cheap_1bit {
                tried_cheap_1bit = true;
                let mat_spatial_1bit = FntcV2Material::from_kan_and_targets_1bit(
                    w,
                    h,
                    self.height_scale,
                    kan_spatial.clone(),
                    target_rgba8,
                );
                add_candidate(&mut candidates, mat_spatial_1bit);
                let mat_mean_1bit = FntcV2Material::from_kan_and_targets_1bit(
                    w,
                    h,
                    self.height_scale,
                    mean_kan.clone(),
                    target_rgba8,
                );
                add_candidate(&mut candidates, mat_mean_1bit);
                continue;
            }
            if tried_refined.is_none() {
                tried_refined = Some(false);
                if let Some(kan_refined) = refine_spatial_chebyshev_kan(w, h, target_rgba8) {
                    tried_refined = Some(true);
                    let mat_refined_1bit = FntcV2Material::from_kan_and_targets_1bit(
                        w,
                        h,
                        self.height_scale,
                        kan_refined.clone(),
                        target_rgba8,
                    );
                    add_candidate(&mut candidates, mat_refined_1bit);
                    let mat_refined = FntcV2Material::from_kan_and_targets(
                        w,
                        h,
                        self.height_scale,
                        kan_refined,
                        target_rgba8,
                    );
                    add_candidate(&mut candidates, mat_refined);
                }
                continue;
            }
            break;
        }

        let Some(best_index) = pick_best(&candidates) else {
            let best_ssim = candidates
                .iter()
                .map(|(_, ssim)| *ssim)
                .fold(f64::NEG_INFINITY, f64::max);
            return Err(CausalCompilerError::SsimGateFailed {
                ssim: best_ssim,
                required: self.min_ssim_gate,
            });
        };
        let (material, ssim) = candidates.swap_remove(best_index);
        let decoded = material.decode_rgba8();
        let psnr_db = compute_psnr_rgba8(target_rgba8, &decoded, w, h);
        let encoded_blob = encode_fntc_v2_blob(&material);
        let compression_ratio_vs_bc7 = material.compression_ratio_vs_bc7_pbr13();
        let vram_bytes = material.total_vram_bytes();

        Ok(FntcV2BakeResult {
            material,
            encoded_blob,
            ssim,
            psnr_db,
            compression_ratio_vs_bc7,
            vram_bytes,
        })
    }

    /// Bake directly from a fitted [`CopCable`] (`PolyCopGpu` output) into `.fntc-v2`.
    pub fn bake_from_cop_cable(
        &self,
        cable: &CopCable,
    ) -> Result<FntcV2BakeResult, CausalCompilerError> {
        let (w, h) = cable.dimensions();
        let rgba_f32 = cable.to_rgba_f32();
        let mut rgba8 = Vec::with_capacity(rgba_f32.len() * 4);
        for c in rgba_f32 {
            rgba8.push((c[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((c[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((c[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((c[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        self.bake_rgba8(w, h, &rgba8)
    }
}

/// Fit 2-layer spatial Chebyshev harmonics (`T_0..T_4` + composed `T_8/T_12/T_16`)
/// and return the raw `6 -> 8 -> 13` layer coefficients.
fn fit_spatial_chebyshev_layers(
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> ([[[f32; 5]; 6]; 8], [[[f32; 5]; 8]; 13]) {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);

    // 21-basis 2-layer Chebyshev expansion over periodic sin/cos(2pi u/v):
    // [1, T1..T4(sin u), T1..T4(cos u), T1..T4(sin v), T1..T4(cos v),
    //  T2(T4(cos u)) = cos(8*2pi u), T3(T4(cos u)) = cos(12*2pi u),
    //  T2(T4(cos v)) = cos(8*2pi v), T3(T4(cos v)) = cos(12*2pi v)]
    const B: usize = 21;
    let mut gram = [[0.0_f64; B]; B];
    let mut rhs = [[0.0_f64; 3]; B];
    let mut n = 0usize;

    let cheb4 = |x: f64| -> [f64; 4] {
        let t1 = x;
        let t2 = 2.0 * x * x - 1.0;
        let t3 = 2.0 * x * t2 - t1;
        let t4 = 2.0 * x * t3 - t2;
        [t1, t2, t3, t4]
    };

    for y in (0..h).step_by(step_y) {
        let v = (y as f32 + 0.5) / (h as f32);
        let (sv, cv) = (TAU * v).sin_cos();
        let tsv = cheb4(f64::from(sv));
        let tcv = cheb4(f64::from(cv));
        let hv = cheb4(tcv[3]);
        for x in (0..w).step_by(step_x) {
            let u = (x as f32 + 0.5) / (w as f32);
            let (su, cu) = (TAU * u).sin_cos();
            let tsu = cheb4(f64::from(su));
            let tcu = cheb4(f64::from(cu));
            let hu = cheb4(tcu[3]);
            let mut feat = [0.0_f64; B];
            feat[0] = 1.0;
            feat[1..5].copy_from_slice(&tsu);
            feat[5..9].copy_from_slice(&tcu);
            feat[9..13].copy_from_slice(&tsv);
            feat[13..17].copy_from_slice(&tcv);
            feat[17] = hu[1]; // cos(8 * 2pi u)
            feat[18] = hu[2]; // cos(12 * 2pi u)
            feat[19] = hv[1]; // cos(8 * 2pi v)
            feat[20] = hv[2]; // cos(12 * 2pi v)

            let off = (y * w + x) * 4;
            let rgb = [
                f64::from(rgba8[off]) / 255.0,
                f64::from(rgba8[off + 1]) / 255.0,
                f64::from(rgba8[off + 2]) / 255.0,
            ];
            for i in 0..B {
                for j in 0..B {
                    gram[i][j] += feat[i] * feat[j];
                }
                for c in 0..3 {
                    rhs[i][c] += feat[i] * rgb[c];
                }
            }
            n += 1;
        }
    }
    for (i, row) in gram.iter_mut().enumerate() {
        row[i] += 1e-2 * (n.max(1) as f64);
    }

    let mut coeffs = [[0.0_f32; 3]; B];
    for c in 0..3 {
        let mut b_col = [0.0_f64; B];
        for i in 0..B {
            b_col[i] = rhs[i][c];
        }
        if let Some(sol) = solve_linear_system_n::<B>(&gram, &mut b_col) {
            for i in 0..B {
                coeffs[i][c] = sol[i].clamp(-4.0, 4.0) as f32;
            }
        }
    }

    let mut hidden = [[[0.0_f32; 5]; 6]; 8];
    // hidden[0..=3] pass through sin(u), cos(u), sin(v), cos(v);
    // hidden[4] = 1 via T0(lod); hidden[5] = T4(cos u); hidden[6] = T4(cos v).
    hidden[0][0][1] = 1.0;
    hidden[1][1][1] = 1.0;
    hidden[2][2][1] = 1.0;
    hidden[3][3][1] = 1.0;
    hidden[4][4][0] = 1.0;
    hidden[5][1][4] = 1.0;
    hidden[6][3][4] = 1.0;

    let mut output = [[[0.0_f32; 5]; 8]; 13];
    output[CH_AO][4][0] = 1.0;
    output[CH_ROUGHNESS][4][0] = 0.5;
    output[CH_DISPLACEMENT][0][1] = 0.08;
    output[CH_DISPLACEMENT][2][1] = 0.06;

    let ch_rgb = [CH_DIFFUSE_R, CH_DIFFUSE_G, CH_DIFFUSE_B];
    for (c, &ch) in ch_rgb.iter().enumerate() {
        output[ch][4][0] = coeffs[0][c];
        for deg in 1..=4 {
            output[ch][0][deg] = coeffs[deg][c];
            output[ch][1][deg] = coeffs[4 + deg][c];
            output[ch][2][deg] = coeffs[8 + deg][c];
            output[ch][3][deg] = coeffs[12 + deg][c];
        }
        output[ch][5][2] = coeffs[17][c];
        output[ch][5][3] = coeffs[18][c];
        output[ch][6][2] = coeffs[19][c];
        output[ch][6][3] = coeffs[20][c];
    }

    (hidden, output)
}

/// Fit 2-layer spatial Chebyshev harmonics (`T_0..T_4` + composed `T_8/T_12/T_16`) into
/// `ChebyshevKanMaterial` (`6 -> 8 -> 13`).
fn fit_spatial_chebyshev_kan(width: u32, height: u32, rgba8: &[u8]) -> ChebyshevKanMaterial {
    let (hidden, output) = fit_spatial_chebyshev_layers(width, height, rgba8);
    ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap_or_else(|| {
        ChebyshevKanMaterial::from_layers(&[[[0.0; 5]; 6]; 8], &[[[0.0; 5]; 8]; 13])
            .expect("zero KAN valid")
    })
}

/// Sample budget and optimizer settings for the nonlinear Chebyshev-KAN refinement.
const FNTC_REFINE_SAMPLE_BUDGET: usize = 8192;
const FNTC_REFINE_STEPS: usize = 2000;
const FNTC_REFINE_LEARNING_RATE: f32 = 0.02;

/// `T_0..T_4(x)` values used by the Chebyshev-KAN value path.
fn cheb_basis5(x: f32) -> [f32; 5] {
    let x2 = x * x;
    [
        1.0,
        x,
        2.0 * x2 - 1.0,
        4.0 * x * x2 - 3.0 * x,
        8.0 * x2 * x2 - 8.0 * x2 + 1.0,
    ]
}

/// `T_0..T_4'(x)` derivatives of the Chebyshev basis.
fn cheb_basis5_deriv(x: f32) -> [f32; 5] {
    let x2 = x * x;
    [0.0, 1.0, 4.0 * x, 12.0 * x2 - 3.0, 32.0 * x2 * x - 16.0 * x]
}

/// Deterministic nonlinear refinement of the two-layer Chebyshev-KAN hidden layer.
///
/// The closed-form spatial fit (`fit_spatial_chebyshev_layers`) caps every hidden
/// unit at a single univariate harmonic chain: the output layer can only re-combine
/// them additively, so cross-frequency terms (e.g. `sin(2u)·cos(2v)`) can never be
/// represented. Here the 240 hidden + 120 RGB output coefficients are refined with
/// Adam on the luma MSE over a strided sample covering the texture. Composing the
/// degree-4 output polynomials over hidden units that mix several inputs creates
/// the missing cross terms, which shrinks the residual enough for the 1-bit stream.
/// The fitted coefficients are quantized back through binary16 via
/// [`ChebyshevKanMaterial::from_layers`], exactly like the closed-form fit.
fn refine_spatial_chebyshev_kan(
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Option<ChebyshevKanMaterial> {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let total = w.checked_mul(h)?;
    if total == 0 || rgba8.len() < total * 4 {
        return None;
    }

    let (mut hidden, mut output) = fit_spatial_chebyshev_layers(width, height, rgba8);
    // Start from the same binary16-rounded coefficients the decoder will see.
    for row in hidden.iter_mut() {
        for edge in row.iter_mut() {
            for c in edge.iter_mut() {
                *c = f16_bits_to_f32(f32_to_f16_bits(*c));
            }
        }
    }
    for row in output.iter_mut() {
        for edge in row.iter_mut() {
            for c in edge.iter_mut() {
                *c = f16_bits_to_f32(f32_to_f16_bits(*c));
            }
        }
    }

    let stride = (total / FNTC_REFINE_SAMPLE_BUDGET.max(1)).max(1);
    let mut sample_inp: Vec<[[f32; 5]; 6]> = Vec::new();
    let mut sample_target: Vec<[f32; 3]> = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        let x = idx % w;
        let y = idx / w;
        let u = (x as f32 + 0.5) / w as f32;
        let v = (y as f32 + 0.5) / h as f32;
        let (su, cu) = (TAU * u).sin_cos();
        let (sv, cv) = (TAU * v).sin_cos();
        let xs = [su, cu, sv, cv, 0.0_f32, 0.0_f32];
        let mut inp = [[0.0_f32; 5]; 6];
        for (i, &xv) in xs.iter().enumerate() {
            inp[i] = cheb_basis5(xv);
        }
        let off = idx * 4;
        sample_inp.push(inp);
        sample_target.push([
            f32::from(rgba8[off]) / 255.0,
            f32::from(rgba8[off + 1]) / 255.0,
            f32::from(rgba8[off + 2]) / 255.0,
        ]);
        idx += stride;
    }
    let n = sample_inp.len();
    if n == 0 {
        return None;
    }

    // Parameter layout: hidden `[j][i][d]` (8*6*5 = 240) then output RGB channels
    // 1..=3 `[c][j][d]` (3*8*5 = 120). Other channels keep their defaults.
    const HP: usize = 8 * 6 * 5;
    const OP: usize = 3 * 8 * 5;
    let mut params = vec![0.0_f32; HP + OP];
    for j in 0..8 {
        for i in 0..6 {
            for d in 0..5 {
                params[j * 30 + i * 5 + d] = hidden[j][i][d];
            }
        }
    }
    for c in 0..3 {
        for j in 0..8 {
            for d in 0..5 {
                params[HP + c * 40 + j * 5 + d] = output[1 + c][j][d];
            }
        }
    }

    let mut m = vec![0.0_f32; params.len()];
    let mut v = vec![0.0_f32; params.len()];
    let mut g = vec![0.0_f32; params.len()];
    let luma = [0.2126_f32, 0.7152, 0.0722];
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let eps = 1e-8_f32;

    for step in 0..FNTC_REFINE_STEPS {
        g.iter_mut().for_each(|x| *x = 0.0);
        for s in 0..n {
            let inp = &sample_inp[s];
            let target = &sample_target[s];
            let mut hs = [0.0_f32; 8];
            for j in 0..8 {
                let mut sum = 0.0_f32;
                for i in 0..6 {
                    for d in 0..5 {
                        sum += params[j * 30 + i * 5 + d] * inp[i][d];
                    }
                }
                hs[j] = sum;
            }
            let mut hc = [[0.0_f32; 5]; 8];
            let mut hcd = [[0.0_f32; 5]; 8];
            for j in 0..8 {
                hc[j] = cheb_basis5(hs[j]);
                hcd[j] = cheb_basis5_deriv(hs[j]);
            }
            let mut out = [0.0_f32; 3];
            for c in 0..3 {
                let mut sum = 0.0_f32;
                for j in 0..8 {
                    for d in 0..5 {
                        sum += params[HP + c * 40 + j * 5 + d] * hc[j][d];
                    }
                }
                out[c] = sum;
            }
            let e = luma[0] * (out[0] - target[0])
                + luma[1] * (out[1] - target[1])
                + luma[2] * (out[2] - target[2]);
            let de = 2.0 * e / n as f32;
            let dout = [de * luma[0], de * luma[1], de * luma[2]];
            let mut dh = [0.0_f32; 8];
            for c in 0..3 {
                for j in 0..8 {
                    for d in 0..5 {
                        let oidx = HP + c * 40 + j * 5 + d;
                        g[oidx] += dout[c] * hc[j][d];
                        dh[j] += dout[c] * params[oidx] * hcd[j][d];
                    }
                }
            }
            for j in 0..8 {
                for i in 0..6 {
                    for d in 0..5 {
                        g[j * 30 + i * 5 + d] += dh[j] * inp[i][d];
                    }
                }
            }
        }

        let lr =
            FNTC_REFINE_LEARNING_RATE * (1.0 - step as f32 / FNTC_REFINE_STEPS as f32).max(0.05);
        let bc1 = 1.0 - b1.powi((step + 1) as i32);
        let bc2 = 1.0 - b2.powi((step + 1) as i32);
        for p in 0..params.len() {
            let wd = if p < HP { 1e-6_f32 } else { 1e-7_f32 };
            let grad = g[p] + wd * params[p];
            m[p] = b1 * m[p] + (1.0 - b1) * grad;
            v[p] = b2 * v[p] + (1.0 - b2) * grad * grad;
            let mh = m[p] / bc1;
            let vh = v[p] / bc2;
            params[p] -= lr * mh / (vh.sqrt() + eps);
        }
    }

    if params.iter().any(|x| !x.is_finite()) {
        return None;
    }
    for j in 0..8 {
        for i in 0..6 {
            for d in 0..5 {
                hidden[j][i][d] = params[j * 30 + i * 5 + d];
            }
        }
    }
    for c in 0..3 {
        for j in 0..8 {
            for d in 0..5 {
                output[1 + c][j][d] = params[HP + c * 40 + j * 5 + d];
            }
        }
    }
    ChebyshevKanMaterial::from_layers(&hidden, &output)
}

fn solve_linear_system_n<const N: usize>(a: &[[f64; N]; N], b: &mut [f64; N]) -> Option<[f64; N]> {
    let mut m = *a;
    for col in 0..N {
        let mut pivot = col;
        let mut max_v = m[col][col].abs();
        for (row, r_val) in m.iter().enumerate().skip(col + 1) {
            if r_val[col].abs() > max_v {
                max_v = r_val[col].abs();
                pivot = row;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        b.swap(col, pivot);
        let inv = 1.0 / m[col][col];
        for val in &mut m[col][col..N] {
            *val *= inv;
        }
        b[col] *= inv;
        let pivot_row = m[col];
        for row in 0..N {
            if row == col {
                continue;
            }
            let f = m[row][col];
            for (val, &p_val) in m[row][col..N].iter_mut().zip(&pivot_row[col..N]) {
                *val -= f * p_val;
            }
            b[row] -= f * b[col];
        }
    }
    Some(*b)
}

/// Serialize an [`FntcV2Material`] into a deterministic `.fntc-v2` binary container.
#[must_use]
pub fn encode_fntc_v2_blob(mat: &FntcV2Material) -> Vec<u8> {
    let kan_words = mat.kan_base.packed_words();
    let cap = 64
        + kan_words.len() * 4
        + mat.tile_params_packed.len() * 4
        + mat.packed_residual_words.len() * 4;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&FNTC_V2_MAGIC);
    out.extend_from_slice(&FNTC_V2_VERSION.to_le_bytes());
    out.extend_from_slice(&u16::from(mat.residual_bits).to_le_bytes());
    out.extend_from_slice(&mat.width.to_le_bytes());
    out.extend_from_slice(&mat.height.to_le_bytes());
    out.extend_from_slice(&mat.height_scale.to_le_bytes());
    for cb in &mat.codebooks {
        for &c in &cb.centroids {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &w in &mat.residual_rgb_weights {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&mat.min_bias.to_le_bytes());
    out.extend_from_slice(&mat.bias_range.to_le_bytes());
    out.extend_from_slice(&mat.min_span.to_le_bytes());
    out.extend_from_slice(&mat.span_range.to_le_bytes());
    out.extend_from_slice(&(mat.tile_count as u32).to_le_bytes());
    out.extend_from_slice(&(mat.tile_params_packed.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mat.packed_residual_words.len() as u32).to_le_bytes());
    for &w in &kan_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &mat.tile_params_packed {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &mat.packed_residual_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Deserialize an [`FntcV2Material`] from bytes produced by [`encode_fntc_v2_blob`].
pub fn decode_fntc_v2_blob(bytes: &[u8]) -> Result<FntcV2Material, CausalCompilerError> {
    if bytes.len() < 92 + 380 * 4 {
        return Err(CausalCompilerError::InvalidFntcV2Blob(
            "buffer too small for .fntc-v2 header + KAN".into(),
        ));
    }
    if bytes[0..4] != FNTC_V2_MAGIC {
        return Err(CausalCompilerError::InvalidFntcV2Blob(
            "invalid FNV2 magic".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FNTC_V2_VERSION {
        return Err(CausalCompilerError::InvalidFntcV2Blob(format!(
            "unsupported version {version}"
        )));
    }
    let residual_bits = u16::from_le_bytes([bytes[6], bytes[7]]);
    if residual_bits != 1 && residual_bits != 2 {
        return Err(CausalCompilerError::InvalidFntcV2Blob(format!(
            "unsupported residual precision {residual_bits}"
        )));
    }
    let residual_bits = residual_bits as u8;
    let mut cur = 8usize;
    let read_u32 = |c: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bytes[*c..*c + 4].try_into().expect("4 bytes"));
        *c += 4;
        v
    };
    let read_f32 = |c: &mut usize| -> f32 { f32::from_bits(read_u32(c)) };

    let width = read_u32(&mut cur);
    let height = read_u32(&mut cur);
    let height_scale = read_f32(&mut cur);
    let mut codebooks = [LloydMax2BitCodebook::default(); 2];
    for cb in &mut codebooks {
        for c in &mut cb.centroids {
            *c = read_f32(&mut cur);
        }
    }
    let residual_rgb_weights = [read_f32(&mut cur), read_f32(&mut cur), read_f32(&mut cur)];
    let min_bias = read_f32(&mut cur);
    let bias_range = read_f32(&mut cur);
    let min_span = read_f32(&mut cur);
    let span_range = read_f32(&mut cur);
    let tile_count = read_u32(&mut cur) as usize;
    let tile_words_len = read_u32(&mut cur) as usize;
    let res_words_len = read_u32(&mut cur) as usize;

    let total_words = 380usize
        .checked_add(tile_words_len)
        .and_then(|w| w.checked_add(res_words_len))
        .ok_or_else(|| CausalCompilerError::InvalidFntcV2Blob("word count overflow".into()))?;
    let payload_bytes = total_words
        .checked_mul(4)
        .ok_or_else(|| CausalCompilerError::InvalidFntcV2Blob("payload length overflow".into()))?;
    let needed = cur
        .checked_add(payload_bytes)
        .ok_or_else(|| CausalCompilerError::InvalidFntcV2Blob("length overflow".into()))?;
    if bytes.len() < needed {
        return Err(CausalCompilerError::InvalidFntcV2Blob(
            "truncated .fntc-v2 payload".into(),
        ));
    }

    let mut kan_words = [0_u32; 380];
    for w in &mut kan_words {
        *w = read_u32(&mut cur);
    }
    let kan_base = ChebyshevKanMaterial::from_packed_words(&kan_words)
        .ok_or_else(|| CausalCompilerError::InvalidFntcV2Blob("invalid KAN fp16 weights".into()))?;

    let mut tile_params_packed = Vec::with_capacity(tile_words_len);
    for _ in 0..tile_words_len {
        tile_params_packed.push(read_u32(&mut cur));
    }
    let mut packed_residual_words = Vec::with_capacity(res_words_len);
    for _ in 0..res_words_len {
        packed_residual_words.push(read_u32(&mut cur));
    }

    Ok(FntcV2Material {
        width,
        height,
        height_scale,
        residual_bits,
        kan_base,
        codebooks,
        residual_rgb_weights,
        min_bias,
        bias_range,
        min_span,
        span_range,
        tile_params_packed,
        tile_count,
        packed_residual_words,
    })
}

// ============================================================================
// 6. TensorTrainBtf6D Rank <= 8 ALS / TT-SVD Distiller (< 120 KiB)
// ============================================================================

/// Configuration for [`TensorTrainBtfDistiller`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TtDistillConfig {
    pub rank: usize,
    pub dim_u: usize,
    pub dim_v: usize,
    pub dim_light: usize,
    pub dim_view: usize,
    pub als_sweeps: usize,
    pub ridge_lambda: f32,
}

impl Default for TtDistillConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            dim_u: 64,
            dim_v: 64,
            dim_light: 64,
            dim_view: 64,
            als_sweeps: 4,
            ridge_lambda: 1e-3,
        }
    }
}

/// Output of [`TensorTrainBtfDistiller::distill`].
#[derive(Clone, Debug, PartialEq)]
pub struct TtDistillResult {
    pub btf: TensorTrainBtf6D,
    pub vram_bytes: usize,
    pub raw_6d_equivalent_bytes: u64,
    pub reconstruction_rmse: f32,
}

/// Rank `<= 8` ALS / TT-SVD distiller producing `< 120 KiB` [`TensorTrainBtf6D`] codecs.
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorTrainBtfDistiller {
    pub config: TtDistillConfig,
}

impl TensorTrainBtfDistiller {
    /// Construct a distiller with explicit [`TtDistillConfig`].
    #[must_use]
    pub const fn new(config: TtDistillConfig) -> Self {
        Self { config }
    }

    /// Distill a 6D BTF closure `oracle(u, v, light_oct, view_oct) -> [f32; 3]`
    /// into a rank `<= 8` FP16 [`TensorTrainBtf6D`] (`< 120 KiB`) via ALS / TT-SVD.
    pub fn distill<F>(&self, oracle: F) -> Result<TtDistillResult, CausalCompilerError>
    where
        F: Fn(f32, f32, [f32; 2], [f32; 2]) -> [f32; 3],
    {
        let r = self.config.rank.clamp(1, TT_BTF_MAX_RANK);
        let du = self.config.dim_u.clamp(4, 256);
        let dv = self.config.dim_v.clamp(4, 256);
        let dl = self.config.dim_light.clamp(4, 256);
        let do_ = self.config.dim_view.clamp(4, 256);

        let l_side = ((dl as f32).sqrt().round() as usize).max(1);
        let v_side = ((do_ as f32).sqrt().round() as usize).max(1);

        // Initialize cores deterministically from spatial & directional projections (TT-SVD warm start).
        let mut core_u = vec![0.0_f32; du * r];
        let mut core_v = vec![0.0_f32; r * dv * r];
        let mut core_l = vec![0.0_f32; r * dl * r];
        let mut core_o = vec![0.0_f32; r * do_ * 3];

        for iu in 0..du {
            let u = (iu as f32 + 0.5) / (du as f32);
            let sample = oracle(u, 0.5, [0.0, 0.0], [0.0, 0.0]);
            for k in 0..r {
                let basis = if k == 0 {
                    1.0
                } else {
                    (u * TAU * (k as f32)).cos() * 0.4 + 0.5
                };
                let c_val = sample[k % 3].max(0.05);
                core_u[iu * r + k] = c_val * basis;
            }
        }
        for iv in 0..dv {
            let v = (iv as f32 + 0.5) / (dv as f32);
            let sample = oracle(0.5, v, [0.0, 0.0], [0.0, 0.0]);
            for r0 in 0..r {
                for r1 in 0..r {
                    let w = if r0 == r1 {
                        0.6 + 0.4 * sample[r0 % 3]
                    } else {
                        0.02
                    };
                    core_v[(r0 * dv + iv) * r + r1] = w;
                }
            }
        }
        for il in 0..dl {
            let lx = ((il % l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
            let ly = ((il / l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
            let sample = oracle(0.5, 0.5, [lx, ly], [0.0, 0.0]);
            for r0 in 0..r {
                for r1 in 0..r {
                    let w = if r0 == r1 {
                        0.5 + 0.5 * sample[r0 % 3]
                    } else {
                        0.02
                    };
                    core_l[(r0 * dl + il) * r + r1] = w;
                }
            }
        }
        for io in 0..do_ {
            let vx = ((io % v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
            let vy = ((io / v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
            let sample = oracle(0.5, 0.5, [0.0, 0.0], [vx, vy]);
            for r0 in 0..r {
                for c in 0..3 {
                    core_o[(r0 * do_ + io) * 3 + c] = sample[c] / (r as f32);
                }
            }
        }

        // Collect a deterministic stratified sample batch across the 6D domain for ALS sweeps.
        let sample_u: Vec<usize> = (0..du).step_by((du / 8).max(1)).collect();
        let sample_v: Vec<usize> = (0..dv).step_by((dv / 8).max(1)).collect();
        let sample_l: Vec<usize> = (0..dl).step_by((dl / 8).max(1)).collect();
        let sample_o: Vec<usize> = (0..do_).step_by((do_ / 8).max(1)).collect();

        let lambda = f64::from(self.config.ridge_lambda.max(1e-5));

        for _sweep in 0..self.config.als_sweeps {
            // Sweep 1: update every slice of `core_o[r0, io, c]` by exact Ridge Least Squares.
            for io in 0..do_ {
                let vx =
                    ((io % v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
                let vy =
                    ((io / v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32)) * 2.0 - 1.0;
                let mut ata = [0.0_f64; TT_BTF_MAX_RANK * TT_BTF_MAX_RANK];
                let mut atb = [[0.0_f64; 3]; TT_BTF_MAX_RANK];

                for &iu in &sample_u {
                    let u = (iu as f32 + 0.5) / (du as f32);
                    for &iv in &sample_v {
                        let v = (iv as f32 + 0.5) / (dv as f32);
                        for &il in &sample_l {
                            let lx = ((il % l_side) as f32
                                / (l_side.saturating_sub(1).max(1) as f32))
                                * 2.0
                                - 1.0;
                            let ly = ((il / l_side) as f32
                                / (l_side.saturating_sub(1).max(1) as f32))
                                * 2.0
                                - 1.0;
                            let s3 =
                                contract_uvl(r, du, dv, dl, &core_u, &core_v, &core_l, iu, iv, il);
                            let y = oracle(u, v, [lx, ly], [vx, vy]);
                            for r0 in 0..r {
                                let a0 = f64::from(s3[r0]);
                                for r1 in 0..r {
                                    ata[r0 * r + r1] += a0 * f64::from(s3[r1]);
                                }
                                for c in 0..3 {
                                    atb[r0][c] += a0 * f64::from(y[c]);
                                }
                            }
                        }
                    }
                }
                for d in 0..r {
                    ata[d * r + d] += lambda;
                }
                for c in 0..3 {
                    let mut rhs_c = [0.0_f64; TT_BTF_MAX_RANK];
                    for r0 in 0..r {
                        rhs_c[r0] = atb[r0][c];
                    }
                    if let Some(sol) = solve_dense_rank(&ata, &mut rhs_c, r) {
                        for r0 in 0..r {
                            core_o[(r0 * do_ + io) * 3 + c] = (sol[r0] as f32).clamp(-8.0, 8.0);
                        }
                    }
                }
            }

            // Sweep 2: update every slice of `core_u[iu, k]` by exact Ridge Least Squares.
            for iu in 0..du {
                let u = (iu as f32 + 0.5) / (du as f32);
                let mut ata = [0.0_f64; TT_BTF_MAX_RANK * TT_BTF_MAX_RANK];
                let mut atb = [0.0_f64; TT_BTF_MAX_RANK];
                for &iv in &sample_v {
                    let v = (iv as f32 + 0.5) / (dv as f32);
                    for &il in &sample_l {
                        let lx = ((il % l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32))
                            * 2.0
                            - 1.0;
                        let ly = ((il / l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32))
                            * 2.0
                            - 1.0;
                        for &io in &sample_o {
                            let vx = ((io % v_side) as f32
                                / (v_side.saturating_sub(1).max(1) as f32))
                                * 2.0
                                - 1.0;
                            let vy = ((io / v_side) as f32
                                / (v_side.saturating_sub(1).max(1) as f32))
                                * 2.0
                                - 1.0;
                            let m_mat =
                                contract_vlo(r, dv, dl, do_, &core_v, &core_l, &core_o, iv, il, io);
                            let y = oracle(u, v, [lx, ly], [vx, vy]);
                            for c in 0..3 {
                                for r0 in 0..r {
                                    let a0 = f64::from(m_mat[r0][c]);
                                    for r1 in 0..r {
                                        ata[r0 * r + r1] += a0 * f64::from(m_mat[r1][c]);
                                    }
                                    atb[r0] += a0 * f64::from(y[c]);
                                }
                            }
                        }
                    }
                }
                for d in 0..r {
                    ata[d * r + d] += lambda;
                }
                if let Some(sol) = solve_dense_rank(&ata, &mut atb, r) {
                    for k in 0..r {
                        core_u[iu * r + k] = (sol[k] as f32).clamp(-8.0, 8.0);
                    }
                }
            }
        }

        let btf =
            TensorTrainBtf6D::from_cores(r, du, dv, dl, do_, &core_u, &core_v, &core_l, &core_o)
                .ok_or_else(|| {
                    CausalCompilerError::InvalidScan("failed to pack TensorTrainBtf6D cores".into())
                })?;
        let vram_bytes = btf.vram_bytes();
        if vram_bytes >= TT_BTF_MAX_BYTES {
            return Err(CausalCompilerError::TensorTrainBudgetExceeded {
                actual_bytes: vram_bytes,
                limit_bytes: TT_BTF_MAX_BYTES,
            });
        }

        // Measure reconstruction RMSE across validation grid.
        let mut sq_err = 0.0_f64;
        let mut cnt = 0usize;
        for &iu in &sample_u {
            let u = (iu as f32 + 0.5) / (du as f32);
            for &iv in &sample_v {
                let v = (iv as f32 + 0.5) / (dv as f32);
                for &il in &sample_l {
                    let lx = ((il % l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32))
                        * 2.0
                        - 1.0;
                    let ly = ((il / l_side) as f32 / (l_side.saturating_sub(1).max(1) as f32))
                        * 2.0
                        - 1.0;
                    for &io in &sample_o {
                        let vx = ((io % v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32))
                            * 2.0
                            - 1.0;
                        let vy = ((io / v_side) as f32 / (v_side.saturating_sub(1).max(1) as f32))
                            * 2.0
                            - 1.0;
                        let gt = oracle(u, v, [lx, ly], [vx, vy]);
                        let pred = btf.evaluate_cpu(u, v, [lx, ly], [vx, vy]);
                        for c in 0..3 {
                            let d = f64::from(gt[c] - pred[c]);
                            sq_err += d * d;
                            cnt += 1;
                        }
                    }
                }
            }
        }
        let reconstruction_rmse = (sq_err / cnt.max(1) as f64).sqrt() as f32;

        Ok(TtDistillResult {
            raw_6d_equivalent_bytes: btf.raw_6d_equivalent_bytes(),
            btf,
            vram_bytes,
            reconstruction_rmse,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn contract_uvl(
    r: usize,
    _du: usize,
    dv: usize,
    dl: usize,
    core_u: &[f32],
    core_v: &[f32],
    core_l: &[f32],
    iu: usize,
    iv: usize,
    il: usize,
) -> [f32; TT_BTF_MAX_RANK] {
    let mut s1 = [0.0_f32; TT_BTF_MAX_RANK];
    s1[..r].copy_from_slice(&core_u[iu * r..iu * r + r]);

    let mut s2 = [0.0_f32; TT_BTF_MAX_RANK];
    for (r1, dst) in s2.iter_mut().enumerate().take(r) {
        let mut acc = 0.0_f32;
        for (r0, &v0) in s1.iter().enumerate().take(r) {
            acc += v0 * core_v[(r0 * dv + iv) * r + r1];
        }
        *dst = acc;
    }

    let mut s3 = [0.0_f32; TT_BTF_MAX_RANK];
    for (r1, dst) in s3.iter_mut().enumerate().take(r) {
        let mut acc = 0.0_f32;
        for (r0, &v0) in s2.iter().enumerate().take(r) {
            acc += v0 * core_l[(r0 * dl + il) * r + r1];
        }
        *dst = acc;
    }
    s3
}

#[allow(clippy::too_many_arguments)]
fn contract_vlo(
    r: usize,
    dv: usize,
    dl: usize,
    do_: usize,
    core_v: &[f32],
    core_l: &[f32],
    core_o: &[f32],
    iv: usize,
    il: usize,
    io: usize,
) -> [[f32; 3]; TT_BTF_MAX_RANK] {
    // M[r0][c] = sum_{r1, r2} G_v[r0, iv, r1] * G_l[r1, il, r2] * G_o[r2, io, c]
    let mut lo = [[0.0_f32; 3]; TT_BTF_MAX_RANK];
    for (r1, dst) in lo.iter_mut().enumerate().take(r) {
        for c in 0..3 {
            let mut acc = 0.0_f32;
            for r2 in 0..r {
                acc += core_l[(r1 * dl + il) * r + r2] * core_o[(r2 * do_ + io) * 3 + c];
            }
            dst[c] = acc;
        }
    }
    let mut out = [[0.0_f32; 3]; TT_BTF_MAX_RANK];
    for (r0, dst) in out.iter_mut().enumerate().take(r) {
        for c in 0..3 {
            let mut acc = 0.0_f32;
            for (r1, lo_r1) in lo.iter().enumerate().take(r) {
                acc += core_v[(r0 * dv + iv) * r + r1] * lo_r1[c];
            }
            dst[c] = acc;
        }
    }
    out
}

fn solve_dense_rank(ata: &[f64], b: &mut [f64], r: usize) -> Option<[f64; TT_BTF_MAX_RANK]> {
    let mut m = [0.0_f64; TT_BTF_MAX_RANK * TT_BTF_MAX_RANK];
    m[..r * r].copy_from_slice(&ata[..r * r]);
    for col in 0..r {
        let mut pivot = col;
        let mut max_v = m[col * r + col].abs();
        for row in (col + 1)..r {
            let v = m[row * r + col].abs();
            if v > max_v {
                max_v = v;
                pivot = row;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        if pivot != col {
            for j in 0..r {
                m.swap(col * r + j, pivot * r + j);
            }
            b.swap(col, pivot);
        }
        let inv = 1.0 / m[col * r + col];
        for j in col..r {
            m[col * r + j] *= inv;
        }
        b[col] *= inv;
        for row in 0..r {
            if row == col {
                continue;
            }
            let f = m[row * r + col];
            for j in col..r {
                m[row * r + j] -= f * m[col * r + j];
            }
            b[row] -= f * b[col];
        }
    }
    let mut sol = [0.0_f64; TT_BTF_MAX_RANK];
    sol[..r].copy_from_slice(&b[..r]);
    Some(sol)
}

// ============================================================================
// 7. Unified Offline Causal Compiler Facade
// ============================================================================

/// High-level MandalaEffect offline causal compiler orchestrating scan->`.fhda`,
/// `VoMP`/`PhysGS` material estimation, `PolyCopGpu` fitting, and `.fntc-v2` baking.
#[derive(Clone, Copy, Debug, Default)]
pub struct CausalOfflineCompiler {
    pub fhda: ScanToFhdaCompiler,
    pub vomp: VompPhysGsEstimator,
    pub poly_cop: PolyCopMaterialFitter,
    pub fntc_v2: FntcV2Baker,
    pub tt_btf: TensorTrainBtfDistiller,
}

/// Combined compilation output for a captured scene scan + surface albedo patch.
#[derive(Clone, Debug)]
pub struct CompiledCausalScene {
    pub fhda_result: FhdaInverseResult,
    pub vomp_estimate: VompMaterialEstimate,
    pub poly_cop_fit: Option<PolyCopFitResult>,
    pub fntc_v2_bake: Option<FntcV2BakeResult>,
}

impl CausalOfflineCompiler {
    /// Compile a captured scan and optional surface texture patch into a complete causal asset set.
    pub fn compile_scan_and_material(
        &self,
        scan: &CapturedScan,
        surface_rgba8: Option<(u32, u32, &[u8])>,
    ) -> Result<CompiledCausalScene, CausalCompilerError> {
        let fhda_result = self.fhda.compile(scan)?;
        let vomp_estimate = self.vomp.estimate(scan)?;
        let (poly_cop_fit, fntc_v2_bake) = if let Some((w, h, rgba8)) = surface_rgba8 {
            let cop = self.poly_cop.fit_rgba8(w, h, rgba8)?;
            let fntc = self.fntc_v2.bake_rgba8(w, h, rgba8)?;
            (Some(cop), Some(fntc))
        } else {
            (None, None)
        };
        Ok(CompiledCausalScene {
            fhda_result,
            vomp_estimate,
            poly_cop_fit,
            fntc_v2_bake,
        })
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::rock_forge::RockForgeConfig;
    use foreplay_core::rock_forge::RockForgeGenerator;

    #[test]
    fn scan_to_fhda_compiler_emits_under_4kib_and_reduces_chamfer_via_wrangle_autodiff() {
        let cfg = RockForgeConfig::preset(RockArchetype::BlockyGranite, 1.4, 2.1, 42);
        let rock = RockForgeGenerator::build(&cfg).expect("rock build");
        let samples: Vec<ScanPointSample> = rock
            .vertices
            .iter()
            .map(|v| {
                let shifted = v.position * Vec3::new(1.35, 0.85, 1.15) + Vec3::new(1.2, -0.4, 0.8);
                ScanPointSample {
                    position: shifted.to_array(),
                    normal: Some(v.normal.to_array()),
                    color_rgb: Some([0.52, 0.50, 0.48]),
                    radius: 0.05,
                    roughness_hint: Some(0.55),
                    wetness_hint: Some(0.08),
                    label_hint: Some("granite".into()),
                }
            })
            .collect();

        let scan = CapturedScan::from_point_cloud("GraniteBoulderScan", samples).unwrap();
        let compiler = ScanToFhdaCompiler::default();
        let result = compiler.compile(&scan).expect("scan-to-fhda must succeed");

        assert!(
            result.fhda_bytes < MAX_FHDA_RECIPE_BYTES,
            "FHDA JSON size {} B must be < {} B",
            result.fhda_bytes,
            MAX_FHDA_RECIPE_BYTES
        );
        assert!(result.optimized_chamfer_mse <= result.initial_chamfer_mse + 1e-4);
        assert!(result.beam_candidates_evaluated >= 8);
        assert!(result.mcts_rollouts_executed >= 4);

        // Round-trip deserialize and cook the editable `.fhda` recipe.
        let reloaded = FhdaAsset::from_json(&result.fhda_json).expect("valid .fhda JSON");
        let mut cache = SopCache::new();
        let (geo, _) = reloaded.cook(&[], &BTreeMap::new(), &mut cache).unwrap();
        assert!(geo.point_count > 10);
    }

    #[test]
    fn height_and_depth_scans_compile_and_flora_dna_recovers() {
        // Heightfield scan
        let mut heights = Vec::with_capacity(16 * 16);
        for z in 0..16 {
            for x in 0..16 {
                heights.push(0.4 * ((x as f32 * 0.4).sin() + (z as f32 * 0.3).cos()));
            }
        }
        let h_scan = CapturedScan::from_height_samples(
            "RidgePatch",
            &HeightScanInput {
                width: 16,
                height: 16,
                bounds_min: [-4.0, -4.0],
                cell_size_m: 0.5,
                heights,
                rgb_opt: None,
            },
        )
        .unwrap();
        let h_res = ScanToFhdaCompiler::default().compile(&h_scan).unwrap();
        assert!(h_res.fhda_bytes < MAX_FHDA_RECIPE_BYTES);

        // Depth scan of a pine tree silhouette -> Flora DNA recovery
        let mut tree_samples = Vec::new();
        for i in 0..60 {
            let y = (i as f32 / 59.0) * 5.0;
            if y < 1.8 {
                let a = i as f32 * 0.7;
                tree_samples.push(ScanPointSample {
                    position: [0.18 * a.cos(), y, 0.18 * a.sin()],
                    normal: Some([a.cos(), 0.0, a.sin()]),
                    color_rgb: Some([0.38, 0.25, 0.15]),
                    radius: 0.06,
                    roughness_hint: None,
                    wetness_hint: None,
                    label_hint: None,
                });
            } else {
                let a = i as f32 * 1.1;
                let r = 1.6 * (1.0 - (y - 1.8) / 3.6).max(0.2);
                tree_samples.push(ScanPointSample {
                    position: [r * a.cos(), y, r * a.sin()],
                    normal: Some([a.cos(), 0.2, a.sin()]),
                    color_rgb: Some([0.16, 0.48, 0.14]),
                    radius: 0.08,
                    roughness_hint: None,
                    wetness_hint: None,
                    label_hint: None,
                });
            }
        }
        let tree_scan = CapturedScan::from_point_cloud("PineTreeScan", tree_samples).unwrap();
        let (genome, env) = invert_point_cloud_to_dna(
            &tree_scan
                .samples
                .iter()
                .map(|s| PointCloudSplat {
                    position: Vec3::from_array(s.position),
                    normal: s.normal.map(Vec3::from_array),
                    color: None,
                    radius: s.radius,
                })
                .collect::<Vec<_>>(),
            7,
        );
        assert!(genome.height > 4.0 && env.crown_radius > 0.8);

        // Depth scan backprojection
        let depth_scan = CapturedScan::from_depth_scan(
            "DepthWall",
            &DepthScanInput {
                width: 8,
                height: 8,
                fov_y_rad: 1.0,
                origin: [0.0, 1.0, 4.0],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                depths_m: vec![3.0; 64],
                rgb_opt: None,
            },
        )
        .unwrap();
        assert_eq!(depth_scan.samples.len(), 64);
    }

    #[test]
    fn vomp_physgs_reports_explicit_aleatoric_and_epistemic_uncertainty() {
        let mut samples = Vec::new();
        // Cluster 1: dense, clean granite observations -> low uncertainty.
        for i in 0..40 {
            let f = i as f32 * 0.02;
            samples.push(ScanPointSample {
                position: [0.1 + f, 0.0, 0.1 + f],
                normal: Some([0.0, 1.0, 0.0]),
                color_rgb: Some([0.52, 0.50, 0.50]),
                radius: 0.05,
                roughness_hint: Some(0.55),
                wetness_hint: Some(0.08),
                label_hint: Some("granite".into()),
            });
        }
        // Cluster 2: sparse, noisy, out-of-distribution neon-magenta unknown material -> high uncertainty & flagged ambiguous.
        for i in 0..2 {
            samples.push(ScanPointSample {
                position: [12.0 + i as f32 * 0.1, 0.0, 12.0],
                normal: Some([if i == 0 { 1.0 } else { -1.0 }, 0.0, 0.0]),
                color_rgb: Some([if i == 0 { 0.99 } else { 0.05 }, 0.01, 0.95]),
                radius: 0.05,
                roughness_hint: None,
                wetness_hint: None,
                label_hint: None,
            });
        }

        let scan = CapturedScan::from_point_cloud("MixedMaterials", samples).unwrap();
        let est = VompPhysGsEstimator::default().estimate(&scan).unwrap();
        assert_eq!(est.clusters.len(), 2);

        let clean = est
            .clusters
            .iter()
            .find(|c| c.sample_count == 40)
            .expect("dense cluster");
        let noisy = est
            .clusters
            .iter()
            .find(|c| c.sample_count == 2)
            .expect("sparse cluster");

        assert_eq!(clean.dominant_card_id, ResponseCardId::Granite.as_u16());
        let w_sum: f32 = clean.response_card_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-4);
        assert!(noisy.aleatoric_uncertainty > clean.aleatoric_uncertainty);
        assert!(noisy.epistemic_uncertainty > clean.epistemic_uncertainty);
        assert!(noisy.is_ambiguous);
        assert!(!est.ambiguous_cluster_indices.is_empty());
        assert_eq!(est.cluster_bindings.len(), 2);
        assert_eq!(est.semantic_codes.len(), 2);
        assert!(est.world_field.populated_cell_count() >= 2);
    }

    #[test]
    fn polycop_gpu_fitter_and_fntc_v2_baker_pass_ssim_gate_and_roundtrip() {
        let w = 512u32;
        let h = 512u32;
        let mut rgba8 = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let row = y / 32;
                let mortar_y = (y % 32) < 3;
                let x_off = if row % 2 == 1 { 32 } else { 0 };
                let mortar_x = ((x + x_off) % 64) < 3;
                let hash =
                    ((x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) & 255) as f32 / 255.0;
                let (r, g, b) = if mortar_x || mortar_y {
                    let v = 0.24 + 0.05 * hash;
                    (v, v * 0.98, v * 0.95)
                } else {
                    (0.58 + 0.08 * hash, 0.34 + 0.06 * hash, 0.25 + 0.04 * hash)
                };
                let idx = ((y * w + x) * 4) as usize;
                rgba8[idx] = (r * 255.0).round() as u8;
                rgba8[idx + 1] = (g * 255.0).round() as u8;
                rgba8[idx + 2] = (b * 255.0).round() as u8;
                rgba8[idx + 3] = 255;
            }
        }

        let cop_fit = PolyCopMaterialFitter::default()
            .fit_rgba8(w, h, &rgba8)
            .expect("PolyCopGpu fit");
        assert!(cop_fit.fitted_rmse <= cop_fit.initial_rmse + 1e-5);
        assert_eq!(cop_fit.rendered_rgba_f32.len(), 32 * 32);

        let bake = FntcV2Baker::default()
            .bake_rgba8(w, h, &rgba8)
            .expect(".fntc-v2 SSIM gate must pass");
        assert!(
            bake.ssim >= FNTC_V2_SSIM_GATE,
            "SSIM {} < {}",
            bake.ssim,
            FNTC_V2_SSIM_GATE
        );
        assert!(bake.compression_ratio_vs_bc7 >= 10.0);

        let decoded_mat = decode_fntc_v2_blob(&bake.encoded_blob).expect("decode .fntc-v2 blob");
        assert_eq!(decoded_mat.decode_rgba8(), bake.material.decode_rgba8());
    }

    /// Regression for the R1 review finding: the unresolved 128x128 wave case
    /// must meet BOTH the SSIM gate and the 15x vs-BC7 ratio on its own, measured
    /// from the decoded output, without relying on a larger resolution.
    #[test]
    fn fntc_v2_128_wave_fixture_meets_ssim_and_15x_ratio() {
        let w = 128_u32;
        let h = 128_u32;
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let wave = (u * std::f32::consts::TAU * 2.0).sin()
                    * (v * std::f32::consts::TAU * 2.0).cos();
                let r = ((0.55 + 0.25 * wave) * 255.0).clamp(0.0, 255.0) as u8;
                let g = ((0.45 + 0.20 * (u - 0.5)) * 255.0).clamp(0.0, 255.0) as u8;
                let b = ((0.35 + 0.20 * (v - 0.5)) * 255.0).clamp(0.0, 255.0) as u8;
                rgba8.extend_from_slice(&[r, g, b, 255]);
            }
        }

        let baked = FntcV2Baker::default()
            .bake_rgba8(w, h, &rgba8)
            .expect("128x128 wave bake must satisfy the SSIM gate");
        println!(
            "FntcV2 128x128 wave: ssim={:.5}, ratio={:.4}x, vram={} B, bc7={} B, residual_bits={}",
            baked.ssim,
            baked.compression_ratio_vs_bc7,
            baked.vram_bytes,
            baked.material.equivalent_bc7_pbr13_bytes(),
            baked.material.residual_bits
        );
        assert!(
            baked.ssim >= FNTC_V2_SSIM_GATE,
            "128x128 SSIM {} < {}",
            baked.ssim,
            FNTC_V2_SSIM_GATE
        );
        assert!(
            baked.compression_ratio_vs_bc7 >= 15.0,
            "128x128 ratio {:.3}x < 15x (vram {} B)",
            baked.compression_ratio_vs_bc7,
            baked.vram_bytes
        );
        assert!(
            baked.vram_bytes <= 4369,
            "128x128 vram {} B exceeds the 4369 B (15x) budget",
            baked.vram_bytes
        );
        // SSIM is recomputed here from the decoded RGBA8 of the selected material,
        // and the blob must round-trip byte-identically through decode.
        let recomputed = compute_ssim_rgba8(&rgba8, &baked.material.decode_rgba8(), w, h);
        assert!((recomputed - baked.ssim).abs() < 1e-12);
        let decoded_mat = decode_fntc_v2_blob(&baked.encoded_blob).expect("decode .fntc-v2 blob");
        assert_eq!(decoded_mat.residual_bits, baked.material.residual_bits);
        assert_eq!(decoded_mat.decode_rgba8(), baked.material.decode_rgba8());
    }

    #[test]
    fn tensor_train_btf_6d_als_distiller_under_120kib_and_accurate() {
        let distiller = TensorTrainBtfDistiller::new(TtDistillConfig {
            rank: 8,
            dim_u: 64,
            dim_v: 64,
            dim_light: 64,
            dim_view: 64,
            als_sweeps: 3,
            ridge_lambda: 1e-3,
        });
        let res = distiller
            .distill(|u, v, l, o| {
                let weave = 0.5 + 0.25 * (u * TAU * 4.0).sin() * (v * TAU * 4.0).cos();
                let nl = (1.0 - 0.35 * (l[0] * l[0] + l[1] * l[1])).clamp(0.1, 1.0);
                let sheen = 0.3 + 0.4 * (o[0] * o[0] + o[1] * o[1]).min(1.0);
                [
                    weave * nl * (0.65 + 0.3 * sheen),
                    0.35 * nl * weave,
                    0.25 * nl,
                ]
            })
            .expect("TT-BTF6D distill");

        assert!(res.btf.rank <= TT_BTF_MAX_RANK);
        assert!(
            res.vram_bytes < TT_BTF_MAX_BYTES,
            "TT-BTF6D {} B must be < {} B",
            res.vram_bytes,
            TT_BTF_MAX_BYTES
        );
        assert!(
            res.reconstruction_rmse < 0.20,
            "rmse={}",
            res.reconstruction_rmse
        );
    }

    #[test]
    fn decode_fntc_v2_blob_rejects_word_count_overflow() {
        // Build a minimal 92 + 380*4 byte buffer with hostile tile_words_len / res_words_len
        // values that would wrap `(380 + tile_words_len + res_words_len) * 4` on 32-bit/wasm32.
        let mut blob = vec![0_u8; 92 + 380 * 4];
        blob[0..4].copy_from_slice(&FNTC_V2_MAGIC);
        blob[4..6].copy_from_slice(&FNTC_V2_VERSION.to_le_bytes());
        blob[6..8].copy_from_slice(&2_u16.to_le_bytes()); // residual_bits = 2
        // tile_words_len at offset 84, res_words_len at offset 88.
        blob[84..88].copy_from_slice(&0x4000_0000_u32.to_le_bytes());
        blob[88..92].copy_from_slice(&0x4000_0000_u32.to_le_bytes());
        assert!(matches!(
            decode_fntc_v2_blob(&blob),
            Err(CausalCompilerError::InvalidFntcV2Blob(_))
        ));

        blob[84..88].copy_from_slice(&u32::MAX.to_le_bytes());
        blob[88..92].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_fntc_v2_blob(&blob),
            Err(CausalCompilerError::InvalidFntcV2Blob(_))
        ));
    }
}
