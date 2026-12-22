// SPDX-License-Identifier: GPL-3.0-only
//! Unified Foreplay Moonshot Scorecard (`foreplay-verifier::scorecard`).
//!
//! Runs all 5 end-to-end moonshot benchmarks and formats the results into a
//! deterministic Markdown summary table:
//! 1. **1,000 Hz Survival Server** (`SurvivalTickServer` on `HostTarget::SexOsSilkUserspace`,
//!    `0` syscalls, exact 18B `CompactReplayFrameV2` wire frames, `< 1,000 us` avg tick).
//! 2. **1,000 FPS Pipelined Frame Engine** (`FrameBudget1000FpsEngine` on
//!    `HostTarget::SexOsSilkUserspace`, `0` syscalls, `0` PSO hitches, `> 1,000 FPS`).
//! 3. **1-Draw-Call Visibility-Buffer + Inline `.fntc`** (`OneDrawVisBufPipeline`,
//!    `draw_calls_issued == 1`, `overdraw == 0.0`, `vram_compression > 4.0`, `0` syscalls).
//! 4. **Universal Dual-Target `.fpck-v2` / `.sexpkg-zero` Package**
//!    (`UniversalPackager::package_scene` `DualUniversal`, `geometry_duplication_bytes == 0`,
//!    dual SexOS + Desktop zero-parse mount).
//! 5. **Localized Spatial-Bubble Rollback** (`SpatialBubbleRollbackManager`, 8-tick bit-exact
//!    convergence, 64 untouched background bubbles).
//!
//! Separately from those five runtime benchmarks, [`ContinuumScorecard`] loads the persisted,
//! SHA-256-pinned Tessera / Continuum / MatSynth trim evidence rows in
//! `docs/design/continuum-scorecard-v1/scorecard.json` and fails closed when a receipt
//! is missing, tampered with or malformed (closure board Wave I P-08).
//!
//! Zero `unsafe` code.

use std::collections::BTreeMap;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_export::{
    DEFAULT_BOBBIN_AOT_WGSL, ReleaseOptimizationProfile, UniversalPackageProfile, UniversalPackager,
};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_net::COMPACT_FRAME_V2_BYTES;
use foreplay_platform::{HostSatinDoorbell, HostTarget};
use foreplay_player::{
    BootMountStrategy, UniversalImageLoader, ZeroParseSlabKind, foreplay_render::BOBBIN_SM86_MAGIC,
};
use foreplay_render::ntc::{
    CH_AO, CH_DIFFUSE_B, CH_DIFFUSE_G, CH_DIFFUSE_R, CH_METALNESS, CH_NORMAL_X, CH_NORMAL_Y,
    CH_NORMAL_Z, CH_ROUGHNESS, FntcHeader, FntcMlpWeights,
};
use foreplay_render::{
    DynamicWearLatents, ForeplaySatinStage, Frustum, InlineFntcMaterialEvaluator, Meshlet,
    MicroFrameMultiplier, OneDrawVisBufPipeline, PerspectiveCamera3D, SatinPlatformBridge,
    ShaderSpecializationKey, build_meshlets,
};

use crate::zero_alloc_gate::HotPathBudgetGate;

mod tmem_visual;
pub use tmem_visual::{
    TmemVisualComparison, TmemVisualError, TmemVisualFidelity, TmemVisualReport, TmemVisualSample,
    TmemVisualWork,
};

mod continuum_evidence;
pub use continuum_evidence::{
    CONTINUUM_SCORECARD_MANIFEST, CONTINUUM_SCORECARD_SCHEMA, ContinuumScorecard,
    ContinuumScorecardCounts, ContinuumScorecardError, ContinuumScorecardMetric,
    ContinuumScorecardRow, ContinuumScorecardVerdict,
};

/// Single benchmark row in a [`ForeplayScorecard`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScorecardMetric {
    /// Human-readable benchmark name.
    pub name: String,
    /// Measured telemetry summary string.
    pub measured: String,
    /// Target acceptance criteria string.
    pub target: String,
    /// `true` iff every hard invariant for this benchmark passed.
    pub passed: bool,
}

/// Aggregated end-to-end report across all 5 Foreplay moonshot benchmarks.
#[derive(Clone, Debug, PartialEq)]
pub struct ForeplayScorecard {
    /// Ordered list of individual benchmark metric results.
    pub metrics: Vec<ScorecardMetric>,
    /// `true` iff every metric in [`Self::metrics`] passed.
    pub all_passed: bool,
    /// Total wall-clock elapsed time to execute all benchmarks, in milliseconds.
    pub total_elapsed_ms: f64,
}

impl ForeplayScorecard {
    /// Runs all 5 end-to-end moonshot benchmarks and aggregates their results.
    #[must_use]
    pub fn run_all() -> Self {
        let start = Instant::now();
        let gate = HotPathBudgetGate::new();

        let metrics = vec![
            Self::bench_survival_1000hz(&gate),
            Self::bench_1000fps_pipeline(&gate),
            Self::bench_one_draw_visbuf_fntc(),
            Self::bench_universal_dual_package(),
            Self::bench_spatial_bubble_rollback(&gate),
        ];

        let all_passed = !metrics.is_empty() && metrics.iter().all(|m| m.passed);
        let total_elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;

        Self {
            metrics,
            all_passed,
            total_elapsed_ms,
        }
    }

    /// Formats the scorecard as a GitHub-Flavored Markdown table.
    #[must_use]
    pub fn to_markdown_table(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("| Metric | Measured | Target | Status |\n");
        out.push_str("| :--- | :--- | :--- | :---: |\n");

        for m in &self.metrics {
            let status = if m.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "| {} | {} | {} | {} |\n",
                m.name, m.measured, m.target, status
            ));
        }

        let overall = if self.all_passed {
            "ALL PASS"
        } else {
            "FAILED"
        };
        out.push_str(&format!(
            "\n**Overall:** {overall} ({}/{} passed, {:.2} ms total)\n",
            self.metrics.iter().filter(|m| m.passed).count(),
            self.metrics.len(),
            self.total_elapsed_ms
        ));
        out
    }

    /// Benchmark 1: 1,000 Hz Survival Server (`SurvivalTickServer` on `SexOsSilkUserspace`).
    fn bench_survival_1000hz(gate: &HotPathBudgetGate) -> ScorecardMetric {
        let report = gate.verify_survival_1000hz_gate(1000, 100, 10);
        let passed = report.passed
            && report.syscalls_invoked == 0
            && report.bytes_per_frame == COMPACT_FRAME_V2_BYTES;

        ScorecardMetric {
            name: "1,000 Hz Survival Server (SexOS)".to_string(),
            measured: format!(
                "{:.1} us/tick, {} B/frame, {} syscalls",
                report.avg_step_us, report.bytes_per_frame, report.syscalls_invoked
            ),
            target: format!(
                "< {:.0} us/tick, {} B/frame, 0 syscalls",
                gate.max_tick_budget_us, COMPACT_FRAME_V2_BYTES
            ),
            passed,
        }
    }

    /// Benchmark 2: 1,000 FPS Pipelined Frame Engine (`FrameBudget1000FpsEngine` on `SexOsSilkUserspace`).
    fn bench_1000fps_pipeline(gate: &HotPathBudgetGate) -> ScorecardMetric {
        let report = gate.verify_1000fps_pipeline_gate(4096, 250);
        let passed = report.passed
            && report.syscalls_invoked == 0
            && report.pso_hitches == 0
            && report.projected_fps > gate.min_projected_fps;

        ScorecardMetric {
            name: "1,000 FPS Pipelined Frame Engine (SexOS)".to_string(),
            measured: format!(
                "{:.1} FPS ({:.2} us/frame), {} syscalls, {} PSO hitches",
                report.projected_fps,
                report.avg_step_us,
                report.syscalls_invoked,
                report.pso_hitches
            ),
            target: format!(
                "> {:.0} FPS, 0 syscalls, 0 PSO hitches",
                gate.min_projected_fps
            ),
            passed,
        }
    }

    /// Benchmark 3: 1-Draw-Call Visibility-Buffer + Inline `.fntc` (`OneDrawVisBufPipeline`).
    fn bench_one_draw_visbuf_fntc() -> ScorecardMetric {
        let meshlets = build_overlapping_visbuf_meshlets();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 2.0), 60.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.0, -5.0), Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let frustum = Frustum::from_view_projection(&view_proj);

        let transport = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 64);
        let bridge = SatinPlatformBridge::with_capacity(64, 0xCAFE, transport);
        let evaluator = build_benchmark_fntc_evaluator();

        let mut pipeline =
            OneDrawVisBufPipeline::new(64, 64, evaluator, MicroFrameMultiplier::X4, 250.0, bridge);

        let wear = DynamicWearLatents::new(0.35, 0.15, 0.25, 0.0);
        match pipeline.execute_one_draw_frame(
            &meshlets,
            &frustum,
            view_proj,
            cam.position,
            wear,
            0x0040_0000,
        ) {
            Ok(stats) => {
                let passed = stats.draw_calls_issued == 1
                    && stats.overdraw_shading_waste == 0.0
                    && stats.vram_compression_ratio > 4.0
                    && stats.syscalls_invoked == 0
                    && stats.pixels_shaded > 0
                    && stats.effective_fps >= 1_000.0;

                ScorecardMetric {
                    name: "1-Draw Visibility-Buffer + Inline .fntc".to_string(),
                    measured: format!(
                        "{} draw call, {:.1}% overdraw, {:.1}x VRAM compression, {:.0} eff. FPS, {} syscalls",
                        stats.draw_calls_issued,
                        stats.overdraw_shading_waste * 100.0,
                        stats.vram_compression_ratio,
                        stats.effective_fps,
                        stats.syscalls_invoked
                    ),
                    target: "1 draw call, 0.0% overdraw, > 4.0x VRAM compression, 0 syscalls"
                        .to_string(),
                    passed,
                }
            }
            Err(err) => ScorecardMetric {
                name: "1-Draw Visibility-Buffer + Inline .fntc".to_string(),
                measured: format!("pipeline error: {err}"),
                target: "1 draw call, 0.0% overdraw, > 4.0x VRAM compression, 0 syscalls"
                    .to_string(),
                passed: false,
            },
        }
    }

    /// Benchmark 4: Universal Dual-Target `.fpck-v2` / `.sexpkg-zero` Package.
    fn bench_universal_dual_package() -> ScorecardMetric {
        let scene = build_benchmark_ir_scene(32);
        let (cube_pos, cube_idx) = unit_cube_mesh();
        let meshes = vec![
            (1, cube_pos.clone(), cube_idx.clone()),
            (2, cube_pos, cube_idx),
        ];
        let shader_keys = vec![
            ShaderSpecializationKey {
                stage: ForeplaySatinStage::MeshletCull,
                active_light_count: 16,
                material_class_mask: 0x0000_00ff,
                cull_mode_bits: 1,
                enable_restir: false,
                enable_fntc_inline: false,
            },
            ShaderSpecializationKey {
                stage: ForeplaySatinStage::RestirDi,
                active_light_count: 64,
                material_class_mask: 0x0000_ffff,
                cull_mode_bits: 2,
                enable_restir: true,
                enable_fntc_inline: true,
            },
        ];

        let (image, receipt) = UniversalPackager::package_scene(
            &scene,
            &meshes,
            &shader_keys,
            DEFAULT_BOBBIN_AOT_WGSL,
            UniversalPackageProfile::DualUniversal,
            ReleaseOptimizationProfile::max_1000fps(),
        );

        let sexos_mount =
            UniversalImageLoader::mount_for_host(&image, HostTarget::SexOsSilkUserspace);
        let desktop_mount =
            UniversalImageLoader::mount_for_host(&image, HostTarget::MacOsAppleSilicon);

        match (sexos_mount, desktop_mount) {
            (Ok((sexos_view, sexos_boot)), Ok((desktop_view, desktop_boot))) => {
                let sexos_kernel_ok = UniversalImageLoader::shader_slab_bytes(
                    &sexos_view,
                    HostTarget::SexOsSilkUserspace,
                    0,
                )
                .is_some_and(|b| b.len() >= 4 && b[0..4] == BOBBIN_SM86_MAGIC);

                let desktop_wgsl_ok = UniversalImageLoader::shader_slab_bytes(
                    &desktop_view,
                    HostTarget::MacOsAppleSilicon,
                    0,
                )
                .and_then(|b| std::str::from_utf8(b).ok())
                .is_some_and(|wgsl| {
                    wgsl.contains("16u") && !wgsl.contains("{{ACTIVE_LIGHT_COUNT}}")
                });

                let shared_offsets_match = sexos_view
                    .find_slab(ZeroParseSlabKind::MeshletPage, 1)
                    .map(|s| s.byte_offset)
                    == desktop_view
                        .find_slab(ZeroParseSlabKind::MeshletPage, 1)
                        .map(|s| s.byte_offset)
                    && sexos_view
                        .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 1)
                        .map(|s| s.byte_offset)
                        == desktop_view
                            .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 1)
                            .map(|s| s.byte_offset);

                let sexos_zero_syscall = matches!(
                    sexos_boot.strategy,
                    BootMountStrategy::SexOsGlobalVasPku {
                        gpudirect_64k_verified: true,
                        syscalls_invoked: 0,
                        ..
                    }
                );

                let passed = receipt.profile == UniversalPackageProfile::DualUniversal
                    && receipt.geometry_duplication_bytes == 0
                    && receipt.aot_sm86_shader_slabs == 2
                    && receipt.portable_wgsl_shader_slabs == 2
                    && sexos_boot.used_aot_sm86
                    && !desktop_boot.used_aot_sm86
                    && sexos_boot.vram_pages_64k_aligned
                    && desktop_boot.vram_pages_64k_aligned
                    && sexos_boot.entity_count == 32
                    && desktop_boot.entity_count == 32
                    && sexos_zero_syscall
                    && sexos_kernel_ok
                    && desktop_wgsl_ok
                    && shared_offsets_match;

                ScorecardMetric {
                    name: "Universal Dual-Target .fpck-v2 / .sexpkg-zero".to_string(),
                    measured: format!(
                        "{} B geo dup, {} AOT sm_86 + {} WGSL slabs, SexOS+Desktop dual-mounted ({} B)",
                        receipt.geometry_duplication_bytes,
                        receipt.aot_sm86_shader_slabs,
                        receipt.portable_wgsl_shader_slabs,
                        image.len()
                    ),
                    target: "0 B geometry duplication, dual SexOS + Desktop zero-parse mount"
                        .to_string(),
                    passed,
                }
            }
            (Err(err), _) | (_, Err(err)) => ScorecardMetric {
                name: "Universal Dual-Target .fpck-v2 / .sexpkg-zero".to_string(),
                measured: format!("mount error: {err}"),
                target: "0 B geometry duplication, dual SexOS + Desktop zero-parse mount"
                    .to_string(),
                passed: false,
            },
        }
    }

    /// Benchmark 5: Localized Spatial-Bubble Rollback (`SpatialBubbleRollbackManager`).
    fn bench_spatial_bubble_rollback(gate: &HotPathBudgetGate) -> ScorecardMetric {
        let report = gate.verify_spatial_bubble_rollback_gate(16, 64, 8);
        let passed = report.passed
            && report.state_hash_converged
            && report.ticks_resimulated == 8
            && report.untouched_bubbles == 64;

        ScorecardMetric {
            name: "Localized Spatial-Bubble Rollback".to_string(),
            measured: format!(
                "{} ticks resimulated in {:.0} us, bit-exact={}, {} untouched bubbles",
                report.ticks_resimulated,
                report.avg_step_us,
                report.state_hash_converged,
                report.untouched_bubbles
            ),
            target: "8-tick bit-exact convergence, 64 untouched bubbles".to_string(),
            passed,
        }
    }
}

fn build_benchmark_fntc_evaluator() -> InlineFntcMaterialEvaluator {
    let mut header = FntcHeader::new_pbr13(4096, 4096, 13);
    header.uv_offsets = [
        [0.002, -0.001],
        [-0.003, 0.004],
        [0.001, 0.002],
        [-0.002, -0.003],
    ];
    header.latent_payload_len = 1_572_864;

    let mut weights = FntcMlpWeights::zeros();
    weights.b2[CH_AO] = 0.95;
    weights.b2[CH_DIFFUSE_R] = 0.65;
    weights.b2[CH_DIFFUSE_G] = 0.58;
    weights.b2[CH_DIFFUSE_B] = 0.52;
    weights.b2[CH_METALNESS] = 0.45;
    weights.b2[CH_NORMAL_X] = 0.15;
    weights.b2[CH_NORMAL_Y] = 0.10;
    weights.b2[CH_NORMAL_Z] = 0.98;
    weights.b2[CH_ROUGHNESS] = 0.35;
    weights.w0[0] = 0.5;
    weights.w1[0] = 0.5;
    weights.w2[CH_DIFFUSE_R * 64] = 0.15;

    InlineFntcMaterialEvaluator::new(header, weights)
        .expect("benchmark 12.5 KiB FNTC evaluator must be valid")
}

fn build_overlapping_visbuf_meshlets() -> Vec<Meshlet> {
    let mut all_meshlets = Vec::new();
    for &(z_depth, x_offset) in &[(-4.0_f32, 0.0_f32), (-6.0_f32, 0.25_f32)] {
        let grid_size = 12usize;
        let mut positions = Vec::with_capacity(grid_size * grid_size);
        let mut indices = Vec::with_capacity((grid_size - 1) * (grid_size - 1) * 6);

        for y in 0..grid_size {
            for x in 0..grid_size {
                let px = (x as f32 - (grid_size as f32) * 0.5) * 0.35 + x_offset;
                let py = (y as f32 - (grid_size as f32) * 0.5) * 0.35;
                positions.push([px, py, z_depth]);
            }
        }

        for y in 0..(grid_size - 1) {
            for x in 0..(grid_size - 1) {
                let tl = (y * grid_size + x) as u32;
                let tr = tl + 1;
                let bl = ((y + 1) * grid_size + x) as u32;
                let br = bl + 1;
                indices.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
            }
        }

        all_meshlets.extend(build_meshlets(&positions, &indices));
    }
    all_meshlets
}

fn build_benchmark_ir_scene(entity_count: usize) -> IrScene {
    let mut scene = IrScene::new("ScorecardDualTargetWorld");
    for i in 0..entity_count {
        let id = NodeId::new(i as u32, 1).expect("non-zero generation");
        let mut props = BTreeMap::new();
        props.insert(
            "position".to_string(),
            IrValue::Vec3([i as f32 * 2.0, (i % 5) as f32, -(i as f32)]),
        );
        props.insert(
            "mesh_slab_id".to_string(),
            IrValue::I64(if i % 2 == 0 { 1 } else { 2 }),
        );
        props.insert("material_slab_id".to_string(), IrValue::I64((i % 4) as i64));
        scene.nodes.insert(
            id,
            IrNode {
                id,
                name: format!("ScorecardActor_{i}"),
                class_name: "MeshInstance3D".to_string(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: Vec::new(),
            },
        );
    }
    scene
}

fn unit_cube_mesh() -> (Vec<[f32; 3]>, Vec<u32>) {
    let positions = vec![
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let indices = vec![
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 7, 3, 0, 4, 7, 1, 2, 6, 1, 6, 5, 3, 7, 6, 3, 6, 2,
        0, 1, 5, 0, 5, 4,
    ];
    (positions, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreplay_scorecard_run_all_passes_and_renders_markdown_table() {
        let scorecard = ForeplayScorecard::run_all();
        let md = scorecard.to_markdown_table();

        assert_eq!(scorecard.metrics.len(), 5, "expected 5 moonshot benchmarks");
        for m in &scorecard.metrics {
            assert!(
                m.passed,
                "scorecard metric '{}' failed: measured='{}', target='{}'",
                m.name, m.measured, m.target
            );
        }
        assert!(
            scorecard.all_passed,
            "ForeplayScorecard::run_all() must pass 100%:\n{md}"
        );
        assert!(scorecard.total_elapsed_ms >= 0.0);
        assert!(!md.is_empty());
        assert!(md.contains("| Metric | Measured | Target | Status |"));
        assert!(md.contains("ALL PASS"));
        assert!(md.contains("1,000 Hz Survival Server"));
        assert!(md.contains("1,000 FPS Pipelined Frame Engine"));
        assert!(md.contains("1-Draw Visibility-Buffer"));
        assert!(md.contains("Universal Dual-Target"));
        assert!(md.contains("Localized Spatial-Bubble Rollback"));
    }
}
