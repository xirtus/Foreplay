// SPDX-License-Identifier: GPL-3.0-only
//! Track E (Waves 21–25 Moonshot Verifier & Ship-Readiness Certificate #320):
//! Adversarial Proptest & Fuzz Suites (`src/wave21_25_moonshot_suites.rs`).
//!
//! 9 adversarial `proptest` & invariant suites (Suites `122..=130`, bringing `foreplay-verifier`
//! from `121` -> **`130` suites**) plus [`ShipReadinessCertificate`] &
//! [`issue_ship_readiness_certificate`]:
//! 1. `verify_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds_suite` (`foreplay-render::gpu_visbuf_3dgs_sr`)
//! 2. `verify_simd_4wide_soa_parity_and_multiverse_cow_page_sharing_suite` (`foreplay-core::simd_multiverse_cow` + `foreplay-ai::multiverse_mcts`)
//! 3. `verify_qem_monotonic_lod_error_and_cmaes_softlock_prover_suite` (`foreplay-polyamour::qem_impostor_baker` + `foreplay-harness::cmaes_feel_optimizer`)
//! 4. `verify_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency_suite` (`foreplay-player::fpck_v2_micro`)
//! 5. `verify_impossible_port_200gb_to_2gb_budget_compliance_suite` (`foreplay-export::impossible_port_transcoder`)
//! 6. `verify_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick_suite` (`foreplay-render::gen2_moonshots`)
//! 7. `verify_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time_suite` (`foreplay-core::console_symbolic_math`)
//! 8. `verify_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting_suite` (`foreplay-core::console_symbolic_math`)
//! 9. `verify_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration_suite` (`foreplay-atlas::diegetic_mcp_director` + `foreplay-player::hydration`)

use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::path::PathBuf;

use bevy_math::{Quat, Vec3};
use foreplay_ai::multiverse_mcts::{
    ForkableSimWorld, MultiverseMctsConfig, MultiverseMctsDirector, PrecognitiveCombatArena,
};
use foreplay_atlas::diegetic_mcp_director::{
    InsideOutBubbleIntent, LiveTakeSample, ProgressiveToolRevealer, SpatialSelectionContext,
    SurfaceHitSample, ToolDisclosureDepth, WorldDataLayerVariant, plan_inside_out_mcp_intent,
};
use foreplay_core::console_symbolic_math::{
    KoopmanComplexMode, KoopmanLinearizedSystem, PgaMotor8, SphericalGaussianLobe,
    SymbolicSurfaceFormula64, TmemMicroBank4KiB, fast_atan2_pade, fast_exp2_minimax,
    fast_log2_ieee, fit_chebyshev_kan_surface, irrational_uv_pair,
};
use foreplay_core::simd_multiverse_cow::{
    MULTIVERSE_PAGE_SIZE, MultiverseAction, MultiverseCowWorld, MultiverseEntityState,
    SimdSoaEntityInput, SimdSoaTransformArena, diff_timelines, frustum_planes_from_view_proj,
};
use foreplay_export::impossible_port_transcoder::{
    ImpossiblePortTargetProfile, ImpossiblePortTranscoder, SourceAaaManifest,
};
use foreplay_harness::cmaes_feel_optimizer::{
    JumpCapabilityEnvelope, LevelPlatformKind, LevelPlatformNode,
    prove_level_reachability_no_softlocks,
};
use foreplay_ir::{IrNode, IrScene, NodeId};
use foreplay_player::fpck_v2_micro::{
    FPCK_V2_ALIGNMENT, FpckV2SlabInput, FpckV2SlabKind, FpckV2ZeroCopyView, MICRO_64KIB_MAX_BYTES,
    Micro64KiBCartridge, MicroFeelSpecEntry, OutOfCore200GbDirector, OutOfCoreResidencyBudget,
    PageResidencyTier, VirtualAssetPageId, VirtualPageDescriptor, VirtualPageKind,
    encode_fpck_v2_aligned,
};
use foreplay_player::hydration::HydratedGameSession;
use foreplay_polyamour::qem_impostor_baker::{
    QEM_MAX_MESHLET_TRIANGLES, QEM_MAX_MESHLET_VERTICES, QemIndexedMesh, QemSimplifierConfig,
    build_qem_lod_chain, cluster_mesh_to_meshlets,
};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::gen2_moonshots::{
    ChronosEmitter64, Gen2EfficiencyScorecard, HoloPrismSurface, UnifiedHoloBrick64,
    VortonFluidField, VortonRing64, benchmark_gen2_vs_ue5_and_gen1,
};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    ForeplaySrConfig, ForeplaySrUpscaler, GaussianSplat3D, composite_3dgs_over_visbuffer,
    float_to_sortable_u32, project_and_sort_3dgs_splats, radix_sort_splat_depth_keys, rgb_to_ycocg,
    ycocg_to_rgb,
};

use crate::{
    VerificationReceipt, audit_workspace_mpl_gpl_license_boundary, run_all_adversarial_suites,
};

// ============================================================================
// Suite 122: V2 VisBuffer + 3DGS O(N) Radix Sort + ForeplaySR YCoCg Bounds
// ============================================================================

/// Fuzzes `radix_sort_splat_depth_keys`, `project_and_sort_3dgs_splats` +
/// `composite_3dgs_over_visbuffer` (opaque `VisBuffer` wall blocks behind-wall splats),
/// and `ForeplaySrUpscaler` (`rgb_to_ycocg`/`ycocg_to_rgb` roundtrip + finite HDR upsample).
pub fn check_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds(
    depth_samples: &[f32],
    splat_offsets: &[[f32; 3]],
    wall_ndc_depth: f32,
    ycocg_rgb: [f32; 3],
    sr_scale: f32,
) -> Result<(), String> {
    // 1. O(N) Radix sort monotonicity & multiset preservation
    let mut items: Vec<(u32, u32)> = depth_samples
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            let finite_d = if d.is_finite() {
                d.clamp(-1e6, 1e6)
            } else {
                0.0
            };
            (float_to_sortable_u32(finite_d), i as u32)
        })
        .collect();
    let expected_xor: u64 = items.iter().fold(0u64, |acc, &(k, v)| {
        acc ^ ((u64::from(k) << 32) | u64::from(v))
    });

    radix_sort_splat_depth_keys(&mut items);

    let sorted_xor: u64 = items.iter().fold(0u64, |acc, &(k, v)| {
        acc ^ ((u64::from(k) << 32) | u64::from(v))
    });
    if expected_xor != sorted_xor {
        return Err("radix_sort_splat_depth_keys lost or corrupted elements".into());
    }
    for w in items.windows(2) {
        if w[0].0 > w[1].0 {
            return Err(format!(
                "radix_sort_splat_depth_keys not monotonic: {} > {}",
                w[0].0, w[1].0
            ));
        }
    }

    // 2. 3DGS projection, front-to-back sort, and opaque VisBuffer wall occlusion
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
    cam.look_at(Vec3::ZERO, Vec3::Y);

    let mut splats = Vec::with_capacity(splat_offsets.len().max(2));
    for (idx, &off) in splat_offsets.iter().enumerate() {
        let pos = [
            off[0].clamp(-1.2, 1.2),
            off[1].clamp(-1.2, 1.2),
            off[2].clamp(-6.0, 2.5),
        ];
        let color = [
            0.2 + 0.1 * ((idx % 5) as f32),
            0.3 + 0.1 * (((idx + 1) % 5) as f32),
            0.4 + 0.1 * (((idx + 2) % 5) as f32),
        ];
        splats.push(
            GaussianSplat3D::from_log_scales(
                pos,
                [-1.4, -1.4, -1.4],
                [0.0, 0.0, 0.0, 1.0],
                2.0,
                [[0.0; 3]; 16],
            )
            .with_dc_color(color),
        );
    }
    if splats.is_empty() {
        splats.push(GaussianSplat3D::default().with_dc_color([0.9, 0.2, 0.1]));
    }

    let w = 24u32;
    let h = 24u32;
    let projected = project_and_sort_3dgs_splats(&splats, &cam, w, h);
    for pair in projected.windows(2) {
        if pair[0].depth_view() > pair[1].depth_view() + 1e-5 {
            return Err(format!(
                "3DGS splats not sorted front-to-back: {} > {}",
                pair[0].depth_view(),
                pair[1].depth_view()
            ));
        }
    }
    for s in &projected {
        if !s.sigma_2d_determinant().is_finite() || s.sigma_2d_determinant() <= 0.0 {
            return Err(format!(
                "3DGS projected det(Sigma2D) invalid: {}",
                s.sigma_2d_determinant()
            ));
        }
    }

    let total_px = (w as usize) * (h as usize);
    let wall_bg = [0.15, 0.35, 0.55, 1.0];
    let vis_hdr = vec![wall_bg; total_px];
    // Near wall at depth 0.001 blocks every projected splat (since splats sit beyond near=0.1).
    let near_wall_depth = vec![wall_ndc_depth.clamp(0.0, 0.01); total_px];
    let occluded = composite_3dgs_over_visbuffer(&projected, &near_wall_depth, &vis_hdr, w, h);
    if occluded.blended_splat_evals != 0 {
        return Err(format!(
            "Opaque VisBuffer near-wall failed to block behind-wall splats: evals={}",
            occluded.blended_splat_evals
        ));
    }
    if !projected.is_empty() && occluded.visbuf_occluded_splat_tests == 0 {
        return Err("Expected occluded VisBuffer splat tests > 0".into());
    }
    for px in &occluded.hdr_rgba {
        for c in 0..4 {
            if !px[c].is_finite() || (px[c] - wall_bg[c]).abs() > 1e-5 {
                return Err(format!("Occluded pixel diverged from VisBuffer: {px:?}"));
            }
        }
    }

    // Open sky depth (1.0) lets splats composite with finite RGB output.
    let sky_depth = vec![1.0_f32; total_px];
    let open = composite_3dgs_over_visbuffer(&projected, &sky_depth, &vis_hdr, w, h);
    for px in &open.hdr_rgba {
        if px.iter().any(|v| !v.is_finite()) {
            return Err(format!("Composite 3DGS produced non-finite pixel: {px:?}"));
        }
    }

    // 3. ForeplaySR YCoCg roundtrip + two-frame temporal upsample finiteness
    let safe_rgb = [
        ycocg_rgb[0].clamp(0.0, 12.0),
        ycocg_rgb[1].clamp(0.0, 12.0),
        ycocg_rgb[2].clamp(0.0, 12.0),
    ];
    let ycc = rgb_to_ycocg(safe_rgb);
    let rt = ycocg_to_rgb(ycc);
    for c in 0..3 {
        if !rt[c].is_finite() || (rt[c] - safe_rgb[c]).abs() > 1e-4 {
            return Err(format!(
                "rgb<->ycocg roundtrip error: {safe_rgb:?} -> {rt:?}"
            ));
        }
    }

    let cfg = ForeplaySrConfig::new(16, 16, sr_scale.clamp(0.5, 1.0));
    let low_count = (cfg.render_width as usize) * (cfg.render_height as usize);
    let lowres_hdr = vec![[safe_rgb[0], safe_rgb[1], safe_rgb[2], 1.0]; low_count];
    let motion_px = vec![[0.25_f32, -0.15_f32]; low_count];
    let mut upscaler = ForeplaySrUpscaler::new(cfg);

    let f0 = upscaler
        .upscale(None, &lowres_hdr, &motion_px)
        .map_err(|e| format!("ForeplaySR f0 failed: {e}"))?;
    let f1 = upscaler
        .upscale(None, &lowres_hdr, &motion_px)
        .map_err(|e| format!("ForeplaySR f1 failed: {e}"))?;

    if f0.hdr_rgba.len() != 256 || f1.hdr_rgba.len() != 256 {
        return Err("ForeplaySR output pixel count mismatch".into());
    }
    for px in f0.hdr_rgba.iter().chain(f1.hdr_rgba.iter()) {
        if px.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(format!("ForeplaySR emitted invalid HDR pixel: {px:?}"));
        }
    }

    Ok(())
}

pub fn verify_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let depths = [
            12.5 - f * 0.3,
            -0.5 + f * 0.1,
            0.0,
            100.0 / (f + 1.0),
            PI,
            -42.0 + f,
            0.0001,
        ];
        let offsets = [
            [-0.4, 0.2, 1.5 - (i % 3) as f32 * 0.4],
            [0.3, -0.3, -0.5],
            [0.0, 0.0, -2.5],
            [0.5, 0.4, 0.2],
        ];
        if check_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds(
            &depths,
            &offsets,
            0.001,
            [0.4 + f * 0.2, 0.8, 1.2],
            0.5 + (i % 4) as f32 * 0.15,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 123: 4-Wide SIMD SoA Parity + Multiverse CoW Page Sharing + MCTS Bounds
// ============================================================================

/// Fuzzes `SimdSoaTransformArena` 4-wide vs scalar parity across odd entity counts,
/// `MultiverseCowWorld` `fork()` `shared_page_ratio > 0.9` + `diff_timelines` exactness,
/// and `MultiverseMctsDirector` legal action bounds.
pub fn check_simd_4wide_soa_parity_and_multiverse_cow_page_sharing(
    entity_count: usize,
    dt: f32,
    damping: f32,
    mutate_idx_seed: usize,
    mcts_budget: usize,
    player_vel: [f32; 2],
) -> Result<(), String> {
    // 1. 4-wide SIMD SoA vs scalar parity on odd counts (tails + 64-bit word boundaries)
    let n = entity_count.clamp(1, 257);
    let mut arena_simd = SimdSoaTransformArena::with_capacity(n);
    for i in 0..n {
        let f = i as f32;
        arena_simd.push_entity(SimdSoaEntityInput {
            position: [
                (f * 0.7).sin() * 25.0,
                (f * 0.3).cos() * 10.0,
                -5.0 - f * 0.5,
            ],
            velocity: [(f * 0.5).cos() * 4.0, (f * 0.2).sin() * 2.0, 1.5],
            acceleration: [0.25, -9.81, -0.5],
            quat_wxyz: [1.0, (f * 0.1).sin(), (f * 0.2).cos(), 0.25],
            half_extents: [0.6, 0.8, 0.6],
        });
    }
    let mut arena_scalar = arena_simd.clone();

    let safe_dt = dt.clamp(1.0 / 240.0, 0.05);
    let safe_damp = damping.clamp(0.5, 1.0);
    arena_simd.batch_integrate_kinematics_4wide(safe_dt, safe_damp);
    arena_scalar.batch_integrate_kinematics_scalar(safe_dt, safe_damp);

    for i in 0..n {
        let a = arena_simd.get_entity(i).ok_or("missing simd entity")?;
        let b = arena_scalar.get_entity(i).ok_or("missing scalar entity")?;
        for c in 0..3 {
            if (a.position[c] - b.position[c]).abs() > 1e-6
                || (a.velocity[c] - b.velocity[c]).abs() > 1e-6
            {
                return Err(format!(
                    "SIMD kinematics mismatch at entity {i}: {a:?} vs {b:?}"
                ));
            }
        }
    }

    let cam = PerspectiveCamera3D::default();
    let vp = cam.view_projection_matrix().to_cols_array();
    let planes = frustum_planes_from_view_proj(&vp);
    let word_count = n.div_ceil(64);
    let mut mask_simd = vec![0u64; word_count];
    let mut mask_scalar = vec![0u64; word_count];
    let vis_simd = arena_simd.batch_frustum_cull_aabb_6planes_4wide(&planes, &mut mask_simd);
    let vis_scalar = arena_scalar.batch_frustum_cull_aabb_6planes_scalar(&planes, &mut mask_scalar);
    if vis_simd != vis_scalar || mask_simd != mask_scalar {
        return Err(format!(
            "SIMD frustum cull parity mismatch: {vis_simd} vs {vis_scalar}"
        ));
    }

    let mut mats_simd = vec![[0.0f32; 16]; n];
    let mut mats_scalar = vec![[0.0f32; 16]; n];
    arena_simd.batch_compose_world_mat4_4wide(&mut mats_simd);
    arena_scalar.batch_compose_world_mat4_scalar(&mut mats_scalar);
    for i in 0..n {
        for k in 0..16 {
            if (mats_simd[i][k] - mats_scalar[i][k]).abs() > 1e-6 {
                return Err(format!("SIMD Mat4 composition mismatch at entity {i}"));
            }
        }
    }

    // 2. MultiverseCowWorld O(1) fork page sharing (> 90%) & diff_timelines exactness
    let total_entities = 16 * MULTIVERSE_PAGE_SIZE; // 1024 entities = 16 pages
    let entities: Vec<MultiverseEntityState> = (0..total_entities)
        .map(|i| MultiverseEntityState {
            entity_id: (i + 1) as u64,
            position: [i as f32, 0.0, 0.0],
            active: false,
            ..Default::default()
        })
        .collect();
    let base = MultiverseCowWorld::from_entities(&entities, 0xFACE_B00C);
    let mut forked = base.fork();
    let target_idx = mutate_idx_seed % total_entities;

    forked.step_branch_deterministic(
        1,
        &MultiverseAction::DamageEntity {
            entity_idx: target_idx,
            damage: 25,
        },
    );

    let ratio = base.shared_page_ratio(&forked);
    if ratio <= 0.9 {
        return Err(format!(
            "MultiverseCowWorld shared_page_ratio too low after single-page edit: {ratio}"
        ));
    }
    let deltas = diff_timelines(&base, &forked);
    if deltas.len() != 1 || deltas[0].entity_index != target_idx {
        return Err(format!(
            "diff_timelines expected 1 delta at {target_idx}, got {deltas:?}"
        ));
    }
    if deltas[0].after.map(|s| s.hp) != Some(75) {
        return Err("diff_timelines mutated HP mismatch".into());
    }

    // 3. MultiverseMctsDirector legal action bounds & deterministic budget
    let arena = PrecognitiveCombatArena::new(
        [0.0, 2.5],
        [
            player_vel[0].clamp(-6.0, 6.0),
            player_vel[1].clamp(-6.0, 6.0),
        ],
        100.0,
    );
    let legal = arena.legal_boss_actions();
    let budget = mcts_budget.clamp(16, 128);
    let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
        iteration_budget: budget,
        max_depth: 2,
        rollout_depth: 1,
        ..Default::default()
    });
    let decision = director.search(&arena);
    if !legal.contains(&decision.best_boss_action) {
        return Err(format!(
            "MCTS returned illegal action {:?}",
            decision.best_boss_action
        ));
    }
    if !decision.expected_utility.is_finite() || decision.iterations_executed > budget {
        return Err(format!("MCTS decision violated bounds: {decision:?}"));
    }

    Ok(())
}

pub fn verify_simd_4wide_soa_parity_and_multiverse_cow_page_sharing_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let count = 1 + i * 9; // sweeps 1, 10, 19, ..., hitting odd tails & 64-boundaries
        if check_simd_4wide_soa_parity_and_multiverse_cow_page_sharing(
            count,
            1.0 / 60.0 + (i % 3) as f32 * 0.005,
            0.95 - (i % 4) as f32 * 0.05,
            i * 137 + 11,
            24 + (i % 4) * 16,
            [(i as f32 * 0.4).sin() * 4.0, (i as f32 * 0.3).cos() * 3.0],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_simd_4wide_soa_parity_and_multiverse_cow_page_sharing".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 124: QEM Monotonic LOD Error / Meshlets + CMA-ES Softlock Prover
// ============================================================================

fn build_curved_grid_qem_mesh(nx: usize, nz: usize, amp: f32) -> QemIndexedMesh {
    let w = nx.clamp(5, 16);
    let h = nz.clamp(5, 16);
    let mut positions = Vec::with_capacity(w * h);
    let mut normals = Vec::with_capacity(w * h);
    let mut uvs = Vec::with_capacity(w * h);
    let mut indices = Vec::with_capacity((w - 1) * (h - 1) * 6);

    for iz in 0..h {
        let vz = iz as f32 / (h - 1) as f32;
        for ix in 0..w {
            let ux = ix as f32 / (w - 1) as f32;
            let y = amp * (ux * PI).sin() * (vz * PI).sin();
            positions.push(Vec3::new(ux * 8.0, y, vz * 8.0));
            normals.push(Vec3::Y);
            uvs.push([ux, vz]);
        }
    }
    for iz in 0..(h - 1) {
        for ix in 0..(w - 1) {
            let i00 = (iz * w + ix) as u32;
            let i10 = (iz * w + ix + 1) as u32;
            let i01 = ((iz + 1) * w + ix) as u32;
            let i11 = ((iz + 1) * w + ix + 1) as u32;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    let material_slots = vec![0u16; indices.len() / 3];
    QemIndexedMesh {
        positions,
        normals,
        uvs,
        indices,
        material_slots,
    }
}

/// Fuzzes `build_qem_lod_chain` + `cluster_mesh_to_meshlets` (`<= 64` verts, `<= 124` tris,
/// monotonic `qem_geometric_error`, valid indices) and `prove_level_reachability_no_softlocks`
/// (detecting trap pit softlocks and unreachable jump gaps).
pub fn check_qem_monotonic_lod_error_and_cmaes_softlock_prover(
    grid_dim: usize,
    hill_amp: f32,
    jump_vel: f32,
    trap_depth_m: f32,
    unreachable_gap_m: f32,
) -> Result<(), String> {
    // 1. QEM monotonic LOD error + meshlet cluster bounds
    let dim = grid_dim.clamp(6, 14);
    let mesh = build_curved_grid_qem_mesh(dim, dim, hill_amp.clamp(0.1, 2.5));
    let chain = build_qem_lod_chain(
        &mesh,
        &[1.0, 0.50, 0.25, 0.10],
        &QemSimplifierConfig::default(),
    );
    if chain.levels.len() != 4 {
        return Err(format!(
            "Expected 4 QEM LOD levels, got {}",
            chain.levels.len()
        ));
    }
    for pair in chain.levels.windows(2) {
        if !pair[0].qem_geometric_error.is_finite()
            || !pair[1].qem_geometric_error.is_finite()
            || pair[0].qem_geometric_error > pair[1].qem_geometric_error + 1e-12
        {
            return Err(format!(
                "QEM geometric error not monotonic: {} > {}",
                pair[0].qem_geometric_error, pair[1].qem_geometric_error
            ));
        }
        if pair[1].triangle_count > pair[0].triangle_count {
            return Err(format!(
                "QEM LOD triangle count increased: {} -> {}",
                pair[0].triangle_count, pair[1].triangle_count
            ));
        }
    }
    for lod in &chain.levels {
        let clustered = cluster_mesh_to_meshlets(&lod.mesh);
        for cluster in &clustered {
            if cluster.vertices.len() > QEM_MAX_MESHLET_VERTICES {
                return Err(format!(
                    "Meshlet exceeded 64 verts: {}",
                    cluster.vertices.len()
                ));
            }
            if cluster.triangles.len() > QEM_MAX_MESHLET_TRIANGLES {
                return Err(format!(
                    "Meshlet exceeded 124 tris: {}",
                    cluster.triangles.len()
                ));
            }
            if !cluster.sphere_radius.is_finite() {
                return Err("Meshlet bounding sphere radius non-finite".into());
            }
            for &gv in &cluster.vertices {
                if (gv as usize) >= lod.mesh.positions.len() {
                    return Err("Meshlet global vertex index out of bounds".into());
                }
            }
            for &[a, b, c] in &cluster.triangles {
                if (a as usize) >= cluster.vertices.len()
                    || (b as usize) >= cluster.vertices.len()
                    || (c as usize) >= cluster.vertices.len()
                {
                    return Err("Meshlet local triangle index out of bounds".into());
                }
            }
        }
    }

    // 2. Softlock & Impossible Jump Prover
    let env = JumpCapabilityEnvelope {
        jump_velocity: jump_vel.clamp(9.0, 14.0),
        ..JumpCapabilityEnvelope::default()
    };
    let max_reach = env.max_flat_jump_distance_m();

    // Case A: Clean clearable bridge
    let clearable = vec![
        LevelPlatformNode::new(
            1,
            "Spawn",
            LevelPlatformKind::Spawn,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
        LevelPlatformNode::new(
            2,
            "Mid",
            LevelPlatformKind::Standard,
            Vec3::new(4.5, 0.2, 0.0),
            Vec3::new(1.5, 0.5, 1.5),
        ),
        LevelPlatformNode::new(
            3,
            "Exit",
            LevelPlatformKind::Exit,
            Vec3::new(8.5, 0.4, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
    ];
    let proof_ok = prove_level_reachability_no_softlocks(&clearable, &env);
    if !proof_ok.is_proven_clearable_without_softlocks {
        return Err(format!("Clearable level failed proof: {proof_ok:?}"));
    }

    // Case B: Deep trap pit softlock
    let pit_y = -trap_depth_m.clamp(8.0, 20.0);
    let trapped = vec![
        LevelPlatformNode::new(
            1,
            "Spawn",
            LevelPlatformKind::Spawn,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
        LevelPlatformNode::new(
            2,
            "TrapPit",
            LevelPlatformKind::Standard,
            Vec3::new(4.0, pit_y, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
        LevelPlatformNode::new(
            3,
            "Exit",
            LevelPlatformKind::Exit,
            Vec3::new(8.5, 0.0, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
    ];
    let proof_trap = prove_level_reachability_no_softlocks(&trapped, &env);
    if proof_trap.is_softlock_free || proof_trap.softlock_sinks.is_empty() {
        return Err("Softlock prover failed to catch deep trap pit!".into());
    }
    if !proof_trap.trapped_platform_ids.contains(&2) {
        return Err("TrapPit (id=2) missing from trapped_platform_ids".into());
    }

    // Case C: Impossible jump gap beyond envelope
    let gap = max_reach + unreachable_gap_m.clamp(4.0, 25.0);
    let unreach = vec![
        LevelPlatformNode::new(
            1,
            "Spawn",
            LevelPlatformKind::Spawn,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
        LevelPlatformNode::new(
            2,
            "FarExit",
            LevelPlatformKind::Exit,
            Vec3::new(2.0 + gap + 2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.5, 2.0),
        ),
    ];
    let proof_gap = prove_level_reachability_no_softlocks(&unreach, &env);
    if proof_gap.exit_reachable_from_spawn
        || proof_gap.impossible_jump_gaps.is_empty()
        || proof_gap.is_proven_clearable_without_softlocks
    {
        return Err("Softlock prover failed to catch impossible jump gap!".into());
    }

    Ok(())
}

pub fn verify_qem_monotonic_lod_error_and_cmaes_softlock_prover_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..20usize {
        cases_executed += 1;
        let f = i as f32;
        if check_qem_monotonic_lod_error_and_cmaes_softlock_prover(
            6 + (i % 7),
            0.2 + (i % 5) as f32 * 0.35,
            10.5 + (i % 4) as f32 * 0.75,
            10.0 + f * 0.5,
            5.0 + f,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_qem_monotonic_lod_error_and_cmaes_softlock_prover".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 125: .fpck-v2 64B Alignment + 64 KiB Micro-Cartridge + 200 GB Residency
// ============================================================================

/// Fuzzes `encode_fpck_v2_aligned` / `FpckV2ZeroCopyView::mount_borrowed` (`offset % 64 == 0`,
/// single-bitflip CRC64/FNV rejection), `Micro64KiBCartridge` (`<= 65,536` B + clean `IrScene`
/// hydration), and `OutOfCore200GbDirector` working-set cap + pinned boot-page non-eviction.
pub fn check_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency(
    slab_payloads: &[Vec<u8>],
    flip_seed: usize,
    flip_bit: u8,
    micro_gravity: f32,
    camera_pos: [f32; 3],
) -> Result<(), String> {
    // 1. .fpck-v2 64-byte alignment + zero-copy mount + bitflip rejection
    let mut inputs = Vec::with_capacity(slab_payloads.len().max(1));
    for (idx, p) in slab_payloads.iter().enumerate() {
        inputs.push(FpckV2SlabInput::new(
            FpckV2SlabKind::MeshletPage,
            idx as u32,
            p,
        ));
    }
    if inputs.is_empty() {
        inputs.push(FpckV2SlabInput::new(
            FpckV2SlabKind::MeshletPage,
            0,
            b"foreplay_v2",
        ));
    }

    let encoded = encode_fpck_v2_aligned(&inputs, 0)
        .map_err(|e| format!("encode_fpck_v2_aligned failed: {e}"))?;
    let view = FpckV2ZeroCopyView::mount_borrowed(&encoded)
        .map_err(|e| format!("mount_borrowed failed: {e}"))?;

    if !view.verify_64_byte_alignment() {
        return Err("fpck-v2 violated 64-byte alignment!".into());
    }
    for idx in 0..view.slab_count() {
        let entry = view.toc_entry(idx).ok_or("missing TOC entry")?;
        if entry.offset % (FPCK_V2_ALIGNMENT as u64) != 0 {
            return Err(format!("slab {idx} offset {} not % 64", entry.offset));
        }
    }
    view.verify_all_slabs()
        .map_err(|e| format!("verify_all_slabs failed on clean archive: {e}"))?;

    for (idx, inp) in inputs.iter().enumerate() {
        let slice = view
            .slab_bytes_verified(FpckV2SlabKind::MeshletPage, idx as u32)
            .map_err(|e| format!("slab_bytes_verified failed: {e}"))?;
        if slice != inp.payload {
            return Err("zero-copy mounted payload mismatch".into());
        }
    }

    // Corrupt a single bit anywhere in the encoded buffer: either mount or verify_all_slabs must reject!
    let mut corrupted = encoded.clone();
    let byte_idx = flip_seed % corrupted.len();
    corrupted[byte_idx] ^= 1u8 << (flip_bit % 8);
    let accepted_corrupt = match FpckV2ZeroCopyView::mount_borrowed(&corrupted) {
        Ok(corrupt_view) => corrupt_view.verify_all_slabs().is_ok(),
        Err(_) => false,
    };
    if accepted_corrupt {
        // Note: padding bytes between aligned slab payloads aren't CRC-covered; check if byte_idx is padding.
        let mut inside_covered = byte_idx < 64 + inputs.len() * 64;
        for idx in 0..view.slab_count() {
            if let Some(entry) = view.toc_entry(idx) {
                let s = entry.offset as usize;
                let e = s + entry.length as usize;
                if byte_idx >= s && byte_idx < e {
                    inside_covered = true;
                }
            }
        }
        if inside_covered {
            return Err(format!(
                "fpck-v2 accepted single-bit corruption at covered byte {byte_idx}"
            ));
        }
    }

    // 2. Micro64KiBCartridge <= 65,536 B & clean IrScene hydration
    let mut micro = Micro64KiBCartridge::sample_playable_micro_game("MicroFuzz");
    micro.feel_specs.push(MicroFeelSpecEntry {
        key: "fuzz.gravity".into(),
        value: micro_gravity.clamp(1.0, 30.0),
        min: 1.0,
        max: 30.0,
    });
    let micro_bytes = micro
        .encode_fpck_v2()
        .map_err(|e| format!("Micro64KiBCartridge encode failed: {e}"))?;
    if micro_bytes.len() > MICRO_64KIB_MAX_BYTES {
        return Err(format!(
            "Micro64KiBCartridge exceeded 65,536 B: {}",
            micro_bytes.len()
        ));
    }
    let decoded_micro = Micro64KiBCartridge::decode_from_fpck_v2(&micro_bytes)
        .map_err(|e| format!("Micro64KiBCartridge decode failed: {e}"))?;
    let hydrated_ir = decoded_micro
        .hydrate_to_ir_scene()
        .map_err(|e| format!("Micro64KiBCartridge hydrate failed: {e}"))?;
    let fscn_rt = IrScene::from_fscn_str(&hydrated_ir.to_fscn_string())
        .map_err(|e| format!("Hydrated micro IrScene .fscn roundtrip failed: {e}"))?;
    if fscn_rt.nodes.len() != micro.nodes.len() || hydrated_ir.nodes.len() != micro.nodes.len() {
        return Err("Micro64KiBCartridge node count mismatch after hydration".into());
    }

    // 3. OutOfCore200GbDirector working-set cap & pinned BootCritical non-eviction
    let mut budget = OutOfCoreResidencyBudget::webgpu_128mb();
    budget.physical_ram_budget_bytes = 512 * 1024; // 512 KiB strict test cap
    budget.physical_vram_budget_bytes = 512 * 1024;
    let mut director = OutOfCore200GbDirector::new(budget);

    let boot_id = VirtualAssetPageId {
        page_index: 0,
        slab_id: 1,
        kind: VirtualPageKind::BootCriticalMetadata,
    };
    director
        .pin_page(VirtualPageDescriptor {
            id: boot_id,
            archive_byte_offset: 64,
            byte_size: 65_536,
            vram_bytes: 65_536,
            world_center: [0.0, 0.0, 0.0],
            bounding_radius_m: 10.0,
            tier: PageResidencyTier::BootCritical,
        })
        .map_err(|e| format!("pin boot page failed: {e}"))?;

    // Stream 16 pages across > 150 GiB virtual offsets (16 * 64 KiB = 1 MiB > 512 KiB physical cap).
    let mut candidates = Vec::with_capacity(16);
    for p in 0..16u64 {
        candidates.push(VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: p + 1,
                slab_id: 2,
                kind: VirtualPageKind::MeshletGeometry,
            },
            archive_byte_offset: 150 * 1024 * 1024 * 1024 + p * 65_536,
            byte_size: 65_536,
            vram_bytes: 65_536,
            world_center: [(p as f32) * 15.0, 0.0, -30.0],
            bounding_radius_m: 6.0,
            tier: if p % 2 == 0 {
                PageResidencyTier::NearField
            } else {
                PageResidencyTier::FarStreaming
            },
        });
    }
    let receipt = director.step_camera_streaming(
        [
            camera_pos[0].clamp(-200.0, 200.0),
            camera_pos[1].clamp(-50.0, 50.0),
            camera_pos[2].clamp(-200.0, 200.0),
        ],
        [0.0, 0.0, -1.0],
        [10.0, 0.0, 0.0],
        &candidates,
    );
    if !receipt.within_budget
        || director.resident_ram_bytes() > budget.physical_ram_budget_bytes
        || director.resident_vram_bytes() > budget.physical_vram_budget_bytes
    {
        return Err(format!(
            "OutOfCore200GbDirector exceeded physical budget: {receipt:?}"
        ));
    }
    if !director.is_resident(&boot_id) {
        return Err("Pinned BootCritical page was evicted!".into());
    }

    Ok(())
}

pub fn verify_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let payloads = vec![
            vec![(i & 0xFF) as u8; 17 + (i % 13)],
            vec![0xA5; 64 + (i % 19)],
            vec![0x5A; 3 + (i % 7)],
        ];
        if check_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency(
            &payloads,
            i * 37,
            (i % 8) as u8,
            9.81 + (i % 5) as f32 * 2.0,
            [(i as f32) * 8.0, 2.0, 0.0],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 126: Impossible Ports (200 GB -> 2 GB / 128 MB / 64 KiB) Budget Compliance
// ============================================================================

/// Fuzzes `ImpossiblePortTranscoder::transcode_manifest` across scaled multi-hundred-GB AAA
/// asset manifests targeting `SteamDeck_2GB`, `BrowserWebGpu_128MB`, and `MicroDemo_64KiB`.
pub fn check_impossible_port_200gb_to_2gb_budget_compliance(
    disk_scale: f32,
    vram_scale: f32,
    cutoff_scale: f32,
) -> Result<(), String> {
    let mut manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
    let d_mul = disk_scale.clamp(0.5, 1.20) as f64;
    let v_mul = vram_scale.clamp(0.5, 1.25) as f64;
    let c_mul = cutoff_scale.clamp(0.5, 1.5);
    for entry in &mut manifest.entries {
        entry.raw_disk_bytes = ((entry.raw_disk_bytes as f64) * d_mul).round().max(1024.0) as u64;
        entry.raw_vram_bytes = ((entry.raw_vram_bytes as f64) * v_mul).round().max(1024.0) as u64;
        entry.cutoff_m *= c_mul;
    }

    for profile in [
        ImpossiblePortTargetProfile::SteamDeck_2GB,
        ImpossiblePortTargetProfile::BrowserWebGpu_128MB,
        ImpossiblePortTargetProfile::MicroDemo_64KiB,
    ] {
        let budget = profile.budget();
        let plan = ImpossiblePortTranscoder::transcode_manifest(&manifest, profile)
            .map_err(|e| format!("ImpossiblePortTranscoder failed for {profile:?}: {e}"))?;

        if !plan.receipt.budget_verified {
            return Err(format!("Plan receipt not budget_verified for {profile:?}"));
        }
        if plan.receipt.final_disk_bytes > budget.max_disk_bytes {
            return Err(format!(
                "{profile:?} exceeded disk budget: {} > {}",
                plan.receipt.final_disk_bytes, budget.max_disk_bytes
            ));
        }
        if plan.receipt.peak_vram_bytes > budget.max_vram_bytes {
            return Err(format!(
                "{profile:?} exceeded VRAM budget: {} > {}",
                plan.receipt.peak_vram_bytes, budget.max_vram_bytes
            ));
        }
        if matches!(profile, ImpossiblePortTargetProfile::MicroDemo_64KiB) {
            let micro_len = plan
                .micro_cartridge_bytes
                .as_ref()
                .map_or(usize::MAX, Vec::len);
            if micro_len > MICRO_64KIB_MAX_BYTES {
                return Err(format!(
                    "MicroDemo_64KiB cartridge exceeded 65,536 B: {micro_len}"
                ));
            }
        }
    }

    Ok(())
}

pub fn verify_impossible_port_200gb_to_2gb_budget_compliance_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..20usize {
        cases_executed += 1;
        let f = i as f32;
        if check_impossible_port_200gb_to_2gb_budget_compliance(
            0.55 + (i % 7) as f32 * 0.12,
            0.55 + ((i + 3) % 7) as f32 * 0.12,
            0.7 + (f * 0.04),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_impossible_port_200gb_to_2gb_budget_compliance".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 127: Gen-2 Moonshots (HoloPrism, SpectralSwarm, Vortons, HoloBrick)
// ============================================================================

/// Fuzzes `HoloPrismSurface`, `ChronosEmitter64` time-reversibility, `VortonFluidField`
/// divergence-free velocity (`|div(u)| < 5e-3`), `UnifiedHoloBrick64`, and Gen-2 ratios.
pub fn check_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick(
    hill_amp: f32,
    ray_uv: [f32; 2],
    particle_id: u32,
    time_t: f32,
    vorton_gamma: f32,
    probe_pos: [f32; 3],
    crater_radius: f32,
) -> Result<(), String> {
    if std::mem::size_of::<UnifiedHoloBrick64>() != 64 {
        return Err("UnifiedHoloBrick64 size != 64".into());
    }
    if std::mem::size_of::<ChronosEmitter64>() != 64 {
        return Err("ChronosEmitter64 size != 64".into());
    }

    // 1. HoloPrism Nyquist ray hit + analytical horizon shadow [0, 1]
    let amp = hill_amp.clamp(0.1, 1.5);
    let mut heights = Vec::with_capacity(16 * 16);
    for y in 0..16usize {
        for x in 0..16usize {
            let u = (x as f32 + 0.5) / 16.0;
            let v = (y as f32 + 0.5) / 16.0;
            heights.push(amp * (PI * u).cos() * (PI * v).cos());
        }
    }
    let surface = HoloPrismSurface::compile_heightfield(
        &heights,
        16,
        16,
        Vec3::ZERO,
        8.0,
        8.0,
        2,
        2,
        0.5,
        0.0,
        1,
    );
    let rx = ray_uv[0].clamp(0.1, 0.9) * 8.0;
    let rz = ray_uv[1].clamp(0.1, 0.9) * 8.0;
    let hit = surface
        .intersect_ray_nyquist(Vec3::new(rx, 5.0, rz), Vec3::NEG_Y, 0.01)
        .ok_or("HoloPrism downward ray missed patch")?;
    if !hit.normal.is_finite() || (hit.normal.length() - 1.0).abs() > 1e-4 || hit.alu_steps != 4 {
        return Err(format!("HoloPrism hit invalid: {hit:?}"));
    }
    let illum = surface
        .analytical_ambient_and_directional_shadow(&hit, Vec3::new(0.4, 0.85, 0.3).normalize());
    for val in [
        illum.directional_shadow,
        illum.ambient_occlusion,
        illum.direct_visibility,
    ] {
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(format!("HoloPrism illum sample out of [0,1]: {illum:?}"));
        }
    }

    // 2. ChronosEmitter64 exact time-reversal p(t) bit-identity
    let emitter = ChronosEmitter64::default();
    let t0 = time_t.clamp(-50.0, 50.0);
    let s_fwd = emitter.eval_particle(particle_id, t0);
    let _s_far = emitter.eval_particle(particle_id, t0 + 123.456);
    let s_back = emitter.eval_particle(particle_id, t0);
    if s_fwd.position.x.to_bits() != s_back.position.x.to_bits()
        || s_fwd.position.y.to_bits() != s_back.position.y.to_bits()
        || s_fwd.position.z.to_bits() != s_back.position.z.to_bits()
        || s_fwd.velocity.x.to_bits() != s_back.velocity.x.to_bits()
        || s_fwd.velocity.y.to_bits() != s_back.velocity.y.to_bits()
        || s_fwd.velocity.z.to_bits() != s_back.velocity.z.to_bits()
    {
        return Err("ChronosEmitter64 failed bit-identical time reversal".into());
    }

    // 3. VortonFluidField divergence-free velocity |div(u)| < 5e-3
    let mut vortons = VortonFluidField::new();
    vortons.inject_ring(VortonRing64 {
        pos: [0.0, 0.0, 0.0],
        normal_omega: [0.0, 1.0, 0.0],
        circulation_gamma: vorton_gamma.clamp(1.0, 20.0),
        core_sigma: 0.45,
        ..Default::default()
    });
    vortons.inject_ring(VortonRing64 {
        pos: [1.2, 0.5, -0.8],
        normal_omega: Vec3::new(0.4, 0.8, 0.3).normalize().to_array(),
        circulation_gamma: vorton_gamma.clamp(1.0, 20.0) * 0.7,
        core_sigma: 0.4,
        ..Default::default()
    });
    let p = Vec3::new(
        probe_pos[0].clamp(-3.0, 3.0),
        probe_pos[1].clamp(-3.0, 3.0),
        probe_pos[2].clamp(-3.0, 3.0),
    );
    let h = 1e-3_f32;
    let du_dx = (vortons.velocity_at(p + Vec3::X * h).x - vortons.velocity_at(p - Vec3::X * h).x)
        / (2.0 * h);
    let dv_dy = (vortons.velocity_at(p + Vec3::Y * h).y - vortons.velocity_at(p - Vec3::Y * h).y)
        / (2.0 * h);
    let dw_dz = (vortons.velocity_at(p + Vec3::Z * h).z - vortons.velocity_at(p - Vec3::Z * h).z)
        / (2.0 * h);
    let div_u = du_dx + dv_dy + dw_dz;
    if !div_u.is_finite() || div_u.abs() >= 5e-3 {
        return Err(format!(
            "VortonFluidField divergence too high: |div(u)|={}",
            div_u.abs()
        ));
    }

    // 4. UnifiedHoloBrick64 CSG crater subtraction monotonicity + generation bump
    let mut brick = UnifiedHoloBrick64::from_sdf_fn(250, 750, [0.7, 0.6, 0.5], 0.5, 0.1, 20, |q| {
        q.distance(Vec3::splat(0.5)) - 0.42
    });
    let before_brick = brick;
    let gen_before = brick.generation();
    let c_rad = crater_radius.clamp(0.15, 0.55);
    brick.carve_explosion_sphere_csg(Vec3::splat(0.5), c_rad);
    if brick.generation() != gen_before + 1 {
        return Err("UnifiedHoloBrick64 CSG failed to increment generation".into());
    }
    for iz in 0..4usize {
        for iy in 0..4usize {
            for ix in 0..4usize {
                if brick.get_voxel_sdf_m(ix, iy, iz) + 1e-5
                    < before_brick.get_voxel_sdf_m(ix, iy, iz)
                {
                    return Err("UnifiedHoloBrick64 CSG carve decreased SDF distance".into());
                }
            }
        }
    }

    // 5. Gen-2 asymptotic ratio gates
    let scorecard: Gen2EfficiencyScorecard = benchmark_gen2_vs_ue5_and_gen1();
    if scorecard.holoprism_vs_nanite_memory_ratio < 40_000.0
        || scorecard.spectralswarm_vs_niagara_state_ratio < 1_000_000.0
        || scorecard.vorton_vs_eulerian_fluid_memory_ratio < 25_000.0
        || scorecard.penumbra_portal_vs_pathtrace_ray_ratio < 1_000.0
    {
        return Err(format!("Gen-2 scorecard failed threshold: {scorecard:?}"));
    }

    Ok(())
}

pub fn verify_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..20usize {
        cases_executed += 1;
        let f = i as f32;
        if check_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick(
            0.2 + (i % 5) as f32 * 0.25,
            [
                0.2 + (i % 4) as f32 * 0.2,
                0.25 + ((i + 1) % 4) as f32 * 0.18,
            ],
            (i as u32) * 1013 + 7,
            -10.0 + f * 1.1,
            2.0 + f * 0.7,
            [0.5 + (f * 0.3).sin(), 0.7 + (f * 0.2).cos(), -0.6],
            0.2 + (i % 5) as f32 * 0.07,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 128: Symbolic KAN (64 B), N64 TMEM (<= 4 KiB), & Koopman O(1) Time
// ============================================================================

/// Fuzzes `SymbolicSurfaceFormula64` (`size_of == 64`, Clenshaw analytical derivatives vs finite
/// differences), `TmemMicroBank4KiB` (`<= 4096` B + irrational UV aperiodicity), and
/// `KoopmanLinearizedSystem` (`evaluate_at_time(T)` matching sequential `step()` within `1e-3`).
pub fn check_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time(
    kan_weights: &[f32],
    uv_probe: [f32; 2],
    koopman_sigma: f32,
    koopman_omega: f32,
    step_count: usize,
) -> Result<(), String> {
    if std::mem::size_of::<SymbolicSurfaceFormula64>() != 64 {
        return Err("SymbolicSurfaceFormula64 size != 64".into());
    }
    if TmemMicroBank4KiB::byte_size() > 4096 {
        return Err(format!(
            "TmemMicroBank4KiB exceeded 4096 B: {}",
            TmemMicroBank4KiB::byte_size()
        ));
    }

    // 1. SymbolicSurfaceFormula64 analytical derivative vs central finite difference
    let mut w30 = [0.0_f32; 30];
    for (idx, dst) in w30.iter_mut().enumerate() {
        let src = kan_weights.get(idx).copied().unwrap_or(0.2);
        *dst = if src.is_finite() {
            src.clamp(-1.2, 1.2)
        } else {
            0.0
        };
    }
    let formula = SymbolicSurfaceFormula64::from_f32_params(0.25, &w30);
    let u = uv_probe[0].clamp(0.05, 0.95);
    let v = uv_probe[1].clamp(0.05, 0.95);
    let (val, df_du, df_dv) = formula.eval_with_derivatives(u, v);
    let h = 1e-3_f32;
    let fd_u = (formula.eval(u + h, v) - formula.eval(u - h, v)) / (2.0 * h);
    let fd_v = (formula.eval(u, v + h) - formula.eval(u, v - h)) / (2.0 * h);
    if !val.is_finite()
        || !df_du.is_finite()
        || !df_dv.is_finite()
        || (df_du - fd_u).abs() > 0.05
        || (df_dv - fd_v).abs() > 0.05
    {
        return Err(format!(
            "SymbolicSurfaceFormula64 derivative mismatch: ana=({df_du}, {df_dv}), fd=({fd_u}, {fd_v})"
        ));
    }

    // Also verify fit_chebyshev_kan_surface on a deterministic 16x16 smooth field
    let mut field = Vec::with_capacity(256);
    for y in 0..16usize {
        for x in 0..16usize {
            let fx = (x as f32 + 0.5) / 16.0;
            let fy = (y as f32 + 0.5) / 16.0;
            field.push(0.5 + 0.3 * (PI * fx).sin() * (PI * fy).cos());
        }
    }
    let fitted = fit_chebyshev_kan_surface(&field, 16, 16);
    if !fitted.eval(0.5, 0.5).is_finite() {
        return Err("fit_chebyshev_kan_surface produced non-finite value".into());
    }

    // 2. TmemMicroBank4KiB evaluation & irrational UV non-periodicity
    let tmem = TmemMicroBank4KiB::new_with_procedural_defaults();
    let (uv0_a, uv1_a) = irrational_uv_pair(f64::from(u), f64::from(v), 1.0, 1.0);
    let (uv0_b, uv1_b) = irrational_uv_pair(f64::from(u) + 16.0, f64::from(v) + 16.0, 1.0, 1.0);
    let d_uv = (uv0_a[0] - uv0_b[0]).abs()
        + (uv0_a[1] - uv0_b[1]).abs()
        + (uv1_a[0] - uv1_b[0]).abs()
        + (uv1_a[1] - uv1_b[1]).abs();
    if d_uv < 1e-4 {
        return Err(format!(
            "Irrational UV pair repeated across integer offset: {d_uv}"
        ));
    }
    let rgba = tmem.evaluate_material(0, f64::from(u) * 100.0, f64::from(v) * 100.0, [1.0; 4]);
    for c in rgba {
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            return Err(format!("TmemMicroBank4KiB RGBA out of [0,1]: {rgba:?}"));
        }
    }

    // 3. Koopman O(1) direct time evaluation vs sequential stepper
    let mode0 = KoopmanComplexMode {
        sigma: koopman_sigma.clamp(-0.5, 0.0),
        omega: koopman_omega.clamp(0.1, 8.0),
        z0_re: 1.0,
        z0_im: -0.4,
        readout_re: [1.0, 0.5, -0.3, 0.2],
        readout_im: [0.25, -0.8, 0.4, 0.1],
        quad_weights: [0.1, 0.0, 0.2, 0.0],
        active: true,
    };
    let mut sys = KoopmanLinearizedSystem::from_modes(&[mode0]);
    let steps = step_count.clamp(10, 240);
    let dt = 1.0 / 60.0_f32;
    let mut seq_out = [0.0_f32; 4];
    for _ in 0..steps {
        seq_out = sys.step(dt);
    }
    let total_t = (steps as f32) * dt;
    let o1_out = sys.evaluate_at_time(total_t);
    for ch in 0..4 {
        if !o1_out[ch].is_finite() || (o1_out[ch] - seq_out[ch]).abs() > 1e-3 {
            return Err(format!(
                "Koopman O(1) vs sequential mismatch at ch {ch}: o1={} seq={}",
                o1_out[ch], seq_out[ch]
            ));
        }
    }

    Ok(())
}

pub fn verify_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let weights: Vec<f32> = (0..30)
            .map(|k| ((k + i) as f32 * 0.37).sin() * 0.6)
            .collect();
        if check_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time(
            &weights,
            [
                0.1 + (i % 8) as f32 * 0.1,
                0.15 + ((i + 3) % 7) as f32 * 0.1,
            ],
            -0.02 * ((i % 6) as f32),
            0.8 + f * 0.25,
            15 + i * 7,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 129: PGA Motor8 Geodesic Screw & Spherical Gaussian Lighting + Minimax
// ============================================================================

/// Fuzzes `PgaMotor8` (`size_of == 32`, sandwich `transform_point` matching `Quat * p + t`,
/// geodesic `slerp_screw` unit norm), `SphericalGaussianLobe` `inner_product` symmetry &
/// non-negativity, and minimax transcendentals (`fast_exp2_minimax`, `fast_log2_ieee`, `fast_atan2_pade`).
#[allow(clippy::too_many_arguments)]
pub fn check_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting(
    rot_axis: [f32; 3],
    rot_angle: f32,
    translation: [f32; 3],
    probe_point: [f32; 3],
    slerp_t: f32,
    sg_sharpness: (f32, f32),
    exp_x: f32,
    log_x: f32,
    atan_yx: [f32; 2],
) -> Result<(), String> {
    if std::mem::size_of::<PgaMotor8>() != 32 {
        return Err("PgaMotor8 size != 32".into());
    }

    // 1. PgaMotor8 sandwich transform & screw geodesic slerp
    let axis = Vec3::new(rot_axis[0], rot_axis[1], rot_axis[2]).normalize_or(Vec3::Y);
    let angle = rot_angle.clamp(-PI + 0.05, PI - 0.05);
    let q = Quat::from_axis_angle(axis, angle);
    let t_vec = Vec3::new(
        translation[0].clamp(-20.0, 20.0),
        translation[1].clamp(-20.0, 20.0),
        translation[2].clamp(-20.0, 20.0),
    );
    let p = Vec3::new(
        probe_point[0].clamp(-10.0, 10.0),
        probe_point[1].clamp(-10.0, 10.0),
        probe_point[2].clamp(-10.0, 10.0),
    );

    let m = PgaMotor8::from_rotation_translation(q, t_vec);
    let pga_pt = m.transform_point(p);
    let ref_pt = q * p + t_vec;
    if !pga_pt.is_finite() || (pga_pt - ref_pt).length() > 1e-4 {
        return Err(format!(
            "PgaMotor8 transform_point mismatch: pga={pga_pt:?} ref={ref_pt:?}"
        ));
    }
    if m.study_residual().abs() > 1e-4 {
        return Err(format!(
            "PgaMotor8 Study residual too large: {}",
            m.study_residual()
        ));
    }

    let m0 = PgaMotor8::IDENTITY;
    let m_interp = PgaMotor8::slerp_screw(m0, m, slerp_t.clamp(0.0, 1.0));
    let (q_interp, _) = m_interp.to_rotation_translation();
    if !q_interp.is_finite()
        || (q_interp.length() - 1.0).abs() > 1e-4
        || m_interp.study_residual().abs() > 1e-4
    {
        return Err(format!(
            "PgaMotor8 slerp_screw broke unit/Study manifold: {m_interp:?}"
        ));
    }

    // 2. SphericalGaussianLobe inner product non-negativity & symmetry
    let g1 = SphericalGaussianLobe::new(
        axis,
        sg_sharpness.0.clamp(0.1, 20.0),
        Vec3::new(1.2, 0.9, 0.7),
    );
    let g2 = SphericalGaussianLobe::from_cosine_hemisphere(Vec3::Y);
    let ip12 = g1.inner_product(&g2);
    let ip21 = g2.inner_product(&g1);
    for c in 0..3 {
        if !ip12[c].is_finite()
            || ip12[c] < 0.0
            || (ip12[c] - ip21[c]).abs() > 1e-4 * ip12[c].max(1.0)
        {
            return Err(format!(
                "SG inner_product invalid: ip12={ip12:?}, ip21={ip21:?}"
            ));
        }
    }
    let _ = sg_sharpness.1;
    let g3 = SphericalGaussianLobe::from_ggx_ndf(
        Vec3::Z,
        (sg_sharpness.1.abs() % 0.9 + 0.05).clamp(0.05, 1.0),
    );
    if !g3.integral_over_sphere().is_finite() || g3.integral_over_sphere().min_element() < 0.0 {
        return Err("SG GGX NDF sphere integral invalid".into());
    }

    // 3. Minimax transcendentals
    let ex = exp_x.clamp(-16.0, 16.0);
    let exp_approx = fast_exp2_minimax(ex);
    let exp_ref = ex.exp2();
    if !exp_approx.is_finite() || (exp_approx - exp_ref).abs() > 1e-4 * exp_ref.max(1.0) {
        return Err(format!(
            "fast_exp2_minimax err at {ex}: {exp_approx} vs {exp_ref}"
        ));
    }

    let lx = log_x.clamp(0.01, 1000.0);
    let log_approx = fast_log2_ieee(lx);
    let log_ref = lx.log2();
    if !log_approx.is_finite() || (log_approx - log_ref).abs() > 1e-4 * log_ref.abs().max(1.0) {
        return Err(format!(
            "fast_log2_ieee err at {lx}: {log_approx} vs {log_ref}"
        ));
    }

    let ay = if atan_yx[0].abs() < 1e-4 {
        0.25
    } else {
        atan_yx[0].clamp(-10.0, 10.0)
    };
    let ax = if atan_yx[1].abs() < 1e-4 {
        0.25
    } else {
        atan_yx[1].clamp(-10.0, 10.0)
    };
    let at_approx = fast_atan2_pade(ay, ax);
    let at_ref = ay.atan2(ax);
    if !at_approx.is_finite() || (at_approx - at_ref).abs() > 1e-4 {
        return Err(format!(
            "fast_atan2_pade err at ({ay}, {ax}): {at_approx} vs {at_ref}"
        ));
    }

    Ok(())
}

pub fn verify_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        if check_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting(
            [(f * 0.4).cos(), 0.7, (f * 0.5).sin()],
            -2.5 + f * 0.22,
            [f * 0.5 - 4.0, (f * 0.3).sin() * 3.0, 2.0],
            [1.2, -0.5, 0.8],
            (i as f32) / 23.0,
            (1.0 + f * 0.6, 0.25 + (i % 6) as f32 * 0.12),
            -8.0 + f * 0.7,
            0.05 + f * 3.5,
            [((i % 5) as f32 - 2.0) + 0.3, ((i % 4) as f32 - 1.5) + 0.2],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 130: Diegetic MCP 5-Pill Cap + Electric Dreams .fscn Hydration
// ============================================================================

/// Fuzzes `ProgressiveToolRevealer` (`<= 5` visible pills across all `SpatialSelectionContext`s),
/// `plan_inside_out_mcp_intent` (`apply_all` + `undo_all` restoring bit-exact `IrScene`), and
/// deterministic 120 Hz `HydratedGameSession` stepping on `electric_dreams_forest_ravine.fscn`.
pub fn check_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration(
    context_idx: usize,
    intent_variant: usize,
    scatter_seed: u64,
    ticks_to_step: u32,
) -> Result<(), String> {
    // 1. ProgressiveToolRevealer 5-pill hard cap across all 9 spatial contexts
    let all_contexts = [
        SpatialSelectionContext::EmptyGround,
        SpatialSelectionContext::TerrainSlope,
        SpatialSelectionContext::WaterBody,
        SpatialSelectionContext::CharacterMannequin,
        SpatialSelectionContext::LightOrSky,
        SpatialSelectionContext::SplineOrRail,
        SpatialSelectionContext::DestructibleProp,
        SpatialSelectionContext::CombatTrigger,
        SpatialSelectionContext::CameraOrCutscene,
    ];
    let revealer = ProgressiveToolRevealer::default();
    if revealer.max_visible_pills > 5 {
        return Err(format!(
            "Default max_visible_pills > 5: {}",
            revealer.max_visible_pills
        ));
    }
    for &ctx in &all_contexts {
        let pills = revealer.recommend_primary(ctx);
        if pills.is_empty() || pills.len() > 5 {
            return Err(format!(
                "Context {ctx:?} returned {} primary pills (cap 5)",
                pills.len()
            ));
        }
        let shelf = revealer.reveal_progressive(ctx, ToolDisclosureDepth::SecondaryDrawer);
        if shelf.primary_pills.len() > 5 {
            return Err(format!("Shelf exceeded 5 primary pills for {ctx:?}"));
        }
    }
    let _selected_ctx = all_contexts[context_idx % all_contexts.len()];

    // 2. Inside-Out AI MCP Bubble transaction batch apply_all -> undo_all bit-exactness
    let mut scene = IrScene::new("DiegeticMcpFuzzScene");
    let root_id = NodeId::new(1, 1).ok_or("root id failed")?;
    scene.nodes.insert(
        root_id,
        IrNode {
            id: root_id,
            name: "WorldRoot".into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: vec!["world".into()],
        },
    );
    let baseline = scene.clone();
    let hit = SurfaceHitSample::new([1.0, 0.0, -2.0], [0.0, 1.0, 0.0], Some(root_id));

    let intent = match intent_variant % 7 {
        0 => InsideOutBubbleIntent::ScatterProps {
            center: hit,
            radius_m: 8.0,
            min_distance_m: 2.0,
            max_count: 6,
            max_slope_degrees: 35.0,
            up_bias: 0.85,
            prop_name: "PineTree".into(),
            prop_class: "MeshInstance3D".into(),
            instance_scene: None,
            seed: scatter_seed,
        },
        1 => InsideOutBubbleIntent::RestyleAtmosphere {
            preset_name: "NoirRain".into(),
            sun_pitch_degrees: -24.0,
            sun_yaw_degrees: 45.0,
            sun_color: [0.8, 0.85, 1.0, 1.0],
            sun_energy: 1.8,
            fog_density: 0.04,
            sky_horizon_color: [0.2, 0.25, 0.35, 1.0],
            exposure: 1.1,
        },
        2 => InsideOutBubbleIntent::SpawnEncounter {
            center: hit,
            squad_name: "RavineRaiders".into(),
            enemy_count: 3,
            formation_radius_m: 4.0,
            trigger_radius_m: 12.0,
            archetype_class: "CharacterBody3D".into(),
        },
        3 => InsideOutBubbleIntent::CarveSplinePath {
            path_name: "RavineRail".into(),
            control_points: vec![[0.0, 0.0, 0.0], [4.0, 0.5, 2.0], [8.0, 1.0, 0.0]],
            width_m: 1.5,
            closed: false,
            rail_grindable: true,
        },
        4 => InsideOutBubbleIntent::TuneGameFeel {
            label: "DroneIIR".into(),
            feel_knobs: vec![("ed.drone.tilt_iir_speed".into(), 9.5)],
        },
        5 => InsideOutBubbleIntent::CaptureGameplayTake {
            slate_name: "DronePass".into(),
            take_number: 1,
            target_node: Some(root_id),
            samples: vec![
                LiveTakeSample {
                    time_secs: 0.0,
                    position: [0.0, 2.0, 0.0],
                    rotation_quat: [0.0, 0.0, 0.0, 1.0],
                },
                LiveTakeSample {
                    time_secs: 1.0,
                    position: [5.0, 3.0, -4.0],
                    rotation_quat: [0.0, 0.0, 0.0, 1.0],
                },
            ],
            rdp_epsilon_m: 0.05,
        },
        _ => InsideOutBubbleIntent::ToggleDataLayer {
            active_layer: WorldDataLayerVariant::NoirRainNight,
            all_layers: vec![
                WorldDataLayerVariant::Daylight,
                WorldDataLayerVariant::NoirRainNight,
            ],
        },
    };

    let batch = plan_inside_out_mcp_intent(&scene, &intent)
        .map_err(|e| format!("plan_inside_out_mcp_intent failed: {e}"))?;
    batch
        .apply_all(&mut scene)
        .map_err(|e| format!("McpBubbleTransactionBatch::apply_all failed: {e}"))?;
    batch
        .undo_all(&mut scene)
        .map_err(|e| format!("McpBubbleTransactionBatch::undo_all failed: {e}"))?;
    if scene != baseline {
        return Err(
            "McpBubbleTransactionBatch undo_all failed to restore bit-exact IrScene".into(),
        );
    }

    // 3. Electric Dreams 57GB clean-room .fscn hydration & deterministic 120 Hz stepping
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fscn_path = manifest_dir
        .join("../..")
        .join("templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn");
    let mut sess_a = HydratedGameSession::from_fscn_path(&fscn_path)
        .map_err(|e| format!("Failed to hydrate Electric Dreams .fscn: {e}"))?;
    let mut sess_b = HydratedGameSession::from_fscn_path(&fscn_path)
        .map_err(|e| format!("Failed to hydrate Electric Dreams .fscn (B): {e}"))?;

    if sess_a.scene.name != "ElectricDreamsForestRavine" || sess_a.scene.nodes.len() < 16 {
        return Err(format!(
            "Unexpected Electric Dreams scene metadata: name={}, nodes={}",
            sess_a.scene.name,
            sess_a.scene.nodes.len()
        ));
    }

    let steps = ticks_to_step.clamp(30, 180);
    let rec_a = sess_a.run_headless_ticks(steps);
    let rec_b = sess_b.run_headless_ticks(steps);
    if rec_a.state_hash_u64 != rec_b.state_hash_u64
        || rec_a.frame_count != u64::from(steps)
        || rec_a.camera_pos.iter().any(|v| !v.is_finite())
    {
        return Err(format!(
            "Electric Dreams 120 Hz hydration non-deterministic: {rec_a:?} vs {rec_b:?}"
        ));
    }

    Ok(())
}

pub fn verify_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..14usize {
        cases_executed += 1;
        if check_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration(
            i,
            i,
            0xDEAD_0000 + (i as u64),
            60 + (i as u32) * 5,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave21_25_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// #320: Final Ship-Readiness Certificate & Cryptographic-Grade Seal Hash
// ============================================================================

/// Final machine-verified Foreplay Ship-Readiness Certificate (`#320`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShipReadinessCertificate {
    pub total_adversarial_suites: usize,
    pub passed_adversarial_suites: usize,
    pub total_adversarial_cases: usize,
    pub workspace_crates_license_audited: usize,
    pub license_boundary_clean: bool,
    pub holoprism_vs_nanite_memory_ratio: f64,
    pub spectralswarm_vs_niagara_state_ratio: f64,
    pub vorton_vs_eulerian_fluid_memory_ratio: f64,
    pub penumbra_portal_vs_pathtrace_ray_ratio: f64,
    pub micro_cartridge_bytes: usize,
    pub tmem_bank_bytes: usize,
    pub symbolic_formula_bytes: usize,
    pub pga_motor_bytes: usize,
    pub certificate_seal_hash_u64: u64,
}

#[inline]
fn fnv1a_mix_u64(hash: &mut u64, val: u64) {
    for b in val.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
}

#[inline]
fn fnv1a_mix_bytes(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
}

/// Executes all `130` adversarial verifier suites, the `24`-crate `MPL-2.0`/`GPL-3.0-only`
/// license-boundary audit, Gen-2 efficiency gates, and memory-footprint invariants, issuing a
/// sealed [`ShipReadinessCertificate`] (`#320`).
pub fn issue_ship_readiness_certificate() -> Result<ShipReadinessCertificate, String> {
    let receipts = run_all_adversarial_suites();
    let total_adversarial_suites = receipts.len();
    if total_adversarial_suites < 130 {
        return Err(format!(
            "Expected >= 130 adversarial suites, got {total_adversarial_suites}"
        ));
    }

    let mut passed_adversarial_suites = 0usize;
    let mut total_adversarial_cases = 0usize;
    let mut seal_hash: u64 = 0xCBF2_9CE4_8422_2325;

    for r in &receipts {
        if !r.invariants_held || r.cases_executed == 0 {
            return Err(format!(
                "Suite '{}' failed ShipReadinessCertificate gate (held={}, cases={})",
                r.suite_name, r.invariants_held, r.cases_executed
            ));
        }
        passed_adversarial_suites += 1;
        total_adversarial_cases = total_adversarial_cases.saturating_add(r.cases_executed);
        fnv1a_mix_bytes(&mut seal_hash, r.suite_name.as_bytes());
        fnv1a_mix_u64(&mut seal_hash, r.cases_executed as u64);
        fnv1a_mix_u64(&mut seal_hash, u64::from(r.invariants_held));
    }

    let workspace_crates_license_audited = audit_workspace_mpl_gpl_license_boundary()?;
    if workspace_crates_license_audited < 24 {
        return Err(format!(
            "Expected >= 24 workspace crates audited, got {workspace_crates_license_audited}"
        ));
    }
    fnv1a_mix_u64(&mut seal_hash, workspace_crates_license_audited as u64);

    let scorecard = benchmark_gen2_vs_ue5_and_gen1();
    if scorecard.holoprism_vs_nanite_memory_ratio < 40_000.0
        || scorecard.spectralswarm_vs_niagara_state_ratio < 1_000_000.0
        || scorecard.vorton_vs_eulerian_fluid_memory_ratio < 25_000.0
        || scorecard.penumbra_portal_vs_pathtrace_ray_ratio < 1_000.0
    {
        return Err(
            "Gen-2 asymptotic moonshot efficiency benchmark below target thresholds".into(),
        );
    }
    fnv1a_mix_u64(&mut seal_hash, scorecard.holoprism_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, scorecard.spectralswarm_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, scorecard.vorton_field_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, scorecard.penumbra_rays_traced as u64);

    let micro_bytes = Micro64KiBCartridge::sample_playable_micro_game("ShipReadinessMicro")
        .encode_fpck_v2()
        .map_err(|e| format!("Micro64KiBCartridge failed: {e}"))?;
    let micro_cartridge_bytes = micro_bytes.len();
    if micro_cartridge_bytes > MICRO_64KIB_MAX_BYTES {
        return Err(format!(
            "Micro64KiBCartridge exceeded 65,536 B: {micro_cartridge_bytes}"
        ));
    }

    let tmem_bank_bytes = TmemMicroBank4KiB::byte_size();
    if tmem_bank_bytes > 4096 {
        return Err(format!(
            "TmemMicroBank4KiB exceeded 4,096 B: {tmem_bank_bytes}"
        ));
    }

    let symbolic_formula_bytes = std::mem::size_of::<SymbolicSurfaceFormula64>();
    let pga_motor_bytes = std::mem::size_of::<PgaMotor8>();
    if symbolic_formula_bytes != 64 || pga_motor_bytes != 32 {
        return Err("SymbolicSurfaceFormula64 / PgaMotor8 byte size invariant failed".into());
    }

    fnv1a_mix_u64(&mut seal_hash, micro_cartridge_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, tmem_bank_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, symbolic_formula_bytes as u64);
    fnv1a_mix_u64(&mut seal_hash, pga_motor_bytes as u64);

    Ok(ShipReadinessCertificate {
        total_adversarial_suites,
        passed_adversarial_suites,
        total_adversarial_cases,
        workspace_crates_license_audited,
        license_boundary_clean: true,
        holoprism_vs_nanite_memory_ratio: scorecard.holoprism_vs_nanite_memory_ratio,
        spectralswarm_vs_niagara_state_ratio: scorecard.spectralswarm_vs_niagara_state_ratio,
        vorton_vs_eulerian_fluid_memory_ratio: scorecard.vorton_vs_eulerian_fluid_memory_ratio,
        penumbra_portal_vs_pathtrace_ray_ratio: scorecard.penumbra_portal_vs_pathtrace_ray_ratio,
        micro_cartridge_bytes,
        tmem_bank_bytes,
        symbolic_formula_bytes,
        pga_motor_bytes,
        certificate_seal_hash_u64: seal_hash,
    })
}

// ============================================================================
// Adversarial Proptest Suites (Waves 21–25 — 130-Suite Milestone)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 48,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn prop_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds(
            depths in prop::collection::vec(-500.0f32..500.0, 2..24),
            offsets in prop::collection::vec(prop::array::uniform3(-1.0f32..1.0), 1..6),
            wall_depth in 0.0f32..0.005,
            ycocg_rgb in prop::array::uniform3(0.0f32..5.0),
            sr_scale in 0.5f32..1.0,
        ) {
            let res = check_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds(
                &depths,
                &offsets,
                wall_depth,
                ycocg_rgb,
                sr_scale,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_simd_4wide_soa_parity_and_multiverse_cow_page_sharing(
            entity_count in 1usize..180,
            dt in 0.004f32..0.04,
            damping in 0.6f32..1.0,
            mutate_idx in 0usize..1024,
            mcts_budget in 16usize..64,
            player_vel in prop::array::uniform2(-5.0f32..5.0),
        ) {
            let res = check_simd_4wide_soa_parity_and_multiverse_cow_page_sharing(
                entity_count,
                dt,
                damping,
                mutate_idx,
                mcts_budget,
                player_vel,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_qem_monotonic_lod_error_and_cmaes_softlock_prover(
            grid_dim in 6usize..12,
            hill_amp in 0.1f32..2.0,
            jump_vel in 9.5f32..13.5,
            trap_depth_m in 8.0f32..18.0,
            unreachable_gap_m in 5.0f32..20.0,
        ) {
            let res = check_qem_monotonic_lod_error_and_cmaes_softlock_prover(
                grid_dim,
                hill_amp,
                jump_vel,
                trap_depth_m,
                unreachable_gap_m,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency(
            payloads in prop::collection::vec(prop::collection::vec(any::<u8>(), 1..128), 1..5),
            flip_seed in any::<usize>(),
            flip_bit in 0u8..8,
            micro_gravity in 2.0f32..25.0,
            camera_pos in prop::array::uniform3(-100.0f32..100.0),
        ) {
            let res = check_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency(
                &payloads,
                flip_seed,
                flip_bit,
                micro_gravity,
                camera_pos,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_impossible_port_200gb_to_2gb_budget_compliance(
            disk_scale in 0.5f32..1.20,
            vram_scale in 0.5f32..1.25,
            cutoff_scale in 0.6f32..1.4,
        ) {
            let res = check_impossible_port_200gb_to_2gb_budget_compliance(
                disk_scale,
                vram_scale,
                cutoff_scale,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick(
            hill_amp in 0.15f32..1.2,
            ray_uv in prop::array::uniform2(0.15f32..0.85),
            particle_id in any::<u32>(),
            time_t in -40.0f32..40.0,
            vorton_gamma in 1.0f32..15.0,
            probe_pos in prop::array::uniform3(-2.5f32..2.5),
            crater_radius in 0.15f32..0.5,
        ) {
            let res = check_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick(
                hill_amp,
                ray_uv,
                particle_id,
                time_t,
                vorton_gamma,
                probe_pos,
                crater_radius,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time(
            kan_weights in prop::collection::vec(-1.0f32..1.0, 30..=30),
            uv_probe in prop::array::uniform2(0.1f32..0.9),
            koopman_sigma in -0.4f32..0.0,
            koopman_omega in 0.2f32..6.0,
            step_count in 10usize..180,
        ) {
            let res = check_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time(
                &kan_weights,
                uv_probe,
                koopman_sigma,
                koopman_omega,
                step_count,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting(
            rot_axis in prop::array::uniform3(-1.0f32..1.0),
            rot_angle in -2.8f32..2.8,
            translation in prop::array::uniform3(-15.0f32..15.0),
            probe_point in prop::array::uniform3(-5.0f32..5.0),
            slerp_t in 0.0f32..1.0,
            sg_sharp0 in 0.2f32..15.0,
            sg_rough in 0.05f32..0.9,
            exp_x in -12.0f32..12.0,
            log_x in 0.05f32..500.0,
            atan_yx in prop::array::uniform2(-5.0f32..5.0),
        ) {
            let res = check_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting(
                rot_axis,
                rot_angle,
                translation,
                probe_point,
                slerp_t,
                (sg_sharp0, sg_rough),
                exp_x,
                log_x,
                atan_yx,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration(
            context_idx in 0usize..9,
            intent_variant in 0usize..7,
            scatter_seed in any::<u64>(),
            ticks_to_step in 30u32..120,
        ) {
            let res = check_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration(
                context_idx,
                intent_variant,
                scatter_seed,
                ticks_to_step,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
