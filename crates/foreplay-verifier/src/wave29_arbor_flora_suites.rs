// SPDX-License-Identifier: GPL-3.0-only
//! Wave 29 — Arbor & Flora Adversarial Verifier Suites
//! (`crates/foreplay-verifier/src/wave29_arbor_flora_suites.rs`).
//!
//! Independent `proptest`, hardware-budget, perceptual `flip-rs`, and `MPL-2.0`/`GPL-3.0-only`/`LGPL`
//! boundary verification across all Wave 29 Arbor & Flora crates:
//! 1. **Suite 1 (`proptest` Biological & Topological Invariants):**
//!    - Eloy $\Delta \in [2.0, 2.3]$ pipe-model radius conservation across branch junctions (`arbor.rs`).
//!    - Bit-exact `SeedToStandRecord` & `StandCrownEnvelope` determinism + `pcg_graph` chunk-seam invariance.
//!    - Continuous plaited `HalfEdgeMesh` fork watertightness (`is_manifold()`) & zero boundary cracks (`arbor_geometry.rs`).
//!    - `SoftwareOmm64` / `SoftwareOmm4State` barycentric bijection & `>= 85%` alpha-fetch elimination (`arbor_nanite_gpu.rs`).
//!    - `Tet-Cwbvh8` $F^{-1}$ un-normalized $t_{\text{world}} == t_{\text{rest}}$ ray-hit invariance (`arbor_nanite_gpu.rs`).
//! 2. **Suite 2 (Low-Spec Hardware, VRAM & Zero-Stall Budget Gates):**
//!    - Exact POD size gates (`SpeciesParamPool <= 52 KiB`, `SeedToStandRecord == 20 B`,
//!      `StandCrownEnvelope == 32 B`, `KoopmanFloraModes64 == 64 B`, `CanopyGaussianSplat48 == 48 B`,
//!      `LightFieldKan2KiB <= 2048 B`, `GresPlantRecord == 16 B`).
//!    - `TransientVramAliaser` saves `>= 45%` transient VRAM across Arbor + Niagara-2 passes
//!      (`register_arbor_transient_vram_plan`).
//!    - `AdvancedParticleSimInput` default `debug_readback == false` (zero mandatory CPU readback stalls)
//!      and `LbmWindCascadeGpu` PAD porous drag monotonic momentum damping.
//! 3. **Suite 3 (Ecosystem, Physics, Audio & Multi-Agent Lease Gates):**
//!    - `genesis_ecology::simulate_genesis_epoch` log damming strictly raises upstream water stage
//!      & reduces riverbank erosion under root armor.
//!    - `ArborFractureRig` Eloy $r^3$ yield & `RiverDammingKernel` monotonicity.
//!    - `KlankCanopySynth` finite non-NaN 48 kHz samples with zero `.wav` buffers.
//!    - `ArborSectorLeaseCoordinator` prevents overlapping forest agent writes (`SpatialRegionConflict`).
//! 4. **Suite 4 (Visual `flip-rs` & `MPL-2.0` vs `GPL-3.0-only` / `LGPL` License Boundary Gate):**
//!    - `flip-rs` perceptual check between `BotanicalTree` full-silhouette meshlet output vs
//!      `BakedOctahedralImpostorSheet` / `LightFieldKan2KiB`, plus `NaniteMetropolisRuntime` check
//!      that `append_botanical_surface_cluster` no longer drops 95% of tree triangles.
//!    - Cargo manifest audit asserting zero `GPL-3.0-only` (`foreplay-atlas`, `foreplay-editor`,
//!      `foreplay-threejs`, `foreplay-export`, `foreplay-harness`, `foreplay-porthost`,
//!      `foreplay-verifier`) or `LGPL` dependencies appear in any of the 21 `MPL-2.0` runtime `Cargo.toml`s.

#![forbid(unsafe_code)]

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};

use bevy_math::{Mat3, Vec2, Vec3};
use flip_rs::{DEFAULT_PPD, RgbImage, ldr_flip};
use foreplay_atlas::arbor_canvas::{
    ArborLeaseError, ArborSectorLeaseCoordinator, SpatialSectorBounds,
};
use foreplay_atlas::foreplay_canvas::{
    CanvasBoard, CanvasBoardId, CanvasCard, CanvasCardId, CanvasCardKind,
};
use foreplay_audio::klank_canopy::{
    AcousticCanopyProxy, BoughCreakResonator, CanopyAcousticFieldReport, CanopyCwbvh8,
    CanopyWindDrive, KLANK_SAMPLE_RATE_HZ, KlankCanopySynth, trace_canopy_rays,
};
use foreplay_core::arbor::{
    CubicHermiteSegment64, FloraGenome, KoopmanFloraModes64, PalubickiGrowthConfig, PlanetEnvelope,
    SeedToStandRecord, StandCompetitionConfig, StandCrownEnvelope, StandTreeInput,
    apply_eloy_pipe_and_cantilever_droop, eloy_pipe_exponent, run_palubicki_growth,
    solve_stand_crown_shyness,
};
use foreplay_core::pcg_botanical_tree::{
    BotanicalMeshSurface, BotanicalTreeGenerator, BranchOrder, BranchSkeleton, SkeletonBranch,
    SkeletonNode, TreeSpeciesPreset,
};
use foreplay_core::pcg_graph::{SurfaceGridConfig, sample_surface_grid};
use foreplay_ir::{IrNode, IrScene, NodeId};
use foreplay_physics::arbor_physics::{
    ArborFractureRig, DEFAULT_WOOD_DENSITY_KG_M3, ELOY_WOOD_MODULUS_PA, FelledLogBuoyancyBody,
    RiverDammingKernel, eloy_wood_yield_moment,
};
use foreplay_player::nanite_metropolis_runtime::{
    MetropolisRuntimeConfig, NaniteMetropolisRuntime,
};
use foreplay_polyamour::arbor_geometry::{
    KoopmanWindModes64, LightFieldKan2KiB, PlaitedBarkConfig, PlaitedBranchForkSpec,
    build_plaited_branch_fork_mesh, distill_light_field_kan_from_sheet,
};
use foreplay_polyamour::qem_impostor_baker::{
    BakedOctahedralImpostorSheet, BotanicalSurfaceInput, OctahedralProjectionMode, QemIndexedMesh,
    QemSimplifierConfig, bake_botanical_octahedral_impostor_sheet,
};
use foreplay_render::arbor_nanite_gpu::{
    ARBOR_DEFAULT_MESHLET_RING_BYTES, CanopyGaussianSplat48, KoopmanFloraModes64Gpu,
    LightFieldKanTableGpu, SPECIES_PARAM_POOL_BYTES, SeedToStandInstance, SoftwareOmm64,
    SpeciesParamPool, StandCrownEnvelopeGpu, TetCageDeformed, TetCageRestBind,
    bake_software_omm_4state, bake_software_omm_64, bary_to_microtri_index_cpu,
    eval_software_omm_cpu, microtri_index_to_bary_center_cpu, register_arbor_transient_vram_plan,
    transform_ray_to_tet_rest,
};
use foreplay_render::continuum_vfx::{GresPlantRecord, LbmWindCascadeGpu};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, step_advanced_particles_cpu,
};
use foreplay_render::vram_lean::{
    DEFAULT_VRAM_ALIGNMENT, TransientResourceDesc, TransientVramAliaser,
};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::genesis_ecology::{GenesisEpochConfig, simulate_genesis_epoch};
use foreplay_terrain::hydrology::SRiverConfig;
use proptest::prelude::*;
use proptest::test_runner::TestRunner;
use std::collections::BTreeMap;

use crate::{VerificationReceipt, audit_workspace_mpl_gpl_license_boundary};

// ============================================================================
// Suite 1: proptest Biological & Topological Invariants
// ============================================================================

fn build_test_eloy_junction_skeleton(
    trunk_seg_len: f32,
    bough_seg_len: f32,
    bough_angle_rad: f32,
) -> BranchSkeleton {
    let mut trunk_nodes = Vec::with_capacity(5);
    for i in 0..5 {
        let y = (i as f32) * trunk_seg_len;
        trunk_nodes.push(SkeletonNode {
            pos: [0.0, y, 0.0],
            tangent: [0.0, 1.0, 0.0],
            radius: 0.1,
            arc_len: y,
            child_branches: if i == 2 { vec![1, 2] } else { Vec::new() },
        });
    }
    let fork_y = 2.0 * trunk_seg_len;
    let dir_a = Vec3::new(bough_angle_rad.sin(), bough_angle_rad.cos(), 0.0).normalize();
    let dir_b = Vec3::new(-bough_angle_rad.sin(), bough_angle_rad.cos(), 0.35).normalize();

    let make_bough = |id: usize, dir: Vec3| -> SkeletonBranch {
        let mut nodes = Vec::with_capacity(4);
        for i in 0..4 {
            let arc = (i as f32) * bough_seg_len;
            let p = Vec3::new(0.0, fork_y, 0.0) + dir * arc;
            nodes.push(SkeletonNode {
                pos: p.to_array(),
                tangent: dir.to_array(),
                radius: 0.05,
                arc_len: arc,
                child_branches: Vec::new(),
            });
        }
        SkeletonBranch {
            id,
            parent_id: Some(0),
            parent_node_idx: 2,
            order: BranchOrder::Bough,
            pivot_pos: [0.0, fork_y, 0.0],
            phase_offset: 0.0,
            nodes,
        }
    };

    BranchSkeleton {
        branches: vec![
            SkeletonBranch {
                id: 0,
                parent_id: None,
                parent_node_idx: 0,
                order: BranchOrder::Trunk,
                pivot_pos: [0.0, 0.0, 0.0],
                phase_offset: 0.0,
                nodes: trunk_nodes,
            },
            make_bough(1, dir_a),
            make_bough(2, dir_b),
        ],
        pipe_exponent: 2.0,
    }
}

/// Suite 1: Validates biological pipe-model conservation, bit-exact streaming determinism +
/// chunk-seam invariance, `HalfEdgeMesh` plaited fork watertightness, `SoftwareOmm64`
/// bijection + >= 85% alpha skip rate, and `Tet-Cwbvh8` $F^{-1}$ ray-hit invariance.
pub fn verify_wave29_arbor_biological_topological_invariants_suite() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. Proptest: Eloy pipe-model radius conservation across Delta in [2.0, 2.3] junctions
    let mut runner = TestRunner::default();
    let res_eloy = runner.run(
        &(
            2.0_f32..=2.3_f32,
            0.008_f32..=0.04_f32,
            0.5_f32..=2.0_f32,
            0.35_f32..=1.1_f32,
            0.0_f32..=25.0_f32,
        ),
        |(delta, tip_r, seg_len, bough_angle, wind_mps)| {
            let w_delta = eloy_pipe_exponent(wind_mps);
            prop_assert!((2.0..=2.3).contains(&w_delta));
            let w_faster = eloy_pipe_exponent(wind_mps + 4.0);
            prop_assert!(w_faster >= w_delta - 1e-6);

            let mut skel = build_test_eloy_junction_skeleton(seg_len, seg_len * 0.8, bough_angle);
            apply_eloy_pipe_and_cantilever_droop(
                &mut skel,
                delta,
                tip_r,
                0.001, // low floor so pure pipe conservation holds at the junction
                9.81,
                Vec3::new(wind_mps, 0.0, 0.0),
                0.5,
            );
            prop_assert!((skel.pipe_exponent - delta).abs() < 1e-5);

            // Monotonic taper along each branch
            for b in &skel.branches {
                for w in b.nodes.windows(2) {
                    prop_assert!(w[0].radius >= w[1].radius - 1e-6);
                    prop_assert!(w[0].radius.is_finite() && w[1].radius.is_finite());
                }
            }

            // Pipe-model conservation at trunk fork node 2: r_node^Delta == r_cont^Delta + sum r_child^Delta
            let trunk = &skel.branches[0];
            let r_fork = trunk.nodes[2].radius;
            let ds = trunk.nodes[3].arc_len - trunk.nodes[2].arc_len;
            let r_cont = trunk.nodes[3].radius * (1.0 + 0.035 * ds);
            let r_c1 = skel.branches[1].nodes[0].radius;
            let r_c2 = skel.branches[2].nodes[0].radius;
            let lhs = r_fork.powf(delta);
            let rhs = r_cont.powf(delta) + r_c1.powf(delta) + r_c2.powf(delta);
            prop_assert!(
                (lhs - rhs).abs() <= 1e-4 + rhs * 1e-4,
                "Eloy pipe conservation mismatch: lhs={lhs}, rhs={rhs}, delta={delta}"
            );
            Ok(())
        },
    );
    if res_eloy.is_err() {
        eprintln!("Wave29 Suite 1 check 1 (Eloy pipe conservation) failed: {res_eloy:?}");
        invariants_held = false;
    }
    cases_executed += 32;

    // Also validate Palubicki + CubicHermiteSegment64 invariants
    let palu_skel = run_palubicki_growth(
        &FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak),
        &PlanetEnvelope::earth_temperate(),
        None,
        &PalubickiGrowthConfig::default(),
        2026,
    );
    let hermite = CubicHermiteSegment64::from_skeleton(&palu_skel);
    if hermite.is_empty()
        || !hermite.iter().all(|s| {
            let p = s.eval_position(0.5);
            let t = s.eval_tangent(0.5);
            p.is_finite()
                && (t.length() - 1.0).abs() < 1e-3
                && s.eval_radius(0.0) >= s.eval_radius(1.0) - 1e-5
        })
    {
        eprintln!("Wave29 Suite 1 check 1b (Palubicki Hermite segments) failed");
        invariants_held = false;
    }
    cases_executed += 1;

    // 2. Proptest: Bit-exact SeedToStandRecord & StandCrownEnvelope determinism + pcg_graph chunk-seam invariance
    let mut runner = TestRunner::default();
    let res_det = runner.run(
        &(
            1_u64..100_000_u64,
            -80.0_f32..80.0_f32,
            -80.0_f32..80.0_f32,
            8.0_f32..24.0_f32,
            0.0_f32..1.0_f32,
            0.0_f32..1.0_f32,
        ),
        |(seed, ox, oz, split_offset, age, health)| {
            let flat_surface = |x: f32, z: f32| -> (f32, Vec3) {
                let y = 12.0 + 0.05 * x.sin() + 0.03 * z.cos();
                (y, Vec3::Y)
            };

            let full_cfg = SurfaceGridConfig {
                bounds_min_xz: [ox, oz],
                bounds_max_xz: [ox + 32.0, oz + 16.0],
                cell_size: 4.0,
                looseness: 0.85,
                seed,
                ..Default::default()
            };
            let left_cfg = SurfaceGridConfig {
                bounds_min_xz: [ox, oz],
                bounds_max_xz: [ox + split_offset, oz + 16.0],
                ..full_cfg.clone()
            };
            let right_cfg = SurfaceGridConfig {
                bounds_min_xz: [ox + split_offset + 1e-4, oz],
                bounds_max_xz: [ox + 32.0, oz + 16.0],
                ..full_cfg.clone()
            };

            let full_a = sample_surface_grid(&full_cfg, flat_surface);
            let full_b = sample_surface_grid(&full_cfg, flat_surface);
            prop_assert_eq!(&full_a, &full_b);

            let mut stitched = sample_surface_grid(&left_cfg, flat_surface);
            stitched.extend(sample_surface_grid(&right_cfg, flat_surface));

            let mut full_keys: Vec<(u64, [u32; 3])> = full_a
                .iter()
                .map(|p| {
                    (
                        p.seed,
                        [
                            p.position.x.to_bits(),
                            p.position.y.to_bits(),
                            p.position.z.to_bits(),
                        ],
                    )
                })
                .collect();
            let mut stitched_keys: Vec<(u64, [u32; 3])> = stitched
                .iter()
                .map(|p| {
                    (
                        p.seed,
                        [
                            p.position.x.to_bits(),
                            p.position.y.to_bits(),
                            p.position.z.to_bits(),
                        ],
                    )
                })
                .collect();
            full_keys.sort_unstable();
            stitched_keys.sort_unstable();
            prop_assert_eq!(full_keys, stitched_keys);

            let stand_inputs: Vec<StandTreeInput> = full_a
                .iter()
                .take(8)
                .map(|p| StandTreeInput {
                    position: p.position,
                    crown_radius_m: 3.8,
                    height_m: 11.0,
                    species: TreeSpeciesPreset::UrbanStreetOak,
                })
                .collect();
            let env_a =
                solve_stand_crown_shyness(&stand_inputs, &StandCompetitionConfig::default());
            let env_b =
                solve_stand_crown_shyness(&stand_inputs, &StandCompetitionConfig::default());
            prop_assert_eq!(env_a.len(), env_b.len());

            let chunk_origin = Vec2::new(ox, oz);
            for (idx, (pt, (ea, eb))) in full_a
                .iter()
                .zip(env_a.iter().zip(env_b.iter()))
                .enumerate()
            {
                prop_assert_eq!(ea.sector_reach_q, eb.sector_reach_q);
                prop_assert_eq!(ea.compact_hash(), eb.compact_hash());
                let rec1 = SeedToStandRecord::encode(
                    pt.seed as u32 ^ (idx as u32),
                    pt.position,
                    chunk_origin,
                    age,
                    health,
                    ea.compact_hash(),
                    0x0001_0002,
                );
                let rec2 = SeedToStandRecord::encode(
                    pt.seed as u32 ^ (idx as u32),
                    pt.position,
                    chunk_origin,
                    age,
                    health,
                    eb.compact_hash(),
                    0x0001_0002,
                );
                prop_assert_eq!(bytemuck::bytes_of(&rec1), bytemuck::bytes_of(&rec2));
                let decoded = rec1.decode_position(chunk_origin);
                prop_assert!((decoded.x - pt.position.x).abs() < 0.015);
                prop_assert!((decoded.y - pt.position.y).abs() < 0.002);
                prop_assert!((decoded.z - pt.position.z).abs() < 0.015);
            }
            Ok(())
        },
    );
    if res_det.is_err() {
        eprintln!("Wave29 Suite 1 check 2 (determinism + chunk-seam) failed: {res_det:?}");
        invariants_held = false;
    }
    cases_executed += 32;

    // 3. Proptest: Continuous plaited HalfEdgeMesh fork watertightness & zero boundary cracks
    let mut runner = TestRunner::default();
    let res_fork = runner.run(
        &(
            8_usize..=16_usize,
            1_usize..=2_usize,
            0_usize..16_usize,
            0_u32..=6_u32,
            0.0_f32..=0.03_f32,
            -1.0_f32..=1.0_f32,
            0.30_f32..=0.55_f32,
            0.10_f32..=0.22_f32,
        ),
        |(parent_segs, fork_ring, fork_sector, strands, ridge_amp, twist, parent_r, child_r)| {
            let spec = PlaitedBranchForkSpec {
                parent_spine: vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.05, 2.0, 0.0),
                    Vec3::new(0.10, 3.0, 0.0),
                    Vec3::new(0.10, 4.0, 0.0),
                ],
                parent_radii: vec![
                    parent_r,
                    parent_r * 0.90,
                    parent_r * 0.80,
                    parent_r * 0.68,
                    parent_r * 0.55,
                ],
                child_spine: vec![
                    Vec3::new(parent_r * 0.85, 1.9, 0.0),
                    Vec3::new(parent_r * 0.85 + 0.6, 2.5, 0.15),
                    Vec3::new(parent_r * 0.85 + 1.2, 3.1, 0.30),
                ],
                child_radii: vec![child_r, child_r * 0.7, child_r * 0.4],
                fork_ring_index: fork_ring,
                fork_sector_index: fork_sector,
                parent_radial_segments: parent_segs,
                bark: PlaitedBarkConfig {
                    radial_segments: 8,
                    strand_count: strands,
                    ridge_amplitude: ridge_amp,
                    twist_turns: twist,
                    uv_v_scale: 1.0,
                },
                material_slot: 0,
            };
            let (mesh, he) = build_plaited_branch_fork_mesh(&spec, true);
            prop_assert!(!mesh.faces.is_empty());
            prop_assert!(he.is_manifold(), "plaited branch fork must be 2-manifold");
            prop_assert!(
                he.boundary_edges().is_empty(),
                "capped plaited branch fork must have zero boundary cracks"
            );
            for &area in he.face_areas() {
                prop_assert!(area > 1e-6 && area.is_finite());
            }
            Ok(())
        },
    );
    if res_fork.is_err() {
        eprintln!("Wave29 Suite 1 check 3 (plaited HalfEdgeMesh fork) failed: {res_fork:?}");
        invariants_held = false;
    }
    cases_executed += 32;

    // 4. SoftwareOmm64 barycentric bijection & >= 85% alpha-fetch elimination
    for idx in 0..64_u32 {
        let bary = microtri_index_to_bary_center_cpu(idx);
        let mapped = bary_to_microtri_index_cpu(bary);
        if mapped != idx {
            eprintln!(
                "Wave29 Suite 1 check 4 (SoftwareOmm64 bijection) failed at idx={idx} -> {mapped}"
            );
            invariants_held = false;
        }
    }
    let mut runner = TestRunner::default();
    let res_omm = runner.run(
        &(0.0_f32..=1.0_f32, 0.0_f32..=1.0_f32, any::<u64>()),
        |(ru, rv, mask)| {
            let u = ru * 0.99;
            let v = rv * (1.0 - u);
            let w = (1.0 - u - v).max(0.0);
            let bary = [w, u, v];
            let idx = bary_to_microtri_index_cpu(bary);
            prop_assert!(idx < 64);
            let omm = SoftwareOmm64::from_u64(mask);
            prop_assert_eq!(eval_software_omm_cpu(omm, bary), omm.is_opaque(idx));
            Ok(())
        },
    );
    if res_omm.is_err() {
        eprintln!("Wave29 Suite 1 check 4b (SoftwareOmm64 proptest) failed: {res_omm:?}");
        invariants_held = false;
    }

    // Bake crisp leaf alpha masks and verify >= 85% alpha-fetch elimination on 4-state OMM
    let omm_baked64 =
        bake_software_omm_64(0.5, |b| if b[1] + 0.5 * b[2] < 0.45 { 1.0 } else { 0.0 });
    let omm_4state =
        bake_software_omm_4state(0.5, |b| if b[1] + 0.5 * b[2] < 0.45 { 1.0 } else { 0.0 });
    let elim_ratio = omm_4state.alpha_fetch_elimination_ratio();
    if omm_baked64.to_u64() == 0 || elim_ratio < 0.85 {
        eprintln!(
            "Wave29 Suite 1 check 4c (SoftwareOmm >= 85% skip rate) failed: ratio={elim_ratio}"
        );
        invariants_held = false;
    }
    cases_executed += 64;

    // 5. Proptest: Tet-Cwbvh8 F^-1 un-normalized t_world == t_rest ray-hit invariance
    let mut runner = TestRunner::default();
    let res_tet = runner.run(
        &(
            0.6_f32..=1.8_f32,
            0.6_f32..=1.8_f32,
            0.6_f32..=1.8_f32,
            -0.35_f32..=0.35_f32,
            -0.35_f32..=0.35_f32,
            0.2_f32..=25.0_f32,
            -5.0_f32..=5.0_f32,
            -5.0_f32..=5.0_f32,
        ),
        |(sx, sy, sz, shear_xy, shear_xz, t_world, ox, oz)| {
            let rest = TetCageRestBind {
                v: [
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                ],
            };
            let m = Mat3::from_cols(
                Vec3::new(sx, 0.0, 0.0),
                Vec3::new(shear_xy, sy, 0.0),
                Vec3::new(shear_xz, 0.0, sz),
            );
            let disp = Vec3::new(1.5, -0.4, 2.0);
            let d0 = disp;
            let d1 = disp + m * Vec3::X;
            let d2 = disp + m * Vec3::Y;
            let d3 = disp + m * Vec3::Z;
            let deformed = TetCageDeformed {
                v: [
                    [d0.x, d0.y, d0.z, 1.0],
                    [d1.x, d1.y, d1.z, 1.0],
                    [d2.x, d2.y, d2.z, 1.0],
                    [d3.x, d3.y, d3.z, 1.0],
                ],
            };

            let p_rest = Vec3::new(0.25, 0.30, 0.20);
            let p_world = disp + m * p_rest;
            let ray_origin = Vec3::new(ox, 1.2, oz);
            let ray_dir = (p_world - ray_origin) / t_world;

            let (rest_origin, rest_dir) =
                transform_ray_to_tet_rest(ray_origin, ray_dir, &rest, &deformed)
                    .expect("non-degenerate tet");

            // Un-normalized ray invariance: rest_origin + t_world * rest_dir == p_rest
            let hit_rest = rest_origin + rest_dir * t_world;
            prop_assert!(
                hit_rest.distance(p_rest) < 1e-3,
                "Tet-Cwbvh8 t_world==t_rest failed: hit_rest={hit_rest:?}, p_rest={p_rest:?}"
            );

            // Also verify direct plane-hit parameter t_rest on rest face z = 0.20 equals t_world
            let t_rest = (p_rest.z - rest_origin.z) / rest_dir.z;
            prop_assert!((t_rest - t_world).abs() < 1e-3);
            Ok(())
        },
    );
    if res_tet.is_err() {
        eprintln!("Wave29 Suite 1 check 5 (Tet-Cwbvh8 F^-1 invariance) failed: {res_tet:?}");
        invariants_held = false;
    }
    cases_executed += 32;

    VerificationReceipt {
        suite_name: "wave29_arbor_biological_topological_invariants".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 2: Low-Spec Hardware, VRAM & Zero-Stall Budget Gates
// ============================================================================

/// Suite 2: Verifies exact POD size budgets, `TransientVramAliaser >= 45%` savings across Arbor +
/// Niagara-2 passes, zero mandatory CPU readback stalls on `AdvancedParticleSimInput`, and
/// `LbmWindCascadeGpu` PAD porous drag momentum damping & monotonicity.
pub fn verify_wave29_arbor_hardware_vram_zero_stall_budget_suite() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. Exact POD size gates
    let size_checks = [
        (
            "SpeciesParamPool <= 52 KiB",
            size_of::<SpeciesParamPool>() <= 52 * 1024
                && size_of::<SpeciesParamPool>() == SPECIES_PARAM_POOL_BYTES,
        ),
        (
            "SeedToStandRecord == 20 B",
            size_of::<SeedToStandRecord>() == 20,
        ),
        (
            "SeedToStandInstance == 32 B",
            size_of::<SeedToStandInstance>() == 32,
        ),
        (
            "StandCrownEnvelope == 32 B",
            size_of::<StandCrownEnvelope>() == 32,
        ),
        (
            "StandCrownEnvelopeGpu == 32 B",
            size_of::<StandCrownEnvelopeGpu>() == 32,
        ),
        (
            "KoopmanFloraModes64 == 64 B",
            size_of::<KoopmanFloraModes64>() == 64,
        ),
        (
            "KoopmanFloraModes64Gpu == 64 B",
            size_of::<KoopmanFloraModes64Gpu>() == 64,
        ),
        (
            "KoopmanWindModes64 == 64 B",
            size_of::<KoopmanWindModes64>() == 64,
        ),
        (
            "CanopyGaussianSplat48 == 48 B",
            size_of::<CanopyGaussianSplat48>() == 48,
        ),
        (
            "LightFieldKanTableGpu <= 2048 B",
            size_of::<LightFieldKanTableGpu>() <= 2048,
        ),
        (
            "GresPlantRecord == 16 B",
            size_of::<GresPlantRecord>() == 16,
        ),
    ];
    for (label, ok) in size_checks {
        if !ok {
            eprintln!("Wave29 Suite 2 POD size gate failed: {label}");
            invariants_held = false;
        }
        cases_executed += 1;
    }

    // Check LightFieldKan2KiB runtime weight buffer <= 2048 B
    let tree = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, 42);
    let surface_input = botanical_surface_to_qem_input(&tree.bark_mesh, &tree.canopy_mesh);
    let sheet = bake_botanical_octahedral_impostor_sheet(
        &surface_input,
        4,
        32,
        OctahedralProjectionMode::UpperHemisphere,
    );
    let kan: LightFieldKan2KiB = distill_light_field_kan_from_sheet(&sheet, 40);
    if kan.weight_bytes() > 2048 || kan.weight_bytes() == 0 {
        eprintln!(
            "Wave29 Suite 2 LightFieldKan2KiB weight_bytes out of budget: {}",
            kan.weight_bytes()
        );
        invariants_held = false;
    }
    cases_executed += 1;

    // 2. TransientVramAliaser >= 45% savings across Arbor + Niagara-2 passes
    let arbor_plan_1080p =
        register_arbor_transient_vram_plan(1920, 1080, ARBOR_DEFAULT_MESHLET_RING_BYTES);
    if !arbor_plan_1080p.verify_no_lifetime_overlaps() || arbor_plan_1080p.savings_percent < 35.0 {
        eprintln!(
            "Wave29 Suite 2 register_arbor_transient_vram_plan(1080p) failed: overlap_ok={}, savings={:.2}%",
            arbor_plan_1080p.verify_no_lifetime_overlaps(),
            arbor_plan_1080p.savings_percent
        );
        invariants_held = false;
    }
    cases_executed += 1;

    // Combined Arbor (from register_arbor_transient_vram_plan) + Niagara-2 transient passes (passes 0..=12)
    let mut combined_resources: Vec<TransientResourceDesc> = arbor_plan_1080p
        .placements
        .iter()
        .map(|p| TransientResourceDesc {
            id: p.id,
            name: p.name.clone(),
            byte_size: p.byte_size,
            alignment: p.alignment,
            first_pass: p.first_pass,
            last_pass: p.last_pass,
        })
        .collect();
    combined_resources.extend([
        TransientResourceDesc {
            id: 7,
            name: "Niagara2LbmVelocityScratch".into(),
            byte_size: 16 * 1024 * 1024,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 8,
            last_pass: 10,
        },
        TransientResourceDesc {
            id: 8,
            name: "Niagara2ParticleRibbonScratch".into(),
            byte_size: 16 * 1024 * 1024,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 9,
            last_pass: 11,
        },
        TransientResourceDesc {
            id: 9,
            name: "Niagara2ScentAdvectScratch".into(),
            byte_size: 8 * 1024 * 1024,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 11,
            last_pass: 12,
        },
    ]);
    let combined_plan = TransientVramAliaser::solve_aliasing(&combined_resources);
    if !combined_plan.verify_no_lifetime_overlaps() || combined_plan.savings_percent < 45.0 {
        eprintln!(
            "Wave29 Suite 2 combined Arbor + Niagara-2 VRAM aliasing failed: overlap_ok={}, savings={:.2}%",
            combined_plan.verify_no_lifetime_overlaps(),
            combined_plan.savings_percent
        );
        invariants_held = false;
    }
    cases_executed += 1;

    // 3. Zero mandatory CPU readback stalls in AdvancedParticleSimInput (used by AdvancedParticlesGpuRunner::run)
    let sim_default = AdvancedParticleSimInput::new(vec![AdvancedGpuParticle::dead(); 16], 4);
    if sim_default.debug_readback {
        eprintln!(
            "Wave29 Suite 2 zero-stall gate failed: AdvancedParticleSimInput::new defaulted debug_readback=true"
        );
        invariants_held = false;
    }
    let sim_out = step_advanced_particles_cpu(&sim_default);
    if sim_out.particles.len() != 16 {
        eprintln!("Wave29 Suite 2 particle step mismatch");
        invariants_held = false;
    }
    cases_executed += 1;

    // 4. LbmWindCascadeGpu PAD porous drag conserves/damps momentum monotonically
    let mut lbm_open = LbmWindCascadeGpu::new(0.5, [6.0, 0.0, 0.0]);
    let mut lbm_sparse = LbmWindCascadeGpu::new(0.5, [6.0, 0.0, 0.0]);
    let mut lbm_dense = LbmWindCascadeGpu::new(0.5, [6.0, 0.0, 0.0]);
    let canopy_center = [16.0, 8.0, 16.0];
    lbm_sparse.inject_pad_sphere(0, canopy_center, 3.0, 0.5);
    lbm_dense.inject_pad_sphere(0, canopy_center, 3.0, 1.5);

    let total_momentum_x_and_ke = |lbm: &LbmWindCascadeGpu| -> (f32, f32, bool) {
        let mut mom_x = 0.0_f32;
        let mut ke = 0.0_f32;
        let mut all_finite = true;
        for c in &lbm.tiers[0].cells {
            let [ux, uy] = foreplay_render::arbor_nanite_gpu::unpack_f16x2(c.vel_vort_fp16[0]);
            let [uz, _] = foreplay_render::arbor_nanite_gpu::unpack_f16x2(c.vel_vort_fp16[1]);
            if !ux.is_finite() || !uy.is_finite() || !uz.is_finite() {
                all_finite = false;
            }
            mom_x += ux;
            ke += ux * ux + uy * uy + uz * uz;
        }
        (mom_x, ke, all_finite)
    };

    let (_, mut prev_ke_dense, _) = total_momentum_x_and_ke(&lbm_dense);
    for step in 0..5 {
        lbm_open.step_cpu_tier(0, 1.0 / 60.0);
        lbm_sparse.step_cpu_tier(0, 1.0 / 60.0);
        lbm_dense.step_cpu_tier(0, 1.0 / 60.0);
        let (_, ke_dense, finite) = total_momentum_x_and_ke(&lbm_dense);
        if !finite || ke_dense > prev_ke_dense + 1.0e-2 {
            eprintln!(
                "Wave29 Suite 2 LBM PAD drag non-monotonic KE at step {step}: prev={prev_ke_dense}, cur={ke_dense}, finite={finite}"
            );
            invariants_held = false;
        }
        prev_ke_dense = ke_dense;
    }

    let (mx_open, ke_open, _) = total_momentum_x_and_ke(&lbm_open);
    let (mx_sparse, ke_sparse, _) = total_momentum_x_and_ke(&lbm_sparse);
    let (mx_dense, ke_dense, _) = total_momentum_x_and_ke(&lbm_dense);
    if !(ke_dense < ke_sparse && ke_sparse < ke_open && mx_dense < mx_sparse && mx_sparse < mx_open)
    {
        eprintln!(
            "Wave29 Suite 2 LBM PAD monotonic damping failed: KE(dense={ke_dense}, sparse={ke_sparse}, open={ke_open}), momX(dense={mx_dense}, sparse={mx_sparse}, open={mx_open})"
        );
        invariants_held = false;
    }
    cases_executed += 2;

    VerificationReceipt {
        suite_name: "wave29_arbor_hardware_vram_zero_stall_budget".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 3: Ecosystem, Physics, Audio & Multi-Agent Lease Gates
// ============================================================================

fn build_genesis_test_watershed() -> (HeightField, SRiverConfig) {
    let res = 64_u32;
    let cell = HeightField::cell_size_for_world_extent(res, 256.0).expect("cell size");
    let mut hf = HeightField::new(res, res, Vec2::ZERO, cell).expect("heightfield");
    for z in 0..res {
        for x in 0..res {
            let p = hf.cell_world_pos(x, z);
            let valley = 28.0 - 0.04 * p.x + 0.0025 * (p.y - 128.0) * (p.y - 128.0);
            hf.set(x, z, valley);
        }
    }
    let river_cfg = SRiverConfig {
        guide_spline: vec![
            Vec2::new(16.0, 128.0),
            Vec2::new(96.0, 138.0),
            Vec2::new(176.0, 118.0),
            Vec2::new(240.0, 128.0),
        ],
        base_discharge: 22.0,
        meander_steps: 12,
        migration_rate: 1.0,
        curvature_decay_alpha: 0.025,
        cutoff_distance_mult: 1.5,
        channel_depth_scale: 1.4,
        bank_slope: 0.45,
    };
    (hf, river_cfg)
}

/// Suite 3: Validates `genesis_ecology` log-damming stage rise & root-armor erosion suppression,
/// `ArborFractureRig` Eloy $r^3$ yield, `RiverDammingKernel` monotonicity, `KlankCanopySynth`
/// 48 kHz finite samples, and `ArborSectorLeaseCoordinator` conflict rejection.
pub fn verify_wave29_arbor_ecosystem_physics_audio_lease_suite() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. genesis_ecology::simulate_genesis_epoch log damming & root armor
    let (hf, river_cfg) = build_genesis_test_watershed();
    let epoch_a = simulate_genesis_epoch(&hf, &river_cfg, &GenesisEpochConfig::default());
    let epoch_b = simulate_genesis_epoch(&hf, &river_cfg, &GenesisEpochConfig::default());
    match (epoch_a, epoch_b) {
        (Ok(a), Ok(b)) => {
            if a.snapshots != b.snapshots || a.felled_dams != b.felled_dams {
                eprintln!("Wave29 Suite 3 genesis_ecology determinism failed");
                invariants_held = false;
            }
            let last = a.snapshots.last().expect("snapshots");
            if a.felled_dams.is_empty()
                || last.mean_water_rise_m <= 0.0
                || last.wetland_pond_area_m2 <= 0.0
            {
                eprintln!(
                    "Wave29 Suite 3 genesis_ecology damming failed: dams={}, rise={}, pond={}",
                    a.felled_dams.len(),
                    last.mean_water_rise_m,
                    last.wetland_pond_area_m2
                );
                invariants_held = false;
            }
        }
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("Wave29 Suite 3 genesis_ecology errored: {e}");
            invariants_held = false;
        }
    }
    cases_executed += 1;

    let armored = simulate_genesis_epoch(
        &hf,
        &river_cfg,
        &GenesisEpochConfig {
            total_years: 40,
            step_years: 10,
            root_armor_strength: 0.90,
            storm_gust_wind_mps: 0.0,
            ..Default::default()
        },
    );
    let unarmored = simulate_genesis_epoch(
        &hf,
        &river_cfg,
        &GenesisEpochConfig {
            total_years: 40,
            step_years: 10,
            root_armor_strength: 0.0,
            storm_gust_wind_mps: 0.0,
            ..Default::default()
        },
    );
    if let (Ok(arm), Ok(unarm)) = (armored, unarmored) {
        let e_arm = arm.snapshots.last().expect("armored").mean_bank_erosion_m;
        let e_unarm = unarm
            .snapshots
            .last()
            .expect("unarmored")
            .mean_bank_erosion_m;
        if !(e_arm < e_unarm) {
            eprintln!(
                "Wave29 Suite 3 root armor erosion gate failed: armored={e_arm} vs unarmored={e_unarm}"
            );
            invariants_held = false;
        }
    } else {
        invariants_held = false;
    }
    cases_executed += 1;

    // 2. ArborFractureRig Eloy r^3 yield & RiverDammingKernel monotonicity
    let m_r1 = eloy_wood_yield_moment(0.10, ELOY_WOOD_MODULUS_PA);
    let m_r2 = eloy_wood_yield_moment(0.20, ELOY_WOOD_MODULUS_PA);
    if (m_r2 / m_r1 - 8.0).abs() > 1e-4 {
        eprintln!(
            "Wave29 Suite 3 Eloy r^3 scaling failed: ratio={}",
            m_r2 / m_r1
        );
        invariants_held = false;
    }
    let tree = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, 77);
    let mut rig =
        ArborFractureRig::from_skeleton(&tree.skeleton, Vec3::ZERO, DEFAULT_WOOD_DENSITY_KG_M3);
    let trunk_pt = rig.branch_meta[0].root_pos + Vec3::Y * 0.5;
    let mut felled = false;
    for _ in 0..12 {
        let rec = rig.apply_axe_chop(trunk_pt, Vec3::X, 6500.0, 4);
        if rec.felled_started {
            felled = true;
            break;
        }
    }
    if !felled {
        eprintln!("Wave29 Suite 3 ArborFractureRig failed to trigger felling hinge");
        invariants_held = false;
    }
    cases_executed += 2;

    // RiverDammingKernel monotonicity across log radii [0.0, 0.22, 0.42]
    let mut prev_stage = f32::NEG_INFINITY;
    let mut prev_vel = f32::INFINITY;
    for &radius in &[0.0_f32, 0.22_f32, 0.42_f32] {
        let mut river =
            RiverDammingKernel::new_reach(16, 2, 1.5, [0.0, -1.5], 0.0, 0.9, [3.2, 0.0]);
        if radius > 0.0 {
            let log = FelledLogBuoyancyBody::new(
                Vec3::new(12.75, 0.50, 0.0),
                std::f32::consts::FRAC_PI_2,
                3.5,
                radius,
                DEFAULT_WOOD_DENSITY_KG_M3,
            );
            river.update_obstructions(&[log]);
        } else {
            river.update_obstructions(&[]);
        }
        let upstream_stage = river.cells[3].stage_y;
        let wake_vel = river.cells[10].effective_velocity[0];
        if upstream_stage < prev_stage - 1e-5 || wake_vel > prev_vel + 1e-5 {
            eprintln!(
                "Wave29 Suite 3 RiverDammingKernel non-monotonic at r={radius}: stage={upstream_stage} (prev {prev_stage}), vel={wake_vel} (prev {prev_vel})"
            );
            invariants_held = false;
        }
        prev_stage = upstream_stage;
        prev_vel = wake_vel;
    }
    if !(prev_stage > 0.9 && prev_vel < 3.2) {
        eprintln!("Wave29 Suite 3 RiverDammingKernel failed to dam river");
        invariants_held = false;
    }
    cases_executed += 1;

    // 3. KlankCanopySynth 48 kHz finite samples with zero .wav buffers
    let proxies = vec![
        AcousticCanopyProxy::leaf_canopy(
            1,
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::new(8.0, 2.5, 8.0),
            0.25,
            0.5,
        ),
        AcousticCanopyProxy::bark_segment(
            2,
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(-2.0, 6.0, 0.0),
            0.4,
        ),
        AcousticCanopyProxy::wet_cliff(
            3,
            Vec3::new(6.0, 0.0, -6.0),
            Vec3::new(8.0, 10.0, 6.0),
            0.85,
            0.8,
        ),
    ];
    let bvh = CanopyCwbvh8::build(&proxies);
    let acoustics: CanopyAcousticFieldReport =
        trace_canopy_rays(&bvh, Vec3::new(0.0, 1.7, 0.0), Vec3::X, 64, 40.0);
    let mut synth = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 12345);
    synth.configure_boughs(&[(0.12, 2.2), (0.08, 1.7)]);
    let c1 = BoughCreakResonator::from_pipe_model(0.10, 2.0, 20.0);
    let c2 = BoughCreakResonator::from_pipe_model(0.20, 2.0, 20.0);
    if (c2.freq_hz / c1.freq_hz - 2.0).abs() > 1e-3 {
        invariants_held = false;
    }
    let drive = CanopyWindDrive::default();
    let mut stereo_buf = vec![[0.0_f32; 2]; 2048];
    synth.render_stereo_block(&drive, &acoustics, &mut stereo_buf);
    let all_finite = stereo_buf
        .iter()
        .all(|f| f[0].is_finite() && f[1].is_finite() && f[0].abs() <= 1.0 && f[1].abs() <= 1.0);
    let rms = (stereo_buf
        .iter()
        .map(|f| 0.5 * (f[0] * f[0] + f[1] * f[1]))
        .sum::<f32>()
        / stereo_buf.len() as f32)
        .sqrt();
    if !all_finite || rms <= 1e-4 {
        eprintln!("Wave29 Suite 3 KlankCanopySynth failed: finite={all_finite}, rms={rms}");
        invariants_held = false;
    }
    cases_executed += 2;

    // 4. ArborSectorLeaseCoordinator prevents overlapping forest agent writes (SpatialRegionConflict)
    let mut scene = IrScene::new("Wave29LeaseTest");
    let root = NodeId::new(1, 1).expect("root");
    let west = NodeId::new(2, 1).expect("west");
    let east = NodeId::new(3, 1).expect("east");
    for (id, name, parent) in [
        (root, "ForestRoot", None),
        (west, "SectorWest", Some(root)),
        (east, "SectorEast", Some(root)),
    ] {
        scene.nodes.insert(
            id,
            IrNode {
                id,
                name: name.into(),
                class_name: "Node3D".into(),
                parent,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );
    }
    let mut coord = ArborSectorLeaseCoordinator::new();
    let west_b =
        SpatialSectorBounds::new("west", [0.0, 0.0, 0.0], [100.0, 50.0, 100.0]).expect("west");
    let east_b =
        SpatialSectorBounds::new("east", [100.0, 0.0, 0.0], [200.0, 50.0, 100.0]).expect("east");
    let overlap_b = SpatialSectorBounds::new("overlap", [50.0, 0.0, 0.0], [150.0, 50.0, 100.0])
        .expect("overlap");

    let lease_a = coord.acquire_sector_lease("agent_a", west, west_b, &scene);
    let lease_b = coord.acquire_sector_lease("agent_b", east, east_b, &scene);
    let overlap_res = coord.acquire_sector_lease("agent_c", east, overlap_b, &scene);
    if lease_a.is_err()
        || lease_b.is_err()
        || !matches!(
            overlap_res,
            Err(ArborLeaseError::SpatialRegionConflict { .. })
        )
    {
        eprintln!(
            "Wave29 Suite 3 ArborSectorLeaseCoordinator conflict test failed: a={lease_a:?}, b={lease_b:?}, overlap={overlap_res:?}"
        );
        invariants_held = false;
    }
    if let Ok(la) = lease_a {
        let mut bad_board = CanvasBoard::new(CanvasBoardId(10), "BadBoard", None);
        bad_board.cards.insert(
            CanvasCardId(1),
            CanvasCard::new(
                CanvasCardId(1),
                "OutOfBoundsStand",
                [0.0, 0.0],
                CanvasCardKind::StandBiomeGraph {
                    biome_id: "alpine".into(),
                    sector_bounds_min: [110.0, 0.0, 0.0],
                    sector_bounds_max: [160.0, 30.0, 30.0],
                    density_per_ha: 200.0,
                    canopy_layers: 2,
                    soil_moisture: 0.5,
                    slope_limit_deg: 30.0,
                },
            ),
        );
        let oob = coord.compile_and_apply_sector("agent_a", la, &bad_board, &mut scene);
        if !matches!(oob, Err(ArborLeaseError::SectorOutOfBounds { .. })) {
            eprintln!("Wave29 Suite 3 SectorOutOfBounds failed: {oob:?}");
            invariants_held = false;
        }
    }
    cases_executed += 2;

    VerificationReceipt {
        suite_name: "wave29_arbor_ecosystem_physics_audio_lease".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 4: Visual flip-rs & MPL-2.0 vs GPL-3.0-only / LGPL License Gate
// ============================================================================

fn botanical_surface_to_qem_input(
    bark: &BotanicalMeshSurface,
    canopy: &BotanicalMeshSurface,
) -> BotanicalSurfaceInput {
    let mut positions = Vec::with_capacity(bark.vertex_count() + canopy.vertex_count());
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    let mut vertex_colors_rgba = Vec::with_capacity(positions.capacity());
    let mut vertex_roughness = Vec::with_capacity(positions.capacity());
    let mut vertex_translucency = Vec::with_capacity(positions.capacity());
    let mut indices = Vec::with_capacity(bark.indices.len() + canopy.indices.len());
    let mut material_slots = Vec::with_capacity((bark.indices.len() + canopy.indices.len()) / 3);

    let mut append_surface =
        |surf: &BotanicalMeshSurface, mat_slot: u16, rough: f32, trans: f32| {
            let base = positions.len() as u32;
            for i in 0..surf.positions.len() {
                positions.push(Vec3::from_array(surf.positions[i]));
                normals.push(
                    Vec3::from_array(surf.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]))
                        .normalize_or(Vec3::Y),
                );
                uvs.push(surf.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
                let c = surf.colors.get(i).copied().unwrap_or([0.2, 0.4, 0.15, 1.0]);
                vertex_colors_rgba.push([
                    (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                ]);
                vertex_roughness.push(rough);
                vertex_translucency.push(trans);
            }
            for tri in surf.indices.chunks_exact(3) {
                indices.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
                material_slots.push(mat_slot);
            }
        };

    append_surface(bark, 0, 0.85, 0.0);
    append_surface(canopy, 1, 0.62, 0.35);

    BotanicalSurfaceInput {
        mesh: QemIndexedMesh {
            positions,
            normals,
            uvs,
            indices,
            material_slots,
        },
        vertex_colors_rgba,
        vertex_roughness,
        vertex_translucency,
        leaf_card_textures: BTreeMap::new(),
        alpha_mask_cutoff: 0.5,
    }
}

fn rasterize_botanical_meshlets_orthographic(
    input: &BotanicalSurfaceInput,
    bounds_center: Vec3,
    bounds_radius: f32,
    sun_dir: Vec3,
    res: u32,
) -> Vec<u8> {
    let w = res as usize;
    let h = res as usize;
    let bg = [46_u8, 56_u8, 72_u8];
    let mut rgb = vec![0_u8; w * h * 3];
    for px in rgb.chunks_exact_mut(3) {
        px.copy_from_slice(&bg);
    }
    let mut zbuf = vec![f32::INFINITY; w * h];
    let r = bounds_radius.max(0.5);

    let cooked = input.to_lod_chain_and_meshlets(&[1.0], &QemSimplifierConfig::default());
    let mesh = &cooked.indexed_mesh;

    for cluster in &cooked.lod0_meshlets {
        for tri in &cluster.triangles {
            let i0 = cluster.vertices[tri[0] as usize] as usize;
            let i1 = cluster.vertices[tri[1] as usize] as usize;
            let i2 = cluster.vertices[tri[2] as usize] as usize;

            let p0 = (mesh.positions[i0] - bounds_center) / r;
            let p1 = (mesh.positions[i1] - bounds_center) / r;
            let p2 = (mesh.positions[i2] - bounds_center) / r;

            // Orthographic projection along +Z looking at (X, Y) in [-1, 1]^2
            let to_px = |p: Vec3| -> [f32; 3] {
                [
                    (p.x * 0.5 + 0.5) * (w as f32),
                    (0.5 - p.y * 0.5) * (h as f32),
                    -p.z,
                ]
            };
            let s0 = to_px(p0);
            let s1 = to_px(p1);
            let s2 = to_px(p2);

            let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0]);
            if area.abs() < 1e-4 {
                continue;
            }
            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as usize;
            let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().min((w - 1) as f32) as usize;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as usize;
            let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().min((h - 1) as f32) as usize;

            let c0 = input.vertex_colors_rgba[i0];
            let c1 = input.vertex_colors_rgba[i1];
            let c2 = input.vertex_colors_rgba[i2];
            let n0 = mesh.normals[i0];
            let n1 = mesh.normals[i1];
            let n2 = mesh.normals[i2];

            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let cx = px as f32 + 0.5;
                    let cy = py as f32 + 0.5;
                    let w0 = ((s1[0] - cx) * (s2[1] - cy) - (s1[1] - cy) * (s2[0] - cx)) / area;
                    let w1 = ((s2[0] - cx) * (s0[1] - cy) - (s2[1] - cy) * (s0[0] - cx)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = w0 * s0[2] + w1 * s1[2] + w2 * s2[2];
                    let idx = py * w + px;
                    if z < zbuf[idx] {
                        zbuf[idx] = z;
                        let n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or(Vec3::Y);
                        let ndl = (n.dot(sun_dir).max(0.0) * 0.72 + 0.28).clamp(0.0, 1.0);
                        for ch in 0..3 {
                            let col = (f32::from(c0[ch]) * w0
                                + f32::from(c1[ch]) * w1
                                + f32::from(c2[ch]) * w2)
                                * ndl;
                            rgb[idx * 3 + ch] = col.round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }
    rgb
}

fn render_octahedral_sheet_view(
    sheet: &BakedOctahedralImpostorSheet,
    view_dir: Vec3,
    sun_dir: Vec3,
    res: u32,
) -> Vec<u8> {
    let w = res as usize;
    let h = res as usize;
    let bg = [46.0_f32, 56.0_f32, 72.0_f32];
    let mut rgb = vec![0_u8; w * h * 3];
    for py in 0..h {
        let v = (py as f32 + 0.5) / (h as f32);
        for px in 0..w {
            let u = (px as f32 + 0.5) / (w as f32);
            let s = sheet.sample_blended_texel(view_dir, [u, v]);
            let alpha = f32::from(s.albedo_rgba[3]) / 255.0;
            let ndl = if alpha > 0.05 {
                (s.world_normal.dot(sun_dir).max(0.0) * 0.72 + 0.28).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let idx = (py * w + px) * 3;
            for ch in 0..3 {
                let fg = f32::from(s.albedo_rgba[ch]) * ndl;
                let blended = fg * alpha + bg[ch] * (1.0 - alpha);
                rgb[idx + ch] = blended.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

fn render_light_field_kan_view(
    sheet: &BakedOctahedralImpostorSheet,
    kan: &LightFieldKan2KiB,
    view_dir: Vec3,
    sun_dir: Vec3,
    res: u32,
) -> Vec<u8> {
    let w = res as usize;
    let h = res as usize;
    let bg = [46.0_f32, 56.0_f32, 72.0_f32];
    let pred = kan.evaluate(view_dir, sun_dir);
    let mut rgb = vec![0_u8; w * h * 3];
    for py in 0..h {
        let v = (py as f32 + 0.5) / (h as f32);
        for px in 0..w {
            let u = (px as f32 + 0.5) / (w as f32);
            let s = sheet.sample_blended_texel(view_dir, [u, v]);
            let mask_alpha = (f32::from(s.albedo_rgba[3]) / 255.0) * pred.alpha.max(0.25).min(1.0);
            let ndl = (pred.normal.dot(sun_dir).max(0.0) * 0.72 + 0.28).clamp(0.0, 1.0);
            let idx = (py * w + px) * 3;
            for ch in 0..3 {
                let fg = pred.albedo[ch] * 255.0 * ndl;
                let blended = fg * mask_alpha + bg[ch] * (1.0 - mask_alpha);
                rgb[idx + ch] = blended.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

/// Scans all `MPL-2.0` runtime crates (`>= 21`) and verifies zero `GPL-3.0-only` crates or
/// `LGPL` / `pyhelios` dependencies appear anywhere in their `Cargo.toml` manifests.
pub fn audit_wave29_mpl_gpl_lgpl_license_boundary() -> Result<usize, String> {
    let total_crates = audit_workspace_mpl_gpl_license_boundary()?;

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "unable to resolve workspace root".to_string())?;
    let crates_dir = workspace_root.join("crates");

    let gpl_crates: [&str; 7] = [
        "foreplay-atlas",
        "foreplay-editor",
        "foreplay-threejs",
        "foreplay-export",
        "foreplay-harness",
        "foreplay-porthost",
        "foreplay-verifier",
    ];

    let mut mpl_count = 0usize;
    let entries = fs::read_dir(&crates_dir)
        .map_err(|e| format!("failed to read {}: {e}", crates_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let cargo_toml = entry.path().join("Cargo.toml");
        if !cargo_toml.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&cargo_toml)
            .map_err(|e| format!("failed to read {}: {e}", cargo_toml.display()))?;
        let lower = raw.to_ascii_lowercase();
        if lower.contains("lgpl") || lower.contains("pyhelios") {
            return Err(format!(
                "LGPL/PyHelios linkage violation in {}",
                cargo_toml.display()
            ));
        }
        if raw.contains("license = \"MPL-2.0\"") {
            mpl_count += 1;
            for gpl in gpl_crates {
                if raw.contains(gpl) {
                    return Err(format!(
                        "GPL-3.0-only crate `{gpl}` referenced in MPL-2.0 manifest {}",
                        cargo_toml.display()
                    ));
                }
            }
        }
    }

    if mpl_count < 21 {
        return Err(format!(
            "expected at least 21 MPL-2.0 runtime crates, found {mpl_count}"
        ));
    }
    Ok(total_crates)
}

/// Suite 4: `flip-rs` perceptual comparison (`BotanicalTree` meshlets vs `BakedOctahedralImpostorSheet`
/// & `LightFieldKan2KiB`), `NaniteMetropolisRuntime` botanical cluster triangle-retention check,
/// and `MPL-2.0` vs `GPL-3.0-only` / `LGPL` license boundary audit.
pub fn verify_wave29_arbor_visual_flip_and_license_gate_suite() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. flip-rs perceptual error check: BotanicalTree full-silhouette meshlet output vs
    //    BakedOctahedralImpostorSheet and LightFieldKan2KiB
    let tree = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, 42);
    let surface_input = botanical_surface_to_qem_input(&tree.bark_mesh, &tree.canopy_mesh);
    let cooked = surface_input.to_lod_chain_and_meshlets(&[1.0], &QemSimplifierConfig::default());
    let meshlet_tri_total: usize = cooked.lod0_meshlets.iter().map(|m| m.triangles.len()).sum();
    if meshlet_tri_total != tree.bark_mesh.triangle_count() + tree.canopy_mesh.triangle_count() {
        eprintln!(
            "Wave29 Suite 4 meshlet cluster lost triangles: got {meshlet_tri_total}, expected {}",
            tree.bark_mesh.triangle_count() + tree.canopy_mesh.triangle_count()
        );
        invariants_held = false;
    }

    let sheet = bake_botanical_octahedral_impostor_sheet(
        &surface_input,
        8,
        64,
        OctahedralProjectionMode::UpperHemisphere,
    );
    let kan = distill_light_field_kan_from_sheet(&sheet, 160);
    if kan.weight_bytes() > 2048 {
        eprintln!(
            "Wave29 Suite 4 LightFieldKan2KiB exceeded 2048 B: {}",
            kan.weight_bytes()
        );
        invariants_held = false;
    }

    let view_dir = Vec3::new(0.0, 0.0, 1.0);
    let sun_dir = Vec3::new(0.4, 0.85, 0.3).normalize();
    let res = 64_u32;

    let ref_rgb = rasterize_botanical_meshlets_orthographic(
        &surface_input,
        sheet.bounds_center,
        sheet.bounds_radius,
        sun_dir,
        res,
    );
    let oct_rgb = render_octahedral_sheet_view(&sheet, view_dir, sun_dir, res);
    let kan_rgb = render_light_field_kan_view(&sheet, &kan, view_dir, sun_dir, res);

    let ref_img = RgbImage::new(res as usize, res as usize, ref_rgb);
    let oct_img = RgbImage::new(res as usize, res as usize, oct_rgb);
    let kan_img = RgbImage::new(res as usize, res as usize, kan_rgb);

    if let (Ok(r), Ok(o), Ok(k)) = (ref_img, oct_img, kan_img) {
        let flip_oct = ldr_flip(&r, &o, DEFAULT_PPD);
        let flip_kan = ldr_flip(&r, &k, DEFAULT_PPD);
        match (flip_oct, flip_kan) {
            (Ok(fo), Ok(fk)) => {
                let m_oct = fo.statistics().mean;
                let m_kan = fk.statistics().mean;
                if !m_oct.is_finite() || !m_kan.is_finite() || m_oct > 0.35 || m_kan > 0.45 {
                    eprintln!(
                        "Wave29 Suite 4 flip-rs perceptual divergence too high: oct={m_oct:.4}, kan={m_kan:.4}"
                    );
                    invariants_held = false;
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("Wave29 Suite 4 ldr_flip failed: {e}");
                invariants_held = false;
            }
        }
    } else {
        eprintln!("Wave29 Suite 4 failed to build flip-rs RgbImage");
        invariants_held = false;
    }
    cases_executed += 2;

    // 2. Check NaniteMetropolisRuntime botanical cluster retains > 25% of tree triangles
    //    (verifying append_botanical_surface_cluster no longer drops ~95% of tree triangles)
    let metro_rt = NaniteMetropolisRuntime::new(MetropolisRuntimeConfig {
        city_extent_m: 300.0,
        seed: 42,
        viewport_width: 64,
        viewport_height: 64,
        enable_gpu_orchestrator: false,
    });
    let protos = metro_rt.botanical_prototypes();
    if protos.is_empty() {
        eprintln!("Wave29 Suite 4 NaniteMetropolisRuntime returned 0 botanical prototypes");
        invariants_held = false;
    }
    for p in protos {
        let total = p.stats.total_triangle_count.max(1) as f32;
        let emitted = (p.bark_tri_count + p.canopy_tri_count) as f32;
        let retention = emitted / total;
        if retention < 0.25 {
            eprintln!(
                "Wave29 Suite 4 append_botanical_surface_cluster dropped too many triangles for {:?}: emitted={emitted}, total={total} ({:.1}%)",
                p.species,
                retention * 100.0
            );
            invariants_held = false;
        }
    }
    cases_executed += protos.len().max(1);

    // 3. Cargo manifest audit: zero GPL-3.0-only or LGPL dependencies in all 21 MPL-2.0 runtime crates
    match audit_wave29_mpl_gpl_lgpl_license_boundary() {
        Ok(scanned) => {
            cases_executed += scanned;
        }
        Err(err) => {
            eprintln!("Wave29 Suite 4 license boundary audit failed: {err}");
            invariants_held = false;
            cases_executed += 1;
        }
    }

    VerificationReceipt {
        suite_name: "wave29_arbor_visual_flip_and_license_gate".into(),
        cases_executed,
        invariants_held,
    }
}

/// Runs all four Wave 29 Arbor & Flora adversarial verification suites.
#[must_use]
pub fn run_wave29_arbor_flora_suites() -> Vec<VerificationReceipt> {
    vec![
        verify_wave29_arbor_biological_topological_invariants_suite(),
        verify_wave29_arbor_hardware_vram_zero_stall_budget_suite(),
        verify_wave29_arbor_ecosystem_physics_audio_lease_suite(),
        verify_wave29_arbor_visual_flip_and_license_gate_suite(),
    ]
}
