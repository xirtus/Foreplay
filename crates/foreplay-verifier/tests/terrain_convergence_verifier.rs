// SPDX-License-Identifier: GPL-3.0-only
//! Wave 5 Adversarial `proptest` & End-to-End Convergence Gate Verifier
//! (`crates/foreplay-verifier/tests/terrain_convergence_verifier.rs`).
//!
//! Validates:
//! 1. Adversarial `proptest` over arbitrary `TerrainGraph` parameter & `ResolutionTier`
//!    mutations: deterministic 256-bit `MerkleHash` sensitivity, cycle rejection, and
//!    bit-exact single-thread vs multi-thread `CpuParallelBackend` parity for both
//!    `HeightField` and `RoadsideField`.
//! 2. Adversarial `proptest` over arbitrary `RoadSpline` + `HeightField`: finite graded
//!    elevations, bounded `RoadsideField` `RGBA16F` round-trip, and strict zero-scatter
//!    exclusion inside Zone 0 (`TravelledWay`).
//! 3. Full Gaea 3.0 Convergence Pipeline
//!    (`NoiseFbm -> Mountain(Imposing) -> HydraulicErosion -> RoadNetwork ->
//!      LivingWeathering -> SRiver -> Cliff27D -> Colorize -> Output`).
//! 4. `CompactWorldSeed::demo_open_world()` `< 10 KB` serialization & `MerkleHash` roundtrip.
//! 5. `MicroReliefWaveletUpscaler` `< 64 KB` weights & deterministic 2 cm micro-relief.
//! 6. `AeolianDunes` (`<= 34.5 deg` repose + mass conservation), `Glaciation` (U-valley
//!    carving above ELA), and `extract_cliff_skirts` crack-free border snapping.

use bevy_math::Vec2;
use foreplay_terrain::aeolian::{AEOLIAN_DUNES_WGSL, simulate_dunes};
use foreplay_terrain::cliffs::{
    CliffSkirtConfig, StrataStack, TRIPLANAR_CLIFF_DISPLACE_WGSL, detect_steep_tiles,
    extract_cliff_skirts,
};
use foreplay_terrain::glaciation::{GLACIATION_SIA_WGSL, simulate_glaciation};
use foreplay_terrain::gpu_pool::{
    CpuParallelBackend, GpuExecutionMode, TerrainComputeBackend, WgpuComputeBackend,
    validate_wgsl_naga,
};
use foreplay_terrain::graph::{
    AeolianDunesConfig, Cliff27DConfig, ColorizeConfig, ColorizePreset, GlaciationConfig,
    GraphCache, HydraulicErosionConfig, LivingWeatheringConfig, MountainConfig, MountainMode,
    NodeId, NoiseFbmConfig, OutputConfig, ResolutionTier, RoadNetworkConfig, SRiverConfig,
    TerrainGraph, TerrainNodeKind, ThermalErosionConfig,
};
use foreplay_terrain::moonshots::{
    CompactWorldSeed, MAX_COMPACT_WORLD_SEED_BYTES, MAX_MICRO_RELIEF_WEIGHTS,
    MICRO_RELIEF_UPSCALER_WGSL, MicroReliefWaveletUpscaler,
};
use foreplay_terrain::noise::{NoiseBasis, NoiseConfig, NoiseMode};
use foreplay_terrain::roads::{
    RoadSpline, RoadWidthProfile, grade_terrain_with_roads, refit_road_elevation,
};
use foreplay_terrain::roadside::{KIND_WILDERNESS_TREE, generate_roadside_scatter};
use foreplay_terrain::{HeightField, RoadsideField, TerrainError};
use proptest::prelude::*;

fn assert_heightfield_bit_exact(a: &HeightField, b: &HeightField) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    assert_eq!(a.bounds_min, b.bounds_min);
    assert_eq!(a.cell_size.to_bits(), b.cell_size.to_bits());
    assert_eq!(a.data.len(), b.data.len());
    for (idx, (ha, hb)) in a.data.iter().zip(b.data.iter()).enumerate() {
        assert_eq!(
            ha.to_bits(),
            hb.to_bits(),
            "heightfield bit-exact mismatch at index {idx}: {ha} vs {hb}"
        );
    }
}

fn assert_roadside_bit_exact(a: &RoadsideField, b: &RoadsideField) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    assert_eq!(a.cells.len(), b.cells.len());
    for (idx, (ca, cb)) in a.cells.iter().zip(b.cells.iter()).enumerate() {
        assert_eq!(
            ca.signed_dist.to_bits(),
            cb.signed_dist.to_bits(),
            "roadside signed_dist mismatch at {idx}"
        );
        assert_eq!(
            ca.cut_fill_delta.to_bits(),
            cb.cut_fill_delta.to_bits(),
            "roadside cut_fill_delta mismatch at {idx}"
        );
        assert_eq!(
            ca.moisture.to_bits(),
            cb.moisture.to_bits(),
            "roadside moisture mismatch at {idx}"
        );
        assert_eq!(
            ca.zone_blend.to_bits(),
            cb.zone_blend.to_bits(),
            "roadside zone_blend mismatch at {idx}"
        );
    }
}

fn arb_noise_basis() -> impl Strategy<Value = NoiseBasis> {
    prop_oneof![
        Just(NoiseBasis::Value),
        Just(NoiseBasis::Gradient),
        Just(NoiseBasis::Simplex),
        Just(NoiseBasis::Voronoi),
    ]
}

fn arb_noise_mode() -> impl Strategy<Value = NoiseMode> {
    prop_oneof![
        Just(NoiseMode::Fbm),
        Just(NoiseMode::Ridged),
        Just(NoiseMode::DomainWarp),
    ]
}

fn arb_mountain_mode() -> impl Strategy<Value = MountainMode> {
    prop_oneof![Just(MountainMode::Imposing), Just(MountainMode::Expansive)]
}

fn arb_colorize_preset() -> impl Strategy<Value = ColorizePreset> {
    prop_oneof![
        Just(ColorizePreset::FernbankTemperate),
        Just(ColorizePreset::RealisticAlpine),
        Just(ColorizePreset::AthenaionMediterranean),
        Just(ColorizePreset::AridDesert),
        Just(ColorizePreset::Volcanic),
    ]
}

const HIGHER_RESOLUTION_TIERS: [ResolutionTier; 5] = [
    ResolutionTier::Res512,
    ResolutionTier::Res1K,
    ResolutionTier::Res2K,
    ResolutionTier::Res4K,
    ResolutionTier::Res8K,
];

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn proptest_terrain_graph_merkle_cycles_and_thread_bit_exact_determinism(
        seed in any::<u64>(),
        basis in arb_noise_basis(),
        mode in arb_noise_mode(),
        mountain_mode in arb_mountain_mode(),
        color_preset in arb_colorize_preset(),
        freq in 0.002f32..0.015,
        octaves in 1u32..=5,
        amp in 8.0f32..110.0,
        base_h in -25.0f32..80.0,
        peak_h in 40.0f32..340.0,
        radius_m in 80.0f32..240.0,
        road_half_w in 2.5f32..7.5,
        ditch_depth in 0.15f32..0.85,
        wp_z0 in 48.0f32..464.0,
        wp_z1 in 48.0f32..464.0,
        snow_alt in 90.0f32..320.0,
        seed_delta in 1u64..10_000,
        res_tier_idx in 0usize..5,
        thread_count in 2usize..=8,
    ) {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);

        let noise_id = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: NoiseConfig {
                seed,
                basis,
                mode,
                frequency: freq,
                octaves,
                amplitude: amp,
                ..Default::default()
            },
            base_height_m: base_h,
        }));
        let mountain_id = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
            mode: mountain_mode,
            seed: seed.wrapping_add(17),
            center: Vec2::new(256.0, 256.0),
            radius_m,
            peak_height_m: peak_h,
            ridge_sharpness: 1.55,
            uplift_iterations: 8,
        }));
        let thermal_id = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 2,
            talus_angle_deg: 36.0,
            transfer_rate: 0.4,
        }));
        let road_id = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![Vec2::new(32.0, wp_z0), Vec2::new(480.0, wp_z1)],
            road_half_width_m: road_half_w,
            ditch_depth_m: ditch_depth,
            seed: seed.wrapping_add(91),
            ..Default::default()
        }));
        let color_id = graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig {
            preset: color_preset,
            snow_altitude_m: snow_alt,
            ..Default::default()
        }));
        let output_id = graph.add_node(TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: true,
            emit_scatter: true,
            scatter_spacing_m: 16.0,
        }));

        graph.connect(noise_id, mountain_id, 0).unwrap();
        graph.connect(mountain_id, thermal_id, 0).unwrap();
        graph.connect(thermal_id, road_id, 0).unwrap();
        graph.connect(road_id, color_id, 0).unwrap();
        graph.connect(color_id, output_id, 0).unwrap();

        let chain: [NodeId; 6] = [noise_id, mountain_id, thermal_id, road_id, color_id, output_id];

        // 1. MerkleHash determinism across independent graph clones
        let clone_graph = graph.clone();
        for id in chain {
            prop_assert_eq!(
                graph.node_merkle_hash(id).unwrap(),
                clone_graph.node_merkle_hash(id).unwrap()
            );
        }

        // 2. Downstream parameter mutation alters downstream hashes & preserves upstream hashes
        let before_hashes: Vec<_> = chain
            .iter()
            .map(|&id| graph.node_merkle_hash(id).unwrap())
            .collect();
        if let TerrainNodeKind::Colorize(cfg) = &mut graph.get_node_mut(color_id).unwrap().kind {
            cfg.snow_altitude_m += 12.5;
        }
        for i in 0..4 {
            prop_assert_eq!(graph.node_merkle_hash(chain[i]).unwrap(), before_hashes[i]);
        }
        prop_assert_ne!(graph.node_merkle_hash(color_id).unwrap(), before_hashes[4]);
        prop_assert_ne!(graph.node_merkle_hash(output_id).unwrap(), before_hashes[5]);

        // 3. ResolutionTier mutation propagates to inheriting descendants deterministically
        let new_tier = HIGHER_RESOLUTION_TIERS[res_tier_idx];
        let expected_px = new_tier.pixels().unwrap();
        let h_road_pre_tier = graph.node_merkle_hash(road_id).unwrap();
        let h_out_pre_tier = graph.node_merkle_hash(output_id).unwrap();
        graph.set_node_resolution(road_id, new_tier).unwrap();
        prop_assert_eq!(graph.effective_resolution(noise_id).unwrap(), 256);
        prop_assert_eq!(graph.effective_resolution(thermal_id).unwrap(), 256);
        prop_assert_eq!(graph.effective_resolution(road_id).unwrap(), expected_px);
        prop_assert_eq!(graph.effective_resolution(color_id).unwrap(), expected_px);
        prop_assert_eq!(graph.effective_resolution(output_id).unwrap(), expected_px);
        prop_assert_ne!(graph.node_merkle_hash(road_id).unwrap(), h_road_pre_tier);
        prop_assert_ne!(graph.node_merkle_hash(output_id).unwrap(), h_out_pre_tier);
        // Restoring Inherit restores exact pre-mutation MerkleHash
        graph
            .set_node_resolution(road_id, ResolutionTier::Inherit)
            .unwrap();
        prop_assert_eq!(graph.node_merkle_hash(road_id).unwrap(), h_road_pre_tier);
        prop_assert_eq!(graph.node_merkle_hash(output_id).unwrap(), h_out_pre_tier);

        // 4. Upstream parameter mutation propagates to every descendant deterministically
        let mut mutated_clone = graph.clone();
        for target_graph in [&mut graph, &mut mutated_clone] {
            if let TerrainNodeKind::NoiseFbm(cfg) =
                &mut target_graph.get_node_mut(noise_id).unwrap().kind
            {
                cfg.noise.seed = cfg.noise.seed.wrapping_add(seed_delta);
            }
        }
        for (idx, &id) in chain.iter().enumerate() {
            let h_a = graph.node_merkle_hash(id).unwrap();
            let h_b = mutated_clone.node_merkle_hash(id).unwrap();
            prop_assert_eq!(h_a, h_b);
            prop_assert_ne!(h_a, before_hashes[idx]);
        }

        // 5. Cycle rejection holds on self-loops & arbitrary backward edges without corrupting graph
        let pre_cycle_hashes: Vec<_> = chain
            .iter()
            .map(|&id| graph.node_merkle_hash(id).unwrap())
            .collect();
        for &id in &chain {
            let res = graph.connect(id, id, 0);
            let is_cycle = matches!(res, Err(TerrainError::CycleDetected { .. }));
            prop_assert!(is_cycle, "expected self-loop CycleDetected on {id}, got {res:?}");
        }
        for hi in 1..chain.len() {
            for lo in 0..hi {
                let from = chain[hi];
                let to = chain[lo];
                let res0 = graph.connect(from, to, 0);
                let is_cycle0 = matches!(res0, Err(TerrainError::CycleDetected { .. }));
                prop_assert!(
                    is_cycle0,
                    "expected CycleDetected connecting {from} -> {to} slot 0, got {res0:?}"
                );
                if graph.get_node(to).unwrap().kind.max_inputs() >= 2 {
                    let res1 = graph.connect(from, to, 1);
                    let is_cycle1 = matches!(res1, Err(TerrainError::CycleDetected { .. }));
                    prop_assert!(
                        is_cycle1,
                        "expected CycleDetected connecting {from} -> {to} slot 1, got {res1:?}"
                    );
                }
            }
        }
        prop_assert_eq!(graph.topological_order().unwrap(), chain.to_vec());
        for (idx, &id) in chain.iter().enumerate() {
            prop_assert_eq!(graph.node_merkle_hash(id).unwrap(), pre_cycle_hashes[idx]);
        }

        // 6. CpuParallelBackend single-thread vs multi-thread bit-exact heightfield & roadside
        let single_backend = CpuParallelBackend::new(1);
        let multi_backend = CpuParallelBackend::new(thread_count);
        let mut cache_single = GraphCache::new();
        let mut cache_multi = GraphCache::new();

        let rep_1 = graph.evaluate(&mut cache_single, &single_backend).unwrap();
        let rep_n = graph.evaluate(&mut cache_multi, &multi_backend).unwrap();

        prop_assert_eq!(rep_1.target_hash, rep_n.target_hash);
        assert_heightfield_bit_exact(&rep_1.output.heightfield, &rep_n.output.heightfield);
        assert_roadside_bit_exact(&rep_1.output.roadside, &rep_n.output.roadside);
        prop_assert_eq!(&rep_1.output.scatter_points, &rep_n.output.scatter_points);
        prop_assert_eq!(&rep_1.output.flow_velocity, &rep_n.output.flow_velocity);
        prop_assert_eq!(&rep_1.output.masks, &rep_n.output.masks);
    }

    #[test]
    fn proptest_road_grading_rgba16f_and_zone0_scatter_exclusion(
        grid_dim in 32u32..=52,
        cell_size in 1.5f32..=3.2,
        origin_x in -40.0f32..40.0,
        origin_z in -40.0f32..40.0,
        base_h in 0.0f32..80.0,
        slope_x in -0.22f32..0.22,
        slope_z in -0.22f32..0.22,
        hill_amp in 2.0f32..24.0,
        wp_fracs_z in prop::collection::vec(0.18f32..0.82, 3..=5),
        roadway_half_width in 2.0f32..6.5,
        shoulder_width in 0.5f32..3.0,
        ditch_width in 0.5f32..3.0,
        crown_height in 0.02f32..0.18,
        cut_angle_deg in 45.0f32..68.0,
        fill_angle_deg in 28.0f32..35.0,
        noise_fray in 0.0f32..2.5,
        max_grade in 0.06f32..0.16,
        max_v_curvature in 0.005f32..0.025,
        scatter_seed in any::<u64>(),
    ) {
        let origin = Vec2::new(origin_x, origin_z);
        let mut hf = HeightField::new(grid_dim, grid_dim, origin, cell_size).unwrap();
        let ext = hf.world_extent();
        for gz in 0..grid_dim {
            for gx in 0..grid_dim {
                let p = hf.cell_world_pos(gx, gz);
                let dx = p.x - origin.x;
                let dz = p.y - origin.y;
                let hill = hill_amp * (dx * 0.065).sin() * (dz * 0.055).cos();
                hf.set(gx, gz, base_h + slope_x * dx + slope_z * dz + hill);
            }
        }

        let n_pts = wp_fracs_z.len();
        let control_points: Vec<Vec2> = wp_fracs_z
            .iter()
            .enumerate()
            .map(|(i, &fz)| {
                let fx = 0.08 + 0.84 * (i as f32 / (n_pts - 1) as f32);
                Vec2::new(origin.x + fx * ext.x, origin.y + fz * ext.y)
            })
            .collect();

        let profile = RoadWidthProfile {
            roadway_half_width,
            shoulder_width,
            ditch_width,
            crown_height,
            cut_angle_deg,
            fill_angle_deg,
            noise_fray,
        };
        let spline = RoadSpline::new(control_points, profile);
        let graded_road = refit_road_elevation(&spline, &hf, max_grade, max_v_curvature);
        prop_assert!(!graded_road.stations.is_empty());

        let (graded_hf, roadside) =
            grade_terrain_with_roads(&hf, std::slice::from_ref(&graded_road), None);

        // 1. Finite heightfield & RoadsideField outputs
        prop_assert!(graded_hf.data.iter().all(|h| h.is_finite()));
        prop_assert_eq!(roadside.width, grid_dim);
        prop_assert_eq!(roadside.height, grid_dim);
        for cell in &roadside.cells {
            prop_assert!(cell.signed_dist.is_finite());
            prop_assert!(cell.cut_fill_delta.is_finite());
            prop_assert!(
                cell.moisture.is_finite() && (-1e-5..=2.0).contains(&cell.moisture),
                "unexpected roadside moisture: {}",
                cell.moisture
            );
            prop_assert!(
                cell.zone_blend.is_finite() && (-1e-5..=1.0 + 1e-5).contains(&cell.zone_blend),
                "unexpected roadside zone_blend: {}",
                cell.zone_blend
            );
        }

        // 2. RoadsideField RGBA16F packing & unpacking stays bounded
        let rgba16f_bytes = roadside.to_rgba16f_bytes();
        prop_assert_eq!(rgba16f_bytes.len(), roadside.cells.len() * 8);
        let unpacked =
            RoadsideField::from_rgba16f_bytes(roadside.width, roadside.height, &rgba16f_bytes)
                .unwrap();
        for (orig, rt) in roadside.cells.iter().zip(unpacked.cells.iter()) {
            for (a, b) in orig.to_array().into_iter().zip(rt.to_array()) {
                prop_assert!(b.is_finite());
                let tol = 0.002 * a.abs() + 2e-3;
                prop_assert!(
                    (a - b).abs() <= tol,
                    "RGBA16F roundtrip exceeded tolerance: orig={a}, rt={b}, tol={tol}"
                );
            }
        }

        // 3. generate_roadside_scatter places zero scatter / trees inside Zone 0 (TravelledWay)
        let ecology = generate_roadside_scatter(
            &graded_hf,
            &roadside,
            std::slice::from_ref(&graded_road),
            scatter_seed,
        );
        let ecology_repeat = generate_roadside_scatter(
            &graded_hf,
            &roadside,
            std::slice::from_ref(&graded_road),
            scatter_seed,
        );
        prop_assert_eq!(&ecology, &ecology_repeat);

        let w_r = graded_road.profile.roadway_edge();
        let w_d = graded_road.profile.ditch_outer();
        for pt in &ecology.scatter_points {
            prop_assert!(
                pt.position.x.is_finite() && pt.position.y.is_finite() && pt.position.z.is_finite()
            );
            prop_assert!(pt.normal.is_normalized());
            let sample = graded_road
                .closest_sample(Vec2::new(pt.position.x, pt.position.z))
                .unwrap();
            prop_assert!(
                sample.signed_dist.abs() > w_r,
                "scatter kind {} placed inside Zone 0 TravelledWay: |d|={} <= w_r={w_r}",
                pt.kind_id,
                sample.signed_dist.abs()
            );
            if pt.kind_id == KIND_WILDERNESS_TREE {
                prop_assert!(
                    sample.signed_dist.abs() > w_d,
                    "wilderness tree placed inside road corridor: |d|={} <= w_d={w_d}",
                    sample.signed_dist.abs()
                );
            }
        }
    }
}

#[test]
fn convergence_gate_full_gaea_3_0_pipeline_outputs_all_fields_and_masks() {
    let mut graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);

    let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
        noise: NoiseConfig {
            seed: 1337,
            basis: NoiseBasis::Simplex,
            mode: NoiseMode::Fbm,
            frequency: 0.0045,
            octaves: 5,
            lacunarity: 2.05,
            gain: 0.5,
            amplitude: 80.0,
            warp_strength: 35.0,
            ..Default::default()
        },
        base_height_m: 16.0,
    }));
    let mountain = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
        mode: MountainMode::Imposing,
        seed: 404,
        center: Vec2::new(256.0, 256.0),
        radius_m: 210.0,
        peak_height_m: 280.0,
        ridge_sharpness: 1.65,
        uplift_iterations: 12,
    }));
    let erosion = graph.add_node(TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
        iterations: 12,
        ..Default::default()
    }));
    let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
        waypoints: vec![
            Vec2::new(40.0, 390.0),
            Vec2::new(180.0, 320.0),
            Vec2::new(320.0, 240.0),
            Vec2::new(460.0, 165.0),
        ],
        ..Default::default()
    }));
    let weathering = graph.add_node(TerrainNodeKind::LivingWeathering(
        LivingWeatheringConfig::default(),
    ));
    let river = graph.add_node(TerrainNodeKind::SRiver(SRiverConfig {
        waypoints: vec![
            Vec2::new(88.0, 44.0),
            Vec2::new(224.0, 188.0),
            Vec2::new(352.0, 340.0),
            Vec2::new(468.0, 468.0),
        ],
        ..Default::default()
    }));
    let cliff = graph.add_node(TerrainNodeKind::Cliff27D(Cliff27DConfig::default()));
    let colorize = graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig {
        preset: ColorizePreset::FernbankTemperate,
        snow_altitude_m: 220.0,
        rock_slope_deg: 36.0,
        moisture_weight: 0.65,
    }));
    let output = graph.add_node(TerrainNodeKind::Output(OutputConfig {
        emit_analytical_masks: true,
        emit_scatter: true,
        scatter_spacing_m: 16.0,
    }));

    graph.connect(noise, mountain, 0).unwrap();
    graph.connect(mountain, erosion, 0).unwrap();
    graph.connect(erosion, road, 0).unwrap();
    graph.connect(road, weathering, 0).unwrap();
    graph.connect(weathering, river, 0).unwrap();
    graph.connect(river, cliff, 0).unwrap();
    graph.connect(cliff, colorize, 0).unwrap();
    graph.connect(colorize, output, 0).unwrap();

    let cpu = CpuParallelBackend::new(4);
    let mut cpu_cache = GraphCache::new();
    let rep = graph.evaluate(&mut cpu_cache, &cpu).unwrap();
    assert_eq!(rep.misses, 9);
    assert_eq!(rep.hits, 0);

    let out = &rep.output;
    assert_eq!(out.heightfield.width, 256);
    assert_eq!(out.heightfield.height, 256);
    assert!(out.heightfield.data.iter().all(|h| h.is_finite()));
    let (min_h, max_h) = out.heightfield.min_max();
    assert!(
        max_h > min_h + 20.0,
        "expected substantial relief: [{min_h}, {max_h}]"
    );

    // Non-empty scatter points respecting road exclusion
    assert!(!out.scatter_points.is_empty());
    for pt in &out.scatter_points {
        assert!(
            pt.position.x.is_finite() && pt.position.y.is_finite() && pt.position.z.is_finite()
        );
        assert!(pt.normal.is_normalized());
        assert!(pt.density_weight >= 0.45);
    }

    // Roadside field populated with roadway, shoulder/ditch, and wilderness zones
    assert_eq!(out.roadside.cells.len(), 256 * 256);
    assert!(
        out.roadside
            .cells
            .iter()
            .any(|c| c.signed_dist.abs() <= 4.5 && c.zone_blend == 0.0)
    );
    assert!(out.roadside.cells.iter().any(|c| c.zone_blend >= 0.99));

    // River flow velocity populated & finite
    assert_eq!(out.flow_velocity.len(), 256 * 256);
    assert!(
        out.flow_velocity
            .iter()
            .all(|v| v.x.is_finite() && v.y.is_finite())
    );
    assert!(out.flow_velocity.iter().any(|v| v.length() > 0.5));

    // All expected analytical, hydrological, cliff, and biome masks present & valid
    for mask_name in [
        "erosion_mask",
        "river_mask",
        "alluvial_band_mask",
        "cliff_27d_mask",
        "biome_snow",
        "biome_rock",
        "biome_vegetation",
        "slope_radians",
        "curvature_laplacian",
    ] {
        let mask = out
            .masks
            .get(mask_name)
            .unwrap_or_else(|| panic!("missing expected pipeline mask `{mask_name}`"));
        assert_eq!(mask.width, 256);
        assert_eq!(mask.height, 256);
        for z in 0..256 {
            for x in 0..256 {
                assert!(mask.get_f32(x, z).is_finite());
            }
        }
    }

    // Offline WgpuComputeBackend parity & Naga WGSL validation
    let gpu_offline = WgpuComputeBackend::new_offline(256).unwrap();
    let mut gpu_cache = GraphCache::new();
    let rep_gpu = graph.evaluate(&mut gpu_cache, &gpu_offline).unwrap();
    assert_eq!(rep.target_hash, rep_gpu.target_hash);
    assert_heightfield_bit_exact(&rep.output.heightfield, &rep_gpu.output.heightfield);
    assert_roadside_bit_exact(&rep.output.roadside, &rep_gpu.output.roadside);

    let mut strict = WgpuComputeBackend::new_offline(256).unwrap();
    strict.mode = GpuExecutionMode::StrictGpuOnly;
    assert!(matches!(
        strict.eval_noise_fbm(64, 64, Vec2::ZERO, 1.0, &NoiseFbmConfig::default()),
        Err(TerrainError::BackendExecution(_))
    ));
}

#[test]
fn convergence_gate_compact_world_seed_under_10kb_and_merkle_roundtrip() {
    for seed_val in [42_u64, 1337, 2026_0001] {
        let world_seed = CompactWorldSeed::demo_open_world(seed_val);
        let bytes = world_seed.to_seed_bytes().unwrap();
        assert!(
            bytes.len() < MAX_COMPACT_WORLD_SEED_BYTES,
            "CompactWorldSeed(seed={seed_val}) serialized to {} bytes (>= {MAX_COMPACT_WORLD_SEED_BYTES})",
            bytes.len()
        );
        assert_eq!(world_seed.serialized_byte_size().unwrap(), bytes.len());

        let decoded = CompactWorldSeed::from_seed_bytes(&bytes).unwrap();
        assert_eq!(world_seed, decoded);

        let orig_out = world_seed.graph.find_output_node().unwrap();
        let dec_out = decoded.graph.find_output_node().unwrap();
        assert_eq!(orig_out, dec_out);
        assert_eq!(
            world_seed.graph.node_merkle_hash(orig_out).unwrap(),
            decoded.graph.node_merkle_hash(dec_out).unwrap()
        );
    }
}

#[test]
fn convergence_gate_micro_relief_wavelet_upscaler_under_64kb_and_2cm_deterministic() {
    let summary = validate_wgsl_naga("micro_relief_upscaler", MICRO_RELIEF_UPSCALER_WGSL).unwrap();
    assert_eq!(summary.entry_points, vec!["cs_micro_relief_upscale"]);

    let upscaler = MicroReliefWaveletUpscaler::new(2026);
    assert!(upscaler.weights.len() <= MAX_MICRO_RELIEF_WEIGHTS);
    assert!(
        upscaler.weight_bytes() < 65_536,
        "MicroReliefWaveletUpscaler weights {} bytes >= 64 KB",
        upscaler.weight_bytes()
    );

    let mut hf = HeightField::new(12, 12, Vec2::ZERO, 1.0).unwrap();
    for z in 0..12 {
        for x in 0..12 {
            hf.set(x, z, x as f32 * 0.75 + (z as f32 * 0.35).sin() * 1.4);
        }
    }
    let strata = StrataStack::default();

    // 1m/texel subdivided by 50 -> exact 2cm (0.02m) micro-relief texels
    let tile_a = upscaler
        .upscale_tile(&hf, Some(&strata), [3, 3], 2, 50)
        .unwrap();
    let tile_b = upscaler
        .upscale_tile(&hf, Some(&strata), [3, 3], 2, 50)
        .unwrap();

    assert_eq!(tile_a, tile_b);
    assert_eq!(tile_a.width, 100);
    assert_eq!(tile_a.height, 100);
    assert!((tile_a.texel_size_m - 0.02).abs() < 1e-6);
    assert_eq!(tile_a.height_deltas.len(), 10_000);
    assert_eq!(tile_a.normals.len(), 10_000);

    for (&delta, &normal) in tile_a.height_deltas.iter().zip(tile_a.normals.iter()) {
        assert!(delta.is_finite());
        assert!(delta.abs() <= upscaler.micro_amplitude_m + 1e-6);
        assert!(normal.is_normalized());
        assert!(normal.y > 0.1);
    }
    assert!(
        tile_a.height_deltas.iter().any(|d| d.abs() > 1e-4),
        "expected non-zero 2cm micro-relief detail"
    );
}

#[test]
fn convergence_gate_aeolian_glaciation_and_crack_free_cliff_skirts() {
    // 1. AeolianDunes: repose angle <= 34.5 deg + strict sand mass conservation
    let summary_aeo = validate_wgsl_naga("aeolian_dunes", AEOLIAN_DUNES_WGSL).unwrap();
    assert_eq!(summary_aeo.entry_points, vec!["cs_aeolian_dunes"]);

    let flat = HeightField::new(36, 36, Vec2::ZERO, 2.0).unwrap();
    let mut init_sand = HeightField::new(36, 36, Vec2::ZERO, 2.0).unwrap();
    for z in 0..36 {
        for x in 0..36 {
            let d = Vec2::new(x as f32 - 14.0, z as f32 - 18.0).length();
            let mound = if d < 6.0 { (6.0 - d) * 4.5 } else { 0.4 };
            init_sand.set(x, z, mound);
        }
    }
    let mass_in: f32 = init_sand.data.iter().sum();
    let aeo_cfg = AeolianDunesConfig {
        seed: 707,
        iterations: 12,
        wind_dir: Vec2::new(0.8944, 0.4472),
        wind_speed: 1.25,
        sand_supply: 3.0,
        repose_angle_deg: 33.0,
    };
    let aeo_out = simulate_dunes(&flat, Some(&init_sand), &aeo_cfg).unwrap();
    let mass_out: f32 = aeo_out.sand_depth.data.iter().sum();
    let mass_tol = mass_in * 1e-4 + 1e-3;
    assert!(
        (mass_out - mass_in).abs() <= mass_tol,
        "sand mass not conserved: in={mass_in}, out={mass_out}, diff={}, tol={mass_tol}",
        (mass_out - mass_in).abs()
    );
    assert!(
        aeo_out
            .sand_depth
            .data
            .iter()
            .all(|&s| s.is_finite() && s >= 0.0)
    );
    for z in 1..35 {
        for x in 1..35 {
            if aeo_out.sand_depth.get(x, z).unwrap() > 0.05 {
                let slope = aeo_out.heightfield.slope_degrees_at_cell(x, z);
                assert!(
                    slope <= 34.5,
                    "aeolian dune slope exceeded 34.5 deg at ({x}, {z}): {slope}"
                );
            }
        }
    }

    // 2. Glaciation: carves U-shaped valleys above ELA and spares lowland below ELA
    let summary_glac = validate_wgsl_naga("glaciation_sia", GLACIATION_SIA_WGSL).unwrap();
    assert_eq!(summary_glac.entry_points, vec!["cs_glaciation_sia"]);

    let (gw, gh) = (48_u32, 64_u32);
    let mut valley = HeightField::new(gw, gh, Vec2::ZERO, 4.0).unwrap();
    for z in 0..gh {
        let floor = 235.0 - (z as f32 / (gh - 1) as f32) * 225.0;
        for x in 0..gw {
            let dx = (x as f32 - 24.0).abs();
            valley.set(x, z, floor + dx * 5.2);
        }
    }
    let glac_cfg = GlaciationConfig {
        iterations: 16,
        snowline_m: 125.0,
        ice_flow_rate: 0.45,
        abrasion_rate: 0.55,
        moraine_deposit: 0.25,
    };
    let glac_out = simulate_glaciation(&valley, &glac_cfg).unwrap();
    assert!(glac_out.ice_thickness.get(24, 12).unwrap() > 2.0);
    assert!(glac_out.ice_thickness.get(24, 54).unwrap() < 0.05);

    let upper_carve = valley.get(24, 14).unwrap() - glac_out.bedrock.get(24, 14).unwrap();
    let lower_carve = (valley.get(24, 56).unwrap() - glac_out.bedrock.get(24, 56).unwrap()).abs();
    assert!(
        upper_carve > 0.5,
        "expected glacial carving above ELA: {upper_carve}"
    );
    assert!(
        lower_carve < 0.05,
        "expected negligible carving below ELA: {lower_carve}"
    );

    let v_step_before = valley.get(25, 14).unwrap() - valley.get(24, 14).unwrap();
    let u_step_after =
        glac_out.bedrock.get(25, 14).unwrap() - glac_out.bedrock.get(24, 14).unwrap();
    assert!(
        u_step_after < v_step_before - 0.15,
        "V-valley keel must widen into U-trough: before={v_step_before}, after={u_step_after}"
    );

    // 3. extract_cliff_skirts: detects steep tiles and snaps border vertices crack-free to HeightField
    let summary_cliff =
        validate_wgsl_naga("triplanar_cliff_displace", TRIPLANAR_CLIFF_DISPLACE_WGSL).unwrap();
    assert_eq!(
        summary_cliff.entry_points,
        vec!["cs_triplanar_cliff_displace"]
    );

    let mut cliff_hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
    for gz in 0..32 {
        for gx in 0..32 {
            let x = gx as f32 * 2.0;
            let t = ((x - 36.0) / 6.0).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            cliff_hf.set(gx, gz, 28.0 * s);
        }
    }
    let skirt_cfg = CliffSkirtConfig {
        tile_cells: 16,
        steep_slope_deg: 65.0,
        voxel_size_m: 1.5,
        overhang_depth_m: 3.0,
        strata_ledge_m: 1.5,
        arch_carve_radius_m: 2.0,
        seed: 77,
    };
    let steep_tiles = detect_steep_tiles(&cliff_hf, None, &skirt_cfg);
    assert!(!steep_tiles.contains(&[0, 0]));
    assert!(!steep_tiles.is_empty());

    let strata = StrataStack::default();
    let skirts = extract_cliff_skirts(&cliff_hf, &strata, None, &skirt_cfg);
    assert!(!skirts.is_empty());

    for skirt in &skirts {
        assert!(!skirt.positions.is_empty());
        assert!(skirt.triangle_count() > 8);
        let border = skirt.topological_border_vertices();
        assert!(!border.is_empty());
        for v_idx in border {
            let p = skirt.positions[v_idx as usize];
            let expected_y = cliff_hf.sample_bilinear(Vec2::new(p.x, p.z));
            assert!(
                (p.y - expected_y).abs() < 1e-4,
                "cliff skirt border vertex {v_idx} at ({}, {}) had y={} != HeightField {} (crack!)",
                p.x,
                p.z,
                p.y,
                expected_y
            );
        }
    }
}
