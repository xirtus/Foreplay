//! `PortHost` — Clean-room game port hosting (`skate2-rust-port` BYO-ROM + `rustports.org` differential oracle).
//!
//! Provides Godot 4 `.tscn` text importer and exporter, 200-scene conformance corpus,
//! zero-panic endian-aware binary archive reader, `port://` VFS mounts, BYO-ROM validator,
//! world cell streamer, and the multi-frame Differential Oracle.

pub mod archive;
pub mod bvh_mocap;
pub mod conformance;
pub mod gltf_import;
pub mod godot_variant;
pub mod hyper_93_registry;
pub mod hyper_batch_oracle;
pub mod hyper_oracle_repair;
pub mod oracle;
pub mod recomp_manifest;
pub mod resource_loader;
pub mod static_recomp_hal;
pub mod streaming;
pub mod tres;
pub mod tscn;

pub use archive::{BinaryReadError, BinaryReader, DirectoryPortMount, Endian, SimplePakMount};
pub use bvh_mocap::{
    BvhChannel, BvhClip, BvhError, BvhJoint, MIXAMO_24_BONE_COUNT, MIXAMO_24_BONE_NAMES,
    Mixamo24Mapping, MotionMatchingConfig, MotionPoseFeature, evaluate_frame_world_positions,
    evaluate_frame_world_transforms, extract_motion_matching_database,
    extract_motion_matching_database_with_config, map_bvh_to_mixamo_24, parse_bvh,
};
pub use conformance::{
    ConformanceReport, generate_godot4_conformance_corpus, run_200_tscn_conformance_gate,
};
pub use gltf_import::{
    GlbAnimationClip, GlbAnimationProperty, GlbAnimationTrack, GlbImportError, GlbImportedBundle,
    GlbInterpolation, GlbMaterialData, GlbMeshData, GlbPrimitiveData, GlbSkinData, GlbTrackValues,
    build_sample_rigged_character_glb, import_glb_bytes_to_ir,
};
pub use hyper_93_registry::{
    HYPER_93_AUDIT_MATRIX_SCHEMA_VERSION, HYPER_93_PARITY_REGISTRY, HYPER_93_ROW_COUNT,
    Hyper93AuditMatrix, Hyper93RowAuditEntry, HyperParityRowSpec, RowAuditStatus,
    build_parity_93_audit_matrix, lookup_row_spec, lookup_row_spec_by_name,
    resolve_sheet_to_row_ids,
};
pub use hyper_batch_oracle::{
    BatchDiffTolerance, BatchOracleError, HYPER_BATCH_ORACLE_SCHEMA_VERSION,
    HyperBatchOracleReport, ParityCoverageSummary, TraceComparisonEntry, TraceComparisonStatus,
    compare_trace_directories, compare_trace_maps, load_trace_directory,
    summarize_parity_coverage_readonly, validate_report_output_path,
};
pub use hyper_oracle_repair::{
    ChannelDiagnosis, ChannelKind, CounterSample, DivergenceClass, DivergenceSeries,
    EventFrameDiff, HYPER_ORACLE_REPAIR_SCHEMA_VERSION, KeyAbsenceEntry, ParamAutoRepairConfig,
    ParamAutoRepairReceipt, RepairOp, RepairPatch, RepairVerificationReceipt,
    RepairableTraceHarness, ScalarSample, TagFrameDiff, TraceDiagnosis, apply_trace_repair,
    auto_repair_harness_params, compute_canonical_frame_digest, diagnose_trace_divergence,
    extract_divergence_series, synthesize_and_verify_repair, synthesize_repair_plan,
    verify_closed_loop_repair,
};
pub use oracle::{
    DifferentialReport, FrameDifferentialVerdict, OracleFrameSample, SkaterKinematicsParams,
    evaluate_trace, generate_1000_frame_skater_trace, run_1000_frame_differential_gate,
    run_1000_frame_differential_gate_with_params, simulate_1000_frame_skater_candidate,
};
pub use recomp_manifest::{
    BinaryDigest, BinaryVerificationOutcome, BinaryVerificationSpec, DEFAULT_INPUT_HZ,
    DEFAULT_PHYSICS_HZ, DifferentialTraceReport, DigestAlgorithm, FirstDivergence, OracleClock,
    PhysicsPermit, RecompManifest, RecompManifestError, STREAM_HASH_CHUNK_BYTES, Sha256Hasher,
    VirtualMountRule, fnv1a_64_hex, sha256_hex,
};
pub use resource_loader::{
    LoadedResource, MAX_LOADER_WORKERS, ResourceLoaderError, ThreadLoadStatus,
    ThreadedResourceLoader, UidRegistry, generate_fnv1a_uid,
};
pub use static_recomp_hal::{
    AotCoverageReport, AotDispatchTable, CpuContextRegs, CustomSvcHandler, DispatchError,
    DispatchOutcome, GuestIsa, GuestPageInfo, GuestPagedMemory, HleServiceError, HleServiceEvent,
    HleServiceRouter, HleSleepResult, LiftedFnEntry, LiftedFnHandler, LiftedFnId, MemoryAccessKind,
    MemoryFault, MemoryRegionTag, PagePermissions, UnliftedTargetRecord, VsyncYield, WxPolicy,
};
pub use streaming::{
    ByoRomWizard, CellCoord, CellStreamDelta, RomSignature, RomValidationResult, WorldCellStreamer,
};
pub use tres::{
    TresExtResource, TresFile, TresHeader, TresParseError, TresResource, TresSubResource,
    TresValue, emit_tres, format_tres_value, parse_tres, parse_tres_value,
};
pub use tscn::{
    ExtResource, ParsedTscnDocument, SUB_RESOURCES_META_KEY, SubResource, TscnParseError,
    export_ir_to_tscn, parse_godot_value, parse_tscn_document, parse_tscn_to_ir,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differential_oracle_flags_drift_above_epsilon() {
        let pass = FrameDifferentialVerdict::evaluate(42, 0.0001, 0.0002, 0.001);
        assert!(pass.within_epsilon);

        let drift = FrameDifferentialVerdict::evaluate(43, 0.05, 0.0, 0.001);
        assert!(!drift.within_epsilon);
    }

    #[test]
    fn template_2d_platformer_roundtrip() {
        let tscn = include_str!("../../../templates/2d-platformer/level_01.tscn");
        let ir = parse_tscn_to_ir(tscn).expect("level_01.tscn should parse");
        assert_eq!(ir.name, "Level01");
        assert_eq!(ir.nodes.len(), 9);
        assert_eq!(ir.connections.len(), 1);

        let exported = export_ir_to_tscn(&ir);
        let re_parsed =
            parse_tscn_to_ir(&exported).expect("exported level_01.tscn should re-parse");
        assert_eq!(re_parsed.nodes.len(), ir.nodes.len());
        assert_eq!(re_parsed.connections.len(), ir.connections.len());
    }

    #[test]
    #[ignore = "Wave 13A release microbenchmark harness"]
    fn bench_w13a_porthost() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        // 1. Large multiline .tres (2,000 lines inside a single Dictionary/Array property)
        let mut tres_src = String::with_capacity(128 * 1024);
        tres_src.push_str("[gd_resource type=\"Resource\" format=3 uid=\"uid://bench_ml\"]\n\n[resource]\nentries = [\n");
        for i in 0..2000 {
            let comma = if i + 1 < 2000 { "," } else { "" };
            tres_src.push_str(&format!(
                "  {{\"id\": {i}, \"name\": \"node_{i}\", \"pos\": Vector3({i}.0, 1.5, -2.0)}}{comma}\n"
            ));
        }
        tres_src.push_str("]\n");

        // Warmup
        let parsed_tres = parse_tres(black_box(&tres_src)).expect("bench tres parses");
        assert_eq!(parsed_tres.resource.properties.len(), 1);
        let tres_iters = 5u32;
        let t0 = Instant::now();
        for _ in 0..tres_iters {
            let r = parse_tres(black_box(&tres_src)).expect("bench tres parses");
            black_box(r);
        }
        let tres_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(tres_iters);

        // 2. 500-node .tscn (deep + wide mix)
        let mut tscn_src = String::with_capacity(64 * 1024);
        tscn_src.push_str("[gd_scene format=3 uid=\"uid://bench_500\"]\n\n[node name=\"Root\" type=\"Node3D\"]\n");
        for i in 1..500 {
            let parent = if i <= 25 {
                ".".to_string()
            } else {
                format!("N{}", (i - 1) % 25 + 1)
            };
            tscn_src.push_str(&format!(
                "\n[node name=\"N{i}\" type=\"Node3D\" parent=\"{parent}\"]\nposition = Vector3({i}.0, 0.5, -1.0)\ntag = \"item_{i}\"\n"
            ));
        }
        let parsed_tscn = parse_tscn_to_ir(black_box(&tscn_src)).expect("bench tscn parses");
        assert_eq!(parsed_tscn.nodes.len(), 500);
        let tscn_iters = 20u32;
        let t1 = Instant::now();
        for _ in 0..tscn_iters {
            let ir = parse_tscn_to_ir(black_box(&tscn_src)).expect("bench tscn parses");
            let out = export_ir_to_tscn(black_box(&ir));
            black_box(out);
        }
        let tscn_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(tscn_iters);

        // 3. SimplePakMount::from_bytes & from_arc on 4 MiB pak (64 x 64 KiB)
        let mut pak_builder = SimplePakMount::new();
        for i in 0..64 {
            let payload = vec![(i as u8).wrapping_mul(37); 64 * 1024];
            pak_builder.insert(format!("assets/chunk_{i:02}.bin"), payload);
        }
        let pak_bytes = pak_builder.build_pak(Endian::Little);
        let pak_arc: std::sync::Arc<[u8]> = std::sync::Arc::from(pak_bytes.as_slice());
        let pak_iters = 50u32;
        let t2 = Instant::now();
        for _ in 0..pak_iters {
            let m = SimplePakMount::from_bytes(black_box(&pak_bytes)).expect("pak parses");
            black_box(m);
        }
        let pak_us = t2.elapsed().as_secs_f64() * 1e6 / f64::from(pak_iters);
        let t2_arc = Instant::now();
        for _ in 0..pak_iters {
            let m = SimplePakMount::from_arc(black_box(pak_arc.clone())).expect("pak arc parses");
            black_box(m);
        }
        let pak_arc_us = t2_arc.elapsed().as_secs_f64() * 1e6 / f64::from(pak_iters);

        // 4. ThreadedResourceLoader::load_threaded_wait wakeup latency (500-node + tiny scene)
        let loader = ThreadedResourceLoader::new();
        let wait_iters = 20u32;
        let mut wait_samples_us = Vec::with_capacity(wait_iters as usize);
        for i in 0..wait_iters {
            let path = format!("res://bench/scene_{i}.tscn");
            loader.register_virtual(&path, tscn_src.as_bytes().to_vec());
            let tw = Instant::now();
            let res = loader
                .load_threaded_wait(&path, Some(Duration::from_secs(5)))
                .expect("wait succeeds");
            wait_samples_us.push(tw.elapsed().as_secs_f64() * 1e6);
            black_box(res);
        }
        wait_samples_us.sort_by(|a, b| a.total_cmp(b));
        let wait_median_us = wait_samples_us[wait_samples_us.len() / 2];
        let wait_mean_us =
            wait_samples_us.iter().sum::<f64>() / wait_samples_us.len() as f64;

        let tiny_tscn = b"[gd_scene format=3]\n[node name=\"Tiny\" type=\"Node3D\"]\n";
        let mut tiny_wait_us = Vec::with_capacity(wait_iters as usize);
        for i in 0..wait_iters {
            let path = format!("res://bench/tiny_{i}.tscn");
            loader.register_virtual(&path, tiny_tscn.to_vec());
            let tw = Instant::now();
            let res = loader
                .load_threaded_wait(&path, Some(Duration::from_secs(5)))
                .expect("tiny wait succeeds");
            tiny_wait_us.push(tw.elapsed().as_secs_f64() * 1e6);
            black_box(res);
        }
        tiny_wait_us.sort_by(|a, b| a.total_cmp(b));
        let tiny_wait_median_us = tiny_wait_us[tiny_wait_us.len() / 2];

        // 5. SHA-256 4 MiB in-memory & verify_all_in_dir
        let rom_buf: Vec<u8> = (0..(4 * 1024 * 1024))
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let digest = sha256_hex(&rom_buf);
        let sha_iters = 10u32;
        let t3 = Instant::now();
        for _ in 0..sha_iters {
            let h = sha256_hex(black_box(&rom_buf));
            black_box(h);
        }
        let sha_mem_us = t3.elapsed().as_secs_f64() * 1e6 / f64::from(sha_iters);

        let tmp_dir = std::env::temp_dir().join(format!(
            "foreplay_w13a_sha_bench_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let rom_path = tmp_dir.join("rom_4mb.bin");
        std::fs::write(&rom_path, &rom_buf).expect("write bench rom");
        let manifest = RecompManifest {
            schema_version: 1,
            title: "BenchPort".into(),
            target_platform: "test".into(),
            bundles_copyrighted_assets: false,
            binaries: vec![BinaryVerificationSpec {
                id: "rom".into(),
                relative_path: "rom_4mb.bin".into(),
                expected_size_bytes: Some(rom_buf.len() as u64),
                digest: BinaryDigest::new(DigestAlgorithm::Sha256, digest),
            }],
            mounts: Vec::new(),
        };
        let t4 = Instant::now();
        for _ in 0..sha_iters {
            let outcomes = manifest
                .verify_all_in_dir(black_box(&tmp_dir))
                .expect("verify_all_in_dir");
            assert!(outcomes[0].is_valid());
            black_box(outcomes);
        }
        let sha_dir_us = t4.elapsed().as_secs_f64() * 1e6 / f64::from(sha_iters);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        println!(
            "W13A_BENCH tres_multiline_2000l_us={tres_us:.2} tscn_500_nodes_us={tscn_us:.2} pak_from_bytes_4mb_us={pak_us:.2} pak_from_arc_4mb_us={pak_arc_us:.2} loader_wait_median_us={wait_median_us:.2} loader_wait_mean_us={wait_mean_us:.2} loader_tiny_wait_median_us={tiny_wait_median_us:.2} sha256_4mb_mem_us={sha_mem_us:.2} sha256_4mb_dir_us={sha_dir_us:.2}"
        );
    }
}
